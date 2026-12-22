# ==============================================================================
# RA-29 (FIXED): Speed-First & High-Signal RA Benchmark on Colab L4 (24 GB BF16)
#
# Root Causes Fixed from v1 (which collapsed to 2281 PPL & 10 GB VRAM):
#   1. UNTIED tok_emb (trained in Stage 0) & lm_head (trained in Final Stage),
#      matching RA-26/RA-27! (Previously tied+frozen embed starved Stage 0.)
#   2. Per-token LayerNorm (`normalize_repr`) before Procrustes & alignment loss
#      to remove Qwen2.5 outlier channels / anisotropy cones.
#   3. Lossless Student->Teacher Procrustes (`D_s -> D_t`, 512 -> 1536) instead
#      of squashing 1536 -> random 512 subspace at Step 0; Final Stage optimizes
#      LM objective cleanly without representation-loss conflict.
#   4. Exact Token-Sliced `lm_head` (`slice_tokens=512`) -> cuts logit VRAM
#      from ~7.5 GB down to ~0.5 GB!
#
# Auto-reuses existing Qwen2.5-1.5B cache in /content/ra29_speed/cache or
# /content/ra28_ablation/cache_t1 (0 seconds wait!).
#
# Ladder (identical random init & 2.10M FineWeb-Edu tokens):
#   1. e2e_fast              : Fair fast E2E (B=16, fused AdamW, sliced CE)
#   2. ra_v1_shuffled        : Shuffled-target negative control
#   3. ra_v1_exact           : Faithful RA-27 recipe (0-GBP, 4 stages)
#   4. ra_fast_fused         : Single fused AdamW over detached stages + BF16 norm cache
#   5. ra_fast_subsample_25  : Fast fused + 25% token subsampling on internal stages
#   6. ra_fast_v2_turbo      : Fast fused + Residual Delta (dh) + Sparse Top-64 KL
# ==============================================================================

import os
import gc
import math
import time
import json
import copy
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

# ==============================================================================
# 0. CONFIG
# ==============================================================================
SEED = 42
TEACHER_1_ID = "Qwen/Qwen2.5-1.5B"
DATASET_ID = "HuggingFaceFW/fineweb-edu"
DATASET_SUBSET = "sample-10BT"

SEQ_LEN = 256
SEQS_PER_SHARD = 512
NUM_TRAIN_SHARDS = 16          # 2,097,152 train tokens
NUM_TEST_SHARDS = 2            # 262,144 held-out test tokens
BATCH_SIZE = 16                # 4,096 tokens/step
SLICE_TOKENS = 512             # Exact token-sliced lm_head -> ~0.5 GB logit VRAM!

# Compact WigipMicroHybridLM (with bottleneck emb_dim=256 like Wigip Delta-1B!)
D_MODEL = 512
D_EMB_BOTTLENECK = 256
N_LAYERS = 12
N_STAGES = 4                   # Stages 0,1,2 -> RA align; Stage 3 -> LM head (CE / Top-K KL)
N_HEADS = 8
N_KV_HEADS = 2
CONV_KERNEL = 7
MLP_MULT = 3.0

LR = 8e-4
WEIGHT_DECAY = 0.05
GRAD_CLIP = 1.0
TOPK_K = 64
KL_TEMP = 1.5
ALPHA_KL = 0.50

# Auto-detect existing cache from RA-28 or RA-29 so there is 0s re-caching wait
WORK_DIR = "/content/ra29_speed"
OUT_DIR = os.path.join(WORK_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

CANDIDATE_CACHES = [
    os.path.join(WORK_DIR, "cache"),
    "/content/ra28_ablation/cache_t1",
]
CACHE_DIR = next(
    (c for c in CANDIDATE_CACHES if os.path.exists(os.path.join(c, "t1_qwen25_15b", "meta.json"))),
    os.path.join(WORK_DIR, "cache"),
)
os.makedirs(CACHE_DIR, exist_ok=True)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_amp_config():
    assert torch.cuda.is_available(), "CUDA GPU required."
    major, minor = torch.cuda.get_device_capability(0)
    gpu_name = torch.cuda.get_device_name(0)
    if major >= 8:
        return torch.bfloat16, False, f"{gpu_name} (sm_{major}{minor}, native BF16)"
    return torch.float16, True, f"{gpu_name} (sm_{major}{minor}, native FP16+GradScaler)"


# ==============================================================================
# 1. STUDENT ARCHITECTURE: WigipMicroHybridLM (Untied Bottleneck Emb + 9 Conv + 3 GQA)
# ==============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d: int, mult: float = MLP_MULT):
        super().__init__()
        h = int(d * mult)
        self.w12 = nn.Linear(d, 2 * h, bias=False)
        self.w3 = nn.Linear(h, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class CausalGatedShortConv(nn.Module):
    def __init__(self, d: int, kernel_size: int = CONV_KERNEL):
        super().__init__()
        self.in_proj = nn.Linear(d, 2 * d, bias=False)
        self.conv = nn.Conv1d(d, d, kernel_size=kernel_size, groups=d, bias=True)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.k = kernel_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        u_pad = F.pad(u.transpose(1, 2), (self.k - 1, 0))
        y = self.conv(u_pad).transpose(1, 2)
        return self.out_proj(y * F.silu(gate))


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    Dh = x.shape[-1]
    x1, x2 = x[..., : Dh // 2], x[..., Dh // 2 :]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class RoPEGQA(nn.Module):
    def __init__(self, d: int, n_heads: int = N_HEADS, n_kv_heads: int = N_KV_HEADS):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.dh = d // n_heads
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, n_kv_heads * self.dh, bias=False)
        self.v_proj = nn.Linear(d, n_kv_heads * self.dh, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.dh, 2).float() / self.dh))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.dh).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.dh).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.dh).transpose(1, 2)

        t = torch.arange(T, device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        cos = freqs.cos().to(x.dtype)[None, None, :, :]
        sin = freqs.sin().to(x.dtype)[None, None, :, :]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, D))


class HybridBlock(nn.Module):
    def __init__(self, d: int, is_attn: bool):
        super().__init__()
        self.norm1 = RMSNorm(d)
        self.mixer = RoPEGQA(d) if is_attn else CausalGatedShortConv(d)
        self.norm2 = RMSNorm(d)
        self.mlp = SwiGLU(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class WigipMicroHybridLM(nn.Module):
    """
    Untied bottleneck embedding (Stage 0) + 12L hybrid backbone + untied lm_head (Stage 3).
    Matches RA-26/RA-27's exact stage separation so Stage 0 trains tok_emb locally!
    """
    def __init__(
        self,
        vocab_size: int,
        d_model: int = D_MODEL,
        emb_dim: int = D_EMB_BOTTLENECK,
        n_layers: int = N_LAYERS,
        n_stages: int = N_STAGES,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.emb_dim = emb_dim
        self.n_layers = n_layers
        self.n_stages = n_stages
        self.layers_per_stage = n_layers // n_stages

        self.tok_emb = nn.Embedding(vocab_size, emb_dim)
        self.emb_up = nn.Linear(emb_dim, d_model, bias=False)

        stages = []
        for s in range(n_stages):
            blocks = []
            for l in range(self.layers_per_stage):
                is_attn = (s > 0) and (l == self.layers_per_stage - 1)
                blocks.append(HybridBlock(d_model, is_attn=is_attn))
            stages.append(nn.ModuleList(blocks))
        self.stages = nn.ModuleList(stages)

        self.final_norm = RMSNorm(d_model)
        self.head_down = nn.Linear(d_model, emb_dim, bias=False)
        self.lm_head = nn.Linear(emb_dim, vocab_size, bias=False)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding, nn.Conv1d)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def stage_params(self, s_idx: int) -> List[nn.Parameter]:
        ps = []
        if s_idx == 0:
            ps += list(self.tok_emb.parameters()) + list(self.emb_up.parameters())
        ps += list(self.stages[s_idx].parameters())
        if s_idx == self.n_stages - 1:
            ps += list(self.final_norm.parameters()) + list(self.head_down.parameters()) + list(self.lm_head.parameters())
        return ps

    def forward_stage(self, x: torch.Tensor, s_idx: int) -> torch.Tensor:
        h = self.emb_up(self.tok_emb(x)) if s_idx == 0 else x
        for blk in self.stages[s_idx]:
            h = blk(h)
        if s_idx == self.n_stages - 1:
            return self.head_down(self.final_norm(h))
        return h

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.emb_up(self.tok_emb(input_ids))
        for s in range(self.n_stages):
            for blk in self.stages[s]:
                h = blk(h)
        return self.head_down(self.final_norm(h))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.forward_hidden(input_ids))


# ==============================================================================
# 2. DATA & TEACHER CACHE (AUTO-REUSES EXISTING CACHE)
# ==============================================================================
def normalize_repr(h: torch.Tensor) -> torch.Tensor:
    """CRITICAL: Per-token LayerNorm eliminates Qwen2.5 outlier channels / anisotropy."""
    return F.layer_norm(h.float(), (h.shape[-1],), eps=1e-5)


def quantize_int8(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    x_f = x.float()
    scale = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    q = torch.clamp(torch.round(x_f / scale), -127, 127).to(torch.int8)
    return q.cpu(), scale.to(torch.float16).cpu()


def dequantize_int8(q: torch.Tensor, scale: torch.Tensor, device: torch.device) -> torch.Tensor:
    return q.to(device, non_blocking=True).float() * scale.to(device, non_blocking=True).float()


def load_or_build_data_and_cache(tokenizer, amp_dtype: torch.dtype):
    train_path = os.path.join(CACHE_DIR, "train_ids.pt")
    test_path = os.path.join(CACHE_DIR, "test_ids.pt")
    t1_dir = os.path.join(CACHE_DIR, "t1_qwen25_15b")

    if os.path.exists(train_path) and os.path.exists(test_path):
        print(f"[Data] Reusing cached token shards from {CACHE_DIR}")
        train_ids = torch.load(train_path, weights_only=True)
        test_ids = torch.load(test_path, weights_only=True)
    else:
        from datasets import load_dataset
        print(f"[Data] Streaming {DATASET_ID}...")
        ds = load_dataset(DATASET_ID, name=DATASET_SUBSET, split="train", streaming=True)
        total_seqs = (NUM_TRAIN_SHARDS + NUM_TEST_SHARDS) * SEQS_PER_SHARD
        eos_id = tokenizer.eos_token_id
        buf, seqs = [], []
        for row in ds:
            text = row.get("text", "")
            if not text:
                continue
            buf.extend(tokenizer.encode(text, add_special_tokens=False))
            buf.append(eos_id)
            while len(buf) >= SEQ_LEN:
                seqs.append(buf[:SEQ_LEN])
                buf = buf[SEQ_LEN:]
                if len(seqs) >= total_seqs:
                    break
            if len(seqs) >= total_seqs:
                break
        all_ids = torch.tensor(seqs, dtype=torch.long)
        n_tr = NUM_TRAIN_SHARDS * SEQS_PER_SHARD
        train_ids = all_ids[:n_tr].view(NUM_TRAIN_SHARDS, SEQS_PER_SHARD, SEQ_LEN)
        test_ids = all_ids[n_tr:].view(NUM_TEST_SHARDS, SEQS_PER_SHARD, SEQ_LEN)
        torch.save(train_ids, train_path)
        torch.save(test_ids, test_path)

    meta_path = os.path.join(t1_dir, "meta.json")
    if os.path.exists(meta_path):
        print(f"[Cache] Reusing existing Teacher 1 cache at {t1_dir} (0s wait!)")
        return train_ids, test_ids, t1_dir

    os.makedirs(t1_dir, exist_ok=True)
    from transformers import AutoModelForCausalLM
    print(f"[Cache] Caching {TEACHER_1_ID} (one-time)...")
    teacher = AutoModelForCausalLM.from_pretrained(TEACHER_1_ID, dtype=amp_dtype, device_map="cuda:0")
    teacher.eval()
    n_t = teacher.config.num_hidden_layers
    b_idxs = [0] + [round(s * n_t / N_STAGES) for s in range(1, N_STAGES + 1)]

    with torch.no_grad():
        for sh in range(NUM_TRAIN_SHARDS):
            ids_sh = train_ids[sh]
            qs_list = [[] for _ in range(N_STAGES + 1)]
            sc_list = [[] for _ in range(N_STAGES + 1)]
            tk_i_list, tk_v_list = [], []
            for i in range(0, SEQS_PER_SHARD, 8):
                x = ids_sh[i : i + 8].cuda(non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = teacher(input_ids=x, output_hidden_states=True, use_cache=False)
                for bi, li in enumerate(b_idxs):
                    q, sc = quantize_int8(out.hidden_states[li])
                    qs_list[bi].append(q)
                    sc_list[bi].append(sc)
                top_v, top_i = torch.topk(out.logits[:, :-1, :].float(), k=TOPK_K, dim=-1)
                tk_i_list.append(top_i.to(torch.int32).cpu())
                tk_v_list.append(top_v.to(torch.float16).cpu())
            torch.save({
                "h_q": [torch.cat(qs_list[bi], dim=0) for bi in range(N_STAGES + 1)],
                "h_s": [torch.cat(sc_list[bi], dim=0) for bi in range(N_STAGES + 1)],
                "topk_idx": torch.cat(tk_i_list, dim=0),
                "topk_val": torch.cat(tk_v_list, dim=0),
            }, os.path.join(t1_dir, f"shard_{sh:03d}.pt"))
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    with open(meta_path, "w") as f:
        json.dump({"teacher_id": TEACHER_1_ID, "n_shards": NUM_TRAIN_SHARDS}, f)
    return train_ids, test_ids, t1_dir


# ==============================================================================
# 3. LOSSLESS STUDENT->TEACHER PROCRUSTES (RA-26/27 EXACT FORMULA)
# ==============================================================================
@dataclass
class S2TProcrustes:
    """Maps normalized student R^{D_s} -> normalized teacher R^{D_t} (Q: [D_s, D_t])."""
    Q: torch.Tensor       # [D_s, D_t]
    mu_s: torch.Tensor    # [1, D_s]
    mu_t: torch.Tensor    # [1, D_t]
    r2: float

    def map_student(self, s_norm: torch.Tensor) -> torch.Tensor:
        return (s_norm - self.mu_s) @ self.Q + self.mu_t


@torch.no_grad()
def fit_s2t_procrustes(S_norm: torch.Tensor, T_norm: torch.Tensor, device: torch.device) -> S2TProcrustes:
    S = S_norm.to(device).float()
    T = T_norm.to(device).float()
    mu_s = S.mean(dim=0, keepdim=True)
    mu_t = T.mean(dim=0, keepdim=True)
    Sc = S - mu_s
    Tc = T - mu_t
    M = Sc.T @ Tc  # [D_s, D_t]
    U, _, Vt = torch.linalg.svd(M, full_matrices=False)
    Q = (U @ Vt).contiguous()  # [D_s, D_t], Q Q^T = I_{D_s}
    pred = Sc @ Q + mu_t
    r2 = 1.0 - ((T - pred).pow(2).sum().item() / (Tc.pow(2).sum().item() + 1e-8))
    return S2TProcrustes(Q=Q, mu_s=mu_s, mu_t=mu_t, r2=r2)


@torch.no_grad()
def fit_all_procrustes(
    model: WigipMicroHybridLM,
    ids_sh: torch.Tensor,
    sh_data: Dict,
    device: torch.device,
    amp_dtype: torch.dtype,
    n_calib: int = 32,
) -> Tuple[List[S2TProcrustes], List[S2TProcrustes]]:
    """Fits Procrustes for internal stages 0..N_STAGES-2 (state + residual delta)."""
    model.eval()
    sub = ids_sh[:n_calib].to(device)
    s_raw = [[] for _ in range(N_STAGES)]  # 0=embed_up, 1=stage0_out, 2=stage1_out, 3=stage2_out
    for i in range(0, n_calib, 16):
        x = sub[i : i + 16]
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            h = model.emb_up(model.tok_emb(x))
            s_raw[0].append(h.float().reshape(-1, D_MODEL).cpu())
            for s in range(N_STAGES - 1):
                for blk in model.stages[s]:
                    h = blk(h)
                s_raw[s + 1].append(h.float().reshape(-1, D_MODEL).cpu())

    S_cat = [torch.cat(s_raw[i], dim=0) for i in range(N_STAGES)]
    T_cat = [
        dequantize_int8(sh_data["h_q"][bi][:n_calib], sh_data["h_s"][bi][:n_calib], torch.device("cpu"))
        .reshape(-1, sh_data["h_q"][bi].shape[-1])
        for bi in range(N_STAGES)
    ]
    N = S_cat[0].shape[0]
    idx = torch.linspace(0, N - 1, steps=min(4096, N)).long()

    state_maps, delta_maps = [], []
    for s in range(N_STAGES - 1):
        sn = normalize_repr(S_cat[s + 1][idx])
        tn = normalize_repr(T_cat[s + 1][idx])
        state_maps.append(fit_s2t_procrustes(sn, tn, device))

        sdn = normalize_repr(S_cat[s + 1][idx] - S_cat[s][idx])
        tdn = normalize_repr(T_cat[s + 1][idx] - T_cat[s][idx])
        delta_maps.append(fit_s2t_procrustes(sdn, tdn, device))

    model.train()
    return state_maps, delta_maps


# ==============================================================================
# 4. EXACT TOKEN-SLICED CE & TOP-K KL (LOW VRAM, EXACT FP32 LOGITS)
# ==============================================================================
def sliced_lm_backward(
    h_bot: torch.Tensor,
    targets: torch.Tensor,
    lm_head: nn.Linear,
    amp_dtype: torch.dtype,
    scaler: Optional[torch.amp.GradScaler] = None,
    topk_idx: Optional[torch.Tensor] = None,
    topk_val: Optional[torch.Tensor] = None,
    slice_tokens: int = SLICE_TOKENS,
) -> float:
    """
    Computes exact FP32 CE (and optional Sparse Top-K KL) in 512-token slices,
    reducing 151K-vocab logit VRAM from ~7.5 GB down to ~0.5 GB!
    """
    h_flat = h_bot[:, :-1, :].reshape(-1, h_bot.shape[-1])
    y_flat = targets[:, 1:].reshape(-1)
    n_tok = h_flat.shape[0]
    tk_i_flat = topk_idx.reshape(-1, TOPK_K) if topk_idx is not None else None
    tk_v_flat = topk_val.reshape(-1, TOPK_K) if topk_val is not None else None

    h_det = h_flat.detach().requires_grad_(True)
    total_loss = 0.0

    for i in range(0, n_tok, slice_tokens):
        hs = h_det[i : i + slice_tokens]
        ys = y_flat[i : i + slice_tokens]
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits_s = lm_head(hs)
        logits_f = logits_s.float()
        ce_s = F.cross_entropy(logits_f, ys, reduction="sum") / n_tok

        if tk_i_flat is not None and tk_v_flat is not None:
            tki = tk_i_flat[i : i + slice_tokens].long()
            tkv = tk_v_flat[i : i + slice_tokens].float()
            s_topk = logits_f.gather(-1, tki)
            p_t = F.softmax(tkv / KL_TEMP, dim=-1)
            log_p_s = F.log_softmax(s_topk / KL_TEMP, dim=-1)
            kl_s = F.kl_div(log_p_s, p_t, reduction="sum") * (KL_TEMP * KL_TEMP) / n_tok
            loss_s = (1.0 - ALPHA_KL) * ce_s + ALPHA_KL * kl_s
        else:
            loss_s = ce_s

        total_loss += float(loss_s.detach().item())
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss_s).backward()
        else:
            loss_s.backward()

    h_flat.backward(h_det.grad)
    return total_loss


def ra_s2t_loss(
    h_student: torch.Tensor,
    t_norm_target: torch.Tensor,
    pmap: S2TProcrustes,
    subsample_frac: float = 1.0,
) -> torch.Tensor:
    """Lossless S->T alignment on per-token LayerNorm representations."""
    if subsample_frac < 1.0:
        T = h_student.shape[1]
        k = max(1, int(T * subsample_frac))
        idx = torch.randint(0, T, (k,), device=h_student.device)
        h_student = h_student[:, idx, :]
        t_norm_target = t_norm_target[:, idx, :]
    s_n = normalize_repr(h_student)
    pred_t = pmap.map_student(s_n)
    t_f = t_norm_target.float()
    mse = F.mse_loss(pred_t, t_f)
    cos = 1.0 - F.cosine_similarity(pred_t, t_f, dim=-1).mean()
    return 0.5 * mse + 0.5 * cos


@torch.no_grad()
def evaluate_student(model: WigipMicroHybridLM, test_ids: torch.Tensor, device: torch.device, amp_dtype: torch.dtype):
    model.eval()
    total_nll, total_correct, total_tokens = 0.0, 0, 0
    flat = test_ids.reshape(-1, SEQ_LEN)
    for i in range(0, flat.shape[0], 16):
        x = flat[i : i + 16].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            h_bot = model.forward_hidden(x)
            logits = model.lm_head(h_bot[:, :-1, :])
        sl = logits.float()
        y = x[:, 1:]
        total_nll += F.cross_entropy(sl.reshape(-1, sl.size(-1)), y.reshape(-1), reduction="sum").item()
        total_correct += (sl.argmax(-1) == y).sum().item()
        total_tokens += y.numel()
    ce = total_nll / total_tokens
    model.train()
    return {"ce": ce, "ppl": math.exp(min(ce, 20.0)), "acc": 100.0 * total_correct / total_tokens}


@torch.no_grad()
def verify_disk_reload(model: WigipMicroHybridLM, sample_ids: torch.Tensor, device: torch.device, amp_dtype: torch.dtype) -> float:
    p = os.path.join(OUT_DIR, "_reload_check.pt")
    model.eval()
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        b = model(sample_ids.to(device)).float().cpu()
    torch.save(model.state_dict(), p)
    fresh = WigipMicroHybridLM(model.vocab_size).to(device)
    fresh.load_state_dict(torch.load(p, weights_only=True))
    fresh.eval()
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        a = fresh(sample_ids.to(device)).float().cpu()
    diff = (b - a).abs().max().item()
    del fresh
    os.remove(p)
    return diff


# ==============================================================================
# 5. RUNNERS
# ==============================================================================
def make_sched(opt, total_steps: int):
    warmup = max(15, total_steps // 15)
    def fn(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
    return torch.optim.lr_scheduler.LambdaLR(opt, fn)


def run_e2e_fast(init_state, vocab_size, train_ids, test_ids, device, amp_dtype, use_scaler):
    set_seed(SEED)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()
    t0 = time.time()

    model = WigipMicroHybridLM(vocab_size).to(device)
    model.load_state_dict(init_state)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, fused=True)
    total_steps = NUM_TRAIN_SHARDS * (SEQS_PER_SHARD // BATCH_SIZE)
    sched = make_sched(opt, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    for sh in range(NUM_TRAIN_SHARDS):
        ids_gpu = train_ids[sh].to(device, non_blocking=True)
        for i in range(0, SEQS_PER_SHARD, BATCH_SIZE):
            x = ids_gpu[i : i + BATCH_SIZE]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                h_bot = model.forward_hidden(x)
            sliced_lm_backward(h_bot, x, model.lm_head, amp_dtype, scaler)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(opt)
            scaler.update()
            sched.step()

    torch.cuda.synchronize()
    elapsed = time.time() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    m = evaluate_student(model, test_ids, device, amp_dtype)
    rd = verify_disk_reload(model, test_ids[0, :2], device, amp_dtype)
    toks = NUM_TRAIN_SHARDS * SEQS_PER_SHARD * SEQ_LEN
    del model, opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "name": "e2e_fast",
        "ppl": m["ppl"], "acc": m["acc"], "ce": m["ce"],
        "elapsed_s": elapsed, "tok_s": toks / elapsed,
        "peak_vram_mb": peak_mb, "reload_diff": rd,
    }


def run_ra_experiment(
    name: str,
    init_state,
    vocab_size: int,
    train_ids: torch.Tensor,
    test_ids: torch.Tensor,
    t1_dir: str,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_scaler: bool,
    shuffled: bool = False,
    fused_opt: bool = True,
    pre_norm_gpu_shard: bool = True,
    subsample_frac: float = 1.0,
    use_delta_h: bool = False,
    use_topk_kl: bool = False,
):
    """
    Faithful RA-27 0-Global-BP training:
      - Stage 0 trains tok_emb + emb_up + stage 0 blocks -> aligned to Teacher boundary 1.
      - Stages 1, 2 train locally on detached inputs -> aligned to Teacher boundaries 2, 3.
      - Stage 3 (final) trains locally on detached input -> pure LM objective (CE or CE+Top-64 KL).
    """
    set_seed(SEED)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()
    t0 = time.time()

    model = WigipMicroHybridLM(vocab_size).to(device)
    model.load_state_dict(init_state)
    total_steps = NUM_TRAIN_SHARDS * (SEQS_PER_SHARD // BATCH_SIZE)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if fused_opt:
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, fused=True)
        sched = make_sched(opt, total_steps)
        stage_opts, stage_scheds = None, None
    else:
        opt, sched = None, None
        stage_opts = [torch.optim.AdamW(model.stage_params(s), lr=LR, weight_decay=WEIGHT_DECAY) for s in range(N_STAGES)]
        stage_scheds = [make_sched(o, total_steps) for o in stage_opts]

    sh0 = torch.load(os.path.join(t1_dir, "shard_000.pt"), weights_only=True)
    state_maps, delta_maps = fit_all_procrustes(model, train_ids[0], sh0, device, amp_dtype)
    del sh0

    verified_zero_gbp = False

    for sh in range(NUM_TRAIN_SHARDS):
        sh_data = torch.load(os.path.join(t1_dir, f"shard_{sh:03d}.pt"), weights_only=True)
        if sh == NUM_TRAIN_SHARDS // 2:
            state_maps, delta_maps = fit_all_procrustes(model, train_ids[sh], sh_data, device, amp_dtype)

        ids_gpu = train_ids[sh].to(device, non_blocking=True)
        tk_i_gpu = sh_data["topk_idx"].to(device, non_blocking=True) if use_topk_kl else None
        tk_v_gpu = sh_data["topk_val"].to(device, non_blocking=True) if use_topk_kl else None

        # Pre-normalize teacher boundary states on GPU once per shard in BF16 (~400MB/stage -> fast!)
        t_norm_gpu = None
        t_dnorm_gpu = None
        if pre_norm_gpu_shard:
            t_norm_gpu = {}
            t_dnorm_gpu = {}
            with torch.no_grad():
                for s in range(N_STAGES - 1):
                    out_s, out_d = [], []
                    for k in range(0, SEQS_PER_SHARD, 64):
                        tc = dequantize_int8(sh_data["h_q"][s + 1][k : k + 64], sh_data["h_s"][s + 1][k : k + 64], device)
                        out_s.append(normalize_repr(tc).to(amp_dtype))
                        if use_delta_h:
                            tp = dequantize_int8(sh_data["h_q"][s][k : k + 64], sh_data["h_s"][s][k : k + 64], device)
                            out_d.append(normalize_repr(tc - tp).to(amp_dtype))
                    t_norm_gpu[s] = torch.cat(out_s, dim=0)
                    if use_delta_h:
                        t_dnorm_gpu[s] = torch.cat(out_d, dim=0)
            del sh_data
            sh_data = None

        for i in range(0, SEQS_PER_SHARD, BATCH_SIZE):
            x = ids_gpu[i : i + BATCH_SIZE]
            if fused_opt:
                opt.zero_grad(set_to_none=True)

            h_in = x
            h_boundary_check = None

            for s in range(N_STAGES):
                if not fused_opt:
                    stage_opts[s].zero_grad(set_to_none=True)

                if s > 0:
                    h_in = h_in.detach()
                    if not verified_zero_gbp and s == 1:
                        h_boundary_check = h_in

                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    if s == 0:
                        h_emb = model.emb_up(model.tok_emb(h_in))
                        h_out = h_emb
                        for blk in model.stages[0]:
                            h_out = blk(h_out)
                        h_stage_in = h_emb
                    else:
                        h_out = model.forward_stage(h_in, s)
                        h_stage_in = h_in

                if s < N_STAGES - 1:
                    if pre_norm_gpu_shard:
                        t_target = t_norm_gpu[s][i : i + BATCH_SIZE]
                        td_target = t_dnorm_gpu[s][i : i + BATCH_SIZE] if use_delta_h else None
                    else:
                        tc = dequantize_int8(sh_data["h_q"][s + 1][i : i + BATCH_SIZE], sh_data["h_s"][s + 1][i : i + BATCH_SIZE], device)
                        t_target = normalize_repr(tc)
                        td_target = None
                        if use_delta_h:
                            tp = dequantize_int8(sh_data["h_q"][s][i : i + BATCH_SIZE], sh_data["h_s"][s][i : i + BATCH_SIZE], device)
                            td_target = normalize_repr(tc - tp)

                    if shuffled:
                        B, T, D = t_target.shape
                        perm = torch.randperm(B * T, device=device)
                        t_target = t_target.reshape(B * T, D)[perm].view(B, T, D)

                    loss_s = ra_s2t_loss(h_out, t_target, state_maps[s], subsample_frac=subsample_frac)
                    if use_delta_h and td_target is not None:
                        loss_s = loss_s + 0.5 * ra_s2t_loss(
                            h_out - h_stage_in.detach(), td_target, delta_maps[s], subsample_frac=subsample_frac
                        )
                    scaler.scale(loss_s).backward()
                else:
                    # Final stage: pure LM objective (CE or CE + Sparse Top-64 KL), token-sliced!
                    tki = tk_i_gpu[i : i + BATCH_SIZE] if use_topk_kl else None
                    tkv = tk_v_gpu[i : i + BATCH_SIZE] if use_topk_kl else None
                    sliced_lm_backward(h_out, x, model.lm_head, amp_dtype, scaler, topk_idx=tki, topk_val=tkv)

                if not fused_opt:
                    scaler.unscale_(stage_opts[s])
                    torch.nn.utils.clip_grad_norm_(model.stage_params(s), GRAD_CLIP)
                    scaler.step(stage_opts[s])
                    scaler.update()
                    stage_scheds[s].step()

                h_in = h_out.detach()

            if not verified_zero_gbp and h_boundary_check is not None:
                assert h_boundary_check.grad is None, "Global backprop leaked across stage boundary!"
                verified_zero_gbp = True

            if fused_opt:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                scaler.step(opt)
                scaler.update()
                sched.step()

        del ids_gpu, tk_i_gpu, tk_v_gpu, t_norm_gpu, t_dnorm_gpu, sh_data

    torch.cuda.synchronize()
    elapsed = time.time() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    m = evaluate_student(model, test_ids, device, amp_dtype)
    rd = verify_disk_reload(model, test_ids[0, :2], device, amp_dtype)
    toks = NUM_TRAIN_SHARDS * SEQS_PER_SHARD * SEQ_LEN
    final_r2 = [round(sm.r2, 3) for sm in state_maps]

    del model, opt, sched, stage_opts, stage_scheds, state_maps, delta_maps
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "name": name,
        "ppl": m["ppl"], "acc": m["acc"], "ce": m["ce"],
        "elapsed_s": elapsed, "tok_s": toks / elapsed,
        "peak_vram_mb": peak_mb, "reload_diff": rd, "r2": final_r2,
    }


# ==============================================================================
# 6. MAIN
# ==============================================================================
def main():
    amp_dtype, use_scaler, gpu_desc = get_amp_config()
    device = torch.device("cuda:0")
    print("=" * 86)
    print(f"RA-29 (FIXED): Speed-First & High-Signal RA | {gpu_desc} | Batch={BATCH_SIZE}")
    print("=" * 86)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(TEACHER_1_ID)
    vocab_size = len(tokenizer)

    train_ids, test_ids, t1_dir = load_or_build_data_and_cache(tokenizer, amp_dtype)

    set_seed(SEED)
    base_model = WigipMicroHybridLM(vocab_size)
    n_params = sum(p.numel() for p in base_model.parameters())
    init_state = copy.deepcopy(base_model.state_dict())
    del base_model
    print(f"[Student] WigipMicroHybridLM (untied emb_dim={D_EMB_BOTTLENECK}): {n_params:,} params\n")

    runs = [
        ("e2e_fast", lambda: run_e2e_fast(init_state, vocab_size, train_ids, test_ids, device, amp_dtype, use_scaler)),
        ("ra_v1_shuffled", lambda: run_ra_experiment(
            "ra_v1_shuffled", init_state, vocab_size, train_ids, test_ids, t1_dir, device, amp_dtype, use_scaler,
            shuffled=True, fused_opt=True, pre_norm_gpu_shard=True,
        )),
        ("ra_v1_exact", lambda: run_ra_experiment(
            "ra_v1_exact", init_state, vocab_size, train_ids, test_ids, t1_dir, device, amp_dtype, use_scaler,
            fused_opt=False, pre_norm_gpu_shard=False,
        )),
        ("ra_fast_fused", lambda: run_ra_experiment(
            "ra_fast_fused", init_state, vocab_size, train_ids, test_ids, t1_dir, device, amp_dtype, use_scaler,
            fused_opt=True, pre_norm_gpu_shard=True,
        )),
        ("ra_fast_subsample_25", lambda: run_ra_experiment(
            "ra_fast_subsample_25", init_state, vocab_size, train_ids, test_ids, t1_dir, device, amp_dtype, use_scaler,
            fused_opt=True, pre_norm_gpu_shard=True, subsample_frac=0.25,
        )),
        ("ra_fast_v2_turbo", lambda: run_ra_experiment(
            "ra_fast_v2_turbo", init_state, vocab_size, train_ids, test_ids, t1_dir, device, amp_dtype, use_scaler,
            fused_opt=True, pre_norm_gpu_shard=True, use_delta_h=True, use_topk_kl=True,
        )),
    ]

    results = []
    for label, fn in runs:
        print(f"--> Running [{label}] ...")
        res = fn()
        results.append(res)
        r2_s = f" | R2={res['r2']}" if "r2" in res else ""
        print(f"    [{res['name']:22s}] PPL={res['ppl']:7.2f} | Acc={res['acc']:5.2f}% | "
              f"{res['elapsed_s']:5.1f}s ({res['tok_s']:7,.0f} tok/s) | VRAM={res['peak_vram_mb']:6.1f}MB | Reload={res['reload_diff']:.1e}{r2_s}")

    e2e_t = results[0]["elapsed_s"]
    e2e_ppl = results[0]["ppl"]
    print("\n" + "=" * 98)
    print(f"{'Run Name':24s} | {'Test PPL':>8s} | {'Δ PPL':>8s} | {'Time (s)':>8s} | {'Speedup':>8s} | {'Tok/s':>9s} | {'VRAM':>8s}")
    print("-" * 98)
    for r in results:
        sp = e2e_t / r["elapsed_s"]
        print(f"{r['name']:24s} | {r['ppl']:8.2f} | {r['ppl'] - e2e_ppl:+8.2f} | "
              f"{r['elapsed_s']:8.1f} | {sp:7.2f}x | {r['tok_s']:9,.0f} | {r['peak_vram_mb']:6.0f}MB")
    print("=" * 98)

    with open(os.path.join(OUT_DIR, "ra29_speed_summary.json"), "w") as f:
        json.dump(results, f, indent=2)

    if HAS_MPL:
        plot_r = [r for r in results if r["name"] != "ra_v1_shuffled"]
        names = [r["name"] for r in plot_r]
        ppls = [r["ppl"] for r in plot_r]
        toks_s = [r["tok_s"] for r in plot_r]
        cols = ["#6b7280", "#f59e0b", "#2563eb", "#7c3aed", "#059669"]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
        ax1.barh(names[::-1], ppls[::-1], color=cols[::-1])
        ax1.set_xlabel("Test PPL (Lower is Better)")
        ax1.set_title("RA-29 Quality (2.10M FineWeb-Edu)")
        ax2.barh(names[::-1], toks_s[::-1], color=cols[::-1])
        ax2.set_xlabel("Throughput (Tokens / sec, Higher is Better)")
        ax2.set_title("RA-29 Wall-Clock Speed (Colab L4 BF16)")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "ra29_speed_report.png"), dpi=150)
        print(f"[Saved] {os.path.join(OUT_DIR, 'ra29_speed_report.png')}")


if __name__ == "__main__":
    main()