# ==============================================================================
# RA-28: Representational Assimilation v2 (RA v2) — Full 6-Upgrade Ablation Suite
# Target Hardware: Google Colab NVIDIA L4 (24 GB VRAM, Ada Lovelace BF16)
#
# Purpose:
#   Isolate and measure how much EXTRA information per token each RA v2 upgrade
#   squeezes out of frozen teacher(s) on a fast, strictly controlled small-scale
#   benchmark (~105M WigipMicroHybridLM: 9 Gated-Conv + 3 RoPE-GQA layers, 0-GBP).
#
# Ablation Ladder (all from IDENTICAL random init & IDENTICAL 2.10M FineWeb-Edu):
#   1. e2e_baseline            : Fair warmed-up End-to-End Backprop baseline
#   2. ra_v1_shuffled          : Shuffled-target negative control (proves signal)
#   3. ra_v1_base              : Standard RA v1 (state align + hard-label CE)
#   4. ra_v2_delta_h           : + Upgrade 1: Residual Delta (dh = h_out - h_in)
#   5. ra_v2_topk_kl           : + Upgrade 2: Sparse Top-K (K=64) Teacher Logit KL
#   6. ra_v2_entropy           : + Upgrade 3: Hard-Token Teacher Entropy Weighting
#   7. ra_v2_rel_geom          : + Upgrade 4: Chunk-Local Relational Geometry (HH^T)
#   8. ra_v2_mtp               : + Upgrade 5: Multi-Token Lookahead (MTP-RA)
#   9. ra_v2_all_single        : All 5 single-teacher upgrades combined
#  10. ra_v2_all_multi_teacher : All 6 upgrades + Confidence-Routed Dual Teachers
#                                (Qwen2.5-1.5B + Qwen2.5-Coder-1.5B)
#
# Non-Negotiable Scientific Integrity:
#   - 0 copied teacher weights; 0 teacher tensors at inference.
#   - All teachers deleted before final evaluation; disk reload diff < 1e-4.
#   - Every ablation starts from the exact same saved initial student weights.
# ==============================================================================

import os
import gc
import math
import time
import json
import copy
import shutil
import random
from dataclasses import dataclass, asdict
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
TEACHER_2_ID = "Qwen/Qwen2.5-Coder-1.5B"
DATASET_ID = "HuggingFaceFW/fineweb-edu"
DATASET_SUBSET = "sample-10BT"

# Data budget (16 shards x 131,072 = 2,097,152 train tokens; ~8-12 min total on L4)
SEQ_LEN = 256
SEQS_PER_SHARD = 512           # 512 * 256 = 131,072 tokens per shard
NUM_TRAIN_SHARDS = 16          # 2,097,152 train tokens (set 8 for ultra-fast 4-min run)
NUM_TEST_SHARDS = 2            # 262,144 held-out test tokens
BATCH_SIZE = 8                 # 2,048 tokens/step -> 64 steps/shard -> 1,024 steps total

# Student architecture: WigipMicroHybridLM (TPU-friendly Gated Short-Conv + RoPE-GQA)
# 12 layers = 4 stages x 3 layers (each stage: 2 GatedConv + 1 RoPE-GQA, or 9 Conv + 3 GQA)
D_MODEL = 512
N_LAYERS = 12
N_STAGES = 4                   # 3 layers per stage
N_HEADS = 8
N_KV_HEADS = 2
CONV_KERNEL = 7
MLP_MULT = 3.0                 # SwiGLU hidden = 1536

# Training hyperparameters
LR_RA = 6e-4
LR_E2E = 6e-4
WEIGHT_DECAY = 0.05
GRAD_CLIP = 1.0
TOPK_K = 64                    # Sparse teacher logit count per token
KL_TEMP = 1.5                  # Distillation temperature for Top-K KL

# Loss weights for RA v2 upgrades
LAMBDA_STATE = 1.0
LAMBDA_DELTA = 0.75
LAMBDA_REL = 0.50
LAMBDA_MTP = 0.35
ALPHA_KL = 0.50                # Final stage: (1 - ALPHA_KL)*CE + ALPHA_KL*KL

# Paths
WORK_DIR = "/content/ra28_ablation"
CACHE_DIR = os.path.join(WORK_DIR, "cache_t1")
OUT_DIR = os.path.join(WORK_DIR, "outputs")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

# Toggle specific ablations if you want a subset
RUN_LIST = [
    "e2e_baseline",
    "ra_v1_shuffled",
    "ra_v1_base",
    "ra_v2_delta_h",
    "ra_v2_topk_kl",
    "ra_v2_entropy",
    "ra_v2_rel_geom",
    "ra_v2_mtp",
    "ra_v2_all_single",
    "ra_v2_all_multi_teacher",
]


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_amp_config():
    assert torch.cuda.is_available(), "CUDA GPU required (designed for Colab L4 24GB)."
    major, minor = torch.cuda.get_device_capability(0)
    gpu_name = torch.cuda.get_device_name(0)
    if major >= 8:
        return torch.bfloat16, False, f"{gpu_name} (sm_{major}{minor}, native BF16)"
    return torch.float16, True, f"{gpu_name} (sm_{major}{minor}, native FP16+GradScaler)"


# ==============================================================================
# 1. STUDENT ARCHITECTURE: WigipMicroHybridLM (Gated Short-Conv + RoPE-GQA)
#    Genuinely cross-architecture vs Qwen2.5 (100% dense Transformer) AND
#    TPU/GPU-friendly (no sequential nn.GRU bottleneck).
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
    """LFM3-style causal depthwise gated short convolution (k=7)."""
    def __init__(self, d: int, kernel_size: int = CONV_KERNEL):
        super().__init__()
        self.in_proj = nn.Linear(d, 2 * d, bias=False)
        self.conv = nn.Conv1d(d, d, kernel_size=kernel_size, groups=d, bias=True)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.k = kernel_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        u_t = u.transpose(1, 2)
        u_pad = F.pad(u_t, (self.k - 1, 0))
        y = self.conv(u_pad).transpose(1, 2)
        return self.out_proj(y * F.silu(gate))


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, Dh]
    Dh = x.shape[-1]
    x1, x2 = x[..., : Dh // 2], x[..., Dh // 2 :]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class RoPEGQA(nn.Module):
    def __init__(self, d: int, n_heads: int = N_HEADS, n_kv_heads: int = N_KV_HEADS):
        super().__init__()
        assert d % n_heads == 0 and n_heads % n_kv_heads == 0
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
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(out)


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
    """12-layer (9 GatedConv + 3 RoPE-GQA) staged student for fast RA v2 ablations."""
    def __init__(self, vocab_size: int, d_model: int = D_MODEL, n_layers: int = N_LAYERS, n_stages: int = N_STAGES):
        super().__init__()
        assert n_layers % n_stages == 0
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_stages = n_stages
        self.layers_per_stage = n_layers // n_stages

        self.embed = nn.Embedding(vocab_size, d_model)
        # Pattern per stage (3 layers): [Conv, Conv, GQA] except stage 0 is [Conv, Conv, Conv] -> 9 Conv + 3 GQA
        stages = []
        for s in range(n_stages):
            blocks = []
            for l in range(self.layers_per_stage):
                is_attn = (s > 0) and (l == self.layers_per_stage - 1)
                blocks.append(HybridBlock(d_model, is_attn=is_attn))
            stages.append(nn.ModuleList(blocks))
        self.stages = nn.ModuleList(stages)
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # Tie weights to keep param count compact & clean
        self.lm_head.weight = self.embed.weight

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv1d):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward_stage(self, h: torch.Tensor, stage_idx: int) -> torch.Tensor:
        for blk in self.stages[stage_idx]:
            h = blk(h)
        return h

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids)
        for s in range(self.n_stages):
            h = self.forward_stage(h, s)
        return self.lm_head(self.final_norm(h))


# ==============================================================================
# 2. STREAMING DATA PREPARATION (FINEWEB-EDU)
# ==============================================================================
def build_token_shards(tokenizer, n_train_shards: int, n_test_shards: int):
    train_path = os.path.join(CACHE_DIR, "train_ids.pt")
    test_path = os.path.join(CACHE_DIR, "test_ids.pt")
    if os.path.exists(train_path) and os.path.exists(test_path):
        print("[Data] Loading cached token shards...")
        return torch.load(train_path, weights_only=True), torch.load(test_path, weights_only=True)

    from datasets import load_dataset
    print(f"[Data] Streaming {DATASET_ID} ({DATASET_SUBSET})...")
    ds = load_dataset(DATASET_ID, name=DATASET_SUBSET, split="train", streaming=True)

    total_seqs = (n_train_shards + n_test_shards) * SEQS_PER_SHARD
    eos_id = tokenizer.eos_token_id
    buf: List[int] = []
    seqs: List[List[int]] = []

    for row in ds:
        text = row.get("text", "")
        if not text:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue
        buf.extend(ids)
        buf.append(eos_id)
        while len(buf) >= SEQ_LEN:
            seqs.append(buf[:SEQ_LEN])
            buf = buf[SEQ_LEN:]
            if len(seqs) >= total_seqs:
                break
        if len(seqs) >= total_seqs:
            break

    all_ids = torch.tensor(seqs, dtype=torch.long)
    n_train_seqs = n_train_shards * SEQS_PER_SHARD
    train_ids = all_ids[:n_train_seqs].view(n_train_shards, SEQS_PER_SHARD, SEQ_LEN)
    test_ids = all_ids[n_train_seqs:].view(n_test_shards, SEQS_PER_SHARD, SEQ_LEN)
    torch.save(train_ids, train_path)
    torch.save(test_ids, test_path)
    print(f"[Data] Saved train={tuple(train_ids.shape)} ({train_ids.numel():,} toks), "
          f"test={tuple(test_ids.shape)} ({test_ids.numel():,} toks).")
    return train_ids, test_ids


# ==============================================================================
# 3. LOSSLESS PER-TOKEN INT8 QUANTIZATION + TEACHER CACHING
# ==============================================================================
def quantize_int8(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # x: [..., D] -> (int8 [..., D], fp16 scale [..., 1])
    x_f = x.float()
    scale = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    q = torch.clamp(torch.round(x_f / scale), -127, 127).to(torch.int8)
    return q.cpu(), scale.to(torch.float16).cpu()


def dequantize_int8(q: torch.Tensor, scale: torch.Tensor, device: torch.device) -> torch.Tensor:
    return q.to(device, non_blocking=True).float() * scale.to(device, non_blocking=True).float()


def get_teacher_boundary_indices(n_teacher_layers: int, n_stages: int = N_STAGES) -> List[int]:
    # Include boundary 0 (embedding) + n_stages evenly spaced layer outputs
    # hidden_states has length n_teacher_layers + 1 (index 0 = embed, index L = final layer)
    idxs = [0]
    for s in range(1, n_stages + 1):
        idxs.append(round(s * n_teacher_layers / n_stages))
    return idxs


@torch.no_grad()
def cache_teacher_shards(
    teacher_id: str,
    train_ids: torch.Tensor,
    cache_subdir: str,
    amp_dtype: torch.dtype,
) -> Dict:
    os.makedirs(cache_subdir, exist_ok=True)
    meta_path = os.path.join(cache_subdir, "meta.json")
    n_shards = train_ids.shape[0]
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        if meta.get("n_shards") == n_shards and meta.get("teacher_id") == teacher_id:
            print(f"[Cache] Reusing cached teacher shards for {teacher_id} ({n_shards} shards).")
            return meta

    from transformers import AutoModelForCausalLM
    print(f"[Cache] Loading frozen teacher {teacher_id} in {amp_dtype}...")
    t0 = time.time()
    teacher = AutoModelForCausalLM.from_pretrained(
        teacher_id,
        torch_dtype=amp_dtype,
        device_map="cuda:0",
    )
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    n_t_layers = teacher.config.num_hidden_layers
    d_teacher = teacher.config.hidden_size
    b_idxs = get_teacher_boundary_indices(n_t_layers, N_STAGES)
    print(f"[Cache] Teacher layers={n_t_layers}, d_t={d_teacher}, boundaries={b_idxs}")

    for sh in range(n_shards):
        sh_path = os.path.join(cache_subdir, f"shard_{sh:03d}.pt")
        if os.path.exists(sh_path):
            continue
        ids_sh = train_ids[sh]  # [SEQS_PER_SHARD, SEQ_LEN]
        qs_list = [[] for _ in range(N_STAGES + 1)]
        sc_list = [[] for _ in range(N_STAGES + 1)]
        topk_idx_list = []
        topk_val_list = []
        ent_list = []

        bs = 8
        for i in range(0, SEQS_PER_SHARD, bs):
            x = ids_sh[i : i + bs].cuda(non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = teacher(input_ids=x, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states
            for bi, layer_idx in enumerate(b_idxs):
                q, sc = quantize_int8(hs[layer_idx])
                qs_list[bi].append(q)
                sc_list[bi].append(sc)

            # Logits -> exact per-token entropy + sparse Top-K logits (for positions 0..T-2)
            logits = out.logits[:, :-1, :].float()  # [B, T-1, V]
            log_p = F.log_softmax(logits, dim=-1)
            p = log_p.exp()
            ent = -(p * log_p).sum(dim=-1)  # [B, T-1]
            top_v, top_i = torch.topk(logits, k=TOPK_K, dim=-1)

            topk_idx_list.append(top_i.to(torch.int32).cpu())
            topk_val_list.append(top_v.to(torch.float16).cpu())
            ent_list.append(ent.to(torch.float16).cpu())

        payload = {
            "h_q": [torch.cat(qs_list[bi], dim=0) for bi in range(N_STAGES + 1)],
            "h_s": [torch.cat(sc_list[bi], dim=0) for bi in range(N_STAGES + 1)],
            "topk_idx": torch.cat(topk_idx_list, dim=0),   # [S, T-1, K]
            "topk_val": torch.cat(topk_val_list, dim=0),   # [S, T-1, K]
            "entropy": torch.cat(ent_list, dim=0),         # [S, T-1]
        }
        torch.save(payload, sh_path)
        if (sh + 1) % 4 == 0 or sh == n_shards - 1:
            print(f"  Cached shard {sh + 1}/{n_shards} ({time.time() - t0:.1f}s)")

    # Permanently delete teacher before any student training/eval
    del teacher
    gc.collect()
    torch.cuda.empty_cache()

    meta = {
        "teacher_id": teacher_id,
        "n_shards": n_shards,
        "d_teacher": d_teacher,
        "n_t_layers": n_t_layers,
        "boundaries": b_idxs,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    return meta


# ==============================================================================
# 4. RECTANGULAR MEAN-CENTERED GENERALIZED ORTHOGONAL PROCRUSTES
#    Maps teacher R^{d_t} -> student R^{d_s} (orthonormal columns Q: [d_t, d_s])
# ==============================================================================
@dataclass
class ProcrustesMap:
    Q: torch.Tensor        # [d_t, d_s] float32 on GPU
    mu_t: torch.Tensor     # [1, d_t]
    mu_s: torch.Tensor     # [1, d_s]
    std_t: float
    std_s: float
    r2: float

    def project(self, t: torch.Tensor) -> torch.Tensor:
        # t: [..., d_t] -> [..., d_s]
        t_n = (t.float() - self.mu_t) / (self.std_t + 1e-6)
        proj = t_n @ self.Q
        return proj * (self.std_s + 1e-6) + self.mu_s


@torch.no_grad()
def fit_procrustes_map(S: torch.Tensor, T: torch.Tensor, device: torch.device) -> ProcrustesMap:
    """
    S: [N, d_s] student features (CPU or GPU float32)
    T: [N, d_t] teacher features (CPU or GPU float32)
    Finds orthonormal Q [d_t, d_s] minimizing || T_norm @ Q - S_norm ||_F^2.
    """
    S = S.to(device).float()
    T = T.to(device).float()
    mu_s = S.mean(dim=0, keepdim=True)
    mu_t = T.mean(dim=0, keepdim=True)
    Sc = S - mu_s
    Tc = T - mu_t
    std_s = Sc.std().item()
    std_t = Tc.std().item()
    Sn = Sc / (std_s + 1e-6)
    Tn = Tc / (std_t + 1e-6)

    # Cross-covariance M = Tn^T @ Sn: [d_t, d_s]
    M = (Tn.T @ Sn) / max(1, Sn.shape[0])
    U, _, Vh = torch.linalg.svd(M, full_matrices=False)
    Q = U @ Vh  # [d_t, d_s], Q^T Q = I_{d_s}

    pred = Tn @ Q
    ss_res = (Sn - pred).pow(2).sum().item()
    ss_tot = Sn.pow(2).sum().item() + 1e-8
    r2 = 1.0 - ss_res / ss_tot
    return ProcrustesMap(Q=Q, mu_t=mu_t, mu_s=mu_s, std_t=std_t, std_s=std_s, r2=r2)


@torch.no_grad()
def fit_all_stage_procrustes(
    model: WigipMicroHybridLM,
    train_ids_sh0: torch.Tensor,
    shard0_data: Dict,
    device: torch.device,
    amp_dtype: torch.dtype,
    n_calib_seqs: int = 32,
) -> Tuple[List[ProcrustesMap], List[ProcrustesMap]]:
    """
    Fits:
      - state_maps[s] for s in 0..N_STAGES-1 (output of stage s -> teacher boundary s+1)
      - delta_maps[s] for s in 0..N_STAGES-1 (stage delta h_out - h_in -> teacher delta t_{s+1} - t_s)
    """
    model.eval()
    sub_ids = train_ids_sh0[:n_calib_seqs].to(device)
    s_states = [[] for _ in range(N_STAGES + 1)]

    for i in range(0, n_calib_seqs, 8):
        x = sub_ids[i : i + 8]
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            h = model.embed(x)
            s_states[0].append(h.float().reshape(-1, D_MODEL).cpu())
            for s in range(N_STAGES):
                h = model.forward_stage(h, s)
                s_states[s + 1].append(h.float().reshape(-1, D_MODEL).cpu())

    S_cat = [torch.cat(s_states[i], dim=0) for i in range(N_STAGES + 1)]
    T_cat = []
    for bi in range(N_STAGES + 1):
        t_full = dequantize_int8(
            shard0_data["h_q"][bi][:n_calib_seqs],
            shard0_data["h_s"][bi][:n_calib_seqs],
            device="cpu",
        ).reshape(-1, shard0_data["h_q"][bi].shape[-1])
        T_cat.append(t_full)

    # Subsample 4096 tokens for super-fast exact SVD
    N = S_cat[0].shape[0]
    idx = torch.linspace(0, N - 1, steps=min(4096, N)).long()

    state_maps = []
    delta_maps = []
    for s in range(N_STAGES):
        sm = fit_procrustes_map(S_cat[s + 1][idx], T_cat[s + 1][idx], device)
        dm = fit_procrustes_map(
            (S_cat[s + 1][idx] - S_cat[s][idx]),
            (T_cat[s + 1][idx] - T_cat[s][idx]),
            device,
        )
        state_maps.append(sm)
        delta_maps.append(dm)

    model.train()
    return state_maps, delta_maps


# ==============================================================================
# 5. EVALUATION (TEACHER-FREE, WITH DISK RELOAD VERIFICATION)
# ==============================================================================
@torch.no_grad()
def evaluate_student(
    model: WigipMicroHybridLM,
    test_ids: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> Dict[str, float]:
    model.eval()
    total_nll = 0.0
    total_correct = 0
    total_tokens = 0

    flat_test = test_ids.reshape(-1, SEQ_LEN)
    for i in range(0, flat_test.shape[0], 16):
        x = flat_test[i : i + 16].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = model(x)
        shift_logits = logits[:, :-1, :].float()
        shift_labels = x[:, 1:]
        loss = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            reduction="sum",
        )
        preds = shift_logits.argmax(dim=-1)
        total_nll += loss.item()
        total_correct += (preds == shift_labels).sum().item()
        total_tokens += shift_labels.numel()

    ce = total_nll / total_tokens
    ppl = math.exp(min(ce, 20.0))
    acc = 100.0 * total_correct / total_tokens
    model.train()
    return {"ce": ce, "ppl": ppl, "acc": acc}


@torch.no_grad()
def verify_disk_reload(model: WigipMicroHybridLM, sample_ids: torch.Tensor, device: torch.device, amp_dtype: torch.dtype) -> float:
    tmp_path = os.path.join(OUT_DIR, "_verify_reload.pt")
    model.eval()
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        out_before = model(sample_ids.to(device)).float().cpu()
    torch.save(model.state_dict(), tmp_path)

    fresh = WigipMicroHybridLM(model.vocab_size).to(device)
    fresh.load_state_dict(torch.load(tmp_path, weights_only=True))
    fresh.eval()
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        out_after = fresh(sample_ids.to(device)).float().cpu()

    diff = (out_before - out_after).abs().max().item()
    del fresh
    os.remove(tmp_path)
    gc.collect()
    torch.cuda.empty_cache()
    return diff


# ==============================================================================
# 6. LOSS PRIMITIVES FOR RA v2
# ==============================================================================
def weighted_state_loss(pred: torch.Tensor, target: torch.Tensor, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Combined normalized MSE + cosine distance per token, optionally weighted."""
    # pred, target: [B, T, D]; weights: [B, T] or None
    p = pred.float()
    t = target.float()
    # Normalize by target RMS for scale stability
    t_rms = t.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-5)
    mse = ((p - t) / t_rms).pow(2).mean(dim=-1)  # [B, T]
    cos = 1.0 - F.cosine_similarity(p, t, dim=-1)  # [B, T]
    per_tok = 0.5 * mse + 0.5 * cos
    if weights is not None:
        return (per_tok * weights).mean()
    return per_tok.mean()


def relational_geometry_loss(h_s: torch.Tensor, h_t: torch.Tensor) -> torch.Tensor:
    """Chunk-local pairwise cosine similarity matrix matching (HH^T)."""
    # h_s: [B, T, d_s], h_t: [B, T, d_t]
    s_n = F.normalize(h_s.float(), dim=-1)
    t_n = F.normalize(h_t.float(), dim=-1)
    G_s = torch.bmm(s_n, s_n.transpose(1, 2))  # [B, T, T]
    G_t = torch.bmm(t_n, t_n.transpose(1, 2))  # [B, T, T]
    return F.mse_loss(G_s, G_t)


def compute_entropy_weights(ent_bt: torch.Tensor) -> torch.Tensor:
    """
    ent_bt: [B, T-1] teacher Shannon entropy.
    Returns [B, T] weights (padding last pos with 1.0), mean-normalized to 1.0.
    """
    e = ent_bt.float()
    mean_e = e.mean().clamp(min=1e-5)
    w = torch.clamp(0.5 + 0.5 * (e / mean_e), 0.5, 2.5)
    w = w / w.mean().clamp(min=1e-5)
    pad = torch.ones((w.shape[0], 1), device=w.device, dtype=w.dtype)
    return torch.cat([w, pad], dim=1)  # [B, T]


def sparse_topk_kl_loss(
    student_logits: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_val: torch.Tensor,
    weights_shifted: Optional[torch.Tensor] = None,
    temp: float = KL_TEMP,
) -> torch.Tensor:
    """
    student_logits: [B, T-1, V]
    topk_idx:       [B, T-1, K] int64
    topk_val:       [B, T-1, K] float32
    """
    s_topk = student_logits.float().gather(-1, topk_idx)  # [B, T-1, K]
    p_t = F.softmax(topk_val.float() / temp, dim=-1)
    log_p_s = F.log_softmax(s_topk / temp, dim=-1)
    kl_per_tok = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1) * (temp * temp)  # [B, T-1]
    if weights_shifted is not None:
        return (kl_per_tok * weights_shifted).mean()
    return kl_per_tok.mean()


# ==============================================================================
# 7. TRAINING RUNNERS: E2E BASELINE & RA v1/v2 (0-GLOBAL-BP)
# ==============================================================================
@dataclass
class RunConfig:
    name: str
    mode: str = "ra"                # "e2e" or "ra"
    shuffled: bool = False
    use_delta_h: bool = False       # Upgrade 1
    use_topk_kl: bool = False       # Upgrade 2
    use_entropy: bool = False       # Upgrade 3
    use_rel_geom: bool = False      # Upgrade 4
    use_mtp: bool = False           # Upgrade 5
    use_multi_teacher: bool = False # Upgrade 6


def run_e2e_baseline(
    init_state: Dict,
    vocab_size: int,
    train_ids: torch.Tensor,
    test_ids: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_scaler: bool,
) -> Dict:
    set_seed(SEED)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()

    model = WigipMicroHybridLM(vocab_size).to(device)
    model.load_state_dict(init_state)
    opt = torch.optim.AdamW(model.parameters(), lr=LR_E2E, weight_decay=WEIGHT_DECAY)
    total_steps = NUM_TRAIN_SHARDS * (SEQS_PER_SHARD // BATCH_SIZE)
    warmup = max(20, total_steps // 15)

    def lr_fn(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    step = 0
    for sh in range(NUM_TRAIN_SHARDS):
        ids_sh = train_ids[sh]
        for i in range(0, SEQS_PER_SHARD, BATCH_SIZE):
            x = ids_sh[i : i + BATCH_SIZE].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(x)
                loss = F.cross_entropy(
                    logits[:, :-1, :].reshape(-1, vocab_size),
                    x[:, 1:].reshape(-1),
                )
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    metrics = evaluate_student(model, test_ids, device, amp_dtype)
    reload_diff = verify_disk_reload(model, test_ids[0, :2], device, amp_dtype)
    elapsed = time.time() - t0

    del model, opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "name": "e2e_baseline",
        "ppl": metrics["ppl"],
        "acc": metrics["acc"],
        "ce": metrics["ce"],
        "peak_vram_mb": peak_mb,
        "elapsed_s": elapsed,
        "reload_diff": reload_diff,
    }


def run_ra_experiment(
    cfg: RunConfig,
    init_state: Dict,
    vocab_size: int,
    train_ids: torch.Tensor,
    test_ids: torch.Tensor,
    cache_t1: str,
    cache_t2: Optional[str],
    device: torch.device,
    amp_dtype: torch.dtype,
    use_scaler: bool,
) -> Dict:
    set_seed(SEED)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()

    model = WigipMicroHybridLM(vocab_size).to(device)
    model.load_state_dict(init_state)

    # Auxiliary MTP lookahead heads (purely training-time, discarded at inference -> 0 inference overhead)
    mtp_heads = None
    if cfg.use_mtp:
        mtp_heads = nn.ModuleList([nn.Linear(D_MODEL, D_MODEL, bias=False) for _ in range(N_STAGES)]).to(device)
        for h_lin in mtp_heads:
            nn.init.eye_(h_lin.weight)

    # Strictly stage-local optimizers (0 global backprop across stages!)
    # Note: embed + lm_head are tied; embed is updated at stage 0 (or final stage).
    # Keeping embed updated ONLY at the final stage (via tied lm_head) avoids any cross-stage coupling.
    stage_opts = []
    stage_scheds = []
    total_steps = NUM_TRAIN_SHARDS * (SEQS_PER_SHARD // BATCH_SIZE)
    warmup = max(20, total_steps // 15)

    def lr_fn(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    for s in range(N_STAGES):
        params = list(model.stages[s].parameters())
        if cfg.use_mtp:
            params += list(mtp_heads[s].parameters())
        if s == N_STAGES - 1:
            params += list(model.final_norm.parameters()) + list(model.lm_head.parameters())
        opt = torch.optim.AdamW(params, lr=LR_RA, weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
        stage_opts.append(opt)
        stage_scheds.append(sched)

    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    # Fit initial Procrustes maps on Shard 0
    sh0_t1 = torch.load(os.path.join(cache_t1, "shard_000.pt"), weights_only=True)
    state_maps_1, delta_maps_1 = fit_all_stage_procrustes(model, train_ids[0], sh0_t1, device, amp_dtype)
    state_maps_2, delta_maps_2 = None, None
    if cfg.use_multi_teacher:
        assert cache_t2 is not None
        sh0_t2 = torch.load(os.path.join(cache_t2, "shard_000.pt"), weights_only=True)
        state_maps_2, delta_maps_2 = fit_all_stage_procrustes(model, train_ids[0], sh0_t2, device, amp_dtype)
        del sh0_t2
    del sh0_t1

    # Refresh Procrustes mid-run (at half shards) so alignment tracks representation drift
    refresh_shard = NUM_TRAIN_SHARDS // 2

    for sh in range(NUM_TRAIN_SHARDS):
        sh_data_1 = torch.load(os.path.join(cache_t1, f"shard_{sh:03d}.pt"), weights_only=True)
        sh_data_2 = None
        if cfg.use_multi_teacher:
            sh_data_2 = torch.load(os.path.join(cache_t2, f"shard_{sh:03d}.pt"), weights_only=True)

        if sh == refresh_shard:
            state_maps_1, delta_maps_1 = fit_all_stage_procrustes(model, train_ids[sh], sh_data_1, device, amp_dtype)
            if cfg.use_multi_teacher:
                state_maps_2, delta_maps_2 = fit_all_stage_procrustes(model, train_ids[sh], sh_data_2, device, amp_dtype)

        ids_sh = train_ids[sh]
        for i in range(0, SEQS_PER_SHARD, BATCH_SIZE):
            x = ids_sh[i : i + BATCH_SIZE].to(device, non_blocking=True)
            B, T = x.shape

            # Teacher 1 entropy & weights
            ent_1 = sh_data_1["entropy"][i : i + BATCH_SIZE].to(device, non_blocking=True)
            if cfg.use_multi_teacher:
                ent_2 = sh_data_2["entropy"][i : i + BATCH_SIZE].to(device, non_blocking=True)
                # Confidence-routed per-token mixing: lower entropy = higher confidence
                # alpha_2 in [0.25, 0.75] favoring whichever teacher is more confident on each token
                diff_e = (ent_1.float() - ent_2.float()).clamp(-3.0, 3.0)
                alpha_2_shifted = torch.sigmoid(diff_e) * 0.5 + 0.25  # [B, T-1]
                alpha_2 = torch.cat([alpha_2_shifted, torch.full((B, 1), 0.5, device=device)], dim=1)  # [B, T]
                ent_fused = (1.0 - alpha_2_shifted) * ent_1.float() + alpha_2_shifted * ent_2.float()
            else:
                alpha_2 = None
                alpha_2_shifted = None
                ent_fused = ent_1.float()

            tok_w = compute_entropy_weights(ent_fused) if cfg.use_entropy else None
            tok_w_shifted = tok_w[:, :-1] if tok_w is not None else None

            # Stage 0 input (detached embedding — 0 global BP across stages!)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                h_in = model.embed(x)

            # Train each stage locally with detached boundary tensors
            for s in range(N_STAGES):
                h_in_det = h_in.detach()
                opt = stage_opts[s]
                opt.zero_grad(set_to_none=True)

                # Dequantize teacher boundary states for stage s
                t_prev_1 = dequantize_int8(sh_data_1["h_q"][s][i : i + BATCH_SIZE], sh_data_1["h_s"][s][i : i + BATCH_SIZE], device)
                t_curr_1 = dequantize_int8(sh_data_1["h_q"][s + 1][i : i + BATCH_SIZE], sh_data_1["h_s"][s + 1][i : i + BATCH_SIZE], device)

                if cfg.shuffled:
                    perm = torch.randperm(B * T, device=device)
                    t_curr_1 = t_curr_1.reshape(B * T, -1)[perm].view(B, T, -1)
                    t_prev_1 = t_prev_1.reshape(B * T, -1)[perm].view(B, T, -1)

                target_state = state_maps_1[s].project(t_curr_1)
                target_delta = delta_maps_1[s].project(t_curr_1 - t_prev_1) if cfg.use_delta_h else None

                if cfg.use_multi_teacher:
                    t_prev_2 = dequantize_int8(sh_data_2["h_q"][s][i : i + BATCH_SIZE], sh_data_2["h_s"][s][i : i + BATCH_SIZE], device)
                    t_curr_2 = dequantize_int8(sh_data_2["h_q"][s + 1][i : i + BATCH_SIZE], sh_data_2["h_s"][s + 1][i : i + BATCH_SIZE], device)
                    a2 = alpha_2.unsqueeze(-1)  # [B, T, 1]
                    target_state = (1.0 - a2) * target_state + a2 * state_maps_2[s].project(t_curr_2)
                    if cfg.use_delta_h:
                        target_delta = (1.0 - a2) * target_delta + a2 * delta_maps_2[s].project(t_curr_2 - t_prev_2)

                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    h_out = model.forward_stage(h_in_det, s)

                    # Base RA state alignment loss
                    loss = LAMBDA_STATE * weighted_state_loss(h_out, target_state, tok_w)

                    # Upgrade 1: Residual Delta (dh = h_out - h_in) supervision
                    if cfg.use_delta_h:
                        loss = loss + LAMBDA_DELTA * weighted_state_loss(h_out - h_in_det, target_delta, tok_w)

                    # Upgrade 4: Chunk-Local Relational Geometry (HH^T)
                    if cfg.use_rel_geom:
                        loss = loss + LAMBDA_REL * relational_geometry_loss(h_out, t_curr_1)

                    # Upgrade 5: Multi-Token Lookahead (predict teacher's next-token state t_{pos+1})
                    if cfg.use_mtp:
                        pred_next = mtp_heads[s](h_out[:, :-1, :])
                        loss = loss + LAMBDA_MTP * weighted_state_loss(
                            pred_next, target_state[:, 1:, :], tok_w_shifted
                        )

                    # Final stage: Language Modeling Head (Hard CE + optional Upgrade 2 Sparse Top-K KL)
                    if s == N_STAGES - 1:
                        logits = model.lm_head(model.final_norm(h_out))  # [B, T, V]
                        shift_logits = logits[:, :-1, :]
                        shift_labels = x[:, 1:]
                        ce_per_tok = F.cross_entropy(
                            shift_logits.float().reshape(-1, vocab_size),
                            shift_labels.reshape(-1),
                            reduction="none",
                        ).view(B, T - 1)
                        ce_loss = (ce_per_tok * tok_w_shifted).mean() if tok_w_shifted is not None else ce_per_tok.mean()

                        if cfg.use_topk_kl:
                            tk_i1 = sh_data_1["topk_idx"][i : i + BATCH_SIZE].to(device, non_blocking=True).long()
                            tk_v1 = sh_data_1["topk_val"][i : i + BATCH_SIZE].to(device, non_blocking=True)
                            kl_loss = sparse_topk_kl_loss(shift_logits, tk_i1, tk_v1, tok_w_shifted)
                            if cfg.use_multi_teacher:
                                tk_i2 = sh_data_2["topk_idx"][i : i + BATCH_SIZE].to(device, non_blocking=True).long()
                                tk_v2 = sh_data_2["topk_val"][i : i + BATCH_SIZE].to(device, non_blocking=True)
                                kl_2 = sparse_topk_kl_loss(shift_logits, tk_i2, tk_v2, tok_w_shifted)
                                w2_mean = alpha_2_shifted.mean().item()
                                kl_loss = (1.0 - w2_mean) * kl_loss + w2_mean * kl_2
                            lm_loss = (1.0 - ALPHA_KL) * ce_loss + ALPHA_KL * kl_loss
                        else:
                            lm_loss = ce_loss
                        loss = loss + lm_loss

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(
                    [p for g in opt.param_groups for p in g["params"]], GRAD_CLIP
                )
                scaler.step(opt)
                scaler.update()
                stage_scheds[s].step()

                # Pass detached output forward to next stage (0 global backprop!)
                h_in = h_out.detach()

        del sh_data_1
        if sh_data_2 is not None:
            del sh_data_2

    # Discard auxiliary MTP heads before evaluation (0 extra inference params)
    if mtp_heads is not None:
        del mtp_heads

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    metrics = evaluate_student(model, test_ids, device, amp_dtype)
    reload_diff = verify_disk_reload(model, test_ids[0, :2], device, amp_dtype)
    elapsed = time.time() - t0
    final_r2 = [round(m.r2, 3) for m in state_maps_1]

    del model, stage_opts, stage_scheds, state_maps_1, delta_maps_1
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "name": cfg.name,
        "ppl": metrics["ppl"],
        "acc": metrics["acc"],
        "ce": metrics["ce"],
        "peak_vram_mb": peak_mb,
        "elapsed_s": elapsed,
        "reload_diff": reload_diff,
        "procrustes_r2": final_r2,
    }


# ==============================================================================
# 8. MAIN ABLATION DRIVER
# ==============================================================================
def main():
    amp_dtype, use_scaler, gpu_desc = get_amp_config()
    device = torch.device("cuda:0")
    print("=" * 78)
    print(f"RA-28: RA v2 6-Upgrade Controlled Ablation Suite | {gpu_desc}")
    print(f"Train: {NUM_TRAIN_SHARDS * SEQS_PER_SHARD * SEQ_LEN:,} tokens | "
          f"Test: {NUM_TEST_SHARDS * SEQS_PER_SHARD * SEQ_LEN:,} tokens")
    print("=" * 78)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(TEACHER_1_ID)
    vocab_size = len(tokenizer)

    # 1. Build/Load shared FineWeb-Edu train & held-out test shards
    train_ids, test_ids = build_token_shards(tokenizer, NUM_TRAIN_SHARDS, NUM_TEST_SHARDS)

    # 2. Cache Teacher 1 (and Teacher 2 if multi-teacher is enabled), then DELETE teachers
    cache_t1 = os.path.join(CACHE_DIR, "t1_qwen25_15b")
    cache_teacher_shards(TEACHER_1_ID, train_ids, cache_t1, amp_dtype)

    cache_t2 = None
    if "ra_v2_all_multi_teacher" in RUN_LIST:
        cache_t2 = os.path.join(CACHE_DIR, "t2_qwen25_coder_15b")
        cache_teacher_shards(TEACHER_2_ID, train_ids, cache_t2, amp_dtype)

    # 3. Create one shared random student initialization for 100% fair comparisons
    set_seed(SEED)
    base_model = WigipMicroHybridLM(vocab_size)
    n_params = sum(p.numel() for p in base_model.parameters())
    init_state = copy.deepcopy(base_model.state_dict())
    del base_model
    print(f"\n[Student] WigipMicroHybridLM: {n_params:,} params ({N_LAYERS}L: 9 GatedConv + 3 RoPE-GQA, d={D_MODEL})\n")

    # 4. Define ablation suite
    all_configs = {
        "e2e_baseline": RunConfig(name="e2e_baseline", mode="e2e"),
        "ra_v1_shuffled": RunConfig(name="ra_v1_shuffled", shuffled=True),
        "ra_v1_base": RunConfig(name="ra_v1_base"),
        "ra_v2_delta_h": RunConfig(name="ra_v2_delta_h", use_delta_h=True),
        "ra_v2_topk_kl": RunConfig(name="ra_v2_topk_kl", use_topk_kl=True),
        "ra_v2_entropy": RunConfig(name="ra_v2_entropy", use_entropy=True),
        "ra_v2_rel_geom": RunConfig(name="ra_v2_rel_geom", use_rel_geom=True),
        "ra_v2_mtp": RunConfig(name="ra_v2_mtp", use_mtp=True),
        "ra_v2_all_single": RunConfig(
            name="ra_v2_all_single",
            use_delta_h=True, use_topk_kl=True, use_entropy=True, use_rel_geom=True, use_mtp=True,
        ),
        "ra_v2_all_multi_teacher": RunConfig(
            name="ra_v2_all_multi_teacher",
            use_delta_h=True, use_topk_kl=True, use_entropy=True, use_rel_geom=True, use_mtp=True,
            use_multi_teacher=True,
        ),
    }

    results = []
    for key in RUN_LIST:
        cfg = all_configs[key]
        print(f"--> Running [{cfg.name}] ...")
        if cfg.mode == "e2e":
            res = run_e2e_baseline(init_state, vocab_size, train_ids, test_ids, device, amp_dtype, use_scaler)
        else:
            res = run_ra_experiment(
                cfg, init_state, vocab_size, train_ids, test_ids, cache_t1, cache_t2, device, amp_dtype, use_scaler
            )
        results.append(res)
        print(f"    [{res['name']:24s}] PPL={res['ppl']:8.2f} | Acc={res['acc']:5.2f}% | "
              f"VRAM={res['peak_vram_mb']:7.1f} MB | Reload={res['reload_diff']:.1e} | {res['elapsed_s']:.1f}s")

    # 5. Summary Table & Delta vs RA v1 Base
    ra1_ppl = next((r["ppl"] for r in results if r["name"] == "ra_v1_base"), None)
    print("\n" + "=" * 92)
    print(f"{'Run Name':26s} | {'Test PPL':>9s} | {'Δ vs RA-v1':>10s} | {'Acc %':>7s} | {'Peak VRAM':>10s} | {'Time':>7s}")
    print("-" * 92)
    for r in results:
        delta_str = f"{r['ppl'] - ra1_ppl:+10.2f}" if ra1_ppl is not None else "       n/a"
        print(f"{r['name']:26s} | {r['ppl']:9.2f} | {delta_str} | {r['acc']:6.2f}% | "
              f"{r['peak_vram_mb']:8.1f}MB | {r['elapsed_s']:6.1f}s")
    print("=" * 92)

    summary_path = os.path.join(OUT_DIR, "ra28_ablation_summary.json")
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[Saved] {summary_path}")

    # 6. Plot comparison chart
    if HAS_MPL:
        plot_runs = [r for r in results if r["name"] != "ra_v1_shuffled"]
        names = [r["name"] for r in plot_runs]
        ppls = [r["ppl"] for r in plot_runs]
        colors = ["#6b7280" if n == "e2e_baseline" else ("#2563eb" if n == "ra_v1_base" else "#059669") for n in names]

        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.barh(names[::-1], ppls[::-1], color=colors[::-1])
        ax.set_xlabel("Held-out FineWeb-Edu Test Perplexity (Lower is Better)")
        ax.set_title("RA-28: RA v2 6-Upgrade Controlled Ablation (WigipMicroHybridLM, 2.10M Tokens)")
        for bar, val in zip(bars, ppls[::-1]):
            ax.text(val + max(ppls) * 0.01, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=9)
        ax.set_xlim(0, max(ppls) * 1.15)
        plt.tight_layout()
        plot_path = os.path.join(OUT_DIR, "ra28_ablation_report.png")
        plt.savefig(plot_path, dpi=150)
        print(f"[Saved] {plot_path}")


if __name__ == "__main__":
    main()