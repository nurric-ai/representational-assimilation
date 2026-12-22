# ==============================================================================
# RA-31: Zero-Redundancy Cascade RA at ~104M Scale (WigipMicro100M on Colab L4)
# Target Hardware: Google Colab NVIDIA L4 (24 GB VRAM, 53 GB RAM, native BF16)
#
# Purpose:
#   Scale Lever #1 (Zero-Redundancy Prefix-Cached Cascade RA) from ~34M up to
#   ~104M parameters (75% backbone: 16 layers = 12 GatedConv + 4 RoPE-GQA,
#   d_model=640, untied emb_dim=256) with exact sliced CE (SLICE_TOKENS=1024)
#   so we see the TRUE backbone VRAM savings, PPL gap, and wall-clock scaling!
#
# Auto-reuses /content/ra30_prog_freeze/cache (0s re-caching wait!).
#
# 5-Way Controlled Comparison (identical init seed & 2.10M FineWeb-Edu tokens):
#   1. e2e_baseline     : Standard E2E backprop (fused AdamW, sliced CE=1024)
#   2. ra_shuffled      : Shuffled-target negative control
#   3. ra_all_active    : Standard simultaneous 0-Global-BP RA (RA-26/27 style)
#   4. ra_cascade_full  : Zero-Redundancy Cascade RA (16 shards per stage)
#   5. ra_cascade_fast  : Budgeted Cascade RA (8 shards S0-S2, 16 shards S3)
#
# Scientific Integrity:
#   - 0 copied teacher weights; 0 teacher tensors at inference.
#   - Strict 0-Global-BP (only 1 stage requires_grad=True per phase in Cascade).
#   - Disk reload max-abs-diff verified (< 1e-4) on every run.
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
TEACHER_ID = "gpt2-large"      # 774M, 36L, d_t=1280, vocab=50,257
DATASET_ID = "HuggingFaceFW/fineweb-edu"
DATASET_SUBSET = "sample-10BT"

SEQ_LEN = 256
SEQS_PER_SHARD = 512           # 131,072 tokens/shard
NUM_TRAIN_SHARDS = 16          # 2,097,152 train tokens (reuses RA-30 cache instantly!)
NUM_TEST_SHARDS = 2            # 262,144 held-out test tokens
BATCH_SIZE = 16                # 4,096 tokens/step -> 32 steps/shard -> 512 steps total
SLICE_TOKENS = 1024            # Keeps lm_head logit VRAM < 0.6 GB -> exposes true backbone VRAM!

# ~104M WigipMicro100M (16 layers = 4 stages x 4 layers: 12 GatedConv + 4 RoPE-GQA)
D_MODEL = 640
D_EMB_BOTTLENECK = 256         # Untied emb+head = 25.7M; 16L backbone = 78.0M (~75% backbone!)
N_LAYERS = 16
N_STAGES = 4                   # 4 layers per stage
N_HEADS = 10                   # head_dim = 64
N_KV_HEADS = 2
CONV_KERNEL = 7
MLP_MULT = 3.0                 # SwiGLU hidden = 1920

LR = 1.0e-3                    # Well-tuned LR for ~104M model at B=16 (4,096 tok/step)
WEIGHT_DECAY = 0.05
GRAD_CLIP = 1.0

WORK_DIR = "/content/ra30_prog_freeze"
CACHE_DIR = os.path.join(WORK_DIR, "cache")
OUT_DIR = "/content/ra31_cascade_100m/outputs"
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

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
# 1. STUDENT ARCHITECTURE: WigipMicro100M (~104M Params, 16L Hybrid)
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


class WigipMicro100M(nn.Module):
    """~104M param staged hybrid student: 4 stages x 4 layers (3 GatedConv + 1 RoPE-GQA each)."""
    def __init__(self, vocab_size: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_stages = N_STAGES
        self.layers_per_stage = N_LAYERS // N_STAGES

        self.tok_emb = nn.Embedding(vocab_size, D_EMB_BOTTLENECK)
        self.emb_up = nn.Linear(D_EMB_BOTTLENECK, D_MODEL, bias=False)

        stages = []
        for s in range(N_STAGES):
            blocks = []
            for l in range(self.layers_per_stage):
                is_attn = (l == self.layers_per_stage - 1)  # 3 Conv + 1 GQA per stage (3:1 ratio!)
                blocks.append(HybridBlock(D_MODEL, is_attn=is_attn))
            stages.append(nn.ModuleList(blocks))
        self.stages = nn.ModuleList(stages)

        self.final_norm = RMSNorm(D_MODEL)
        self.head_down = nn.Linear(D_MODEL, D_EMB_BOTTLENECK, bias=False)
        self.lm_head = nn.Linear(D_EMB_BOTTLENECK, vocab_size, bias=False)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding, nn.Conv1d)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def stage_modules(self, s_idx: int) -> List[nn.Module]:
        mods = []
        if s_idx == 0:
            mods += [self.tok_emb, self.emb_up]
        mods.append(self.stages[s_idx])
        if s_idx == self.n_stages - 1:
            mods += [self.final_norm, self.head_down, self.lm_head]
        return mods

    def stage_params(self, s_idx: int) -> List[nn.Parameter]:
        ps = []
        for m in self.stage_modules(s_idx):
            ps += list(m.parameters())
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
# 2. DATA, UTILITIES, SLICED CE, PROCRUSTES, EVAL
# ==============================================================================
def normalize_repr_amp(h: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(h, (h.shape[-1],), eps=1e-5)


def quantize_int8(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    xf = x.float()
    sc = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    q = torch.clamp(torch.round(xf / sc), -127, 127).to(torch.int8)
    return q.cpu(), sc.to(torch.float16).cpu()


def dequantize_int8_amp(q: torch.Tensor, sc: torch.Tensor, device: torch.device, amp_dtype: torch.dtype) -> torch.Tensor:
    return q.to(device, non_blocking=True).to(amp_dtype) * sc.to(device, non_blocking=True).to(amp_dtype)


def load_or_build_cache(tokenizer, amp_dtype: torch.dtype):
    train_path = os.path.join(CACHE_DIR, "train_ids.pt")
    test_path = os.path.join(CACHE_DIR, "test_ids.pt")
    t_dir = os.path.join(CACHE_DIR, "gpt2_large_targets")
    meta_path = os.path.join(t_dir, "meta.json")

    if os.path.exists(train_path) and os.path.exists(test_path) and os.path.exists(meta_path):
        print(f"[Cache] Reusing existing RA-30 cache at {CACHE_DIR} (0s wait!)")
        return torch.load(train_path, weights_only=True), torch.load(test_path, weights_only=True), t_dir

    # Fallback if running on a fresh runtime
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM
    print(f"[Data] Streaming {DATASET_ID}...")
    ds = load_dataset(DATASET_ID, name=DATASET_SUBSET, split="train", streaming=True)
    total_seqs = (NUM_TRAIN_SHARDS + NUM_TEST_SHARDS) * SEQS_PER_SHARD
    eos = tokenizer.eos_token_id
    buf, seqs = [], []
    for row in ds:
        txt = row.get("text", "")
        if not txt:
            continue
        buf.extend(tokenizer.encode(txt, add_special_tokens=False))
        buf.append(eos)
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

    os.makedirs(t_dir, exist_ok=True)
    print(f"[Cache] Caching frozen teacher {TEACHER_ID}...")
    teacher = AutoModelForCausalLM.from_pretrained(TEACHER_ID, dtype=amp_dtype).cuda()
    teacher.eval()
    n_t = teacher.config.n_layer
    b_idxs = [round((s + 1) * n_t / N_STAGES) for s in range(N_STAGES - 1)]
    with torch.no_grad():
        for sh in range(NUM_TRAIN_SHARDS):
            ids_sh = train_ids[sh]
            qs = [[] for _ in range(N_STAGES - 1)]
            scs = [[] for _ in range(N_STAGES - 1)]
            for i in range(0, SEQS_PER_SHARD, 16):
                x = ids_sh[i : i + 16].cuda(non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = teacher(input_ids=x, output_hidden_states=True, use_cache=False)
                for bi, li in enumerate(b_idxs):
                    q, sc = quantize_int8(F.layer_norm(out.hidden_states[li].float(), (out.hidden_states[li].shape[-1],), eps=1e-5))
                    qs[bi].append(q)
                    scs[bi].append(sc)
            torch.save(
                {"h_q": [torch.cat(qs[bi], 0) for bi in range(N_STAGES - 1)],
                 "h_s": [torch.cat(scs[bi], 0) for bi in range(N_STAGES - 1)]},
                os.path.join(t_dir, f"shard_{sh:03d}.pt"),
            )
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    with open(meta_path, "w") as f:
        json.dump({"teacher": TEACHER_ID, "boundaries": b_idxs, "n_shards": NUM_TRAIN_SHARDS}, f)
    return train_ids, test_ids, t_dir


def sliced_ce_backward(
    h_bot: torch.Tensor,
    targets: torch.Tensor,
    lm_head: nn.Linear,
    amp_dtype: torch.dtype,
    scaler: Optional[torch.amp.GradScaler] = None,
    slice_tokens: int = SLICE_TOKENS,
) -> float:
    h_flat = h_bot[:, :-1, :].reshape(-1, h_bot.shape[-1])
    y_flat = targets[:, 1:].reshape(-1)
    n_tok = h_flat.shape[0]
    h_det = h_flat.detach().requires_grad_(True)
    total_loss = 0.0
    for i in range(0, n_tok, slice_tokens):
        hs = h_det[i : i + slice_tokens]
        ys = y_flat[i : i + slice_tokens]
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits_s = lm_head(hs)
        loss_s = F.cross_entropy(logits_s.float(), ys, reduction="sum") / n_tok
        total_loss += float(loss_s.detach().item())
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss_s).backward()
        else:
            loss_s.backward()
    h_flat.backward(h_det.grad)
    return total_loss


@dataclass
class S2TProcrustes:
    Q: torch.Tensor
    mu_s: torch.Tensor
    mu_t: torch.Tensor
    r2: float

    def map_student(self, s_norm: torch.Tensor) -> torch.Tensor:
        return (s_norm - self.mu_s) @ self.Q + self.mu_t


@torch.no_grad()
def fit_procrustes_from_inputs(
    model: WigipMicro100M,
    stage_idx: int,
    stage_in_sh: torch.Tensor,
    t_q_sh: torch.Tensor,
    t_s_sh: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype,
    n_calib: int = 32,
) -> S2TProcrustes:
    model.eval()
    sub_in = stage_in_sh[:n_calib].to(device)
    s_outs = []
    for i in range(0, n_calib, 16):
        x = sub_in[i : i + 16]
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            h = model.forward_stage(x, stage_idx)
            s_outs.append(F.layer_norm(h.float(), (h.shape[-1],), eps=1e-5).reshape(-1, D_MODEL).cpu())
    S = torch.cat(s_outs, 0)
    T = (t_q_sh[:n_calib].float() * t_s_sh[:n_calib].float()).reshape(-1, t_q_sh.shape[-1])
    idx = torch.linspace(0, S.shape[0] - 1, steps=min(4096, S.shape[0])).long()
    S_sub, T_sub = S[idx].to(device).float(), T[idx].to(device).float()
    mu_s, mu_t = S_sub.mean(0, keepdim=True), T_sub.mean(0, keepdim=True)
    Sc, Tc = S_sub - mu_s, T_sub - mu_t
    U, _, Vt = torch.linalg.svd(Sc.T @ Tc, full_matrices=False)
    Q = (U @ Vt).contiguous()
    pred = Sc @ Q + mu_t
    r2 = 1.0 - ((T_sub - pred).pow(2).sum().item() / (Tc.pow(2).sum().item() + 1e-8))
    model.train()
    return S2TProcrustes(Q=Q.to(amp_dtype), mu_s=mu_s.to(amp_dtype), mu_t=mu_t.to(amp_dtype), r2=r2)


@torch.no_grad()
def fit_procrustes_full_prefix(
    model: WigipMicro100M,
    stage_idx: int,
    ids_sh: torch.Tensor,
    t_q_sh: torch.Tensor,
    t_s_sh: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype,
    n_calib: int = 32,
) -> S2TProcrustes:
    model.eval()
    sub = ids_sh[:n_calib].to(device)
    s_outs = []
    for i in range(0, n_calib, 16):
        h = sub[i : i + 16]
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            for s in range(stage_idx + 1):
                h = model.forward_stage(h, s)
            s_outs.append(F.layer_norm(h.float(), (h.shape[-1],), eps=1e-5).reshape(-1, D_MODEL).cpu())
    S = torch.cat(s_outs, 0)
    T = (t_q_sh[:n_calib].float() * t_s_sh[:n_calib].float()).reshape(-1, t_q_sh.shape[-1])
    idx = torch.linspace(0, S.shape[0] - 1, steps=min(4096, S.shape[0])).long()
    S_sub, T_sub = S[idx].to(device).float(), T[idx].to(device).float()
    mu_s, mu_t = S_sub.mean(0, keepdim=True), T_sub.mean(0, keepdim=True)
    Sc, Tc = S_sub - mu_s, T_sub - mu_t
    U, _, Vt = torch.linalg.svd(Sc.T @ Tc, full_matrices=False)
    Q = (U @ Vt).contiguous()
    pred = Sc @ Q + mu_t
    r2 = 1.0 - ((T_sub - pred).pow(2).sum().item() / (Tc.pow(2).sum().item() + 1e-8))
    model.train()
    return S2TProcrustes(Q=Q.to(amp_dtype), mu_s=mu_s.to(amp_dtype), mu_t=mu_t.to(amp_dtype), r2=r2)


@torch.no_grad()
def evaluate_student(model: WigipMicro100M, test_ids: torch.Tensor, device: torch.device, amp_dtype: torch.dtype):
    model.to(device).eval()
    total_nll, total_corr, total_tok = 0.0, 0, 0
    flat = test_ids.reshape(-1, SEQ_LEN)
    for i in range(0, flat.shape[0], 16):
        x = flat[i : i + 16].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = model(x)
        sl = logits[:, :-1, :].float()
        y = x[:, 1:]
        total_nll += F.cross_entropy(sl.reshape(-1, sl.size(-1)), y.reshape(-1), reduction="sum").item()
        total_corr += (sl.argmax(-1) == y).sum().item()
        total_tok += y.numel()
    ce = total_nll / total_tok
    model.train()
    return {"ce": ce, "ppl": math.exp(min(ce, 20.0)), "acc": 100.0 * total_corr / total_tok}


@torch.no_grad()
def verify_disk_reload(model: WigipMicro100M, sample_ids: torch.Tensor, device: torch.device, amp_dtype: torch.dtype) -> float:
    p = os.path.join(OUT_DIR, "_reload_check.pt")
    model.to(device).eval()
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        b = model(sample_ids.to(device)).float().cpu()
    torch.save(model.state_dict(), p)
    fresh = WigipMicro100M(model.vocab_size).to(device)
    fresh.load_state_dict(torch.load(p, weights_only=True))
    fresh.eval()
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        a = fresh(sample_ids.to(device)).float().cpu()
    diff = (b - a).abs().max().item()
    del fresh
    os.remove(p)
    return diff


def make_sched(opt, total_steps: int):
    warmup = max(15, total_steps // 15)
    def fn(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(opt, fn)


# ==============================================================================
# 3. RUNNERS: E2E vs SIMULTANEOUS RA vs ZERO-REDUNDANCY CASCADE RA (104M)
# ==============================================================================
def run_e2e(init_state, vocab_size, train_ids, test_ids, device, amp_dtype, use_scaler):
    set_seed(SEED)
    torch.cuda.reset_peak_memory_stats(device)
    model = WigipMicro100M(vocab_size).to(device)
    model.load_state_dict(init_state)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, fused=True)
    steps_per_shard = SEQS_PER_SHARD // BATCH_SIZE
    sched = make_sched(opt, NUM_TRAIN_SHARDS * steps_per_shard)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    torch.cuda.synchronize()
    t0 = time.time()
    for sh in range(NUM_TRAIN_SHARDS):
        ids_gpu = train_ids[sh].to(device, non_blocking=True)
        for i in range(0, SEQS_PER_SHARD, BATCH_SIZE):
            x = ids_gpu[i : i + BATCH_SIZE]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                h_bot = model.forward_hidden(x)
            sliced_ce_backward(h_bot, x, model.lm_head, amp_dtype, scaler)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(opt)
            scaler.update()
            sched.step()
        del ids_gpu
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
        "name": "e2e_baseline",
        "ppl": m["ppl"], "acc": m["acc"],
        "train_s": elapsed, "tok_s": toks / elapsed,
        "peak_vram_mb": peak_mb, "reload_diff": rd,
    }


def run_ra_all_active(name, init_state, vocab_size, train_ids, test_ids, ram_q, ram_s, device, amp_dtype, use_scaler, shuffled=False):
    set_seed(SEED)
    torch.cuda.reset_peak_memory_stats(device)
    model = WigipMicro100M(vocab_size).to(device)
    model.load_state_dict(init_state)
    steps_per_shard = SEQS_PER_SHARD // BATCH_SIZE
    opts = [torch.optim.AdamW(model.stage_params(s), lr=LR, weight_decay=WEIGHT_DECAY, fused=True) for s in range(N_STAGES)]
    scheds = [make_sched(o, NUM_TRAIN_SHARDS * steps_per_shard) for o in opts]
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    pmaps = {s: fit_procrustes_full_prefix(model, s, train_ids[0], ram_q[s][0], ram_s[s][0], device, amp_dtype) for s in range(N_STAGES - 1)}

    torch.cuda.synchronize()
    t0 = time.time()
    for sh in range(NUM_TRAIN_SHARDS):
        if sh == NUM_TRAIN_SHARDS // 2:
            pmaps = {s: fit_procrustes_full_prefix(model, s, train_ids[sh], ram_q[s][sh], ram_s[s][sh], device, amp_dtype) for s in range(N_STAGES - 1)}
        ids_gpu = train_ids[sh].to(device, non_blocking=True)
        t_gpu = {s: dequantize_int8_amp(ram_q[s][sh], ram_s[s][sh], device, amp_dtype) for s in range(N_STAGES - 1)}

        for i in range(0, SEQS_PER_SHARD, BATCH_SIZE):
            x = ids_gpu[i : i + BATCH_SIZE]
            h = x
            for s in range(N_STAGES):
                opts[s].zero_grad(set_to_none=True)
                if s > 0:
                    h = h.detach()
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    h_out = model.forward_stage(h, s)
                    if s < N_STAGES - 1:
                        t_tgt = t_gpu[s][i : i + BATCH_SIZE]
                        if shuffled:
                            B, T, D = t_tgt.shape
                            perm = torch.randperm(B * T, device=device)
                            t_tgt = t_tgt.reshape(B * T, D)[perm].view(B, T, D)
                        pred_t = pmaps[s].map_student(normalize_repr_amp(h_out))
                        loss = 0.5 * F.mse_loss(pred_t, t_tgt) + 0.5 * (1.0 - F.cosine_similarity(pred_t, t_tgt, dim=-1).mean())
                if s < N_STAGES - 1:
                    scaler.scale(loss).backward()
                else:
                    sliced_ce_backward(h_out, x, model.lm_head, amp_dtype, scaler)
                scaler.unscale_(opts[s])
                torch.nn.utils.clip_grad_norm_(model.stage_params(s), GRAD_CLIP)
                scaler.step(opts[s])
                scaler.update()
                scheds[s].step()
                h = h_out.detach()
        del ids_gpu, t_gpu
    torch.cuda.synchronize()
    elapsed = time.time() - t0

    r2_final = [round(fit_procrustes_full_prefix(model, s, train_ids[-1], ram_q[s][-1], ram_s[s][-1], device, amp_dtype).r2, 3) for s in range(N_STAGES - 1)]
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    m = evaluate_student(model, test_ids, device, amp_dtype)
    rd = verify_disk_reload(model, test_ids[0, :2], device, amp_dtype)
    toks = NUM_TRAIN_SHARDS * SEQS_PER_SHARD * SEQ_LEN
    del model, opts, scheds, pmaps
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "name": name,
        "ppl": m["ppl"], "acc": m["acc"],
        "train_s": elapsed, "tok_s": toks / elapsed,
        "peak_vram_mb": peak_mb, "reload_diff": rd, "r2": r2_final,
    }


def run_cascade_100m(
    name: str,
    init_state,
    vocab_size: int,
    train_ids: torch.Tensor,
    test_ids: torch.Tensor,
    ram_q: List[List[torch.Tensor]],
    ram_s: List[List[torch.Tensor]],
    device: torch.device,
    amp_dtype: torch.dtype,
    use_scaler: bool,
    shards_per_stage: List[int],
):
    """
    True 1-Stage-on-GPU Cascade RA:
      - Inactive stages sit on CPU RAM (NOT GPU!), so ONLY the active stage's
        weights (~25M), activations, and optimizer ever touch GPU VRAM!
      - Reusable CPU BF16 prefix handoff buffer (~2.68 GB RAM) eliminates
        100% of redundant prefix forward passes.
    """
    set_seed(SEED)
    torch.cuda.reset_peak_memory_stats(device)
    model = WigipMicro100M(vocab_size)  # Keep whole model on CPU; move ONLY active stage to GPU!
    model.load_state_dict(init_state)

    for p in model.parameters():
        p.requires_grad_(False)

    steps_per_shard = SEQS_PER_SHARD // BATCH_SIZE
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    h_handoff = torch.empty((NUM_TRAIN_SHARDS, SEQS_PER_SHARD, SEQ_LEN, D_MODEL), dtype=amp_dtype, pin_memory=True)

    phase_times, handoff_times, r2_after_phase = [], [], []

    torch.cuda.synchronize()
    t_total_start = time.time()

    for s in range(N_STAGES):
        torch.cuda.synchronize()
        t_ph = time.time()
        n_sh = shards_per_stage[s]

        # Move ONLY stage s onto GPU!
        for mod in model.stage_modules(s):
            mod.to(device)
        s_params = model.stage_params(s)
        for p in s_params:
            p.requires_grad_(True)

        opt = torch.optim.AdamW(s_params, lr=LR, weight_decay=WEIGHT_DECAY, fused=True)
        sched = make_sched(opt, n_sh * steps_per_shard)

        pmap = None
        if s < N_STAGES - 1:
            in_sh0 = train_ids[0] if s == 0 else h_handoff[0]
            pmap = fit_procrustes_from_inputs(model, s, in_sh0, ram_q[s][0], ram_s[s][0], device, amp_dtype)

        for sh in range(n_sh):
            if s < N_STAGES - 1 and sh == n_sh // 2:
                in_mid = train_ids[sh] if s == 0 else h_handoff[sh]
                pmap = fit_procrustes_from_inputs(model, s, in_mid, ram_q[s][sh], ram_s[s][sh], device, amp_dtype)

            in_gpu = (train_ids[sh] if s == 0 else h_handoff[sh]).to(device, non_blocking=True)
            t_gpu = dequantize_int8_amp(ram_q[s][sh], ram_s[s][sh], device, amp_dtype) if s < N_STAGES - 1 else None
            y_gpu = train_ids[sh].to(device, non_blocking=True) if s == N_STAGES - 1 else None

            for i in range(0, SEQS_PER_SHARD, BATCH_SIZE):
                x_in = in_gpu[i : i + BATCH_SIZE]
                opt.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    h_out = model.forward_stage(x_in, s)
                    if s < N_STAGES - 1:
                        t_tgt = t_gpu[i : i + BATCH_SIZE]
                        pred_t = pmap.map_student(normalize_repr_amp(h_out))
                        loss = 0.5 * F.mse_loss(pred_t, t_tgt) + 0.5 * (1.0 - F.cosine_similarity(pred_t, t_tgt, dim=-1).mean())

                if s < N_STAGES - 1:
                    scaler.scale(loss).backward()
                else:
                    sliced_ce_backward(h_out, y_gpu[i : i + BATCH_SIZE], model.lm_head, amp_dtype, scaler)

                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(s_params, GRAD_CLIP)
                scaler.step(opt)
                scaler.update()
                sched.step()

            del in_gpu, t_gpu, y_gpu

        # Freeze stage s & immediately free its optimizer VRAM!
        for p in s_params:
            p.requires_grad_(False)
            p.grad = None
        del opt, sched, pmap
        torch.cuda.synchronize()
        phase_times.append(round(time.time() - t_ph, 2))

        # Prefix Handoff Pass BEFORE moving stage s back to CPU!
        if s < N_STAGES - 1:
            t_ho = time.time()
            in_eval = train_ids[n_sh - 1] if s == 0 else h_handoff[n_sh - 1]
            r2_val = fit_procrustes_from_inputs(model, s, in_eval, ram_q[s][n_sh - 1], ram_s[s][n_sh - 1], device, amp_dtype).r2
            r2_after_phase.append(round(r2_val, 3))

            needed_shards = max(shards_per_stage[s + 1 :])
            model.eval()
            with torch.no_grad():
                for sh in range(needed_shards):
                    src = (train_ids[sh] if s == 0 else h_handoff[sh]).to(device, non_blocking=True)
                    out_chunks = []
                    for i in range(0, SEQS_PER_SHARD, 64):
                        with torch.amp.autocast("cuda", dtype=amp_dtype):
                            out_chunks.append(model.forward_stage(src[i : i + 64], s).to(amp_dtype))
                    h_handoff[sh].copy_(torch.cat(out_chunks, dim=0), non_blocking=True)
                    del src, out_chunks
            model.train()
            torch.cuda.synchronize()
            handoff_times.append(round(time.time() - t_ho, 2))

        # Offload frozen stage s weights back to CPU so next stage gets clean GPU!
        for mod in model.stage_modules(s):
            mod.to("cpu")
        torch.cuda.empty_cache()

    elapsed = time.time() - t_total_start
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    m = evaluate_student(model, test_ids, device, amp_dtype)
    rd = verify_disk_reload(model, test_ids[0, :2], device, amp_dtype)
    toks = NUM_TRAIN_SHARDS * SEQS_PER_SHARD * SEQ_LEN

    del model, h_handoff
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "name": name,
        "ppl": m["ppl"], "acc": m["acc"],
        "train_s": elapsed, "tok_s": toks / elapsed,
        "peak_vram_mb": peak_mb, "reload_diff": rd,
        "r2": r2_after_phase, "phase_s": phase_times, "handoff_s": handoff_times,
    }


# ==============================================================================
# 4. MAIN
# ==============================================================================
def main():
    amp_dtype, use_scaler, gpu_desc = get_amp_config()
    device = torch.device("cuda:0")
    print("=" * 94)
    print(f"RA-31: Zero-Redundancy Cascade RA at ~104M Scale | {gpu_desc}")
    print("=" * 94)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(TEACHER_ID)
    vocab_size = len(tokenizer)

    train_ids, test_ids, t_dir = load_or_build_cache(tokenizer, amp_dtype)

    t_load = time.time()
    ram_q = [[] for _ in range(N_STAGES - 1)]
    ram_s = [[] for _ in range(N_STAGES - 1)]
    for sh in range(NUM_TRAIN_SHARDS):
        d = torch.load(os.path.join(t_dir, f"shard_{sh:03d}.pt"), weights_only=True)
        for s in range(N_STAGES - 1):
            ram_q[s].append(d["h_q"][s])
            ram_s[s].append(d["h_s"][s])
    print(f"[Cache] Pre-loaded 16 INT8 teacher shards into CPU RAM in {time.time() - t_load:.1f}s")

    set_seed(SEED)
    base = WigipMicro100M(vocab_size)
    n_params = sum(p.numel() for p in base.parameters())
    n_backbone = n_params - (base.tok_emb.weight.numel() + base.lm_head.weight.numel())
    init_state = copy.deepcopy(base.state_dict())
    del base
    print(f"[Student] WigipMicro100M: {n_params:,} total params ({n_backbone:,} backbone = {100*n_backbone/n_params:.1f}%)\n")

    runs = [
        ("e2e_baseline", lambda: run_e2e(init_state, vocab_size, train_ids, test_ids, device, amp_dtype, use_scaler)),
        ("ra_shuffled", lambda: run_ra_all_active(
            "ra_shuffled", init_state, vocab_size, train_ids, test_ids, ram_q, ram_s, device, amp_dtype, use_scaler, shuffled=True
        )),
        ("ra_all_active", lambda: run_ra_all_active(
            "ra_all_active", init_state, vocab_size, train_ids, test_ids, ram_q, ram_s, device, amp_dtype, use_scaler, shuffled=False
        )),
        ("ra_cascade_full", lambda: run_cascade_100m(
            "ra_cascade_full", init_state, vocab_size, train_ids, test_ids, ram_q, ram_s, device, amp_dtype, use_scaler,
            shards_per_stage=[16, 16, 16, 16],
        )),
        ("ra_cascade_fast", lambda: run_cascade_100m(
            "ra_cascade_fast", init_state, vocab_size, train_ids, test_ids, ram_q, ram_s, device, amp_dtype, use_scaler,
            shards_per_stage=[8, 8, 8, 16],
        )),
    ]

    results = []
    for label, fn in runs:
        print(f"--> Running [{label}] ...")
        r = fn()
        results.append(r)
        extra = ""
        if "r2" in r:
            extra += f" | R2={r['r2']}"
        if "phase_s" in r:
            extra += f" | Phases={r['phase_s']} | Handoff={r['handoff_s']}"
        print(f"    [{r['name']:16s}] PPL={r['ppl']:7.2f} | Acc={r['acc']:5.2f}% | "
              f"Train={r['train_s']:5.1f}s ({r['tok_s']:7,.0f} tok/s) | VRAM={r['peak_vram_mb']:6.1f}MB | Reload={r['reload_diff']:.1e}{extra}")

    e2e_t, e2e_ppl, e2e_vram = results[0]["train_s"], results[0]["ppl"], results[0]["peak_vram_mb"]
    print("\n" + "=" * 106)
    print(f"{'Run Name':18s} | {'Test PPL':>8s} | {'Δ PPL':>8s} | {'Train(s)':>8s} | {'Speedup':>8s} | {'VRAM':>8s} | {'VRAM Save':>9s}")
    print("-" * 106)
    for r in results:
        sp = e2e_t / r["train_s"]
        vs = e2e_vram / r["peak_vram_mb"]
        print(f"{r['name']:18s} | {r['ppl']:8.2f} | {r['ppl'] - e2e_ppl:+8.2f} | "
              f"{r['train_s']:8.1f} | {sp:7.2f}x | {r['peak_vram_mb']:6.0f}MB | {vs:8.2f}x")
    print("=" * 106)

    with open(os.path.join(OUT_DIR, "ra31_100m_summary.json"), "w") as f:
        json.dump(results, f, indent=2)

    if HAS_MPL:
        plot_r = [r for r in results if r["name"] != "ra_shuffled"]
        names = [r["name"] for r in plot_r]
        ppls = [r["ppl"] for r in plot_r]
        vrams = [r["peak_vram_mb"] for r in plot_r]
        times = [r["train_s"] for r in plot_r]
        cols = ["#6b7280", "#2563eb", "#059669", "#d97706"]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
        ax1.scatter(vrams, ppls, c=cols, s=160, zorder=5)
        for n, x, y in zip(names, vrams, ppls):
            ax1.annotate(f"{n}\n({y:.0f} PPL, {x/1024:.2f}GB)", (x, y), textcoords="offset points", xytext=(8, 4), fontsize=8)
        ax1.set_xlabel("Peak GPU VRAM (MB, Lower = Better)")
        ax1.set_ylabel("Held-Out Test PPL (Lower = Better)")
        ax1.set_title("RA-31 (~104M Hybrid): Quality vs Peak VRAM")
        ax1.grid(alpha=0.3)

        ax2.scatter(times, ppls, c=cols, s=160, zorder=5)
        for n, x, y in zip(names, times, ppls):
            ax2.annotate(f"{n}\n({y:.0f} PPL, {x:.1f}s)", (x, y), textcoords="offset points", xytext=(8, 4), fontsize=8)
        ax2.set_xlabel("Wall-Clock Training Time (s, Lower = Better)")
        ax2.set_ylabel("Held-Out Test PPL (Lower = Better)")
        ax2.set_title("RA-31 (~104M Hybrid): Quality vs Wall-Clock Time")
        ax2.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "ra31_cascade_100m_report.png"), dpi=150)
        print(f"[Saved] {os.path.join(OUT_DIR, 'ra31_cascade_100m_report.png')}")


if __name__ == "__main__":
    main()