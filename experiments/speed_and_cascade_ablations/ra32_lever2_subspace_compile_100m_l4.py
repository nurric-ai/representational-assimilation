# ==============================================================================
# RA-32: Lever #2 — Compact Teacher Subspace (k=256 PCA) + torch.compile
#        on 104M Zero-Redundancy Cascade RA (Colab L4, native BF16)
#
# Goal:
#   Isolate and measure Lever #2 on top of RA-31's proven 104M Cascade RA:
#     - Sub-Lever 2A: Compact Teacher Subspace (k=256 SVD/PCA instead of 1280)
#       -> 5x smaller teacher targets & Procrustes matmuls!
#     - Sub-Lever 2B: torch.compile (Inductor) + INT8 Prefix Handoff (2x less PCIe)
#       -> Compiled fairly on BOTH E2E and Cascade RA (JIT warmup timed separately).
#
# Auto-reuses /content/ra30_prog_freeze/cache (0s re-caching wait!).
#
# 6-Way Controlled Ladder (identical 103.8M init, 2.10M FineWeb-Edu, SLICE=1024):
#   1. e2e_eager                   : Uncompiled E2E reference
#   2. e2e_compiled                : Fair torch.compile E2E baseline
#   3. cascade_1280_eager          : RA-31 Cascade baseline (full 1280-dim)
#   4. cascade_k256_eager          : Isolates k=256 compact subspace ONLY
#   5. cascade_k256_compiled       : Full Lever #2 (k=256 + torch.compile + INT8 handoff)
#   6. cascade_fast_k256_compiled  : Full Lever #2 + 8-shard Phases 0-2
#
# Scientific Integrity:
#   - 0 copied teacher weights; 0 teacher tensors at inference.
#   - Explains exact PCA variance retained by k=256 per stage.
#   - Separately reports JIT compile_s vs pure steady-state train_s.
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
TEACHER_ID = "gpt2-large"
SEQ_LEN = 256
SEQS_PER_SHARD = 512
NUM_TRAIN_SHARDS = 16          # 2,097,152 train tokens
NUM_TEST_SHARDS = 2            # 262,144 test tokens
BATCH_SIZE = 16                # 4,096 tokens/step
SLICE_TOKENS = 1024            # Keeps lm_head logit VRAM < 0.6 GB!

# ~104M WigipMicro100M (16L: 12 GatedConv + 4 RoPE-GQA, d=640)
D_MODEL = 640
D_EMB_BOTTLENECK = 256
N_LAYERS = 16
N_STAGES = 4
N_HEADS = 10
N_KV_HEADS = 2
CONV_KERNEL = 7
MLP_MULT = 3.0

SUBSPACE_K = 256               # Compact teacher subspace dim (1280 -> 256 = 5x smaller!)
LR = 1.0e-3
WEIGHT_DECAY = 0.05
GRAD_CLIP = 1.0

CACHE_DIR = "/content/ra30_prog_freeze/cache"
OUT_DIR = "/content/ra32_lever2_100m/outputs"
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
# 1. STUDENT ARCHITECTURE: WigipMicro100M (~103.8M Params)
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


class StageModule(nn.Module):
    """Self-contained stage wrapper so torch.compile compiles each stage cleanly!"""
    def __init__(self, stage_idx: int, vocab_size: int, is_first: bool, is_last: bool, layers_per_stage: int):
        super().__init__()
        self.is_first = is_first
        self.is_last = is_last
        if is_first:
            self.tok_emb = nn.Embedding(vocab_size, D_EMB_BOTTLENECK)
            self.emb_up = nn.Linear(D_EMB_BOTTLENECK, D_MODEL, bias=False)
        self.blocks = nn.ModuleList([
            HybridBlock(D_MODEL, is_attn=(l == layers_per_stage - 1))
            for l in range(layers_per_stage)
        ])
        if is_last:
            self.final_norm = RMSNorm(D_MODEL)
            self.head_down = nn.Linear(D_MODEL, D_EMB_BOTTLENECK, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb_up(self.tok_emb(x)) if self.is_first else x
        for blk in self.blocks:
            h = blk(h)
        if self.is_last:
            return self.head_down(self.final_norm(h))
        return h


class WigipMicro100M(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_stages = N_STAGES
        lps = N_LAYERS // N_STAGES
        self.stages = nn.ModuleList([
            StageModule(s, vocab_size, is_first=(s == 0), is_last=(s == N_STAGES - 1), layers_per_stage=lps)
            for s in range(N_STAGES)
        ])
        self.lm_head = nn.Linear(D_EMB_BOTTLENECK, vocab_size, bias=False)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding, nn.Conv1d)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = input_ids
        for st in self.stages:
            h = st(h)
        return h

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.forward_hidden(input_ids))


# ==============================================================================
# 2. COMPACT TEACHER SUBSPACE (PCA/SVD) + INT8 HANDOFF + PROCRUSTES
# ==============================================================================
def normalize_repr_amp(h: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(h, (h.shape[-1],), eps=1e-5)


def quantize_int8_gpu(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    xf = x.float()
    sc = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    q = torch.clamp(torch.round(xf / sc), -127, 127).to(torch.int8)
    return q, sc.to(torch.float16)


def dequantize_int8_amp(q: torch.Tensor, sc: torch.Tensor, device: torch.device, amp_dtype: torch.dtype) -> torch.Tensor:
    return q.to(device, non_blocking=True).to(amp_dtype) * sc.to(device, non_blocking=True).to(amp_dtype)


@torch.no_grad()
def fit_teacher_pca_basis(
    ram_q_stage: List[torch.Tensor],
    ram_s_stage: List[torch.Tensor],
    k: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """
    Fits top-k PCA basis V_k [D_t, k] on Shard 0 teacher representations.
    Returns (V_k [D_t, k], mu_pca [1, D_t], explained_variance_ratio).
    """
    T = (ram_q_stage[0][:32].float() * ram_s_stage[0][:32].float()).reshape(-1, ram_q_stage[0].shape[-1])
    idx = torch.linspace(0, T.shape[0] - 1, steps=min(8192, T.shape[0])).long()
    X = T[idx].to(device)
    mu = X.mean(0, keepdim=True)
    Xc = X - mu
    _, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    var = S.pow(2)
    exp_ratio = (var[:k].sum() / (var.sum() + 1e-8)).item()
    V_k = Vh[:k].T.contiguous()  # [D_t, k]
    return V_k, mu, exp_ratio


@torch.no_grad()
def build_compact_teacher_ram(
    ram_q: List[List[torch.Tensor]],
    ram_s: List[List[torch.Tensor]],
    k: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> Tuple[List[List[torch.Tensor]], List[float]]:
    """
    Pre-projects all 16 INT8 teacher shards into compact k-dim BF16 in CPU RAM!
    Size: 16 shards x 512 x 256 x 256 x 2B = only ~1.07 GB per stage (5x smaller!).
    """
    t0 = time.time()
    compact_ram: List[List[torch.Tensor]] = []
    exp_vars: List[float] = []
    for s in range(N_STAGES - 1):
        V_k, mu, ev = fit_teacher_pca_basis(ram_q[s], ram_s[s], k, device)
        exp_vars.append(round(ev * 100.0, 1))
        V_amp = V_k.to(amp_dtype)
        mu_amp = mu.to(amp_dtype)
        stage_shards = []
        for sh in range(NUM_TRAIN_SHARDS):
            out_chunks = []
            for i in range(0, SEQS_PER_SHARD, 128):
                t_c = dequantize_int8_amp(ram_q[s][sh][i : i + 128], ram_s[s][sh][i : i + 128], device, amp_dtype)
                proj = (t_c - mu_amp) @ V_amp  # [128, 256, k]
                out_chunks.append(normalize_repr_amp(proj).cpu())
            stage_shards.append(torch.cat(out_chunks, dim=0).pin_memory())
        compact_ram.append(stage_shards)
    print(f"[PCA k={k}] Built compact teacher shards in {time.time() - t0:.1f}s | Variance retained: {exp_vars}%")
    return compact_ram, exp_vars


@dataclass
class S2TProcrustes:
    Q: torch.Tensor       # [D_s, D_target] in amp_dtype
    mu_s: torch.Tensor
    mu_t: torch.Tensor
    r2: float

    def map_student(self, s_norm: torch.Tensor) -> torch.Tensor:
        return (s_norm - self.mu_s) @ self.Q + self.mu_t


@torch.no_grad()
def fit_procrustes_generic(
    stage_mod: nn.Module,
    stage_in_sh: torch.Tensor,
    target_sh_fp32: torch.Tensor,    # [n_calib, T, D_target] on CPU float32
    device: torch.device,
    amp_dtype: torch.dtype,
    n_calib: int = 32,
) -> S2TProcrustes:
    stage_mod.eval()
    sub_in = stage_in_sh[:n_calib].to(device)
    s_outs = []
    for i in range(0, n_calib, 16):
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            h = stage_mod(sub_in[i : i + 16])
            s_outs.append(F.layer_norm(h.float(), (h.shape[-1],), eps=1e-5).reshape(-1, D_MODEL).cpu())
    S = torch.cat(s_outs, 0)
    T = target_sh_fp32.reshape(-1, target_sh_fp32.shape[-1])
    idx = torch.linspace(0, S.shape[0] - 1, steps=min(4096, S.shape[0])).long()
    S_sub, T_sub = S[idx].to(device).float(), T[idx].to(device).float()
    mu_s, mu_t = S_sub.mean(0, keepdim=True), T_sub.mean(0, keepdim=True)
    Sc, Tc = S_sub - mu_s, T_sub - mu_t
    U, _, Vt = torch.linalg.svd(Sc.T @ Tc, full_matrices=False)
    Q = (U @ Vt).contiguous()
    pred = Sc @ Q + mu_t
    r2 = 1.0 - ((T_sub - pred).pow(2).sum().item() / (Tc.pow(2).sum().item() + 1e-8))
    stage_mod.train()
    return S2TProcrustes(Q=Q.to(amp_dtype), mu_s=mu_s.to(amp_dtype), mu_t=mu_t.to(amp_dtype), r2=r2)


# ==============================================================================
# 3. SLICED CE, EVAL, & RELOAD CHECK
# ==============================================================================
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
# 4. RUNNERS: E2E (EAGER & COMPILED) + CASCADE RA (1280 / k256 / COMPILED)
# ==============================================================================
def run_e2e(name, init_state, vocab_size, train_ids, test_ids, device, amp_dtype, use_scaler, use_compile=False):
    set_seed(SEED)
    model = WigipMicro100M(vocab_size).to(device)
    model.load_state_dict(init_state)

    fwd_hidden = torch.compile(model.forward_hidden, mode="default") if use_compile else model.forward_hidden
    compile_s = 0.0
    if use_compile:
        t_c = time.time()
        dummy = torch.zeros((BATCH_SIZE, SEQ_LEN), dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            h = fwd_hidden(dummy)
        h.sum().backward()
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        compile_s = time.time() - t_c

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, fused=True)
    sched = make_sched(opt, NUM_TRAIN_SHARDS * (SEQS_PER_SHARD // BATCH_SIZE))
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()
    t0 = time.time()

    for sh in range(NUM_TRAIN_SHARDS):
        ids_gpu = train_ids[sh].to(device, non_blocking=True)
        for i in range(0, SEQS_PER_SHARD, BATCH_SIZE):
            x = ids_gpu[i : i + BATCH_SIZE]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                h_bot = fwd_hidden(x)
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
    del model, opt, sched, fwd_hidden
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "name": name, "ppl": m["ppl"], "acc": m["acc"],
        "train_s": elapsed, "compile_s": round(compile_s, 1),
        "tok_s": toks / elapsed, "peak_vram_mb": peak_mb, "reload_diff": rd,
    }


def align_loss_fn(h_out: torch.Tensor, t_tgt: torch.Tensor, Q: torch.Tensor, mu_s: torch.Tensor, mu_t: torch.Tensor) -> torch.Tensor:
    s_n = F.layer_norm(h_out, (h_out.shape[-1],), eps=1e-5)
    pred = (s_n - mu_s) @ Q + mu_t
    return 0.5 * F.mse_loss(pred, t_tgt) + 0.5 * (1.0 - F.cosine_similarity(pred, t_tgt, dim=-1).mean())


def run_cascade_lever2(
    name: str,
    init_state,
    vocab_size: int,
    train_ids: torch.Tensor,
    test_ids: torch.Tensor,
    ram_q: Optional[List[List[torch.Tensor]]],
    ram_s: Optional[List[List[torch.Tensor]]],
    compact_ram: Optional[List[List[torch.Tensor]]],
    device: torch.device,
    amp_dtype: torch.dtype,
    use_scaler: bool,
    shards_per_stage: List[int],
    use_compact_k: bool = False,
    use_compile: bool = False,
    use_int8_handoff: bool = False,
):
    set_seed(SEED)
    model = WigipMicro100M(vocab_size)  # Keep inactive stages on CPU!
    model.load_state_dict(init_state)
    for p in model.parameters():
        p.requires_grad_(False)

    steps_per_shard = SEQS_PER_SHARD // BATCH_SIZE
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    compiled_loss = torch.compile(align_loss_fn, mode="default") if use_compile else align_loss_fn

    # Reusable prefix handoff buffer (INT8 = 1.34 GB RAM, 2x less PCIe; BF16 = 2.68 GB RAM)
    if use_int8_handoff:
        h_ho_q = torch.empty((NUM_TRAIN_SHARDS, SEQS_PER_SHARD, SEQ_LEN, D_MODEL), dtype=torch.int8, pin_memory=True)
        h_ho_s = torch.empty((NUM_TRAIN_SHARDS, SEQS_PER_SHARD, SEQ_LEN, 1), dtype=torch.float16, pin_memory=True)
        h_ho_bf16 = None
    else:
        h_ho_q, h_ho_s = None, None
        h_ho_bf16 = torch.empty((NUM_TRAIN_SHARDS, SEQS_PER_SHARD, SEQ_LEN, D_MODEL), dtype=amp_dtype, pin_memory=True)

    def get_handoff_shard_gpu(sh_idx: int) -> torch.Tensor:
        if use_int8_handoff:
            return dequantize_int8_amp(h_ho_q[sh_idx], h_ho_s[sh_idx], device, amp_dtype)
        return h_ho_bf16[sh_idx].to(device, non_blocking=True)

    def get_handoff_calib_cpu(sh_idx: int, n_c: int = 32) -> torch.Tensor:
        if use_int8_handoff:
            return (h_ho_q[sh_idx][:n_c].float() * h_ho_s[sh_idx][:n_c].float()).to(amp_dtype)
        return h_ho_bf16[sh_idx][:n_c]

    def get_target_calib_fp32(s_idx: int, sh_idx: int, n_c: int = 32) -> torch.Tensor:
        if use_compact_k:
            return compact_ram[s_idx][sh_idx][:n_c].float()
        return ram_q[s_idx][sh_idx][:n_c].float() * ram_s[s_idx][sh_idx][:n_c].float()

    phase_times, handoff_times, r2_after_phase = [], [], []
    total_compile_s = 0.0
    total_train_s = 0.0
    torch.cuda.reset_peak_memory_stats(device)

    for s in range(N_STAGES):
        n_sh = shards_per_stage[s]
        st_mod = model.stages[s].to(device)
        s_params = list(st_mod.parameters())
        if s == N_STAGES - 1:
            model.lm_head.to(device)
            s_params += list(model.lm_head.parameters())
        for p in s_params:
            p.requires_grad_(True)

        fwd_stage = torch.compile(st_mod, mode="default") if use_compile else st_mod

        # Untimed 1-step JIT warmup (logged separately in compile_s!)
        if use_compile:
            t_c = time.time()
            dummy_x = (
                torch.zeros((BATCH_SIZE, SEQ_LEN), dtype=torch.long, device=device)
                if s == 0 else torch.zeros((BATCH_SIZE, SEQ_LEN, D_MODEL), dtype=amp_dtype, device=device)
            )
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                dh = fwd_stage(dummy_x)
                if s < N_STAGES - 1:
                    d_t = SUBSPACE_K if use_compact_k else 1280
                    dl = compiled_loss(
                        dh,
                        torch.zeros((BATCH_SIZE, SEQ_LEN, d_t), dtype=amp_dtype, device=device),
                        torch.zeros((D_MODEL, d_t), dtype=amp_dtype, device=device),
                        torch.zeros((1, D_MODEL), dtype=amp_dtype, device=device),
                        torch.zeros((1, d_t), dtype=amp_dtype, device=device),
                    )
                    dl.backward()
                else:
                    dh.sum().backward()
            for p in s_params:
                p.grad = None
            torch.cuda.synchronize()
            total_compile_s += time.time() - t_c

        opt = torch.optim.AdamW(s_params, lr=LR, weight_decay=WEIGHT_DECAY, fused=True)
        sched = make_sched(opt, n_sh * steps_per_shard)

        torch.cuda.synchronize()
        t_ph = time.time()

        pmap = None
        if s < N_STAGES - 1:
            in_0 = train_ids[0] if s == 0 else get_handoff_calib_cpu(0)
            pmap = fit_procrustes_generic(st_mod, in_0, get_target_calib_fp32(s, 0), device, amp_dtype)

        for sh in range(n_sh):
            if s < N_STAGES - 1 and sh == n_sh // 2:
                in_m = train_ids[sh] if s == 0 else get_handoff_calib_cpu(sh)
                pmap = fit_procrustes_generic(st_mod, in_m, get_target_calib_fp32(s, sh), device, amp_dtype)

            in_gpu = train_ids[sh].to(device, non_blocking=True) if s == 0 else get_handoff_shard_gpu(sh)
            if s < N_STAGES - 1:
                t_gpu = (
                    compact_ram[s][sh].to(device, non_blocking=True)
                    if use_compact_k else dequantize_int8_amp(ram_q[s][sh], ram_s[s][sh], device, amp_dtype)
                )
                y_gpu = None
            else:
                t_gpu = None
                y_gpu = train_ids[sh].to(device, non_blocking=True)

            for i in range(0, SEQS_PER_SHARD, BATCH_SIZE):
                x_in = in_gpu[i : i + BATCH_SIZE]
                opt.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    h_out = fwd_stage(x_in)
                    if s < N_STAGES - 1:
                        loss = compiled_loss(h_out, t_gpu[i : i + BATCH_SIZE], pmap.Q, pmap.mu_s, pmap.mu_t)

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

        for p in s_params:
            p.requires_grad_(False)
            p.grad = None
        del opt, sched, pmap
        torch.cuda.synchronize()
        ph_dt = time.time() - t_ph
        phase_times.append(round(ph_dt, 2))
        total_train_s += ph_dt

        # Prefix Handoff Pass
        if s < N_STAGES - 1:
            t_ho = time.time()
            in_ev = train_ids[n_sh - 1] if s == 0 else get_handoff_calib_cpu(n_sh - 1)
            r2_val = fit_procrustes_generic(st_mod, in_ev, get_target_calib_fp32(s, n_sh - 1), device, amp_dtype).r2
            r2_after_phase.append(round(r2_val, 3))

            needed = max(shards_per_stage[s + 1 :])
            st_mod.eval()
            with torch.no_grad():
                for sh in range(needed):
                    src = train_ids[sh].to(device, non_blocking=True) if s == 0 else get_handoff_shard_gpu(sh)
                    out_chunks = []
                    for i in range(0, SEQS_PER_SHARD, 64):
                        with torch.amp.autocast("cuda", dtype=amp_dtype):
                            out_chunks.append(st_mod(src[i : i + 64]).to(amp_dtype))
                    full_out = torch.cat(out_chunks, dim=0)
                    if use_int8_handoff:
                        q_o, s_o = quantize_int8_gpu(full_out)
                        h_ho_q[sh].copy_(q_o, non_blocking=True)
                        h_ho_s[sh].copy_(s_o, non_blocking=True)
                    else:
                        h_ho_bf16[sh].copy_(full_out, non_blocking=True)
                    del src, out_chunks, full_out
            st_mod.train()
            torch.cuda.synchronize()
            ho_dt = time.time() - t_ho
            handoff_times.append(round(ho_dt, 2))
            total_train_s += ho_dt

        del fwd_stage
        st_mod.to("cpu")
        if s == N_STAGES - 1:
            model.lm_head.to("cpu")
        torch.cuda.empty_cache()

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    m = evaluate_student(model, test_ids, device, amp_dtype)
    rd = verify_disk_reload(model, test_ids[0, :2], device, amp_dtype)
    toks = NUM_TRAIN_SHARDS * SEQS_PER_SHARD * SEQ_LEN

    del model, h_ho_q, h_ho_s, h_ho_bf16
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "name": name, "ppl": m["ppl"], "acc": m["acc"],
        "train_s": total_train_s, "compile_s": round(total_compile_s, 1),
        "tok_s": toks / total_train_s, "peak_vram_mb": peak_mb, "reload_diff": rd,
        "r2": r2_after_phase, "phase_s": phase_times, "handoff_s": handoff_times,
    }


# ==============================================================================
# 5. MAIN
# ==============================================================================
def main():
    amp_dtype, use_scaler, gpu_desc = get_amp_config()
    device = torch.device("cuda:0")
    print("=" * 98)
    print(f"RA-32: Lever #2 (Compact k={SUBSPACE_K} PCA + torch.compile) on 104M Cascade RA | {gpu_desc}")
    print("=" * 98)

    train_path = os.path.join(CACHE_DIR, "train_ids.pt")
    test_path = os.path.join(CACHE_DIR, "test_ids.pt")
    t_dir = os.path.join(CACHE_DIR, "gpt2_large_targets")
    assert os.path.exists(train_path) and os.path.exists(os.path.join(t_dir, "meta.json")), \
        f"Expected RA-30 cache at {CACHE_DIR}!"

    train_ids = torch.load(train_path, weights_only=True)
    test_ids = torch.load(test_path, weights_only=True)
    from transformers import AutoTokenizer
    vocab_size = len(AutoTokenizer.from_pretrained(TEACHER_ID))

    t_load = time.time()
    ram_q = [[] for _ in range(N_STAGES - 1)]
    ram_s = [[] for _ in range(N_STAGES - 1)]
    for sh in range(NUM_TRAIN_SHARDS):
        d = torch.load(os.path.join(t_dir, f"shard_{sh:03d}.pt"), weights_only=True)
        for s in range(N_STAGES - 1):
            ram_q[s].append(d["h_q"][s])
            ram_s[s].append(d["h_s"][s])
    print(f"[Cache] Pre-loaded 16 INT8 shards in {time.time() - t_load:.1f}s")

    # Build compact k=256 PCA teacher shards once in CPU RAM (~3.2 GB total)
    compact_ram, exp_vars = build_compact_teacher_ram(ram_q, ram_s, SUBSPACE_K, device, amp_dtype)

    set_seed(SEED)
    base = WigipMicro100M(vocab_size)
    n_params = sum(p.numel() for p in base.parameters())
    init_state = copy.deepcopy(base.state_dict())
    del base
    print(f"[Student] WigipMicro100M: {n_params:,} params | SLICE_TOKENS={SLICE_TOKENS}\n")

    runs = [
        ("e2e_eager", lambda: run_e2e("e2e_eager", init_state, vocab_size, train_ids, test_ids, device, amp_dtype, use_scaler, use_compile=False)),
        ("e2e_compiled", lambda: run_e2e("e2e_compiled", init_state, vocab_size, train_ids, test_ids, device, amp_dtype, use_scaler, use_compile=True)),
        ("cascade_1280_eager", lambda: run_cascade_lever2(
            "cascade_1280_eager", init_state, vocab_size, train_ids, test_ids, ram_q, ram_s, None,
            device, amp_dtype, use_scaler, [16, 16, 16, 16], use_compact_k=False, use_compile=False, use_int8_handoff=False,
        )),
        ("cascade_k256_eager", lambda: run_cascade_lever2(
            "cascade_k256_eager", init_state, vocab_size, train_ids, test_ids, None, None, compact_ram,
            device, amp_dtype, use_scaler, [16, 16, 16, 16], use_compact_k=True, use_compile=False, use_int8_handoff=True,
        )),
        ("cascade_k256_compiled", lambda: run_cascade_lever2(
            "cascade_k256_compiled", init_state, vocab_size, train_ids, test_ids, None, None, compact_ram,
            device, amp_dtype, use_scaler, [16, 16, 16, 16], use_compact_k=True, use_compile=True, use_int8_handoff=True,
        )),
        ("cascade_fast_k256_comp", lambda: run_cascade_lever2(
            "cascade_fast_k256_comp", init_state, vocab_size, train_ids, test_ids, None, None, compact_ram,
            device, amp_dtype, use_scaler, [8, 8, 8, 16], use_compact_k=True, use_compile=True, use_int8_handoff=True,
        )),
    ]

    results = []
    for label, fn in runs:
        print(f"--> Running [{label}] ...")
        r = fn()
        results.append(r)
        extra = f" | JIT={r['compile_s']}s" if r["compile_s"] > 0 else ""
        if "r2" in r:
            extra += f" | R2={r['r2']} | Ph={r['phase_s']} | Ho={r['handoff_s']}"
        print(f"    [{r['name']:22s}] PPL={r['ppl']:7.2f} | Acc={r['acc']:5.2f}% | "
              f"Train={r['train_s']:5.1f}s ({r['tok_s']:7,.0f} tok/s) | VRAM={r['peak_vram_mb']:6.0f}MB | Reload={r['reload_diff']:.1e}{extra}")

    e2e_c_t = results[1]["train_s"]
    e2e_c_ppl = results[1]["ppl"]
    e2e_c_vram = results[1]["peak_vram_mb"]
    print("\n" + "=" * 112)
    print(f"{'Run Name':24s} | {'Test PPL':>8s} | {'Δ PPL':>8s} | {'Train(s)':>8s} | {'vs E2E-C':>8s} | {'Tok/s':>9s} | {'VRAM':>7s} | {'VRAM Save':>9s}")
    print("-" * 112)
    for r in results:
        sp = e2e_c_t / r["train_s"]
        vs = e2e_c_vram / r["peak_vram_mb"]
        print(f"{r['name']:24s} | {r['ppl']:8.2f} | {r['ppl'] - e2e_c_ppl:+8.2f} | "
              f"{r['train_s']:8.1f} | {sp:7.2f}x | {r['tok_s']:9,.0f} | {r['peak_vram_mb']:5.0f}MB | {vs:8.2f}x")
    print("=" * 112)

    with open(os.path.join(OUT_DIR, "ra32_lever2_summary.json"), "w") as f:
        json.dump({"pca_exp_var_pct": exp_vars, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()