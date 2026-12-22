# ==============================================================================
# RA-35: Speed + Low-VRAM Frontier (Levers #5 & #6) on 104M Cascade RA (Colab L4)
#
# Goal: Maximize real-world wall-clock speedup AND restore ~1.8-2.0x VRAM savings
#       over fair compiled E2E, accepting a small PPL trade-off vs full Cascade
#       while still beating E2E's PPL by a wide margin.
#
# Key Changes from RA-34:
#   - Drops Top-64 KL (saves 218s caching, +3.25s Phase-3 overhead, and fixes
#     the 8-shard tail-PPL distortion). Zero new teacher caching (reuses RA-30
#     shards in ~4s!).
#   - Restores SLICE_TOKENS=1024 (compiled chunked CE) -> restores ~1.8-2.0GB
#     peak VRAM (~1.8x less than fair compiled E2E!).
#   - Lever #5 (Minimal Handoffs + Asymmetric Budgets): Only hands off the exact
#     shards needed by downstream stages (cuts handoff time up to 50%).
#   - Lever #6 (Causally-Exact SEQ_LEN=128 in Phases 0-2): Halves Phase 0-2
#     compute while keeping 100% of optimizer steps (no B=64 step starvation!).
#     Because both teacher & student are strictly causal, [:, :128] targets are
#     mathematically exact.
#
# 4-Way Fair Race (identical 103.8M init, torch.compile, SLICE=1024):
#   1. e2e_compiled_fastce        : Fair compiled E2E (16 shards, SEQ=256)
#   2. cascade_seq128_full        : Lever #6 ([16,16,16,16], SEQ=128 in Ph 0-2)
#   3. cascade_fast_8_8_8_10      : Lever #5 ([8,8,8,10], SEQ=256, min handoff)
#   4. cascade_turbo_seq128_8_10  : Lever #5 + #6 ([8,8,8,10], SEQ=128 in Ph 0-2)
# ==============================================================================

import os
import gc
import math
import time
import json
import copy
import random
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# 0. CONFIG
# ==============================================================================
SEED = 42
SEQ_LEN = 256
SEQS_PER_SHARD = 512
NUM_TRAIN_SHARDS = 16          # 2,097,152 train tokens
NUM_TEST_SHARDS = 2            # 262,144 test tokens

BATCH_SIZE = 16                # Optimal step count across all phases
SLICE_TOKENS = 1024            # Compiled 1024-tok CE chunks -> fast + ~1.9GB VRAM!

# ~103.8M WigipMicro100M
D_MODEL = 640
D_EMB_BOTTLENECK = 256
N_LAYERS = 16
N_STAGES = 4
N_HEADS = 10
N_KV_HEADS = 2
CONV_KERNEL = 7
MLP_MULT = 3.0

SUBSPACE_K = 256
LR = 1.0e-3
WEIGHT_DECAY = 0.05
GRAD_CLIP = 1.0

CACHE_DIR = "/content/ra30_prog_freeze/cache"
OUT_DIR = "/content/ra35_speed_vram_frontier/outputs"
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
# 1. STUDENT ARCHITECTURE: WigipMicro100M (~103.8M Params, Dynamic SEQ_LEN)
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
    def __init__(self, vocab_size: int, is_first: bool, is_last: bool, layers_per_stage: int):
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
            StageModule(vocab_size, is_first=(s == 0), is_last=(s == N_STAGES - 1), layers_per_stage=lps)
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
# 2. COMPACT PCA SUBSPACE, PROCRUSTES, COMPILED CHUNKED CE, EVAL
# ==============================================================================
def normalize_repr_amp(h: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(h, (h.shape[-1],), eps=1e-5)


def dequantize_int8_amp(q: torch.Tensor, sc: torch.Tensor, device: torch.device, amp_dtype: torch.dtype) -> torch.Tensor:
    return q.to(device, non_blocking=True).to(amp_dtype) * sc.to(device, non_blocking=True).to(amp_dtype)


@torch.no_grad()
def build_compact_teacher_ram(ram_q, ram_s, k: int, device: torch.device, amp_dtype: torch.dtype):
    t0 = time.time()
    compact_ram = []
    for s in range(N_STAGES - 1):
        T = (ram_q[s][0][:32].float() * ram_s[s][0][:32].float()).reshape(-1, ram_q[s][0].shape[-1])
        idx = torch.linspace(0, T.shape[0] - 1, steps=min(8192, T.shape[0])).long()
        X = T[idx].to(device)
        mu = X.mean(0, keepdim=True)
        _, _, Vh = torch.linalg.svd(X - mu, full_matrices=False)
        V_amp = Vh[:k].T.contiguous().to(amp_dtype)
        mu_amp = mu.to(amp_dtype)
        stage_shards = []
        for sh in range(NUM_TRAIN_SHARDS):
            out_chunks = []
            for i in range(0, SEQS_PER_SHARD, 128):
                t_c = dequantize_int8_amp(ram_q[s][sh][i : i + 128], ram_s[s][sh][i : i + 128], device, amp_dtype)
                out_chunks.append(normalize_repr_amp((t_c - mu_amp) @ V_amp).cpu())
            stage_shards.append(torch.cat(out_chunks, dim=0).pin_memory())
        compact_ram.append(stage_shards)
    print(f"[PCA k={k}] Built compact teacher shards in {time.time() - t0:.1f}s")
    return compact_ram


@dataclass
class S2TProcrustes:
    Q: torch.Tensor
    mu_s: torch.Tensor
    mu_t: torch.Tensor
    r2: float


@torch.no_grad()
def fit_procrustes(
    stage_mod: nn.Module,
    stage_in_sh: torch.Tensor,
    tgt_sh_bf16: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype,
    seq_len: int = SEQ_LEN,
    n_calib: int = 32,
) -> S2TProcrustes:
    stage_mod.eval()
    sub_in = stage_in_sh[:n_calib, :seq_len].to(device)
    s_outs = []
    for i in range(0, n_calib, 16):
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            h = stage_mod(sub_in[i : i + 16])
            s_outs.append(F.layer_norm(h.float(), (h.shape[-1],), eps=1e-5).reshape(-1, D_MODEL).cpu())
    S = torch.cat(s_outs, 0)
    T = tgt_sh_bf16[:n_calib, :seq_len].float().reshape(-1, tgt_sh_bf16.shape[-1])
    idx = torch.linspace(0, S.shape[0] - 1, steps=min(4096, S.shape[0])).long()
    S_sub, T_sub = S[idx].to(device).float(), T[idx].to(device).float()
    mu_s, mu_t = S_sub.mean(0, keepdim=True), T_sub.mean(0, keepdim=True)
    Sc, Tc = S_sub - mu_s, T_sub - mu_t
    U, _, Vt = torch.linalg.svd(Sc.T @ Tc, full_matrices=False)
    Q = (U @ Vt).contiguous()
    r2 = 1.0 - ((T_sub - (Sc @ Q + mu_t)).pow(2).sum().item() / (Tc.pow(2).sum().item() + 1e-8))
    stage_mod.train()
    return S2TProcrustes(Q=Q.to(amp_dtype), mu_s=mu_s.to(amp_dtype), mu_t=mu_t.to(amp_dtype), r2=r2)


def align_loss_fn(h_out: torch.Tensor, t_tgt: torch.Tensor, Q: torch.Tensor, mu_s: torch.Tensor, mu_t: torch.Tensor) -> torch.Tensor:
    s_n = F.layer_norm(h_out, (h_out.shape[-1],), eps=1e-5)
    pred = (s_n - mu_s) @ Q + mu_t
    return 0.5 * F.mse_loss(pred, t_tgt) + 0.5 * (1.0 - F.cosine_similarity(pred, t_tgt, dim=-1).mean())


def ce_chunk_fn(hs: torch.Tensor, ys: torch.Tensor, W: torch.Tensor, scale: float) -> torch.Tensor:
    logits = F.linear(hs, W).float()
    return F.cross_entropy(logits, ys, reduction="sum") * scale


def compiled_sliced_ce_backward(
    h_bot: torch.Tensor,
    targets: torch.Tensor,
    lm_head: nn.Linear,
    amp_dtype: torch.dtype,
    ce_fn,
    scaler=None,
    slice_tokens: int = SLICE_TOKENS,
):
    h_flat = h_bot[:, :-1, :].reshape(-1, h_bot.shape[-1])
    y_flat = targets[:, 1:].reshape(-1)
    n_tok = h_flat.shape[0]
    scale = 1.0 / n_tok

    h_det = h_flat.detach().requires_grad_(True)
    for i in range(0, n_tok, slice_tokens):
        hs = h_det[i : i + slice_tokens]
        ys = y_flat[i : i + slice_tokens]
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            loss_s = ce_fn(hs, ys, lm_head.weight, scale)
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss_s).backward()
        else:
            loss_s.backward()
    h_flat.backward(h_det.grad)


@torch.no_grad()
def evaluate_full_model(model: WigipMicro100M, test_ids: torch.Tensor, device, amp_dtype):
    model.to(device).eval()
    nll, corr, tok = 0.0, 0, 0
    flat = test_ids.reshape(-1, SEQ_LEN)
    for i in range(0, flat.shape[0], 16):
        x = flat[i : i + 16].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = model(x)
        sl = logits[:, :-1, :].float()
        y = x[:, 1:]
        nll += F.cross_entropy(sl.reshape(-1, sl.size(-1)), y.reshape(-1), reduction="sum").item()
        corr += (sl.argmax(-1) == y).sum().item()
        tok += y.numel()
    ce = nll / tok
    model.train()
    return {"ppl": math.exp(min(ce, 20.0)), "acc": 100.0 * corr / tok}


@torch.no_grad()
def evaluate_phase3_fast(st3: nn.Module, lm_head: nn.Module, test_h2: torch.Tensor, test_ids: torch.Tensor, device, amp_dtype):
    st3.eval()
    nll, corr, tok = 0.0, 0, 0
    flat_h = test_h2.reshape(-1, SEQ_LEN, D_MODEL)
    flat_y = test_ids.reshape(-1, SEQ_LEN)
    for i in range(0, flat_h.shape[0], 16):
        h = flat_h[i : i + 16].to(device, non_blocking=True)
        y = flat_y[i : i + 16].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = lm_head(st3(h))
        sl = logits[:, :-1, :].float()
        yt = y[:, 1:]
        nll += F.cross_entropy(sl.reshape(-1, sl.size(-1)), yt.reshape(-1), reduction="sum").item()
        corr += (sl.argmax(-1) == yt).sum().item()
        tok += yt.numel()
    st3.train()
    ce = nll / tok
    return {"ppl": math.exp(min(ce, 20.0)), "acc": 100.0 * corr / tok}


@torch.no_grad()
def verify_disk_reload(model: WigipMicro100M, sample_ids: torch.Tensor, device, amp_dtype) -> float:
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
    warmup = max(10, total_steps // 15)
    def fn(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(opt, fn)


# ==============================================================================
# 3. RUNNERS: FAIR COMPILED E2E vs SPEED + LOW-VRAM CASCADE FRONTIER
# ==============================================================================
def run_e2e_compiled_fastce(init_state, vocab_size, train_ids, test_ids, device, amp_dtype, use_scaler, comp_ce):
    set_seed(SEED)
    model = WigipMicro100M(vocab_size).to(device)
    model.load_state_dict(init_state)

    fwd_hidden = torch.compile(model.forward_hidden, mode="default")
    t_c = time.time()
    dummy = torch.zeros((BATCH_SIZE, SEQ_LEN), dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        h = fwd_hidden(dummy)
    compiled_sliced_ce_backward(h, dummy, model.lm_head, amp_dtype, comp_ce)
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
            compiled_sliced_ce_backward(h_bot, x, model.lm_head, amp_dtype, comp_ce, scaler=scaler)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(opt)
            scaler.update()
            sched.step()
        del ids_gpu

    torch.cuda.synchronize()
    elapsed = time.time() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    m = evaluate_full_model(model, test_ids, device, amp_dtype)
    rd = verify_disk_reload(model, test_ids[0, :2], device, amp_dtype)
    toks = NUM_TRAIN_SHARDS * SEQS_PER_SHARD * SEQ_LEN
    del model, opt, sched, fwd_hidden
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "name": "e2e_compiled_fastce", "ppl": m["ppl"], "acc": m["acc"],
        "train_s": elapsed, "compile_s": round(compile_s, 1),
        "tok_s": toks / elapsed, "peak_vram_mb": peak_mb, "reload_diff": rd,
    }


def run_cascade_frontier(
    name: str,
    init_state,
    vocab_size: int,
    train_ids: torch.Tensor,
    test_ids: torch.Tensor,
    compact_ram: List[List[torch.Tensor]],
    device: torch.device,
    amp_dtype: torch.dtype,
    use_scaler: bool,
    shards_per_stage: List[int],
    phase02_seq_len: int,
    target_e2e_ppl: float,
    comp_align,
    comp_ce,
):
    set_seed(SEED)
    model = WigipMicro100M(vocab_size)
    model.load_state_dict(init_state)
    for p in model.parameters():
        p.requires_grad_(False)

    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    max_ho = max(shards_per_stage[1:])
    h_handoff = torch.empty((max_ho, SEQS_PER_SHARD, SEQ_LEN, D_MODEL), dtype=amp_dtype, pin_memory=True)
    test_h = test_ids.clone()

    phase_times, handoff_times, r2_list, p3_curve = [], [], [], []
    total_compile_s = 0.0
    total_train_s = 0.0
    torch.cuda.reset_peak_memory_stats(device)

    for s in range(N_STAGES):
        n_sh = shards_per_stage[s]
        p_seq = phase02_seq_len if s < N_STAGES - 1 else SEQ_LEN
        st_mod = model.stages[s].to(device)
        s_params = list(st_mod.parameters())
        if s == N_STAGES - 1:
            model.lm_head.to(device)
            s_params += list(model.lm_head.parameters())
        for p in s_params:
            p.requires_grad_(True)

        fwd_train = torch.compile(st_mod, mode="default")
        fwd_eval = torch.compile(st_mod, mode="default") if s < N_STAGES - 1 else None

        # Pre-warm BOTH train() (at p_seq) AND eval() handoff (at full SEQ_LEN=256)
        t_c = time.time()
        dummy_tr = (
            torch.zeros((BATCH_SIZE, p_seq), dtype=torch.long, device=device)
            if s == 0 else torch.zeros((BATCH_SIZE, p_seq, D_MODEL), dtype=amp_dtype, device=device)
        )
        st_mod.train()
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            dh = fwd_train(dummy_tr)
            if s < N_STAGES - 1:
                dl = comp_align(
                    dh,
                    torch.zeros((BATCH_SIZE, p_seq, SUBSPACE_K), dtype=amp_dtype, device=device),
                    torch.zeros((D_MODEL, SUBSPACE_K), dtype=amp_dtype, device=device),
                    torch.zeros((1, D_MODEL), dtype=amp_dtype, device=device),
                    torch.zeros((1, SUBSPACE_K), dtype=amp_dtype, device=device),
                )
        if s < N_STAGES - 1:
            dl.backward()
        else:
            compiled_sliced_ce_backward(dh, torch.zeros((BATCH_SIZE, SEQ_LEN), dtype=torch.long, device=device), model.lm_head, amp_dtype, comp_ce)
        for p in s_params:
            p.grad = None
        if s < N_STAGES - 1:
            st_mod.eval()
            dummy_ev = (
                torch.zeros((32, SEQ_LEN), dtype=torch.long, device=device)
                if s == 0 else torch.zeros((32, SEQ_LEN, D_MODEL), dtype=amp_dtype, device=device)
            )
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                _ = fwd_eval(dummy_ev)
            st_mod.train()
        torch.cuda.synchronize()
        total_compile_s += time.time() - t_c

        opt = torch.optim.AdamW(s_params, lr=LR, weight_decay=WEIGHT_DECAY, fused=True)
        sched = make_sched(opt, n_sh * (SEQS_PER_SHARD // BATCH_SIZE))

        torch.cuda.synchronize()
        t_ph = time.time()

        proc = None
        if s < N_STAGES - 1:
            in_0 = train_ids[0] if s == 0 else h_handoff[0]
            proc = fit_procrustes(st_mod, in_0, compact_ram[s][0], device, amp_dtype, seq_len=p_seq)

        for sh in range(n_sh):
            if s < N_STAGES - 1 and sh > 0 and sh % 4 == 0:
                in_sh = train_ids[sh] if s == 0 else h_handoff[sh]
                proc = fit_procrustes(st_mod, in_sh, compact_ram[s][sh], device, amp_dtype, seq_len=p_seq)

            if s == 0:
                src_sh = train_ids[sh][:, :p_seq].to(device, non_blocking=True)
            elif s < N_STAGES - 1:
                src_sh = h_handoff[sh][:, :p_seq, :].to(device, non_blocking=True)
            else:
                src_sh = h_handoff[sh].to(device, non_blocking=True)

            tgt_sh = compact_ram[s][sh][:, :p_seq, :].to(device, non_blocking=True) if s < N_STAGES - 1 else None
            y_sh = train_ids[sh].to(device, non_blocking=True) if s == N_STAGES - 1 else None

            for i in range(0, SEQS_PER_SHARD, BATCH_SIZE):
                x = src_sh[i : i + BATCH_SIZE]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    h_out = fwd_train(x)
                    if s < N_STAGES - 1:
                        loss = comp_align(h_out, tgt_sh[i : i + BATCH_SIZE], proc.Q, proc.mu_s, proc.mu_t)
                if s < N_STAGES - 1:
                    scaler.scale(loss).backward()
                else:
                    compiled_sliced_ce_backward(h_out, y_sh[i : i + BATCH_SIZE], model.lm_head, amp_dtype, comp_ce, scaler=scaler)
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(s_params, GRAD_CLIP)
                scaler.step(opt)
                scaler.update()
                sched.step()

            del src_sh
            if tgt_sh is not None:
                del tgt_sh
            if y_sh is not None:
                del y_sh

            # Track Time-to-Beat-E2E-PPL during Phase 3 (excluded from train_s!)
            if s == N_STAGES - 1:
                torch.cuda.synchronize()
                elapsed_so_far = total_train_s + (time.time() - t_ph)
                t_ev = time.time()
                em = evaluate_phase3_fast(st_mod, model.lm_head, test_h, test_ids, device, amp_dtype)
                t_ph += (time.time() - t_ev)
                p3_curve.append((sh + 1, round(elapsed_so_far, 2), round(em["ppl"], 2), round(em["acc"], 2)))

        torch.cuda.synchronize()
        ph_s = time.time() - t_ph
        phase_times.append(round(ph_s, 2))
        total_train_s += ph_s

        if s < N_STAGES - 1:
            in_last = train_ids[n_sh - 1] if s == 0 else h_handoff[n_sh - 1]
            r2_final = fit_procrustes(st_mod, in_last, compact_ram[s][n_sh - 1], device, amp_dtype, seq_len=p_seq).r2
            r2_list.append(round(r2_final, 3))

            # Minimal Handoff (Lever #5): ONLY compute shards needed by downstream stages!
            n_ho = max(shards_per_stage[s + 1 :])
            st_mod.eval()
            torch.cuda.synchronize()
            t_ho = time.time()
            with torch.no_grad():
                for sh in range(n_ho):
                    src_full = train_ids[sh] if s == 0 else h_handoff[sh]
                    outs = []
                    for i in range(0, SEQS_PER_SHARD, 32):
                        xb = src_full[i : i + 32].to(device, non_blocking=True)
                        with torch.amp.autocast("cuda", dtype=amp_dtype):
                            outs.append(fwd_eval(xb).to(amp_dtype).cpu())
                    h_handoff[sh].copy_(torch.cat(outs, dim=0), non_blocking=False)
            torch.cuda.synchronize()
            ho_s = time.time() - t_ho
            handoff_times.append(round(ho_s, 2))
            total_train_s += ho_s

            # Advance test_h for Phase-3 speed curve (not timed)
            with torch.no_grad():
                flat_t = test_h.reshape(-1, SEQ_LEN) if s == 0 else test_h.reshape(-1, SEQ_LEN, D_MODEL)
                t_outs = []
                for i in range(0, flat_t.shape[0], 32):
                    xb = flat_t[i : i + 32].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        t_outs.append(fwd_eval(xb).to(amp_dtype).cpu())
                test_h = torch.cat(t_outs, dim=0).reshape(NUM_TEST_SHARDS, SEQS_PER_SHARD, SEQ_LEN, D_MODEL)

        for p in s_params:
            p.requires_grad_(False)
        del opt, sched, fwd_train, fwd_eval
        if s < N_STAGES - 1:
            st_mod.cpu()
        gc.collect()
        torch.cuda.empty_cache()

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    m = evaluate_full_model(model, test_ids, device, amp_dtype)
    rd = verify_disk_reload(model, test_ids[0, :2], device, amp_dtype)

    beat_info = None
    for sh_idx, t_s, ppl_v, acc_v in p3_curve:
        if ppl_v <= target_e2e_ppl:
            beat_info = {"shard": sh_idx, "time_s": t_s, "ppl": ppl_v, "acc": acc_v}
            break

    del model, h_handoff, test_h
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "name": name, "ppl": m["ppl"], "acc": m["acc"],
        "train_s": total_train_s, "compile_s": round(total_compile_s, 1),
        "peak_vram_mb": peak_mb, "reload_diff": rd,
        "phase_s": phase_times, "handoff_s": handoff_times,
        "r2": r2_list, "beat_e2e": beat_info, "p3_curve": p3_curve,
    }


def save_pareto_plot(results: List[Dict], path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=140)
    colors = ["#4b5563", "#2563eb", "#059669", "#d97706"]
    for idx, r in enumerate(results):
        c = colors[idx % len(colors)]
        axes[0].scatter(r["train_s"], r["ppl"], s=130, color=c, zorder=3, label=r["name"])
        axes[0].annotate(
            f"{r['name']}\n({r['train_s']:.1f}s, {r['ppl']:.0f})",
            (r["train_s"], r["ppl"]),
            textcoords="offset points", xytext=(6, 6), fontsize=8,
        )
        axes[1].scatter(r["train_s"], r["peak_vram_mb"], s=130, color=c, zorder=3, label=r["name"])
        axes[1].annotate(
            f"{r['name']}\n({r['train_s']:.1f}s, {r['peak_vram_mb']:.0f}MB)",
            (r["train_s"], r["peak_vram_mb"]),
            textcoords="offset points", xytext=(6, 6), fontsize=8,
        )
    axes[0].set_title("Quality vs Wall-Clock Speed (Lower-Left is Better)")
    axes[0].set_xlabel("Total Train Time (s)")
    axes[0].set_ylabel("Test PPL")
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Peak VRAM vs Wall-Clock Speed (Lower-Left is Better)")
    axes[1].set_xlabel("Total Train Time (s)")
    axes[1].set_ylabel("Peak GPU VRAM (MB)")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(path)
    plt.close(fig)


# ==============================================================================
# 4. MAIN
# ==============================================================================
def main():
    amp_dtype, use_scaler, hw = get_amp_config()
    device = torch.device("cuda")
    print("=" * 100)
    print(f"RA-35: Speed + Low-VRAM Frontier (Levers #5 & #6) on 104M | {hw}")
    print("=" * 100)

    train_ids = torch.load(os.path.join(CACHE_DIR, "train_ids.pt"), weights_only=True)
    test_ids = torch.load(os.path.join(CACHE_DIR, "test_ids.pt"), weights_only=True)
    from transformers import AutoTokenizer
    vocab_size = len(AutoTokenizer.from_pretrained("gpt2-large"))

    # Load existing INT8 shards -> build compact k=256 PCA targets (~4s, zero teacher load!)
    t0 = time.time()
    ram_q = [[] for _ in range(N_STAGES - 1)]
    ram_s = [[] for _ in range(N_STAGES - 1)]
    for sh in range(NUM_TRAIN_SHARDS):
        d = torch.load(os.path.join(CACHE_DIR, "gpt2_large_targets", f"shard_{sh:03d}.pt"), weights_only=True)
        for s in range(N_STAGES - 1):
            ram_q[s].append(d["h_q"][s])
            ram_s[s].append(d["h_s"][s])
    print(f"[Cache] Loaded 16 INT8 shards in {time.time() - t0:.1f}s")
    compact_ram = build_compact_teacher_ram(ram_q, ram_s, SUBSPACE_K, device, amp_dtype)
    del ram_q, ram_s
    gc.collect()

    set_seed(SEED)
    base = WigipMicro100M(vocab_size)
    n_params = sum(p.numel() for p in base.parameters())
    init_state = copy.deepcopy(base.state_dict())
    del base
    print(f"[Student] WigipMicro100M: {n_params:,} params | B={BATCH_SIZE} | SLICE={SLICE_TOKENS}\n")

    comp_align = torch.compile(align_loss_fn, mode="default")
    comp_ce = torch.compile(ce_chunk_fn, mode="default")

    results = []

    print("--> Running [e2e_compiled_fastce] ...")
    r_e2e = run_e2e_compiled_fastce(init_state, vocab_size, train_ids, test_ids, device, amp_dtype, use_scaler, comp_ce)
    results.append(r_e2e)
    print(f"    [{r_e2e['name']:26s}] PPL={r_e2e['ppl']:7.2f} | Acc={r_e2e['acc']:5.2f}% | Train={r_e2e['train_s']:5.1f}s | VRAM={r_e2e['peak_vram_mb']:5.0f}MB | JIT={r_e2e['compile_s']}s | Reload={r_e2e['reload_diff']:.1e}")

    configs = [
        ("cascade_seq128_full",       [16, 16, 16, 16], 128),
        ("cascade_fast_8_8_8_10",     [8, 8, 8, 10],    256),
        ("cascade_turbo_seq128_8_10", [8, 8, 8, 10],    128),
    ]
    for cname, sh_plan, p02_seq in configs:
        print(f"--> Running [{cname}] (shards={sh_plan}, Ph0-2 SEQ={p02_seq}) ...")
        r = run_cascade_frontier(
            cname, init_state, vocab_size, train_ids, test_ids, compact_ram,
            device, amp_dtype, use_scaler, sh_plan, p02_seq, r_e2e["ppl"],
            comp_align, comp_ce,
        )
        results.append(r)
        print(
            f"    [{r['name']:26s}] PPL={r['ppl']:7.2f} | Acc={r['acc']:5.2f}% | Train={r['train_s']:5.1f}s "
            f"| VRAM={r['peak_vram_mb']:5.0f}MB | R2={r['r2']} | Ph={r['phase_s']} | Ho={r['handoff_s']} | Reload={r['reload_diff']:.1e}"
        )

    print("\n" + "=" * 112)
    print(f"{'Run Name':26s} | {'Test PPL':>8s} | {'Δ PPL':>8s} | {'Acc':>6s} | {'Train(s)':>8s} | {'Speedup':>7s} | {'VRAM':>7s} | {'VRAM Save':>9s}")
    print("-" * 112)
    for r in results:
        dppl = r["ppl"] - r_e2e["ppl"]
        spd = r_e2e["train_s"] / r["train_s"]
        vs = r_e2e["peak_vram_mb"] / r["peak_vram_mb"]
        print(f"{r['name']:26s} | {r['ppl']:8.2f} | {dppl:+8.2f} | {r['acc']:5.2f}% | {r['train_s']:8.1f} | {spd:6.2f}x | {r['peak_vram_mb']:5.0f}MB | {vs:8.2f}x")
    print("=" * 112)

    print(f"\n[TIME-TO-BEAT-E2E-PPL — Target: {r_e2e['ppl']:.2f} PPL in {r_e2e['train_s']:.1f}s]:")
    for r in results[1:]:
        b = r["beat_e2e"]
        if b:
            print(f"  {r['name']:26s} beat E2E at Ph3 Shard {b['shard']:2d} -> {b['ppl']:.2f} PPL in {b['time_s']:.1f}s ({r_e2e['train_s']/b['time_s']:.2f}x FASTER wall-clock!)")
        else:
            print(f"  {r['name']:26s} did not beat E2E PPL (finished at {r['ppl']:.2f}).")

    plot_p = os.path.join(OUT_DIR, "ra35_pareto.png")
    save_pareto_plot(results, plot_p)
    with open(os.path.join(OUT_DIR, "ra35_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Saved] {plot_p}")


if __name__ == "__main__":
    main()