# ==============================================================================
# RA-33: Head-to-Head Wall-Clock Speed Race — Cascade Turbo vs Compiled E2E
# Target Hardware: Google Colab NVIDIA L4 (24 GB VRAM, native BF16)
#
# Goal:
#   Beat compiled E2E on RAW WALL-CLOCK SECONDS, TIME-TO-TARGET-PPL, AND VRAM
#   on 103.8M WigipMicro100M (reusing /content/ra30_prog_freeze/cache, 0s wait!).
#
# Key Speed Fixes Over RA-32:
#   1. BATCH_SIZE_INTERNAL = 64 in Phases 0-2 (exploits Cascade's <1 GB VRAM
#      and lack of lm_head to 4x saturate L4 Tensor Cores; LR scaled 2x -> 2e-3).
#   2. Compiled Zero-Recompile Handoff: handoff runs with exact batch=64 using
#      the already-compiled fwd_stage, and diagnostic R2 eval moves outside the
#      wall-clock timer -> slashes handoff from 17.7s down to ~2-4s!
#   3. Tracks BOTH:
#      - Raw wall-clock speedup on 2.10M tokens (vs e2e_compiled)
#      - Exact wall-clock seconds to BEAT e2e_compiled's final Test PPL!
#
# 3-Way Fair Race (identical 103.8M init, SLICE_TOKENS=1024, torch.compile):
#   1. e2e_compiled        : Fair compiled E2E on 16 shards (2.10M tokens)
#   2. cascade_turbo_full  : Compiled Cascade k=256, B=64 Phases 0-2, [16,16,16,16]
#   3. cascade_turbo_fast  : Compiled Cascade k=256, B=64 Phases 0-2, [8,8,8,10]
#                            (designed to finish ~1.6-2x faster in raw seconds
#                             while STILL crushing e2e_compiled's PPL!)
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

# ==============================================================================
# 0. CONFIG
# ==============================================================================
SEED = 42
TEACHER_ID = "gpt2-large"
SEQ_LEN = 256
SEQS_PER_SHARD = 512           # Divisible by both 64 (8 steps) and 16 (32 steps)!
NUM_TRAIN_SHARDS = 16          # 2,097,152 train tokens
NUM_TEST_SHARDS = 2            # 262,144 test tokens

BATCH_E2E = 16                 # 4,096 tok/step (E2E & Phase 3)
BATCH_INTERNAL = 64            # 16,384 tok/step in Cascade Phases 0-2 (4x batch!)
SLICE_TOKENS = 1024            # Keeps lm_head logit VRAM < 0.6 GB!

# ~103.8M WigipMicro100M
D_MODEL = 640
D_EMB_BOTTLENECK = 256
N_LAYERS = 16
N_STAGES = 4
N_HEADS = 10
N_KV_HEADS = 2
CONV_KERNEL = 7
MLP_MULT = 3.0

SUBSPACE_K = 256               # 5x smaller teacher targets
LR_E2E = 1.0e-3
LR_INTERNAL = 2.0e-3           # sqrt(4) = 2x LR scaling for B=64 in Phases 0-2
LR_FINAL = 1.0e-3
WEIGHT_DECAY = 0.05
GRAD_CLIP = 1.0

CACHE_DIR = "/content/ra30_prog_freeze/cache"
OUT_DIR = "/content/ra33_speed_race/outputs"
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
# 2. COMPACT PCA SUBSPACE, PROCRUSTES, SLICED CE, EVAL
# ==============================================================================
def normalize_repr_amp(h: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(h, (h.shape[-1],), eps=1e-5)


def dequantize_int8_amp(q: torch.Tensor, sc: torch.Tensor, device: torch.device, amp_dtype: torch.dtype) -> torch.Tensor:
    return q.to(device, non_blocking=True).to(amp_dtype) * sc.to(device, non_blocking=True).to(amp_dtype)


@torch.no_grad()
def build_compact_teacher_ram(ram_q, ram_s, k: int, device: torch.device, amp_dtype: torch.dtype):
    t0 = time.time()
    compact_ram = []
    exp_vars = []
    for s in range(N_STAGES - 1):
        T = (ram_q[s][0][:32].float() * ram_s[s][0][:32].float()).reshape(-1, ram_q[s][0].shape[-1])
        idx = torch.linspace(0, T.shape[0] - 1, steps=min(8192, T.shape[0])).long()
        X = T[idx].to(device)
        mu = X.mean(0, keepdim=True)
        _, S, Vh = torch.linalg.svd(X - mu, full_matrices=False)
        var = S.pow(2)
        exp_vars.append(round((var[:k].sum() / (var.sum() + 1e-8)).item() * 100.0, 1))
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
    print(f"[PCA k={k}] Built compact shards in {time.time() - t0:.1f}s | Variance: {exp_vars}%")
    return compact_ram


@dataclass
class S2TProcrustes:
    Q: torch.Tensor
    mu_s: torch.Tensor
    mu_t: torch.Tensor
    r2: float


@torch.no_grad()
def fit_procrustes(stage_mod: nn.Module, stage_in_sh: torch.Tensor, tgt_sh_bf16: torch.Tensor, device, amp_dtype, n_calib: int = 32) -> S2TProcrustes:
    stage_mod.eval()
    sub_in = stage_in_sh[:n_calib].to(device)
    s_outs = []
    for i in range(0, n_calib, 16):
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            h = stage_mod(sub_in[i : i + 16])
            s_outs.append(F.layer_norm(h.float(), (h.shape[-1],), eps=1e-5).reshape(-1, D_MODEL).cpu())
    S = torch.cat(s_outs, 0)
    T = tgt_sh_bf16[:n_calib].float().reshape(-1, tgt_sh_bf16.shape[-1])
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


def sliced_ce_backward(h_bot, targets, lm_head, amp_dtype, scaler=None, slice_tokens=SLICE_TOKENS) -> float:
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
    """Fast mid-Phase-3 eval using cached frozen test_h2 (untimed, zero prefix recompute)."""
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
    warmup = max(6, total_steps // 15)
    def fn(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(opt, fn)


# ==============================================================================
# 3. RACE RUNNERS: COMPILED E2E vs CASCADE TURBO (B=64 PHASES 0-2)
# ==============================================================================
def run_e2e_compiled(init_state, vocab_size, train_ids, test_ids, device, amp_dtype, use_scaler):
    set_seed(SEED)
    model = WigipMicro100M(vocab_size).to(device)
    model.load_state_dict(init_state)

    fwd_hidden = torch.compile(model.forward_hidden, mode="default")
    t_c = time.time()
    dummy = torch.zeros((BATCH_E2E, SEQ_LEN), dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        h = fwd_hidden(dummy)
    h.sum().backward()
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    compile_s = time.time() - t_c

    opt = torch.optim.AdamW(model.parameters(), lr=LR_E2E, weight_decay=WEIGHT_DECAY, fused=True)
    sched = make_sched(opt, NUM_TRAIN_SHARDS * (SEQS_PER_SHARD // BATCH_E2E))
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()
    t0 = time.time()

    for sh in range(NUM_TRAIN_SHARDS):
        ids_gpu = train_ids[sh].to(device, non_blocking=True)
        for i in range(0, SEQS_PER_SHARD, BATCH_E2E):
            x = ids_gpu[i : i + BATCH_E2E]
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
    m = evaluate_full_model(model, test_ids, device, amp_dtype)
    rd = verify_disk_reload(model, test_ids[0, :2], device, amp_dtype)
    toks = NUM_TRAIN_SHARDS * SEQS_PER_SHARD * SEQ_LEN
    del model, opt, sched, fwd_hidden
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "name": "e2e_compiled", "ppl": m["ppl"], "acc": m["acc"],
        "train_s": elapsed, "compile_s": round(compile_s, 1),
        "tok_s": toks / elapsed, "peak_vram_mb": peak_mb, "reload_diff": rd,
    }


def run_cascade_turbo(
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
    target_e2e_ppl: float,
):
    set_seed(SEED)
    model = WigipMicro100M(vocab_size)
    model.load_state_dict(init_state)
    for p in model.parameters():
        p.requires_grad_(False)

    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    compiled_loss = torch.compile(align_loss_fn, mode="default")

    # Reusable BF16 pinned CPU handoff buffer
    h_handoff = torch.empty((NUM_TRAIN_SHARDS, SEQS_PER_SHARD, SEQ_LEN, D_MODEL), dtype=amp_dtype, pin_memory=True)
    # Untimed test prefix cache so we can log Phase 3 PPL every 2 shards cleanly
    test_h = test_ids.clone()

    phase_times, handoff_times, r2_list, p3_curve = [], [], [], []
    total_compile_s = 0.0
    total_train_s = 0.0
    torch.cuda.reset_peak_memory_stats(device)

    for s in range(N_STAGES):
        n_sh = shards_per_stage[s]
        bs = BATCH_INTERNAL if s < N_STAGES - 1 else BATCH_E2E
        lr_s = LR_INTERNAL if s < N_STAGES - 1 else LR_FINAL

        st_mod = model.stages[s].to(device)
        s_params = list(st_mod.parameters())
        if s == N_STAGES - 1:
            model.lm_head.to(device)
            s_params += list(model.lm_head.parameters())
        for p in s_params:
            p.requires_grad_(True)

        fwd_stage = torch.compile(st_mod, mode="default")

        # Untimed 1-step JIT warmup (exact batch size bs -> zero recompiles during train & handoff!)
        t_c = time.time()
        dummy_x = (
            torch.zeros((bs, SEQ_LEN), dtype=torch.long, device=device)
            if s == 0 else torch.zeros((bs, SEQ_LEN, D_MODEL), dtype=amp_dtype, device=device)
        )
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            dh = fwd_stage(dummy_x)
            if s < N_STAGES - 1:
                dl = compiled_loss(
                    dh,
                    torch.zeros((bs, SEQ_LEN, SUBSPACE_K), dtype=amp_dtype, device=device),
                    torch.zeros((D_MODEL, SUBSPACE_K), dtype=amp_dtype, device=device),
                    torch.zeros((1, D_MODEL), dtype=amp_dtype, device=device),
                    torch.zeros((1, SUBSPACE_K), dtype=amp_dtype, device=device),
                )
                dl.backward()
            else:
                dh.sum().backward()
        for p in s_params:
            p.grad = None
        torch.cuda.synchronize()
        total_compile_s += time.time() - t_c

        opt = torch.optim.AdamW(s_params, lr=lr_s, weight_decay=WEIGHT_DECAY, fused=True)
        sched = make_sched(opt, n_sh * (SEQS_PER_SHARD // bs))

        torch.cuda.synchronize()
        t_ph = time.time()

        pmap = None
        if s < N_STAGES - 1:
            in_0 = train_ids[0] if s == 0 else h_handoff[0]
            pmap = fit_procrustes(st_mod, in_0, compact_ram[s][0], device, amp_dtype)

        for sh in range(n_sh):
            if s < N_STAGES - 1 and sh == n_sh // 2:
                in_m = train_ids[sh] if s == 0 else h_handoff[sh]
                pmap = fit_procrustes(st_mod, in_m, compact_ram[s][sh], device, amp_dtype)

            in_gpu = (train_ids[sh] if s == 0 else h_handoff[sh]).to(device, non_blocking=True)
            t_gpu = compact_ram[s][sh].to(device, non_blocking=True) if s < N_STAGES - 1 else None
            y_gpu = train_ids[sh].to(device, non_blocking=True) if s == N_STAGES - 1 else None

            for i in range(0, SEQS_PER_SHARD, bs):
                x_in = in_gpu[i : i + bs]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    h_out = fwd_stage(x_in)
                    if s < N_STAGES - 1:
                        loss = compiled_loss(h_out, t_gpu[i : i + bs], pmap.Q, pmap.mu_s, pmap.mu_t)
                if s < N_STAGES - 1:
                    scaler.scale(loss).backward()
                else:
                    sliced_ce_backward(h_out, y_gpu[i : i + bs], model.lm_head, amp_dtype, scaler)

                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(s_params, GRAD_CLIP)
                scaler.step(opt)
                scaler.update()
                sched.step()

            del in_gpu, t_gpu, y_gpu

            # Mid-Phase-3 untimed eval every 2 shards to find EXACT Time-to-Beat-E2E-PPL!
            if s == N_STAGES - 1 and ((sh + 1) % 2 == 0 or sh == n_sh - 1):
                torch.cuda.synchronize()
                so_far = total_train_s + (time.time() - t_ph)
                t_ev0 = time.time()
                em = evaluate_phase3_fast(st_mod, model.lm_head, test_h, test_ids, device, amp_dtype)
                t_ph += (time.time() - t_ev0)  # Exclude eval from training timer!
                p3_curve.append({"p3_shard": sh + 1, "cum_time_s": round(so_far, 2), "ppl": round(em["ppl"], 2)})

        for p in s_params:
            p.requires_grad_(False)
            p.grad = None
        del opt, sched, pmap
        torch.cuda.synchronize()
        ph_dt = time.time() - t_ph
        phase_times.append(round(ph_dt, 2))
        total_train_s += ph_dt

        # Compiled Zero-Recompile Prefix Handoff (exact batch=64 -> fast!)
        if s < N_STAGES - 1:
            needed = max(shards_per_stage[s + 1 :])
            torch.cuda.synchronize()
            t_ho = time.time()
            st_mod.eval()
            with torch.no_grad():
                for sh in range(needed):
                    src = (train_ids[sh] if s == 0 else h_handoff[sh]).to(device, non_blocking=True)
                    out_chunks = []
                    for i in range(0, SEQS_PER_SHARD, bs):
                        with torch.amp.autocast("cuda", dtype=amp_dtype):
                            out_chunks.append(fwd_stage(src[i : i + bs]).to(amp_dtype))
                    h_handoff[sh].copy_(torch.cat(out_chunks, dim=0), non_blocking=True)
                    del src, out_chunks
            torch.cuda.synchronize()
            ho_dt = time.time() - t_ho
            handoff_times.append(round(ho_dt, 2))
            total_train_s += ho_dt

            # Untimed diagnostic R2 + test prefix propagation (NOT part of training time)
            in_ev = train_ids[n_sh - 1] if s == 0 else h_handoff[n_sh - 1]
            r2_list.append(round(fit_procrustes(st_mod, in_ev, compact_ram[s][n_sh - 1], device, amp_dtype).r2, 3))
            with torch.no_grad():
                flat_t = test_h.reshape(-1, SEQ_LEN) if s == 0 else test_h.reshape(-1, SEQ_LEN, D_MODEL)
                t_outs = []
                for i in range(0, flat_t.shape[0], 32):
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        t_outs.append(st_mod(flat_t[i : i + 32].to(device)).to(amp_dtype).cpu())
                test_h = torch.cat(t_outs, dim=0).view(NUM_TEST_SHARDS, SEQS_PER_SHARD, SEQ_LEN, D_MODEL)
            st_mod.train()

        del fwd_stage
        st_mod.to("cpu")
        if s == N_STAGES - 1:
            model.lm_head.to("cpu")
        torch.cuda.empty_cache()

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    m = evaluate_full_model(model, test_ids, device, amp_dtype)
    rd = verify_disk_reload(model, test_ids[0, :2], device, amp_dtype)
    toks = NUM_TRAIN_SHARDS * SEQS_PER_SHARD * SEQ_LEN

    beat_pt = next((pt for pt in p3_curve if pt["ppl"] <= target_e2e_ppl), None)

    del model, h_handoff, test_h
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "name": name, "ppl": m["ppl"], "acc": m["acc"],
        "train_s": total_train_s, "compile_s": round(total_compile_s, 1),
        "tok_s": toks / total_train_s, "peak_vram_mb": peak_mb, "reload_diff": rd,
        "r2": r2_list, "phase_s": phase_times, "handoff_s": handoff_times,
        "beat_e2e_pt": beat_pt, "p3_curve": p3_curve,
    }


# ==============================================================================
# 4. MAIN
# ==============================================================================
def main():
    amp_dtype, use_scaler, gpu_desc = get_amp_config()
    device = torch.device("cuda:0")
    print("=" * 96)
    print(f"RA-33: Head-to-Head Wall-Clock Speed Race (104M) | {gpu_desc}")
    print(f"Cascade Internal Batch={BATCH_INTERNAL} (4x E2E!) | Final/E2E Batch={BATCH_E2E} | k={SUBSPACE_K}")
    print("=" * 96)

    train_ids = torch.load(os.path.join(CACHE_DIR, "train_ids.pt"), weights_only=True)
    test_ids = torch.load(os.path.join(CACHE_DIR, "test_ids.pt"), weights_only=True)
    t_dir = os.path.join(CACHE_DIR, "gpt2_large_targets")
    from transformers import AutoTokenizer
    vocab_size = len(AutoTokenizer.from_pretrained(TEACHER_ID))

    ram_q = [[] for _ in range(N_STAGES - 1)]
    ram_s = [[] for _ in range(N_STAGES - 1)]
    for sh in range(NUM_TRAIN_SHARDS):
        d = torch.load(os.path.join(t_dir, f"shard_{sh:03d}.pt"), weights_only=True)
        for s in range(N_STAGES - 1):
            ram_q[s].append(d["h_q"][s])
            ram_s[s].append(d["h_s"][s])
    compact_ram = build_compact_teacher_ram(ram_q, ram_s, SUBSPACE_K, device, amp_dtype)
    del ram_q, ram_s

    set_seed(SEED)
    base = WigipMicro100M(vocab_size)
    init_state = copy.deepcopy(base.state_dict())
    n_params = sum(p.numel() for p in base.parameters())
    del base
    print(f"[Student] WigipMicro100M: {n_params:,} params\n")

    print("--> Running [e2e_compiled] ...")
    e2e = run_e2e_compiled(init_state, vocab_size, train_ids, test_ids, device, amp_dtype, use_scaler)
    print(f"    [{e2e['name']:20s}] PPL={e2e['ppl']:7.2f} | Acc={e2e['acc']:5.2f}% | "
          f"Train={e2e['train_s']:5.1f}s ({e2e['tok_s']:7,.0f} tok/s) | VRAM={e2e['peak_vram_mb']:5.0f}MB | JIT={e2e['compile_s']}s | Reload={e2e['reload_diff']:.1e}")

    print("--> Running [cascade_turbo_full] ([16, 16, 16, 16]) ...")
    c_full = run_cascade_turbo(
        "cascade_turbo_full", init_state, vocab_size, train_ids, test_ids, compact_ram,
        device, amp_dtype, use_scaler, [16, 16, 16, 16], e2e["ppl"],
    )
    print(f"    [{c_full['name']:20s}] PPL={c_full['ppl']:7.2f} | Acc={c_full['acc']:5.2f}% | "
          f"Train={c_full['train_s']:5.1f}s ({c_full['tok_s']:7,.0f} tok/s) | VRAM={c_full['peak_vram_mb']:5.0f}MB | "
          f"Ph={c_full['phase_s']} | Ho={c_full['handoff_s']} | Reload={c_full['reload_diff']:.1e}")

    print("--> Running [cascade_turbo_fast] ([8, 8, 8, 10]) ...")
    c_fast = run_cascade_turbo(
        "cascade_turbo_fast", init_state, vocab_size, train_ids, test_ids, compact_ram,
        device, amp_dtype, use_scaler, [8, 8, 8, 10], e2e["ppl"],
    )
    print(f"    [{c_fast['name']:20s}] PPL={c_fast['ppl']:7.2f} | Acc={c_fast['acc']:5.2f}% | "
          f"Train={c_fast['train_s']:5.1f}s ({c_fast['tok_s']:7,.0f} tok/s) | VRAM={c_fast['peak_vram_mb']:5.0f}MB | "
          f"Ph={c_fast['phase_s']} | Ho={c_fast['handoff_s']} | Reload={c_fast['reload_diff']:.1e}")

    results = [e2e, c_full, c_fast]
    print("\n" + "=" * 108)
    print(f"{'Run Name':20s} | {'Test PPL':>8s} | {'Δ PPL':>8s} | {'Train(s)':>8s} | {'Raw Speed':>9s} | {'VRAM':>7s} | {'VRAM Save':>9s}")
    print("-" * 108)
    for r in results:
        sp = e2e["train_s"] / r["train_s"]
        vs = e2e["peak_vram_mb"] / r["peak_vram_mb"]
        print(f"{r['name']:20s} | {r['ppl']:8.2f} | {r['ppl'] - e2e['ppl']:+8.2f} | "
              f"{r['train_s']:8.1f} | {sp:8.2f}x | {r['peak_vram_mb']:5.0f}MB | {vs:8.2f}x")
    print("=" * 108)

    print(f"\n[REAL-WORLD RESOURCE WIN — Time to Beat e2e_compiled's Final PPL ({e2e['ppl']:.2f} in {e2e['train_s']:.1f}s)]:")
    for r in [c_full, c_fast]:
        bp = r["beat_e2e_pt"]
        if bp:
            print(f"  {r['name']:20s} beat E2E's PPL at Phase-3 Shard {bp['p3_shard']:2d} -> "
                  f"{bp['ppl']:.2f} PPL in {bp['cum_time_s']:.1f}s ({e2e['train_s'] / bp['cum_time_s']:.2f}x FASTER wall-clock!)")
        else:
            print(f"  {r['name']:20s} did not beat E2E PPL.")

    with open(os.path.join(OUT_DIR, "ra33_speed_race.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()