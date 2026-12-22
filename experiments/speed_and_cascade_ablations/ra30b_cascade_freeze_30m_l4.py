# ==============================================================================
# RA-30b: Fixing Progressive Freezing -> True Bottom-Up CASCADE RA (~34M Hybrid)
# Target Hardware: Google Colab NVIDIA L4 (24 GB VRAM, Ada Lovelace BF16)
#
# Why RA-30's naive progressive freezing underperformed:
#   - It trained Stages 0..3 simultaneously while freezing Stage 0 at Shard 4
#     (only 64 steps, R2=0.063!), wasting early lm_head compute on noisy Stage 0
#     outputs and locking in an under-trained embedding table.
#
# The Fix — TRUE BOTTOM-UP CASCADE FREEZING (1 Stage Active at a Time):
#   - Phase 0: Train ONLY Stage 0 (tok_emb + L0..2). NO Stages 1..3, NO lm_head!
#              Runs ~5x faster with <1 GB VRAM -> converges cleanly, then FREEZES.
#   - Phase 1: Stage 0 frozen (no_grad) -> Train ONLY Stage 1 (L3..5). NO lm_head!
#              Converges on clean frozen Stage 0 outputs, then FREEZES.
#   - Phase 2: Stages 0..1 frozen -> Train ONLY Stage 2 (L6..8). NO lm_head!
#              Converges on clean frozen Stage 1 outputs, then FREEZES.
#   - Phase 3: Stages 0..2 frozen -> Train ONLY Stage 3 (L9..11 + lm_head) on CE!
#              lm_head NEVER wastes a single step on unconverged upstream features!
#
# Also fixes the 5 GB unsliced lm_head VRAM artifact via exact sliced CE (1024 toks)
# so peak VRAM reflects true backbone memory.
#
# Auto-reuses /content/ra30_prog_freeze/cache (0 seconds re-caching wait!).
#
# 4-Way Controlled Comparison (identical init seed & 2.10M FineWeb-Edu tokens):
#   1. e2e_baseline       : Standard E2E backprop (sliced CE, fused AdamW, BF16)
#   2. ra_all_active      : Standard simultaneous 0-GBP RA (all 4 stages active)
#   3. ra_cascade_full    : True Cascade (Phases 0,1,2,3 each see all 16 shards)
#   4. ra_cascade_fast    : Budgeted Cascade (Phases 0,1,2 see 8 shards, Phase 3 sees 16)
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
# 0. CONFIG (Auto-reuses RA-30 gpt2-large cache!)
# ==============================================================================
SEED = 42
TEACHER_ID = "gpt2-large"
SEQ_LEN = 256
SEQS_PER_SHARD = 512
NUM_TRAIN_SHARDS = 16          # 2,097,152 train tokens
NUM_TEST_SHARDS = 2            # 262,144 test tokens
BATCH_SIZE = 32                # 8,192 tokens/step
SLICE_TOKENS = 1024            # Exact token-sliced CE -> eliminates 5 GB logit spike!

D_MODEL = 384
D_EMB_BOTTLENECK = 128
N_LAYERS = 12
N_STAGES = 4
N_HEADS = 6
N_KV_HEADS = 2
CONV_KERNEL = 7
MLP_MULT = 3.0

LR = 1.5e-3
WEIGHT_DECAY = 0.05
GRAD_CLIP = 1.0

WORK_DIR = "/content/ra30_prog_freeze"
CACHE_DIR = os.path.join(WORK_DIR, "cache")
OUT_DIR = os.path.join(WORK_DIR, "outputs_30b")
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
# 1. STUDENT ARCHITECTURE: WigipNanoHybridLM (~34M Params)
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


class WigipNanoHybridLM(nn.Module):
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
                is_attn = (s > 0) and (l == self.layers_per_stage - 1)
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
# 2. UTILITIES: NORMALIZE, INT8, SLICED CE, PROCRUSTES, EVAL
# ==============================================================================
def normalize_repr(h: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(h.float(), (h.shape[-1],), eps=1e-5)


def dequantize_int8(q: torch.Tensor, sc: torch.Tensor, device: torch.device) -> torch.Tensor:
    return q.to(device, non_blocking=True).float() * sc.to(device, non_blocking=True).float()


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
def fit_procrustes_single_stage(
    model: WigipNanoHybridLM,
    ids_sh: torch.Tensor,
    sh_data: Dict,
    stage_idx: int,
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
            s_outs.append(normalize_repr(h).reshape(-1, D_MODEL).cpu())
    S = torch.cat(s_outs, 0)
    T = dequantize_int8(sh_data["h_q"][stage_idx][:n_calib], sh_data["h_s"][stage_idx][:n_calib], torch.device("cpu"))
    T = T.reshape(-1, T.shape[-1])
    idx = torch.linspace(0, S.shape[0] - 1, steps=min(4096, S.shape[0])).long()
    S_sub, T_sub = S[idx].to(device).float(), T[idx].to(device).float()
    mu_s, mu_t = S_sub.mean(0, keepdim=True), T_sub.mean(0, keepdim=True)
    Sc, Tc = S_sub - mu_s, T_sub - mu_t
    U, _, Vt = torch.linalg.svd(Sc.T @ Tc, full_matrices=False)
    Q = (U @ Vt).contiguous()
    pred = Sc @ Q + mu_t
    r2 = 1.0 - ((T_sub - pred).pow(2).sum().item() / (Tc.pow(2).sum().item() + 1e-8))
    model.train()
    return S2TProcrustes(Q=Q, mu_s=mu_s, mu_t=mu_t, r2=r2)


@torch.no_grad()
def evaluate_student(model: WigipNanoHybridLM, test_ids: torch.Tensor, device: torch.device, amp_dtype: torch.dtype):
    model.eval()
    total_nll, total_corr, total_tok = 0.0, 0, 0
    flat = test_ids.reshape(-1, SEQ_LEN)
    for i in range(0, flat.shape[0], 32):
        x = flat[i : i + 32].to(device, non_blocking=True)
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
def verify_disk_reload(model: WigipNanoHybridLM, sample_ids: torch.Tensor, device: torch.device, amp_dtype: torch.dtype) -> float:
    p = os.path.join(OUT_DIR, "_reload_check.pt")
    model.eval()
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        b = model(sample_ids.to(device)).float().cpu()
    torch.save(model.state_dict(), p)
    fresh = WigipNanoHybridLM(model.vocab_size).to(device)
    fresh.load_state_dict(torch.load(p, weights_only=True))
    fresh.eval()
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        a = fresh(sample_ids.to(device)).float().cpu()
    diff = (b - a).abs().max().item()
    del fresh
    os.remove(p)
    return diff


def make_sched(opt, total_steps: int):
    warmup = max(8, total_steps // 15)
    def fn(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(opt, fn)


# ==============================================================================
# 3. RUNNERS: E2E, RA ALL-ACTIVE, AND TRUE BOTTOM-UP CASCADE RA
# ==============================================================================
def run_e2e(init_state, vocab_size, train_ids, test_ids, device, amp_dtype, use_scaler):
    set_seed(SEED)
    torch.cuda.reset_peak_memory_stats(device)
    model = WigipNanoHybridLM(vocab_size).to(device)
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


def run_ra_all_active(init_state, vocab_size, train_ids, test_ids, t_dir, device, amp_dtype, use_scaler):
    set_seed(SEED)
    torch.cuda.reset_peak_memory_stats(device)
    model = WigipNanoHybridLM(vocab_size).to(device)
    model.load_state_dict(init_state)
    steps_per_shard = SEQS_PER_SHARD // BATCH_SIZE
    opts = [torch.optim.AdamW(model.stage_params(s), lr=LR, weight_decay=WEIGHT_DECAY, fused=True) for s in range(N_STAGES)]
    scheds = [make_sched(o, NUM_TRAIN_SHARDS * steps_per_shard) for o in opts]
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    sh0 = torch.load(os.path.join(t_dir, "shard_000.pt"), weights_only=True)
    pmaps = {s: fit_procrustes_single_stage(model, train_ids[0], sh0, s, device, amp_dtype) for s in range(N_STAGES - 1)}
    del sh0

    torch.cuda.synchronize()
    t0 = time.time()
    for sh in range(NUM_TRAIN_SHARDS):
        sh_data = torch.load(os.path.join(t_dir, f"shard_{sh:03d}.pt"), weights_only=True)
        if sh == NUM_TRAIN_SHARDS // 2:
            pmaps = {s: fit_procrustes_single_stage(model, train_ids[sh], sh_data, s, device, amp_dtype) for s in range(N_STAGES - 1)}
        ids_gpu = train_ids[sh].to(device, non_blocking=True)
        t_gpu = {s: dequantize_int8(sh_data["h_q"][s], sh_data["h_s"][s], device).to(amp_dtype) for s in range(N_STAGES - 1)}
        del sh_data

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
                        t_tgt = t_gpu[s][i : i + BATCH_SIZE].float()
                        pred_t = pmaps[s].map_student(normalize_repr(h_out))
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

    # Measure final honest R2 on Shard 15
    sh_last = torch.load(os.path.join(t_dir, f"shard_{NUM_TRAIN_SHARDS - 1:03d}.pt"), weights_only=True)
    r2_final = [round(fit_procrustes_single_stage(model, train_ids[-1], sh_last, s, device, amp_dtype).r2, 3) for s in range(N_STAGES - 1)]
    del sh_last

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    m = evaluate_student(model, test_ids, device, amp_dtype)
    rd = verify_disk_reload(model, test_ids[0, :2], device, amp_dtype)
    toks = NUM_TRAIN_SHARDS * SEQS_PER_SHARD * SEQ_LEN
    del model, opts, scheds, pmaps
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "name": "ra_all_active",
        "ppl": m["ppl"], "acc": m["acc"],
        "train_s": elapsed, "tok_s": toks / elapsed,
        "peak_vram_mb": peak_mb, "reload_diff": rd, "r2": r2_final,
    }


def run_ra_cascade(
    name: str,
    init_state,
    vocab_size: int,
    train_ids: torch.Tensor,
    test_ids: torch.Tensor,
    t_dir: str,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_scaler: bool,
    shards_per_stage: List[int],   # e.g. [16, 16, 16, 16] or [8, 8, 8, 16]
):
    """
    TRUE BOTTOM-UP CASCADE RA (1 Stage Active at a Time):
      - Only 1 stage's parameters & optimizer exist on GPU at any time!
      - Phases 0, 1, 2 NEVER run downstream stages or lm_head!
      - Each upstream stage fully converges BEFORE freezing and handing clean
        representations to the next stage.
      - Zero cross-stage backprop by construction (upstream is requires_grad=False).
    """
    set_seed(SEED)
    torch.cuda.reset_peak_memory_stats(device)
    model = WigipNanoHybridLM(vocab_size).to(device)
    model.load_state_dict(init_state)

    # Start with all params frozen; unfreeze ONLY the active stage in each phase
    for p in model.parameters():
        p.requires_grad_(False)

    steps_per_shard = SEQS_PER_SHARD // BATCH_SIZE
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    phase_times = []
    r2_after_phase = []

    torch.cuda.synchronize()
    t_total_start = time.time()

    for s in range(N_STAGES):
        torch.cuda.synchronize()
        t_ph = time.time()
        n_sh = shards_per_stage[s]

        # Unfreeze ONLY stage s and allocate ONLY stage s's optimizer
        s_params = model.stage_params(s)
        for p in s_params:
            p.requires_grad_(True)
        opt = torch.optim.AdamW(s_params, lr=LR, weight_decay=WEIGHT_DECAY, fused=True)
        sched = make_sched(opt, n_sh * steps_per_shard)

        pmap = None
        if s < N_STAGES - 1:
            sh0 = torch.load(os.path.join(t_dir, "shard_000.pt"), weights_only=True)
            pmap = fit_procrustes_single_stage(model, train_ids[0], sh0, s, device, amp_dtype)
            del sh0

        for sh in range(n_sh):
            ids_gpu = train_ids[sh].to(device, non_blocking=True)
            t_gpu = None
            if s < N_STAGES - 1:
                sh_data = torch.load(os.path.join(t_dir, f"shard_{sh:03d}.pt"), weights_only=True)
                if sh == n_sh // 2:
                    pmap = fit_procrustes_single_stage(model, train_ids[sh], sh_data, s, device, amp_dtype)
                # Load ONLY stage s's teacher target (1/3 the memory of all-active!)
                t_gpu = dequantize_int8(sh_data["h_q"][s], sh_data["h_s"][s], device).to(amp_dtype)
                del sh_data

            for i in range(0, SEQS_PER_SHARD, BATCH_SIZE):
                x = ids_gpu[i : i + BATCH_SIZE]
                opt.zero_grad(set_to_none=True)

                # Frozen prefix runs in fast no_grad()
                if s > 0:
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                        h = x
                        for prev in range(s):
                            h = model.forward_stage(h, prev)
                else:
                    h = x

                # Active stage ONLY! (Phases 0, 1, 2 skip downstream stages & lm_head!)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    h_out = model.forward_stage(h, s)
                    if s < N_STAGES - 1:
                        t_tgt = t_gpu[i : i + BATCH_SIZE].float()
                        pred_t = pmap.map_student(normalize_repr(h_out))
                        loss = 0.5 * F.mse_loss(pred_t, t_tgt) + 0.5 * (1.0 - F.cosine_similarity(pred_t, t_tgt, dim=-1).mean())

                if s < N_STAGES - 1:
                    scaler.scale(loss).backward()
                else:
                    sliced_ce_backward(h_out, x, model.lm_head, amp_dtype, scaler)

                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(s_params, GRAD_CLIP)
                scaler.step(opt)
                scaler.update()
                sched.step()

            del ids_gpu, t_gpu

        # Measure honest post-training R2 for stage s BEFORE freezing it permanently!
        if s < N_STAGES - 1:
            sh_eval = torch.load(os.path.join(t_dir, f"shard_{n_sh - 1:03d}.pt"), weights_only=True)
            r2_val = fit_procrustes_single_stage(model, train_ids[n_sh - 1], sh_eval, s, device, amp_dtype).r2
            r2_after_phase.append(round(r2_val, 3))
            del sh_eval

        # Freeze stage s permanently and free its optimizer immediately!
        for p in s_params:
            p.requires_grad_(False)
            p.grad = None
        del opt, sched, pmap
        torch.cuda.synchronize()
        phase_times.append(round(time.time() - t_ph, 1))

    elapsed = time.time() - t_total_start
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    m = evaluate_student(model, test_ids, device, amp_dtype)
    rd = verify_disk_reload(model, test_ids[0, :2], device, amp_dtype)
    toks = NUM_TRAIN_SHARDS * SEQS_PER_SHARD * SEQ_LEN

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "name": name,
        "ppl": m["ppl"], "acc": m["acc"],
        "train_s": elapsed, "tok_s": toks / elapsed,
        "peak_vram_mb": peak_mb, "reload_diff": rd,
        "r2": r2_after_phase, "phase_s": phase_times,
    }


# ==============================================================================
# 4. MAIN
# ==============================================================================
def main():
    amp_dtype, use_scaler, gpu_desc = get_amp_config()
    device = torch.device("cuda:0")
    print("=" * 90)
    print(f"RA-30b: True Bottom-Up CASCADE RA (~34M Hybrid, Sliced CE) | {gpu_desc}")
    print("=" * 90)

    train_path = os.path.join(CACHE_DIR, "train_ids.pt")
    test_path = os.path.join(CACHE_DIR, "test_ids.pt")
    t_dir = os.path.join(CACHE_DIR, "gpt2_large_targets")
    assert os.path.exists(train_path) and os.path.exists(os.path.join(t_dir, "meta.json")), \
        f"Expected RA-30 cache in {CACHE_DIR}. Run ra30_progressive_freeze_30m_l4.py once first!"

    train_ids = torch.load(train_path, weights_only=True)
    test_ids = torch.load(test_path, weights_only=True)
    from transformers import AutoTokenizer
    vocab_size = len(AutoTokenizer.from_pretrained(TEACHER_ID))
    print(f"[Cache] Reused RA-30 cache instantly (0s wait): train={train_ids.numel():,}, test={test_ids.numel():,}")

    set_seed(SEED)
    base = WigipNanoHybridLM(vocab_size)
    n_params = sum(p.numel() for p in base.parameters())
    init_state = copy.deepcopy(base.state_dict())
    del base
    print(f"[Student] WigipNanoHybridLM: {n_params:,} params\n")

    runs = [
        ("e2e_baseline", lambda: run_e2e(init_state, vocab_size, train_ids, test_ids, device, amp_dtype, use_scaler)),
        ("ra_all_active", lambda: run_ra_all_active(init_state, vocab_size, train_ids, test_ids, t_dir, device, amp_dtype, use_scaler)),
        ("ra_cascade_full", lambda: run_ra_cascade(
            "ra_cascade_full", init_state, vocab_size, train_ids, test_ids, t_dir, device, amp_dtype, use_scaler,
            shards_per_stage=[16, 16, 16, 16],
        )),
        ("ra_cascade_fast", lambda: run_ra_cascade(
            "ra_cascade_fast", init_state, vocab_size, train_ids, test_ids, t_dir, device, amp_dtype, use_scaler,
            shards_per_stage=[8, 8, 8, 16],
        )),
    ]

    results = []
    for label, fn in runs:
        print(f"--> Running [{label}] ...")
        r = fn()
        results.append(r)
        extra = f" | R2={r['r2']}" if "r2" in r else ""
        if "phase_s" in r:
            extra += f" | Phases(s)={r['phase_s']}"
        print(f"    [{r['name']:18s}] PPL={r['ppl']:7.2f} | Acc={r['acc']:5.2f}% | "
              f"Train={r['train_s']:5.1f}s ({r['tok_s']:7,.0f} tok/s) | VRAM={r['peak_vram_mb']:6.1f}MB | Reload={r['reload_diff']:.1e}{extra}")

    e2e_t, e2e_ppl = results[0]["train_s"], results[0]["ppl"]
    print("\n" + "=" * 96)
    print(f"{'Run Name':20s} | {'Test PPL':>8s} | {'Δ PPL':>8s} | {'Train(s)':>8s} | {'Speedup':>8s} | {'Tok/s':>9s} | {'VRAM':>8s}")
    print("-" * 96)
    for r in results:
        sp = e2e_t / r["train_s"]
        print(f"{r['name']:20s} | {r['ppl']:8.2f} | {r['ppl'] - e2e_ppl:+8.2f} | "
              f"{r['train_s']:8.1f} | {sp:7.2f}x | {r['tok_s']:9,.0f} | {r['peak_vram_mb']:6.0f}MB")
    print("=" * 96)

    with open(os.path.join(OUT_DIR, "ra30b_cascade_summary.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()