# ==============================================================================
# RA-37b: Continue Wigip Delta-1B (1.04B) Cascade RA -> 50.07M Tokens (Colab L4)
#
# Resumes directly from:
#   /content/ra37_wigip_1b_qwen/checkpoints/WigipDelta1B_Cascade_15M.pt
#   (15.73M tokens | 112.35 PPL | 23.78% Acc | R2=[0.917, 0.810, 0.768])
#
# Adds +262 fresh FineWeb-Edu shards (+34.34M tokens -> 50.07M cumulative) on
# the EXACT same held-out test_ids.pt for apples-to-apples PPL tracking!
#
# Overnight Safety Features:
#   - Cleans Part-1 temporary handoff/teacher cache (~34 GB freed) before Part 2.
#   - Streams fresh FineWeb-Edu shards 120..381 (zero overlap with Part 1).
#   - Deletes Qwen2.5-3B permanently before student training/eval.
#   - Gentler continuation LRs (3.5e-4 Ph0-2, 4.0e-4 Ph3) to preserve R2=0.917+.
#   - Saves stage checkpoints + final WigipDelta1B_Cascade_50M.pt (0.0e+00 reload)
#     + prints a standalone text generation sample at the end!
# ==============================================================================

import os
import gc
import glob
import math
import time
import json
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# 0. CONFIG
# ==============================================================================
SEED = 43                      # Fresh seed for Part 2
TEACHER_ID = "Qwen/Qwen2.5-3B"
DATASET_ID = "HuggingFaceFW/fineweb-edu"
DATASET_SUBSET = "sample-10BT"

SEQ_LEN = 256
PHASE02_SEQ_LEN = 128
SEQS_PER_SHARD = 512           # 131,072 tokens / shard

PREV_TEST_SHARDS = 2
PREV_TRAIN_SHARDS = 120        # 15,728,640 tokens already trained in RA-37
NEW_TRAIN_SHARDS = 262         # +34,340,864 tokens -> 50,069,504 total (~2.75h)

BATCH_SIZE = 16
SLICE_TOKENS = 512

# Exact WigipDelta1B architecture from RA-37 (1,040,153,344 params)
D_MODEL = 1792
D_EMB_BOTTLENECK = 512
N_LAYERS = 24
N_STAGES = 4
N_HEADS = 14
N_KV_HEADS = 2
CONV_KERNEL = 7
MLP_HIDDEN = 5120

SUBSPACE_K = 256
TEACHER_TAPS = [9, 18, 27]

LR_PHASE02 = 3.5e-4            # Gentler continuation LR for already-aligned stages
LR_PHASE3 = 4.0e-4             # Clean Phase-3 refinement LR
WEIGHT_DECAY = 0.05
GRAD_CLIP = 1.0
PROCRUSTES_REFRESH_EVERY = 16

BASE_DIR = "/content/ra37_wigip_1b_qwen"
PREV_CKPT = os.path.join(BASE_DIR, "checkpoints", "WigipDelta1B_Cascade_15M.pt")
PREV_TEST_IDS = os.path.join(BASE_DIR, "cache_k256", "test_ids.pt")

P2_DIR = os.path.join(BASE_DIR, "part2_50m")
CACHE_DIR = os.path.join(P2_DIR, "cache_k256")
HANDOFF_DIR = os.path.join(P2_DIR, "handoff_int8")
CKPT_DIR = os.path.join(P2_DIR, "checkpoints")
for d in (CACHE_DIR, HANDOFF_DIR, CKPT_DIR):
    os.makedirs(d, exist_ok=True)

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
# 1. STUDENT ARCHITECTURE: WigipDelta1B (Exact match to RA-37)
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
    def __init__(self, d: int, h: int = MLP_HIDDEN):
        super().__init__()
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


class WigipDelta1B(nn.Module):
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

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = input_ids
        for st in self.stages:
            h = st(h)
        return h

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.forward_hidden(input_ids))


# ==============================================================================
# 2. CLEANUP PART-1 SCRATCH + STREAM FRESH SHARDS 120..381 + QWEN2.5-3B CACHE
# ==============================================================================
def cleanup_part1_temp():
    removed = 0
    for pattern in [
        os.path.join(BASE_DIR, "handoff_int8", "h_sh_*.pt"),
        os.path.join(BASE_DIR, "cache_k256", "t_sh_*.pt"),
    ]:
        for fp in glob.glob(pattern):
            try:
                os.remove(fp)
                removed += 1
            except OSError:
                pass
    if removed:
        print(f"[Cleanup] Freed Part-1 temp scratch ({removed} files removed; kept checkpoint & test_ids.pt)")


def quantize_int8_per_token(x: torch.Tensor):
    sc = (x.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-6)
    q = torch.clamp(torch.round(x / sc), -127, 127).to(torch.int8)
    return q, sc.to(torch.float16)


def dequantize_int8(q: torch.Tensor, sc: torch.Tensor, device: torch.device, amp_dtype: torch.dtype) -> torch.Tensor:
    return q.to(device, non_blocking=True).to(amp_dtype) * sc.to(device, non_blocking=True).to(amp_dtype)


def prepare_part2_tokens_and_teacher(device: torch.device, amp_dtype: torch.dtype):
    assert os.path.exists(PREV_TEST_IDS), f"Missing Part-1 test_ids.pt at {PREV_TEST_IDS}"
    test_ids = torch.load(PREV_TEST_IDS, weights_only=True)

    meta_p = os.path.join(CACHE_DIR, "meta.json")
    train_p = os.path.join(CACHE_DIR, "train_ids_p2.pt")
    if os.path.exists(meta_p) and os.path.exists(train_p):
        with open(meta_p) as f:
            meta = json.load(f)
        if meta.get("n_train_shards") == NEW_TRAIN_SHARDS:
            print(f"[Cache] Reusing existing {NEW_TRAIN_SHARDS}-shard Part-2 Qwen2.5-3B cache (0s wait!)")
            return torch.load(train_p, weights_only=True), test_ids, meta["vocab_size"]

    from datasets import load_dataset
    from transformers import AutoTokenizer, AutoModelForCausalLM

    skip_seqs = (PREV_TEST_SHARDS + PREV_TRAIN_SHARDS) * SEQS_PER_SHARD
    need_seqs = NEW_TRAIN_SHARDS * SEQS_PER_SHARD
    print(f"[Data] Streaming FineWeb-Edu: skipping first {skip_seqs:,} seqs (Part 1), taking {need_seqs:,} fresh seqs (+34.34M toks)...")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(TEACHER_ID)
    vocab_size = len(tok)
    ds = load_dataset(DATASET_ID, name=DATASET_SUBSET, split="train", streaming=True)

    buf, seqs = [], []
    skipped = 0
    eos = tok.eos_token_id
    for row in ds:
        ids = tok.encode(row["text"], add_special_tokens=False)
        buf.extend(ids)
        buf.append(eos)
        while len(buf) >= SEQ_LEN:
            chunk = buf[:SEQ_LEN]
            buf = buf[SEQ_LEN:]
            if skipped < skip_seqs:
                skipped += 1
            else:
                seqs.append(chunk)
                if len(seqs) >= need_seqs:
                    break
        if len(seqs) >= need_seqs:
            break

    train_ids = torch.tensor(seqs, dtype=torch.int32).reshape(NEW_TRAIN_SHARDS, SEQS_PER_SHARD, SEQ_LEN)
    torch.save(train_ids, train_p)
    del seqs, buf
    print(f"[Data] Saved {NEW_TRAIN_SHARDS} fresh train shards (+34.34M toks) in {time.time() - t0:.1f}s")

    # Single-pass Qwen2.5-3B k=256 PCA teacher caching (~40 min, ~13 GB disk)
    print(f"[Teacher] Loading {TEACHER_ID} in {amp_dtype} to cache {NEW_TRAIN_SHARDS} fresh k={SUBSPACE_K} INT8 shards...")
    t_load = time.time()
    teacher = AutoModelForCausalLM.from_pretrained(TEACHER_ID, dtype=amp_dtype).to(device)
    teacher.eval()

    V_list, mu_list, var_list = [], [], []
    with torch.no_grad():
        cal_x = train_ids[0, :32].long().to(device)
        tap_buf = [[] for _ in range(len(TEACHER_TAPS))]
        for i in range(0, 32, 8):
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = teacher(input_ids=cal_x[i : i + 8], output_hidden_states=True, use_cache=False)
            for idx_t, l_idx in enumerate(TEACHER_TAPS):
                tap_buf[idx_t].append(out.hidden_states[l_idx].float())
        for idx_t in range(len(TEACHER_TAPS)):
            X = torch.cat(tap_buf[idx_t], dim=0).reshape(-1, tap_buf[idx_t][0].shape[-1])
            mu = X.mean(0, keepdim=True)
            _, S_sv, Vh = torch.linalg.svd(X - mu, full_matrices=False)
            var_ret = (S_sv[:SUBSPACE_K].pow(2).sum() / (S_sv.pow(2).sum() + 1e-8)).item() * 100.0
            V_list.append(Vh[:SUBSPACE_K].T.contiguous().to(amp_dtype))
            mu_list.append(mu.to(amp_dtype))
            var_list.append(round(var_ret, 1))
        del cal_x, tap_buf, out
    print(f"[Teacher PCA] k={SUBSPACE_K} variance retained: {var_list}% (fit in {time.time() - t_load:.1f}s)")

    t_c = time.time()
    with torch.no_grad():
        for sh in range(NEW_TRAIN_SHARDS):
            sh_p = os.path.join(CACHE_DIR, f"t_sh_{sh:03d}.pt")
            if os.path.exists(sh_p):
                continue
            x_sh = train_ids[sh][:, :PHASE02_SEQ_LEN].long()
            q_lists = [[] for _ in range(len(TEACHER_TAPS))]
            s_lists = [[] for _ in range(len(TEACHER_TAPS))]
            for i in range(0, SEQS_PER_SHARD, 32):
                xb = x_sh[i : i + 32].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = teacher(input_ids=xb, output_hidden_states=True, use_cache=False)
                    for idx_t, l_idx in enumerate(TEACHER_TAPS):
                        h = out.hidden_states[l_idx]
                        proj = F.layer_norm((h - mu_list[idx_t]) @ V_list[idx_t], (SUBSPACE_K,), eps=1e-5)
                        q, sc = quantize_int8_per_token(proj)
                        q_lists[idx_t].append(q.cpu())
                        s_lists[idx_t].append(sc.cpu())
            torch.save(
                {"q": [torch.cat(ql, 0) for ql in q_lists], "s": [torch.cat(sl, 0) for sl in s_lists]},
                sh_p,
            )
            if (sh + 1) % 30 == 0 or sh == NEW_TRAIN_SHARDS - 1:
                dt = time.time() - t_c
                tok_s = ((sh + 1) * SEQS_PER_SHARD * PHASE02_SEQ_LEN) / max(dt, 1e-3)
                print(f"  [Teacher Cache] Shard {sh + 1:3d}/{NEW_TRAIN_SHARDS} ({dt/60:5.1f}m | {tok_s:,.0f} tok/s)")

    # PERMANENTLY DELETE TEACHER BEFORE STUDENT TRAINING!
    del teacher, V_list, mu_list
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Teacher] Permanently deleted {TEACHER_ID} from GPU/RAM.")

    with open(meta_p, "w") as f:
        json.dump({"teacher": TEACHER_ID, "vocab_size": vocab_size, "n_train_shards": NEW_TRAIN_SHARDS, "var_retained": var_list}, f, indent=2)
    return train_ids, test_ids, vocab_size


# ==============================================================================
# 3. PROCRUSTES, COMPILED LOSSES, EVAL, GENERATION SAMPLE
# ==============================================================================
@dataclass
class S2TProcrustes:
    Q: torch.Tensor
    mu_s: torch.Tensor
    mu_t: torch.Tensor
    r2: float


def load_teacher_target_shard(stage_idx: int, sh: int, device: torch.device, amp_dtype: torch.dtype) -> torch.Tensor:
    d = torch.load(os.path.join(CACHE_DIR, f"t_sh_{sh:03d}.pt"), weights_only=True)
    return dequantize_int8(d["q"][stage_idx], d["s"][stage_idx], device, amp_dtype)


def load_handoff_shard(sh: int, seq_len: int, device: torch.device, amp_dtype: torch.dtype) -> torch.Tensor:
    d = torch.load(os.path.join(HANDOFF_DIR, f"h_sh_{sh:03d}.pt"), weights_only=True)
    return dequantize_int8(d["q"][:, :seq_len, :], d["s"][:, :seq_len, :], device, amp_dtype)


@torch.no_grad()
def fit_procrustes(stage_mod, stage_idx, sh, train_ids, device, amp_dtype, n_calib: int = 32) -> S2TProcrustes:
    stage_mod.eval()
    if stage_idx == 0:
        sub_in = train_ids[sh, :n_calib, :PHASE02_SEQ_LEN].long().to(device)
    else:
        sub_in = load_handoff_shard(sh, PHASE02_SEQ_LEN, device, amp_dtype)[:n_calib]
    tgt = load_teacher_target_shard(stage_idx, sh, device, amp_dtype)[:n_calib].float().reshape(-1, SUBSPACE_K)

    s_outs = []
    for i in range(0, n_calib, 8):
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            h = stage_mod(sub_in[i : i + 8])
            s_outs.append(F.layer_norm(h.float(), (h.shape[-1],), eps=1e-5).reshape(-1, D_MODEL))
    S = torch.cat(s_outs, 0)
    idx = torch.linspace(0, S.shape[0] - 1, steps=min(3072, S.shape[0])).long()
    S_sub, T_sub = S[idx], tgt[idx]
    mu_s, mu_t = S_sub.mean(0, keepdim=True), T_sub.mean(0, keepdim=True)
    Sc, Tc = S_sub - mu_s, T_sub - mu_t
    U, _, Vt = torch.linalg.svd(Sc.T @ Tc, full_matrices=False)
    Q = (U @ Vt).contiguous()
    r2 = 1.0 - ((T_sub - (Sc @ Q + mu_t)).pow(2).sum().item() / (Tc.pow(2).sum().item() + 1e-8))
    stage_mod.train()
    return S2TProcrustes(Q=Q.to(amp_dtype), mu_s=mu_s.to(amp_dtype), mu_t=mu_t.to(amp_dtype), r2=r2)


def align_loss_fn(h_out, t_tgt, Q, mu_s, mu_t):
    s_n = F.layer_norm(h_out, (h_out.shape[-1],), eps=1e-5)
    pred = (s_n - mu_s) @ Q + mu_t
    return 0.5 * F.mse_loss(pred, t_tgt) + 0.5 * (1.0 - F.cosine_similarity(pred, t_tgt, dim=-1).mean())


def ce_chunk_fn(hs, ys, W, scale: float):
    logits = F.linear(hs, W).float()
    return F.cross_entropy(logits, ys, reduction="sum") * scale


def compiled_sliced_ce_backward(h_bot, targets, lm_head, amp_dtype, ce_fn, scaler=None):
    h_flat = h_bot[:, :-1, :].reshape(-1, h_bot.shape[-1])
    y_flat = targets[:, 1:].reshape(-1)
    n_tok = h_flat.shape[0]
    scale = 1.0 / n_tok
    h_det = h_flat.detach().requires_grad_(True)
    for i in range(0, n_tok, SLICE_TOKENS):
        hs = h_det[i : i + SLICE_TOKENS]
        ys = y_flat[i : i + SLICE_TOKENS]
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            loss_s = ce_fn(hs, ys, lm_head.weight, scale)
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss_s).backward()
        else:
            loss_s.backward()
    h_flat.backward(h_det.grad)


@torch.no_grad()
def evaluate_phase3_fast(st3, lm_head, test_h, test_ids, device, amp_dtype):
    st3.eval()
    nll, corr, tok = 0.0, 0, 0
    flat_h = test_h.reshape(-1, SEQ_LEN, D_MODEL)
    flat_y = test_ids.reshape(-1, SEQ_LEN)
    for i in range(0, flat_h.shape[0], 8):
        h = flat_h[i : i + 8].to(device, non_blocking=True)
        y = flat_y[i : i + 8].long().to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = lm_head(st3(h))
        sl = logits[:, :-1, :].float()
        yt = y[:, 1:]
        nll += F.cross_entropy(sl.reshape(-1, sl.size(-1)), yt.reshape(-1), reduction="sum").item()
        corr += (sl.argmax(-1) == yt).sum().item()
        tok += yt.numel()
    st3.train()
    ce = nll / tok
    return {"ppl": math.exp(min(ce, 20.0)), "acc": 100.0 * corr / tok, "ce": ce}


@torch.no_grad()
def evaluate_full_model(model, test_ids, device, amp_dtype):
    model.to(device).eval()
    nll, corr, tok = 0.0, 0, 0
    flat = test_ids.reshape(-1, SEQ_LEN)
    for i in range(0, flat.shape[0], 8):
        x = flat[i : i + 8].long().to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = model(x)
        sl = logits[:, :-1, :].float()
        y = x[:, 1:]
        nll += F.cross_entropy(sl.reshape(-1, sl.size(-1)), y.reshape(-1), reduction="sum").item()
        corr += (sl.argmax(-1) == y).sum().item()
        tok += y.numel()
    ce = nll / tok
    model.train()
    return {"ppl": math.exp(min(ce, 20.0)), "acc": 100.0 * corr / tok, "ce": ce}


@torch.no_grad()
def verify_disk_reload_and_sample(model, sample_ids, save_path, device, amp_dtype):
    model.to(device).eval()
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        b = model(sample_ids.long().to(device)).float().cpu()
    torch.save(model.state_dict(), save_path)
    model.cpu()
    torch.cuda.empty_cache()

    fresh = WigipDelta1B(model.vocab_size).to(device)
    fresh.load_state_dict(torch.load(save_path, weights_only=True))
    fresh.eval()
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        a = fresh(sample_ids.long().to(device)).float().cpu()
    diff = (b - a).abs().max().item()

    # Quick standalone generation check (zero teacher in memory!)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TEACHER_ID)
    prompt = "The theory of gravity explains how"
    inp = torch.tensor([tok.encode(prompt, add_special_tokens=False)], dtype=torch.long, device=device)
    for _ in range(48):
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = fresh(inp[:, -SEQ_LEN:])[:, -1, :].float() / 0.8
        probs = F.softmax(logits, dim=-1)
        top_p_v, top_p_i = torch.topk(probs, 40)
        nxt = top_p_i.gather(-1, torch.multinomial(top_p_v / top_p_v.sum(-1, keepdim=True), 1))
        inp = torch.cat([inp, nxt], dim=1)
    gen_text = tok.decode(inp[0].tolist(), skip_special_tokens=True)

    del fresh
    torch.cuda.empty_cache()
    return diff, gen_text


def make_sched(opt, total_steps: int):
    warmup = max(20, total_steps // 25)
    def fn(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(opt, fn)


# ==============================================================================
# 4. MAIN CONTINUATION LOOP (15.73M -> 50.07M TOKENS)
# ==============================================================================
def main():
    assert os.path.exists(PREV_CKPT), f"Missing Part-1 checkpoint: {PREV_CKPT}"
    amp_dtype, use_scaler, hw = get_amp_config()
    device = torch.device("cuda")
    print("=" * 102)
    print(f"RA-37b: Continuing Wigip Delta-1B (1.04B) Cascade RA -> 50.07M Tokens | {hw}")
    print(f"Resuming from: {PREV_CKPT} (15.73M toks | 112.35 PPL)")
    print("=" * 102)

    t_wall_start = time.time()
    cleanup_part1_temp()
    train_ids, test_ids, vocab_size = prepare_part2_tokens_and_teacher(device, amp_dtype)

    set_seed(SEED)
    model = WigipDelta1B(vocab_size)
    model.load_state_dict(torch.load(PREV_CKPT, weights_only=True))
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"\n[Resume] Loaded WigipDelta1B_Cascade_15M.pt ({sum(p.numel() for p in model.parameters()):,} params)\n")

    comp_align = torch.compile(align_loss_fn, mode="default")
    comp_ce = torch.compile(ce_chunk_fn, mode="default")
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    test_h = test_ids.clone()
    phase_times, handoff_times, r2_list, eval_log = [], [], [], []
    total_train_s = 0.0
    torch.cuda.reset_peak_memory_stats(device)

    for s in range(N_STAGES):
        p_seq = PHASE02_SEQ_LEN if s < N_STAGES - 1 else SEQ_LEN
        stage_lr = LR_PHASE02 if s < N_STAGES - 1 else LR_PHASE3
        st_mod = model.stages[s].to(device)
        s_params = list(st_mod.parameters())
        if s == N_STAGES - 1:
            model.lm_head.to(device)
            s_params += list(model.lm_head.parameters())
        for p in s_params:
            p.requires_grad_(True)

        fwd_train = torch.compile(st_mod, mode="default")
        fwd_eval = torch.compile(st_mod, mode="default") if s < N_STAGES - 1 else None

        # Pre-warm train() and eval() graphs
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
                torch.zeros((16, SEQ_LEN), dtype=torch.long, device=device)
                if s == 0 else torch.zeros((16, SEQ_LEN, D_MODEL), dtype=amp_dtype, device=device)
            )
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                _ = fwd_eval(dummy_ev)
            st_mod.train()
        torch.cuda.synchronize()

        opt = torch.optim.AdamW(s_params, lr=stage_lr, weight_decay=WEIGHT_DECAY, fused=True)
        sched = make_sched(opt, NEW_TRAIN_SHARDS * (SEQS_PER_SHARD // BATCH_SIZE))

        print(f"--> [Part 2 | Phase {s}/3] Refining Stage {s} on +{NEW_TRAIN_SHARDS} fresh shards (SEQ={p_seq}, LR={stage_lr:.1e}) ...")
        torch.cuda.synchronize()
        t_ph = time.time()

        proc = fit_procrustes(st_mod, s, 0, train_ids, device, amp_dtype) if s < N_STAGES - 1 else None

        for sh in range(NEW_TRAIN_SHARDS):
            if s < N_STAGES - 1 and sh > 0 and sh % PROCRUSTES_REFRESH_EVERY == 0:
                proc = fit_procrustes(st_mod, s, sh, train_ids, device, amp_dtype)

            if s == 0:
                src_sh = train_ids[sh][:, :p_seq].long().to(device, non_blocking=True)
            else:
                src_sh = load_handoff_shard(sh, p_seq, device, amp_dtype)

            tgt_sh = load_teacher_target_shard(s, sh, device, amp_dtype) if s < N_STAGES - 1 else None
            y_sh = train_ids[sh].long().to(device, non_blocking=True) if s == N_STAGES - 1 else None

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

            if s < N_STAGES - 1 and ((sh + 1) % 65 == 0 or sh == NEW_TRAIN_SHARDS - 1):
                peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                print(f"    [Phase {s}] Shard {sh + 1:3d}/{NEW_TRAIN_SHARDS} | {(time.time() - t_ph)/60:5.1f}m | R2={proc.r2:.3f} | PeakVRAM={peak_mb:.0f}MB")

            if s == N_STAGES - 1 and ((sh + 1) % 24 == 0 or sh == NEW_TRAIN_SHARDS - 1):
                torch.cuda.synchronize()
                cum_s = total_train_s + (time.time() - t_ph)
                t_ev = time.time()
                em = evaluate_phase3_fast(st_mod, model.lm_head, test_h, test_ids, device, amp_dtype)
                t_ph += (time.time() - t_ev)
                peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                cum_toks_m = ((PREV_TRAIN_SHARDS + sh + 1) * SEQS_PER_SHARD * SEQ_LEN) / 1e6
                eval_log.append({"shard_p2": sh + 1, "cum_toks_m": round(cum_toks_m, 2), "p2_min": round(cum_s / 60, 2), **em})
                print(
                    f"    [Phase 3 | +{sh + 1:3d}/{NEW_TRAIN_SHARDS} | {cum_toks_m:5.2f}M total toks | {cum_s/60:5.1f}m] "
                    f"Test PPL={em['ppl']:7.2f} | Acc={em['acc']:5.2f}% | CE={em['ce']:.4f} | PeakVRAM={peak_mb:.0f}MB"
                )
                # Mid-Phase-3 safety checkpoint at ~33M tokens
                if sh + 1 == 144:
                    torch.save(model.state_dict(), os.path.join(CKPT_DIR, "WigipDelta1B_Cascade_35M_mid.pt"))

        torch.cuda.synchronize()
        ph_s = time.time() - t_ph
        phase_times.append(round(ph_s, 1))
        total_train_s += ph_s
        torch.save(st_mod.state_dict(), os.path.join(CKPT_DIR, f"stage_{s}_p2.pt"))

        if s < N_STAGES - 1:
            r2_fin = fit_procrustes(st_mod, s, NEW_TRAIN_SHARDS - 1, train_ids, device, amp_dtype).r2
            r2_list.append(round(r2_fin, 3))
            print(f"    [Phase {s} Done] {ph_s/60:.2f} min | Final R2={r2_fin:.3f} | Running disk-backed INT8 handoff...")

            st_mod.eval()
            torch.cuda.synchronize()
            t_ho = time.time()
            with torch.no_grad():
                for sh in range(NEW_TRAIN_SHARDS):
                    src_full = train_ids[sh].long() if s == 0 else None
                    if s > 0:
                        d_in = torch.load(os.path.join(HANDOFF_DIR, f"h_sh_{sh:03d}.pt"), weights_only=True)
                    q_out, s_out = [], []
                    for i in range(0, SEQS_PER_SHARD, 16):
                        if s == 0:
                            xb = src_full[i : i + 16].to(device, non_blocking=True)
                        else:
                            xb = dequantize_int8(d_in["q"][i : i + 16], d_in["s"][i : i + 16], device, amp_dtype)
                        with torch.amp.autocast("cuda", dtype=amp_dtype):
                            h_o = fwd_eval(xb)
                        q, sc = quantize_int8_per_token(h_o)
                        q_out.append(q.cpu())
                        s_out.append(sc.cpu())
                    torch.save({"q": torch.cat(q_out, 0), "s": torch.cat(s_out, 0)}, os.path.join(HANDOFF_DIR, f"h_sh_{sh:03d}.pt"))
            torch.cuda.synchronize()
            ho_s = time.time() - t_ho
            handoff_times.append(round(ho_s, 1))
            total_train_s += ho_s
            print(f"    [Handoff {s}->{s+1}] Completed in {ho_s/60:.2f} min")

            with torch.no_grad():
                flat_t = test_h.reshape(-1, SEQ_LEN) if s == 0 else test_h.reshape(-1, SEQ_LEN, D_MODEL)
                t_outs = []
                for i in range(0, flat_t.shape[0], 16):
                    xb = flat_t[i : i + 16].long().to(device, non_blocking=True) if s == 0 else flat_t[i : i + 16].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        t_outs.append(fwd_eval(xb).to(amp_dtype).cpu())
                test_h = torch.cat(t_outs, 0).reshape(PREV_TEST_SHARDS, SEQS_PER_SHARD, SEQ_LEN, D_MODEL)

        for p in s_params:
            p.requires_grad_(False)
        del opt, sched, fwd_train, fwd_eval
        st_mod.cpu()
        if s == N_STAGES - 1:
            model.lm_head.cpu()
        gc.collect()
        torch.cuda.empty_cache()

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    final_m = evaluate_full_model(model, test_ids, device, amp_dtype)
    save_p = os.path.join(CKPT_DIR, "WigipDelta1B_Cascade_50M.pt")
    rd, gen_sample = verify_disk_reload_and_sample(model, test_ids[0, :2], save_p, device, amp_dtype)

    new_toks = NEW_TRAIN_SHARDS * SEQS_PER_SHARD * SEQ_LEN
    wall_min = (time.time() - t_wall_start) / 60.0
    train_min = total_train_s / 60.0

    print("\n" + "=" * 102)
    print("RA-37b FINAL SUMMARY — Wigip Delta-1B (1.04B) at 50.07M Cumulative Tokens")
    print("=" * 102)
    print(f"  Final Test PPL   : {final_m['ppl']:.2f}  (Part-1 15.73M mark: 112.35)")
    print(f"  Final Test Acc   : {final_m['acc']:.2f}% (Part-1 15.73M mark: 23.78%)")
    print(f"  Part-2 Train     : {train_min:.1f} min ({new_toks / total_train_s:,.0f} tok/s) | Total Wall (incl. teacher): {wall_min:.1f} min")
    print(f"  Peak GPU VRAM    : {peak_mb:.0f} MB ({peak_mb/1024:.2f} GB)")
    print(f"  Stage R^2        : {r2_list}")
    print(f"  Phase Times (s)  : {phase_times} | Handoff Times (s): {handoff_times}")
    print(f"  Disk Reload Diff : {rd:.1e} (Saved -> {save_p})")
    print(f"  Sample Output    : {gen_sample}")
    print("=" * 102)

    with open(os.path.join(P2_DIR, "ra37b_50m_summary.json"), "w") as f:
        json.dump({
            "final": final_m, "train_min": round(train_min, 2), "wall_min": round(wall_min, 2),
            "tok_s": round(new_toks / total_train_s, 1), "peak_vram_mb": round(peak_mb, 1),
            "r2": r2_list, "phase_s": phase_times, "handoff_s": handoff_times,
            "reload_diff": rd, "sample": gen_sample, "eval_log": eval_log,
        }, f, indent=2)


if __name__ == "__main__":
    main()