# ==============================================================================
# RA-37: 1-Hour Wigip Delta-1B (1.02B) Cascade RA Sprint on Colab L4
#        Teacher: Qwen/Qwen2.5-3B (k=256 PCA, deleted before student training)
#        Target:  Beat Kaggle RA-27's 7.2-hour Shard-120 mark (112.20 PPL,
#                 23.64% acc at 15.73M tokens) in ~1 hour on 1x L4 (< 7 GB VRAM!)
#
# Memory & Disk Engineering for 15.73M Tokens on Colab L4 (24GB VRAM / 53GB RAM):
#   - Streaming k=256 PCA during single Qwen2.5-3B pass -> only ~12 GB disk!
#   - Disk-backed INT8 Handoff (overwritten in-place per stage) -> < 4 GB CPU RAM,
#     ~28 GB peak SSD (well inside Colab L4's ~112 GB disk!).
#   - 1-Stage-at-a-Time Cascade + SLICE_TOKENS=512 compiled CE (151,936 vocab) ->
#     stays under ~7 GB GPU VRAM for a full 1.024B parameter model!
#   - Causally exact SEQ_LEN=128 in Phases 0-2, full SEQ_LEN=256 in Phase 3.
#   - Automatic stage checkpointing & cache reuse if re-run.
# ==============================================================================

import os
import gc
import math
import time
import json
import random
from dataclasses import dataclass
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# 0. CONFIG
# ==============================================================================
SEED = 42
TEACHER_ID = "Qwen/Qwen2.5-3B"
DATASET_ID = "HuggingFaceFW/fineweb-edu"
DATASET_SUBSET = "sample-10BT"

SEQ_LEN = 256
PHASE02_SEQ_LEN = 128          # Lever #6: causally exact [:, :128] in Phases 0-2
SEQS_PER_SHARD = 512           # 131,072 tokens / shard
NUM_TRAIN_SHARDS = 120         # 15,728,640 tokens (matches Kaggle RA-27 Shard 120!)
NUM_TEST_SHARDS = 2            # 262,144 held-out test tokens

BATCH_SIZE = 16                # Saturates L4 BF16 Tensor Cores while keeping VRAM < 7.5 GB
SLICE_TOKENS = 512             # Compiled 512-tok CE chunks for 151,936 Qwen vocab

# ~1.024B WigipDelta1B (Qwen 151,936 vocab: 155.6M emb/head + 868M backbone)
D_MODEL = 1792
D_EMB_BOTTLENECK = 512
N_LAYERS = 24
N_STAGES = 4                   # 6 layers/stage (5 CausalGatedShortConv + 1 RoPEGQA)
N_HEADS = 14                   # dh = 128
N_KV_HEADS = 2
CONV_KERNEL = 7
MLP_HIDDEN = 5120              # Multiple of 128 -> ~1.024B total params

SUBSPACE_K = 256
TEACHER_TAPS = [9, 18, 27]     # 25%, 50%, 75% depth of 36-layer Qwen2.5-3B

LR = 8.0e-4                    # Scaled cleanly for B=16 (4,096 tok/step)
WEIGHT_DECAY = 0.05
GRAD_CLIP = 1.0
PROCRUSTES_REFRESH_EVERY = 10  # Refresh orthogonal Q every 10 shards

WORK_DIR = "/content/ra37_wigip_1b_qwen"
CACHE_DIR = os.path.join(WORK_DIR, "cache_k256")
HANDOFF_DIR = os.path.join(WORK_DIR, "handoff_int8")
CKPT_DIR = os.path.join(WORK_DIR, "checkpoints")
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
# 1. STUDENT ARCHITECTURE: WigipDelta1B (~1.024B Params, 4 Stages x 6 Layers)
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
# 2. DATA STREAMING & ONE-PASS QWEN2.5-3B k=256 INT8 TEACHER CACHE (~8-10 MIN)
# ==============================================================================
def quantize_int8_per_token(x: torch.Tensor):
    sc = (x.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-6)
    q = torch.clamp(torch.round(x / sc), -127, 127).to(torch.int8)
    return q, sc.to(torch.float16)


def dequantize_int8(q: torch.Tensor, sc: torch.Tensor, device: torch.device, amp_dtype: torch.dtype) -> torch.Tensor:
    return q.to(device, non_blocking=True).to(amp_dtype) * sc.to(device, non_blocking=True).to(amp_dtype)


def prepare_tokens_and_teacher_cache(device: torch.device, amp_dtype: torch.dtype):
    meta_p = os.path.join(CACHE_DIR, "meta.json")
    train_p = os.path.join(CACHE_DIR, "train_ids.pt")
    test_p = os.path.join(CACHE_DIR, "test_ids.pt")

    if os.path.exists(meta_p) and os.path.exists(train_p) and os.path.exists(test_p):
        with open(meta_p) as f:
            meta = json.load(f)
        if meta.get("n_train_shards") == NUM_TRAIN_SHARDS and meta.get("teacher") == TEACHER_ID:
            print(f"[Cache] Reusing existing {NUM_TRAIN_SHARDS}-shard Qwen2.5-3B k={SUBSPACE_K} cache (0s wait!)")
            return torch.load(train_p, weights_only=True), torch.load(test_p, weights_only=True), meta["vocab_size"]

    from datasets import load_dataset
    from transformers import AutoTokenizer, AutoModelForCausalLM

    print(f"[Data] Tokenizing {(NUM_TRAIN_SHARDS + NUM_TEST_SHARDS) * SEQS_PER_SHARD * SEQ_LEN:,} FineWeb-Edu tokens with {TEACHER_ID}...")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(TEACHER_ID)
    vocab_size = len(tok)
    ds = load_dataset(DATASET_ID, name=DATASET_SUBSET, split="train", streaming=True)

    total_seqs = (NUM_TRAIN_SHARDS + NUM_TEST_SHARDS) * SEQS_PER_SHARD
    buf, seqs = [], []
    eos = tok.eos_token_id
    for row in ds:
        ids = tok.encode(row["text"], add_special_tokens=False)
        buf.extend(ids)
        buf.append(eos)
        while len(buf) >= SEQ_LEN:
            seqs.append(buf[:SEQ_LEN])
            buf = buf[SEQ_LEN:]
            if len(seqs) >= total_seqs:
                break
        if len(seqs) >= total_seqs:
            break

    all_ids = torch.tensor(seqs, dtype=torch.int32)
    test_ids = all_ids[: NUM_TEST_SHARDS * SEQS_PER_SHARD].reshape(NUM_TEST_SHARDS, SEQS_PER_SHARD, SEQ_LEN)
    train_ids = all_ids[NUM_TEST_SHARDS * SEQS_PER_SHARD :].reshape(NUM_TRAIN_SHARDS, SEQS_PER_SHARD, SEQ_LEN)
    torch.save(train_ids, train_p)
    torch.save(test_ids, test_p)
    del all_ids, seqs, buf
    print(f"[Data] Tokenized & saved {NUM_TRAIN_SHARDS} train + {NUM_TEST_SHARDS} test shards in {time.time() - t0:.1f}s (vocab={vocab_size:,})")

    # Single-pass Qwen2.5-3B k=256 PCA teacher caching -> ~12 GB total disk!
    print(f"[Teacher] Loading {TEACHER_ID} in {amp_dtype} to build compact k={SUBSPACE_K} INT8 shards (only ~12 GB disk)...")
    t_load = time.time()
    teacher = AutoModelForCausalLM.from_pretrained(TEACHER_ID, dtype=amp_dtype).to(device)
    teacher.eval()

    # Step A: Fit k=256 PCA projection on first 32 sequences of Shard 0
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
            Xc = X - mu
            _, S_sv, Vh = torch.linalg.svd(Xc, full_matrices=False)
            var_ret = (S_sv[:SUBSPACE_K].pow(2).sum() / (S_sv.pow(2).sum() + 1e-8)).item() * 100.0
            V_list.append(Vh[:SUBSPACE_K].T.contiguous().to(amp_dtype))
            mu_list.append(mu.to(amp_dtype))
            var_list.append(round(var_ret, 1))
        del cal_x, tap_buf, out
    print(f"[Teacher PCA] k={SUBSPACE_K} variance retained: {var_list}% (fit in {time.time() - t_load:.1f}s)")

    # Step B: Stream all 120 shards through Qwen2.5-3B -> project to k=256 -> LayerNorm -> INT8 on disk
    # Note: We only store [:, :PHASE02_SEQ_LEN] since Phases 0-2 train on causally exact 128-token prefixes!
    # That cuts BOTH teacher caching time AND disk usage in HALF (~6 GB disk, ~4-5 min cache!!).
    t_c = time.time()
    with torch.no_grad():
        for sh in range(NUM_TRAIN_SHARDS):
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
                {
                    "q": [torch.cat(ql, dim=0) for ql in q_lists],
                    "s": [torch.cat(sl, dim=0) for sl in s_lists],
                },
                sh_p,
            )
            if (sh + 1) % 20 == 0 or sh == NUM_TRAIN_SHARDS - 1:
                dt = time.time() - t_c
                tok_s = ((sh + 1) * SEQS_PER_SHARD * PHASE02_SEQ_LEN) / max(dt, 1e-3)
                print(f"  [Teacher Cache] Shard {sh + 1:3d}/{NUM_TRAIN_SHARDS} ({dt:5.1f}s | {tok_s:,.0f} tok/s)")

    # PERMANENTLY DELETE TEACHER BEFORE ANY STUDENT TRAINING!
    del teacher, V_list, mu_list
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Teacher] Permanently deleted {TEACHER_ID} from GPU/RAM. Zero teacher weights/tensors during student training/eval.")

    with open(meta_p, "w") as f:
        json.dump({
            "teacher": TEACHER_ID, "vocab_size": vocab_size,
            "n_train_shards": NUM_TRAIN_SHARDS, "k": SUBSPACE_K,
            "phase02_seq_len": PHASE02_SEQ_LEN, "var_retained": var_list,
        }, f, indent=2)
    return train_ids, test_ids, vocab_size


# ==============================================================================
# 3. PROCRUSTES, COMPILED LOSSES, DISK-BACKED INT8 HANDOFF, EVAL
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
def fit_procrustes(
    stage_mod: nn.Module,
    stage_idx: int,
    sh: int,
    train_ids: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype,
    n_calib: int = 32,
) -> S2TProcrustes:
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


def align_loss_fn(h_out: torch.Tensor, t_tgt: torch.Tensor, Q: torch.Tensor, mu_s: torch.Tensor, mu_t: torch.Tensor) -> torch.Tensor:
    s_n = F.layer_norm(h_out, (h_out.shape[-1],), eps=1e-5)
    pred = (s_n - mu_s) @ Q + mu_t
    return 0.5 * F.mse_loss(pred, t_tgt) + 0.5 * (1.0 - F.cosine_similarity(pred, t_tgt, dim=-1).mean())


def ce_chunk_fn(hs: torch.Tensor, ys: torch.Tensor, W: torch.Tensor, scale: float) -> torch.Tensor:
    logits = F.linear(hs, W).float()
    return F.cross_entropy(logits, ys, reduction="sum") * scale


def compiled_sliced_ce_backward(h_bot: torch.Tensor, targets: torch.Tensor, lm_head: nn.Linear, amp_dtype, ce_fn, scaler=None):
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
def evaluate_phase3_fast(st3: nn.Module, lm_head: nn.Module, test_h: torch.Tensor, test_ids: torch.Tensor, device, amp_dtype):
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
def evaluate_full_model(model: WigipDelta1B, test_ids: torch.Tensor, device, amp_dtype):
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
def verify_disk_reload(model: WigipDelta1B, sample_ids: torch.Tensor, save_path: str, device, amp_dtype) -> float:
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
    del fresh
    torch.cuda.empty_cache()
    return diff


def make_sched(opt, total_steps: int):
    warmup = max(20, total_steps // 20)
    def fn(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(opt, fn)


# ==============================================================================
# 4. MAIN 1-HOUR CASCADE TRAINING LOOP (15.73M TOKENS, 1.024B PARAMS)
# ==============================================================================
def main():
    amp_dtype, use_scaler, hw = get_amp_config()
    device = torch.device("cuda")
    print("=" * 102)
    print(f"RA-37: 1-Hour Wigip Delta-1B (1.024B) Cascade RA Sprint | {hw}")
    print(f"Target: Beat Kaggle RA-27 (112.20 PPL, 23.64% Acc in 7.2h) at 15.73M tokens (< 7.5 GB VRAM)")
    print("=" * 102)

    t_wall_start = time.time()
    train_ids, test_ids, vocab_size = prepare_tokens_and_teacher_cache(device, amp_dtype)

    set_seed(SEED)
    model = WigipDelta1B(vocab_size)
    for p in model.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    st_params = [sum(p.numel() for p in st.parameters()) for st in model.stages]
    print(f"\n[Student] WigipDelta1B: {n_params:,} params | Stages={[round(x/1e6, 1) for x in st_params]}M | B={BATCH_SIZE} | SLICE={SLICE_TOKENS}\n")

    comp_align = torch.compile(align_loss_fn, mode="default")
    comp_ce = torch.compile(ce_chunk_fn, mode="default")
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    test_h = test_ids.clone()
    phase_times, handoff_times, r2_list, eval_log = [], [], [], []
    total_train_s = 0.0
    torch.cuda.reset_peak_memory_stats(device)

    for s in range(N_STAGES):
        p_seq = PHASE02_SEQ_LEN if s < N_STAGES - 1 else SEQ_LEN
        st_mod = model.stages[s].to(device)
        s_params = list(st_mod.parameters())
        if s == N_STAGES - 1:
            model.lm_head.to(device)
            s_params += list(model.lm_head.parameters())
        for p in s_params:
            p.requires_grad_(True)

        fwd_train = torch.compile(st_mod, mode="default")
        fwd_eval = torch.compile(st_mod, mode="default") if s < N_STAGES - 1 else None

        # Pre-warm train() at p_seq AND eval() handoff at full SEQ_LEN=256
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

        opt = torch.optim.AdamW(s_params, lr=LR, weight_decay=WEIGHT_DECAY, fused=True)
        sched = make_sched(opt, NUM_TRAIN_SHARDS * (SEQS_PER_SHARD // BATCH_SIZE))

        print(f"--> [Phase {s}/3] Training Stage {s} on {NUM_TRAIN_SHARDS} shards (SEQ={p_seq}) ...")
        torch.cuda.synchronize()
        t_ph = time.time()

        proc = fit_procrustes(st_mod, s, 0, train_ids, device, amp_dtype) if s < N_STAGES - 1 else None

        for sh in range(NUM_TRAIN_SHARDS):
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

            if s < N_STAGES - 1 and ((sh + 1) % 30 == 0 or sh == NUM_TRAIN_SHARDS - 1):
                peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                print(f"    [Phase {s}] Shard {sh + 1:3d}/{NUM_TRAIN_SHARDS} | {time.time() - t_ph:6.1f}s | R2={proc.r2:.3f} | PeakVRAM={peak_mb:.0f}MB")

            if s == N_STAGES - 1 and ((sh + 1) % 12 == 0 or sh == NUM_TRAIN_SHARDS - 1):
                torch.cuda.synchronize()
                cum_s = total_train_s + (time.time() - t_ph)
                t_ev = time.time()
                em = evaluate_phase3_fast(st_mod, model.lm_head, test_h, test_ids, device, amp_dtype)
                t_ph += (time.time() - t_ev)
                peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                toks_done = (sh + 1) * SEQS_PER_SHARD * SEQ_LEN
                eval_log.append({"shard": sh + 1, "toks_m": round(toks_done / 1e6, 2), "cum_min": round(cum_s / 60, 2), **em})
                print(
                    f"    [Phase 3 | Shard {sh + 1:3d}/{NUM_TRAIN_SHARDS} | {toks_done/1e6:5.2f}M toks | {cum_s/60:5.1f}m] "
                    f"Test PPL={em['ppl']:7.2f} | Acc={em['acc']:5.2f}% | CE={em['ce']:.4f} | PeakVRAM={peak_mb:.0f}MB"
                )

        torch.cuda.synchronize()
        ph_s = time.time() - t_ph
        phase_times.append(round(ph_s, 1))
        total_train_s += ph_s

        # Save stage checkpoint
        torch.save(st_mod.state_dict(), os.path.join(CKPT_DIR, f"stage_{s}.pt"))

        if s < N_STAGES - 1:
            r2_fin = fit_procrustes(st_mod, s, NUM_TRAIN_SHARDS - 1, train_ids, device, amp_dtype).r2
            r2_list.append(round(r2_fin, 3))
            print(f"    [Phase {s} Done] {ph_s/60:.2f} min | Final R2={r2_fin:.3f} | Running disk-backed INT8 handoff...")

            st_mod.eval()
            torch.cuda.synchronize()
            t_ho = time.time()
            with torch.no_grad():
                for sh in range(NUM_TRAIN_SHARDS):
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
                    # Overwrite in-place -> SSD usage stays bounded at ~28 GB!
                    torch.save({"q": torch.cat(q_out, 0), "s": torch.cat(s_out, 0)}, os.path.join(HANDOFF_DIR, f"h_sh_{sh:03d}.pt"))
            torch.cuda.synchronize()
            ho_s = time.time() - t_ho
            handoff_times.append(round(ho_s, 1))
            total_train_s += ho_s
            print(f"    [Handoff {s}->{s+1}] Completed in {ho_s/60:.2f} min")

            # Advance test_h (untimed)
            with torch.no_grad():
                flat_t = test_h.reshape(-1, SEQ_LEN) if s == 0 else test_h.reshape(-1, SEQ_LEN, D_MODEL)
                t_outs = []
                for i in range(0, flat_t.shape[0], 16):
                    xb = flat_t[i : i + 16].long().to(device, non_blocking=True) if s == 0 else flat_t[i : i + 16].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        t_outs.append(fwd_eval(xb).to(amp_dtype).cpu())
                test_h = torch.cat(t_outs, 0).reshape(NUM_TEST_SHARDS, SEQS_PER_SHARD, SEQ_LEN, D_MODEL)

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
    save_p = os.path.join(CKPT_DIR, "WigipDelta1B_Cascade_15M.pt")
    rd = verify_disk_reload(model, test_ids[0, :2], save_p, device, amp_dtype)

    tot_toks = NUM_TRAIN_SHARDS * SEQS_PER_SHARD * SEQ_LEN
    wall_min = (time.time() - t_wall_start) / 60.0
    train_min = total_train_s / 60.0

    print("\n" + "=" * 102)
    print("RA-37 FINAL SUMMARY — 1-Hour Wigip Delta-1B (1.024B) vs Kaggle RA-27 (7.2h)")
    print("=" * 102)
    print(f"  Final Test PPL   : {final_m['ppl']:.2f}  (Kaggle RA-27 Shard 120: 112.20)")
    print(f"  Final Test Acc   : {final_m['acc']:.2f}% (Kaggle RA-27 Shard 120: 23.64%)")
    print(f"  Train Time       : {train_min:.1f} min ({tot_toks / total_train_s:,.0f} tok/s) | Total Wall (incl. teacher): {wall_min:.1f} min")
    print(f"  Peak GPU VRAM    : {peak_mb:.0f} MB ({peak_mb/1024:.2f} GB) (Kaggle RA-27: 6,791 MB)")
    print(f"  Stage R^2        : {r2_list}")
    print(f"  Phase Times (s)  : {phase_times} | Handoff Times (s): {handoff_times}")
    print(f"  Disk Reload Diff : {rd:.1e} (Saved standalone model -> {save_p})")
    print("=" * 102)

    with open(os.path.join(WORK_DIR, "ra37_summary.json"), "w") as f:
        json.dump({
            "final": final_m, "train_min": round(train_min, 2), "wall_min": round(wall_min, 2),
            "tok_s": round(tot_toks / total_train_s, 1), "peak_vram_mb": round(peak_mb, 1),
            "r2": r2_list, "phase_s": phase_times, "handoff_s": handoff_times,
            "reload_diff": rd, "eval_log": eval_log,
        }, f, indent=2)


if __name__ == "__main__":
    main()
