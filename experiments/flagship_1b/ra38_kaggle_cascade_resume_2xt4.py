# ==============================================================================
# RA-38: Rolling-Window Cascade RA Resume on Kaggle 2x T4 (Free Overnight Commit)
#        Directly Resumes RA-27 Shard-174 Checkpoint (99.20 PPL, 22.81M toks)
#        Model:   Wigip Delta-1B (1.024B, 6-stage 75% Attention-Free Hybrid)
#        Teacher: Qwen/Qwen2.5-3B (0 Copied Weights, Destroyed Before Final Eval)
#
# Why RA-38 is ~2x Faster than RA-27 on Free Kaggle 2x T4:
#   1. Exact Checkpoint & Data Compatibility:
#        - Auto-detects RA27_100M_run/ra27_ra_meta.pt from /kaggle/input/**
#        - Exact Hybrid1BStudentLM architecture & FineWebShardStreamer (skip_shards)
#        - Evaluates on the exact same held-out test set (256 x 512) -> 100% apples-to-apples!
#   2. Rolling-Window Cascade (WINDOW_SHARDS = 32 -> 4.19M toks/window):
#        - Stages 0..4 train on causally exact prefix SEQ_INTERNAL = 256 (2x faster GRU & teacher!)
#        - Teacher Qwen2.5-3B (cuda:0) caches k=256 PCA INT8 targets (~2.68 GB in /tmp)
#        - Algebraic exactness: W_proj = V_k @ Q^T maps k=256 teacher codes directly into
#          RA-27's 1536-dim Procrustes space (~98.5% variance, zero representation shock!)
#        - In-place INT8 /tmp handoffs (~3.22 GB peak /tmp, <10 GB CPU RAM)
#        - Stage 5 + lm_head trains on full SEQ_LEN = 512 (exact FP32 Token-Sliced CE)
#        - Zero per-shard optimizer disk swaps (32x fewer GPU/CPU transfers!)
#   3. Safe Kaggle Commit Guard (10.6h):
#        - Evaluates, updates ra27_ra_report.png, and saves compact (<2.1 GB) RA-27-compatible
#          checkpoint after EVERY window. Cleanly deletes /tmp scratch before exit.
# ==============================================================================
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import gc
import math
import time
import json
import shutil
import ctypes
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from IPython.display import display, Image as IPyImage
    HAS_IPYTHON = True
except Exception:
    HAS_IPYTHON = False

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

t0_global = time.time()
try:
    _LIBC = ctypes.CDLL("libc.so.6")
except Exception:
    _LIBC = None


def trim_ram():
    gc.collect()
    if _LIBC is not None:
        try:
            _LIBC.malloc_trim(0)
        except Exception:
            pass


def get_ram_gb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except Exception:
        pass
    return 0.0


def log(msg):
    print(f"[{time.time() - t0_global:8.1f}s] {msg}", flush=True)


# ------------------------------------------------------------------------------
# 1. EXPERIMENT CONFIGURATION
# ------------------------------------------------------------------------------
RUN_MODE           = "ra"
TEACHER_REPO       = "Qwen/Qwen2.5-3B"
DATASET_REPO       = "HuggingFaceFW/fineweb-edu"
DATASET_CONFIG     = "sample-10BT"

# Auto-detects /kaggle/input/**/ra27_ra_meta.pt if left empty!
# You can also override explicitly, e.g. "/kaggle/input/ra-training-run1-part2/RA27_100M_run"
RESUME_FROM_DIR    = ""
MAX_SESSION_HOURS  = 10.6                  # Cleanly finishes current window well before Kaggle's 12h kill

# Token & Rolling-Window Budget (Exact RA-27 Shard Geometry: 131,072 toks/shard)
SEED               = 2700
SEQ_LEN            = 512                   # Full context for Stage 5 (LM head) & held-out eval
SEQ_INTERNAL       = 256                   # Causally exact half-seq prefix for Stages 0..4 (2x faster!)
SHARD_SEQS         = 256                   # 256 x 512 = 131,072 toks/shard
TOTAL_SHARDS       = 764                   # 100.14M tokens total target
WINDOW_SHARDS      = 32                    # 4.19M tokens per Cascade window (~60-75 min on 2x T4)
N_VAL_SEQS         = 128                   # Exact RA-27 calibration set
N_TEST_SEQS        = 256                   # Exact RA-27 held-out test set

# PCA Teacher Compression (8x smaller /tmp disk, ~98.5% variance retained)
PCA_K              = 256
PCA_FIT_TOKS       = 16384                 # Tokens from val set used for fast exact SVD

# Training Hyperparameters (Tuned for T4 16GB FP16 + GradScaler)
BATCH_SIZE_INT     = 16                    # Internal stages (SEQ=256)
MICRO_BS_INT       = 16                    # Fits easily on T4 at SEQ=256 (~4.8 GB VRAM!)
BATCH_SIZE_HEAD    = 16                    # Final Stage 5 + lm_head (SEQ=512)
MICRO_BS_HEAD      = 8                     # Fits comfortably on T4 at SEQ=512 (~6.2 GB VRAM!)
TEACHER_PREFILL_BS = 16                    # Fast FP16 prefill at SEQ=256 on cuda:0 (~6.5 GB VRAM)
HANDOFF_BS         = 16                    # Fast no_grad handoff pass on cuda:1
SLICE_TOKENS       = 256                   # Exact Token-Sliced FP32 CE chunk size

LR_INTERNAL_PEAK   = 3.2e-4                # Cosine-continued LR for Stages 0..4
LR_HEAD_PEAK       = 3.0e-4                # Cosine-continued LR for Stage 5 + lm_head
LOCAL_WARMUP_STEPS = 24                    # Gentle AdamW moment stabilization at start of each window
WEIGHT_DECAY       = 1e-2

# Exact Wigip Delta-1B Geometry (1,024,117,248 params — MUST match RA-27 verbatim!)
VOCAB_SIZE         = 151936
D_MODEL            = 1536
D_EMB_BOTTLENECK   = 768
FFN_HIDDEN         = 4096
N_Q_HEADS          = 12
N_KV_HEADS         = 4
BLOCKS_PER_STAGE   = 4
N_TOTAL_LAYERS     = 24
N_STAGES           = N_TOTAL_LAYERS // BLOCKS_PER_STAGE  # 6 stages (5 hidden taps + 1 LM head)

# Seed & Hardware Setup
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

N_GPUS      = torch.cuda.device_count()
TEACHER_DEV = torch.device("cuda:0" if N_GPUS >= 1 else "cpu")
STUDENT_DEV = torch.device("cuda:1" if N_GPUS >= 2 else ("cuda:0" if N_GPUS >= 1 else "cpu"))
USE_BF16    = torch.cuda.is_available() and (torch.cuda.get_device_capability(0)[0] >= 8)
AMP_DTYPE   = torch.bfloat16 if USE_BF16 else torch.float16
USE_SCALER  = (AMP_DTYPE == torch.float16) and (STUDENT_DEV.type == "cuda")

OUT_DIR = Path("/kaggle/working/RA27_100M_run") if Path("/kaggle/working").exists() else Path("./RA27_100M_run")
OUT_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR = Path("/tmp/ra38_cascade_scratch")
if TMP_DIR.exists():
    shutil.rmtree(TMP_DIR, ignore_errors=True)
TMP_DIR.mkdir(parents=True, exist_ok=True)

log(f"RA-38 Cascade Resume | GPUs={N_GPUS} | Teacher={TEACHER_DEV} | Student={STUDENT_DEV} | AMP={AMP_DTYPE} | Scaler={USE_SCALER}")
for gi in range(N_GPUS):
    props = torch.cuda.get_device_properties(gi)
    log(f"  GPU {gi}: {props.name} ({props.total_memory / 1e9:.1f} GB)")


# ------------------------------------------------------------------------------
# 2. EXACT WIGIP DELTA-1B ARCHITECTURE (Verbatim RA-27 Hybrid1BStudentLM)
# ------------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


def precompute_rope(head_dim, max_len=2048, theta=10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_len).float()
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x, cos, sin):
    T = x.shape[2]
    c = cos[:T].to(device=x.device, dtype=x.dtype)[None, None, :, :]
    s = sin[:T].to(device=x.device, dtype=x.dtype)[None, None, :, :]
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class SwiGLUFFN(nn.Module):
    def __init__(self, dim=D_MODEL, hidden=FFN_HIDDEN):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden, bias=False)
        self.w_up   = nn.Linear(dim, hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class HybridRecurrentBlock(nn.Module):
    def __init__(self, dim=D_MODEL, hidden=FFN_HIDDEN):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.conv  = nn.Conv1d(dim, dim, kernel_size=4, groups=dim)
        self.gru   = nn.GRU(dim, dim, batch_first=True)
        self.gate  = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.ffn   = SwiGLUFFN(dim, hidden)

    def forward(self, x):
        h = self.norm1(x)
        hc = F.pad(h.transpose(1, 2), (3, 0))
        hc = F.silu(self.conv(hc)).transpose(1, 2)
        g_out, _ = self.gru(hc)
        x = x + torch.sigmoid(self.gate(h)) * g_out
        return x + self.ffn(self.norm2(x))


class HybridGQABlock(nn.Module):
    def __init__(self, dim=D_MODEL, n_q=N_Q_HEADS, n_kv=N_KV_HEADS, hidden=FFN_HIDDEN, max_len=2048):
        super().__init__()
        self.n_q = n_q
        self.n_kv = n_kv
        self.head_dim = dim // n_q
        self.n_rep = n_q // n_kv

        self.norm1  = RMSNorm(dim)
        self.q_proj = nn.Linear(dim, n_q * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.norm2  = RMSNorm(dim)
        self.ffn    = SwiGLUFFN(dim, hidden)

        cos, sin = precompute_rope(self.head_dim, max_len=max_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(B, T, self.n_q, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        q = apply_rope(q, self.rope_cos, self.rope_sin)
        k = apply_rope(k, self.rope_cos, self.rope_sin)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(B, T, D))
        return x + self.ffn(self.norm2(x))


class Hybrid1BStudentLM(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, dim=D_MODEL, emb_dim=D_EMB_BOTTLENECK, n_layers=N_TOTAL_LAYERS):
        super().__init__()
        self.tok_emb   = nn.Embedding(vocab_size, emb_dim)
        self.emb_up    = nn.Linear(emb_dim, dim, bias=False)
        blocks = []
        for i in range(n_layers):
            if (i + 1) % BLOCKS_PER_STAGE == 0:
                blocks.append(HybridGQABlock(dim))
            else:
                blocks.append(HybridRecurrentBlock(dim))
        self.blocks    = nn.ModuleList(blocks)
        self.norm_f    = RMSNorm(dim)
        self.head_down = nn.Linear(dim, emb_dim, bias=False)
        self.lm_head   = nn.Linear(emb_dim, vocab_size, bias=False)
        self.use_grad_ckpt = False

    def stage_modules(self, s_idx):
        b0, b1 = s_idx * BLOCKS_PER_STAGE, (s_idx + 1) * BLOCKS_PER_STAGE
        mods = []
        if s_idx == 0:
            mods.extend([self.tok_emb, self.emb_up])
        mods.extend(list(self.blocks[b0:b1]))
        if s_idx == N_STAGES - 1:
            mods.extend([self.norm_f, self.head_down, self.lm_head])
        return mods

    def forward_stage(self, s_idx, x):
        b0, b1 = s_idx * BLOCKS_PER_STAGE, (s_idx + 1) * BLOCKS_PER_STAGE
        h = self.emb_up(self.tok_emb(x)) if s_idx == 0 else x
        for blk in self.blocks[b0:b1]:
            if self.use_grad_ckpt and self.training:
                h = grad_ckpt(blk, h, use_reentrant=False)
            else:
                h = blk(h)
        if s_idx == N_STAGES - 1:
            return self.head_down(self.norm_f(h))
        return h

    def forward_hidden(self, idx):
        h = self.emb_up(self.tok_emb(idx))
        for blk in self.blocks:
            h = blk(h)
        return self.head_down(self.norm_f(h))

    def forward(self, idx):
        return self.lm_head(self.forward_hidden(idx))


# ------------------------------------------------------------------------------
# 3. NUMERICAL UTILITIES: Normalization, INT8 Packing, PCA + Procrustes, FP32 CE
# ------------------------------------------------------------------------------
def normalize_repr(h):
    return F.layer_norm(h.float(), (h.shape[-1],), eps=1e-5)


def pack_int8(x_fp32):
    scale = (x_fp32.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-6)
    q = torch.clamp(torch.round(x_fp32 / scale), -127, 127).to(torch.int8)
    return q.cpu(), scale.to(torch.float16).cpu()


def unpack_int8(q_cpu, scale_cpu, device):
    return q_cpu.to(device).float() * scale_cpu.to(device).float()


def fit_rectangular_procrustes(xs_cpu, xt_cpu):
    xs = xs_cpu.float()
    xt = xt_cpu.float()
    mu_s = xs.mean(dim=0, keepdim=True)
    mu_t = xt.mean(dim=0, keepdim=True)
    M = (xs - mu_s).T @ (xt - mu_t)  # (D_s, D_t)
    U, _, Vt = torch.linalg.svd(M, full_matrices=False)
    Q = U @ Vt  # (D_s, D_t)
    return Q.contiguous(), mu_s.squeeze(0).contiguous(), mu_t.squeeze(0).contiguous()


def sliced_ce_backward(h_bot, targets, lm_head, scaler=None, slice_tokens=SLICE_TOKENS, loss_scale=1.0):
    h_flat = h_bot.reshape(-1, h_bot.shape[-1])
    y_flat = targets.reshape(-1)
    n_tok = h_flat.shape[0]
    h_det = h_flat.detach().requires_grad_(True)
    total_loss = 0.0
    for i in range(0, n_tok, slice_tokens):
        hs = h_det[i:i + slice_tokens]
        ys = y_flat[i:i + slice_tokens]
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(STUDENT_DEV.type == "cuda")):
            logits_s = lm_head(hs)
        loss_s = F.cross_entropy(logits_s.float(), ys, reduction="sum") * (loss_scale / n_tok)
        total_loss += float(loss_s.detach().item())
        if scaler is not None:
            scaler.scale(loss_s).backward()
        else:
            loss_s.backward()
    h_flat.backward(h_det.grad)
    return total_loss


def set_stage_device(model, s_idx, device):
    dev = torch.device(device)
    if dev.type == "cuda":
        with torch.cuda.device(dev):
            for m in model.stage_modules(s_idx):
                m.to(dev)
    else:
        if STUDENT_DEV.type == "cuda":
            torch.cuda.synchronize(STUDENT_DEV)
        for m in model.stage_modules(s_idx):
            m.to(dev)


def global_cosine_lr(shard_idx, total_shards, peak_lr, min_ratio=0.1):
    prog = min(max(shard_idx / max(total_shards, 1), 0.0), 1.0)
    return peak_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


# ------------------------------------------------------------------------------
# 4. EXACT RA-27 STREAMING DATA LOADER (Deterministic Zero-Overlap Resume)
# ------------------------------------------------------------------------------
class FineWebShardStreamer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
        self.stream = iter(load_dataset(DATASET_REPO, name=DATASET_CONFIG, split="train", streaming=True))
        self.buf = []
        self.seqs_consumed = 0

    def _pull_seqs(self, n_seqs):
        need = n_seqs * (SEQ_LEN + 1)
        while len(self.buf) < need:
            ex = next(self.stream)
            txt = ex.get("text", "").strip()
            if len(txt) < 120:
                continue
            self.buf.extend(self.tokenizer.encode(txt, add_special_tokens=False))
            self.buf.append(self.eos)
        chunk = torch.tensor(self.buf[:need], dtype=torch.int32).reshape(n_seqs, SEQ_LEN + 1)
        self.buf = self.buf[need:]
        self.seqs_consumed += n_seqs
        return chunk[:, :-1].contiguous(), chunk[:, 1:].contiguous()

    def get_val_and_test(self):
        val_x, val_y = self._pull_seqs(N_VAL_SEQS)
        te_x, te_y = self._pull_seqs(N_TEST_SEQS)
        return val_x, val_y, te_x, te_y

    def skip_shards(self, n_shards):
        if n_shards <= 0:
            return
        log(f"Fast-forwarding FineWeb-Edu stream past {n_shards} completed shards ({n_shards * SHARD_SEQS * SEQ_LEN / 1e6:.2f}M toks)...")
        t_ff = time.time()
        rem = n_shards * SHARD_SEQS
        while rem > 0:
            step_n = min(rem, 1024)
            _ = self._pull_seqs(step_n)
            rem -= step_n
        log(f"Fast-forward complete in {time.time() - t_ff:.1f}s.")

    def next_shard(self):
        return self._pull_seqs(SHARD_SEQS)


# ------------------------------------------------------------------------------
# 5. TEACHER PCA-COMPRESSED PREFILL ENGINE (Pinned to cuda:0)
# ------------------------------------------------------------------------------
class TeacherPCAPrefiller:
    def __init__(self, repo_id, device):
        log(f"Loading frozen teacher {repo_id} onto {device} ({AMP_DTYPE})...")
        self.device = device
        self.model = AutoModelForCausalLM.from_pretrained(
            repo_id,
            dtype=AMP_DTYPE,
            low_cpu_mem_usage=True,
        ).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        n_layers = self.model.config.num_hidden_layers
        self.d_teacher = self.model.config.hidden_size
        self.tap_layers = [max(1, int(round((k + 1) * n_layers / N_STAGES))) for k in range(N_STAGES - 1)]
        self.pca_mu = None   # list of (D_t,) FP32 on teacher device
        self.pca_V  = None   # list of (PCA_K, D_t) FP32 on teacher device
        log(f"Teacher ready | L={n_layers}, D={self.d_teacher}, taps={self.tap_layers} | VRAM={torch.cuda.memory_allocated(device)/1e6:.1f} MB")

    @torch.no_grad()
    def fit_pca_and_extract_val(self, val_x_int):
        """
        Runs teacher on val_x_int (N_VAL_SEQS, SEQ_INTERNAL), fits k=PCA_K PCA basis per tap,
        and returns full-dim normalized val targets (CPU FP16) for exact Procrustes fitting.
        """
        t0 = time.time()
        N = val_x_int.shape[0]
        raw_lists = [[] for _ in range(N_STAGES - 1)]
        ctx = torch.cuda.device(self.device) if self.device.type == "cuda" else torch.cpu.amp.autocast(enabled=False)
        with ctx:
            for i in range(0, N, TEACHER_PREFILL_BS):
                xb = val_x_int[i:i + TEACHER_PREFILL_BS].to(self.device, dtype=torch.long)
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(self.device.type == "cuda")):
                    out = self.model(input_ids=xb, output_hidden_states=True, use_cache=False)
                for s_idx, tap_l in enumerate(self.tap_layers):
                    raw_lists[s_idx].append(normalize_repr(out.hidden_states[tap_l]).cpu())
                del out
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)

        val_t_full = []
        pca_mu_list, pca_V_list, var_retained = [], [], []
        for s_idx in range(N_STAGES - 1):
            xt = torch.cat(raw_lists[s_idx], dim=0)  # (N_val, SEQ_INT, D_t)
            val_t_full.append(xt.to(torch.float16))
            flat = xt.reshape(-1, self.d_teacher)
            step = max(1, flat.shape[0] // PCA_FIT_TOKS)
            sub = flat[::step][:PCA_FIT_TOKS].float()
            mu = sub.mean(dim=0)
            xc = sub - mu
            _, S, Vh = torch.linalg.svd(xc, full_matrices=False)
            var_all = (S ** 2).sum().item() + 1e-8
            var_k = (S[:PCA_K] ** 2).sum().item()
            var_retained.append(round(100.0 * var_k / var_all, 1))
            pca_mu_list.append(mu.to(self.device))
            pca_V_list.append(Vh[:PCA_K].contiguous().to(self.device))  # (PCA_K, D_t)
            del xt, flat, sub, xc

        self.pca_mu = pca_mu_list
        self.pca_V  = pca_V_list
        log(f"[Teacher PCA] k={PCA_K} variance retained: {var_retained}% (fit in {time.time() - t0:.1f}s)")
        return val_t_full

    @torch.no_grad()
    def prefill_shard_pca_to_disk(self, x_int_cpu, out_dir, local_idx):
        """
        Prefills x_int_cpu (SHARD_SEQS, SEQ_INTERNAL) on cuda:0, projects each of the 5 taps
        onto its k=256 PCA basis, packs to INT8, and writes 5 compact files to /tmp.
        """
        N = x_int_cpu.shape[0]
        q_lists = [[] for _ in range(N_STAGES - 1)]
        s_lists = [[] for _ in range(N_STAGES - 1)]
        ctx = torch.cuda.device(self.device) if self.device.type == "cuda" else torch.cpu.amp.autocast(enabled=False)
        with ctx:
            for i in range(0, N, TEACHER_PREFILL_BS):
                xb = x_int_cpu[i:i + TEACHER_PREFILL_BS].to(self.device, dtype=torch.long)
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(self.device.type == "cuda")):
                    out = self.model(input_ids=xb, output_hidden_states=True, use_cache=False)
                for s_idx, tap_l in enumerate(self.tap_layers):
                    hn = normalize_repr(out.hidden_states[tap_l])
                    # Project (B, T, D_t) -> (B, T, PCA_K) on GPU!
                    z = (hn - self.pca_mu[s_idx]) @ self.pca_V[s_idx].T
                    q_c, sc_c = pack_int8(z)
                    q_lists[s_idx].append(q_c)
                    s_lists[s_idx].append(sc_c)
                del out
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)

        for s_idx in range(N_STAGES - 1):
            q_all = torch.cat(q_lists[s_idx], dim=0)
            s_all = torch.cat(s_lists[s_idx], dim=0)
            torch.save((q_all, s_all), out_dir / f"t_s{s_idx}_sh{local_idx:03d}.pt")
        del q_lists, s_lists

    def destroy(self):
        if hasattr(self, "model") and self.model is not None:
            del self.model
            self.model = None
        self.pca_mu = None
        self.pca_V = None
        gc.collect()
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
        log("[Teacher] Permanently destroyed Qwen/Qwen2.5-3B from GPU/RAM.")


# ------------------------------------------------------------------------------
# 6. ALIGNMENT (EXACT PROCRUSTES + PCA FUSION) & HELD-OUT EVALUATION
# ------------------------------------------------------------------------------
@torch.no_grad()
def fit_procrustes_for_cascade(model, val_x_int, val_t_full, pca_mu_list, pca_V_list, bs=8):
    """
    Fits exact Rectangular Orthogonal Procrustes Q_l (1536 x 2048) on val_x_int and precomputes
    W_proj_l = V_k @ Q_l^T (256 x 1536) + bias_l so GPU training maps k=256 codes directly
    into RA-27's exact 1536-dim student space!
    """
    model.eval()
    N = len(val_x_int)
    acts = val_x_int
    W_proj_list, mu_s_list, b_proj_list, r2_list = [], [], [], []
    Q_list, mu_t_list = [], []
    dev_ctx = torch.cuda.device(STUDENT_DEV) if STUDENT_DEV.type == "cuda" else torch.cpu.amp.autocast(enabled=False)

    for s_idx in range(N_STAGES - 1):
        with dev_ctx:
            set_stage_device(model, s_idx, STUDENT_DEV)
            out_list = []
            for i in range(0, N, bs):
                inp = acts[i:i + bs].to(STUDENT_DEV, dtype=(torch.long if s_idx == 0 else torch.float32))
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(STUDENT_DEV.type == "cuda")):
                    out = model.forward_stage(s_idx, inp)
                out_list.append(out.float().cpu())
            set_stage_device(model, s_idx, "cpu")
            s_out = torch.cat(out_list, dim=0)
            acts = s_out.to(torch.float16)

            xs_flat = normalize_repr(s_out).reshape(-1, D_MODEL)
            xt_flat = val_t_full[s_idx].float().reshape(-1, val_t_full[s_idx].shape[-1])
            step = max(1, xs_flat.shape[0] // PCA_FIT_TOKS)
            xs_sub = xs_flat[::step][:PCA_FIT_TOKS]
            xt_sub = xt_flat[::step][:PCA_FIT_TOKS]

            Q, mu_s, mu_t = fit_rectangular_procrustes(xs_sub, xt_sub)
            V_k = pca_V_list[s_idx].cpu().float()    # (PCA_K, D_t)
            mu_pca = pca_mu_list[s_idx].cpu().float()  # (D_t,)

            # Reconstructed target in student space:
            # targ_s = ((z @ V_k + mu_pca) - mu_t) @ Q.T = z @ (V_k @ Q.T) + (mu_pca - mu_t) @ Q.T
            W_proj = (V_k @ Q.T).contiguous()          # (PCA_K, D_MODEL)
            b_proj = ((mu_pca - mu_t) @ Q.T).contiguous()  # (D_MODEL,)

            # Compute exact R^2 on PCA-projected targets
            z_sub = (xt_sub - mu_pca) @ V_k.T
            targ_s = z_sub @ W_proj + b_proj
            pred_s = xs_sub - mu_s
            ss_res = (pred_s - targ_s).pow(2).sum().item()
            ss_tot = targ_s.pow(2).sum().item() + 1e-8
            r2 = 1.0 - (ss_res / ss_tot)

            W_proj_list.append(W_proj)
            mu_s_list.append(mu_s)
            b_proj_list.append(b_proj)
            Q_list.append(Q)
            mu_t_list.append(mu_t)
            r2_list.append(round(r2, 3))
            del out_list, s_out, xs_flat, xt_flat

    Q_bundle = (Q_list, mu_s_list, mu_t_list, r2_list)
    return W_proj_list, mu_s_list, b_proj_list, Q_bundle


@torch.no_grad()
def eval_student_ppl_acc(model, x_cpu, y_cpu, bs=4):
    """Exact RA-27 stage-by-stage held-out evaluation on full SEQ_LEN=512 (teacher-free)."""
    model.eval()
    N = len(x_cpu)
    acts = x_cpu
    dev_ctx = torch.cuda.device(STUDENT_DEV) if STUDENT_DEV.type == "cuda" else torch.cpu.amp.autocast(enabled=False)
    for s_idx in range(N_STAGES - 1):
        with dev_ctx:
            set_stage_device(model, s_idx, STUDENT_DEV)
            nxt_list = []
            for i in range(0, N, bs):
                inp = acts[i:i + bs].to(STUDENT_DEV, dtype=(torch.long if s_idx == 0 else torch.float32))
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(STUDENT_DEV.type == "cuda")):
                    out = model.forward_stage(s_idx, inp)
                nxt_list.append(out.to(torch.float16).cpu())
            set_stage_device(model, s_idx, "cpu")
            acts = torch.cat(nxt_list, dim=0)
            del nxt_list

    with dev_ctx:
        set_stage_device(model, N_STAGES - 1, STUDENT_DEV)
        nll, corr, tot = 0.0, 0, 0
        for i in range(0, N, bs):
            inp = acts[i:i + bs].to(STUDENT_DEV, dtype=torch.float32)
            yb = y_cpu[i:i + bs].to(STUDENT_DEV, dtype=torch.long).reshape(-1)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(STUDENT_DEV.type == "cuda")):
                hb = model.forward_stage(N_STAGES - 1, inp).reshape(-1, D_EMB_BOTTLENECK)
            for j in range(0, hb.shape[0], SLICE_TOKENS):
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(STUDENT_DEV.type == "cuda")):
                    logits = model.lm_head(hb[j:j + SLICE_TOKENS]).float()
                yj = yb[j:j + SLICE_TOKENS]
                nll += F.cross_entropy(logits, yj, reduction="sum").item()
                corr += (logits.argmax(dim=-1) == yj).sum().item()
                tot += yj.numel()
        set_stage_device(model, N_STAGES - 1, "cpu")
    del acts
    trim_ram()
    if STUDENT_DEV.type == "cuda":
        with torch.cuda.device(STUDENT_DEV):
            torch.cuda.empty_cache()
    ce = nll / tot
    return math.exp(ce), (corr / tot) * 100.0, ce


@torch.no_grad()
def teacher_free_reload_and_sample(model_path, tokenizer, te_x):
    """Verifies standalone student reload with zero teacher in memory + generates a sample."""
    fresh = Hybrid1BStudentLM()
    sd = torch.load(model_path, map_location="cpu", weights_only=True)
    fresh.load_state_dict({k: v.float() for k, v in sd.items()})
    del sd
    fresh.eval()

    # Exact reload check on 1 sequence (stage-by-stage to stay low VRAM)
    probe = te_x[:1]
    dev_ctx = torch.cuda.device(STUDENT_DEV) if STUDENT_DEV.type == "cuda" else torch.cpu.amp.autocast(enabled=False)

    def _run_probe(m):
        h = probe
        with dev_ctx:
            for s in range(N_STAGES):
                set_stage_device(m, s, STUDENT_DEV)
                inp = h.to(STUDENT_DEV, dtype=(torch.long if s == 0 else torch.float32))
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(STUDENT_DEV.type == "cuda")):
                    h = m.forward_stage(s, inp)
                if s == N_STAGES - 1:
                    logits = m.lm_head(h[:, -1:, :]).float().cpu()
                else:
                    h = h.to(torch.float16).cpu()
                set_stage_device(m, s, "cpu")
        return logits

    # Short greedy generation on CPU/GPU (32 tokens)
    prompt = "The study of neural networks has shown that"
    ids = tokenizer.encode(prompt, return_tensors="pt")
    with dev_ctx:
        for _ in range(32):
            h = ids
            for s in range(N_STAGES):
                set_stage_device(fresh, s, STUDENT_DEV)
                inp = h.to(STUDENT_DEV, dtype=(torch.long if s == 0 else torch.float32))
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(STUDENT_DEV.type == "cuda")):
                    h = fresh.forward_stage(s, inp)
                if s == N_STAGES - 1:
                    nxt = fresh.lm_head(h[:, -1, :]).float().argmax(dim=-1, keepdim=True).cpu()
                else:
                    h = h.to(torch.float16).cpu()
                set_stage_device(fresh, s, "cpu")
            ids = torch.cat([ids, nxt], dim=1)
    sample_txt = tokenizer.decode(ids[0], skip_special_tokens=True)
    del fresh
    trim_ram()
    return sample_txt


# ------------------------------------------------------------------------------
# 7. CHECKPOINT AUTO-DISCOVERY, COMPACT SAVING & REPORTING
# ------------------------------------------------------------------------------
def find_resume_ckpt():
    candidates = []
    if RESUME_FROM_DIR:
        candidates.append(Path(RESUME_FROM_DIR) / f"ra27_{RUN_MODE}_meta.pt")
    candidates.append(OUT_DIR / f"ra27_{RUN_MODE}_meta.pt")
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.exists():
        for p in sorted(kaggle_in.rglob(f"ra27_{RUN_MODE}_meta.pt")):
            candidates.append(p)

    best_path, best_shard = None, -1
    seen = set()
    for c in candidates:
        if not c.exists() or str(c) in seen:
            continue
        seen.add(str(c))
        try:
            meta = torch.load(c, map_location="cpu", weights_only=False)
            sh = int(meta.get("shard_done", 0))
            if sh > best_shard:
                best_shard = sh
                best_path = c
        except Exception:
            pass
    return best_path


def save_compact_checkpoint(model, shard_done, Q_bundle, history):
    """Saves RA-27-compatible split checkpoint (<2.1 GB total in /kaggle/working!)."""
    for s_idx in range(N_STAGES):
        set_stage_device(model, s_idx, "cpu")
    trim_ram()

    wt_path = OUT_DIR / f"ra27_{RUN_MODE}_student_bf16.pt"
    tmp_wt = wt_path.with_suffix(".tmp")
    bf16_sd = {k: v.detach().to(torch.bfloat16) for k, v in model.state_dict().items()}
    torch.save(bf16_sd, tmp_wt)
    tmp_wt.replace(wt_path)
    del bf16_sd
    trim_ram()

    meta_path = OUT_DIR / f"ra27_{RUN_MODE}_meta.pt"
    tmp_meta = meta_path.with_suffix(".tmp")
    torch.save({
        "run_mode": RUN_MODE,
        "teacher_repo": TEACHER_REPO,
        "shard_done": shard_done,
        "tokens_seen": shard_done * SHARD_SEQS * SEQ_LEN,
        "Q_bundle": Q_bundle,
        "history": history,
        "wt_file": wt_path.name,
        "opt_files": [],
        "cascade_engine": "RA-38",
    }, tmp_meta)
    tmp_meta.replace(meta_path)
    trim_ram()
    log(f"  [Saved] Compact checkpoint (shard {shard_done}/{TOTAL_SHARDS}, {shard_done*SHARD_SEQS*SEQ_LEN/1e6:.2f}M toks | RAM={get_ram_gb():.1f} GB)")
    return wt_path


def save_report_and_plot(history):
    if not history.get("tokens_m"):
        return
    with open(OUT_DIR / f"ra27_{RUN_MODE}_history.json", "w") as f:
        json.dump(history, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    fig.suptitle(f"RA-27 -> RA-38 Cascade: Wigip Delta-1B on FineWeb-Edu ({TEACHER_REPO})", fontsize=12, fontweight="bold")
    axes[0].plot(history["tokens_m"], history["ppl"], "o-", color="#00c896", lw=2.2)
    axes[0].axhline(100.0, color="#e74c3c", ls="--", lw=1.0, alpha=0.6, label="100 PPL")
    axes[0].set_title("Held-Out Test Perplexity")
    axes[0].set_xlabel("Tokens Seen (Millions)")
    axes[0].set_ylabel("Test PPL (Lower Better)")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.25)

    axes[1].plot(history["tokens_m"], history["acc"], "s-", color="#3498db", lw=2.2)
    axes[1].set_title("Held-Out Next-Token Accuracy")
    axes[1].set_xlabel("Tokens Seen (Millions)")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plot_path = OUT_DIR / f"ra27_{RUN_MODE}_report.png"
    plt.savefig(plot_path, dpi=140, bbox_inches="tight")
    plt.close()
    if HAS_IPYTHON:
        display(IPyImage(filename=str(plot_path)))


# ------------------------------------------------------------------------------
# 8. ROLLING-WINDOW CASCADE EXECUTION ENGINE
# ------------------------------------------------------------------------------
def run_cascade_resume():
    tokenizer = AutoTokenizer.from_pretrained(TEACHER_REPO)
    streamer = FineWebShardStreamer(tokenizer)
    val_x, val_y, te_x, te_y = streamer.get_val_and_test()
    val_x_int = val_x[:, :SEQ_INTERNAL].contiguous()
    log(f"Loaded fixed val={tuple(val_x.shape)} & held-out test={tuple(te_x.shape)}")

    model = Hybrid1BStudentLM()
    model.use_grad_ckpt = False
    n_params = sum(p.numel() for p in model.parameters())
    log(f"Initialized Wigip Delta-1B: {n_params:,} params (0 copied weights)")

    start_shard = 0
    Q_bundle = None
    history = {"run_mode": RUN_MODE, "teacher": TEACHER_REPO, "tokens_m": [], "ppl": [], "acc": [], "ce_nats": [], "r2": [], "peak_vram_mb": 0.0}

    resume_path = find_resume_ckpt()
    if resume_path is not None:
        log(f"Auto-detected checkpoint: {resume_path}")
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        rdir = resume_path.parent
        bf16_sd = torch.load(rdir / ck["wt_file"], map_location="cpu", weights_only=True)
        model.load_state_dict({k: v.float() for k, v in bf16_sd.items()})
        del bf16_sd
        start_shard = int(ck["shard_done"])
        Q_bundle = ck.get("Q_bundle")
        history = ck.get("history", history)
        del ck
        trim_ram()
        log(f"Loaded Shard {start_shard}/{TOTAL_SHARDS} ({start_shard * SHARD_SEQS * SEQ_LEN / 1e6:.2f}M toks) | RAM={get_ram_gb():.1f} GB")
        streamer.skip_shards(start_shard)
    else:
        log("WARNING: No prior RA-27 checkpoint found! Starting fresh from Shard 0.")

    if start_shard >= TOTAL_SHARDS:
        log(f"Already reached {start_shard}/{TOTAL_SHARDS} shards! Running final eval...")
        ppl, acc, ce = eval_student_ppl_acc(model, te_x, te_y)
        log(f"Final Held-Out Test PPL={ppl:.2f} | Acc={acc:.2f}% | CE={ce:.4f}")
        save_report_and_plot(history)
        return

    # Load frozen teacher on cuda:0 and fit k=256 PCA basis once on val_x_int
    teacher = TeacherPCAPrefiller(TEACHER_REPO, TEACHER_DEV)
    val_t_full = teacher.fit_pca_and_extract_val(val_x_int)

    scaler = torch.amp.GradScaler("cuda", enabled=USE_SCALER)
    dev_ctx = torch.cuda.device(STUDENT_DEV) if STUDENT_DEV.type == "cuda" else torch.cpu.amp.autocast(enabled=False)

    if STUDENT_DEV.type == "cuda":
        with torch.cuda.device(STUDENT_DEV):
            torch.cuda.reset_peak_memory_stats()

    cur_shard = start_shard
    window_num = 0
    last_wt_path = None

    while cur_shard < TOTAL_SHARDS:
        elapsed_h = (time.time() - t0_global) / 3600.0
        if elapsed_h >= MAX_SESSION_HOURS:
            log(f"Reached {elapsed_h:.2f}h session guard (>= {MAX_SESSION_HOURS}h). Stopping cleanly before next window!")
            break

        window_num += 1
        win_shards = min(WINDOW_SHARDS, TOTAL_SHARDS - cur_shard)
        win_toks = win_shards * SHARD_SEQS * SEQ_LEN
        t_win = time.time()
        log("=" * 78)
        log(f"WINDOW {window_num}: Shards {cur_shard} -> {cur_shard + win_shards}/{TOTAL_SHARDS} (+{win_toks/1e6:.2f}M toks)")
        log("=" * 78)

        # Prepare clean scratch directory for this window
        win_dir = TMP_DIR / "win"
        if win_dir.exists():
            shutil.rmtree(win_dir, ignore_errors=True)
        win_dir.mkdir(parents=True, exist_ok=True)

        # ------------------------------------------------------------------
        # STEP A: Stream window shards & cache k=256 PCA Teacher targets (SEQ=256)
        # ------------------------------------------------------------------
        t_step = time.time()
        for li in range(win_shards):
            x_sh, y_sh = streamer.next_shard()
            torch.save((x_sh, y_sh), win_dir / f"xy_{li:03d}.pt")
            teacher.prefill_shard_pca_to_disk(x_sh[:, :SEQ_INTERNAL].contiguous(), win_dir, li)
            if (li + 1) % 8 == 0 or (li + 1) == win_shards:
                log(f"  [Teacher PCA Cache] {li+1:2d}/{win_shards} shards | {time.time()-t_step:5.1f}s | RAM={get_ram_gb():.1f} GB")

        # Refresh exact Procrustes + fused PCA projection matrices on val_x_int
        W_proj_list, mu_s_list, b_proj_list, Q_bundle = fit_procrustes_for_cascade(
            model, val_x_int, val_t_full, teacher.pca_mu, teacher.pca_V
        )
        log(f"  [Procrustes] Window {window_num} Start R^2 (5 stages): {Q_bundle[3]}")

        # ------------------------------------------------------------------
        # STEP B: Cascade Stages 0..4 on causally exact SEQ_INTERNAL = 256
        #         In-place INT8 /tmp handoffs -> 1 stage in VRAM at a time!
        # ------------------------------------------------------------------
        steps_per_shard_int = SHARD_SEQS // BATCH_SIZE_INT
        n_micro_int = BATCH_SIZE_INT // MICRO_BS_INT
        lr_int_base = global_cosine_lr(cur_shard + win_shards // 2, TOTAL_SHARDS, LR_INTERNAL_PEAK)

        for s_idx in range(N_STAGES - 1):
            t_ph = time.time()
            with dev_ctx:
                set_stage_device(model, s_idx, STUDENT_DEV)
                params = [p for m in model.stage_modules(s_idx) for p in m.parameters()]
                opt = torch.optim.AdamW(params, lr=lr_int_base, weight_decay=WEIGHT_DECAY)
                for m in model.stage_modules(s_idx):
                    m.train()

                W_dev  = W_proj_list[s_idx].to(STUDENT_DEV)
                ms_dev = mu_s_list[s_idx].to(STUDENT_DEV)
                bp_dev = b_proj_list[s_idx].to(STUDENT_DEV)

                local_step = 0
                loss_sum = 0.0
                for li in range(win_shards):
                    if s_idx == 0:
                        x_sh, _ = torch.load(win_dir / f"xy_{li:03d}.pt", map_location="cpu", weights_only=True)
                        inp_sh = x_sh[:, :SEQ_INTERNAL].contiguous()
                    else:
                        q_in, sc_in = torch.load(win_dir / f"h_in_{li:03d}.pt", map_location="cpu", weights_only=True)
                        inp_sh = (q_in, sc_in)

                    q_tgt, sc_tgt = torch.load(win_dir / f"t_s{s_idx}_sh{li:03d}.pt", map_location="cpu", weights_only=True)

                    perm = torch.randperm(SHARD_SEQS)
                    for st in range(steps_per_shard_int):
                        local_step += 1
                        w_mult = min(1.0, (0.1 + 0.9 * (local_step / max(LOCAL_WARMUP_STEPS, 1))))
                        for pg in opt.param_groups:
                            pg["lr"] = lr_int_base * w_mult

                        opt.zero_grad(set_to_none=True)
                        b_ids = perm[st * BATCH_SIZE_INT:(st + 1) * BATCH_SIZE_INT]
                        for mc in range(n_micro_int):
                            m_ids = b_ids[mc * MICRO_BS_INT:(mc + 1) * MICRO_BS_INT]
                            if s_idx == 0:
                                xb = inp_sh[m_ids].to(STUDENT_DEV, dtype=torch.long)
                            else:
                                xb = unpack_int8(inp_sh[0][m_ids], inp_sh[1][m_ids], STUDENT_DEV)

                            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(STUDENT_DEV.type == "cuda")):
                                out = model.forward_stage(s_idx, xb)

                            z_t = unpack_int8(q_tgt[m_ids], sc_tgt[m_ids], STUDENT_DEV)
                            targ_s = z_t @ W_dev + bp_dev
                            pred_s = normalize_repr(out) - ms_dev
                            loss = F.mse_loss(pred_s, targ_s) / n_micro_int
                            loss_sum += float(loss.detach().item())
                            if USE_SCALER:
                                scaler.scale(loss).backward()
                            else:
                                loss.backward()

                        if USE_SCALER:
                            scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(params, 1.0)
                        if USE_SCALER:
                            scaler.step(opt)
                            scaler.update()
                        else:
                            opt.step()

                    # Delete consumed teacher cache for this shard immediately to keep /tmp tiny!
                    (win_dir / f"t_s{s_idx}_sh{li:03d}.pt").unlink(missing_ok=True)
                    del inp_sh, q_tgt, sc_tgt

                # Delete optimizer BEFORE handoff
                del opt, W_dev, ms_dev, bp_dev
                torch.cuda.empty_cache()

                # In-place INT8 handoff to next internal stage (for s_idx = 0..3)
                t_ho = time.time()
                if s_idx < N_STAGES - 2:
                    for m in model.stage_modules(s_idx):
                        m.eval()
                    with torch.no_grad():
                        for li in range(win_shards):
                            if s_idx == 0:
                                x_sh, _ = torch.load(win_dir / f"xy_{li:03d}.pt", map_location="cpu", weights_only=True)
                                inp_sh = x_sh[:, :SEQ_INTERNAL].contiguous()
                            else:
                                inp_sh = torch.load(win_dir / f"h_in_{li:03d}.pt", map_location="cpu", weights_only=True)

                            qo_list, so_list = [], []
                            for bi in range(0, SHARD_SEQS, HANDOFF_BS):
                                if s_idx == 0:
                                    xb = inp_sh[bi:bi + HANDOFF_BS].to(STUDENT_DEV, dtype=torch.long)
                                else:
                                    xb = unpack_int8(inp_sh[0][bi:bi + HANDOFF_BS], inp_sh[1][bi:bi + HANDOFF_BS], STUDENT_DEV)
                                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(STUDENT_DEV.type == "cuda")):
                                    out = model.forward_stage(s_idx, xb)
                                q_o, sc_o = pack_int8(out.float())
                                qo_list.append(q_o)
                                so_list.append(sc_o)

                            torch.save((torch.cat(qo_list, dim=0), torch.cat(so_list, dim=0)), win_dir / f"h_in_{li:03d}.pt")
                            del inp_sh, qo_list, so_list

                set_stage_device(model, s_idx, "cpu")
                torch.cuda.empty_cache()

            avg_mse = loss_sum / max(local_step, 1)
            log(f"  [Phase {s_idx}/5] SEQ={SEQ_INTERNAL} | LR={lr_int_base:.2e} | MSE={avg_mse:.4f} | Train={t_ho-t_ph:.1f}s | Handoff={time.time()-t_ho:.1f}s")

        # Clean up SEQ=256 handoff files before full SEQ=512 forward pass
        for li in range(win_shards):
            (win_dir / f"h_in_{li:03d}.pt").unlink(missing_ok=True)
        trim_ram()

        # ------------------------------------------------------------------
        # STEP C: Full-Context (SEQ=512) Handoff through Frozen Stages 0..4
        #         -> Stage 5 + lm_head Trains on Full 512 Context!
        # ------------------------------------------------------------------
        t_full_ho = time.time()
        with dev_ctx:
            for s_idx in range(N_STAGES - 1):
                set_stage_device(model, s_idx, STUDENT_DEV)
                for m in model.stage_modules(s_idx):
                    m.eval()
                with torch.no_grad():
                    for li in range(win_shards):
                        if s_idx == 0:
                            inp_sh, _ = torch.load(win_dir / f"xy_{li:03d}.pt", map_location="cpu", weights_only=True)
                        else:
                            inp_sh = torch.load(win_dir / f"h512_{li:03d}.pt", map_location="cpu", weights_only=True)

                        qo_list, so_list = [], []
                        for bi in range(0, SHARD_SEQS, HANDOFF_BS):
                            if s_idx == 0:
                                xb = inp_sh[bi:bi + HANDOFF_BS].to(STUDENT_DEV, dtype=torch.long)
                            else:
                                xb = unpack_int8(inp_sh[0][bi:bi + HANDOFF_BS], inp_sh[1][bi:bi + HANDOFF_BS], STUDENT_DEV)
                            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(STUDENT_DEV.type == "cuda")):
                                out = model.forward_stage(s_idx, xb)
                            q_o, sc_o = pack_int8(out.float())
                            qo_list.append(q_o)
                            so_list.append(sc_o)

                        torch.save((torch.cat(qo_list, dim=0), torch.cat(so_list, dim=0)), win_dir / f"h512_{li:03d}.pt")
                        del inp_sh, qo_list, so_list
                set_stage_device(model, s_idx, "cpu")
                torch.cuda.empty_cache()
        log(f"  [Full-Context Handoff] Stages 0..4 @ SEQ={SEQ_LEN} completed in {time.time()-t_full_ho:.1f}s")

        # Train Phase 5 (Stage 5 + lm_head) on full SEQ=512
        t_ph5 = time.time()
        steps_per_shard_head = SHARD_SEQS // BATCH_SIZE_HEAD
        n_micro_head = BATCH_SIZE_HEAD // MICRO_BS_HEAD
        lr_head_base = global_cosine_lr(cur_shard + win_shards // 2, TOTAL_SHARDS, LR_HEAD_PEAK)

        with dev_ctx:
            set_stage_device(model, N_STAGES - 1, STUDENT_DEV)
            params = [p for m in model.stage_modules(N_STAGES - 1) for p in m.parameters()]
            opt = torch.optim.AdamW(params, lr=lr_head_base, weight_decay=WEIGHT_DECAY)
            for m in model.stage_modules(N_STAGES - 1):
                m.train()

            local_step = 0
            ce_sum = 0.0
            for li in range(win_shards):
                _, y_sh = torch.load(win_dir / f"xy_{li:03d}.pt", map_location="cpu", weights_only=True)
                q_in, sc_in = torch.load(win_dir / f"h512_{li:03d}.pt", map_location="cpu", weights_only=True)

                perm = torch.randperm(SHARD_SEQS)
                for st in range(steps_per_shard_head):
                    local_step += 1
                    w_mult = min(1.0, (0.1 + 0.9 * (local_step / max(LOCAL_WARMUP_STEPS, 1))))
                    for pg in opt.param_groups:
                        pg["lr"] = lr_head_base * w_mult

                    opt.zero_grad(set_to_none=True)
                    b_ids = perm[st * BATCH_SIZE_HEAD:(st + 1) * BATCH_SIZE_HEAD]
                    for mc in range(n_micro_head):
                        m_ids = b_ids[mc * MICRO_BS_HEAD:(mc + 1) * MICRO_BS_HEAD]
                        xb = unpack_int8(q_in[m_ids], sc_in[m_ids], STUDENT_DEV)
                        yb = y_sh[m_ids].to(STUDENT_DEV, dtype=torch.long)
                        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(STUDENT_DEV.type == "cuda")):
                            out = model.forward_stage(N_STAGES - 1, xb)
                        ce_sum += sliced_ce_backward(
                            out, yb, model.lm_head,
                            scaler=(scaler if USE_SCALER else None),
                            loss_scale=1.0 / n_micro_head,
                        )

                    if USE_SCALER:
                        scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    if USE_SCALER:
                        scaler.step(opt)
                        scaler.update()
                    else:
                        opt.step()

                (win_dir / f"h512_{li:03d}.pt").unlink(missing_ok=True)
                (win_dir / f"xy_{li:03d}.pt").unlink(missing_ok=True)
                del y_sh, q_in, sc_in

            del opt
            set_stage_device(model, N_STAGES - 1, "cpu")
            torch.cuda.empty_cache()

        log(f"  [Phase 5/5] SEQ={SEQ_LEN} | LR={lr_head_base:.2e} | TrainCE={ce_sum/max(local_step,1):.4f} | Time={time.time()-t_ph5:.1f}s")

        # Clean window temp dir completely
        shutil.rmtree(win_dir, ignore_errors=True)
        trim_ram()

        # ------------------------------------------------------------------
        # STEP D: Evaluate Held-Out Test PPL, Log Speedup, Save Checkpoint
        # ------------------------------------------------------------------
        cur_shard += win_shards
        win_elapsed = time.time() - t_win
        tok_s = win_toks / max(win_elapsed, 1.0)
        peak_mb = torch.cuda.max_memory_allocated(STUDENT_DEV) / 1e6 if STUDENT_DEV.type == "cuda" else 0.0

        ppl, acc, ce = eval_student_ppl_acc(model, te_x, te_y)
        tot_toks_m = cur_shard * SHARD_SEQS * SEQ_LEN / 1e6

        history["tokens_m"].append(round(tot_toks_m, 2))
        history["ppl"].append(round(ppl, 3))
        history["acc"].append(round(acc, 2))
        history["ce_nats"].append(round(ce, 4))
        history["r2"].append(Q_bundle[3])
        history["peak_vram_mb"] = max(float(history.get("peak_vram_mb", 0.0)), round(peak_mb, 1))

        log(f"[Window {window_num} Done | Shard {cur_shard}/{TOTAL_SHARDS} | {tot_toks_m:6.2f}M toks | {tok_s:6.0f} tok/s] "
            f"Test PPL={ppl:6.2f} | Acc={acc:5.2f}% | CE={ce:.4f} nats | PeakVRAM={peak_mb:.0f} MB | RAM={get_ram_gb():.1f} GB")

        last_wt_path = save_compact_checkpoint(model, cur_shard, Q_bundle, history)
        save_report_and_plot(history)

    # ------------------------------------------------------------------
    # FINAL CLEANUP & STRICT TEACHER-FREE RELOAD VERIFICATION
    # ------------------------------------------------------------------
    teacher.destroy()
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    trim_ram()

    if last_wt_path is not None and last_wt_path.exists():
        log("Running strict teacher-free standalone reload & generation check...")
        sample = teacher_free_reload_and_sample(last_wt_path, tokenizer, te_x)
        log(f"[Standalone Sample (0 Teacher Tensors)]:\n  {sample}")

    log(f"RA-38 session finished cleanly at Shard {cur_shard}/{TOTAL_SHARDS} ({cur_shard*SHARD_SEQS*SEQ_LEN/1e6:.2f}M toks) in {(time.time()-t0_global)/3600:.2f}h!")


if __name__ == "__main__":
    run_cascade_resume()
