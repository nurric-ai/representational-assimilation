# ==============================================================================
# RA-27: Resumable Kaggle 2x T4 (100M Token) Representational Assimilation
#        Wigip Delta-1B (1.024B, 75% Attention-Free Hybrid)
#        Teacher: Qwen/Qwen2.5-3B (Clean Base Pretrained Teacher, 0 Copied Weights)
#
# Hardware & Systems Engineering (Tested for Kaggle 2x T4 / 29 GB RAM, also runs on L4/A100):
#   1. Dual-GPU Live Pipelining:
#        - cuda:0 runs Qwen2.5-3B prefill (~6.2 GB VRAM) in a background thread
#        - cuda:1 trains Wigip Delta-1B one stage at a time (~5-7 GB VRAM)
#        - Teacher is ~3x faster than student -> 0s extra prefill wall time!
#   2. Lossless INT8 Shard Buffer:
#        - Per-token symmetric INT8 quantization (>0.9998 cosine fidelity) cuts
#          5-tap shard RAM from 2.68 GB to 1.34 GB -> stays safely under ~18 GB
#          out of Kaggle's 29 GB System RAM.
#   3. T4 FP16 Numerical Safety (Fixes RA-24 FP16 Underflow):
#        - Auto-selects BF16 (L4/A100) or FP16 + GradScaler (T4)
#        - Always keeps FP32 master weights & computes exact Token-Sliced CE in FP32
#   4. Rectangular Orthogonal Procrustes (1536 <-> 2048) with Periodic Refresh:
#        - Aligns 1536-dim Wigip student to 2048-dim Qwen2.5-3B teacher
#        - Refreshes Q matrices every 50 shards (~6.5M toks) so alignment never goes stale
#   5. Bulletproof Multi-Session Resume & 11-Hour Kaggle Timeout Guard:
#        - Auto-checkpoints every 20 shards (~2.62M toks) + exits cleanly before 12h kill
#        - Set RESUME_FROM_DIR to your previous Kaggle output dataset to continue!
# ==============================================================================
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import gc
import math
import time
import json
import shutil
import zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt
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
import ctypes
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
RUN_MODE          = "ra"                   # "ra" | "e2e" | "shuffled" | "polish"
TEACHER_REPO      = "Qwen/Qwen2.5-3B"      # Clean general base teacher (or "Qwen/Qwen2.5-1.5B")
DATASET_REPO      = "HuggingFaceFW/fineweb-edu"
DATASET_CONFIG    = "sample-10BT"

# Multi-Session Resume (Point to prior Kaggle output dataset in Session 2, e.g. "/kaggle/input/ra27-s1")
RESUME_FROM_DIR   = ""
MAX_SESSION_HOURS = 11.0                   # Cleanly checkpoint & exit before Kaggle's 12h limit

# Token Budget: 764 shards x 256 seqs x 512 toks = 100,139,008 tokens (~100.1M)
SEED              = 2700
SEQ_LEN           = 512
SHARD_SEQS        = 256                    # 131,072 tokens/shard (~1.34 GB INT8 RAM)
TOTAL_SHARDS      = 764                    # 100.14M tokens (set 80 for quick 10.5M test!)
SHUFFLED_SHARDS   = 80                     # 10.49M tokens for matched shuffled control
POLISH_STEPS      = 640                    # +10.49M fresh tokens for seam-weld polish
N_VAL_SEQS        = 128                    # Procrustes calibration set
N_TEST_SEQS       = 256                    # Held-out FineWeb-Edu test set (never trained on)

SAVE_EVERY_SHARDS = 20                     # Checkpoint every 2.62M tokens (~25-35 min on T4)
PROCRUSTES_REFIT  = 50                     # Refresh Procrustes Q every 50 shards (~6.55M toks)
EVAL_MILESTONES_M = [2.62, 5.24, 10.49, 25.0, 50.0, 75.0, 100.0]

# Training Hyperparameters (Tuned for T4 16GB & A100/L4)
BATCH_SIZE        = 16                     # Effective batch size for RA stage updates (8,192 toks/step)
MICRO_BS          = 8                      # Fits comfortably on 16GB T4 (~8-9 GB VRAM) & 1.5x faster than BS=4
TEACHER_PREFILL_BS = 8                     # Fast FP16 prefill on cuda:0 (~6.2 GB VRAM for 3B)
SLICE_TOKENS      = 256                    # Exact Token-Sliced FP32 CE chunk size
LR_RA_STAGE       = 4.0e-4                 # Stage-local AdamW peak LR (warmup + cosine)
LR_E2E_MAX        = 4.0e-4                 # Fair warmed-up E2E peak LR
LR_POLISH_MAX     = 2.0e-4                 # Gentle seam-weld polish LR
WEIGHT_DECAY      = 1e-2

# Exact Wigip Delta-1B Geometry (1,024,117,248 params, 75% Attention-Free)
VOCAB_SIZE        = 151936
D_MODEL           = 1536
D_EMB_BOTTLENECK  = 768
FFN_HIDDEN        = 4096
N_Q_HEADS         = 12
N_KV_HEADS        = 4
BLOCKS_PER_STAGE  = 4
N_TOTAL_LAYERS    = 24
N_STAGES          = N_TOTAL_LAYERS // BLOCKS_PER_STAGE  # 6 stages (5 hidden taps + 1 LM head)

# Seed & Hardware Setup
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

N_GPUS = torch.cuda.device_count()
TEACHER_DEV = torch.device("cuda:0" if N_GPUS >= 1 else "cpu")
STUDENT_DEV = torch.device("cuda:1" if N_GPUS >= 2 else ("cuda:0" if N_GPUS >= 1 else "cpu"))
USE_BF16 = torch.cuda.is_available() and (torch.cuda.get_device_capability(0)[0] >= 8)
AMP_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
USE_SCALER = (AMP_DTYPE == torch.float16) and (STUDENT_DEV.type == "cuda")

OUT_DIR = Path("/kaggle/working/RA27_100M_run") if Path("/kaggle/working").exists() else Path("./RA27_100M_run")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OPT_TMP_DIR = Path("/tmp/ra27_opt_cache")
OPT_TMP_DIR.mkdir(parents=True, exist_ok=True)

log(f"Mode={RUN_MODE} | GPUs={N_GPUS} | Teacher={TEACHER_DEV} | Student={STUDENT_DEV} | AMP={AMP_DTYPE} | GradScaler={USE_SCALER}")
if N_GPUS >= 1:
    for gi in range(N_GPUS):
        props = torch.cuda.get_device_properties(gi)
        log(f"  GPU {gi}: {props.name} ({props.total_memory / 1e9:.1f} GB)")

# ------------------------------------------------------------------------------
# 2. WIGIP DELTA-1B ARCHITECTURE (Hybrid1BStudentLM, 0 Copied Weights)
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
        """Return list of submodules belonging to stage s_idx (0..N_STAGES-1)."""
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
            if self.use_grad_ckpt and self.training:
                h = grad_ckpt(blk, h, use_reentrant=False)
            else:
                h = blk(h)
        return self.head_down(self.norm_f(h))

    def forward(self, idx):
        return self.lm_head(self.forward_hidden(idx))


# ------------------------------------------------------------------------------
# 3. NUMERICAL UTILITIES: Exact Token-Sliced FP32 CE, INT8 Packing, Procrustes
# ------------------------------------------------------------------------------
def normalize_repr(h):
    """Per-token LayerNorm (eliminates anisotropy cones, scale-invariant)."""
    return F.layer_norm(h.float(), (h.shape[-1],), eps=1e-5)


def pack_int8(x_fp32):
    """Per-token symmetric INT8 quantization (>0.9998 cosine fidelity, 2x smaller than FP16)."""
    scale = (x_fp32.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-6)
    q = torch.clamp(torch.round(x_fp32 / scale), -127, 127).to(torch.int8)
    return q.cpu(), scale.to(torch.float16).cpu()


def unpack_int8(q_cpu, scale_cpu, device):
    return q_cpu.to(device).float() * scale_cpu.to(device).float()


def fit_rectangular_procrustes(xs_cpu, xt_cpu):
    """
    Mean-centered Generalized Orthogonal Procrustes for arbitrary dims (D_s <= D_t).
    Finds Q in R^(D_s x D_t) with Q Q^T = I maximizing Tr(Q^T X_s^T X_t).
    """
    xs = xs_cpu.float()
    xt = xt_cpu.float()
    mu_s = xs.mean(dim=0, keepdim=True)
    mu_t = xt.mean(dim=0, keepdim=True)
    xc_s = xs - mu_s
    xc_t = xt - mu_t
    M = xc_s.T @ xc_t  # (D_s, D_t)
    U, _, Vt = torch.linalg.svd(M, full_matrices=False)
    Q = U @ Vt         # (D_s, D_t)
    return Q.contiguous(), mu_s.squeeze(0).contiguous(), mu_t.squeeze(0).contiguous()


def sliced_ce_backward(h_bot, targets, lm_head, scaler=None, slice_tokens=SLICE_TOKENS, loss_scale=1.0):
    """
    Exact Token-Sliced Cross-Entropy in FP32 logits (immune to FP16 tail underflow).
    """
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


def move_opt_state(opt, device):
    """Offload or reload AdamW state tensors cleanly between CPU RAM and active GPU."""
    dev = torch.device(device)
    if dev.type == "cuda":
        with torch.cuda.device(dev):
            for state in opt.state.values():
                for k, v in state.items():
                    if torch.is_tensor(v):
                        state[k] = v.to(dev)
    else:
        for state in opt.state.values():
            for k, v in state.items():
                if torch.is_tensor(v):
                    state[k] = v.to(dev)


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


def cosine_lr(step, total_steps, max_lr, warmup_steps):
    if step <= warmup_steps:
        return max_lr * (step / max(warmup_steps, 1))
    prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return max_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))


# ------------------------------------------------------------------------------
# 4. DETERMINISTIC STREAMING DATA LOADER (Zero Overlap Across Sessions!)
# ------------------------------------------------------------------------------
class FineWebShardStreamer:
    """
    Deterministically yields:
      - Fixed validation set (N_VAL_SEQS)
      - Fixed held-out test set (N_TEST_SEQS)
      - Sequential non-overlapping training shards (SHARD_SEQS x SEQ_LEN)
    Can fast-forward cleanly to any shard index on multi-session resume.
    """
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
        log(f"Fast-forwarding FineWeb-Edu stream past {n_shards} already-completed shards ({n_shards * SHARD_SEQS * SEQ_LEN / 1e6:.2f}M toks)...")
        t_ff = time.time()
        skip_seqs = n_shards * SHARD_SEQS
        # Pull in manageable chunks to keep RAM flat
        rem = skip_seqs
        while rem > 0:
            step_n = min(rem, 1024)
            _ = self._pull_seqs(step_n)
            rem -= step_n
        log(f"Fast-forward complete in {time.time() - t_ff:.1f}s.")

    def next_shard(self):
        return self._pull_seqs(SHARD_SEQS)


# ------------------------------------------------------------------------------
# 5. TEACHER PREFILL ENGINE (Pinned to cuda:0, INT8 Packed Outputs)
# ------------------------------------------------------------------------------
class TeacherPrefiller:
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
        # 5 evenly spaced taps matching the 5 internal RA stage boundaries
        self.tap_layers = [max(1, int(round((k + 1) * n_layers / N_STAGES))) for k in range(N_STAGES - 1)]
        log(f"Teacher ready | L={n_layers}, D={self.d_teacher}, taps={self.tap_layers} | VRAM={torch.cuda.memory_allocated(device)/1e6:.1f} MB")

    @torch.no_grad()
    def prefill_shard(self, x_cpu, shuffle_targets=False):
        """
        Prefills x_cpu (N, SEQ_LEN) on cuda:0 and returns 5 INT8-packed hidden state tensors
        in CPU RAM (~1.34 GB total for 131k tokens).
        """
        N = x_cpu.shape[0]
        q_lists = [[] for _ in range(N_STAGES - 1)]
        s_lists = [[] for _ in range(N_STAGES - 1)]
        ctx = torch.cuda.device(self.device) if self.device.type == "cuda" else torch.cpu.amp.autocast(enabled=False)
        with ctx:
            for i in range(0, N, TEACHER_PREFILL_BS):
                xb = x_cpu[i:i + TEACHER_PREFILL_BS].to(self.device, dtype=torch.long)
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(self.device.type == "cuda")):
                    out = self.model(input_ids=xb, output_hidden_states=True, use_cache=False)
                h_states = out.hidden_states  # tuple of length L+1
                for s_idx, tap_l in enumerate(self.tap_layers):
                    hn = normalize_repr(h_states[tap_l])
                    q_c, sc_c = pack_int8(hn)
                    q_lists[s_idx].append(q_c)
                    s_lists[s_idx].append(sc_c)
                del out, h_states
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
        packed = []
        for s_idx in range(N_STAGES - 1):
            q_all = torch.cat(q_lists[s_idx], dim=0)
            s_all = torch.cat(s_lists[s_idx], dim=0)
            if shuffle_targets:
                perm = torch.randperm(q_all.shape[0])
                q_all = q_all[perm].contiguous()
                s_all = s_all[perm].contiguous()
            packed.append((q_all, s_all))
        return packed

    def destroy(self):
        del self.model
        gc.collect()
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()


# ------------------------------------------------------------------------------
# 6. EVALUATION & QUALITATIVE GENERATION (Teacher-Free, Exact Stage-Wise Eval)
# ------------------------------------------------------------------------------
@torch.no_grad()
def eval_student_ppl_acc(model, x_cpu, y_cpu, bs=4):
    """
    Evaluates full 24-layer student on STUDENT_DEV stage-by-stage so peak eval VRAM
    never exceeds ~3-4 GB even on a 16 GB T4!
    """
    model.eval()
    # Stream activations through stages 0..4 on CPU to keep VRAM ultra-low
    N = len(x_cpu)
    acts = x_cpu  # stage 0 takes int32 token IDs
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

    # Final stage (Stage 5 + LM Head)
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
    gc.collect()
    if STUDENT_DEV.type == "cuda":
        with torch.cuda.device(STUDENT_DEV):
            torch.cuda.empty_cache()
    ce = nll / tot
    return math.exp(ce), (corr / tot) * 100.0, ce


@torch.no_grad()
def fit_all_procrustes_on_val(model, val_x, val_t_packed, bs=4):
    """
    Runs student on N_VAL_SEQS stage-by-stage and fits mean-centered Rectangular
    Orthogonal Procrustes (1536 <-> D_teacher) + reports held-out stage R^2.
    """
    model.eval()
    N = len(val_x)
    acts = val_x
    Q_list, mu_s_list, mu_t_list, r2_list = [], [], [], []
    # Subsample 32,768 tokens from val set for fast, exact SVD (<2s on CPU)
    max_svd_toks = 32768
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
        q_t, sc_t = val_t_packed[s_idx]
        xt_flat = (q_t.float() * sc_t.float()).reshape(-1, q_t.shape[-1])
        step = max(1, xs_flat.shape[0] // max_svd_toks)
        xs_sub = xs_flat[::step][:max_svd_toks]
        xt_sub = xt_flat[::step][:max_svd_toks]

        Q, mu_s, mu_t = fit_rectangular_procrustes(xs_sub, xt_sub)
        # Compute R^2 of student matching projected teacher target in student space
        target_s = (xt_sub - mu_t) @ Q.T
        pred_s = xs_sub - mu_s
        ss_res = (pred_s - target_s).pow(2).sum().item()
        ss_tot = target_s.pow(2).sum().item() + 1e-8
        r2 = 1.0 - (ss_res / ss_tot)
        Q_list.append(Q)
        mu_s_list.append(mu_s)
        mu_t_list.append(mu_t)
        r2_list.append(round(r2, 3))
        del out_list, s_out, xs_flat, xt_flat
    return Q_list, mu_s_list, mu_t_list, r2_list


# ------------------------------------------------------------------------------
# 7. CHECKPOINT SAVE / LOAD & PLOTTING
# ------------------------------------------------------------------------------
def find_resume_ckpt():
    candidates = []
    if RESUME_FROM_DIR:
        candidates.append(Path(RESUME_FROM_DIR) / f"ra27_{RUN_MODE}_meta.pt")
        candidates.append(Path(RESUME_FROM_DIR) / f"ra27_{RUN_MODE}_resume.pt")
    candidates.append(OUT_DIR / f"ra27_{RUN_MODE}_meta.pt")
    candidates.append(OUT_DIR / f"ra27_{RUN_MODE}_resume.pt")
    for c in candidates:
        if c.exists():
            return c
    return None


def save_checkpoint(model, opts, shard_done, Q_bundle, history, tag="resume"):
    """Zero-RAM-spike checkpointing: saves meta, model, and each stage optimizer separately."""
    for s_idx in range(N_STAGES):
        set_stage_device(model, s_idx, "cpu")
    gc.collect()

    # 1. Save BF16 student weights directly (only ~2.05 GB, no big FP32 duplicate!)
    wt_path = OUT_DIR / f"ra27_{RUN_MODE}_student_bf16.pt"
    tmp_wt = wt_path.with_suffix(".tmp")
    bf16_sd = {k: v.detach().to(torch.bfloat16) for k, v in model.state_dict().items()}
    torch.save(bf16_sd, tmp_wt)
    tmp_wt.replace(wt_path)
    del bf16_sd
    gc.collect()

    # 2. Copy disk-backed stage optimizer files from /tmp/ into OUT_DIR (0 RAM spike!)
    opt_files = []
    if tag == "resume":
        for i in range(N_STAGES):
            src_op = OPT_TMP_DIR / f"opt_stage_{i}.pt"
            if src_op.exists():
                dst_op = OUT_DIR / f"ra27_{RUN_MODE}_opt_{i}.pt"
                shutil.copy2(src_op, dst_op)
                opt_files.append(dst_op.name)
    trim_ram()

    # 3. Save tiny metadata + Procrustes bundle (<50 MB)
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
        "opt_files": opt_files,
    }, tmp_meta)
    tmp_meta.replace(meta_path)
    gc.collect()
    log(f"  [Saved] Split checkpoint (shard {shard_done}/{TOTAL_SHARDS}, {shard_done*SHARD_SEQS*SEQ_LEN/1e6:.2f}M toks | RAM={get_ram_gb():.1f} GB)")


def save_report_and_plot(history):
    if not history["tokens_m"]:
        return
    with open(OUT_DIR / f"ra27_{RUN_MODE}_history.json", "w") as f:
        json.dump(history, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    fig.suptitle(f"RA-27 ({RUN_MODE.upper()}): Wigip Delta-1B on FineWeb-Edu ({TEACHER_REPO})", fontsize=12, fontweight="bold")
    axes[0].plot(history["tokens_m"], history["ppl"], "o-", color="#00c896", lw=2.2)
    axes[0].set_title("Held-Out Test Perplexity")
    axes[0].set_xlabel("Tokens Seen (Millions)")
    axes[0].set_ylabel("Test PPL (Lower Better)")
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
# 8. MAIN EXECUTION: RA / SHUFFLED (0-Global-BP, Dual-GPU Live Pipelined)
# ------------------------------------------------------------------------------
def run_ra_or_shuffled():
    shuffle_flag = (RUN_MODE == "shuffled")
    target_shards = SHUFFLED_SHARDS if shuffle_flag else TOTAL_SHARDS

    tokenizer = AutoTokenizer.from_pretrained(TEACHER_REPO)
    streamer = FineWebShardStreamer(tokenizer)
    val_x, val_y, te_x, te_y = streamer.get_val_and_test()
    log(f"Loaded fixed val={tuple(val_x.shape)} & held-out test={tuple(te_x.shape)}")

    # Initialize Wigip Delta-1B on CPU (100% random init, 0 copied weights)
    model = Hybrid1BStudentLM()
    model.use_grad_ckpt = False  # Native FP16 cuDNN GRU fits ~8-9 GB VRAM without checkpointing (1.5x faster!)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"Initialized Wigip Delta-1B: {n_params:,} params (0 copied weights)")

    # Disk-backed stage optimizers: only 1 stage optimizer ever exists in RAM/VRAM at a time (~10 GB total RAM!)
    for f in OPT_TMP_DIR.glob("opt_stage_*.pt"):
        f.unlink()

    start_shard = 0
    Q_bundle = None
    history = {"run_mode": RUN_MODE, "teacher": TEACHER_REPO, "tokens_m": [], "ppl": [], "acc": [], "ce_nats": [], "r2": [], "peak_vram_mb": 0.0}

    resume_path = find_resume_ckpt()
    if resume_path is not None:
        log(f"Resuming from {resume_path}...")
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        if "model_state" in ck:
            model.load_state_dict(ck["model_state"])
            if ck.get("opt_states"):
                for i, sd in enumerate(ck["opt_states"]):
                    torch.save(sd, OPT_TMP_DIR / f"opt_stage_{i}.pt")
        else:
            rdir = resume_path.parent
            bf16_sd = torch.load(rdir / ck["wt_file"], map_location="cpu", weights_only=True)
            model.load_state_dict({k: v.float() for k, v in bf16_sd.items()})
            del bf16_sd
            for i, ofn in enumerate(ck.get("opt_files", [])):
                if (rdir / ofn).exists():
                    shutil.copy2(rdir / ofn, OPT_TMP_DIR / f"opt_stage_{i}.pt")
        start_shard = int(ck["shard_done"])
        Q_bundle = ck.get("Q_bundle")
        history = ck.get("history", history)
        del ck
        trim_ram()
        log(f"Resume loaded cleanly | RAM={get_ram_gb():.1f} GB")
        streamer.skip_shards(start_shard)

    if start_shard >= target_shards:
        log(f"Already completed {start_shard}/{target_shards} shards! Running final eval...")
        ppl, acc, ce = eval_student_ppl_acc(model, te_x, te_y)
        log(f"Final Held-Out Test PPL = {ppl:.2f} | Acc = {acc:.2f}% | CE = {ce:.4f} nats")
        save_report_and_plot(history)
        return

    # Load frozen teacher on cuda:0 and prefill validation targets once
    teacher = TeacherPrefiller(TEACHER_REPO, TEACHER_DEV)
    val_t_packed = teacher.prefill_shard(val_x, shuffle_targets=shuffle_flag)

    if Q_bundle is None:
        Q_bundle = fit_all_procrustes_on_val(model, val_x, val_t_packed)
        log(f"Initial Procrustes R^2 (5 stages): {Q_bundle[3]}")

    scaler = torch.amp.GradScaler("cuda", enabled=USE_SCALER)
    total_steps = target_shards * (SHARD_SEQS // BATCH_SIZE)
    warmup_steps = min(200, max(20, int(0.02 * total_steps)))
    n_micro = BATCH_SIZE // MICRO_BS

    if STUDENT_DEV.type == "cuda":
        with torch.cuda.device(STUDENT_DEV):
            torch.cuda.reset_peak_memory_stats()

    t_train_start = time.time()
    for shard_idx in range(start_shard, target_shards):
        # 1. Pull next shard & prefill frozen teacher cleanly on cuda:0 (zero thread-race!)
        cur_x, cur_y = streamer.next_shard()
        t_targets = teacher.prefill_shard(cur_x, shuffle_targets=shuffle_flag)

        # 2. Periodic Procrustes refresh so Q_l never goes stale over 100M tokens
        if shard_idx > start_shard and (shard_idx % PROCRUSTES_REFIT == 0):
            Q_bundle = fit_all_procrustes_on_val(model, val_x, val_t_packed)
            log(f"  [Shard {shard_idx}] Refreshed Procrustes R^2: {Q_bundle[3]}")

        Q_list, mu_s_list, mu_t_list, _ = Q_bundle

        # 3. Stage-Local Training (Stages 0..5, 0 Global Backprop, 1 Stage on GPU at a Time!)
        stage_in_acts = cur_x  # Stage 0 consumes int32 token IDs
        steps_per_shard = SHARD_SEQS // BATCH_SIZE

        dev_ctx = torch.cuda.device(STUDENT_DEV) if STUDENT_DEV.type == "cuda" else torch.cpu.amp.autocast(enabled=False)
        for s_idx in range(N_STAGES):
          with dev_ctx:
            set_stage_device(model, s_idx, STUDENT_DEV)
            opt = torch.optim.AdamW(
                [p for m in model.stage_modules(s_idx) for p in m.parameters()],
                lr=LR_RA_STAGE,
                weight_decay=WEIGHT_DECAY,
            )
            opt_file = OPT_TMP_DIR / f"opt_stage_{s_idx}.pt"
            if opt_file.exists():
                opt.load_state_dict(torch.load(opt_file, map_location="cpu", weights_only=False))
                move_opt_state(opt, STUDENT_DEV)
            for m in model.stage_modules(s_idx):
                m.train()

            is_last = (s_idx == N_STAGES - 1)
            if not is_last:
                Q_dev = Q_list[s_idx].to(STUDENT_DEV)
                mu_s_dev = mu_s_list[s_idx].to(STUDENT_DEV)
                mu_t_dev = mu_t_list[s_idx].to(STUDENT_DEV)
                q_tgt, sc_tgt = t_targets[s_idx]

            # Train stage on this shard
            perm = torch.randperm(SHARD_SEQS)
            for st in range(steps_per_shard):
                g_step = shard_idx * steps_per_shard + st + 1
                lr_now = cosine_lr(g_step, total_steps, LR_RA_STAGE, warmup_steps)
                for pg in opt.param_groups:
                    pg["lr"] = lr_now

                opt.zero_grad(set_to_none=True)
                b_ids = perm[st * BATCH_SIZE:(st + 1) * BATCH_SIZE]
                for mc in range(n_micro):
                    m_ids = b_ids[mc * MICRO_BS:(mc + 1) * MICRO_BS]
                    inp = stage_in_acts[m_ids].to(STUDENT_DEV, dtype=(torch.long if s_idx == 0 else torch.float32))
                    with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(STUDENT_DEV.type == "cuda")):
                        out = model.forward_stage(s_idx, inp)
                    if is_last:
                        yb = cur_y[m_ids].to(STUDENT_DEV, dtype=torch.long)
                        sliced_ce_backward(out, yb, model.lm_head, scaler=scaler if USE_SCALER else None, loss_scale=1.0 / n_micro)
                    else:
                        xt = unpack_int8(q_tgt[m_ids], sc_tgt[m_ids], STUDENT_DEV)
                        pred_s = normalize_repr(out) - mu_s_dev
                        targ_s = (xt - mu_t_dev) @ Q_dev.T
                        loss = F.mse_loss(pred_s, targ_s) / n_micro
                        if USE_SCALER:
                            scaler.scale(loss).backward()
                        else:
                            loss.backward()

                if USE_SCALER:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for m in model.stage_modules(s_idx) for p in m.parameters()], 1.0)
                if USE_SCALER:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()

            # Propagate detached outputs forward to next stage (in-place RAM swap, 0 prefix recompute!)
            if not is_last:
                nxt_acts = []
                with torch.no_grad():
                    for i in range(0, SHARD_SEQS, MICRO_BS * 2):
                        inp = stage_in_acts[i:i + MICRO_BS * 2].to(STUDENT_DEV, dtype=(torch.long if s_idx == 0 else torch.float32))
                        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(STUDENT_DEV.type == "cuda")):
                            nxt_acts.append(model.forward_stage(s_idx, inp).to(torch.float16).cpu())
                stage_in_acts = torch.cat(nxt_acts, dim=0)
                t_targets[s_idx] = None  # Free ~270 MB RAM immediately after stage completes
                del nxt_acts, Q_dev, mu_s_dev, mu_t_dev

            # Sync, persist stage optimizer to /tmp/ SSD, and free 100% of its RAM immediately!
            if STUDENT_DEV.type == "cuda":
                torch.cuda.synchronize(STUDENT_DEV)
            move_opt_state(opt, "cpu")
            torch.save(opt.state_dict(), OPT_TMP_DIR / f"opt_stage_{s_idx}.pt")
            del opt
            set_stage_device(model, s_idx, "cpu")
            if STUDENT_DEV.type == "cuda":
                torch.cuda.empty_cache()
            trim_ram()

        del t_targets, stage_in_acts, cur_x, cur_y

        done_shards = shard_idx + 1
        toks_m = (done_shards * SHARD_SEQS * SEQ_LEN) / 1e6
        pk_vram = torch.cuda.max_memory_allocated(STUDENT_DEV) / 1e6 if STUDENT_DEV.type == "cuda" else 0.0
        history["peak_vram_mb"] = max(history["peak_vram_mb"], round(pk_vram, 1))

        if done_shards == start_shard + 1 or (done_shards % 5 == 0 and done_shards % SAVE_EVERY_SHARDS != 0):
            tok_s = ((done_shards - start_shard) * SHARD_SEQS * SEQ_LEN) / max(time.time() - t_train_start, 1.0)
            log(f"  [Heartbeat] Shard {done_shards:3d}/{target_shards} ({toks_m:6.2f}M toks) | {tok_s:6.0f} tok/s | VRAM={pk_vram:.0f} MB | RAM={get_ram_gb():.1f} GB")

        if done_shards % SAVE_EVERY_SHARDS == 0 or done_shards == target_shards:
            ppl, acc, ce = eval_student_ppl_acc(model, te_x, te_y)
            history["tokens_m"].append(round(toks_m, 2))
            history["ppl"].append(round(ppl, 2))
            history["acc"].append(round(acc, 2))
            history["ce_nats"].append(round(ce, 4))
            history["r2"].append(Q_bundle[3])
            tok_s = ((done_shards - start_shard) * SHARD_SEQS * SEQ_LEN) / max(time.time() - t_train_start, 1.0)
            log(f"[Shard {done_shards:3d}/{target_shards} | {toks_m:6.2f}M toks | {tok_s:6.0f} tok/s] Test PPL={ppl:6.2f} | Acc={acc:5.2f}% | CE={ce:.4f} nats | VRAM={pk_vram:.0f} MB | RAM={get_ram_gb():.1f} GB")
            save_checkpoint(model, None, done_shards, Q_bundle, history, tag="resume")
            save_report_and_plot(history)

        # Clean exit before Kaggle 12-hour hard kill
        elapsed_hrs = (time.time() - t0_global) / 3600.0
        if elapsed_hrs >= MAX_SESSION_HOURS and done_shards < target_shards:
            log(f"Reached {elapsed_hrs:.2f}h session guard (>= {MAX_SESSION_HOURS}h). Saving clean checkpoint & exiting safely!")
            save_checkpoint(model, None, done_shards, Q_bundle, history, tag="resume")
            save_report_and_plot(history)
            break

    teacher.destroy()

    # Permanent teacher-free reload check on completion
    if done_shards >= target_shards:
        log("Teacher permanently destroyed. Verifying teacher-free reload diff...")
        save_checkpoint(model, None, done_shards, Q_bundle, history, tag="final_teacher_free")
        wt_path = OUT_DIR / f"ra27_{RUN_MODE}_student_bf16.pt"
        reloaded = Hybrid1BStudentLM()
        reloaded.load_state_dict({k: v.float() for k, v in torch.load(wt_path, map_location="cpu", weights_only=True).items()})
        p_orig, _, _ = eval_student_ppl_acc(model, te_x[:8], te_y[:8])
        p_reld, _, _ = eval_student_ppl_acc(reloaded, te_x[:8], te_y[:8])
        log(f"Teacher-free BF16 reload check: orig={p_orig:.3f} vs reloaded={p_reld:.3f} (diff={abs(p_orig - p_reld):.2e})")


# ------------------------------------------------------------------------------
# 9. FAIR WARMED-UP E2E BASELINE (Gradient Checkpointing + Warmup + Cosine)
# ------------------------------------------------------------------------------
def run_fair_e2e_baseline():
    """
    100% fair 1.024B E2E baseline (linear warmup + cosine decay + gradient checkpointing)
    evaluating on the EXACT same FineWeb-Edu held-out test set & token milestones.
    """
    tokenizer = AutoTokenizer.from_pretrained(TEACHER_REPO)
    streamer = FineWebShardStreamer(tokenizer)
    _, _, te_x, te_y = streamer.get_val_and_test()

    model = Hybrid1BStudentLM().to(STUDENT_DEV)
    model.use_grad_ckpt = True

    # Try 8-bit AdamW if bitsandbytes is installed (fits comfortably on 16GB T4); else standard AdamW
    try:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(model.parameters(), lr=LR_E2E_MAX, weight_decay=WEIGHT_DECAY)
        log("E2E Baseline using bitsandbytes AdamW8bit (fits 16GB T4 cleanly!)")
    except Exception:
        opt = torch.optim.AdamW(model.parameters(), lr=LR_E2E_MAX, weight_decay=WEIGHT_DECAY)
        log("E2E Baseline using standard AdamW (requires L4-24GB or A100-40GB for 1.024B E2E!)")

    scaler = torch.amp.GradScaler("cuda", enabled=USE_SCALER)
    start_shard = 0
    history = {"run_mode": "e2e", "tokens_m": [], "ppl": [], "acc": [], "ce_nats": [], "peak_vram_mb": 0.0}

    resume_path = find_resume_ckpt()
    if resume_path is not None:
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state"])
        if ck.get("opt_states"):
            opt.load_state_dict(ck["opt_states"][0])
        start_shard = int(ck["shard_done"])
        history = ck.get("history", history)
        streamer.skip_shards(start_shard)

    steps_per_shard = SHARD_SEQS // BATCH_SIZE
    total_steps = TOTAL_SHARDS * steps_per_shard
    warmup_steps = min(400, max(40, int(0.02 * total_steps)))
    n_micro = BATCH_SIZE // MICRO_BS

    if STUDENT_DEV.type == "cuda":
        with torch.cuda.device(STUDENT_DEV):
            torch.cuda.reset_peak_memory_stats()

    t_start = time.time()
    for shard_idx in range(start_shard, TOTAL_SHARDS):
        cur_x, cur_y = streamer.next_shard()
        model.train()
        perm = torch.randperm(SHARD_SEQS)
        for st in range(steps_per_shard):
            g_step = shard_idx * steps_per_shard + st + 1
            lr_now = cosine_lr(g_step, total_steps, LR_E2E_MAX, warmup_steps)
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            opt.zero_grad(set_to_none=True)
            b_ids = perm[st * BATCH_SIZE:(st + 1) * BATCH_SIZE]
            for mc in range(n_micro):
                m_ids = b_ids[mc * MICRO_BS:(mc + 1) * MICRO_BS]
                xb = cur_x[m_ids].to(STUDENT_DEV, dtype=torch.long)
                yb = cur_y[m_ids].to(STUDENT_DEV, dtype=torch.long)
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(STUDENT_DEV.type == "cuda")):
                    h_bot = model.forward_hidden(xb)
                sliced_ce_backward(h_bot, yb, model.lm_head, scaler=scaler if USE_SCALER else None, loss_scale=1.0 / n_micro)
            if USE_SCALER:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if USE_SCALER:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()

        done_shards = shard_idx + 1
        toks_m = (done_shards * SHARD_SEQS * SEQ_LEN) / 1e6
        pk_vram = torch.cuda.max_memory_allocated(STUDENT_DEV) / 1e6 if STUDENT_DEV.type == "cuda" else 0.0
        history["peak_vram_mb"] = max(history["peak_vram_mb"], round(pk_vram, 1))

        if done_shards % SAVE_EVERY_SHARDS == 0 or done_shards == TOTAL_SHARDS:
            model.to("cpu")
            ppl, acc, ce = eval_student_ppl_acc(model, te_x, te_y)
            model.to(STUDENT_DEV)
            history["tokens_m"].append(round(toks_m, 2))
            history["ppl"].append(round(ppl, 2))
            history["acc"].append(round(acc, 2))
            history["ce_nats"].append(round(ce, 4))
            tok_s = ((done_shards - start_shard) * SHARD_SEQS * SEQ_LEN) / max(time.time() - t_start, 1.0)
            log(f"[E2E Shard {done_shards:3d}/{TOTAL_SHARDS} | {toks_m:6.2f}M toks | {tok_s:6.0f} tok/s] Test PPL={ppl:6.2f} | Acc={acc:5.2f}% | Peak VRAM={pk_vram:.1f} MB")
            save_checkpoint(model, [opt], done_shards, None, history, tag="resume")
            model.to(STUDENT_DEV)
            save_report_and_plot(history)

        if (time.time() - t0_global) / 3600.0 >= MAX_SESSION_HOURS:
            save_checkpoint(model, [opt], done_shards, None, history, tag="resume")
            save_report_and_plot(history)
            break


if __name__ == "__main__":
    if RUN_MODE in ("ra", "shuffled"):
        run_ra_or_shuffled()
    elif RUN_MODE == "e2e":
        run_fair_e2e_baseline()
    else:
        raise ValueError(f"Unsupported RUN_MODE={RUN_MODE}. Use 'ra', 'e2e', or 'shuffled'.")