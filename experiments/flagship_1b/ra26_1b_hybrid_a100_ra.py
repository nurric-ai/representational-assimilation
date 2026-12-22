# ==============================================================================
# RA-26: 1.02B-Parameter Hybrid Student (75% Recurrent + 25% RoPE-GQA Attention)
#        Trained on 10.5M FineWeb-Edu Tokens with 0 Global Backprop (A100-40GB)
#
# Teacher (1.5B Reasoning Specialist, native BF16 ~3.1 GB, Qwen2.5 architecture):
#   - WeiboAI/VibeThinker-1.5B (151,936 vocab, 28 layers, D=1536)
#
# Student (genuinely cross-architecture, 0 copied weights, ~1.02B params):
#   - 24-Layer HybridRecurrentAttentionLM (D=1536, 6 Stages x [3 Conv-GRU + 1 RoPE-GQA])
#   - Factorized untied embeddings (151,936 <-> 768 <-> 1536): keeps tok_emb frozen
#     during Adapter training while devoting ~77% of params (~788M) to deep layers!
#   - Core: Stages 0..4 (Layers 0..19 -> 5 Procrustes/PCA depths of VibeThinker-1.5B)
#   - Adapter: Stage 5 (Layers 20..23 + RMSNorm + factorized lm_head, 0 grad to Core)
#
# Key Scale-Up Innovations (built for A100-40GB & L4-24GB):
#   1. Rolling-Shard Streaming (40 shards x 262k tokens = 10.49M tokens, <5 GB RAM!)
#   2. Zero Prefix Recomputation: caches each stage's BF16 output per shard -> fast!
#   3. Native BF16 + FlashAttention-2 (SDPA) + Fused AdamW + Exact Token-Sliced CE
#      (auto-uses LigerFusedLinearCrossEntropyLoss if liger_kernel is installed).
#   4. Clean Teacher-Free Absolute Peak VRAM tracking (teacher offloaded to CPU
#      before student stage training & permanently deleted before evaluation).
#   5. Auto-checkpoints student every 10 shards + strict 1B E2E & Shuffled controls.
# ==============================================================================
import os, gc, math, time, copy, json, zipfile
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from pathlib import Path
from IPython.display import display, Image as IPyImage

os.environ["TOKENIZERS_PARALLELISM"] = "false"

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from datasets import load_dataset
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.54.0", "datasets", "accelerate"])
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from datasets import load_dataset

# Optional Liger-Kernel acceleration (exact fused Triton Linear+CE; safe fallback!)
USE_LIGER = False
try:
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
    USE_LIGER = True
except Exception:
    USE_LIGER = False

t0_global = time.time()
def log(msg):
    print(f"[{time.time() - t0_global:7.1f}s] {msg}", flush=True)

# ------------------------------------------------------------------------------
# 1. Config & Hardware Check (A100-40GB / L4-24GB Native BF16)
# ------------------------------------------------------------------------------
SEED = 2600
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP_DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
OUT_DIR = Path("/kaggle/working/RA26_1B_run") if Path("/kaggle/working").exists() else Path("./RA26_1B_run")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TEACHER_REPO      = "WeiboAI/VibeThinker-1.5B"
DATASET_REPO      = "HuggingFaceFW/fineweb-edu"
DATASET_CONFIG    = "sample-10BT"

SEQ_LEN           = 512
SEQS_PER_SHARD    = 512     # 512 x 512 = 262,144 tokens per rolling shard (~4 GB RAM total!)
N_SHARDS          = 40      # 40 shards = 10,485,760 training tokens (~10.5M)
N_SHUFFLE_SHARDS  = 8       # 2.1M-token fast shuffled sanity check
N_TEST_SEQS       = 256     # 131,072 held-out FineWeb-Edu test tokens
N_VAL_SEQS        = 128     # 65,536 held-out val tokens for Stage R2

# 1.02B Hybrid Student Geometry (24 layers = 6 stages x [3 Conv-GRU + 1 RoPE-GQA])
D_MODEL           = 1536
D_EMB_BOTTLENECK  = 768     # Factorized untied vocab (151,936 <-> 768 <-> 1536)
FFN_HIDDEN        = 4096
N_Q_HEADS         = 12      # head_dim = 128 (FlashAttention-2 optimal!)
N_KV_HEADS        = 4       # 3:1 Grouped-Query Attention
N_CORE_STAGES     = 5       # 5 core stages x 4 layers = 20 core layers
BLOCKS_PER_STAGE  = 4       # [Recurrent, Recurrent, Recurrent, Attention]
N_ADAPTER_BLOCKS  = 4       # Stage 5: [Recurrent, Recurrent, Recurrent, Attention]
N_TOTAL_LAYERS    = N_CORE_STAGES * BLOCKS_PER_STAGE + N_ADAPTER_BLOCKS  # 24 layers

BATCH_SIZE        = 16      # 8,192 tokens/step -> 32 steps/shard x 40 shards = 1,280 steps
MICRO_BS_E2E      = 8       # 2 microbatches for E2E to keep A100-40GB from OOMing
SLICE_TOKENS      = 256     # Exact token-sliced CE fallback slice size
LR_CORE           = 8.0e-4
LR_ADAPTER        = 6.0e-4
LR_E2E            = 5.0e-4

log(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | PyTorch {torch.__version__} | AMP={AMP_DTYPE} | Liger={USE_LIGER}")

def hard_reset_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

def peak_vram_mb():
    if not torch.cuda.is_available():
        return 0.0
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 1e6

# ------------------------------------------------------------------------------
# 2. Load Tokenizer & Stream 10.5M FineWeb-Edu Tokens into Compact INT32 Array
# ------------------------------------------------------------------------------
log(f"Loading tokenizer & teacher config from {TEACHER_REPO}...")
tokenizer = AutoTokenizer.from_pretrained(TEACHER_REPO)
teacher = AutoModelForCausalLM.from_pretrained(
    TEACHER_REPO, dtype=AMP_DTYPE, attn_implementation="sdpa"
).eval()
VOCAB_SIZE = teacher.config.vocab_size
N_T_LAYERS = teacher.config.num_hidden_layers
D_TEACHER  = teacher.config.hidden_size
TEACHER_LAYERS = [
    max(1, round(N_T_LAYERS * p))
    for p in (0.18, 0.34, 0.50, 0.66, 0.82)
]
log(f"Teacher {TEACHER_REPO}: {sum(p.numel() for p in teacher.parameters()):,} params | L={N_T_LAYERS}, D={D_TEACHER}, V={VOCAB_SIZE} | core taps={TEACHER_LAYERS}")

TOTAL_TRAIN_SEQS = N_SHARDS * SEQS_PER_SHARD
TOTAL_SEQS_NEEDED = TOTAL_TRAIN_SEQS + N_VAL_SEQS + N_TEST_SEQS
log(f"Streaming {TOTAL_SEQS_NEEDED * SEQ_LEN:,} tokens from {DATASET_REPO} ({DATASET_CONFIG})...")

t_ds = time.time()
stream_ds = load_dataset(DATASET_REPO, name=DATASET_CONFIG, split="train", streaming=True)
buf_ids = []
target_tok = TOTAL_SEQS_NEEDED * (SEQ_LEN + 1)
for ex in stream_ds:
    txt = ex.get("text", "").strip()
    if len(txt) < 120:
        continue
    buf_ids.extend(tokenizer.encode(txt, add_special_tokens=False))
    buf_ids.append(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)
    if len(buf_ids) >= target_tok:
        break

all_seqs = torch.tensor(buf_ids[:target_tok], dtype=torch.int32).reshape(TOTAL_SEQS_NEEDED, SEQ_LEN + 1)
del buf_ids, stream_ds
gc.collect()

tr_x = all_seqs[:TOTAL_TRAIN_SEQS, :-1].contiguous()
tr_y = all_seqs[:TOTAL_TRAIN_SEQS, 1:].contiguous()
va_x = all_seqs[TOTAL_TRAIN_SEQS:TOTAL_TRAIN_SEQS + N_VAL_SEQS, :-1].contiguous()
va_y = all_seqs[TOTAL_TRAIN_SEQS:TOTAL_TRAIN_SEQS + N_VAL_SEQS, 1:].contiguous()
te_x = all_seqs[TOTAL_TRAIN_SEQS + N_VAL_SEQS:, :-1].contiguous()
te_y = all_seqs[TOTAL_TRAIN_SEQS + N_VAL_SEQS:, 1:].contiguous()
del all_seqs
gc.collect()
log(f"Streamed FineWeb-Edu in {time.time() - t_ds:.1f}s | train={tuple(tr_x.shape)} ({tr_x.numel():,} toks) | test={tuple(te_x.shape)}")

# ------------------------------------------------------------------------------
# 3. Calibrate Mean-Centering + Unit-RMS Stats on Teacher (0 Backprop)
#    (D_TEACHER == D_MODEL == 1536 -> exact 1:1 isometric space, PCA if D differs!)
# ------------------------------------------------------------------------------
log("Calibrating teacher mean-centering & unit-RMS stats + Teacher Test PPL (0 BP)...")
teacher.to(DEVICE)

# Teacher held-out test PPL
@torch.no_grad()
def eval_teacher_ppl():
    nll, corr, tot = 0.0, 0, 0
    for i in range(0, len(te_x), 8):
        xb = te_x[i:i+8].to(DEVICE, dtype=torch.long)
        yb = te_y[i:i+8].to(DEVICE, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
            logits = teacher(xb).logits
        nll += F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE), yb.reshape(-1), reduction="sum").item()
        corr += (logits.argmax(dim=-1) == yb).sum().item()
        tot += yb.numel()
    return math.exp(nll / tot), (corr / tot) * 100.0

teacher_ppl, teacher_acc = eval_teacher_ppl()
log(f"Teacher {TEACHER_REPO} FineWeb-Edu Test PPL = {teacher_ppl:.2f} | Acc = {teacher_acc:.2f}%")

# Fit per-stage LayerNorm + corpus mean-centering + unit-RMS (and PCA if D_TEACHER != D_MODEL)
cal_x = tr_x[:256]
stage_proj = []
stage_mean = []
stage_rms  = []

@torch.no_grad()
def grab_teacher_taps(x_cpu, bs=16):
    bufs = [[] for _ in range(N_CORE_STAGES)]
    for i in range(0, len(x_cpu), bs):
        xb = x_cpu[i:i+bs].to(DEVICE, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
            hs = teacher(xb, output_hidden_states=True).hidden_states
        for s, li in enumerate(TEACHER_LAYERS):
            bufs[s].append(hs[li].to(torch.bfloat16).cpu())
    return [torch.cat(b, 0) for b in bufs]

raw_cal = grab_teacher_taps(cal_x, bs=16)
for s in range(N_CORE_STAGES):
    X = raw_cal[s].float()
    if D_TEACHER != D_MODEL:
        sub = X.reshape(-1, D_TEACHER)[::16].to(DEVICE, dtype=torch.float64)
        mu0 = sub.mean(0, keepdim=True)
        Xc = sub - mu0
        _, evecs = torch.linalg.eigh((Xc.T @ Xc) / max(len(Xc) - 1, 1))
        P = evecs[:, -D_MODEL:].flip(1).float().cpu()
        stage_proj.append((mu0.float().cpu(), P))
        Z = F.layer_norm((X - mu0.float().cpu()) @ P, (D_MODEL,))
    else:
        stage_proj.append(None)
        Z = F.layer_norm(X, (D_MODEL,))
    tm = Z.mean(dim=(0, 1), keepdim=True)
    Zc = Z - tm
    rms = float(Zc.pow(2).mean().sqrt().clamp(min=1e-5).item())
    stage_mean.append(tm.to(torch.float32))
    stage_rms.append(rms)
del raw_cal

@torch.no_grad()
def extract_shard_targets(x_shard_cpu, bs=16):
    """Run teacher on GPU -> mean-centered unit-RMS BF16 targets on CPU (~4 GB for 5 stages)."""
    teacher.to(DEVICE).eval()
    out = [torch.empty(len(x_shard_cpu), SEQ_LEN, D_MODEL, dtype=torch.bfloat16) for _ in range(N_CORE_STAGES)]
    means_d = [m.to(DEVICE) for m in stage_mean]
    for i in range(0, len(x_shard_cpu), bs):
        xb = x_shard_cpu[i:i+bs].to(DEVICE, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
            hs = teacher(xb, output_hidden_states=True).hidden_states
        for s, li in enumerate(TEACHER_LAYERS):
            h = hs[li].float()
            if stage_proj[s] is not None:
                mu0, P = stage_proj[s]
                h = (h - mu0.to(DEVICE)) @ P.to(DEVICE)
            z = F.layer_norm(h, (D_MODEL,))
            z = (z - means_d[s]) / stage_rms[s]
            out[s][i:i+bs] = z.to(torch.bfloat16).cpu()
    del means_d
    teacher.cpu()  # Offload teacher so Pure Student VRAM is 100% teacher-free!
    hard_reset_cuda()
    return out

va_targets = extract_shard_targets(va_x, bs=16)
log("Teacher calibrated & val targets extracted. Teacher offloaded to CPU.")

# ------------------------------------------------------------------------------
# 4. 1.02B Hybrid Student: 24 Layers = 6 Stages x [3 Conv-GRU + 1 RoPE-GQA]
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
    """0-Attention linear-time block: Causal Depthwise Conv1d + Gated GRU + SwiGLU."""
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
    """RoPE Grouped-Query FlashAttention-2 block + SwiGLU (every 4th layer)."""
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
    """
    1.02B-param Hybrid LM:
      - 6 stages x [3 HybridRecurrentBlock + 1 HybridGQABlock] = 24 layers (75% attention-free!)
      - Untied factorized embeddings (V <-> 768 <-> 1536): 234M vocab + 788M deep layers!
    """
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

    def embed(self, idx):
        return self.emb_up(self.tok_emb(idx))

    def forward_hidden(self, idx):
        h = self.embed(idx)
        for blk in self.blocks:
            h = blk(h)
        return self.head_down(self.norm_f(h))

    def forward(self, idx):
        return self.lm_head(self.forward_hidden(idx))

liger_ce_fn = LigerFusedLinearCrossEntropyLoss() if USE_LIGER else None

def fused_or_sliced_ce_backward(h_bot, targets, lm_head, slice_tokens=SLICE_TOKENS, loss_scale=1.0):
    """Exact CE backward without ever materializing [B*T, 151936] (~2.5 GB saved!)."""
    h_flat = h_bot.reshape(-1, h_bot.shape[-1])
    y_flat = targets.reshape(-1)
    if USE_LIGER and liger_ce_fn is not None:
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
            loss = liger_ce_fn(lm_head.weight, h_flat, y_flat) * loss_scale
        loss.backward()
        return

    n_tok = h_flat.shape[0]
    h_det = h_flat.detach().requires_grad_(True)
    for i in range(0, n_tok, slice_tokens):
        hs = h_det[i:i+slice_tokens]
        ys = y_flat[i:i+slice_tokens]
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
            logits_s = lm_head(hs)
        loss_s = F.cross_entropy(logits_s.float(), ys, reduction="sum") * (loss_scale / n_tok)
        loss_s.backward()
    h_flat.backward(h_det.grad)

def make_adamw(params, lr):
    try:
        return torch.optim.AdamW(params, lr=lr, weight_decay=1e-2, fused=(DEVICE.type == "cuda"))
    except TypeError:
        return torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)

@torch.no_grad()
def eval_student_ppl_acc(model, x_cpu, y_cpu, bs=8, slice_tokens=256):
    model.to(DEVICE).eval()
    nll, corr, tot = 0.0, 0, 0
    for i in range(0, len(x_cpu), bs):
        xb = x_cpu[i:i+bs].to(DEVICE, dtype=torch.long)
        yb = y_cpu[i:i+bs].to(DEVICE, dtype=torch.long).reshape(-1)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
            hb = model.forward_hidden(xb).reshape(-1, D_EMB_BOTTLENECK)
        for j in range(0, hb.shape[0], slice_tokens):
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                logits = model.lm_head(hb[j:j+slice_tokens]).float()
            yj = yb[j:j+slice_tokens]
            nll += F.cross_entropy(logits, yj, reduction="sum").item()
            corr += (logits.argmax(dim=-1) == yj).sum().item()
            tot += yj.numel()
    return math.exp(nll / tot), (corr / tot) * 100.0

@torch.no_grad()
def eval_all_stage_r2(model, shuffled=False):
    model.to(DEVICE).eval()
    r2s = []
    for s in range(N_CORE_STAGES):
        end_blk = (s + 1) * BLOCKS_PER_STAGE
        sse, sy, sy2, nel = 0.0, 0.0, 0.0, 0
        for i in range(0, len(va_x), 8):
            xb = va_x[i:i+8].to(DEVICE, dtype=torch.long)
            yb = va_targets[s][i:i+8].to(DEVICE, dtype=torch.float32)
            if shuffled:
                yb = yb.roll(shifts=1, dims=0)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                h = model.embed(xb)
                for j in range(end_blk):
                    h = model.blocks[j](h)
                pred = h.float()
            sse += (yb - pred).pow(2).sum().item()
            sy  += yb.sum().item()
            sy2 += yb.pow(2).sum().item()
            nel += yb.numel()
        r2s.append(round(1.0 - sse / max(sy2 - (sy ** 2) / nel, 1e-12), 3))
    model.cpu()
    hard_reset_cuda()
    return r2s

@torch.no_grad()
def greedy_generate(model, prompt, max_new=32):
    model.to(DEVICE).eval()
    ids = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)], dtype=torch.long, device=DEVICE)
    for _ in range(max_new):
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
            logits = model(ids[:, -SEQ_LEN:])[:, -1, :].float()
        ids = torch.cat([ids, logits.argmax(dim=-1, keepdim=True)], dim=1)
    return tokenizer.decode(ids[0].tolist(), skip_special_tokens=True)

# Instantiate prototype & report exact parameter breakdown
proto = Hybrid1BStudentLM()
n_total_p = sum(p.numel() for p in proto.parameters())
n_vocab_p = sum(p.numel() for p in list(proto.tok_emb.parameters()) + list(proto.emb_up.parameters())
                + list(proto.head_down.parameters()) + list(proto.lm_head.parameters()))
n_body_p  = n_total_p - n_vocab_p
log(f"Student Hybrid1BStudentLM: {n_total_p:,} total params ({n_body_p:,} deep body [75% GRU + 25% GQA], {n_vocab_p:,} untied factorized vocab, 0 copied)")
del proto
gc.collect()

# ------------------------------------------------------------------------------
# 5. Rolling-Shard Stage-Local Trainer (0 Global BP, 0 Prefix Recomputation!)
#    Only 1 active 4-layer stage (~131M params) + its optimizer ever sits on GPU!
# ------------------------------------------------------------------------------
def train_1b_rolling_stage_local(n_shards=N_SHARDS, shuffle_targets=False, label="ra26_1b_hybrid_ra", save_ckpts=True):
    model = Hybrid1BStudentLM().cpu()
    for p in model.parameters():
        p.requires_grad_(False)

    # Persistent CPU-offloaded optimizer state dicts per stage (keeps GPU strictly O(1)!)
    opt_states = [None] * (N_CORE_STAGES + 1)
    total_steps = n_shards * (SEQS_PER_SHARD // BATCH_SIZE)
    global_steps = [0] * (N_CORE_STAGES + 1)
    rng = torch.Generator().manual_seed(SEED + (999 if shuffle_targets else 101))

    t_teacher_tot = 0.0
    t_student_tot = 0.0
    max_student_vram_mb = 0.0

    for sh in range(n_shards):
        s0, s1 = sh * SEQS_PER_SHARD, (sh + 1) * SEQS_PER_SHARD
        x_sh = tr_x[s0:s1]
        y_sh = tr_y[s0:s1]

        # 1) Stream teacher targets for this 262k-token shard -> teacher offloaded to CPU!
        t_tp = time.time()
        tgts_sh = extract_shard_targets(x_sh, bs=16)
        t_teacher_tot += time.time() - t_tp

        # 2) Train Core Stages 0..4 sequentially, caching stage output h_cache on CPU (~0.8 GB)
        t_st = time.time()
        h_cache = None

        for st in range(N_CORE_STAGES):
            hard_reset_cuda()
            b0, b1 = st * BLOCKS_PER_STAGE, (st + 1) * BLOCKS_PER_STAGE
            stage_mods = [model.blocks[j] for j in range(b0, b1)]
            if st == 0:
                stage_mods = [model.tok_emb, model.emb_up] + stage_mods

            active_params = []
            for m in stage_mods:
                m.to(DEVICE).train()
                for p in m.parameters():
                    p.requires_grad_(True)
                    active_params.append(p)

            opt = make_adamw(active_params, LR_CORE)
            if opt_states[st] is not None:
                opt.load_state_dict(opt_states[st])
                for state in opt.state.values():
                    for k, v in state.items():
                        if torch.is_tensor(v):
                            state[k] = v.to(DEVICE)

            perm = torch.randperm(SEQS_PER_SHARD, generator=rng)
            for i in range(0, SEQS_PER_SHARD, BATCH_SIZE):
                global_steps[st] += 1
                lr = LR_CORE * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * global_steps[st] / total_steps)))
                for pg in opt.param_groups:
                    pg["lr"] = lr
                idx = perm[i:i+BATCH_SIZE]
                tgt = tgts_sh[st][idx].to(DEVICE, dtype=torch.float32)
                if shuffle_targets:
                    tgt = tgt[torch.randperm(len(idx), device=DEVICE)]

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                    if st == 0:
                        h = model.embed(x_sh[idx].to(DEVICE, dtype=torch.long))
                    else:
                        h = h_cache[idx].to(DEVICE)
                    for j in range(b0, b1):
                        h = model.blocks[j](h)
                    hf = h.float()
                    loss = F.mse_loss(hf, tgt) + 0.5 * (1.0 - F.cosine_similarity(hf, tgt, dim=-1).mean())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(active_params, 1.0)
                opt.step()

            max_student_vram_mb = max(max_student_vram_mb, peak_vram_mb())

            # Forward-cache this stage's updated output for Stage st+1 (0 prefix recomputation!)
            next_h = torch.empty(SEQS_PER_SHARD, SEQ_LEN, D_MODEL, dtype=torch.bfloat16)
            with torch.no_grad():
                for i in range(0, SEQS_PER_SHARD, BATCH_SIZE):
                    with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                        h = model.embed(x_sh[i:i+BATCH_SIZE].to(DEVICE, dtype=torch.long)) if st == 0 else h_cache[i:i+BATCH_SIZE].to(DEVICE)
                        for j in range(b0, b1):
                            h = model.blocks[j](h)
                    next_h[i:i+BATCH_SIZE] = h.to(torch.bfloat16).cpu()
            h_cache = next_h

            # Offload stage optimizer + weights back to CPU
            opt_sd = opt.state_dict()
            for state in opt_sd["state"].values():
                for k, v in state.items():
                    if torch.is_tensor(v):
                        state[k] = v.cpu()
            opt_states[st] = opt_sd
            for m in stage_mods:
                for p in m.parameters():
                    p.requires_grad_(False)
                m.cpu()
            del opt
            hard_reset_cuda()

        del tgts_sh

        # 3) Train Adapter Stage (Blocks 20..23 + norm_f + factorized lm_head) directly from h_cache!
        ad_st = N_CORE_STAGES
        b0 = N_CORE_STAGES * BLOCKS_PER_STAGE
        ad_mods = [model.blocks[j] for j in range(b0, N_TOTAL_LAYERS)] + [model.norm_f, model.head_down, model.lm_head]
        ad_params = []
        for m in ad_mods:
            m.to(DEVICE).train()
            for p in m.parameters():
                p.requires_grad_(True)
                ad_params.append(p)

        opt_a = make_adamw(ad_params, LR_ADAPTER)
        if opt_states[ad_st] is not None:
            opt_a.load_state_dict(opt_states[ad_st])
            for state in opt_a.state.values():
                for k, v in state.items():
                    if torch.is_tensor(v):
                        state[k] = v.to(DEVICE)

        perm = torch.randperm(SEQS_PER_SHARD, generator=rng)
        for i in range(0, SEQS_PER_SHARD, BATCH_SIZE):
            global_steps[ad_st] += 1
            lr = LR_ADAPTER * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * global_steps[ad_st] / total_steps)))
            for pg in opt_a.param_groups:
                pg["lr"] = lr
            idx = perm[i:i+BATCH_SIZE]
            hin = h_cache[idx].to(DEVICE)
            yb  = y_sh[idx].to(DEVICE, dtype=torch.long)

            opt_a.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                h = hin
                for j in range(b0, N_TOTAL_LAYERS):
                    h = model.blocks[j](h)
                h_bot = model.head_down(model.norm_f(h))
            fused_or_sliced_ce_backward(h_bot, yb, model.lm_head, slice_tokens=SLICE_TOKENS, loss_scale=1.0)
            torch.nn.utils.clip_grad_norm_(ad_params, 1.0)
            opt_a.step()

        max_student_vram_mb = max(max_student_vram_mb, peak_vram_mb())
        opt_sd = opt_a.state_dict()
        for state in opt_sd["state"].values():
            for k, v in state.items():
                if torch.is_tensor(v):
                    state[k] = v.cpu()
        opt_states[ad_st] = opt_sd
        for m in ad_mods:
            for p in m.parameters():
                p.requires_grad_(False)
            m.cpu()
        del opt_a, h_cache
        hard_reset_cuda()

        t_student_tot += time.time() - t_st

        if (sh + 1) % 10 == 0 or (sh + 1) == n_shards:
            toks_seen = (sh + 1) * SEQS_PER_SHARD * SEQ_LEN
            p_now, a_now = eval_student_ppl_acc(model, te_x, te_y)
            model.cpu()
            hard_reset_cuda()
            log(f"  [{label}] Shard {sh+1:2d}/{n_shards} ({toks_seen/1e6:5.2f}M toks) | Test PPL={p_now:6.2f} | Acc={a_now:.2f}% | Peak VRAM={max_student_vram_mb:6.1f} MB | student_t={t_student_tot:.1f}s")
            if save_ckpts:
                torch.save(model.state_dict(), OUT_DIR / f"{label}_latest.pt")

    del opt_states
    gc.collect()
    r2s = eval_all_stage_r2(model, shuffled=shuffle_targets)
    ppl, acc = eval_student_ppl_acc(model, te_x, te_y)
    sample = greedy_generate(model, "In mathematics, a prime number is defined as")
    model.cpu()
    hard_reset_cuda()
    return model, {
        "tokens": n_shards * SEQS_PER_SHARD * SEQ_LEN,
        "teacher_prefill_s": round(t_teacher_tot, 1),
        "student_time_s": round(t_student_tot, 1),
        "peak_vram_mb": round(max_student_vram_mb, 1),
        "stage_r2": r2s,
        "ppl": round(ppl, 2),
        "acc": round(acc, 2),
        "sample": sample,
    }

# ------------------------------------------------------------------------------
# 6. Matched 1.02B E2E Backprop Baseline (Same 10.5M Tokens, Identical CE!)
# ------------------------------------------------------------------------------
def train_1b_e2e_matched(n_shards=N_SHARDS):
    hard_reset_cuda()
    try:
        model = Hybrid1BStudentLM().to(DEVICE).train()
        opt = make_adamw(model.parameters(), LR_E2E)
        total_steps = n_shards * (SEQS_PER_SHARD // BATCH_SIZE)
        n_micro = BATCH_SIZE // MICRO_BS_E2E
        rng = torch.Generator().manual_seed(SEED + 202)
        gstep = 0
        t_s = time.time()

        for sh in range(n_shards):
            s0, s1 = sh * SEQS_PER_SHARD, (sh + 1) * SEQS_PER_SHARD
            x_sh, y_sh = tr_x[s0:s1], tr_y[s0:s1]
            perm = torch.randperm(SEQS_PER_SHARD, generator=rng)
            for i in range(0, SEQS_PER_SHARD, BATCH_SIZE):
                gstep += 1
                lr = LR_E2E * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * gstep / total_steps)))
                for pg in opt.param_groups:
                    pg["lr"] = lr
                idx = perm[i:i+BATCH_SIZE]
                opt.zero_grad(set_to_none=True)
                for c in range(n_micro):
                    sub = idx[c*MICRO_BS_E2E:(c+1)*MICRO_BS_E2E]
                    xb = x_sh[sub].to(DEVICE, dtype=torch.long)
                    yb = y_sh[sub].to(DEVICE, dtype=torch.long)
                    with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                        h_bot = model.forward_hidden(xb)
                    fused_or_sliced_ce_backward(h_bot, yb, model.lm_head, slice_tokens=SLICE_TOKENS, loss_scale=1.0 / n_micro)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            if (sh + 1) % 10 == 0 or (sh + 1) == n_shards:
                p_now, a_now = eval_student_ppl_acc(model, te_x, te_y)
                model.train()
                log(f"  [e2e_1b_matched]    Shard {sh+1:2d}/{n_shards} ({(sh+1)*SEQS_PER_SHARD*SEQ_LEN/1e6:5.2f}M toks) | Test PPL={p_now:6.2f} | Acc={a_now:.2f}% | Peak VRAM={peak_vram_mb():6.1f} MB")

        peak_mb = peak_vram_mb()
        elapsed = time.time() - t_s
        del opt
        ppl, acc = eval_student_ppl_acc(model, te_x, te_y)
        sample = greedy_generate(model, "In mathematics, a prime number is defined as")
        model.cpu(); del model
        hard_reset_cuda()
        return {
            "oom": False, "tokens": n_shards * SEQS_PER_SHARD * SEQ_LEN,
            "student_time_s": round(elapsed, 1), "peak_vram_mb": round(peak_mb, 1),
            "ppl": round(ppl, 2), "acc": round(acc, 2), "sample": sample,
        }
    except torch.cuda.OutOfMemoryError:
        log("  [e2e_1b_matched] HIT CUDA OOM! (1.02B E2E exceeded GPU VRAM!)")
        hard_reset_cuda()
        return {"oom": True, "tokens": 0, "student_time_s": 0.0, "peak_vram_mb": 40000.0, "ppl": float("nan"), "acc": 0.0, "sample": "OOM"}

# ------------------------------------------------------------------------------
# 7. Execute Arms + Permanently Delete Teacher + Verify Teacher-Free Disk Reload
# ------------------------------------------------------------------------------
log("=== Arm 1: 1.02B Hybrid Stage-Local RA (0 Global BP, 10.5M FineWeb-Edu tokens) ===")
ra_model, res_ra = train_1b_rolling_stage_local(N_SHARDS, shuffle_targets=False, label="ra26_1b_hybrid_ra", save_ckpts=True)

log("=== Arm 2: Fast 2.1M-Token Shuffled Sanity Control (0 Global BP) ===")
shuf_model, res_shuf = train_1b_rolling_stage_local(N_SHUFFLE_SHARDS, shuffle_targets=True, label="ra26_1b_shuffled", save_ckpts=False)
del shuf_model

# Permanently delete teacher from RAM/VRAM before final eval & reload check!
del teacher, va_targets
hard_reset_cuda()
log("Teacher permanently deleted from memory! Verifying teacher-free disk reload...")

ckpt_path = OUT_DIR / "ra26_1b_student_teacher_free.pt"
torch.save(ra_model.state_dict(), ckpt_path)
probe_inp = te_x[:2].to(DEVICE, dtype=torch.long)
ra_model.to(DEVICE).eval()
with torch.no_grad(), torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
    out_orig = ra_model(probe_inp).float().cpu()
ra_model.cpu(); del ra_model
hard_reset_cuda()

reloaded = Hybrid1BStudentLM().to(DEVICE).eval()
reloaded.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
with torch.no_grad(), torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
    out_reld = reloaded(probe_inp).float().cpu()
reload_diff = float((out_orig - out_reld).abs().max().item())
assert reload_diff < 1e-4, f"Reload mismatch: {reload_diff}"
log(f"Verified 1.02B teacher-free disk reload: max_abs_diff = {reload_diff:.2e}")
reloaded.cpu(); del reloaded, probe_inp
hard_reset_cuda()

log("=== Arm 3: Matched 1.02B E2E Backprop Baseline (10.5M FineWeb-Edu tokens) ===")
res_e2e = train_1b_e2e_matched(N_SHARDS)

# ------------------------------------------------------------------------------
# 8. Final Report, Plot & ZIP Bundle
# ------------------------------------------------------------------------------
print("\n" + "=" * 114)
print("RA-26 REPORT: 1.02B-PARAM HYBRID STUDENT (75% RECURRENT + 25% ROPE-GQA) ON 10.5M FINEWEB-EDU TOKENS")
print("=" * 114)
print(f"Teacher: {TEACHER_REPO} (Test PPL = {teacher_ppl:.2f}, Acc = {teacher_acc:.2f}%) | Permanently deleted before reload")
print(f"Student: 24L Hybrid1BStudentLM ({n_total_p:,} params, {n_body_p:,} deep body, 0 copied) | Reload diff: {reload_diff:.2e}")
print(f"Stage Val R2 (5 stages, 0 GBP) -> Shuffled: {res_shuf['stage_r2']} | True RA: {res_ra['stage_r2']}")
print("-" * 114)
print(f"{'Arm':<24} | {'Tokens':>8} | {'Student Time':>12} | {'Peak VRAM (Abs)':>15} | {'Test PPL':>9} | {'Acc':>7}")
print("-" * 114)
for name, r in [("e2e_1b_matched", res_e2e), ("ra26_1b_shuffled (2.1M)", res_shuf), ("ra26_1b_hybrid_ra (0GBP)", res_ra)]:
    ppl_s = "OOM" if r.get("oom") else f"{r['ppl']:.2f}"
    print(f"{name:<24} | {r['tokens']/1e6:>6.2f}M | {r['student_time_s']:>11.1f}s | {r['peak_vram_mb']:>12.1f} MB | {ppl_s:>9} | {r['acc']:>6.2f}%")
print("-" * 114)
print(f"Teacher Prefill Time (10.5M toks, reusable): {res_ra['teacher_prefill_s']:.1f}s")
if not res_e2e.get("oom"):
    print(f"VRAM Reduction (1.02B E2E vs 1.02B Stage-Local RA): {res_e2e['peak_vram_mb'] / max(res_ra['peak_vram_mb'], 1):.2f}x smaller!")
print("Qualitative Greedy Samples ('In mathematics, a prime number is defined as'):")
print(f"  [1B E2E]    {res_e2e['sample']}")
print(f"  [1B RA 0BP] {res_ra['sample']}")
print("=" * 114)

fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
fig.suptitle("RA-26: 1.02B Hybrid Student (VibeThinker-1.5B -> 24L Conv-GRU+GQA, 0 Global BP)", fontsize=12.5, fontweight="bold")

# Panel 1: 5-Stage R2
x_st = np.arange(N_CORE_STAGES)
w = 0.35
axes[0].bar(x_st - w/2, res_shuf["stage_r2"], w, label="Shuffled (0 GBP)", color="#e74c3c")
axes[0].bar(x_st + w/2, res_ra["stage_r2"],   w, label="True VibeThinker (0 GBP)", color="#00c896")
axes[0].set_title("5-Stage Core Assimilation R² (20 Core Layers)")
axes[0].set_xticks(x_st)
axes[0].set_xticklabels([f"St {i}\n(L{i*4}-{i*4+3})" for i in range(N_CORE_STAGES)])
axes[0].set_ylabel("Held-Out Centered State R²")
axes[0].set_ylim(0, 1.05)
axes[0].legend(fontsize=8)
axes[0].grid(axis="y", alpha=0.25)

# Panel 2: Peak Absolute VRAM (1.02B E2E vs 1.02B RA)
v_labels = ["1.02B E2E\n(Full Global BP)", "1.02B Hybrid RA\n(0 Global BP)"]
v_vals   = [res_e2e["peak_vram_mb"], res_ra["peak_vram_mb"]]
bars = axes[1].bar(v_labels, v_vals, color=["#546e7a", "#00c896"], edgecolor="white")
for b, v in zip(bars, v_vals):
    axes[1].text(b.get_x() + b.get_width()/2, v + 300, f"{v/1000:.2f} GB", ha="center", fontsize=9.5, fontweight="bold")
axes[1].set_title("1.02B Absolute Peak VRAM (A100-40GB)")
axes[1].set_ylabel("Peak Allocated VRAM (MB)")
axes[1].set_ylim(0, max(v_vals) * 1.18)
axes[1].grid(axis="y", alpha=0.25)

# Panel 3: FineWeb-Edu Test PPL
p_labels = ["Teacher\nVibeThinker-1.5B", "1.02B E2E\n(10.5M toks)", "1.02B Shuffled\n(2.1M ctrl)", "1.02B RA\n(0 GBP, 10.5M)"]
p_vals   = [teacher_ppl, res_e2e["ppl"] if not res_e2e.get("oom") else 0.0, res_shuf["ppl"], res_ra["ppl"]]
p_cols   = ["#3498db", "#546e7a", "#e74c3c", "#00c896"]
bars2 = axes[2].bar(p_labels, p_vals, color=p_cols, edgecolor="white")
for b, v in zip(bars2, p_vals):
    lbl = "OOM" if v == 0.0 else f"{v:.1f}"
    axes[2].text(b.get_x() + b.get_width()/2, max(v, 10) * 1.04, lbl, ha="center", fontsize=8.5, fontweight="bold")
axes[2].set_title("FineWeb-Edu Held-Out Test PPL (Lower is Better)")
axes[2].set_ylabel("Perplexity")
axes[2].set_yscale("log")
axes[2].grid(axis="y", alpha=0.25)

plt.tight_layout()
plot_path = OUT_DIR / "ra26_report.png"
plt.savefig(plot_path, dpi=140, bbox_inches="tight")
plt.close()

summary = {
    "teacher": {"repo": TEACHER_REPO, "ppl": round(teacher_ppl, 2), "acc": round(teacher_acc, 2)},
    "student_params": {"total": n_total_p, "deep_body": n_body_p, "vocab": n_vocab_p},
    "reload_diff": reload_diff,
    "ra26_1b_hybrid_ra": res_ra,
    "ra26_1b_shuffled": res_shuf,
    "e2e_1b_matched": res_e2e,
}
with open(OUT_DIR / "ra26_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

zip_path = OUT_DIR / "RA26-results.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in [OUT_DIR / "ra26_summary.json", plot_path]:
        zf.write(p, arcname=p.name)

log(f"Saved report + summary ZIP to {zip_path} (1B weights saved at {ckpt_path})")
display(IPyImage(filename=str(plot_path)))