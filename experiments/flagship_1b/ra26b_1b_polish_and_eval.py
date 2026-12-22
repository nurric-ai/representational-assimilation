# ==============================================================================
# RA-26b: Seam-Weld Polish & Release Eval for Your 1.024B Hybrid Student
#         Loads RA26_1B_run/ra26_1b_student_teacher_free.pt (0 teachers needed!)
#
# What this does on A100-40GB (~12-18 min default for +10.5M fresh tokens):
#   1. Loads your RA-26 1.024B teacher-free checkpoint (starts at ~155.93 PPL!).
#   2. Streams FRESH non-overlapping FineWeb-Edu tokens (skips RA-26's 20,864 seqs
#      so zero train/test overlap!) and evaluates on the EXACT SAME test slice.
#   3. Runs Gradient-Checkpointed BF16 Seam-Weld Polish (linear warmup + cosine
#      decay, exact Token-Sliced / Liger CE, fused AdamW) -> fits comfortably
#      under ~18-20 GB VRAM on A100-40GB (and works on L4-24GB too!).
#   4. Auto-saves resumable release checkpoint every 160 steps.
#   5. Runs final held-out PPL + 5 nucleus-sampled generations + reload check.
# ==============================================================================
import os, gc, math, time, json, zipfile
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt
import matplotlib.pyplot as plt
from pathlib import Path
from IPython.display import display, Image as IPyImage

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from transformers import AutoTokenizer
from datasets import load_dataset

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
# 1. Config (Bump N_POLISH_STEPS to 1280 or 3200 for 21M / 52M fresh tokens!)
# ------------------------------------------------------------------------------
SEED = 2650
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP_DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

BASE_DIR  = Path("/kaggle/working/RA26_1B_run") if Path("/kaggle/working").exists() else Path("./RA26_1B_run")
OUT_DIR   = BASE_DIR / "polished_release"
OUT_DIR.mkdir(parents=True, exist_ok=True)
IN_CKPT   = BASE_DIR / "ra26_1b_student_teacher_free.pt"
assert IN_CKPT.exists(), f"Missing RA-26 checkpoint at {IN_CKPT}! Check path."

TOKENIZER_REPO   = "WeiboAI/VibeThinker-1.5B"
DATASET_REPO     = "HuggingFaceFW/fineweb-edu"
DATASET_CONFIG   = "sample-10BT"

SEQ_LEN          = 512
RA26_USED_SEQS   = 20480 + 128 + 256  # Exact RA-26 slice (20,480 train + 128 val + 256 test)
N_TEST_SEQS      = 256                # Exact same held-out test slice as RA-26!

# Polish budget: 640 steps x BS=32 x 512 = 10,485,760 FRESH tokens (~12-18 min on A100-40GB)
# Change N_POLISH_STEPS = 1280 for +21M tokens (~25-35 min) or 2560 for +42M tokens!
BATCH_SIZE       = 32
MICRO_BS         = 8                  # 4 grad-accum microbatches -> fits easily in ~18 GB VRAM
N_POLISH_STEPS   = 640                # 10.49M fresh tokens
WARMUP_STEPS     = 60
LR_POLISH_MAX    = 2.5e-4             # Gentle seam-weld LR (preserves assimilated core!)
SLICE_TOKENS     = 256

# Exact RA-26 1.024B Hybrid Geometry
VOCAB_SIZE       = 151936
D_MODEL          = 1536
D_EMB_BOTTLENECK = 768
FFN_HIDDEN       = 4096
N_Q_HEADS        = 12
N_KV_HEADS       = 4
BLOCKS_PER_STAGE = 4
N_TOTAL_LAYERS   = 24

log(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | AMP={AMP_DTYPE} | Liger={USE_LIGER}")

# ------------------------------------------------------------------------------
# 2. Exact RA-26 1.024B Model Definition (with Gradient Checkpointing support!)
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

liger_ce_fn = LigerFusedLinearCrossEntropyLoss() if USE_LIGER else None

def fused_or_sliced_ce_backward(h_bot, targets, lm_head, slice_tokens=SLICE_TOKENS, loss_scale=1.0):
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

# ------------------------------------------------------------------------------
# 3. Stream Exact RA-26 Test Set + Fresh Non-Overlapping Polish Tokens
# ------------------------------------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_REPO)
N_POLISH_SEQS = N_POLISH_STEPS * BATCH_SIZE
TOTAL_NEEDED  = RA26_USED_SEQS + N_POLISH_SEQS
log(f"Streaming FineWeb-Edu: grabbing exact RA-26 test set + {N_POLISH_SEQS * SEQ_LEN:,} FRESH polish tokens...")

t_ds = time.time()
stream_ds = load_dataset(DATASET_REPO, name=DATASET_CONFIG, split="train", streaming=True)
buf_ids = []
target_tok = TOTAL_NEEDED * (SEQ_LEN + 1)
for ex in stream_ds:
    txt = ex.get("text", "").strip()
    if len(txt) < 120:
        continue
    buf_ids.extend(tokenizer.encode(txt, add_special_tokens=False))
    buf_ids.append(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)
    if len(buf_ids) >= target_tok:
        break

all_seqs = torch.tensor(buf_ids[:target_tok], dtype=torch.int32).reshape(TOTAL_NEEDED, SEQ_LEN + 1)
del buf_ids, stream_ds
gc.collect()

# Exact same held-out test slice as RA-26 (indices 20608..20864)
test_start = RA26_USED_SEQS - N_TEST_SEQS
te_x = all_seqs[test_start:RA26_USED_SEQS, :-1].contiguous()
te_y = all_seqs[test_start:RA26_USED_SEQS, 1:].contiguous()

# Strictly fresh polish tokens (starting right after RA26_USED_SEQS!)
pol_x = all_seqs[RA26_USED_SEQS:, :-1].contiguous()
pol_y = all_seqs[RA26_USED_SEQS:, 1:].contiguous()
del all_seqs
gc.collect()
log(f"Ready in {time.time() - t_ds:.1f}s | test={tuple(te_x.shape)} | fresh polish={tuple(pol_x.shape)} ({pol_x.numel():,} toks)")

@torch.no_grad()
def eval_ppl_acc(model, x_cpu, y_cpu, bs=8, slice_tokens=256):
    model.eval()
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
def sample_generate(model, prompt, max_new=64, temp=0.7, top_p=0.9, rep_pen=1.12):
    model.eval()
    ids = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)], dtype=torch.long, device=DEVICE)
    for _ in range(max_new):
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
            logits = model(ids[:, -SEQ_LEN:])[:, -1, :].float()
        # Mild repetition penalty
        for tok_id in set(ids[0, -64:].tolist()):
            if logits[0, tok_id] > 0:
                logits[0, tok_id] /= rep_pen
            else:
                logits[0, tok_id] *= rep_pen
        logits = logits / max(temp, 1e-4)
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        mask = cumprobs > top_p
        mask[..., 1:] = mask[..., :-1].clone()
        mask[..., 0] = False
        sorted_logits[mask] = -float("inf")
        probs = F.softmax(sorted_logits, dim=-1)
        nxt = sorted_idx.gather(-1, torch.multinomial(probs, num_samples=1))
        ids = torch.cat([ids, nxt], dim=1)
        if tokenizer.eos_token_id is not None and int(nxt.item()) == tokenizer.eos_token_id:
            break
    return tokenizer.decode(ids[0].tolist(), skip_special_tokens=True)

# ------------------------------------------------------------------------------
# 4. Load RA-26 1.024B Checkpoint & Verify Pre-Polish PPL
# ------------------------------------------------------------------------------
model = Hybrid1BStudentLM().to(DEVICE)
model.load_state_dict(torch.load(IN_CKPT, map_location=DEVICE))
model.use_grad_ckpt = True

pre_ppl, pre_acc = eval_ppl_acc(model, te_x, te_y)
log(f"Loaded RA-26 1.024B checkpoint! Pre-Polish Test PPL = {pre_ppl:.2f} | Acc = {pre_acc:.2f}%")

# ------------------------------------------------------------------------------
# 5. Gradient-Checkpointed Seam-Weld Polish (Warmup + Cosine Decay, Fused AdamW)
# ------------------------------------------------------------------------------
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

try:
    opt = torch.optim.AdamW(model.parameters(), lr=LR_POLISH_MAX, weight_decay=1e-2, fused=(DEVICE.type == "cuda"))
except TypeError:
    opt = torch.optim.AdamW(model.parameters(), lr=LR_POLISH_MAX, weight_decay=1e-2)

n_micro = BATCH_SIZE // MICRO_BS
curve_toks = [0.0]
curve_ppls = [pre_ppl]
curve_accs = [pre_acc]

t_pol = time.time()
model.train()
for step in range(1, N_POLISH_STEPS + 1):
    if step <= WARMUP_STEPS:
        lr = LR_POLISH_MAX * (step / WARMUP_STEPS)
    else:
        prog = (step - WARMUP_STEPS) / max(N_POLISH_STEPS - WARMUP_STEPS, 1)
        lr = LR_POLISH_MAX * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
    for pg in opt.param_groups:
        pg["lr"] = lr

    s0 = (step - 1) * BATCH_SIZE
    opt.zero_grad(set_to_none=True)
    for c in range(n_micro):
        a, b = s0 + c * MICRO_BS, s0 + (c + 1) * MICRO_BS
        xb = pol_x[a:b].to(DEVICE, dtype=torch.long)
        yb = pol_y[a:b].to(DEVICE, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
            h_bot = model.forward_hidden(xb)
        fused_or_sliced_ce_backward(h_bot, yb, model.lm_head, slice_tokens=SLICE_TOKENS, loss_scale=1.0 / n_micro)

    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

    if step % 160 == 0 or step == N_POLISH_STEPS:
        p_now, a_now = eval_ppl_acc(model, te_x, te_y)
        model.train()
        toks_m = (step * BATCH_SIZE * SEQ_LEN) / 1e6
        curve_toks.append(round(toks_m, 2))
        curve_ppls.append(round(p_now, 2))
        curve_accs.append(round(a_now, 2))
        pk = torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0
        log(f"  [Polish] Step {step:4d}/{N_POLISH_STEPS} (+{toks_m:5.2f}M toks) | Test PPL={p_now:6.2f} | Acc={a_now:.2f}% | Peak VRAM={pk:7.1f} MB | lr={lr:.2e}")
        torch.save(model.state_dict(), OUT_DIR / "ra26b_1b_polished_release.pt")

polish_s = time.time() - t_pol
peak_vram_mb = torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0
del opt
gc.collect()
torch.cuda.empty_cache()

post_ppl, post_acc = eval_ppl_acc(model, te_x, te_y)

# Verify clean disk reload of final release checkpoint
release_ckpt = OUT_DIR / "ra26b_1b_polished_release.pt"
probe_inp = te_x[:2].to(DEVICE, dtype=torch.long)
model.eval()
with torch.no_grad(), torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
    out_orig = model(probe_inp).float().cpu()
reloaded = Hybrid1BStudentLM().to(DEVICE).eval()
reloaded.load_state_dict(torch.load(release_ckpt, map_location=DEVICE))
with torch.no_grad(), torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
    out_reld = reloaded(probe_inp).float().cpu()
reload_diff = float((out_orig - out_reld).abs().max().item())
assert reload_diff < 1e-4, f"Reload mismatch: {reload_diff}"
del reloaded

# ------------------------------------------------------------------------------
# 6. Qualitative Showcase (Nucleus Sampling, T=0.7, top_p=0.9, rep_pen=1.12)
# ------------------------------------------------------------------------------
prompts = [
    "In mathematics, a prime number is defined as",
    "The solar system consists of the Sun and",
    "Machine learning algorithms learn patterns from data by",
    "In Python, a dictionary is a data structure that",
    "Photosynthesis is the biological process by which plants",
]
samples = {}
for pr in prompts:
    samples[pr] = sample_generate(model, pr, max_new=64, temp=0.7, top_p=0.9, rep_pen=1.12)

print("\n" + "=" * 106)
print("RA-26b REPORT: 1.024B HYBRID STUDENT SEAM-WELD POLISH & RELEASE EVALUATION")
print("=" * 106)
print(f"Checkpoint: {release_ckpt} | Reload diff: {reload_diff:.2e}")
print(f"Pre-Polish  (RA-26 0-Global-BP, 10.5M toks): Test PPL = {pre_ppl:6.2f} | Acc = {pre_acc:.2f}%")
print(f"Post-Polish (+{N_POLISH_SEQS*SEQ_LEN/1e6:.2f}M fresh toks, {polish_s:.1f}s): Test PPL = {post_ppl:6.2f} | Acc = {post_acc:.2f}% | Peak VRAM = {peak_vram_mb:.1f} MB")
print(f"Total PPL Gain from Polish: {post_ppl - pre_ppl:+.2f} PPL | Total Acc Gain: {post_acc - pre_acc:+.2f}%")
print("-" * 106)
print("Qualitative Nucleus-Sampled Generations (T=0.7, top_p=0.9):")
for pr, out in samples.items():
    print(f"\n  PROMPT: {pr}\n  OUTPUT: {out}")
print("=" * 106)

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
fig.suptitle("RA-26b: 1.024B Hybrid Student Seam-Weld Polish Trajectory", fontsize=13, fontweight="bold")
axes[0].plot(curve_toks, curve_ppls, "o-", color="#00c896", lw=2.4)
axes[0].axhline(248.96, color="#546e7a", ls="--", lw=1.5, label="RA-26 1B E2E @ 10.5M (249.0)")
axes[0].axhline(pre_ppl, color="#f39c12", ls=":", lw=1.5, label=f"RA-26 0-GBP Start ({pre_ppl:.1f})")
axes[0].set_title("FineWeb-Edu Held-Out Test PPL")
axes[0].set_xlabel("Additional Fresh Polish Tokens (Millions)")
axes[0].set_ylabel("Perplexity (Lower is Better)")
axes[0].legend(fontsize=8.5)
axes[0].grid(alpha=0.25)

axes[1].plot(curve_toks, curve_accs, "s-", color="#3498db", lw=2.4)
axes[1].axhline(18.83, color="#546e7a", ls="--", lw=1.5, label="RA-26 1B E2E @ 10.5M (18.83%)")
axes[1].set_title("FineWeb-Edu Held-Out Next-Token Accuracy")
axes[1].set_xlabel("Additional Fresh Polish Tokens (Millions)")
axes[1].set_ylabel("Accuracy (%)")
axes[1].legend(fontsize=8.5)
axes[1].grid(alpha=0.25)

plt.tight_layout()
plot_path = OUT_DIR / "ra26b_report.png"
plt.savefig(plot_path, dpi=140, bbox_inches="tight")
plt.close()

summary = {
    "pre_polish": {"ppl": round(pre_ppl, 2), "acc": round(pre_acc, 2)},
    "post_polish": {"ppl": round(post_ppl, 2), "acc": round(post_acc, 2), "time_s": round(polish_s, 1),
                    "peak_vram_mb": round(peak_vram_mb, 1), "fresh_tokens": N_POLISH_SEQS * SEQ_LEN},
    "reload_diff": reload_diff,
    "curve": {"tokens_m": curve_toks, "ppl": curve_ppls, "acc": curve_accs},
    "samples": samples,
}
with open(OUT_DIR / "ra26b_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

zip_path = OUT_DIR / "RA26b-results.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in [OUT_DIR / "ra26b_summary.json", plot_path]:
        zf.write(p, arcname=p.name)

log(f"Saved release summary ZIP to {zip_path} | Polished 1.024B weights at {release_ckpt}")
display(IPyImage(filename=str(plot_path)))
