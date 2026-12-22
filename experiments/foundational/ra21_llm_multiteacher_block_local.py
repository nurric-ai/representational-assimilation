# ==============================================================================
# RA-21: LLM Multi-Teacher Knowledge-Space Triangulation + Zero-Global-Backprop
#        Block-Local Assimilation into a Non-Transformer Student (0 Attention)
#
# Teachers (3 distinct pretrained Transformers, SAME 50,257 GPT-2 BPE tokenizer):
#   1. openai-community/gpt2         (124M, OpenAI WebText, standard causal attn)
#   2. EleutherAI/gpt-neo-125m       (125M, EleutherAI The Pile, local+global attn)
#   3. openai-community/gpt2-medium  (355M, OpenAI WebText, 24-layer deep stack)
#
# Student (genuinely different architecture):
#   TinyGatedRecurrentLM (4-layer Causal Conv1d + Gated GRU + SwiGLU MLP)
#   - ZERO self-attention layers
#   - ZERO copied teacher weights (not even embeddings!)
#   - 100% teacher-free at inference (all teachers deleted before student training!)
#
# Tests:
#   Part 1: Do OpenAI GPT-2 & EleutherAI GPT-Neo share the same rotated Knowledge
#           Space? (Generalized Orthogonal Procrustes, 0 backprop)
#   Part 2: Can Block-Local RA (0 global backprop, O(1) depth VRAM) assimilate
#           the 3-teacher consensus into a blank Recurrent LM and beat from-scratch
#           E2E backprop + shuffled controls on WikiText-2 Perplexity & generation?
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
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers", "datasets", "accelerate"])
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from datasets import load_dataset

t0_global = time.time()
def log(msg):
    print(f"[{time.time() - t0_global:6.1f}s] {msg}", flush=True)

# ------------------------------------------------------------------------------
# 1. Config & Environment
# ------------------------------------------------------------------------------
SEED = 2100
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/kaggle/working/RA21_run") if Path("/kaggle/working").exists() else Path("./RA21_run")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TEACHER_SPECS = [
    ("GPT2-124M",   "openai-community/gpt2"),
    ("GPTNeo-125M", "EleutherAI/gpt-neo-125m"),
    ("GPT2-Med",    "openai-community/gpt2-medium"),
]

SEQ_LEN           = 128
N_TRAIN_SEQS      = 4096   # 524,288 training tokens (~3 epochs, prevents overfitting)
N_VAL_SEQS        = 128    # 16,384 val tokens (for Procrustes alignment check)
N_TEST_SEQS       = 128    # 16,384 held-out test tokens (final PPL eval)
N_LAYERS          = 4      # 4 aligned depth checkpoints (25%, 50%, 75%, 100%)
D_MODEL           = 192    # canonical Knowledge Space & student hidden width
TOP_K_LOGITS      = 32     # sparse top-K consensus soft targets (tiny RAM)
BATCH_SIZE        = 32
LOCAL_BLOCK_STEPS = 200    # per block (0 global backprop)
LOCAL_HEAD_STEPS  = 250    # LM head only (0 recurrent-stack backprop)
E2E_STEPS         = 400    # full end-to-end backprop baseline (~3.1 epochs)
POLISH_STEPS      = 100    # light E2E polish (1/4th of E2E budget)
LR_LOCAL          = 3e-3
LR_E2E            = 2e-3
LR_POLISH         = 1e-3

log(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | PyTorch {torch.__version__}")

# ------------------------------------------------------------------------------
# 2. Load Shared Tokenizer & WikiText-2 Token Streams
# ------------------------------------------------------------------------------
log("Loading shared GPT-2 BPE tokenizer & verifying exact match across all 3 LLMs...")
tokenizer = AutoTokenizer.from_pretrained(TEACHER_SPECS[0][1])
VOCAB_SIZE = tokenizer.vocab_size
probe_text = "The meaning of cloth in human history never changes across languages."
ref_ids = tokenizer.encode(probe_text)
for short_name, repo in TEACHER_SPECS[1:]:
    tk_other = AutoTokenizer.from_pretrained(repo)
    assert tk_other.vocab_size == VOCAB_SIZE, f"Vocab mismatch on {short_name}"
    assert tk_other.encode(probe_text) == ref_ids, f"Tokenization mismatch on {short_name}"
log(f"Verified exact tokenizer match (vocab={VOCAB_SIZE}) across all 3 LLMs.")

log("Loading WikiText-2-raw-v1 via Hugging Face...")
ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")

def pack_split(texts, n_seqs, seq_len):
    ids = []
    target_tokens = n_seqs * (seq_len + 1)
    for line in texts:
        line = line.strip()
        if not line:
            continue
        ids.extend(tokenizer.encode(line + "\n"))
        if len(ids) >= target_tokens:
            break
    arr = torch.tensor(ids[:target_tokens], dtype=torch.long).reshape(n_seqs, seq_len + 1)
    return arr[:, :-1].contiguous(), arr[:, 1:].contiguous()

tr_x, tr_y = pack_split(ds["train"]["text"],      N_TRAIN_SEQS, SEQ_LEN)
va_x, va_y = pack_split(ds["validation"]["text"], N_VAL_SEQS,   SEQ_LEN)
te_x, te_y = pack_split(ds["test"]["text"],       N_TEST_SEQS,  SEQ_LEN)
del ds
gc.collect()
log(f"Packed WikiText-2: train={tuple(tr_x.shape)}, val={tuple(va_x.shape)}, test={tuple(te_x.shape)}")

# ------------------------------------------------------------------------------
# 3. Sequential Teacher Extraction (1 Teacher on GPU at a Time -> Low VRAM!)
# ------------------------------------------------------------------------------
def fit_unwhitened_pca_and_project(X_tr, X_va, k=D_MODEL):
    # X_tr: (N_tr, S, C) fp16/fp32 CPU -> returns (N_tr, S, k) fp16, (N_va, S, k) fp16
    C = X_tr.shape[-1]
    sub = X_tr.reshape(-1, C)[::8].to(DEVICE, dtype=torch.float64)
    mu = sub.mean(dim=0, keepdim=True)
    Xc = sub - mu
    cov = (Xc.T @ Xc) / max(len(Xc) - 1, 1)
    _, evecs = torch.linalg.eigh(cov)
    proj = evecs[:, -k:].flip(1).float()
    mu_f = mu.float()

    def apply(T):
        outs = []
        for i in range(0, len(T), 64):
            xb = T[i:i+64].to(DEVICE, dtype=torch.float32)
            z = (xb - mu_f) @ proj
            # Per-token LayerNorm removes GPT-2 massive-activation outliers while keeping directional semantics
            z = F.layer_norm(z, (k,))
            outs.append(z.cpu())
        return torch.cat(outs, 0)

    Z_tr = apply(X_tr)
    Z_va = apply(X_va)
    return Z_tr.half(), Z_va.half()

@torch.no_grad()
def extract_llm_teacher(short_name, repo):
    log(f"Loading teacher {short_name} ({repo})...")
    mdl = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.float16).to(DEVICE).eval()
    n_params = sum(p.numel() for p in mdl.parameters())
    n_blocks = mdl.config.num_hidden_layers
    # 4 depth-aligned checkpoints: 25%, 50%, 75%, 100% of transformer stack
    layer_idxs = [
        max(1, round(n_blocks * 0.25)),
        max(2, round(n_blocks * 0.50)),
        max(3, round(n_blocks * 0.75)),
        n_blocks,
    ]

    def run_hidden(x_all, collect_topk=False):
        buf = [[] for _ in range(N_LAYERS)]
        topk_idx_list, topk_prob_list = [], []
        for i in range(0, len(x_all), 32):
            xb = x_all[i:i+32].to(DEVICE)
            out = mdl(xb, output_hidden_states=True)
            hs = out.hidden_states  # tuple of (n_blocks + 1) tensors
            for l_i, h_idx in enumerate(layer_idxs):
                buf[l_i].append(hs[h_idx].half().cpu())
            if collect_topk:
                probs = F.softmax(out.logits.float(), dim=-1)
                tp, ti = torch.topk(probs, k=TOP_K_LOGITS, dim=-1)
                topk_prob_list.append(tp.half().cpu())
                topk_idx_list.append(ti.to(torch.int32).cpu())
        h_out = [torch.cat(b, 0) for b in buf]
        if collect_topk:
            return h_out, torch.cat(topk_idx_list, 0), torch.cat(topk_prob_list, 0)
        return h_out

    # Test PPL for reference
    nll_sum, tok_cnt = 0.0, 0
    for i in range(0, len(te_x), 32):
        xb = te_x[i:i+32].to(DEVICE)
        yb = te_y[i:i+32].to(DEVICE)
        logits = mdl(xb).logits.float()
        nll_sum += F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), yb.reshape(-1), reduction="sum").item()
        tok_cnt += yb.numel()
    ppl = math.exp(nll_sum / tok_cnt)

    # Also grab teacher sample continuation for prompt 0 (for side-by-side comparison)
    sample_prompts = [
        "The meaning of cloth in human history",
        "In the middle of the night, the",
        "Modern science has shown that",
    ]
    sample_gens = []
    if short_name == "GPT2-Med":
        for pr in sample_prompts:
            inp = tokenizer.encode(pr, return_tensors="pt").to(DEVICE)
            gen_ids = mdl.generate(inp, max_new_tokens=28, do_sample=False, pad_token_id=tokenizer.eos_token_id)
            sample_gens.append(tokenizer.decode(gen_ids[0], skip_special_tokens=True))

    tr_raw, tr_topk_idx, tr_topk_prob = run_hidden(tr_x, collect_topk=True)
    va_raw = run_hidden(va_x, collect_topk=False)

    # Immediately project to D_MODEL=192 unwhitened PCA & free raw teacher states
    tr_pca, va_pca = [], []
    for l in range(N_LAYERS):
        zt, zv = fit_unwhitened_pca_and_project(tr_raw[l], va_raw[l], k=D_MODEL)
        tr_pca.append(zt); va_pca.append(zv)

    del mdl, tr_raw, va_raw
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    log(f"  {short_name:<12} ({n_params:>11,} params) | WikiText-2 Test PPL = {ppl:6.2f} | layers={layer_idxs} | unloaded from VRAM")
    return {
        "name": short_name, "params": n_params, "ppl": ppl,
        "tr_pca": tr_pca, "va_pca": va_pca,
        "tr_topk_idx": tr_topk_idx, "tr_topk_prob": tr_topk_prob,
        "sample_gens": sample_gens,
    }

teachers = [extract_llm_teacher(sn, repo) for sn, repo in TEACHER_SPECS]
teacher_samples = teachers[-1]["sample_gens"]

# ------------------------------------------------------------------------------
# 4. Generalized Orthogonal Procrustes Across 3 LLMs (0 Backprop!)
# ------------------------------------------------------------------------------
def orthogonal_procrustes(A, B):
    M = A.double().T @ B.double()
    U, _, Vt = torch.linalg.svd(M, full_matrices=False)
    return (U @ Vt).float()

def align_layer_procrustes(tr_list, va_list, n_iters=5):
    M = len(tr_list)
    # Subsample tokens for fast exact SVD (every 4th token -> 32k tokens)
    sub_tr = [t.reshape(-1, D_MODEL)[::4].to(DEVICE, dtype=torch.float32) for t in tr_list]
    va_fl  = [v.reshape(-1, D_MODEL).to(DEVICE, dtype=torch.float32) for v in va_list]

    def pairwise_cos(mats):
        mat = np.zeros((M, M))
        for i in range(M):
            for j in range(M):
                mat[i, j] = F.cosine_similarity(mats[i], mats[j], dim=-1).mean().item()
        return mat

    sim_before = pairwise_cos(va_fl)

    consensus = sub_tr[0].clone()
    Qs = [torch.eye(D_MODEL, device=DEVICE) for _ in range(M)]
    for _ in range(n_iters):
        acc = torch.zeros_like(consensus)
        for m in range(M):
            Q = orthogonal_procrustes(sub_tr[m], consensus)
            Qs[m] = Q
            acc += sub_tr[m] @ Q
        consensus = acc / M
        consensus = consensus / consensus.pow(2).mean().sqrt().clamp(min=1e-5)

    sim_after = pairwise_cos([va_fl[m] @ Qs[m] for m in range(M)])

    # Build full consensus tensors on CPU (fp16)
    def make_cons(full_list):
        N, S, D = full_list[0].shape
        out = torch.zeros(N, S, D, dtype=torch.float32)
        for i in range(0, N, 64):
            acc = torch.zeros(min(64, N - i), S, D, device=DEVICE, dtype=torch.float32)
            for m in range(M):
                xb = full_list[m][i:i+64].to(DEVICE, dtype=torch.float32)
                acc += xb @ Qs[m]
            out[i:i+64] = (acc / M).cpu()
        return out

    cons_tr = make_cons(tr_list)
    rms = cons_tr.pow(2).mean().sqrt().clamp(min=1e-5)
    cons_va = make_cons(va_list)
    return (cons_tr / rms).half(), (cons_va / rms).half(), sim_before, sim_after

log("Aligning all 3 LLMs into ONE Canonical Knowledge Space via Generalized Procrustes (0 backprop)...")
cons_tr_layers, cons_va_layers = [], []
sim_before_layers, sim_after_layers = [], []
off_diag = ~np.eye(len(teachers), dtype=bool)

for l in range(N_LAYERS):
    ct, cv, sb, sa = align_layer_procrustes(
        [t["tr_pca"][l] for t in teachers],
        [t["va_pca"][l] for t in teachers],
    )
    cons_tr_layers.append(ct)
    cons_va_layers.append(cv)
    sim_before_layers.append(sb)
    sim_after_layers.append(sa)
    log(f"  Depth {l+1}/{N_LAYERS} cross-LLM cosine (val): BEFORE = {sb[off_diag].mean():.3f} -> AFTER Procrustes = {sa[off_diag].mean():.3f}")

# Keep strongest teacher's top-32 soft targets (or average sparse union; using GPT2-Med + GPTNeo + GPT2)
# For simplicity & speed in fp16, we use GPT2-Med's top-32 probs blended with ground-truth CE
topk_idx_tr  = teachers[-1]["tr_topk_idx"]
topk_prob_tr = teachers[-1]["tr_topk_prob"]

# Free per-teacher arrays completely -> ONLY canonical consensus remains!
for t in teachers:
    t.pop("tr_pca", None); t.pop("va_pca", None)
    t.pop("tr_topk_idx", None); t.pop("tr_topk_prob", None)
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# ------------------------------------------------------------------------------
# 5. Fresh Non-Transformer Student: TinyGatedRecurrentLM (0 Attention, 0 Copied Weights)
# ------------------------------------------------------------------------------
class RecurrentBlock(nn.Module):
    """Causal Depthwise Conv1d + Gated GRU + SwiGLU MLP (ZERO self-attention)."""
    def __init__(self, dim=D_MODEL):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.conv  = nn.Conv1d(dim, dim, kernel_size=4, groups=dim)
        self.gru   = nn.GRU(dim, dim, batch_first=True)
        self.gate  = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * 2.5)
        self.w_gate = nn.Linear(dim, hidden, bias=False)
        self.w_up   = nn.Linear(dim, hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        # Strictly causal depthwise conv (left pad 3)
        h = self.norm1(x)
        hc = F.pad(h.transpose(1, 2), (3, 0))
        hc = F.silu(self.conv(hc)).transpose(1, 2)
        g_out, _ = self.gru(hc)
        x = x + torch.sigmoid(self.gate(h)) * g_out

        # SwiGLU MLP
        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x

class TinyGatedRecurrentLM(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, dim=D_MODEL, n_layers=N_LAYERS):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.blocks  = nn.ModuleList([RecurrentBlock(dim) for _ in range(n_layers)])
        self.norm_f  = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, idx):
        h = self.tok_emb(idx)
        for blk in self.blocks:
            h = blk(h)
        return self.lm_head(self.norm_f(h))

@torch.no_grad()
def eval_lm_ppl_and_acc(model, x_all, y_all):
    model.eval()
    nll, correct, total = 0.0, 0, 0
    for i in range(0, len(x_all), 32):
        xb = x_all[i:i+32].to(DEVICE)
        yb = y_all[i:i+32].to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            logits = model(xb).float()
        nll += F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), yb.reshape(-1), reduction="sum").item()
        correct += (logits.argmax(dim=-1) == yb).sum().item()
        total += yb.numel()
    return math.exp(nll / total), (correct / total) * 100.0

@torch.no_grad()
def eval_block_r2(model, l_idx, shuffled=False):
    model.eval()
    sse, sy, sy2, nel = 0.0, 0.0, 0.0, 0
    for i in range(0, len(va_x), 32):
        xb = va_x[i:i+32].to(DEVICE)
        yb = cons_va_layers[l_idx][i:i+32].to(DEVICE, dtype=torch.float32)
        if shuffled:
            yb = yb.roll(shifts=1, dims=0)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            h = model.tok_emb(xb)
            for j in range(l_idx + 1):
                h = model.blocks[j](h)
            pred = h.float()
        sse += (yb - pred).pow(2).sum().item()
        sy  += yb.sum().item()
        sy2 += yb.pow(2).sum().item()
        nel += yb.numel()
    return 1.0 - sse / max(sy2 - (sy ** 2) / nel, 1e-12)

def sparse_kl_plus_ce(logits, y_true, tk_idx, tk_prob, alpha_kl=0.5):
    ce = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), y_true.reshape(-1))
    log_p = F.log_softmax(logits.float(), dim=-1)
    gathered = torch.gather(log_p, dim=-1, index=tk_idx.long())
    kl = -(tk_prob.float() * gathered).sum(dim=-1).mean()
    return (1.0 - alpha_kl) * ce + alpha_kl * kl

# ------------------------------------------------------------------------------
# 6. Block-Local RA Trainer (ZERO Global Backprop, O(1) Depth VRAM, 0 Teachers in VRAM!)
# ------------------------------------------------------------------------------
def train_block_local_llm(base_model, shuffle_targets=False, label="local_ra"):
    model = copy.deepcopy(base_model).to(DEVICE)
    for p in model.parameters():
        p.requires_grad_(False)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0

    t_s = time.time()
    rng = torch.Generator().manual_seed(SEED + (999 if shuffle_targets else 777))
    block_r2s = []

    for l in range(N_LAYERS):
        model.train()
        active = list(model.blocks[l].parameters())
        if l == 0:
            active += list(model.tok_emb.parameters())
        for p in active:
            p.requires_grad_(True)

        opt = torch.optim.AdamW(active, lr=LR_LOCAL, weight_decay=1e-2)
        scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

        for step in range(1, LOCAL_BLOCK_STEPS + 1):
            lr = LR_LOCAL * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / LOCAL_BLOCK_STEPS)))
            for pg in opt.param_groups:
                pg["lr"] = lr

            idx = torch.randint(0, N_TRAIN_SEQS, (BATCH_SIZE,), generator=rng)
            xb = tr_x[idx].to(DEVICE)
            target = cons_tr_layers[l][idx].to(DEVICE, dtype=torch.float32)
            if shuffle_targets:
                target = target[torch.randperm(BATCH_SIZE, device=DEVICE)]

            if l > 0:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                    h_in = model.tok_emb(xb)
                    for prev in range(l):
                        h_in = model.blocks[prev](h_in)
                h_in = h_in.detach()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                if l == 0:
                    h_in = model.tok_emb(xb)
                h_out = model.blocks[l](h_in)
                loss = F.mse_loss(h_out.float(), target)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(active, 1.0)
            scaler.step(opt)
            scaler.update()

        for p in active:
            p.requires_grad_(False)
        del opt, scaler

        r2 = eval_block_r2(model, l, shuffled=shuffle_targets)
        block_r2s.append(round(r2, 3))
        log(f"  [{label}] Block {l}/{N_LAYERS-1} done ({LOCAL_BLOCK_STEPS} local steps, 0 global BP) | val R2 = {r2:.3f}")

    # Final stage: train ONLY norm_f + lm_head (0 gradient into recurrent blocks!)
    model.train()
    head_params = list(model.norm_f.parameters()) + list(model.lm_head.parameters())
    for p in head_params:
        p.requires_grad_(True)
    opt_h = torch.optim.AdamW(head_params, lr=LR_LOCAL, weight_decay=1e-2)
    scaler_h = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    for step in range(1, LOCAL_HEAD_STEPS + 1):
        lr = LR_LOCAL * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / LOCAL_HEAD_STEPS)))
        for pg in opt_h.param_groups:
            pg["lr"] = lr

        idx = torch.randint(0, N_TRAIN_SEQS, (BATCH_SIZE,), generator=rng)
        xb = tr_x[idx].to(DEVICE)
        yb = tr_y[idx].to(DEVICE)
        tki = topk_idx_tr[idx].to(DEVICE)
        tkp = topk_prob_tr[idx].to(DEVICE)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            h = model.tok_emb(xb)
            for blk in model.blocks:
                h = blk(h)
        h = h.detach()

        opt_h.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            logits = model.lm_head(model.norm_f(h))
            loss = sparse_kl_plus_ce(logits, yb, tki, tkp, alpha_kl=0.5)
        scaler_h.scale(loss).backward()
        scaler_h.unscale_(opt_h)
        torch.nn.utils.clip_grad_norm_(head_params, 1.0)
        scaler_h.step(opt_h)
        scaler_h.update()

    for p in head_params:
        p.requires_grad_(False)
    del opt_h, scaler_h

    peak_mb = ((torch.cuda.max_memory_allocated() - base_mem) / 1e6) if torch.cuda.is_available() else 0.0
    elapsed = time.time() - t_s
    ppl, acc = eval_lm_ppl_and_acc(model, te_x, te_y)
    log(f"  [{label}] Done in {elapsed:.1f}s | Test PPL={ppl:.2f} | Next-Tok Acc={acc:.2f}% | Pure Student VRAM Δ={peak_mb:.1f} MB")
    return model, block_r2s, elapsed, peak_mb

# ------------------------------------------------------------------------------
# 7. Full E2E Backprop Trainer (Baseline & Light Polish)
# ------------------------------------------------------------------------------
def train_e2e_llm(init_model, n_steps, lr_max, use_kd=False, label="e2e"):
    model = copy.deepcopy(init_model).to(DEVICE)
    for p in model.parameters():
        p.requires_grad_(True)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0

    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
    rng = torch.Generator().manual_seed(SEED + 3030)
    t_s = time.time()

    for step in range(1, n_steps + 1):
        lr = lr_max * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / n_steps)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        idx = torch.randint(0, N_TRAIN_SEQS, (BATCH_SIZE,), generator=rng)
        xb = tr_x[idx].to(DEVICE)
        yb = tr_y[idx].to(DEVICE)

        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            logits = model(xb)
            if use_kd:
                tki = topk_idx_tr[idx].to(DEVICE)
                tkp = topk_prob_tr[idx].to(DEVICE)
                loss = sparse_kl_plus_ce(logits, yb, tki, tkp, alpha_kl=0.5)
            else:
                loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), yb.reshape(-1))

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

    peak_mb = ((torch.cuda.max_memory_allocated() - base_mem) / 1e6) if torch.cuda.is_available() else 0.0
    elapsed = time.time() - t_s
    del opt, scaler
    gc.collect()
    ppl, acc = eval_lm_ppl_and_acc(model, te_x, te_y)
    log(f"  [{label}] Done in {elapsed:.1f}s | Test PPL={ppl:.2f} | Next-Tok Acc={acc:.2f}% | Pure Student VRAM Δ={peak_mb:.1f} MB")
    return model, elapsed, peak_mb

# ------------------------------------------------------------------------------
# 8. Run All 4 Student Arms + Teacher-Free Reload Check + Text Generation
# ------------------------------------------------------------------------------
torch.manual_seed(SEED + 77)
base_lm = TinyGatedRecurrentLM()
student_params = sum(p.numel() for p in base_lm.parameters())
log(f"Student TinyGatedRecurrentLM: {student_params:,} params (0 attention layers, 0 copied weights)")

log("--- Arm 1: E2E Backprop From Scratch (400 steps, CE loss, O(L) VRAM) ---")
m_e2e, t_e2e, mem_e2e = train_e2e_llm(base_lm, E2E_STEPS, LR_E2E, use_kd=False, label="e2e_from_scratch")

log("--- Arm 2: Block-Local RA Shuffled (0 Global BP, O(1) depth VRAM) ---")
m_shuf, r2_shuf, t_shuf, mem_shuf = train_block_local_llm(base_lm, shuffle_targets=True, label="local_ra_shuffled")

log("--- Arm 3: Block-Local RA True 3-LLM Consensus (0 Global BP, O(1) depth VRAM) ---")
m_local, r2_local, t_local, mem_local = train_block_local_llm(base_lm, shuffle_targets=False, label="local_ra_zero_global_bp")

log("--- Arm 4: Block-Local RA + 100-Step Light Polish (1/6th E2E budget) ---")
m_polish, t_polish, mem_polish = train_e2e_llm(m_local, POLISH_STEPS, LR_POLISH, use_kd=True, label="local_ra_plus_polish")

del base_lm
gc.collect()

@torch.no_grad()
def generate_greedy(model, prompt, max_new=28):
    model.eval()
    ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=DEVICE)
    for _ in range(max_new):
        logits = model(ids[:, -SEQ_LEN:])[:, -1, :]
        nxt = logits.argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
    return tokenizer.decode(ids[0].tolist(), skip_special_tokens=True)

ARMS = [
    ("e2e_from_scratch",        m_e2e,    t_e2e,              mem_e2e,    "Full E2E (O(L) VRAM)"),
    ("local_ra_shuffled",       m_shuf,   t_shuf,             mem_shuf,   "0 Global BP (O(1) VRAM)"),
    ("local_ra_zero_global_bp", m_local,  t_local,            mem_local,  "0 Global BP (O(1) VRAM)"),
    ("local_ra_plus_polish",    m_polish, t_local + t_polish, mem_polish, "0 Global BP + 100 Polish"),
]

results = {}
max_reload_diff = 0.0
probe_in = te_x[:4].to(DEVICE)

for name, mdl, elapsed, mem_mb, mode in ARMS:
    ckpt = OUT_DIR / f"ckpt_{name}.pt"
    torch.save(mdl.state_dict(), ckpt)
    with torch.no_grad():
        out_live = mdl(probe_in).float()
    reloaded = TinyGatedRecurrentLM().to(DEVICE).eval()
    reloaded.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    with torch.no_grad():
        out_rel = reloaded(probe_in).float()
    diff = float((out_live - out_rel).abs().max().item())
    max_reload_diff = max(max_reload_diff, diff)
    assert diff < 1e-4, f"Reload diff on {name}: {diff}"

    ppl, acc = eval_lm_ppl_and_acc(reloaded, te_x, te_y)
    gens = [
        generate_greedy(reloaded, p)
        for p in ["The meaning of cloth in human history", "In the middle of the night, the", "Modern science has shown that"]
    ]
    results[name] = {
        "mode": mode, "time_s": round(elapsed, 1), "vram_delta_mb": round(mem_mb, 1),
        "test_ppl": round(ppl, 2), "next_tok_acc": round(acc, 2), "samples": gens,
    }
    del reloaded

# ------------------------------------------------------------------------------
# 9. Summary Table & Side-by-Side Text Samples
# ------------------------------------------------------------------------------
print("\n" + "=" * 104)
print("RA-21 REPORT: 3-LLM PROCRUSTES CONSENSUS -> NON-TRANSFORMER RECURRENT LM (0 GLOBAL BP | TEACHER-FREE)")
print("=" * 104)
print("Teachers (same 50,257 BPE): " + " | ".join(f"{t['name']} (PPL {t['ppl']:.1f})" for t in teachers))
print(f"Student: TinyGatedRecurrentLM ({student_params:,} params, 0 attention, 0 copied weights, reload diff {max_reload_diff:.2e})")
print("Cross-LLM Procrustes Cosine (4 depths): " + " | ".join(
    f"L{l+1}: {sim_before_layers[l][off_diag].mean():.2f}->{sim_after_layers[l][off_diag].mean():.2f}" for l in range(N_LAYERS)
))
print(f"Block-Local Val R2 -> Shuffled: {r2_shuf} | True 3-LLM Consensus: {r2_local}")
print("-" * 104)
print(f"{'Arm':<25} | {'Training Mode':<24} | {'Time':>6} | {'VRAM Δ':>8} | {'Test PPL':>9} | {'Next-Tok Acc':>12}")
print("-" * 104)
for name, *_ in ARMS:
    r = results[name]
    print(f"{name:<25} | {r['mode']:<24} | {r['time_s']:5.1f}s | {r['vram_delta_mb']:6.1f}MB | {r['test_ppl']:9.2f} | {r['next_tok_acc']:11.2f}%")
print("=" * 104)

print("\n--- SAMPLE CONTINUATIONS (Teacher-Free Reloaded Students, Greedy Decoding) ---")
for idx_p, pr in enumerate(["The meaning of cloth in human history", "In the middle of the night, the", "Modern science has shown that"]):
    print(f"\nPrompt {idx_p+1}: \"{pr}\"")
    print(f"  [GPT2-Med Teacher]      : {teacher_samples[idx_p]!r}")
    for name, *_ in ARMS:
        print(f"  [{name:<22}]: {results[name]['samples'][idx_p]!r}")

# ------------------------------------------------------------------------------
# 10. Visual Diagnostic Plot (3x3 LLM Alignment + Block R2 + Perplexity Bars)
# ------------------------------------------------------------------------------
fig = plt.figure(figsize=(18, 9.5), dpi=130)
gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.35, wspace=0.28)
t_names = [t["name"] for t in teachers]

# Top Row: Depth-3 & Depth-4 LLM Procrustes Heatmaps (Before vs After) + Depth Alignment Curve
ax0 = fig.add_subplot(gs[0, 0])
ax0.imshow(sim_before_layers[-1], vmin=-0.2, vmax=1.0, cmap="viridis")
ax0.set_xticks(range(3)); ax0.set_xticklabels(t_names, rotation=20, ha="right", fontsize=9)
ax0.set_yticks(range(3)); ax0.set_yticklabels(t_names, fontsize=9)
ax0.set_title("Final-Layer LLM Cosine\nBEFORE Procrustes", fontweight="bold")
for r in range(3):
    for c in range(3):
        v = sim_before_layers[-1][r, c]
        ax0.text(c, r, f"{v:.2f}", ha="center", va="center", color="white" if v < 0.6 else "black", fontweight="bold")

ax1 = fig.add_subplot(gs[0, 1])
ax1.imshow(sim_after_layers[-1], vmin=-0.2, vmax=1.0, cmap="viridis")
ax1.set_xticks(range(3)); ax1.set_xticklabels(t_names, rotation=20, ha="right", fontsize=9)
ax1.set_yticks(range(3)); ax1.set_yticklabels(t_names, fontsize=9)
ax1.set_title("Final-Layer LLM Cosine\nAFTER Procrustes (0 BP)", fontweight="bold")
for r in range(3):
    for c in range(3):
        v = sim_after_layers[-1][r, c]
        ax1.text(c, r, f"{v:.2f}", ha="center", va="center", color="white" if v < 0.6 else "black", fontweight="bold")

ax2 = fig.add_subplot(gs[0, 2])
depths = ["25%", "50%", "75%", "100%"]
bef_means = [sim_before_layers[l][off_diag].mean() for l in range(N_LAYERS)]
aft_means = [sim_after_layers[l][off_diag].mean() for l in range(N_LAYERS)]
ax2.plot(depths, bef_means, "o--", color="#e63946", linewidth=2.2, label="Before Procrustes")
ax2.plot(depths, aft_means, "o-",  color="#06d6a0", linewidth=2.6, label="After Procrustes (0 BP)")
ax2.set_ylim(-0.2, 1.05)
ax2.set_ylabel("Mean Cross-LLM Cosine")
ax2.set_title("GPT-2 vs GPT-Neo vs GPT-2-Med\nKnowledge-Space Alignment by Depth", fontweight="bold")
ax2.grid(True, alpha=0.25); ax2.legend()

# Bottom Row: Per-Block R2 + Test Perplexity + Pure Student VRAM Delta
ax3 = fig.add_subplot(gs[1, 0])
xb = np.arange(N_LAYERS)
ax3.bar(xb - 0.18, r2_shuf,  width=0.35, color="#e63946", label="Shuffled (0 Global BP)")
ax3.bar(xb + 0.18, r2_local, width=0.35, color="#06d6a0", label="True 3-LLM Consensus (0 Global BP)")
ax3.set_xticks(xb); ax3.set_xticklabels([f"Block {i}" for i in range(N_LAYERS)])
ax3.set_ylim(-0.05, 1.0)
ax3.set_ylabel("Held-Out State R²")
ax3.set_title("Recurrent Student Block R²\n(0 Attention, 0 Global BP)", fontweight="bold")
ax3.grid(axis="y", alpha=0.25); ax3.legend(fontsize=8.5)

ax4 = fig.add_subplot(gs[1, 1])
short_lbls = ["E2E Scratch\n(400 steps)", "Local Shuffled\n(0 Global BP)", "Local RA True\n(0 Global BP)", "Local RA +\n100 Polish"]
ppls = [results[n]["test_ppl"] for n, *_ in ARMS]
cols_b = ["#5c677d", "#e63946", "#f4a261", "#06d6a0"]
bars = ax4.bar(short_lbls, ppls, color=cols_b, width=0.55)
for b, v in zip(bars, ppls):
    ax4.text(b.get_x() + b.get_width()/2, v * 1.03, f"{v:.1f}", ha="center", va="bottom", fontweight="bold", fontsize=9)
ax4.set_yscale("log")
ax4.set_ylabel("WikiText-2 Test Perplexity (Lower is Better)")
ax4.set_title("Held-Out Language Modeling PPL\n(Teacher-Free Recurrent LM)", fontweight="bold")
ax4.grid(axis="y", alpha=0.25)

ax5 = fig.add_subplot(gs[1, 2])
vrams = [results[n]["vram_delta_mb"] for n, *_ in ARMS]
bars2 = ax5.bar(short_lbls, vrams, color=cols_b, width=0.55)
for b, v in zip(bars2, vrams):
    ax5.text(b.get_x() + b.get_width()/2, v + 5, f"{v:.0f} MB", ha="center", va="bottom", fontweight="bold", fontsize=9)
ax5.set_ylabel("Pure Student Active VRAM Delta (MB)")
ax5.set_title("Peak Student VRAM (0 Teachers on GPU)\nO(1) Depth Local vs O(L) E2E", fontweight="bold")
ax5.set_ylim(0, max(vrams) * 1.25)
ax5.grid(axis="y", alpha=0.25)

fig.suptitle("RA-21: Multi-LLM Procrustes Knowledge Space -> Zero-Global-BP Non-Transformer Student", fontsize=14, fontweight="bold", y=0.99)
report_path = OUT_DIR / "ra21_report.png"
fig.savefig(report_path, bbox_inches="tight")
plt.close(fig)

with open(OUT_DIR / "ra21_metrics.json", "w") as f:
    json.dump({
        "teachers": [{"name": t["name"], "params": t["params"], "ppl": round(t["ppl"], 2)} for t in teachers],
        "student_params": student_params,
        "max_reload_diff": max_reload_diff,
        "r2_shuf": r2_shuf, "r2_local": r2_local,
        "results": results,
    }, f, indent=2)

zip_path = OUT_DIR / "RA21-results.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write(report_path, arcname="ra21_report.png")
    zf.write(OUT_DIR / "ra21_metrics.json", arcname="ra21_metrics.json")

log(f"Saved report & ZIP to {zip_path}")
display(IPyImage(filename=str(report_path)))