# ==============================================================================
# RA-22b: Full-Squeeze Multi-LLM Knowledge-Space Assimilation (0 Global BP)
#
# Upgrades over RA-22:
#   1. Corpus Mean-Centering (Kills GPT-2's Anisotropy Cone!):
#      Subtracts the dataset-wide mean vector across tokens after per-token
#      LayerNorm so 100% of Blocks 0..2 capacity goes into semantic differences
#      between words/contexts (driving Shuffled R2 from ~0.95 down to ~0.00!).
#   2. Cosine + MSE Combined Block-Local Loss:
#      Locks in both exact vector direction and magnitude in Knowledge Space.
#   3. 3-Teacher Soft-Logit Ensemble Squeeze (Chunked for LOW VRAM!):
#      Extracts top-16 temperature-scaled probabilities from ALL 3 teachers
#      (GPT2-124M + GPTNeo-125M + GPT2-Med) and trains Block 3 + LM Head with
#      4-chunk gradient accumulation -> squeezes BOTH hidden states AND 3-LLM
#      soft distributions at LOWER VRAM than E2E backprop, with 0 global BP!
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
SEED = 2250
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/kaggle/working/RA22b_run") if Path("/kaggle/working").exists() else Path("./RA22b_run")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TEACHER_SPECS = [
    ("GPT2-124M",   "openai-community/gpt2"),
    ("GPTNeo-125M", "EleutherAI/gpt-neo-125m"),
    ("GPT2-Med",    "openai-community/gpt2-medium"),
]

SEQ_LEN           = 128
N_TRAIN_SEQS      = 4096   # 524,288 training tokens
N_VAL_SEQS        = 128
N_TEST_SEQS       = 128
N_CORE_LAYERS     = 3      # Universal middle core: 25%, 50%, 75% depth
N_TOTAL_LAYERS    = 4      # Blocks 0..2 = assimilated core; Block 3 = task adapter
D_MODEL           = 192
TOP_K_PER_TEACHER = 16     # top-16 soft probs from EACH of the 3 teachers
KD_TEMP           = 1.5
BATCH_SIZE        = 32
LOCAL_CORE_STEPS  = 300    # per core block (0 global BP)
ADAPTER_STEPS     = 600    # Block 3 + lm_head steps (0 BP into core!)
E2E_STEPS         = 600    # Full E2E backprop baseline
POLISH_STEPS      = 150    # Light E2E polish (1/4th of E2E budget)
LR_LOCAL          = 3e-3
LR_ADAPTER        = 2.5e-3
LR_E2E            = 2e-3
LR_POLISH         = 8e-4

log(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | PyTorch {torch.__version__}")

# ------------------------------------------------------------------------------
# 2. Shared Tokenizer Verification & WikiText-2 Load
# ------------------------------------------------------------------------------
log("Loading shared GPT-2 BPE tokenizer & verifying exact match across all 3 LLMs...")
tokenizer = AutoTokenizer.from_pretrained(TEACHER_SPECS[0][1])
VOCAB_SIZE = tokenizer.vocab_size
probe_text = "The meaning of cloth in human history never changes across languages."
ref_ids = tokenizer.encode(probe_text)
for short_name, repo in TEACHER_SPECS[1:]:
    tk_other = AutoTokenizer.from_pretrained(repo)
    assert tk_other.vocab_size == VOCAB_SIZE
    assert tk_other.encode(probe_text) == ref_ids
log(f"Verified exact tokenizer match (vocab={VOCAB_SIZE}) across all 3 LLMs.")

log("Loading Salesforce/wikitext (wikitext-2-raw-v1)...")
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
# 3. Sequential Extraction: Mean-Centered Middle Core + Top-16 Soft Probs (ALL 3 LLMs)
# ------------------------------------------------------------------------------
def fit_unwhitened_centered_pca(X_tr, X_va, k=D_MODEL):
    """
    1. Unwhitened top-k PCA -> preserves variance hierarchy.
    2. Per-token LayerNorm -> kills GPT-2 massive-activation position-0 spikes.
    3. Corpus Mean-Centering across tokens -> KILLS GPT-2's constant anisotropy cone!
    """
    C = X_tr.shape[-1]
    sub = X_tr.reshape(-1, C)[::16].to(DEVICE, dtype=torch.float64)
    mu = sub.mean(dim=0, keepdim=True)
    Xc = sub - mu
    cov = (Xc.T @ Xc) / max(len(Xc) - 1, 1)
    _, evecs = torch.linalg.eigh(cov)
    proj = evecs[:, -k:].flip(1).float()
    mu_f = mu.float()

    def apply_ln(T):
        outs = []
        for i in range(0, len(T), 64):
            xb = T[i:i+64].to(DEVICE, dtype=torch.float32)
            z = F.layer_norm((xb - mu_f) @ proj, (k,))
            outs.append(z.cpu())
        return torch.cat(outs, 0)

    Z_tr = apply_ln(X_tr)
    Z_va = apply_ln(X_va)

    # Subtract corpus-wide mean vector across all (N, S) tokens -> eliminates anisotropy cone!
    tok_mean = Z_tr.mean(dim=(0, 1), keepdim=True)
    Z_tr = Z_tr - tok_mean
    Z_va = Z_va - tok_mean
    rms = Z_tr.pow(2).mean().sqrt().clamp(min=1e-5)
    return (Z_tr / rms).half(), (Z_va / rms).half()

@torch.no_grad()
def extract_llm_teacher(short_name, repo):
    log(f"Loading teacher {short_name} ({repo})...")
    mdl = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float16).to(DEVICE).eval()
    n_params = sum(p.numel() for p in mdl.parameters())
    n_blocks = mdl.config.num_hidden_layers
    layer_idxs = [
        max(1, round(n_blocks * 0.25)),
        max(2, round(n_blocks * 0.50)),
        max(3, round(n_blocks * 0.75)),
    ]

    def run_hidden(x_all, collect_topk=False):
        buf = [[] for _ in range(N_CORE_LAYERS)]
        tk_idx_l, tk_prob_l = [], []
        for i in range(0, len(x_all), 32):
            xb = x_all[i:i+32].to(DEVICE)
            out = mdl(xb, output_hidden_states=True)
            hs = out.hidden_states
            for l_i, h_idx in enumerate(layer_idxs):
                buf[l_i].append(hs[h_idx].half().cpu())
            if collect_topk:
                probs = F.softmax(out.logits.float() / KD_TEMP, dim=-1)
                tp, ti = torch.topk(probs, k=TOP_K_PER_TEACHER, dim=-1)
                # Renormalize top-16 probs to sum to 1 for clean KL
                tp = tp / tp.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                tk_prob_l.append(tp.half().cpu())
                tk_idx_l.append(ti.to(torch.int32).cpu())
        h_out = [torch.cat(b, 0) for b in buf]
        if collect_topk:
            return h_out, torch.cat(tk_idx_l, 0), torch.cat(tk_prob_l, 0)
        return h_out

    nll_sum, tok_cnt = 0.0, 0
    for i in range(0, len(te_x), 32):
        xb = te_x[i:i+32].to(DEVICE)
        yb = te_y[i:i+32].to(DEVICE)
        logits = mdl(xb).logits.float()
        nll_sum += F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), yb.reshape(-1), reduction="sum").item()
        tok_cnt += yb.numel()
    ppl = math.exp(nll_sum / tok_cnt)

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

    tr_raw, tr_tki, tr_tkp = run_hidden(tr_x, collect_topk=True)
    va_raw = run_hidden(va_x, collect_topk=False)

    tr_pca, va_pca = [], []
    for l in range(N_CORE_LAYERS):
        zt, zv = fit_unwhitened_centered_pca(tr_raw[l], va_raw[l], k=D_MODEL)
        tr_pca.append(zt); va_pca.append(zv)

    del mdl, tr_raw, va_raw
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    log(f"  {short_name:<12} ({n_params:>11,} params) | Test PPL = {ppl:6.2f} | core={layer_idxs} | unloaded")
    return {
        "name": short_name, "params": n_params, "ppl": ppl,
        "tr_pca": tr_pca, "va_pca": va_pca,
        "tr_tki": tr_tki, "tr_tkp": tr_tkp,
        "sample_gens": sample_gens,
    }

teachers = [extract_llm_teacher(sn, repo) for sn, repo in TEACHER_SPECS]
teacher_samples = teachers[-1]["sample_gens"]

# Keep all 3 teachers' top-16 soft probabilities (~30 MB total in CPU RAM!)
all_tki = [t["tr_tki"] for t in teachers]
all_tkp = [t["tr_tkp"] for t in teachers]

# ------------------------------------------------------------------------------
# 4. Generalized Orthogonal Procrustes on Mean-Centered Middle Core (0 Backprop!)
# ------------------------------------------------------------------------------
def orthogonal_procrustes(A, B):
    M = A.double().T @ B.double()
    U, _, Vt = torch.linalg.svd(M, full_matrices=False)
    return (U @ Vt).float()

def align_layer_procrustes(tr_list, va_list, n_iters=6):
    M = len(tr_list)
    sub_tr = [t.reshape(-1, D_MODEL)[::16].to(DEVICE, dtype=torch.float32) for t in tr_list]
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
        consensus = consensus - consensus.mean(dim=0, keepdim=True)
        consensus = consensus / consensus.pow(2).mean().sqrt().clamp(min=1e-5)

    sim_after = pairwise_cos([va_fl[m] @ Qs[m] for m in range(M)])

    def make_cons(full_list):
        N, S, D = full_list[0].shape
        out = torch.zeros(N, S, D, dtype=torch.float32)
        for i in range(0, N, 64):
            acc = torch.zeros(min(64, N - i), S, D, device=DEVICE, dtype=torch.float32)
            for m in range(M):
                acc += full_list[m][i:i+64].to(DEVICE, dtype=torch.float32) @ Qs[m]
            out[i:i+64] = (acc / M).cpu()
        return out

    cons_tr = make_cons(tr_list)
    cons_va = make_cons(va_list)
    # Center & scale consensus cleanly so mean = 0, RMS = 1
    mu_c = cons_tr.mean(dim=(0, 1), keepdim=True)
    cons_tr = cons_tr - mu_c
    cons_va = cons_va - mu_c
    rms_c = cons_tr.pow(2).mean().sqrt().clamp(min=1e-5)
    return (cons_tr / rms_c).half(), (cons_va / rms_c).half(), sim_before, sim_after

log("Aligning Mean-Centered 3-LLM Middle Core (25%, 50%, 75%) via Generalized Procrustes (0 BP)...")
cons_tr_layers, cons_va_layers = [], []
sim_before_layers, sim_after_layers = [], []
off_diag = ~np.eye(len(teachers), dtype=bool)

for l in range(N_CORE_LAYERS):
    ct, cv, sb, sa = align_layer_procrustes(
        [t["tr_pca"][l] for t in teachers],
        [t["va_pca"][l] for t in teachers],
    )
    cons_tr_layers.append(ct); cons_va_layers.append(cv)
    sim_before_layers.append(sb); sim_after_layers.append(sa)
    log(f"  Centered Depth {l+1}/{N_CORE_LAYERS} ({[25,50,75][l]}%) cross-LLM cosine: BEFORE = {sb[off_diag].mean():.3f} -> AFTER = {sa[off_diag].mean():.3f}")

for t in teachers:
    t.pop("tr_pca", None); t.pop("va_pca", None)
    t.pop("tr_tki", None); t.pop("tr_tkp", None)
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# ------------------------------------------------------------------------------
# 5. Fresh Non-Transformer Student: TinyGatedRecurrentLM (0 Attention, 0 Copied Weights)
# ------------------------------------------------------------------------------
class RecurrentBlock(nn.Module):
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
        h = self.norm1(x)
        hc = F.pad(h.transpose(1, 2), (3, 0))
        hc = F.silu(self.conv(hc)).transpose(1, 2)
        g_out, _ = self.gru(hc)
        x = x + torch.sigmoid(self.gate(h)) * g_out
        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x

class TinyGatedRecurrentLM(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, dim=D_MODEL, n_layers=N_TOTAL_LAYERS):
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
def eval_core_r2(model, l_idx, shuffled=False):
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

def chunked_3teacher_kd_ce_backward(model, h_in_core, yb, idx_batch, scaler, use_3t_kd=True, n_chunks=4):
    """
    Runs Block 3 + norm_f + lm_head in 4 mini-chunks along batch dim so
    Peak VRAM stays WAY BELOW E2E even while squeezing ALL 3 teachers' soft logits!
    """
    B = h_in_core.shape[0]
    cb = B // n_chunks
    for c in range(n_chunks):
        s, e = c * cb, (c + 1) * cb
        hc = h_in_core[s:e]
        yc = yb[s:e]
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            h_ad = model.blocks[N_CORE_LAYERS](hc)
            logits = model.lm_head(model.norm_f(h_ad))  # (cb, S, 50257) -> 4x smaller!
            ce = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), yc.reshape(-1))
            if use_3t_kd:
                logits_T = logits.float() / KD_TEMP
                lse = torch.logsumexp(logits_T, dim=-1, keepdim=True)
                kl_sum = 0.0
                sub_idx = idx_batch[s:e]
                for m in range(len(all_tki)):
                    tki = all_tki[m][sub_idx].to(DEVICE, dtype=torch.long)
                    tkp = all_tkp[m][sub_idx].to(DEVICE, dtype=torch.float32)
                    log_q = torch.gather(logits_T, dim=-1, index=tki) - lse
                    kl_sum = kl_sum + (-(tkp * log_q).sum(dim=-1).mean())
                loss_kd = (kl_sum / len(all_tki)) * (KD_TEMP * KD_TEMP)
                loss = (0.30 * ce + 0.70 * loss_kd) / n_chunks
            else:
                loss = ce / n_chunks
        scaler.scale(loss).backward()

# ------------------------------------------------------------------------------
# 6. Block-Local Core Assimilation (0 Global BP, Centered Cosine+MSE)
# ------------------------------------------------------------------------------
def train_core_blocks_local(base_model, shuffle_targets=False, label="core"):
    model = copy.deepcopy(base_model).to(DEVICE)
    for p in model.parameters():
        p.requires_grad_(False)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0

    t_s = time.time()
    rng = torch.Generator().manual_seed(SEED + (999 if shuffle_targets else 777))
    core_r2s = []

    for l in range(N_CORE_LAYERS):
        model.train()
        active = list(model.blocks[l].parameters())
        if l == 0:
            active += list(model.tok_emb.parameters())
        for p in active:
            p.requires_grad_(True)

        opt = torch.optim.AdamW(active, lr=LR_LOCAL, weight_decay=1e-2)
        scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

        for step in range(1, LOCAL_CORE_STEPS + 1):
            lr = LR_LOCAL * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / LOCAL_CORE_STEPS)))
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
                h_out = model.blocks[l](h_in).float()
                mse = F.mse_loss(h_out, target)
                cos = 1.0 - F.cosine_similarity(h_out, target, dim=-1).mean()
                loss = mse + 0.5 * cos

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(active, 1.0)
            scaler.step(opt)
            scaler.update()

        for p in active:
            p.requires_grad_(False)
        del opt, scaler

        r2 = eval_core_r2(model, l, shuffled=shuffle_targets)
        core_r2s.append(round(r2, 3))
        log(f"  [{label}] Core Block {l}/{N_CORE_LAYERS-1} done ({LOCAL_CORE_STEPS} steps, 0 global BP) | val R2 = {r2:.3f}")

    core_mem = ((torch.cuda.max_memory_allocated() - base_mem) / 1e6) if torch.cuda.is_available() else 0.0
    return model, core_r2s, time.time() - t_s, core_mem

def train_adapter_stage(core_model, use_3t_kd=False, label="adapter"):
    """Trains ONLY Block 3 + norm_f + lm_head (Blocks 0..2 + tok_emb stay 100% FROZEN!)."""
    model = copy.deepcopy(core_model).to(DEVICE)
    for p in model.parameters():
        p.requires_grad_(False)

    adapter_params = (
        list(model.blocks[N_CORE_LAYERS].parameters())
        + list(model.norm_f.parameters())
        + list(model.lm_head.parameters())
    )
    for p in adapter_params:
        p.requires_grad_(True)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0

    opt = torch.optim.AdamW(adapter_params, lr=LR_ADAPTER, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
    rng = torch.Generator().manual_seed(SEED + 4040)
    t_s = time.time()

    for step in range(1, ADAPTER_STEPS + 1):
        model.train()
        lr = LR_ADAPTER * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / ADAPTER_STEPS)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        idx = torch.randint(0, N_TRAIN_SEQS, (BATCH_SIZE,), generator=rng)
        xb = tr_x[idx].to(DEVICE)
        yb = tr_y[idx].to(DEVICE)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            h = model.tok_emb(xb)
            for l in range(N_CORE_LAYERS):
                h = model.blocks[l](h)
        h = h.detach()

        opt.zero_grad(set_to_none=True)
        chunked_3teacher_kd_ce_backward(model, h, yb, idx, scaler, use_3t_kd=use_3t_kd, n_chunks=4)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(adapter_params, 1.0)
        scaler.step(opt)
        scaler.update()

    for p in adapter_params:
        p.requires_grad_(False)
    peak_mb = ((torch.cuda.max_memory_allocated() - base_mem) / 1e6) if torch.cuda.is_available() else 0.0
    elapsed = time.time() - t_s
    del opt, scaler
    gc.collect()
    ppl, acc = eval_lm_ppl_and_acc(model, te_x, te_y)
    log(f"  [{label}] Done in {elapsed:.1f}s | Test PPL={ppl:.2f} | Next-Tok Acc={acc:.2f}% | Adapter VRAM Δ={peak_mb:.1f} MB")
    return model, elapsed, peak_mb

# ------------------------------------------------------------------------------
# 7. Full E2E Backprop Trainer (Baseline & Light Polish)
# ------------------------------------------------------------------------------
def train_e2e_llm(init_model, n_steps, lr_max, use_3t_kd=False, label="e2e"):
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
        model.train()
        lr = lr_max * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / n_steps)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        idx = torch.randint(0, N_TRAIN_SEQS, (BATCH_SIZE,), generator=rng)
        xb = tr_x[idx].to(DEVICE)
        yb = tr_y[idx].to(DEVICE)

        opt.zero_grad(set_to_none=True)
        if use_3t_kd:
            # 2-chunk accumulation for polish so VRAM stays low
            n_ch = 2
            cb = BATCH_SIZE // n_ch
            for c in range(n_ch):
                s, e = c * cb, (c + 1) * cb
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                    logits = model(xb[s:e])
                    ce = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), yb[s:e].reshape(-1))
                    logits_T = logits.float() / KD_TEMP
                    lse = torch.logsumexp(logits_T, dim=-1, keepdim=True)
                    kl_sum = 0.0
                    sub_idx = idx[s:e]
                    for m in range(len(all_tki)):
                        tki = all_tki[m][sub_idx].to(DEVICE, dtype=torch.long)
                        tkp = all_tkp[m][sub_idx].to(DEVICE, dtype=torch.float32)
                        kl_sum = kl_sum + (-(tkp * (torch.gather(logits_T, -1, tki) - lse)).sum(dim=-1).mean())
                    loss = (0.30 * ce + 0.70 * (kl_sum / len(all_tki)) * (KD_TEMP * KD_TEMP)) / n_ch
                scaler.scale(loss).backward()
        else:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                logits = model(xb)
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
# 8. Run All 5 Arms + Teacher-Free Reload Check + Sampled Text Generation
# ------------------------------------------------------------------------------
torch.manual_seed(SEED + 77)
base_lm = TinyGatedRecurrentLM()
student_params = sum(p.numel() for p in base_lm.parameters())
log(f"Student TinyGatedRecurrentLM: {student_params:,} params (0 attention, 0 copied weights)")

log("--- Arm 1: E2E Backprop From Scratch (600 steps, CE, O(L) VRAM) ---")
m_e2e, t_e2e, mem_e2e = train_e2e_llm(base_lm, E2E_STEPS, LR_E2E, use_3t_kd=False, label="e2e_from_scratch")

log("--- Arm 2: Centered Block-Local Shuffled (0 Global BP, CE) ---")
core_shuf, r2_shuf, tc_shuf, mc_shuf = train_core_blocks_local(base_lm, shuffle_targets=True, label="shuffled_core")
m_shuf, ta_shuf, ma_shuf = train_adapter_stage(core_shuf, use_3t_kd=False, label="local_ra_shuffled")
del core_shuf

log("--- Arm 3 & 4 Core: Centered 3-LLM Procrustes Core (0 Global BP) ---")
core_true, r2_local, tc_true, mc_true = train_core_blocks_local(base_lm, shuffle_targets=False, label="true_3llm_core")

log("--- Arm 3: Centered Core + CE-Only Adapter (0 Global BP, Pure Hidden Transfer) ---")
m_ce, ta_ce, ma_ce = train_adapter_stage(core_true, use_3t_kd=False, label="local_ra_ce_only")

log("--- Arm 4: Centered Core + 3-Teacher Soft-Logit Squeeze (0 Global BP, Full Squeeze!) ---")
m_sq, ta_sq, ma_sq = train_adapter_stage(core_true, use_3t_kd=True, label="local_ra_full_squeeze")
del core_true

log("--- Arm 5: Full-Squeeze + 150-Step Light Polish (1/4th E2E budget) ---")
m_pol, t_pol, mem_pol = train_e2e_llm(m_sq, POLISH_STEPS, LR_POLISH, use_3t_kd=True, label="local_ra_full_plus_polish")

del base_lm
gc.collect()

@torch.no_grad()
def generate_sampled(model, prompt, max_new=28, temp=0.75, top_k=40, rep_pen=1.18):
    model.eval()
    g = torch.Generator(device=DEVICE).manual_seed(SEED + 42)
    ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=DEVICE)
    for _ in range(max_new):
        logits = model(ids[:, -SEQ_LEN:])[:, -1, :].float()
        for tok in set(ids[0, -32:].tolist()):
            logits[0, tok] = logits[0, tok] / rep_pen if logits[0, tok] > 0 else logits[0, tok] * rep_pen
        logits = logits / temp
        vals, inds = torch.topk(logits, k=top_k, dim=-1)
        probs = F.softmax(vals, dim=-1)
        pick = torch.multinomial(probs, num_samples=1, generator=g)
        nxt = torch.gather(inds, -1, pick)
        ids = torch.cat([ids, nxt], dim=1)
    return tokenizer.decode(ids[0].tolist(), skip_special_tokens=True)

ARMS = [
    ("e2e_from_scratch",          m_e2e,  t_e2e,                    mem_e2e,              "Full E2E (O(L) VRAM)"),
    ("local_ra_shuffled",         m_shuf, tc_shuf + ta_shuf,        max(mc_shuf, ma_shuf),"0 Global BP (Shuffled)"),
    ("local_ra_ce_only",          m_ce,   tc_true + ta_ce,          max(mc_true, ma_ce),  "0 Global BP (Hidden Only)"),
    ("local_ra_full_squeeze",     m_sq,   tc_true + ta_sq,          max(mc_true, ma_sq),  "0 Global BP (Full Squeeze)"),
    ("local_ra_full_plus_polish", m_pol,  tc_true + ta_sq + t_pol,  mem_pol,              "Full Squeeze + 150 Polish"),
]

results = {}
max_reload_diff = 0.0
probe_in = te_x[:4].to(DEVICE)
PROMPTS = ["The meaning of cloth in human history", "In the middle of the night, the", "Modern science has shown that"]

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
    gens = [generate_sampled(reloaded, p) for p in PROMPTS]
    results[name] = {
        "mode": mode, "time_s": round(elapsed, 1), "vram_delta_mb": round(mem_mb, 1),
        "test_ppl": round(ppl, 2), "next_tok_acc": round(acc, 2), "samples": gens,
    }
    del reloaded

# ------------------------------------------------------------------------------
# 9. Summary Table & Continuations
# ------------------------------------------------------------------------------
print("\n" + "=" * 108)
print("RA-22b REPORT: FULL-SQUEEZE 3-LLM KNOWLEDGE SPACE -> NON-TRANSFORMER RECURRENT LM (0 GLOBAL BP)")
print("=" * 108)
print("Teachers (same 50,257 BPE): " + " | ".join(f"{t['name']} (PPL {t['ppl']:.1f})" for t in teachers))
print(f"Student: TinyGatedRecurrentLM ({student_params:,} params, 0 attention, 0 copied weights, reload diff {max_reload_diff:.2e})")
print("Centered Core Procrustes Cosine (25%/50%/75%): " + " | ".join(
    f"L{l+1}: {sim_before_layers[l][off_diag].mean():.2f}->{sim_after_layers[l][off_diag].mean():.2f}" for l in range(N_CORE_LAYERS)
))
print(f"Centered Core Val R2 (0 Global BP) -> Shuffled: {r2_shuf} | True 3-LLM Consensus: {r2_local}")
print("-" * 108)
print(f"{'Arm':<27} | {'Training Mode':<26} | {'Time':>6} | {'VRAM Δ':>8} | {'Test PPL':>9} | {'Next-Tok Acc':>12}")
print("-" * 108)
for name, *_ in ARMS:
    r = results[name]
    print(f"{name:<27} | {r['mode']:<26} | {r['time_s']:5.1f}s | {r['vram_delta_mb']:6.1f}MB | {r['test_ppl']:9.2f} | {r['next_tok_acc']:11.2f}%")
print("=" * 108)

print("\n--- SAMPLE CONTINUATIONS (Teacher-Free Reloaded Students, Top-k=40, Temp=0.75) ---")
for idx_p, pr in enumerate(PROMPTS):
    print(f"\nPrompt {idx_p+1}: \"{pr}\"")
    print(f"  [GPT2-Med Teacher]          : {teacher_samples[idx_p]!r}")
    for name, *_ in ARMS:
        print(f"  [{name:<26}]: {results[name]['samples'][idx_p]!r}")

# ------------------------------------------------------------------------------
# 10. Visual Diagnostic Plot
# ------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5.4), dpi=130)

xb = np.arange(N_CORE_LAYERS)
axes[0].bar(xb - 0.18, r2_shuf,  width=0.35, color="#e63946", label="Shuffled (0 Global BP)")
axes[0].bar(xb + 0.18, r2_local, width=0.35, color="#06d6a0", label="True 3-LLM Consensus (0 Global BP)")
axes[0].set_xticks(xb); axes[0].set_xticklabels(["Block 0\n(25%)", "Block 1\n(50%)", "Block 2\n(75%)"])
axes[0].set_ylim(-0.05, 1.05)
axes[0].set_ylabel("Held-Out Centered State R²")
axes[0].set_title("Mean-Centered Core R²\n(Anisotropy Cone Removed!)", fontweight="bold")
axes[0].grid(axis="y", alpha=0.25); axes[0].legend(fontsize=8.5)

short_lbls = ["E2E Scratch\n(600 steps)", "Local Shuf\n(0 Global BP)", "Local Hidden\n(0 Global BP)", "Full Squeeze\n(0 Global BP)", "Full Squeeze\n+150 Polish"]
ppls = [results[n]["test_ppl"] for n, *_ in ARMS]
cols_b = ["#5c677d", "#e63946", "#f4a261", "#3a86ff", "#06d6a0"]
bars = axes[1].bar(short_lbls, ppls, color=cols_b, width=0.58)
for b, v in zip(bars, ppls):
    axes[1].text(b.get_x() + b.get_width()/2, v * 1.03, f"{v:.1f}", ha="center", va="bottom", fontweight="bold", fontsize=9)
axes[1].set_yscale("log")
axes[1].set_ylabel("WikiText-2 Test Perplexity (Lower is Better)")
axes[1].set_title("Held-Out Perplexity\n(Teacher-Free Recurrent LM)", fontweight="bold")
axes[1].grid(axis="y", alpha=0.25)

vrams = [results[n]["vram_delta_mb"] for n, *_ in ARMS]
bars2 = axes[2].bar(short_lbls, vrams, color=cols_b, width=0.58)
for b, v in zip(bars2, vrams):
    axes[2].text(b.get_x() + b.get_width()/2, v + 30, f"{v:.0f} MB", ha="center", va="bottom", fontweight="bold", fontsize=9)
axes[2].set_ylim(0, max(vrams) * 1.22)
axes[2].set_ylabel("Pure Student Peak VRAM Delta (MB)")
axes[2].set_title("Peak Student VRAM (0 Teachers on GPU)\nChunked Local Squeeze vs E2E", fontweight="bold")
axes[2].grid(axis="y", alpha=0.25)

fig.suptitle("RA-22b: Full-Squeeze 3-LLM Knowledge Space -> Zero-Global-BP Non-Transformer LM", fontsize=13.5, fontweight="bold", y=1.02)
plt.tight_layout()
report_path = OUT_DIR / "ra22b_report.png"
fig.savefig(report_path, bbox_inches="tight")
plt.close(fig)

with open(OUT_DIR / "ra22b_metrics.json", "w") as f:
    json.dump({
        "teachers": [{"name": t["name"], "params": t["params"], "ppl": round(t["ppl"], 2)} for t in teachers],
        "student_params": student_params,
        "max_reload_diff": max_reload_diff,
        "r2_shuf": r2_shuf, "r2_local": r2_local,
        "results": results,
    }, f, indent=2)

zip_path = OUT_DIR / "RA22b-results.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write(report_path, arcname="ra22b_report.png")
    zf.write(OUT_DIR / "ra22b_metrics.json", arcname="ra22b_metrics.json")

log(f"Saved report & ZIP to {zip_path}")
display(IPyImage(filename=str(report_path)))