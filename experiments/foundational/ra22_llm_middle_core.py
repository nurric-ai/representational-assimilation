# ==============================================================================
# RA-22: Universal Middle-Core Multi-LLM Assimilation (0 Global Backprop)
#        into a Non-Transformer Recurrent LM (0 Attention, 0 Copied Weights)
#
# Key Fixes from RA-21 Diagnostic:
#   1. Assimilate ONLY the universal middle-layer core (25%, 50%, 75% depth)
#      where OpenAI GPT-2, EleutherAI GPT-Neo, and GPT-2-Medium align at
#      0.60-0.98 cosine (dropping the noisy 100% final layer that broke Block 3).
#   2. Train Block 3 + LM Head directly on fused next-token F.cross_entropy
#      with Blocks 0..2 + tok_emb FROZEN (still 0 global BP into the core!).
#   3. Identical fused F.cross_entropy across ALL 4 arms (no FP32 log_softmax
#      VRAM spike) so both PPL and Peak Student VRAM are 100% apples-to-apples.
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
SEED = 2200
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/kaggle/working/RA22_run") if Path("/kaggle/working").exists() else Path("./RA22_run")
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
N_CORE_LAYERS     = 3      # Universal middle core: 25%, 50%, 75% depth (Blocks 0, 1, 2)
N_TOTAL_LAYERS    = 4      # Blocks 0..2 = assimilated core; Block 3 = task adapter
D_MODEL           = 192
BATCH_SIZE        = 32
LOCAL_CORE_STEPS  = 250    # per core block (Blocks 0, 1, 2; 0 global BP)
ADAPTER_STEPS     = 600    # Block 3 + lm_head CE steps (matched to E2E CE budget; 0 BP into core!)
E2E_STEPS         = 600    # Full E2E backprop baseline (all 4 blocks + emb + head)
POLISH_STEPS      = 120    # Light E2E polish (1/5th of E2E budget)
LR_LOCAL          = 3e-3
LR_ADAPTER        = 2e-3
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
# 3. Sequential Extraction of Middle-Core States (25%, 50%, 75% Depth)
# ------------------------------------------------------------------------------
def fit_unwhitened_pca_and_ln(X_tr, X_va, k=D_MODEL):
    C = X_tr.shape[-1]
    sub = X_tr.reshape(-1, C)[::16].to(DEVICE, dtype=torch.float64)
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
            z = F.layer_norm((xb - mu_f) @ proj, (k,))
            outs.append(z.cpu())
        return torch.cat(outs, 0)

    return apply(X_tr).half(), apply(X_va).half()

@torch.no_grad()
def extract_llm_teacher(short_name, repo):
    log(f"Loading teacher {short_name} ({repo})...")
    mdl = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float16).to(DEVICE).eval()
    n_params = sum(p.numel() for p in mdl.parameters())
    n_blocks = mdl.config.num_hidden_layers
    # Universal middle core ONLY: 25%, 50%, 75% depth
    layer_idxs = [
        max(1, round(n_blocks * 0.25)),
        max(2, round(n_blocks * 0.50)),
        max(3, round(n_blocks * 0.75)),
    ]

    def run_hidden(x_all):
        buf = [[] for _ in range(N_CORE_LAYERS)]
        for i in range(0, len(x_all), 32):
            xb = x_all[i:i+32].to(DEVICE)
            hs = mdl(xb, output_hidden_states=True).hidden_states
            for l_i, h_idx in enumerate(layer_idxs):
                buf[l_i].append(hs[h_idx].half().cpu())
        return [torch.cat(b, 0) for b in buf]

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

    tr_raw = run_hidden(tr_x)
    va_raw = run_hidden(va_x)

    tr_pca, va_pca = [], []
    for l in range(N_CORE_LAYERS):
        zt, zv = fit_unwhitened_pca_and_ln(tr_raw[l], va_raw[l], k=D_MODEL)
        tr_pca.append(zt); va_pca.append(zv)

    del mdl, tr_raw, va_raw
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    log(f"  {short_name:<12} ({n_params:>11,} params) | WikiText-2 Test PPL = {ppl:6.2f} | core layers={layer_idxs} | unloaded")
    return {"name": short_name, "params": n_params, "ppl": ppl, "tr_pca": tr_pca, "va_pca": va_pca, "sample_gens": sample_gens}

teachers = [extract_llm_teacher(sn, repo) for sn, repo in TEACHER_SPECS]
teacher_samples = teachers[-1]["sample_gens"]

# ------------------------------------------------------------------------------
# 4. Generalized Orthogonal Procrustes on the 3-Layer Middle Core (0 Backprop!)
# ------------------------------------------------------------------------------
def orthogonal_procrustes(A, B):
    M = A.double().T @ B.double()
    U, _, Vt = torch.linalg.svd(M, full_matrices=False)
    return (U @ Vt).float()

def align_layer_procrustes(tr_list, va_list, n_iters=5):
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
        consensus = F.layer_norm(acc / M, (D_MODEL,))

    sim_after = pairwise_cos([va_fl[m] @ Qs[m] for m in range(M)])

    def make_cons(full_list):
        N, S, D = full_list[0].shape
        out = torch.zeros(N, S, D, dtype=torch.float16)
        for i in range(0, N, 64):
            acc = torch.zeros(min(64, N - i), S, D, device=DEVICE, dtype=torch.float32)
            for m in range(M):
                acc += full_list[m][i:i+64].to(DEVICE, dtype=torch.float32) @ Qs[m]
            out[i:i+64] = F.layer_norm(acc / M, (D,)).half().cpu()
        return out

    return make_cons(tr_list), make_cons(va_list), sim_before, sim_after

log("Aligning 3-LLM Middle Core (25%, 50%, 75%) via Generalized Procrustes (0 backprop)...")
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
    log(f"  Core Depth {l+1}/{N_CORE_LAYERS} ({[25,50,75][l]}%) cross-LLM cosine: BEFORE = {sb[off_diag].mean():.3f} -> AFTER = {sa[off_diag].mean():.3f}")

for t in teachers:
    t.pop("tr_pca", None); t.pop("va_pca", None)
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

# ------------------------------------------------------------------------------
# 6. Middle-Core Block-Local Trainer (0 Global BP, Fused CE Only -> True VRAM!)
# ------------------------------------------------------------------------------
def train_middle_core_local_llm(base_model, shuffle_targets=False, label="local_ra"):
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

    # ---- Stage 0..2: Assimilate Middle Core (25%, 50%, 75%) ONE block at a time ----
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

        r2 = eval_core_r2(model, l, shuffled=shuffle_targets)
        core_r2s.append(round(r2, 3))
        log(f"  [{label}] Core Block {l}/{N_CORE_LAYERS-1} done ({LOCAL_CORE_STEPS} local steps, 0 global BP) | val R2 = {r2:.3f}")

    # ---- Stage 3: Train ONLY Block 3 (adapter) + norm_f + lm_head on fused F.cross_entropy ----
    # Blocks 0, 1, 2 and tok_emb stay 100% FROZEN (zero gradient into the core!)
    model.train()
    adapter_params = (
        list(model.blocks[N_CORE_LAYERS].parameters())
        + list(model.norm_f.parameters())
        + list(model.lm_head.parameters())
    )
    for p in adapter_params:
        p.requires_grad_(True)

    opt_a = torch.optim.AdamW(adapter_params, lr=LR_ADAPTER, weight_decay=1e-2)
    scaler_a = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    for step in range(1, ADAPTER_STEPS + 1):
        lr = LR_ADAPTER * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / ADAPTER_STEPS)))
        for pg in opt_a.param_groups:
            pg["lr"] = lr

        idx = torch.randint(0, N_TRAIN_SEQS, (BATCH_SIZE,), generator=rng)
        xb = tr_x[idx].to(DEVICE)
        yb = tr_y[idx].to(DEVICE)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            h = model.tok_emb(xb)
            for l in range(N_CORE_LAYERS):
                h = model.blocks[l](h)
        h = h.detach()

        opt_a.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            h_ad = model.blocks[N_CORE_LAYERS](h)
            logits = model.lm_head(model.norm_f(h_ad))
            loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), yb.reshape(-1))
        scaler_a.scale(loss).backward()
        scaler_a.unscale_(opt_a)
        torch.nn.utils.clip_grad_norm_(adapter_params, 1.0)
        scaler_a.step(opt_a)
        scaler_a.update()

    for p in adapter_params:
        p.requires_grad_(False)
    del opt_a, scaler_a

    peak_mb = ((torch.cuda.max_memory_allocated() - base_mem) / 1e6) if torch.cuda.is_available() else 0.0
    elapsed = time.time() - t_s
    ppl, acc = eval_lm_ppl_and_acc(model, te_x, te_y)
    log(f"  [{label}] Done in {elapsed:.1f}s | Test PPL={ppl:.2f} | Next-Tok Acc={acc:.2f}% | Pure Student VRAM Δ={peak_mb:.1f} MB")
    return model, core_r2s, elapsed, peak_mb

# ------------------------------------------------------------------------------
# 7. Full E2E Backprop Trainer (Exact Same Fused F.cross_entropy!)
# ------------------------------------------------------------------------------
def train_e2e_llm(init_model, n_steps, lr_max, label="e2e"):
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
# 8. Run All 4 Arms + Teacher-Free Reload Check + Sampled Text Generation
# ------------------------------------------------------------------------------
torch.manual_seed(SEED + 77)
base_lm = TinyGatedRecurrentLM()
student_params = sum(p.numel() for p in base_lm.parameters())
log(f"Student TinyGatedRecurrentLM: {student_params:,} params (0 attention, 0 copied weights)")

log("--- Arm 1: E2E Backprop From Scratch (600 steps, Fused CE, O(L) VRAM) ---")
m_e2e, t_e2e, mem_e2e = train_e2e_llm(base_lm, E2E_STEPS, LR_E2E, label="e2e_from_scratch")

log("--- Arm 2: Middle-Core Block-Local Shuffled (0 Global BP, Fused CE) ---")
m_shuf, r2_shuf, t_shuf, mem_shuf = train_middle_core_local_llm(base_lm, shuffle_targets=True, label="local_ra_shuffled")

log("--- Arm 3: Middle-Core Block-Local True 3-LLM Consensus (0 Global BP, Fused CE) ---")
m_local, r2_local, t_local, mem_local = train_middle_core_local_llm(base_lm, shuffle_targets=False, label="local_ra_zero_global_bp")

log("--- Arm 4: Middle-Core Block-Local + 120-Step Light Polish (1/5th E2E budget) ---")
m_polish, t_polish, mem_polish = train_e2e_llm(m_local, POLISH_STEPS, LR_POLISH, label="local_ra_plus_polish")

del base_lm
gc.collect()

@torch.no_grad()
def generate_sampled(model, prompt, max_new=28, temp=0.75, top_k=40, rep_pen=1.18):
    model.eval()
    g = torch.Generator(device=DEVICE).manual_seed(SEED + 42)
    ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=DEVICE)
    for _ in range(max_new):
        logits = model(ids[:, -SEQ_LEN:])[:, -1, :].float()
        # Mild repetition penalty so we see real vocabulary & syntax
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
    ("e2e_from_scratch",        m_e2e,    t_e2e,              mem_e2e,    "Full E2E (O(L) VRAM)"),
    ("local_ra_shuffled",       m_shuf,   t_shuf,             mem_shuf,   "0 Global BP (O(1) VRAM)"),
    ("local_ra_zero_global_bp", m_local,  t_local,            mem_local,  "0 Global BP (O(1) VRAM)"),
    ("local_ra_plus_polish",    m_polish, t_local + t_polish, mem_polish, "0 Global BP + 120 Polish"),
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
# 9. Summary Table & Side-by-Side Continuations
# ------------------------------------------------------------------------------
print("\n" + "=" * 104)
print("RA-22 REPORT: MIDDLE-CORE 3-LLM PROCRUSTES -> NON-TRANSFORMER RECURRENT LM (FUSED CE | 0 GLOBAL BP)")
print("=" * 104)
print("Teachers (same 50,257 BPE): " + " | ".join(f"{t['name']} (PPL {t['ppl']:.1f})" for t in teachers))
print(f"Student: TinyGatedRecurrentLM ({student_params:,} params, 0 attention, 0 copied weights, reload diff {max_reload_diff:.2e})")
print("Middle-Core Procrustes Cosine (25%/50%/75%): " + " | ".join(
    f"L{l+1}: {sim_before_layers[l][off_diag].mean():.2f}->{sim_after_layers[l][off_diag].mean():.2f}" for l in range(N_CORE_LAYERS)
))
print(f"Core Block Val R2 (0 Global BP) -> Shuffled: {r2_shuf} | True 3-LLM Consensus: {r2_local}")
print("-" * 104)
print(f"{'Arm':<25} | {'Training Mode':<24} | {'Time':>6} | {'VRAM Δ':>8} | {'Test PPL':>9} | {'Next-Tok Acc':>12}")
print("-" * 104)
for name, *_ in ARMS:
    r = results[name]
    print(f"{name:<25} | {r['mode']:<24} | {r['time_s']:5.1f}s | {r['vram_delta_mb']:6.1f}MB | {r['test_ppl']:9.2f} | {r['next_tok_acc']:11.2f}%")
print("=" * 104)

print("\n--- SAMPLE CONTINUATIONS (Teacher-Free Reloaded Students, Top-k=40, Temp=0.75) ---")
for idx_p, pr in enumerate(PROMPTS):
    print(f"\nPrompt {idx_p+1}: \"{pr}\"")
    print(f"  [GPT2-Med Teacher]      : {teacher_samples[idx_p]!r}")
    for name, *_ in ARMS:
        print(f"  [{name:<22}]: {results[name]['samples'][idx_p]!r}")

# ------------------------------------------------------------------------------
# 10. Visual Diagnostic Plot
# ------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), dpi=130)

# Plot 1: Core Block R2
xb = np.arange(N_CORE_LAYERS)
axes[0].bar(xb - 0.18, r2_shuf,  width=0.35, color="#e63946", label="Shuffled (0 Global BP)")
axes[0].bar(xb + 0.18, r2_local, width=0.35, color="#06d6a0", label="True 3-LLM Consensus (0 Global BP)")
axes[0].set_xticks(xb); axes[0].set_xticklabels(["Block 0\n(25%)", "Block 1\n(50%)", "Block 2\n(75%)"])
axes[0].set_ylim(-0.05, 1.05)
axes[0].set_ylabel("Held-Out State R²")
axes[0].set_title("Middle-Core Assimilation R²\n(0 Attention, 0 Global BP)", fontweight="bold")
axes[0].grid(axis="y", alpha=0.25); axes[0].legend(fontsize=8.5)

# Plot 2: Held-Out WikiText-2 Perplexity
short_lbls = ["E2E Scratch\n(600 steps)", "Local Shuffled\n(0 Global BP)", "Local RA True\n(0 Global BP)", "Local RA +\n120 Polish"]
ppls = [results[n]["test_ppl"] for n, *_ in ARMS]
cols_b = ["#5c677d", "#e63946", "#f4a261", "#06d6a0"]
bars = axes[1].bar(short_lbls, ppls, color=cols_b, width=0.55)
for b, v in zip(bars, ppls):
    axes[1].text(b.get_x() + b.get_width()/2, v + 12, f"{v:.1f}", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
axes[1].set_ylim(0, max(ppls) * 1.18)
axes[1].set_ylabel("WikiText-2 Test Perplexity (Lower is Better)")
axes[1].set_title("Held-Out Language Modeling PPL\n(Identical Fused CE, Teacher-Free)", fontweight="bold")
axes[1].grid(axis="y", alpha=0.25)

# Plot 3: True Apples-to-Apples Pure Student VRAM Delta
vrams = [results[n]["vram_delta_mb"] for n, *_ in ARMS]
bars2 = axes[2].bar(short_lbls, vrams, color=cols_b, width=0.55)
for b, v in zip(bars2, vrams):
    axes[2].text(b.get_x() + b.get_width()/2, v + 35, f"{v:.0f} MB", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
axes[2].set_ylim(0, max(vrams) * 1.22)
axes[2].set_ylabel("Pure Student Active VRAM Delta (MB)")
axes[2].set_title("True Peak Student VRAM\n(Same Fused CE, 0 Teachers on GPU)", fontweight="bold")
axes[2].grid(axis="y", alpha=0.25)

fig.suptitle("RA-22: Universal Middle-Core 3-LLM Assimilation -> Non-Transformer Recurrent LM (0 Global Backprop)",
             fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
report_path = OUT_DIR / "ra22_report.png"
fig.savefig(report_path, bbox_inches="tight")
plt.close(fig)

with open(OUT_DIR / "ra22_metrics.json", "w") as f:
    json.dump({
        "teachers": [{"name": t["name"], "params": t["params"], "ppl": round(t["ppl"], 2)} for t in teachers],
        "student_params": student_params,
        "max_reload_diff": max_reload_diff,
        "r2_shuf": r2_shuf, "r2_local": r2_local,
        "results": results,
    }, f, indent=2)

zip_path = OUT_DIR / "RA22-results.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write(report_path, arcname="ra22_report.png")
    zf.write(OUT_DIR / "ra22_metrics.json", arcname="ra22_metrics.json")

log(f"Saved report & ZIP to {zip_path}")
display(IPyImage(filename=str(report_path)))