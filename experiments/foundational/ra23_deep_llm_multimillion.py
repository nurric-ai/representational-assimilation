# ==============================================================================
# RA-23: 2.1M-Token Deep Non-Transformer LLM Assimilation (8 Layers, D=256)
#        Strict Apples-to-Apples VRAM & Perplexity Benchmark (0 Global BP)
#
# Teachers (3 distinct pretrained Transformers, SAME 50,257 GPT-2 BPE tokenizer):
#   1. openai-community/gpt2        (124M, OpenAI WebText)
#   2. EleutherAI/gpt-neo-125m      (125M, EleutherAI The Pile, local+global attn)
#   3. openai-community/gpt2-medium (355M, OpenAI WebText, 24 layers)
#
# Student (genuinely different architecture):
#   8-Layer TinyGatedRecurrentLM (D=256, ~32M params, 0 attention, 0 copied weights)
#   - Core: Blocks 0..5 (3 local 2-block stages -> 25%, 50%, 75% Procrustes core)
#   - Adapter: Blocks 6..7 + norm_f + lm_head (0 gradient into Blocks 0..5 or tok_emb!)
#
# Strict Fairness Fixes vs RA-22b:
#   - 4x MORE DATA: 16,384 seqs x 128 = 2,097,152 tokens (full WikiText-2 train!)
#   - IDENTICAL 4-chunk Fused F.cross_entropy on BOTH E2E and Local RA -> pure
#     apples-to-apples O(1) vs O(L) depth VRAM measurement!
#   - Polishes the clean CE-only Local RA arm (dropped miscalibrated top-16 KD).
#   - Streams 3 teachers directly into 3 consensus buffers (<5 GB CPU RAM).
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
SEED = 2300
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/kaggle/working/RA23_run") if Path("/kaggle/working").exists() else Path("./RA23_run")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TEACHER_SPECS = [
    ("GPT2-124M",   "openai-community/gpt2"),
    ("GPTNeo-125M", "EleutherAI/gpt-neo-125m"),
    ("GPT2-Med",    "openai-community/gpt2-medium"),
]

SEQ_LEN           = 128
N_TRAIN_SEQS      = 16384  # 2,097,152 tokens (~full WikiText-2 train!)
N_CAL_SEQS        = 1536   # subset to fit PCA + Procrustes rotations (0 BP)
N_VAL_SEQS        = 256    # 32,768 val tokens
N_TEST_SEQS       = 256    # 32,768 held-out test tokens

D_MODEL           = 256
N_STAGES          = 3      # 3 middle-core Procrustes depths (25%, 50%, 75%)
BLOCKS_PER_STAGE  = 2      # 2 recurrent blocks per stage -> 6 core layers!
N_CORE_BLOCKS     = N_STAGES * BLOCKS_PER_STAGE  # 6
N_ADAPTER_BLOCKS  = 2                            # Blocks 6 & 7
N_TOTAL_LAYERS    = N_CORE_BLOCKS + N_ADAPTER_BLOCKS  # 8 layers total

BATCH_SIZE        = 32
N_CHUNKS          = 4      # IDENTICAL chunking for E2E & Local RA (100% fair VRAM!)
LOCAL_STAGE_STEPS = 450    # per 2-block stage (3 x 450 = 1,350 local steps, 0 global BP)
ADAPTER_STEPS     = 1200   # Blocks 6..7 + lm_head CE steps (matched to E2E budget)
E2E_STEPS         = 1200   # Full 8-layer E2E backprop baseline (~2.3 epochs on 2.1M tokens)
POLISH_STEPS      = 200    # Light E2E polish (1/6th of E2E budget)

LR_LOCAL          = 2.5e-3
LR_ADAPTER        = 2e-3
LR_E2E            = 1.8e-3
LR_POLISH         = 6e-4

log(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | PyTorch {torch.__version__}")

# ------------------------------------------------------------------------------
# 2. Shared Tokenizer Verification & 2.1M-Token WikiText-2 Load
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

log("Loading Salesforce/wikitext (wikitext-2-raw-v1) — packing ~2.1M training tokens...")
ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")

def pack_split(texts, max_seqs, seq_len):
    ids = []
    target_tokens = max_seqs * (seq_len + 1)
    for line in texts:
        line = line.strip()
        if not line:
            continue
        ids.extend(tokenizer.encode(line + "\n"))
        if len(ids) >= target_tokens:
            break
    n_actual = min(max_seqs, len(ids) // (seq_len + 1))
    arr = torch.tensor(ids[:n_actual * (seq_len + 1)], dtype=torch.long).reshape(n_actual, seq_len + 1)
    return arr[:, :-1].contiguous(), arr[:, 1:].contiguous()

tr_x, tr_y = pack_split(ds["train"]["text"],      N_TRAIN_SEQS, SEQ_LEN)
va_x, va_y = pack_split(ds["validation"]["text"], N_VAL_SEQS,   SEQ_LEN)
te_x, te_y = pack_split(ds["test"]["text"],       N_TEST_SEQS,  SEQ_LEN)
N_TRAIN_SEQS = tr_x.shape[0]
del ds
gc.collect()
log(f"Packed WikiText-2: train={tuple(tr_x.shape)} ({tr_x.numel():,} tokens!), val={tuple(va_x.shape)}, test={tuple(te_x.shape)}")

# ------------------------------------------------------------------------------
# 3. Pass A (Calibration): Fit Unwhitened Mean-Centered PCA + Procrustes Q_m (0 BP)
# ------------------------------------------------------------------------------
def orthogonal_procrustes(A, B):
    M = A.double().T @ B.double()
    U, _, Vt = torch.linalg.svd(M, full_matrices=False)
    return (U @ Vt).float()

def get_layer_idxs(n_blocks):
    return [
        max(1, round(n_blocks * 0.25)),
        max(2, round(n_blocks * 0.50)),
        max(3, round(n_blocks * 0.75)),
    ]

log(f"Pass A: Calibrating PCA + Generalized Procrustes across 3 LLMs on {N_CAL_SEQS} seqs (0 backprop)...")
cal_x = tr_x[:N_CAL_SEQS]
teacher_meta = []
cal_centered = [[] for _ in range(N_STAGES)]
val_centered = [[] for _ in range(N_STAGES)]
teacher_samples = []

for short_name, repo in TEACHER_SPECS:
    mdl = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float16).to(DEVICE).eval()
    n_params = sum(p.numel() for p in mdl.parameters())
    l_idxs = get_layer_idxs(mdl.config.num_hidden_layers)

    # Test PPL
    nll_s, tok_c = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(te_x), 32):
            xb, yb = te_x[i:i+32].to(DEVICE), te_y[i:i+32].to(DEVICE)
            logits = mdl(xb).logits.float()
            nll_s += F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), yb.reshape(-1), reduction="sum").item()
            tok_c += yb.numel()
    ppl = math.exp(nll_s / tok_c)

    if short_name == "GPT2-Med":
        for pr in ["The meaning of cloth in human history", "In the middle of the night, the", "Modern science has shown that"]:
            inp = tokenizer.encode(pr, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                g_ids = mdl.generate(inp, max_new_tokens=28, do_sample=False, pad_token_id=tokenizer.eos_token_id)
            teacher_samples.append(tokenizer.decode(g_ids[0], skip_special_tokens=True))

    def grab_raw(x_all):
        buf = [[] for _ in range(N_STAGES)]
        with torch.no_grad():
            for i in range(0, len(x_all), 32):
                hs = mdl(x_all[i:i+32].to(DEVICE), output_hidden_states=True).hidden_states
                for li, hi in enumerate(l_idxs):
                    buf[li].append(hs[hi].half().cpu())
        return [torch.cat(b, 0) for b in buf]

    raw_cal = grab_raw(cal_x)
    raw_val = grab_raw(va_x)

    pca_mus, pca_projs, tok_means, tok_rmss = [], [], [], []
    for l in range(N_STAGES):
        C = raw_cal[l].shape[-1]
        sub = raw_cal[l].reshape(-1, C)[::8].to(DEVICE, dtype=torch.float64)
        mu = sub.mean(dim=0, keepdim=True)
        Xc = sub - mu
        cov = (Xc.T @ Xc) / max(len(Xc) - 1, 1)
        _, evecs = torch.linalg.eigh(cov)
        proj = evecs[:, -D_MODEL:].flip(1).float()
        mu_f = mu.float()

        def apply_ln(T):
            outs = []
            for i in range(0, len(T), 64):
                xb = T[i:i+64].to(DEVICE, dtype=torch.float32)
                outs.append(F.layer_norm((xb - mu_f) @ proj, (D_MODEL,)).cpu())
            return torch.cat(outs, 0)

        zc = apply_ln(raw_cal[l])
        zv = apply_ln(raw_val[l])
        tm = zc.mean(dim=(0, 1), keepdim=True)
        zc = zc - tm; zv = zv - tm
        rms = zc.pow(2).mean().sqrt().clamp(min=1e-5)

        cal_centered[l].append((zc / rms).half())
        val_centered[l].append((zv / rms).half())
        pca_mus.append(mu_f.cpu()); pca_projs.append(proj.cpu())
        tok_means.append(tm.cpu()); tok_rmss.append(float(rms.item()))

    del mdl, raw_cal, raw_val
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    teacher_meta.append({
        "name": short_name, "repo": repo, "params": n_params, "ppl": ppl, "l_idxs": l_idxs,
        "pca_mus": pca_mus, "pca_projs": pca_projs, "tok_means": tok_means, "tok_rmss": tok_rmss,
    })
    log(f"  Calibrated {short_name:<12} ({n_params:>11,} params) | Test PPL = {ppl:6.2f}")

# Fit Generalized Orthogonal Procrustes rotations Q_m per stage (0 backprop)
M_TEACHERS = len(TEACHER_SPECS)
off_diag = ~np.eye(M_TEACHERS, dtype=bool)
procrustes_Qs = [[None] * M_TEACHERS for _ in range(N_STAGES)]
sim_before_l, sim_after_l = [], []

def pairwise_cos(mats):
    mat = np.zeros((M_TEACHERS, M_TEACHERS))
    for i in range(M_TEACHERS):
        for j in range(M_TEACHERS):
            mat[i, j] = F.cosine_similarity(mats[i], mats[j], dim=-1).mean().item()
    return mat

for l in range(N_STAGES):
    sub_c = [t.reshape(-1, D_MODEL)[::8].to(DEVICE, dtype=torch.float32) for t in cal_centered[l]]
    va_fl = [v.reshape(-1, D_MODEL).to(DEVICE, dtype=torch.float32) for v in val_centered[l]]
    sb = pairwise_cos(va_fl)

    cons = sub_c[0].clone()
    Qs = [torch.eye(D_MODEL, device=DEVICE) for _ in range(M_TEACHERS)]
    for _ in range(6):
        acc = torch.zeros_like(cons)
        for m in range(M_TEACHERS):
            Q = orthogonal_procrustes(sub_c[m], cons)
            Qs[m] = Q
            acc += sub_c[m] @ Q
        cons = acc / M_TEACHERS
        cons = cons - cons.mean(dim=0, keepdim=True)
        cons = cons / cons.pow(2).mean().sqrt().clamp(min=1e-5)

    sa = pairwise_cos([va_fl[m] @ Qs[m] for m in range(M_TEACHERS)])
    sim_before_l.append(sb); sim_after_l.append(sa)
    for m in range(M_TEACHERS):
        procrustes_Qs[l][m] = Qs[m].cpu()
    log(f"  Centered Depth {l+1}/3 ({[25,50,75][l]}%) cross-LLM cosine: BEFORE = {sb[off_diag].mean():.3f} -> AFTER = {sa[off_diag].mean():.3f}")

del cal_centered, val_centered
gc.collect()

# ------------------------------------------------------------------------------
# 4. Pass B (Streaming Accumulation): Build 2.1M-Token Consensus in <4 GB CPU RAM!
# ------------------------------------------------------------------------------
log(f"Pass B: Streaming all {tr_x.numel():,} tokens through 3 LLMs into 3 consensus buffers (1 teacher at a time)...")
cons_tr_layers = [torch.zeros(N_TRAIN_SEQS, SEQ_LEN, D_MODEL, dtype=torch.float16) for _ in range(N_STAGES)]
cons_va_layers = [torch.zeros(va_x.shape[0], SEQ_LEN, D_MODEL, dtype=torch.float16) for _ in range(N_STAGES)]

for m, tm_info in enumerate(teacher_meta):
    t_m = time.time()
    mdl = AutoModelForCausalLM.from_pretrained(tm_info["repo"], dtype=torch.float16).to(DEVICE).eval()
    l_idxs = tm_info["l_idxs"]
    mus   = [x.to(DEVICE) for x in tm_info["pca_mus"]]
    projs = [x.to(DEVICE) for x in tm_info["pca_projs"]]
    tmeans = [x.to(DEVICE) for x in tm_info["tok_means"]]
    trmss  = tm_info["tok_rmss"]
    Qs_m   = [procrustes_Qs[l][m].to(DEVICE) for l in range(N_STAGES)]

    @torch.no_grad()
    def stream_accumulate(x_all, out_bufs):
        for i in range(0, len(x_all), 64):
            xb = x_all[i:i+64].to(DEVICE)
            hs = mdl(xb, output_hidden_states=True).hidden_states
            for l, hi in enumerate(l_idxs):
                z = F.layer_norm((hs[hi].float() - mus[l]) @ projs[l], (D_MODEL,))
                z = ((z - tmeans[l]) / trmss[l]) @ Qs_m[l]
                out_bufs[l][i:i+64].add_((z / M_TEACHERS).half().cpu())

    stream_accumulate(tr_x, cons_tr_layers)
    stream_accumulate(va_x, cons_va_layers)

    del mdl, mus, projs, tmeans, Qs_m
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log(f"  Streamed {tm_info['name']:<12} in {time.time() - t_m:.1f}s & unloaded from VRAM")

# Finalize unit-RMS zero-mean scaling on consensus buffers (in-place to keep RAM low)
for l in range(N_STAGES):
    sub = cons_tr_layers[l][::8].float()
    mu_c = sub.mean(dim=(0, 1), keepdim=True)
    rms_c = (sub - mu_c).pow(2).mean().sqrt().clamp(min=1e-5)
    for i in range(0, N_TRAIN_SEQS, 512):
        cons_tr_layers[l][i:i+512] = ((cons_tr_layers[l][i:i+512].float() - mu_c) / rms_c).half()
    cons_va_layers[l] = ((cons_va_layers[l].float() - mu_c) / rms_c).half()

log("All 3 teachers permanently deleted from VRAM. Consensus Knowledge Space ready!")

# ------------------------------------------------------------------------------
# 5. Deep Non-Transformer Student: 8-Layer TinyGatedRecurrentLM (0 Attention, 0 Copied)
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

class DeepGatedRecurrentLM(nn.Module):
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
def eval_stage_r2(model, s_idx, shuffled=False):
    model.eval()
    end_blk = (s_idx + 1) * BLOCKS_PER_STAGE
    sse, sy, sy2, nel = 0.0, 0.0, 0.0, 0
    for i in range(0, len(va_x), 32):
        xb = va_x[i:i+32].to(DEVICE)
        yb = cons_va_layers[s_idx][i:i+32].to(DEVICE, dtype=torch.float32)
        if shuffled:
            yb = yb.roll(shifts=1, dims=0)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            h = model.tok_emb(xb)
            for j in range(end_blk):
                h = model.blocks[j](h)
            pred = h.float()
        sse += (yb - pred).pow(2).sum().item()
        sy  += yb.sum().item()
        sy2 += yb.pow(2).sum().item()
        nel += yb.numel()
    return 1.0 - sse / max(sy2 - (sy ** 2) / nel, 1e-12)

# ------------------------------------------------------------------------------
# 6. Stage-Local Core + Adapter Trainer (0 Global BP, IDENTICAL N_CHUNKS=4!)
# ------------------------------------------------------------------------------
def train_stage_local_llm(base_model, shuffle_targets=False, label="local_ra"):
    model = copy.deepcopy(base_model).to(DEVICE)
    for p in model.parameters():
        p.requires_grad_(False)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0

    t_s = time.time()
    rng = torch.Generator().manual_seed(SEED + (999 if shuffle_targets else 777))
    stage_r2s = []

    # ---- Stages 0..2: Train 2-block local stages (0 gradient across stages!) ----
    for s_idx in range(N_STAGES):
        model.train()
        b_start = s_idx * BLOCKS_PER_STAGE
        b_end   = b_start + BLOCKS_PER_STAGE
        active = []
        if s_idx == 0:
            active += list(model.tok_emb.parameters())
        for j in range(b_start, b_end):
            active += list(model.blocks[j].parameters())
        for p in active:
            p.requires_grad_(True)

        opt = torch.optim.AdamW(active, lr=LR_LOCAL, weight_decay=1e-2)
        scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

        for step in range(1, LOCAL_STAGE_STEPS + 1):
            lr = LR_LOCAL * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / LOCAL_STAGE_STEPS)))
            for pg in opt.param_groups:
                pg["lr"] = lr

            idx = torch.randint(0, N_TRAIN_SEQS, (BATCH_SIZE,), generator=rng)
            xb = tr_x[idx].to(DEVICE)
            target = cons_tr_layers[s_idx][idx].to(DEVICE, dtype=torch.float32)
            if shuffle_targets:
                target = target[torch.randperm(BATCH_SIZE, device=DEVICE)]

            if s_idx > 0:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                    h_in = model.tok_emb(xb)
                    for prev in range(b_start):
                        h_in = model.blocks[prev](h_in)
                h_in = h_in.detach()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                h = model.tok_emb(xb) if s_idx == 0 else h_in
                for j in range(b_start, b_end):
                    h = model.blocks[j](h)
                h_f = h.float()
                loss = F.mse_loss(h_f, target) + 0.5 * (1.0 - F.cosine_similarity(h_f, target, dim=-1).mean())

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(active, 1.0)
            scaler.step(opt)
            scaler.update()

        for p in active:
            p.requires_grad_(False)
        del opt, scaler

        r2 = eval_stage_r2(model, s_idx, shuffled=shuffle_targets)
        stage_r2s.append(round(r2, 3))
        log(f"  [{label}] Core Stage {s_idx} (Blocks {b_start}-{b_end-1}, 0 global BP) | val R2 = {r2:.3f}")

    # ---- Adapter Stage: Train ONLY Blocks 6..7 + norm_f + lm_head (IDENTICAL N_CHUNKS=4!) ----
    model.train()
    adapter_params = (
        list(model.blocks[N_CORE_BLOCKS].parameters())
        + list(model.blocks[N_CORE_BLOCKS + 1].parameters())
        + list(model.norm_f.parameters())
        + list(model.lm_head.parameters())
    )
    for p in adapter_params:
        p.requires_grad_(True)

    opt_a = torch.optim.AdamW(adapter_params, lr=LR_ADAPTER, weight_decay=1e-2)
    scaler_a = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
    cb = BATCH_SIZE // N_CHUNKS

    for step in range(1, ADAPTER_STEPS + 1):
        model.train()
        lr = LR_ADAPTER * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / ADAPTER_STEPS)))
        for pg in opt_a.param_groups:
            pg["lr"] = lr

        idx = torch.randint(0, N_TRAIN_SEQS, (BATCH_SIZE,), generator=rng)
        xb = tr_x[idx].to(DEVICE)
        yb = tr_y[idx].to(DEVICE)

        opt_a.zero_grad(set_to_none=True)
        for c in range(N_CHUNKS):
            s, e = c * cb, (c + 1) * cb
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                h = model.tok_emb(xb[s:e])
                for j in range(N_CORE_BLOCKS):
                    h = model.blocks[j](h)
            h = h.detach()
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                h = model.blocks[N_CORE_BLOCKS](h)
                h = model.blocks[N_CORE_BLOCKS + 1](h)
                logits = model.lm_head(model.norm_f(h))
                loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), yb[s:e].reshape(-1)) / N_CHUNKS
            scaler_a.scale(loss).backward()

        scaler_a.unscale_(opt_a)
        torch.nn.utils.clip_grad_norm_(adapter_params, 1.0)
        scaler_a.step(opt_a)
        scaler_a.update()

        if step == 600:
            p600, a600 = eval_lm_ppl_and_acc(model, te_x, te_y)
            log(f"  [{label}] Adapter Step  600/{ADAPTER_STEPS} | Test PPL={p600:.2f} | Acc={a600:.2f}%")

    for p in adapter_params:
        p.requires_grad_(False)
    peak_mb = ((torch.cuda.max_memory_allocated() - base_mem) / 1e6) if torch.cuda.is_available() else 0.0
    elapsed = time.time() - t_s
    del opt_a, scaler_a
    gc.collect()
    ppl, acc = eval_lm_ppl_and_acc(model, te_x, te_y)
    log(f"  [{label}] Done in {elapsed:.1f}s | Test PPL={ppl:.2f} | Acc={acc:.2f}% | Pure Student VRAM Δ={peak_mb:.1f} MB")
    return model, stage_r2s, elapsed, peak_mb

# ------------------------------------------------------------------------------
# 7. Full 8-Layer E2E Backprop Trainer (IDENTICAL N_CHUNKS=4 -> 100% Fair VRAM!)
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
    cb = BATCH_SIZE // N_CHUNKS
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
        for c in range(N_CHUNKS):
            s, e = c * cb, (c + 1) * cb
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                logits = model(xb[s:e])
                loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), yb[s:e].reshape(-1)) / N_CHUNKS
            scaler.scale(loss).backward()

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step == 600 and n_steps > 600:
            p600, a600 = eval_lm_ppl_and_acc(model, te_x, te_y)
            log(f"  [{label}] Step  600/{n_steps} | Test PPL={p600:.2f} | Acc={a600:.2f}%")

    peak_mb = ((torch.cuda.max_memory_allocated() - base_mem) / 1e6) if torch.cuda.is_available() else 0.0
    elapsed = time.time() - t_s
    del opt, scaler
    gc.collect()
    ppl, acc = eval_lm_ppl_and_acc(model, te_x, te_y)
    log(f"  [{label}] Done in {elapsed:.1f}s | Test PPL={ppl:.2f} | Acc={acc:.2f}% | Pure Student VRAM Δ={peak_mb:.1f} MB")
    return model, elapsed, peak_mb

# ------------------------------------------------------------------------------
# 8. Run All 4 Arms + Reload Check + Sampled Text Continuations
# ------------------------------------------------------------------------------
torch.manual_seed(SEED + 77)
base_lm = DeepGatedRecurrentLM()
student_params = sum(p.numel() for p in base_lm.parameters())
core_params = sum(p.numel() for p in base_lm.blocks.parameters())
log(f"Student 8-Layer DeepGatedRecurrentLM: {student_params:,} total params ({core_params:,} recurrent core, 0 attention, 0 copied)")

log("--- Arm 1: Full 8-Layer E2E Backprop From Scratch (1,200 steps, 4-chunk CE) ---")
m_e2e, t_e2e, mem_e2e = train_e2e_llm(base_lm, E2E_STEPS, LR_E2E, label="e2e_from_scratch")

log("--- Arm 2: Stage-Local Shuffled Control (0 Global BP, 4-chunk CE) ---")
m_shuf, r2_shuf, t_shuf, mem_shuf = train_stage_local_llm(base_lm, shuffle_targets=True, label="local_ra_shuffled")

log("--- Arm 3: Stage-Local 3-LLM Consensus (0 Global BP, 4-chunk CE) ---")
m_local, r2_local, t_local, mem_local = train_stage_local_llm(base_lm, shuffle_targets=False, label="local_ra_zero_global_bp")

log("--- Arm 4: Stage-Local 3-LLM Consensus + 200-Step Light Polish (1/6th E2E budget) ---")
m_polish, t_polish, mem_polish = train_e2e_llm(m_local, POLISH_STEPS, LR_POLISH, label="local_ra_plus_polish")

del base_lm
gc.collect()

@torch.no_grad()
def generate_sampled(model, prompt, max_new=30, temp=0.75, top_k=40, rep_pen=1.18):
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
    ("e2e_from_scratch",        m_e2e,    t_e2e,              mem_e2e,    "Full 8L E2E (4-chunk CE)"),
    ("local_ra_shuffled",       m_shuf,   t_shuf,             mem_shuf,   "0 Global BP (Shuffled)"),
    ("local_ra_zero_global_bp", m_local,  t_local,            mem_local,  "0 Global BP (True 3-LLM)"),
    ("local_ra_plus_polish",    m_polish, t_local + t_polish, mem_polish, "0 Global BP + 200 Polish"),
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
    reloaded = DeepGatedRecurrentLM().to(DEVICE).eval()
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

# Compute exact NLL transfer % vs GPT2-124M and vs E2E
nll_shuf  = math.log(results["local_ra_shuffled"]["test_ppl"])
nll_local = math.log(results["local_ra_zero_global_bp"]["test_ppl"])
nll_pol   = math.log(results["local_ra_plus_polish"]["test_ppl"])
nll_e2e   = math.log(results["e2e_from_scratch"]["test_ppl"])
nll_gpt2  = math.log(teacher_meta[0]["ppl"])
pct_vs_e2e  = 100.0 * (nll_shuf - nll_local) / max(nll_shuf - nll_e2e, 1e-6)
pct_vs_gpt2 = 100.0 * (nll_shuf - nll_local) / max(nll_shuf - nll_gpt2, 1e-6)
pct_pol_gpt2 = 100.0 * (nll_shuf - nll_pol) / max(nll_shuf - nll_gpt2, 1e-6)

# ------------------------------------------------------------------------------
# 9. Summary Table & Continuations
# ------------------------------------------------------------------------------
print("\n" + "=" * 108)
print("RA-23 REPORT: 2.1M-TOKEN 8-LAYER NON-TRANSFORMER RECURRENT LM (IDENTICAL 4-CHUNK CE | 0 GLOBAL BP)")
print("=" * 108)
print("Teachers (50,257 BPE): " + " | ".join(f"{t['name']} (PPL {t['ppl']:.1f})" for t in teacher_meta))
print(f"Student: 8-Layer DeepGatedRecurrentLM ({student_params:,} params, {core_params:,} core, 0 attn, 0 copied, reload {max_reload_diff:.2e})")
print("Centered Procrustes Cosine (25%/50%/75%): " + " | ".join(
    f"L{l+1}: {sim_before_l[l][off_diag].mean():.2f}->{sim_after_l[l][off_diag].mean():.2f}" for l in range(N_STAGES)
))
print(f"Stage-Local Val R2 (0 Global BP) -> Shuffled: {r2_shuf} | True 3-LLM Consensus: {r2_local}")
print("-" * 108)
print(f"{'Arm':<25} | {'Training Mode':<25} | {'Time':>6} | {'VRAM Δ':>8} | {'Test PPL':>9} | {'Next-Tok Acc':>12}")
print("-" * 108)
for name, *_ in ARMS:
    r = results[name]
    print(f"{name:<25} | {r['mode']:<25} | {r['time_s']:5.1f}s | {r['vram_delta_mb']:6.1f}MB | {r['test_ppl']:9.2f} | {r['next_tok_acc']:11.2f}%")
print("-" * 108)
print(f"NLL Transfer (0 Global BP): {pct_vs_e2e:.1f}% of E2E gap | {pct_vs_gpt2:.1f}% of GPT2-124M gap (+200 polish: {pct_pol_gpt2:.1f}%)")
print("=" * 108)

print("\n--- SAMPLE CONTINUATIONS (Teacher-Free Reloaded 8-Layer Recurrent Students) ---")
for idx_p, pr in enumerate(PROMPTS):
    print(f"\nPrompt {idx_p+1}: \"{pr}\"")
    print(f"  [GPT2-Med Teacher]      : {teacher_samples[idx_p]!r}")
    for name, *_ in ARMS:
        print(f"  [{name:<22}]: {results[name]['samples'][idx_p]!r}")

# ------------------------------------------------------------------------------
# 10. Visual Diagnostic Plot
# ------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.3), dpi=130)

xb = np.arange(N_STAGES)
axes[0].bar(xb - 0.18, r2_shuf,  width=0.35, color="#e63946", label="Shuffled (0 Global BP)")
axes[0].bar(xb + 0.18, r2_local, width=0.35, color="#06d6a0", label="True 3-LLM Consensus (0 Global BP)")
axes[0].set_xticks(xb); axes[0].set_xticklabels(["Stage 0\n(Blk 0-1, 25%)", "Stage 1\n(Blk 2-3, 50%)", "Stage 2\n(Blk 4-5, 75%)"])
axes[0].set_ylim(-0.05, 1.05)
axes[0].set_ylabel("Held-Out Centered State R²")
axes[0].set_title("8-Layer Recurrent Core R²\n(2.1M Tokens, 0 Global BP)", fontweight="bold")
axes[0].grid(axis="y", alpha=0.25); axes[0].legend(fontsize=8.5)

short_lbls = ["8L E2E Scratch\n(1200 steps)", "Local Shuf\n(0 Global BP)", "Local RA True\n(0 Global BP)", "Local RA +\n200 Polish"]
ppls = [results[n]["test_ppl"] for n, *_ in ARMS]
cols_b = ["#5c677d", "#e63946", "#f4a261", "#06d6a0"]
bars = axes[1].bar(short_lbls, ppls, color=cols_b, width=0.55)
for b, v in zip(bars, ppls):
    axes[1].text(b.get_x() + b.get_width()/2, v * 1.03, f"{v:.1f}", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
axes[1].set_yscale("log")
axes[1].set_ylabel("WikiText-2 Test Perplexity (Lower is Better)")
axes[1].set_title("Held-Out PPL (2.1M Tokens)\nTeacher-Free 8L Recurrent LM", fontweight="bold")
axes[1].grid(axis="y", alpha=0.25)

vrams = [results[n]["vram_delta_mb"] for n, *_ in ARMS]
bars2 = axes[2].bar(short_lbls, vrams, color=cols_b, width=0.55)
for b, v in zip(bars2, vrams):
    axes[2].text(b.get_x() + b.get_width()/2, v + 25, f"{v:.0f} MB", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
axes[2].set_ylim(0, max(vrams) * 1.24)
axes[2].set_ylabel("Pure Student Peak VRAM Delta (MB)")
axes[2].set_title("Apples-to-Apples Peak VRAM\n(IDENTICAL 4-Chunk CE, 0 Teachers)", fontweight="bold")
axes[2].grid(axis="y", alpha=0.25)

fig.suptitle("RA-23: 2.1M-Token 8-Layer Non-Transformer Assimilation (3-LLM Procrustes, 0 Global BP)", fontsize=13.5, fontweight="bold", y=1.02)
plt.tight_layout()
report_path = OUT_DIR / "ra23_report.png"
fig.savefig(report_path, bbox_inches="tight")
plt.close(fig)

with open(OUT_DIR / "ra23_metrics.json", "w") as f:
    json.dump({
        "tokens": int(tr_x.numel()),
        "teachers": [{"name": t["name"], "params": t["params"], "ppl": round(t["ppl"], 2)} for t in teacher_meta],
        "student_params": student_params, "core_params": core_params,
        "max_reload_diff": max_reload_diff,
        "r2_shuf": r2_shuf, "r2_local": r2_local,
        "pct_vs_e2e": round(pct_vs_e2e, 2), "pct_vs_gpt2": round(pct_vs_gpt2, 2),
        "results": results,
    }, f, indent=2)

zip_path = OUT_DIR / "RA23-results.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write(report_path, arcname="ra23_report.png")
    zf.write(OUT_DIR / "ra23_metrics.json", arcname="ra23_metrics.json")

log(f"Saved report & ZIP to {zip_path}")
display(IPyImage(filename=str(report_path)))
