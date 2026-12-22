# ==============================================================================
# RA-24: Ultra-Low-VRAM Non-Transformer LLM Assimilation (0 Global Backprop)
#        Token-Sliced Linear+CE + Stage-at-a-Time Residency + Factored lm_head
#        + Honest O(1) vs O(L) Depth Scaling Benchmark (L = 8, 16, 24, 32)
#
# Teachers (3 distinct pretrained Transformers, SAME 50,257 GPT-2 BPE tokenizer):
#   1. openai-community/gpt2        (124M, OpenAI WebText)
#   2. EleutherAI/gpt-neo-125m      (125M, EleutherAI The Pile)
#   3. openai-community/gpt2-medium (355M, OpenAI WebText, 24 layers)
#
# Student (genuinely different architecture):
#   8-Layer DeepGatedRecurrentLM (D=256, 33.37M params, 0 attention, 0 copied)
#
# Key VRAM Reductions vs RA-23 (2,456.4 MB -> target < 400-500 MB!):
#   1. Exact Token-Sliced Linear + Cross-Entropy (zero [B,T,50257] allocation!)
#      -> Processes 128 (or 64) tokens at a time with exact gradient accumulation.
#   2. Stage-at-a-Time GPU Residency: lm_head & inactive stages sit off-grad / CPU
#      during Core Stages; only active stage weights + optimizer exist on GPU.
#   3. Factored / Low-Memory Adam (Adafactor-style row/col second moments) on the
#      12.87M-param lm_head in the extreme low-VRAM arm (eliminates full m & v!).
#   4. Clean ABSOLUTE Peak VRAM tracking (zero base_mem reset artifact!).
#   5. Part B: Depth Scaling Stress Test (L=8,16,24,32) proving flat O(1) vs O(L).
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
SEED = 2400
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/kaggle/working/RA24_run") if Path("/kaggle/working").exists() else Path("./RA24_run")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TEACHER_SPECS = [
    ("GPT2-124M",   "openai-community/gpt2"),
    ("GPTNeo-125M", "EleutherAI/gpt-neo-125m"),
    ("GPT2-Med",    "openai-community/gpt2-medium"),
]

SEQ_LEN           = 128
N_TRAIN_SEQS      = 16384  # 2,097,152 tokens (exact RA-23 benchmark)
N_CAL_SEQS        = 1536
N_VAL_SEQS        = 256
N_TEST_SEQS       = 256

D_MODEL           = 256
N_STAGES          = 3      # 25%, 50%, 75% middle core
BLOCKS_PER_STAGE  = 2      # 6 core layers total
N_CORE_BLOCKS     = N_STAGES * BLOCKS_PER_STAGE
N_ADAPTER_BLOCKS  = 2      # Blocks 6 & 7
N_TOTAL_LAYERS    = N_CORE_BLOCKS + N_ADAPTER_BLOCKS  # 8 layers

BATCH_SIZE        = 32     # effective batch size (identical across all arms)
LOCAL_STAGE_STEPS = 450
ADAPTER_STEPS     = 1200
E2E_STEPS         = 1200

LR_LOCAL          = 2.5e-3
LR_ADAPTER        = 2e-3
LR_E2E            = 1.8e-3

RA23_REF_VRAM_MB  = 2456.4
RA23_REF_E2E_MB   = 2598.8
RA23_REF_PPL      = 175.73

log(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | PyTorch {torch.__version__}")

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
# 2. Shared Tokenizer Verification & 2.1M-Token WikiText-2 Load
# ------------------------------------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(TEACHER_SPECS[0][1])
VOCAB_SIZE = tokenizer.vocab_size
probe_text = "The meaning of cloth in human history never changes across languages."
ref_ids = tokenizer.encode(probe_text)
for short_name, repo in TEACHER_SPECS[1:]:
    tk_other = AutoTokenizer.from_pretrained(repo)
    assert tk_other.vocab_size == VOCAB_SIZE
    assert tk_other.encode(probe_text) == ref_ids
log(f"Verified shared GPT-2 BPE tokenizer (vocab={VOCAB_SIZE}) across all 3 LLMs.")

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
log(f"Packed WikiText-2: train={tuple(tr_x.shape)} ({tr_x.numel():,} tokens), val={tuple(va_x.shape)}, test={tuple(te_x.shape)}")

# ------------------------------------------------------------------------------
# 3. Pass A: Mean-Centered PCA + Generalized Orthogonal Procrustes (0 BP)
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

t_teacher_start = time.time()
cal_x = tr_x[:N_CAL_SEQS]
teacher_meta = []
cal_centered = [[] for _ in range(N_STAGES)]
val_centered = [[] for _ in range(N_STAGES)]

for short_name, repo in TEACHER_SPECS:
    mdl = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float16).to(DEVICE).eval()
    l_idxs = get_layer_idxs(mdl.config.num_hidden_layers)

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
    hard_reset_cuda()
    teacher_meta.append({
        "name": short_name, "repo": repo, "l_idxs": l_idxs,
        "pca_mus": pca_mus, "pca_projs": pca_projs, "tok_means": tok_means, "tok_rmss": tok_rmss,
    })
    log(f"  Pass A calibrated {short_name:<12}")

M_TEACHERS = len(TEACHER_SPECS)
off_diag = ~np.eye(M_TEACHERS, dtype=bool)
procrustes_Qs = [[None] * M_TEACHERS for _ in range(N_STAGES)]
cos_summary = []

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
    for m in range(M_TEACHERS):
        procrustes_Qs[l][m] = Qs[m].cpu()
    b_val, a_val = float(sb[off_diag].mean()), float(sa[off_diag].mean())
    cos_summary.append((round(b_val, 3), round(a_val, 3)))
    log(f"  Centered Depth {l+1}/3 ({[25,50,75][l]}%) cosine: {b_val:.3f} -> {a_val:.3f}")

del cal_centered, val_centered
gc.collect()

# ------------------------------------------------------------------------------
# 4. Pass B: Stream 2.1M Tokens Through 3 Teachers -> CPU FP16 Consensus Buffers
# ------------------------------------------------------------------------------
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
    hard_reset_cuda()
    log(f"  Pass B streamed {tm_info['name']:<12} in {time.time() - t_m:.1f}s & deleted")

for l in range(N_STAGES):
    sub = cons_tr_layers[l][::8].float()
    mu_c = sub.mean(dim=(0, 1), keepdim=True)
    rms_c = (sub - mu_c).pow(2).mean().sqrt().clamp(min=1e-5)
    for i in range(0, N_TRAIN_SEQS, 512):
        cons_tr_layers[l][i:i+512] = ((cons_tr_layers[l][i:i+512].float() - mu_c) / rms_c).half()
    cons_va_layers[l] = ((cons_va_layers[l].float() - mu_c) / rms_c).half()

teacher_prep_s = time.time() - t_teacher_start
log(f"All 3 teachers permanently deleted! Offline prep took {teacher_prep_s:.1f}s.")

# ------------------------------------------------------------------------------
# 5. Student Architecture + Exact Token-Sliced Linear CE + Factored lm_head Opt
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

def token_sliced_ce_backward(h_normed, targets, lm_head, slice_tokens=128, loss_scale=1.0, grad_scaler=None):
    """
    Mathematically EXACT Cross-Entropy backward without ever materializing [B*T, V]!
    Only [slice_tokens, V] exists in VRAM at once (~12-25 MB instead of 1,500+ MB).
    """
    h_flat = h_normed.reshape(-1, h_normed.shape[-1])
    y_flat = targets.reshape(-1)
    n_tok = h_flat.shape[0]
    h_det = h_flat.detach().requires_grad_(True)

    for i in range(0, n_tok, slice_tokens):
        hs = h_det[i:i+slice_tokens]
        ys = y_flat[i:i+slice_tokens]
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            logits_s = lm_head(hs)
        loss_s = F.cross_entropy(logits_s.float(), ys, reduction="sum") * (loss_scale / n_tok)
        if grad_scaler is not None:
            grad_scaler.scale(loss_s).backward()
        else:
            loss_s.backward()

    # Chain exact accumulated gradient back into h_normed (already scaled if grad_scaler used)
    h_flat.backward(h_det.grad)

class FactoredRMSpropAdam:
    """
    Ultra-low-memory Adafactor-style optimizer for large 2D lm_head [V, D]:
    Stores ONLY row (V,) + col (D,) second-moment vectors (~200 KB) instead of
    full FP32 m & v matrices (~103 MB) -> 500x smaller optimizer state!
    """
    def __init__(self, param, lr=2e-3, beta2=0.999, eps=1e-8, weight_decay=1e-2):
        self.param = param
        self.lr = lr
        self.beta2 = beta2
        self.eps = eps
        self.wd = weight_decay
        self.v_row = torch.zeros(param.shape[0], device=param.device, dtype=torch.float32)
        self.v_col = torch.zeros(param.shape[1], device=param.device, dtype=torch.float32)
        self.step_num = 0

    @torch.no_grad()
    def step(self):
        if self.param.grad is None:
            return
        self.step_num += 1
        g = self.param.grad.float()
        g2 = g.pow(2) + 1e-30
        self.v_row.mul_(self.beta2).add_(g2.mean(dim=1), alpha=1.0 - self.beta2)
        self.v_col.mul_(self.beta2).add_(g2.mean(dim=0), alpha=1.0 - self.beta2)
        bc = 1.0 - self.beta2 ** self.step_num
        r = self.v_row / bc
        c = self.v_col / bc
        denom = (r[:, None] * (c[None, :] / r.mean().clamp(min=1e-12))).sqrt().add_(self.eps)
        update = g / denom
        p = self.param.float()
        if self.wd > 0:
            p.mul_(1.0 - self.lr * self.wd)
        p.add_(update, alpha=-self.lr)
        self.param.copy_(p.to(self.param.dtype))

    @torch.no_grad()
    def zero_grad(self):
        self.param.grad = None

@torch.no_grad()
def eval_lm_ppl_and_acc(model, x_all, y_all, slice_tokens=256):
    model.to(DEVICE).eval()
    nll, correct, total = 0.0, 0, 0
    for i in range(0, len(x_all), 16):
        xb = x_all[i:i+16].to(DEVICE)
        yb = y_all[i:i+16].to(DEVICE).reshape(-1)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            h = model.tok_emb(xb)
            for blk in model.blocks:
                h = blk(h)
            hf = model.norm_f(h).reshape(-1, h.shape[-1])
        for j in range(0, hf.shape[0], slice_tokens):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                logits = model.lm_head(hf[j:j+slice_tokens]).float()
            yj = yb[j:j+slice_tokens]
            nll += F.cross_entropy(logits, yj, reduction="sum").item()
            correct += (logits.argmax(dim=-1) == yj).sum().item()
            total += yj.numel()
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
# 6. Training Arms (STRICT CLEAN ABSOLUTE PEAK VRAM!)
# ------------------------------------------------------------------------------
base_student = DeepGatedRecurrentLM()
n_total_p = sum(p.numel() for p in base_student.parameters())
n_core_p  = sum(sum(p.numel() for p in base_student.blocks[i].parameters()) for i in range(N_CORE_BLOCKS))
log(f"Student DeepGatedRecurrentLM: {n_total_p:,} total params ({n_core_p:,} core, 0 attn, 0 copied)")

def train_e2e_sliced(base_model, micro_bs=8, slice_tokens=128):
    model = copy.deepcopy(base_model)
    hard_reset_cuda()
    model.to(DEVICE).train()

    opt = torch.optim.AdamW(model.parameters(), lr=LR_E2E, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
    rng = torch.Generator().manual_seed(SEED + 101)
    n_micro = BATCH_SIZE // micro_bs

    t_s = time.time()
    for step in range(1, E2E_STEPS + 1):
        lr = LR_E2E * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / E2E_STEPS)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        idx = torch.randint(0, N_TRAIN_SEQS, (BATCH_SIZE,), generator=rng)
        xb = tr_x[idx].to(DEVICE)
        yb = tr_y[idx].to(DEVICE)

        opt.zero_grad(set_to_none=True)
        for c in range(n_micro):
            s, e = c * micro_bs, (c + 1) * micro_bs
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                h = model.tok_emb(xb[s:e])
                for blk in model.blocks:
                    h = blk(h)
                hn = model.norm_f(h)
            token_sliced_ce_backward(hn, yb[s:e], model.lm_head, slice_tokens=slice_tokens,
                                     loss_scale=1.0 / n_micro, grad_scaler=scaler)

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

    peak_mb = peak_vram_mb()
    elapsed = time.time() - t_s
    del opt, scaler
    hard_reset_cuda()
    ppl, acc = eval_lm_ppl_and_acc(model, te_x, te_y)
    log(f"  [e2e_sliced_ce]          {elapsed:6.1f}s | Peak VRAM = {peak_mb:6.1f} MB | PPL = {ppl:6.2f} | Acc = {acc:.2f}%")
    model.cpu()
    del model
    hard_reset_cuda()
    return {"time": elapsed, "peak_vram_mb": peak_mb, "ppl": ppl, "acc": acc}

def train_stage_local_ultra_low(base_model, shuffle_targets=False, factored_lm_head=False,
                                micro_bs=8, slice_tokens=128, label="local_ra"):
    model = copy.deepcopy(base_model).cpu()
    for p in model.parameters():
        p.requires_grad_(False)

    hard_reset_cuda()
    t_s = time.time()
    rng = torch.Generator().manual_seed(SEED + (999 if shuffle_targets else 777))
    stage_r2s = []
    stage_peaks = []
    n_micro = BATCH_SIZE // micro_bs

    # ---- Core Stages 0..2: ONLY tok_emb + Blocks 0..b_end on GPU (lm_head stays on CPU!) ----
    model.tok_emb.to(DEVICE)
    for s_idx in range(N_STAGES):
        b_start = s_idx * BLOCKS_PER_STAGE
        b_end   = b_start + BLOCKS_PER_STAGE
        for j in range(b_start, b_end):
            model.blocks[j].to(DEVICE)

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
            model.train()
            lr = LR_LOCAL * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / LOCAL_STAGE_STEPS)))
            for pg in opt.param_groups:
                pg["lr"] = lr

            idx = torch.randint(0, N_TRAIN_SEQS, (BATCH_SIZE,), generator=rng)
            xb = tr_x[idx].to(DEVICE)
            tgt = cons_tr_layers[s_idx][idx].to(DEVICE, dtype=torch.float32)
            if shuffle_targets:
                tgt = tgt[torch.randperm(BATCH_SIZE, device=DEVICE)]

            opt.zero_grad(set_to_none=True)
            for c in range(n_micro):
                s, e = c * micro_bs, (c + 1) * micro_bs
                if s_idx > 0:
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                        h_in = model.tok_emb(xb[s:e])
                        for prev in range(b_start):
                            h_in = model.blocks[prev](h_in)
                    h_in = h_in.detach()
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                    h = model.tok_emb(xb[s:e]) if s_idx == 0 else h_in
                    for j in range(b_start, b_end):
                        h = model.blocks[j](h)
                    hf = h.float()
                    loss = (F.mse_loss(hf, tgt[s:e]) + 0.5 * (1.0 - F.cosine_similarity(hf, tgt[s:e], dim=-1).mean())) / n_micro
                scaler.scale(loss).backward()

            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(active, 1.0)
            scaler.step(opt)
            scaler.update()

        stage_peaks.append(peak_vram_mb())
        for p in active:
            p.requires_grad_(False)
        del opt, scaler
        gc.collect()
        r2 = eval_stage_r2(model, s_idx, shuffled=shuffle_targets)
        stage_r2s.append(round(r2, 3))
        log(f"    [{label}] Stage {s_idx} (Blocks {b_start}-{b_end-1}) R2={r2:.3f} | stage peak={stage_peaks[-1]:.1f} MB")

    # ---- Adapter Stage: Move Blocks 6..7 + norm_f + lm_head to GPU ----
    for j in range(N_CORE_BLOCKS, N_TOTAL_LAYERS):
        model.blocks[j].to(DEVICE)
    model.norm_f.to(DEVICE)
    model.lm_head.to(DEVICE)
    if factored_lm_head:
        model.lm_head.half()  # FP16 weights (25.7 MB instead of 51.5 MB!)

    body_adapter = (
        list(model.blocks[N_CORE_BLOCKS].parameters())
        + list(model.blocks[N_CORE_BLOCKS + 1].parameters())
        + list(model.norm_f.parameters())
    )
    for p in body_adapter:
        p.requires_grad_(True)
    model.lm_head.weight.requires_grad_(True)

    if factored_lm_head:
        opt_body = torch.optim.AdamW(body_adapter, lr=LR_ADAPTER, weight_decay=1e-2)
        opt_head = FactoredRMSpropAdam(model.lm_head.weight, lr=LR_ADAPTER * 1.25, weight_decay=1e-2)
        scaler_a = None  # clean unscaled FP16 backward on factored head
    else:
        opt_body = torch.optim.AdamW(body_adapter + [model.lm_head.weight], lr=LR_ADAPTER, weight_decay=1e-2)
        opt_head = None
        scaler_a = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    for step in range(1, ADAPTER_STEPS + 1):
        model.train()
        lr = LR_ADAPTER * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / ADAPTER_STEPS)))
        for pg in opt_body.param_groups:
            pg["lr"] = lr
        if opt_head is not None:
            opt_head.lr = lr * 1.25

        idx = torch.randint(0, N_TRAIN_SEQS, (BATCH_SIZE,), generator=rng)
        xb = tr_x[idx].to(DEVICE)
        yb = tr_y[idx].to(DEVICE)

        opt_body.zero_grad(set_to_none=True)
        if opt_head is not None:
            opt_head.zero_grad()

        for c in range(n_micro):
            s, e = c * micro_bs, (c + 1) * micro_bs
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                h = model.tok_emb(xb[s:e])
                for j in range(N_CORE_BLOCKS):
                    h = model.blocks[j](h)
            h = h.detach()
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                h = model.blocks[N_CORE_BLOCKS](h)
                h = model.blocks[N_CORE_BLOCKS + 1](h)
                hn = model.norm_f(h)
            token_sliced_ce_backward(hn, yb[s:e], model.lm_head, slice_tokens=slice_tokens,
                                     loss_scale=1.0 / n_micro, grad_scaler=scaler_a)

        if scaler_a is not None:
            scaler_a.unscale_(opt_body)
            torch.nn.utils.clip_grad_norm_(body_adapter + [model.lm_head.weight], 1.0)
            scaler_a.step(opt_body)
            scaler_a.update()
        else:
            torch.nn.utils.clip_grad_norm_(body_adapter, 1.0)
            opt_body.step()
            opt_head.step()

    peak_mb = peak_vram_mb()
    elapsed = time.time() - t_s
    del opt_body, opt_head, scaler_a
    if factored_lm_head:
        model.lm_head.float()  # restore FP32 for consistent teacher-free eval/save
    hard_reset_cuda()
    ppl, acc = eval_lm_ppl_and_acc(model, te_x, te_y)
    log(f"  [{label:<23}] {elapsed:6.1f}s | Peak VRAM = {peak_mb:6.1f} MB | PPL = {ppl:6.2f} | Acc = {acc:.2f}%")
    return model, {"time": elapsed, "peak_vram_mb": peak_mb, "stage_peaks_mb": stage_peaks,
                   "stage_r2": stage_r2s, "ppl": ppl, "acc": acc}

log("--- Running Part A: Ultra-Low-VRAM RA-24 Benchmark (2.1M tokens, 8L, 0 global BP) ---")
res = {}
res["e2e_sliced_ce"] = train_e2e_sliced(base_student, micro_bs=8, slice_tokens=128)

_, res["local_ra_shuffled"] = train_stage_local_ultra_low(
    base_student, shuffle_targets=True, factored_lm_head=False,
    micro_bs=8, slice_tokens=128, label="local_ra_shuffled"
)

exact_model, res["local_ra_exact_sliced"] = train_stage_local_ultra_low(
    base_student, shuffle_targets=False, factored_lm_head=False,
    micro_bs=8, slice_tokens=128, label="local_ra_exact_sliced"
)

# Teacher-free disk reload verification on exact_model
ckpt_path = OUT_DIR / "ra24_student_teacher_free.pt"
torch.save(exact_model.state_dict(), ckpt_path)
exact_model.eval()
probe_inp = te_x[:2].to(DEVICE)
with torch.no_grad():
    out_orig = exact_model(probe_inp).cpu()
reloaded = DeepGatedRecurrentLM().to(DEVICE).eval()
reloaded.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
with torch.no_grad():
    out_reld = reloaded(probe_inp).cpu()
reload_diff = float((out_orig - out_reld).abs().max().item())
assert reload_diff < 1e-4, f"Reload mismatch: {reload_diff}"
log(f"Verified teacher-free disk reload: max_abs_diff = {reload_diff:.2e}")
exact_model.cpu(); del exact_model, reloaded
hard_reset_cuda()

ext_model, res["local_ra_extreme_low"] = train_stage_local_ultra_low(
    base_student, shuffle_targets=False, factored_lm_head=True,
    micro_bs=4, slice_tokens=64, label="local_ra_extreme_low"
)
ext_model.cpu(); del ext_model, base_student
hard_reset_cuda()

# ------------------------------------------------------------------------------
# 7. Part B: O(1) vs O(L) Depth Scaling Stress Test (L = 8, 16, 24, 32)
# ------------------------------------------------------------------------------
log("--- Running Part B: O(1) vs O(L) Depth Scaling Peak VRAM (D=256, T=256, BS=16, Sliced CE) ---")
SCALE_DEPTHS = [8, 16, 24, 32]
scale_e2e_mb, scale_ra_core_mb, scale_ra_adapter_mb = [], [], []
SYN_BS, SYN_T = 16, 256
syn_x = torch.randint(0, VOCAB_SIZE, (SYN_BS, SYN_T), device=DEVICE)
syn_y = torch.randint(0, VOCAB_SIZE, (SYN_BS, SYN_T), device=DEVICE)
syn_tgt = torch.randn(SYN_BS, SYN_T, D_MODEL, device=DEVICE)

for L in SCALE_DEPTHS:
    # E2E peak VRAM
    hard_reset_cuda()
    m = DeepGatedRecurrentLM(n_layers=L).to(DEVICE).train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            h = m.tok_emb(syn_x)
            for blk in m.blocks:
                h = blk(h)
            hn = m.norm_f(h)
        token_sliced_ce_backward(hn, syn_y, m.lm_head, slice_tokens=128)
        opt.step()
    e2e_mb = peak_vram_mb()
    del m, opt
    hard_reset_cuda()

    # Stage-Local RA (2-block active stage peak VRAM; lm_head stays on CPU!)
    m = DeepGatedRecurrentLM(n_layers=L).cpu()
    for p in m.parameters():
        p.requires_grad_(False)
    m.tok_emb.to(DEVICE)
    for j in range(L - 2):
        m.blocks[j].to(DEVICE)
    active = list(m.blocks[L - 4].parameters()) + list(m.blocks[L - 3].parameters())
    for p in active:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(active, lr=1e-3)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            h = m.tok_emb(syn_x)
            for j in range(L - 4):
                h = m.blocks[j](h)
        h = h.detach()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            h = m.blocks[L - 4](h)
            h = m.blocks[L - 3](h)
            loss = F.mse_loss(h.float(), syn_tgt)
        loss.backward()
        opt.step()
    ra_core_mb = peak_vram_mb()
    for p in active:
        p.requires_grad_(False)
    del opt

    # Stage-Local RA Adapter (last 2 blocks + Factored lm_head peak VRAM)
    m.blocks[L - 2].to(DEVICE); m.blocks[L - 1].to(DEVICE)
    m.norm_f.to(DEVICE); m.lm_head.half().to(DEVICE)
    body = list(m.blocks[L - 2].parameters()) + list(m.blocks[L - 1].parameters()) + list(m.norm_f.parameters())
    for p in body:
        p.requires_grad_(True)
    m.lm_head.weight.requires_grad_(True)
    opt_b = torch.optim.AdamW(body, lr=1e-3)
    opt_h = FactoredRMSpropAdam(m.lm_head.weight, lr=1e-3)
    for _ in range(3):
        opt_b.zero_grad(set_to_none=True); opt_h.zero_grad()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            h = m.tok_emb(syn_x)
            for j in range(L - 2):
                h = m.blocks[j](h)
        h = h.detach()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            hn = m.norm_f(m.blocks[L - 1](m.blocks[L - 2](h)))
        token_sliced_ce_backward(hn, syn_y, m.lm_head, slice_tokens=64)
        opt_b.step(); opt_h.step()
    ra_ad_mb = peak_vram_mb()
    del m, opt_b, opt_h
    hard_reset_cuda()

    scale_e2e_mb.append(round(e2e_mb, 1))
    scale_ra_core_mb.append(round(ra_core_mb, 1))
    scale_ra_adapter_mb.append(round(ra_ad_mb, 1))
    log(f"  Depth L={L:2d} | E2E={e2e_mb:7.1f} MB | RA Core={ra_core_mb:6.1f} MB | RA Adapter={ra_ad_mb:6.1f} MB ({e2e_mb/max(ra_ad_mb,1):.2f}x smaller!)")

# ------------------------------------------------------------------------------
# 8. Final Report, Plot & ZIP Bundle
# ------------------------------------------------------------------------------
print("\n" + "=" * 108)
print("RA-24 REPORT: ULTRA-LOW-VRAM NON-TRANSFORMER LLM ASSIMILATION (EXACT TOKEN-SLICED CE | 0 GLOBAL BP)")
print("=" * 108)
print(f"Offline 3-LLM consensus prep: {teacher_prep_s:.1f}s (reusable across runs) | Reload diff: {reload_diff:.2e}")
print(f"RA-23 Reference Peak VRAM -> E2E: {RA23_REF_E2E_MB:.1f} MB | Local RA: {RA23_REF_VRAM_MB:.1f} MB | PPL: {RA23_REF_PPL:.2f}")
print("-" * 108)
print(f"{'Arm':<25} | {'Student Time':>12} | {'Peak VRAM (Abs)':>15} | {'vs RA-23 RA':>11} | {'Test PPL':>9} | {'Acc':>7}")
print("-" * 108)
for k in ["e2e_sliced_ce", "local_ra_shuffled", "local_ra_exact_sliced", "local_ra_extreme_low"]:
    r = res[k]
    red = f"{RA23_REF_VRAM_MB / max(r['peak_vram_mb'], 1e-6):.2f}x less"
    print(f"{k:<25} | {r['time']:>11.1f}s | {r['peak_vram_mb']:>12.1f} MB | {red:>11} | {r['ppl']:>9.2f} | {r['acc']:>6.2f}%")
print("=" * 108)

fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
fig.suptitle("RA-24: Ultra-Low-VRAM 3-LLM -> Non-Transformer LM (0 Global Backprop)", fontsize=13, fontweight="bold")

# Panel 1: Peak Absolute VRAM vs RA-23
labels_v = ["RA-23\nLocal RA", "RA-24\nE2E Sliced", "RA-24\nRA Exact", "RA-24\nRA Extreme"]
vals_v = [RA23_REF_VRAM_MB, res["e2e_sliced_ce"]["peak_vram_mb"],
          res["local_ra_exact_sliced"]["peak_vram_mb"], res["local_ra_extreme_low"]["peak_vram_mb"]]
cols_v = ["#7f8c8d", "#546e7a", "#f39c12", "#00c896"]
bars = axes[0].bar(labels_v, vals_v, color=cols_v, edgecolor="white")
for b, v in zip(bars, vals_v):
    axes[0].text(b.get_x() + b.get_width()/2, v + 45, f"{v:.0f} MB", ha="center", fontsize=8.5, fontweight="bold")
axes[0].set_title("Absolute Peak VRAM (2.1M Tokens, 8L)")
axes[0].set_ylabel("Peak Allocated VRAM (MB)")
axes[0].set_ylim(0, max(vals_v) * 1.18)
axes[0].grid(axis="y", alpha=0.25)

# Panel 2: Held-Out PPL
labels_p = ["E2E\nSliced CE", "Local RA\nShuffled", "Local RA\nExact", "Local RA\nExtreme"]
vals_p = [res["e2e_sliced_ce"]["ppl"], res["local_ra_shuffled"]["ppl"],
          res["local_ra_exact_sliced"]["ppl"], res["local_ra_extreme_low"]["ppl"]]
cols_p = ["#546e7a", "#e74c3c", "#f39c12", "#00c896"]
bars2 = axes[1].bar(labels_p, vals_p, color=cols_p, edgecolor="white")
for b, v in zip(bars2, vals_p):
    axes[1].text(b.get_x() + b.get_width()/2, v * 1.03, f"{v:.1f}", ha="center", fontsize=8.5, fontweight="bold")
axes[1].set_title("WikiText-2 Test PPL (Lower is Better)")
axes[1].set_ylabel("Perplexity")
axes[1].set_yscale("log")
axes[1].grid(axis="y", alpha=0.25)

# Panel 3: O(1) vs O(L) Depth Scaling
axes[2].plot(SCALE_DEPTHS, scale_e2e_mb, "o-", color="#546e7a", lw=2.3, label="E2E Backprop (O(L))")
axes[2].plot(SCALE_DEPTHS, scale_ra_adapter_mb, "s-", color="#00c896", lw=2.3, label="RA Adapter + Factored Head")
axes[2].plot(SCALE_DEPTHS, scale_ra_core_mb, "^--", color="#f39c12", lw=2.0, label="RA Core Stage (0 Global BP)")
axes[2].set_title("Depth Scaling Peak VRAM (D=256, T=256)")
axes[2].set_xlabel("Model Depth (Layers)")
axes[2].set_ylabel("Absolute Peak VRAM (MB)")
axes[2].set_xticks(SCALE_DEPTHS)
axes[2].legend(fontsize=8.5)
axes[2].grid(alpha=0.25)

plt.tight_layout()
plot_path = OUT_DIR / "ra24_report.png"
plt.savefig(plot_path, dpi=140, bbox_inches="tight")
plt.close()

summary = {
    "teacher_prep_s": round(teacher_prep_s, 1),
    "procrustes_cos": cos_summary,
    "reload_diff": reload_diff,
    "ra23_ref": {"e2e_vram_mb": RA23_REF_E2E_MB, "ra_vram_mb": RA23_REF_VRAM_MB, "ra_ppl": RA23_REF_PPL},
    "part_a": res,
    "part_b_scaling": {
        "depths": SCALE_DEPTHS,
        "e2e_mb": scale_e2e_mb,
        "ra_core_mb": scale_ra_core_mb,
        "ra_adapter_mb": scale_ra_adapter_mb,
    },
}
with open(OUT_DIR / "ra24_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

zip_path = OUT_DIR / "RA24-results.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in [OUT_DIR / "ra24_summary.json", plot_path, ckpt_path]:
        zf.write(p, arcname=p.name)

log(f"Saved report + checkpoint ZIP to {zip_path}")
display(IPyImage(filename=str(plot_path)))