# ==============================================================================
# RA-25: Small-Scale Attention Student (Llama-Style Transformer) via 0-Global-BP RA
#        3-LLM Mean-Centered Procrustes Core + Exact Token-Sliced CE
#        + Direct Comparison vs RA-24 0-Attention GRU (171.30 PPL)
#        + Transformer O(1) vs O(L) Depth Scaling Benchmark (L = 8, 16, 24, 32)
#
# Teachers (3 distinct pretrained Transformers, SAME 50,257 GPT-2 BPE tokenizer):
#   1. openai-community/gpt2        (124M, learned pos emb, LayerNorm, GELU)
#   2. EleutherAI/gpt-neo-125m      (125M, local+global attn, The Pile)
#   3. openai-community/gpt2-medium (355M, 24 layers, WebText)
#
# Student (distinct modern Transformer architecture, 0 copied weights):
#   8-Layer TinyLlamaLM (D=256, 4 heads, RoPE, RMSNorm, SwiGLU, ~32.6M params)
#   - Core: Blocks 0..5 (3 local 2-block stages -> 25%, 50%, 75% Procrustes core)
#   - Adapter: Blocks 6..7 + RMSNorm + lm_head (0 gradient into Blocks 0..5!)
#
# Clean Fixes vs RA-24:
#   - Zero dangling GPU model references between arms (clean absolute peak VRAM!)
#   - Fast exact Token-Sliced CE (micro_bs=16, slice_tokens=256 -> ~12-15 min total!)
#   - Standard AdamW + GradScaler (dropped broken pure-FP16 factored head).
#   - Tests Light Polish (+200 steps) to check cross-stage multi-hop attention circuits.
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
SEED = 2500
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/kaggle/working/RA25_run") if Path("/kaggle/working").exists() else Path("./RA25_run")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TEACHER_SPECS = [
    ("GPT2-124M",   "openai-community/gpt2"),
    ("GPTNeo-125M", "EleutherAI/gpt-neo-125m"),
    ("GPT2-Med",    "openai-community/gpt2-medium"),
]

SEQ_LEN           = 128
N_TRAIN_SEQS      = 16384  # 2,097,152 tokens (identical to RA-23 & RA-24!)
N_CAL_SEQS        = 1536
N_VAL_SEQS        = 256
N_TEST_SEQS       = 256

D_MODEL           = 256
N_HEADS           = 4      # head_dim = 64
N_STAGES          = 3      # 25%, 50%, 75% middle core
BLOCKS_PER_STAGE  = 2      # 2 Transformer layers per stage (allows 2-layer induction heads!)
N_CORE_BLOCKS     = N_STAGES * BLOCKS_PER_STAGE  # 6 core layers
N_ADAPTER_BLOCKS  = 2                            # Blocks 6 & 7
N_TOTAL_LAYERS    = N_CORE_BLOCKS + N_ADAPTER_BLOCKS  # 8 layers total

BATCH_SIZE        = 32
MICRO_BS          = 16     # 2 microbatches -> fast on T4, still tiny VRAM
SLICE_TOKENS      = 256    # [256, 50257] FP32 slice = ~51 MB peak logit tensor!
LOCAL_STAGE_STEPS = 450
ADAPTER_STEPS     = 1200
E2E_STEPS         = 1200
POLISH_STEPS      = 200    # 1/6th E2E budget to test cross-stage attention circuits

LR_LOCAL          = 2.5e-3
LR_ADAPTER        = 2.0e-3
LR_E2E            = 1.8e-3
LR_POLISH         = 6.0e-4

RA24_GRU_PPL      = 171.30  # Reference from RA-24 0-attention GRU (0 Global BP)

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
# 3. Pass A & B: 3-LLM Mean-Centered Procrustes Consensus (0 BP, Teachers Deleted)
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
# 4. Student Architecture: 8-Layer Llama-Style Causal Transformer (RoPE+RMSNorm+SwiGLU)
# ------------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight

def precompute_rope(head_dim, max_len=1024, theta=10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_len).float()
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)  # [max_len, head_dim//2]

def apply_rope(x, cos, sin):
    # x: [B, H, T, Dh]
    T = x.shape[2]
    c = cos[:T].to(device=x.device, dtype=x.dtype)[None, None, :, :]
    s = sin[:T].to(device=x.device, dtype=x.dtype)[None, None, :, :]
    x1, x2 = x[..., ::2], x[..., 1::2]
    out = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
    return out.flatten(-2)

class LlamaBlock(nn.Module):
    def __init__(self, dim=D_MODEL, n_heads=N_HEADS, max_len=1024):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = RMSNorm(dim)
        self.qkv   = nn.Linear(dim, 3 * dim, bias=False)
        self.proj  = nn.Linear(dim, dim, bias=False)

        self.norm2  = RMSNorm(dim)
        hidden = int(dim * 3.0)  # 768 -> ~852K params/block (matched to RA-24!)
        self.w_gate = nn.Linear(dim, hidden, bias=False)
        self.w_up   = nn.Linear(dim, hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)

        cos, sin = precompute_rope(self.head_dim, max_len=max_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rope(q, self.rope_cos, self.rope_sin)
        k = apply_rope(k, self.rope_cos, self.rope_sin)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj(attn)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x

class TinyLlamaLM(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, dim=D_MODEL, n_heads=N_HEADS, n_layers=N_TOTAL_LAYERS, max_len=1024):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.blocks  = nn.ModuleList([LlamaBlock(dim, n_heads, max_len=max_len) for _ in range(n_layers)])
        self.norm_f  = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, idx):
        h = self.tok_emb(idx)
        for blk in self.blocks:
            h = blk(h)
        return self.lm_head(self.norm_f(h))

def token_sliced_ce_backward(h_normed, targets, lm_head, slice_tokens=SLICE_TOKENS, loss_scale=1.0, grad_scaler=None):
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

    h_flat.backward(h_det.grad)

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

@torch.no_grad()
def greedy_sample(model, prompt, max_new=24):
    model.to(DEVICE).eval()
    ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=DEVICE)
    for _ in range(max_new):
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            logits = model(ids[:, -SEQ_LEN:])[:, -1, :].float()
        nxt = logits.argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
    return tokenizer.decode(ids[0].tolist(), skip_special_tokens=True)

# ------------------------------------------------------------------------------
# 5. Part A Training Arms (Zero GPU Leak Between Arms!)
# ------------------------------------------------------------------------------
base_student = TinyLlamaLM()
n_total_p = sum(p.numel() for p in base_student.parameters())
n_core_p  = sum(sum(p.numel() for p in base_student.blocks[i].parameters()) for i in range(N_CORE_BLOCKS))
log(f"Student TinyLlamaLM (RoPE+RMSNorm+SwiGLU): {n_total_p:,} total params ({n_core_p:,} core, 0 copied)")

def train_e2e_transformer(base_model):
    model = copy.deepcopy(base_model)
    hard_reset_cuda()
    model.to(DEVICE).train()

    opt = torch.optim.AdamW(model.parameters(), lr=LR_E2E, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
    rng = torch.Generator().manual_seed(SEED + 101)
    n_micro = BATCH_SIZE // MICRO_BS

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
            s, e = c * MICRO_BS, (c + 1) * MICRO_BS
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                h = model.tok_emb(xb[s:e])
                for blk in model.blocks:
                    h = blk(h)
                hn = model.norm_f(h)
            token_sliced_ce_backward(hn, yb[s:e], model.lm_head, slice_tokens=SLICE_TOKENS,
                                     loss_scale=1.0 / n_micro, grad_scaler=scaler)

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step == 600:
            p600, a600 = eval_lm_ppl_and_acc(model, te_x, te_y)
            log(f"    [e2e_transformer]      Step  600/{E2E_STEPS} | PPL={p600:6.2f} | Acc={a600:.2f}%")
            model.train()

    peak_mb = peak_vram_mb()
    elapsed = time.time() - t_s
    del opt, scaler
    ppl, acc = eval_lm_ppl_and_acc(model, te_x, te_y)
    sample = greedy_sample(model, "In the middle of the night, the")
    log(f"  [e2e_transformer]        {elapsed:6.1f}s | Peak VRAM = {peak_mb:6.1f} MB | PPL = {ppl:6.2f} | Acc = {acc:.2f}%")
    model.cpu()
    del model
    hard_reset_cuda()
    return {"time": elapsed, "peak_vram_mb": peak_mb, "ppl": ppl, "acc": acc, "sample": sample}

def train_stage_local_transformer(base_model, shuffle_targets=False, label="local_ra_attn", keep_model_cpu=False):
    model = copy.deepcopy(base_model).cpu()
    for p in model.parameters():
        p.requires_grad_(False)

    hard_reset_cuda()
    t_s = time.time()
    rng = torch.Generator().manual_seed(SEED + (999 if shuffle_targets else 777))
    stage_r2s = []
    stage_peaks = []
    n_micro = BATCH_SIZE // MICRO_BS

    # ---- Core Stages 0..2 (lm_head & adapter stay on CPU!) ----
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
                s, e = c * MICRO_BS, (c + 1) * MICRO_BS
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

    # ---- Adapter Stage: Blocks 6..7 + norm_f + lm_head ----
    for j in range(N_CORE_BLOCKS, N_TOTAL_LAYERS):
        model.blocks[j].to(DEVICE)
    model.norm_f.to(DEVICE)
    model.lm_head.to(DEVICE)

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

    for step in range(1, ADAPTER_STEPS + 1):
        model.train()
        lr = LR_ADAPTER * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / ADAPTER_STEPS)))
        for pg in opt_a.param_groups:
            pg["lr"] = lr

        idx = torch.randint(0, N_TRAIN_SEQS, (BATCH_SIZE,), generator=rng)
        xb = tr_x[idx].to(DEVICE)
        yb = tr_y[idx].to(DEVICE)

        opt_a.zero_grad(set_to_none=True)
        for c in range(n_micro):
            s, e = c * MICRO_BS, (c + 1) * MICRO_BS
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                h = model.tok_emb(xb[s:e])
                for j in range(N_CORE_BLOCKS):
                    h = model.blocks[j](h)
            h = h.detach()
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                h = model.blocks[N_CORE_BLOCKS](h)
                h = model.blocks[N_CORE_BLOCKS + 1](h)
                hn = model.norm_f(h)
            token_sliced_ce_backward(hn, yb[s:e], model.lm_head, slice_tokens=SLICE_TOKENS,
                                     loss_scale=1.0 / n_micro, grad_scaler=scaler_a)

        scaler_a.unscale_(opt_a)
        torch.nn.utils.clip_grad_norm_(adapter_params, 1.0)
        scaler_a.step(opt_a)
        scaler_a.update()

        if step == 600:
            p600, a600 = eval_lm_ppl_and_acc(model, te_x, te_y)
            log(f"    [{label}] Adapter Step  600/{ADAPTER_STEPS} | PPL={p600:6.2f} | Acc={a600:.2f}%")

    peak_mb = peak_vram_mb()
    elapsed = time.time() - t_s
    for p in adapter_params:
        p.requires_grad_(False)
    del opt_a, scaler_a
    ppl, acc = eval_lm_ppl_and_acc(model, te_x, te_y)
    sample = greedy_sample(model, "In the middle of the night, the")
    log(f"  [{label:<23}] {elapsed:6.1f}s | Peak VRAM = {peak_mb:6.1f} MB | PPL = {ppl:6.2f} | Acc = {acc:.2f}%")

    ret_model = model.cpu() if keep_model_cpu else None
    if not keep_model_cpu:
        model.cpu()
        del model
    hard_reset_cuda()
    return ret_model, {"time": elapsed, "peak_vram_mb": peak_mb, "stage_peaks_mb": stage_peaks,
                       "stage_r2": stage_r2s, "ppl": ppl, "acc": acc, "sample": sample}

def polish_transformer(cpu_model, base_time):
    model = copy.deepcopy(cpu_model)
    for p in model.parameters():
        p.requires_grad_(True)
    hard_reset_cuda()
    model.to(DEVICE).train()

    opt = torch.optim.AdamW(model.parameters(), lr=LR_POLISH, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
    rng = torch.Generator().manual_seed(SEED + 555)
    n_micro = BATCH_SIZE // MICRO_BS

    t_s = time.time()
    for step in range(1, POLISH_STEPS + 1):
        lr = LR_POLISH * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / POLISH_STEPS)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        idx = torch.randint(0, N_TRAIN_SEQS, (BATCH_SIZE,), generator=rng)
        xb = tr_x[idx].to(DEVICE)
        yb = tr_y[idx].to(DEVICE)

        opt.zero_grad(set_to_none=True)
        for c in range(n_micro):
            s, e = c * MICRO_BS, (c + 1) * MICRO_BS
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                h = model.tok_emb(xb[s:e])
                for blk in model.blocks:
                    h = blk(h)
                hn = model.norm_f(h)
            token_sliced_ce_backward(hn, yb[s:e], model.lm_head, slice_tokens=SLICE_TOKENS,
                                     loss_scale=1.0 / n_micro, grad_scaler=scaler)

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

    peak_mb = peak_vram_mb()
    polish_s = time.time() - t_s
    del opt, scaler
    ppl, acc = eval_lm_ppl_and_acc(model, te_x, te_y)
    sample = greedy_sample(model, "In the middle of the night, the")
    log(f"  [local_ra_attn_polish]   +{polish_s:5.1f}s (tot {base_time+polish_s:.1f}s) | Peak VRAM = {peak_mb:6.1f} MB | PPL = {ppl:6.2f} | Acc = {acc:.2f}%")
    model.cpu(); del model
    hard_reset_cuda()
    return {"time": base_time + polish_s, "polish_time": polish_s, "peak_vram_mb": peak_mb,
            "ppl": ppl, "acc": acc, "sample": sample}

log("--- Running Part A: 8-Layer Attention Student (TinyLlamaLM) Benchmark ---")
res = {}
res["e2e_transformer"] = train_e2e_transformer(base_student)

_, res["local_ra_attn_shuffled"] = train_stage_local_transformer(
    base_student, shuffle_targets=True, label="local_ra_attn_shuffled", keep_model_cpu=False
)

true_model_cpu, res["local_ra_attn_true"] = train_stage_local_transformer(
    base_student, shuffle_targets=False, label="local_ra_attn_true", keep_model_cpu=True
)

# Teacher-free disk reload verification
ckpt_path = OUT_DIR / "ra25_attn_student_teacher_free.pt"
torch.save(true_model_cpu.state_dict(), ckpt_path)
probe_inp = te_x[:2].to(DEVICE)
m_check = copy.deepcopy(true_model_cpu).to(DEVICE).eval()
with torch.no_grad():
    out_orig = m_check(probe_inp).cpu()
reloaded = TinyLlamaLM().to(DEVICE).eval()
reloaded.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
with torch.no_grad():
    out_reld = reloaded(probe_inp).cpu()
reload_diff = float((out_orig - out_reld).abs().max().item())
assert reload_diff < 1e-4, f"Reload mismatch: {reload_diff}"
log(f"Verified teacher-free disk reload: max_abs_diff = {reload_diff:.2e}")
m_check.cpu(); reloaded.cpu()
del m_check, reloaded, probe_inp
hard_reset_cuda()

res["local_ra_attn_polish"] = polish_transformer(true_model_cpu, res["local_ra_attn_true"]["time"])
del true_model_cpu, base_student
hard_reset_cuda()

# ------------------------------------------------------------------------------
# 6. Part B: Transformer O(1) vs O(L) Depth Scaling (L = 8, 16, 24, 32 | T=512!)
# ------------------------------------------------------------------------------
log("--- Running Part B: Transformer Depth Scaling Peak VRAM (D=256, T=512, BS=16, Sliced CE) ---")
SCALE_DEPTHS = [8, 16, 24, 32]
scale_e2e_mb, scale_ra_core_mb, scale_ra_adapter_mb = [], [], []
SYN_BS, SYN_T = 16, 512
syn_x = torch.randint(0, VOCAB_SIZE, (SYN_BS, SYN_T), device=DEVICE)
syn_y = torch.randint(0, VOCAB_SIZE, (SYN_BS, SYN_T), device=DEVICE)
syn_tgt = torch.randn(SYN_BS, SYN_T, D_MODEL, device=DEVICE)

for L in SCALE_DEPTHS:
    # E2E Transformer Peak VRAM
    hard_reset_cuda()
    m = TinyLlamaLM(n_layers=L).to(DEVICE).train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            h = m.tok_emb(syn_x)
            for blk in m.blocks:
                h = blk(h)
            hn = m.norm_f(h)
        token_sliced_ce_backward(hn, syn_y, m.lm_head, slice_tokens=256)
        opt.step()
    e2e_mb = peak_vram_mb()
    del m, opt
    hard_reset_cuda()

    # Stage-Local RA Core (2-layer stage active, lm_head on CPU)
    m = TinyLlamaLM(n_layers=L).cpu()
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

    # Stage-Local RA Adapter (last 2 layers + norm_f + lm_head)
    m.blocks[L - 2].to(DEVICE); m.blocks[L - 1].to(DEVICE)
    m.norm_f.to(DEVICE); m.lm_head.to(DEVICE)
    ad = (list(m.blocks[L - 2].parameters()) + list(m.blocks[L - 1].parameters())
          + list(m.norm_f.parameters()) + list(m.lm_head.parameters()))
    for p in ad:
        p.requires_grad_(True)
    opt_a = torch.optim.AdamW(ad, lr=1e-3)
    for _ in range(3):
        opt_a.zero_grad(set_to_none=True)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            h = m.tok_emb(syn_x)
            for j in range(L - 2):
                h = m.blocks[j](h)
        h = h.detach()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            hn = m.norm_f(m.blocks[L - 1](m.blocks[L - 2](h)))
        token_sliced_ce_backward(hn, syn_y, m.lm_head, slice_tokens=256)
        opt_a.step()
    ra_ad_mb = peak_vram_mb()
    del m, opt_a
    hard_reset_cuda()

    scale_e2e_mb.append(round(e2e_mb, 1))
    scale_ra_core_mb.append(round(ra_core_mb, 1))
    scale_ra_adapter_mb.append(round(ra_ad_mb, 1))
    log(f"  Depth L={L:2d} (T=512) | E2E={e2e_mb:7.1f} MB | RA Core={ra_core_mb:6.1f} MB | RA Adapter={ra_ad_mb:6.1f} MB ({e2e_mb/max(ra_ad_mb,1):.2f}x smaller!)")

# ------------------------------------------------------------------------------
# 7. Final Report, Plot & ZIP Bundle
# ------------------------------------------------------------------------------
print("\n" + "=" * 112)
print("RA-25 REPORT: ATTENTION STUDENT (LLAMA-STYLE TRANSFORMER) VIA 3-LLM PROCRUSTES (0 GLOBAL BP | SLICED CE)")
print("=" * 112)
print(f"Student: 8-Layer TinyLlamaLM ({n_total_p:,} params, {n_core_p:,} core, RoPE+RMSNorm+SwiGLU, 0 copied) | Reload: {reload_diff:.2e}")
print(f"RA-24 Reference (0-Attention GRU, 0 Global BP): Test PPL = {RA24_GRU_PPL:.2f} | Offline prep: {teacher_prep_s:.1f}s")
print(f"Stage-Local Val R2 -> Shuffled: {res['local_ra_attn_shuffled']['stage_r2']} | True 3-LLM: {res['local_ra_attn_true']['stage_r2']}")
print("-" * 112)
print(f"{'Arm':<25} | {'Student Time':>12} | {'Peak VRAM (Abs)':>15} | {'Test PPL':>9} | {'vs GRU (171.3)':>14} | {'Acc':>7}")
print("-" * 112)
for k in ["e2e_transformer", "local_ra_attn_shuffled", "local_ra_attn_true", "local_ra_attn_polish"]:
    r = res[k]
    diff_gru = r["ppl"] - RA24_GRU_PPL
    print(f"{k:<25} | {r['time']:>11.1f}s | {r['peak_vram_mb']:>12.1f} MB | {r['ppl']:>9.2f} | {diff_gru:>+13.2f}  | {r['acc']:>6.2f}%")
print("-" * 112)
print("Qualitative Greedy Samples ('In the middle of the night, the'):")
print(f"  [E2E Transformer]  {res['e2e_transformer']['sample']}")
print(f"  [Local RA (0 GBP)] {res['local_ra_attn_true']['sample']}")
print(f"  [Local RA+Polish]  {res['local_ra_attn_polish']['sample']}")
print("=" * 112)

fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
fig.suptitle("RA-25: Attention Student (TinyLlamaLM) via 3-LLM Procrustes (0 Global Backprop)", fontsize=13, fontweight="bold")

# Panel 1: Stage-Local R2
x_st = np.arange(N_STAGES)
w = 0.35
axes[0].bar(x_st - w/2, res["local_ra_attn_shuffled"]["stage_r2"], w, label="Shuffled (0 GBP)", color="#e74c3c")
axes[0].bar(x_st + w/2, res["local_ra_attn_true"]["stage_r2"],     w, label="True 3-LLM (0 GBP)", color="#00c896")
axes[0].set_title("Transformer Core Stage R² (0 Global BP)")
axes[0].set_xticks(x_st)
axes[0].set_xticklabels(["Stage 0\n(25%)", "Stage 1\n(50%)", "Stage 2\n(75%)"])
axes[0].set_ylabel("Held-Out Centered State R²")
axes[0].set_ylim(0, 1.05)
axes[0].legend(fontsize=8.5)
axes[0].grid(axis="y", alpha=0.25)

# Panel 2: Test PPL (with RA-24 GRU reference line!)
labels_p = ["E2E\nLlama", "Local RA\nShuffled", "Local RA\n0-GBP", "Local RA\n+200 Pol"]
vals_p = [res["e2e_transformer"]["ppl"], res["local_ra_attn_shuffled"]["ppl"],
          res["local_ra_attn_true"]["ppl"], res["local_ra_attn_polish"]["ppl"]]
cols_p = ["#546e7a", "#e74c3c", "#f39c12", "#00c896"]
bars = axes[1].bar(labels_p, vals_p, color=cols_p, edgecolor="white")
axes[1].axhline(RA24_GRU_PPL, color="#8e44ad", ls="--", lw=1.6, label=f"RA-24 GRU 0-GBP ({RA24_GRU_PPL:.1f})")
for b, v in zip(bars, vals_p):
    axes[1].text(b.get_x() + b.get_width()/2, v * 1.03, f"{v:.1f}", ha="center", fontsize=8.5, fontweight="bold")
axes[1].set_title("WikiText-2 Test PPL (Lower is Better)")
axes[1].set_ylabel("Perplexity")
axes[1].set_yscale("log")
axes[1].legend(fontsize=8)
axes[1].grid(axis="y", alpha=0.25)

# Panel 3: Transformer Depth Scaling Peak VRAM (T=512)
axes[2].plot(SCALE_DEPTHS, scale_e2e_mb, "o-", color="#546e7a", lw=2.3, label="E2E Transformer (O(L))")
axes[2].plot(SCALE_DEPTHS, scale_ra_adapter_mb, "s-", color="#00c896", lw=2.3, label="RA Adapter (0 GBP)")
axes[2].plot(SCALE_DEPTHS, scale_ra_core_mb, "^--", color="#f39c12", lw=2.0, label="RA Core Stage (0 GBP)")
axes[2].set_title("Transformer Depth Scaling (D=256, T=512)")
axes[2].set_xlabel("Model Depth (Layers)")
axes[2].set_ylabel("Absolute Peak VRAM (MB)")
axes[2].set_xticks(SCALE_DEPTHS)
axes[2].legend(fontsize=8.5)
axes[2].grid(alpha=0.25)

plt.tight_layout()
plot_path = OUT_DIR / "ra25_report.png"
plt.savefig(plot_path, dpi=140, bbox_inches="tight")
plt.close()

summary = {
    "teacher_prep_s": round(teacher_prep_s, 1),
    "procrustes_cos": cos_summary,
    "reload_diff": reload_diff,
    "student_params": {"total": n_total_p, "core": n_core_p},
    "ra24_gru_ref_ppl": RA24_GRU_PPL,
    "part_a": res,
    "part_b_scaling": {
        "seq_len": SYN_T,
        "depths": SCALE_DEPTHS,
        "e2e_mb": scale_e2e_mb,
        "ra_core_mb": scale_ra_core_mb,
        "ra_adapter_mb": scale_ra_adapter_mb,
    },
}
with open(OUT_DIR / "ra25_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

zip_path = OUT_DIR / "RA25-results.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in [OUT_DIR / "ra25_summary.json", plot_path, ckpt_path]:
        zf.write(p, arcname=p.name)

log(f"Saved report + checkpoint ZIP to {zip_path}")
display(IPyImage(filename=str(plot_path)))