# ==============================================================================
# Push Wigip Delta-1B (RA-26b) to Hugging Face Hub — Public Research Release
#
# Quick Start (Colab / Kaggle):
#   1. Paste your Hugging Face WRITE token into HF_TOKEN below.
#   2. (Optional) Change REPO_NAME or set UPLOAD_PRE_POLISH_0GBP = False.
#   3. Run this single script! It automatically:
#        - Converts your FP32 .pt weights to BF16 model.safetensors (~2.05 GB)
#        - Bundles standalone modeling_wigip.py + config.json + tokenizer files
#        - Writes a complete, scientifically honest Hugging Face Model Card
#        - Uploads ra26b_report.png & ra26b_summary.json if present
#        - Creates a public repo and pushes everything cleanly
# ==============================================================================
import os
import json
import shutil
import subprocess
import sys
from pathlib import Path

# ------------------------------------------------------------------------------
# 1. USER SETTINGS — Paste your Hugging Face WRITE token here!
# ------------------------------------------------------------------------------
HF_TOKEN = ""                          # <-- Paste "hf_..." (Write token from hf.co/settings/tokens)
REPO_NAME = "wigip-delta-1b-ra26b"     # Auto-prefixed with your HF username (e.g. username/wigip-delta-1b-ra26b)
PRIVATE_REPO = False                   # False = Public release
UPLOAD_PRE_POLISH_0GBP = True          # Also back up the pure 0-Global-BP RA-26 checkpoint (~2.05 GB BF16)

# ------------------------------------------------------------------------------
# 2. Ensure dependencies are installed
# ------------------------------------------------------------------------------
for pkg in ("huggingface_hub", "safetensors"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import torch
from safetensors.torch import save_file
from huggingface_hub import HfApi, create_repo
from transformers import AutoTokenizer

assert HF_TOKEN and HF_TOKEN.strip().startswith("hf_"), (
    "Please paste your Hugging Face WRITE token (starts with 'hf_') into HF_TOKEN at the top of this script!"
)

# ------------------------------------------------------------------------------
# 3. Locate Local RA-26 / RA-26b Artifacts
# ------------------------------------------------------------------------------
BASE_DIR = Path("/kaggle/working/RA26_1B_run") if Path("/kaggle/working/RA26_1B_run").exists() else Path("./RA26_1B_run")
POLISH_DIR = BASE_DIR / "polished_release"

POLISHED_CKPT = POLISH_DIR / "ra26b_1b_polished_release.pt"
PRE_POLISH_CKPT = BASE_DIR / "ra26_1b_student_teacher_free.pt"
REPORT_PNG = POLISH_DIR / "ra26b_report.png"
SUMMARY_JSON = POLISH_DIR / "ra26b_summary.json"

assert POLISHED_CKPT.exists(), f"Could not find polished checkpoint at {POLISHED_CKPT.resolve()}"

STAGE_DIR = POLISH_DIR / "hf_release_bundle"
if STAGE_DIR.exists():
    shutil.rmtree(STAGE_DIR)
STAGE_DIR.mkdir(parents=True, exist_ok=True)

api = HfApi(token=HF_TOKEN.strip())
user_info = api.whoami()
username = user_info["name"]
repo_id = REPO_NAME if "/" in REPO_NAME else f"{username}/{REPO_NAME}"
print(f"Authenticated as: {username}")
print(f"Target HF Repo:   https://huggingface.co/{repo_id} (private={PRIVATE_REPO})")

# ------------------------------------------------------------------------------
# 4. Convert Weights to BF16 safetensors (2x smaller & safer than FP32 .pt)
# ------------------------------------------------------------------------------
print(f"\n[1/5] Loading polished checkpoint from {POLISHED_CKPT}...")
sd_polished = torch.load(POLISHED_CKPT, map_location="cpu", weights_only=True)
sd_polished_bf16 = {k: v.to(torch.bfloat16).contiguous() for k, v in sd_polished.items()}
n_params = sum(v.numel() for v in sd_polished_bf16.values())
print(f"      Verified {n_params:,} parameters. Saving BF16 model.safetensors...")
save_file(sd_polished_bf16, str(STAGE_DIR / "model.safetensors"))
del sd_polished, sd_polished_bf16

if UPLOAD_PRE_POLISH_0GBP and PRE_POLISH_CKPT.exists():
    print(f"[1b/5] Backing up pure 0-Global-BP checkpoint from {PRE_POLISH_CKPT}...")
    sub_dir = STAGE_DIR / "checkpoints" / "ra26_0gbp_pre_polish"
    sub_dir.mkdir(parents=True, exist_ok=True)
    sd_pre = torch.load(PRE_POLISH_CKPT, map_location="cpu", weights_only=True)
    sd_pre_bf16 = {k: v.to(torch.bfloat16).contiguous() for k, v in sd_pre.items()}
    save_file(sd_pre_bf16, str(sub_dir / "model.safetensors"))
    del sd_pre, sd_pre_bf16

# ------------------------------------------------------------------------------
# 5. Save Config, Tokenizer Files, and Standalone modeling_wigip.py
# ------------------------------------------------------------------------------
print("[2/5] Writing config.json, tokenizer files, and modeling_wigip.py...")

config = {
    "architectures": ["Hybrid1BStudentLM"],
    "model_type": "wigip_hybrid_lm",
    "model_name": "Wigip Delta-1B (RA-26b)",
    "author": "Krushna Dere",
    "vocab_size": 151936,
    "d_model": 1536,
    "d_emb_bottleneck": 768,
    "ffn_hidden": 4096,
    "n_q_heads": 12,
    "n_kv_heads": 4,
    "blocks_per_stage": 4,
    "n_total_layers": 24,
    "stage_pattern": "3x Conv-GRU + 1x RoPE-GQA (75% attention-free)",
    "max_position_embeddings": 2048,
    "train_seq_len": 512,
    "torch_dtype": "bfloat16",
    "total_parameters": int(n_params),
    "tokenizer_source": "WeiboAI/VibeThinker-1.5B",
    "training_method": "Representational Assimilation (0-Global-BP) + Seam-Weld Polish",
    "total_tokens_seen": 20971520,
    "teacher_weights_copied": 0,
}
with open(STAGE_DIR / "config.json", "w") as f:
    json.dump(config, f, indent=2)

# Save tokenizer files directly into the repo so users can load with AutoTokenizer.from_pretrained(repo_id)
tokenizer = AutoTokenizer.from_pretrained("WeiboAI/VibeThinker-1.5B")
tokenizer.save_pretrained(str(STAGE_DIR))

# Copy evaluation plot & summary JSON if available
if REPORT_PNG.exists():
    shutil.copy2(REPORT_PNG, STAGE_DIR / "ra26b_report.png")
if SUMMARY_JSON.exists():
    shutil.copy2(SUMMARY_JSON, STAGE_DIR / "ra26b_summary.json")

MODELING_CODE = '''"""
Standalone PyTorch model definition for Wigip Delta-1B (Hybrid1BStudentLM).
75% Attention-Free Hybrid Architecture: 24 layers = 6 stages x [3 Conv-GRU + 1 RoPE-GQA].
Trained via Representational Assimilation (0-Global-BP) + Seam-Weld Polish.
"""
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download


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
    def __init__(self, dim=1536, hidden=4096):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden, bias=False)
        self.w_up = nn.Linear(dim, hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class HybridRecurrentBlock(nn.Module):
    def __init__(self, dim=1536, hidden=4096):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.conv = nn.Conv1d(dim, dim, kernel_size=4, groups=dim)
        self.gru = nn.GRU(dim, dim, batch_first=True)
        self.gate = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLUFFN(dim, hidden)

    def forward(self, x):
        h = self.norm1(x)
        hc = F.pad(h.transpose(1, 2), (3, 0))
        hc = F.silu(self.conv(hc)).transpose(1, 2)
        g_out, _ = self.gru(hc)
        x = x + torch.sigmoid(self.gate(h)) * g_out
        return x + self.ffn(self.norm2(x))


class HybridGQABlock(nn.Module):
    def __init__(self, dim=1536, n_q=12, n_kv=4, hidden=4096, max_len=2048):
        super().__init__()
        self.n_q = n_q
        self.n_kv = n_kv
        self.head_dim = dim // n_q
        self.n_rep = n_q // n_kv

        self.norm1 = RMSNorm(dim)
        self.q_proj = nn.Linear(dim, n_q * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLUFFN(dim, hidden)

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
    def __init__(
        self,
        vocab_size=151936,
        dim=1536,
        emb_dim=768,
        ffn_hidden=4096,
        n_q_heads=12,
        n_kv_heads=4,
        blocks_per_stage=4,
        n_layers=24,
        max_len=2048,
    ):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, emb_dim)
        self.emb_up = nn.Linear(emb_dim, dim, bias=False)
        blocks = []
        for i in range(n_layers):
            if (i + 1) % blocks_per_stage == 0:
                blocks.append(HybridGQABlock(dim, n_q_heads, n_kv_heads, ffn_hidden, max_len))
            else:
                blocks.append(HybridRecurrentBlock(dim, ffn_hidden))
        self.blocks = nn.ModuleList(blocks)
        self.norm_f = RMSNorm(dim)
        self.head_down = nn.Linear(dim, emb_dim, bias=False)
        self.lm_head = nn.Linear(emb_dim, vocab_size, bias=False)

    def forward_hidden(self, idx):
        h = self.emb_up(self.tok_emb(idx))
        for blk in self.blocks:
            h = blk(h)
        return self.head_down(self.norm_f(h))

    def forward(self, idx):
        return self.lm_head(self.forward_hidden(idx))

    @classmethod
    def from_pretrained(cls, repo_id, device="cuda", dtype=torch.bfloat16, filename="model.safetensors"):
        cfg_path = hf_hub_download(repo_id=repo_id, filename="config.json")
        wt_path = hf_hub_download(repo_id=repo_id, filename=filename)
        with open(cfg_path) as f:
            cfg = json.load(f)
        model = cls(
            vocab_size=cfg["vocab_size"],
            dim=cfg["d_model"],
            emb_dim=cfg["d_emb_bottleneck"],
            ffn_hidden=cfg["ffn_hidden"],
            n_q_heads=cfg["n_q_heads"],
            n_kv_heads=cfg["n_kv_heads"],
            blocks_per_stage=cfg["blocks_per_stage"],
            n_layers=cfg["n_total_layers"],
            max_len=cfg.get("max_position_embeddings", 2048),
        )
        sd = load_file(wt_path, device="cpu")
        model.load_state_dict(sd, strict=True)
        return model.to(device=device, dtype=dtype).eval()

    @torch.no_grad()
    def generate(self, tokenizer, prompt, max_new_tokens=64, temperature=0.7, top_p=0.9, rep_penalty=1.12, max_ctx=512):
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        ids = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)], dtype=torch.long, device=device)
        for _ in range(max_new_tokens):
            with torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
                logits = self(ids[:, -max_ctx:])[:, -1, :].float()
            for tok_id in set(ids[0, -64:].tolist()):
                if logits[0, tok_id] > 0:
                    logits[0, tok_id] /= rep_penalty
                else:
                    logits[0, tok_id] *= rep_penalty
            logits = logits / max(temperature, 1e-4)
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
'''
with open(STAGE_DIR / "modeling_wigip.py", "w") as f:
    f.write(MODELING_CODE)

# ------------------------------------------------------------------------------
# 6. Write Scientifically Honest Hugging Face Model Card (README.md)
# ------------------------------------------------------------------------------
print("[3/5] Writing Hugging Face Model Card (README.md)...")

plot_md = "\n![RA-26b Polish Trajectory](ra26b_report.png)\n" if REPORT_PNG.exists() else ""
pre_polish_note = (
    "\nThe pure **0-Global-BP** pre-polish checkpoint (`155.93` PPL, `10.49M` tokens) is also archived at "
    "`checkpoints/ra26_0gbp_pre_polish/model.safetensors`.\n"
    if (UPLOAD_PRE_POLISH_0GBP and PRE_POLISH_CKPT.exists())
    else ""
)

README_MD = f"""---
license: apache-2.0
language:
- en
tags:
- representational-assimilation
- wigip
- hybrid-lm
- conv-gru
- gqa
- zero-global-backprop
- low-vram-training
- distillation
datasets:
- HuggingFaceFW/fineweb-edu
---

# Wigip Delta-1B (RA-26b)

**Wigip Delta-1B** is a **1.024B-parameter, 75% attention-free hybrid language model** (`18 Conv-GRU + 6 RoPE-GQA` layers) trained from random initialization with **0 copied teacher weights** via **Representational Assimilation (RA)**—a stage-local, zero-global-backpropagation cross-architecture transfer method—followed by a lightweight seam-weld polish.

- **Author:** Krushna Dere (Wigip Research)
- **Parameters:** `1,024,117,248` (`788.4M` body + `235.7M` untied factorized `151,936 <-> 768 <-> 1,536` embeddings)
- **Architecture:** 24 layers = 6 stages x `[3x HybridRecurrentBlock (Conv1d + GRU + SwiGLU) + 1x HybridGQABlock (RoPE + GQA + SwiGLU)]`
- **Total Tokens Seen:** `20.97M` FineWeb-Edu tokens (`10.49M` pure 0-Global-BP RA + `10.49M` fresh seam-weld polish)
- **Teacher (Training Only, Deleted Before Eval):** `WeiboAI/VibeThinker-1.5B` (5 intermediate taps; `0` teacher weights copied, `0` teacher tensors at inference, disk reload verified `max_abs_diff = 0.00e+00`)

## Benchmark Summary (FineWeb-Edu Held-Out Test Set, `V = 151,936`)

| Arm / Stage | Tokens Seen | Global Backprop | Peak VRAM | Test PPL (Lower Better) | Next-Token Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Matched 1.024B Hybrid E2E Baseline | 10.49M | Full E2E | 28,510.6 MB | 248.96 | 18.83% |
| RA-26 Shuffled Target Control | 2.10M | 0-Global-BP | 7,946.2 MB | 1,315.55 | 8.08% |
| **RA-26 Hybrid RA (Pre-Polish)** | **10.49M** | **0-Global-BP** | **7,946.2 MB (3.59x less)** | **155.93** | **21.34%** |
| **RA-26b Seam-Weld Polished (This Release)** | **20.97M** | **+10.49M Polish** | **18,392.2 MB** | **100.72** | **25.76%** |

- **Stage-Local Representation Alignment ($R^2$ across 5 stages):** True RA `[0.634, 0.568, 0.506, 0.475, 0.514]` vs. Shuffled Control `[-0.014, -0.013, -0.014, -0.016, -0.019]`.
{plot_md}{pre_polish_note}
## Quick Start

```python
import torch
from transformers import AutoTokenizer
from huggingface_hub import hf_hub_download
import importlib.util

repo_id = "{repo_id}"
mod_path = hf_hub_download(repo_id=repo_id, filename="modeling_wigip.py")
spec = importlib.util.spec_from_file_location("modeling_wigip", mod_path)
modeling_wigip = importlib.util.module_from_spec(spec)
spec.loader.exec_module(modeling_wigip)

tokenizer = AutoTokenizer.from_pretrained(repo_id)
model = modeling_wigip.Hybrid1BStudentLM.from_pretrained(
    repo_id,
    device="cuda" if torch.cuda.is_available() else "cpu",
    dtype=torch.bfloat16,
)

print(model.generate(tokenizer, "Machine learning algorithms learn patterns from data by", max_new_tokens=64))
```

## Honest Limitations & Scientific Notes

1. **Early Research Checkpoint (21M tokens):** This checkpoint was trained on only `20.97M` tokens as a scaling and VRAM-efficiency proof of concept. It generates fluent, domain-aligned English prose, but it is **not** factually reliable, instruction-tuned, or chat-ready.
2. **Teacher Domain Note:** `WeiboAI/VibeThinker-1.5B` is a math/code-RL specialized model whose raw FineWeb-Edu prose PPL (`1,000.41`) is out-of-domain; this release does **not** claim to outperform its teacher.
3. **E2E Comparison Scope:** The matched E2E baseline (`248.96` PPL) was evaluated at `10.49M` tokens (apples-to-apples with pre-polish RA `155.93` PPL). Upcoming **RA-27** scales both RA+Polish and a warmed-up E2E baseline to 50M–100M+ tokens with a general base teacher (`Qwen/Qwen2.5-3B`).
"""
with open(STAGE_DIR / "README.md", "w") as f:
    f.write(README_MD)

# ------------------------------------------------------------------------------
# 7. Create Public Repo & Upload Bundle
# ------------------------------------------------------------------------------
print(f"[4/5] Creating/verifying repo {repo_id}...")
create_repo(repo_id=repo_id, token=HF_TOKEN.strip(), private=PRIVATE_REPO, exist_ok=True)

print(f"[5/5] Uploading release bundle from {STAGE_DIR} to Hugging Face Hub...")
api.upload_folder(
    folder_path=str(STAGE_DIR),
    repo_id=repo_id,
    repo_type="model",
    commit_message="Release Wigip Delta-1B (RA-26b): 1.024B 75% attention-free hybrid trained via RA + seam-weld polish",
)

print("\n" + "=" * 90)
print(f"SUCCESS! Wigip Delta-1B is LIVE at: https://huggingface.co/{repo_id}")
print("=" * 90)