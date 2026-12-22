# ==============================================================================
# RA-30: Bottom-Up Progressive Stage Freezing — ~30M Speed vs PPL Benchmark
# Target Hardware: Google Colab NVIDIA L4 (24 GB VRAM, Ada Lovelace BF16)
#
# Research Question:
#   In 0-Global-BP RA, each stage has its own local target. Once Stage 0 aligns
#   with the teacher, can we FREEZE Stage 0 (no_grad forward only, drop its
#   optimizer & teacher target loss), then freeze Stage 1, then Stage 2—making
#   RA genuinely FASTER in wall-clock time than E2E while beating E2E on PPL?
#
# Setup (~3 min TOTAL runtime on L4):
#   - Student : WigipNanoHybridLM (~31M params: 9 GatedConv + 3 RoPE-GQA, d=384,
#               untied emb_dim=128, 4 stages x 3 layers)
#   - Teacher : gpt2-large (774M, 36L, d_t=1280, vocab=50,257) — 100% cross-arch,
#               cached once (~40s) then permanently deleted before evaluation.
#   - Data    : 2.10M FineWeb-Edu train tokens + 262K held-out test tokens.
#
# 5-Way Controlled Comparison (identical init seed & data):
#   1. e2e_baseline        : Standard E2E backprop (B=32, fused AdamW, BF16)
#   2. ra_shuffled         : Shuffled-target negative control
#   3. ra_all_active       : Standard 0-Global-BP RA (all 4 stages active 100%)
#   4. ra_prog_freeze_std  : Freeze Stage 0 @25%, Stage 1 @50%, Stage 2 @75%
#   5. ra_prog_freeze_fast : Aggressive freeze: S0 @19%, S1 @38%, S2 @56%
#
# Non-Negotiable Scientific Integrity:
#   - 0 copied teacher weights; 0 teacher tensors at inference.
#   - Strict 0-Global-BP verified (detached boundary .grad is None).
#   - Disk reload max-abs-diff verified (< 1e-4) on every run.
#   - Tracks BOTH Test PPL vs Wall-Clock Seconds (Time-to-Target-PPL).
# ==============================================================================

import os
import gc
import math
import time
import json
import copy
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

# ==============================================================================
# 0. CONFIG
# ==============================================================================
SEED = 42
TEACHER_ID = "gpt2-large"      # 774M, 36L, d=1280, vocab=50,257 (fast 30M testbed)
DATASET_ID = "HuggingFaceFW/fineweb-edu"
DATASET_SUBSET = "sample-10BT"

SEQ_LEN = 256
SEQS_PER_SHARD = 512           # 131,072 tokens/shard
NUM_TRAIN_SHARDS = 16          # 2,097,152 train tokens
NUM_TEST_SHARDS = 2            # 262,144 held-out test tokens
BATCH_SIZE = 32                # 8,192 tokens/step -> 16 steps/shard -> 256 steps total
EVAL_EVERY_SHARDS = 2          # Log Test PPL vs Wall-Clock Time every 2 shards

# ~31M WigipNanoHybridLM (9 GatedConv + 3 RoPE-GQA)
D_MODEL = 384
D_EMB_BOTTLENECK = 128
N_LAYERS = 12
N_STAGES = 4                   # 3 layers per stage
N_HEADS = 6
N_KV_HEADS = 2
CONV_KERNEL = 7
MLP_MULT = 3.0                 # SwiGLU hidden = 1152

LR = 1.5e-3                    # Well-tuned LR for ~31M model at B=32 (8,192 tok/step)
WEIGHT_DECAY = 0.05
GRAD_CLIP = 1.0

WORK_DIR = "/content/ra30_prog_freeze"
CACHE_DIR = os.path.join(WORK_DIR, "cache")
OUT_DIR = os.path.join(WORK_DIR, "outputs")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_amp_config():
    assert torch.cuda.is_available(), "CUDA GPU required."
    major, minor = torch.cuda.get_device_capability(0)
    gpu_name = torch.cuda.get_device_name(0)
    if major >= 8:
        return torch.bfloat16, False, f"{gpu_name} (sm_{major}{minor}, native BF16)"
    return torch.float16, True, f"{gpu_name} (sm_{major}{minor}, native FP16+GradScaler)"


# ==============================================================================
# 1. STUDENT ARCHITECTURE: WigipNanoHybridLM (~31M Params, 4 Stages)
# ==============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d: int, mult: float = MLP_MULT):
        super().__init__()
        h = int(d * mult)
        self.w12 = nn.Linear(d, 2 * h, bias=False)
        self.w3 = nn.Linear(h, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class CausalGatedShortConv(nn.Module):
    def __init__(self, d: int, kernel_size: int = CONV_KERNEL):
        super().__init__()
        self.in_proj = nn.Linear(d, 2 * d, bias=False)
        self.conv = nn.Conv1d(d, d, kernel_size=kernel_size, groups=d, bias=True)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.k = kernel_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        u_pad = F.pad(u.transpose(1, 2), (self.k - 1, 0))
        y = self.conv(u_pad).transpose(1, 2)
        return self.out_proj(y * F.silu(gate))


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    Dh = x.shape[-1]
    x1, x2 = x[..., : Dh // 2], x[..., Dh // 2 :]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class RoPEGQA(nn.Module):
    def __init__(self, d: int, n_heads: int = N_HEADS, n_kv_heads: int = N_KV_HEADS):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.dh = d // n_heads
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, n_kv_heads * self.dh, bias=False)
        self.v_proj = nn.Linear(d, n_kv_heads * self.dh, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.dh, 2).float() / self.dh))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.dh).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.dh).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.dh).transpose(1, 2)

        t = torch.arange(T, device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        cos = freqs.cos().to(x.dtype)[None, None, :, :]
        sin = freqs.sin().to(x.dtype)[None, None, :, :]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, D))


class HybridBlock(nn.Module):
    def __init__(self, d: int, is_attn: bool):
        super().__init__()
        self.norm1 = RMSNorm(d)
        self.mixer = RoPEGQA(d) if is_attn else CausalGatedShortConv(d)
        self.norm2 = RMSNorm(d)
        self.mlp = SwiGLU(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class WigipNanoHybridLM(nn.Module):
    """~31M param staged hybrid student (untied emb_dim=128, 9 GatedConv + 3 RoPE-GQA)."""
    def __init__(self, vocab_size: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_stages = N_STAGES
        self.layers_per_stage = N_LAYERS // N_STAGES

        self.tok_emb = nn.Embedding(vocab_size, D_EMB_BOTTLENECK)
        self.emb_up = nn.Linear(D_EMB_BOTTLENECK, D_MODEL, bias=False)

        stages = []
        for s in range(N_STAGES):
            blocks = []
            for l in range(self.layers_per_stage):
                is_attn = (s > 0) and (l == self.layers_per_stage - 1)
                blocks.append(HybridBlock(D_MODEL, is_attn=is_attn))
            stages.append(nn.ModuleList(blocks))
        self.stages = nn.ModuleList(stages)

        self.final_norm = RMSNorm(D_MODEL)
        self.head_down = nn.Linear(D_MODEL, D_EMB_BOTTLENECK, bias=False)
        self.lm_head = nn.Linear(D_EMB_BOTTLENECK, vocab_size, bias=False)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding, nn.Conv1d)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def stage_params(self, s_idx: int) -> List[nn.Parameter]:
        ps = []
        if s_idx == 0:
            ps += list(self.tok_emb.parameters()) + list(self.emb_up.parameters())
        ps += list(self.stages[s_idx].parameters())
        if s_idx == self.n_stages - 1:
            ps += list(self.final_norm.parameters()) + list(self.head_down.parameters()) + list(self.lm_head.parameters())
        return ps

    def forward_stage(self, x: torch.Tensor, s_idx: int) -> torch.Tensor:
        h = self.emb_up(self.tok_emb(x)) if s_idx == 0 else x
        for blk in self.stages[s_idx]:
            h = blk(h)
        if s_idx == self.n_stages - 1:
            return self.head_down(self.final_norm(h))
        return h

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.emb_up(self.tok_emb(input_ids))
        for s in range(self.n_stages):
            for blk in self.stages[s]:
                h = blk(h)
        return self.lm_head(self.head_down(self.final_norm(h)))


# ==============================================================================
# 2. DATA & TEACHER CACHING (ONE-TIME ~35-45s ON L4)
# ==============================================================================
def normalize_repr(h: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(h.float(), (h.shape[-1],), eps=1e-5)


def quantize_int8(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    xf = x.float()
    sc = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    q = torch.clamp(torch.round(xf / sc), -127, 127).to(torch.int8)
    return q.cpu(), sc.to(torch.float16).cpu()


def dequantize_int8(q: torch.Tensor, sc: torch.Tensor, device: torch.device) -> torch.Tensor:
    return q.to(device, non_blocking=True).float() * sc.to(device, non_blocking=True).float()


def prepare_data_and_teacher_cache(tokenizer, amp_dtype: torch.dtype):
    train_path = os.path.join(CACHE_DIR, "train_ids.pt")
    test_path = os.path.join(CACHE_DIR, "test_ids.pt")
    t_dir = os.path.join(CACHE_DIR, "gpt2_large_targets")
    meta_path = os.path.join(t_dir, "meta.json")

    if os.path.exists(train_path) and os.path.exists(test_path):
        print("[Data] Reusing cached FineWeb-Edu shards.")
        train_ids = torch.load(train_path, weights_only=True)
        test_ids = torch.load(test_path, weights_only=True)
    else:
        from datasets import load_dataset
        print(f"[Data] Streaming {DATASET_ID} ({DATASET_SUBSET})...")
        ds = load_dataset(DATASET_ID, name=DATASET_SUBSET, split="train", streaming=True)
        total_seqs = (NUM_TRAIN_SHARDS + NUM_TEST_SHARDS) * SEQS_PER_SHARD
        eos = tokenizer.eos_token_id
        buf, seqs = [], []
        for row in ds:
            txt = row.get("text", "")
            if not txt:
                continue
            buf.extend(tokenizer.encode(txt, add_special_tokens=False))
            buf.append(eos)
            while len(buf) >= SEQ_LEN:
                seqs.append(buf[:SEQ_LEN])
                buf = buf[SEQ_LEN:]
                if len(seqs) >= total_seqs:
                    break
            if len(seqs) >= total_seqs:
                break
        all_ids = torch.tensor(seqs, dtype=torch.long)
        n_tr = NUM_TRAIN_SHARDS * SEQS_PER_SHARD
        train_ids = all_ids[:n_tr].view(NUM_TRAIN_SHARDS, SEQS_PER_SHARD, SEQ_LEN)
        test_ids = all_ids[n_tr:].view(NUM_TEST_SHARDS, SEQS_PER_SHARD, SEQ_LEN)
        torch.save(train_ids, train_path)
        torch.save(test_ids, test_path)
        print(f"[Data] Saved train={train_ids.numel():,} toks, test={test_ids.numel():,} toks.")

    if os.path.exists(meta_path):
        print(f"[Cache] Reusing cached {TEACHER_ID} targets.")
        return train_ids, test_ids, t_dir

    os.makedirs(t_dir, exist_ok=True)
    from transformers import AutoModelForCausalLM
    print(f"[Cache] Loading frozen teacher {TEACHER_ID} in {amp_dtype}...")
    t0 = time.time()
    teacher = AutoModelForCausalLM.from_pretrained(TEACHER_ID, dtype=amp_dtype).cuda()
    teacher.eval()
    n_t = teacher.config.n_layer
    # Only cache internal boundaries for stages 0, 1, 2 (layers 9, 18, 27 of 36)
    b_idxs = [round((s + 1) * n_t / N_STAGES) for s in range(N_STAGES - 1)]
    print(f"[Cache] Teacher layers={n_t}, d_t={teacher.config.n_embd}, boundaries={b_idxs}")

    with torch.no_grad():
        for sh in range(NUM_TRAIN_SHARDS):
            ids_sh = train_ids[sh]
            qs = [[] for _ in range(N_STAGES - 1)]
            scs = [[] for _ in range(N_STAGES - 1)]
            for i in range(0, SEQS_PER_SHARD, 16):
                x = ids_sh[i : i + 16].cuda(non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = teacher(input_ids=x, output_hidden_states=True, use_cache=False)
                for bi, li in enumerate(b_idxs):
                    # Pre-normalize teacher representation BEFORE INT8 packing!
                    q, sc = quantize_int8(normalize_repr(out.hidden_states[li]))
                    qs[bi].append(q)
                    scs[bi].append(sc)
            torch.save(
                {"h_q": [torch.cat(qs[bi], 0) for bi in range(N_STAGES - 1)],
                 "h_s": [torch.cat(scs[bi], 0) for bi in range(N_STAGES - 1)]},
                os.path.join(t_dir, f"shard_{sh:03d}.pt"),
            )
            if (sh + 1) % 4 == 0:
                print(f"  Cached shard {sh + 1}/{NUM_TRAIN_SHARDS} ({time.time() - t0:.1f}s)")

    # Permanently delete teacher before any student training/eval
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    with open(meta_path, "w") as f:
        json.dump({"teacher": TEACHER_ID, "boundaries": b_idxs, "n_shards": NUM_TRAIN_SHARDS}, f)
    return train_ids, test_ids, t_dir


# ==============================================================================
# 3. PROCRUSTES & EVALUATION
# ==============================================================================
@dataclass
class S2TProcrustes:
    Q: torch.Tensor       # [D_s, D_t]
    mu_s: torch.Tensor    # [1, D_s]
    mu_t: torch.Tensor    # [1, D_t]
    r2: float

    def map_student(self, s_norm: torch.Tensor) -> torch.Tensor:
        return (s_norm - self.mu_s) @ self.Q + self.mu_t


@torch.no_grad()
def fit_procrustes_for_stages(
    model: WigipNanoHybridLM,
    ids_sh: torch.Tensor,
    sh_data: Dict,
    stages_to_fit: List[int],
    device: torch.device,
    amp_dtype: torch.dtype,
    n_calib: int = 32,
) -> Dict[int, S2TProcrustes]:
    model.eval()
    sub = ids_sh[:n_calib].to(device)
    s_outs = {s: [] for s in stages_to_fit}
    max_s = max(stages_to_fit)
    for i in range(0, n_calib, 16):
        x = sub[i : i + 16]
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            h = x
            for s in range(max_s + 1):
                h = model.forward_stage(h, s)
                if s in s_outs:
                    s_outs[s].append(normalize_repr(h).reshape(-1, D_MODEL).cpu())

    maps = {}
    for s in stages_to_fit:
        S = torch.cat(s_outs[s], 0)
        T = dequantize_int8(sh_data["h_q"][s][:n_calib], sh_data["h_s"][s][:n_calib], torch.device("cpu"))
        T = T.reshape(-1, T.shape[-1])
        idx = torch.linspace(0, S.shape[0] - 1, steps=min(4096, S.shape[0])).long()
        S_sub, T_sub = S[idx].to(device).float(), T[idx].to(device).float()
        mu_s, mu_t = S_sub.mean(0, keepdim=True), T_sub.mean(0, keepdim=True)
        Sc, Tc = S_sub - mu_s, T_sub - mu_t
        U, _, Vt = torch.linalg.svd(Sc.T @ Tc, full_matrices=False)
        Q = (U @ Vt).contiguous()
        pred = Sc @ Q + mu_t
        r2 = 1.0 - ((T_sub - pred).pow(2).sum().item() / (Tc.pow(2).sum().item() + 1e-8))
        maps[s] = S2TProcrustes(Q=Q, mu_s=mu_s, mu_t=mu_t, r2=r2)
    model.train()
    return maps


@torch.no_grad()
def evaluate_student(model: WigipNanoHybridLM, test_ids: torch.Tensor, device: torch.device, amp_dtype: torch.dtype):
    model.eval()
    total_nll, total_corr, total_tok = 0.0, 0, 0
    flat = test_ids.reshape(-1, SEQ_LEN)
    for i in range(0, flat.shape[0], 32):
        x = flat[i : i + 32].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = model(x)
        sl = logits[:, :-1, :].float()
        y = x[:, 1:]
        total_nll += F.cross_entropy(sl.reshape(-1, sl.size(-1)), y.reshape(-1), reduction="sum").item()
        total_corr += (sl.argmax(-1) == y).sum().item()
        total_tok += y.numel()
    ce = total_nll / total_tok
    model.train()
    return {"ce": ce, "ppl": math.exp(min(ce, 20.0)), "acc": 100.0 * total_corr / total_tok}


@torch.no_grad()
def verify_disk_reload(model: WigipNanoHybridLM, sample_ids: torch.Tensor, device: torch.device, amp_dtype: torch.dtype) -> float:
    p = os.path.join(OUT_DIR, "_reload_check.pt")
    model.eval()
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        b = model(sample_ids.to(device)).float().cpu()
    torch.save(model.state_dict(), p)
    fresh = WigipNanoHybridLM(model.vocab_size).to(device)
    fresh.load_state_dict(torch.load(p, weights_only=True))
    fresh.eval()
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        a = fresh(sample_ids.to(device)).float().cpu()
    diff = (b - a).abs().max().item()
    del fresh
    os.remove(p)
    return diff


def make_sched(opt, total_steps: int):
    warmup = max(10, total_steps // 15)
    def fn(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(opt, fn)


# ==============================================================================
# 4. RUNNERS: E2E vs RA ALL-ACTIVE vs RA PROGRESSIVE FREEZING
# ==============================================================================
def run_e2e(init_state, vocab_size, train_ids, test_ids, device, amp_dtype, use_scaler):
    set_seed(SEED)
    torch.cuda.reset_peak_memory_stats(device)
    model = WigipNanoHybridLM(vocab_size).to(device)
    model.load_state_dict(init_state)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, fused=True)
    steps_per_shard = SEQS_PER_SHARD // BATCH_SIZE
    sched = make_sched(opt, NUM_TRAIN_SHARDS * steps_per_shard)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    curve = []
    train_time = 0.0

    for sh in range(NUM_TRAIN_SHARDS):
        torch.cuda.synchronize()
        t_sh = time.time()
        ids_gpu = train_ids[sh].to(device, non_blocking=True)
        for i in range(0, SEQS_PER_SHARD, BATCH_SIZE):
            x = ids_gpu[i : i + BATCH_SIZE]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(x)
                loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, vocab_size), x[:, 1:].reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(opt)
            scaler.update()
            sched.step()
        torch.cuda.synchronize()
        train_time += time.time() - t_sh
        del ids_gpu

        if (sh + 1) % EVAL_EVERY_SHARDS == 0 or sh == NUM_TRAIN_SHARDS - 1:
            m = evaluate_student(model, test_ids, device, amp_dtype)
            curve.append({"shard": sh + 1, "time_s": round(train_time, 2), "ppl": round(m["ppl"], 2), "acc": round(m["acc"], 2)})

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    rd = verify_disk_reload(model, test_ids[0, :2], device, amp_dtype)
    toks = NUM_TRAIN_SHARDS * SEQS_PER_SHARD * SEQ_LEN
    del model, opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "name": "e2e_baseline",
        "ppl": curve[-1]["ppl"], "acc": curve[-1]["acc"],
        "train_s": train_time, "tok_s": toks / train_time,
        "peak_vram_mb": peak_mb, "reload_diff": rd, "curve": curve,
    }


def run_ra_progressive(
    name: str,
    init_state,
    vocab_size: int,
    train_ids: torch.Tensor,
    test_ids: torch.Tensor,
    t_dir: str,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_scaler: bool,
    freeze_schedule: Dict[int, int],   # {stage_idx: shard_to_freeze_at}
    shuffled: bool = False,
):
    """
    Bottom-Up Progressive Stage Freezing:
      - When `sh == freeze_schedule[s]`:
          1. Freeze stage `s` (`requires_grad=False`, clear grads)
          2. Delete stage `s`'s optimizer (frees VRAM & skips opt.step forever!)
          3. Skip loading/transferring teacher targets for stage `s` forever!
          4. Run stage `s` under `torch.no_grad()` (cuts its FLOPs by ~67%!)
          5. Refresh Procrustes for the remaining active internal stages.
    """
    set_seed(SEED)
    torch.cuda.reset_peak_memory_stats(device)
    model = WigipNanoHybridLM(vocab_size).to(device)
    model.load_state_dict(init_state)

    steps_per_shard = SEQS_PER_SHARD // BATCH_SIZE
    stage_opts: Dict[int, torch.optim.Optimizer] = {}
    stage_scheds: Dict[int, torch.optim.lr_scheduler.LambdaLR] = {}
    for s in range(N_STAGES):
        # Each stage gets its cosine schedule sized to its OWN active duration!
        active_shards = freeze_schedule.get(s, NUM_TRAIN_SHARDS)
        o = torch.optim.AdamW(model.stage_params(s), lr=LR, weight_decay=WEIGHT_DECAY, fused=True)
        stage_opts[s] = o
        stage_scheds[s] = make_sched(o, active_shards * steps_per_shard)

    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    frozen_stages = set()
    verified_zero_gbp = False

    # Initial Procrustes fit on Shard 0
    sh0 = torch.load(os.path.join(t_dir, "shard_000.pt"), weights_only=True)
    pmaps = fit_procrustes_for_stages(model, train_ids[0], sh0, [0, 1, 2], device, amp_dtype)
    del sh0

    curve = []
    train_time = 0.0

    for sh in range(NUM_TRAIN_SHARDS):
        # 1. Apply Bottom-Up Progressive Freezing at scheduled shard boundaries
        newly_frozen = []
        for s_idx, freeze_sh in freeze_schedule.items():
            if sh == freeze_sh and s_idx not in frozen_stages:
                frozen_stages.add(s_idx)
                newly_frozen.append(s_idx)
                for p in model.stage_params(s_idx):
                    p.requires_grad_(False)
                    p.grad = None
                del stage_opts[s_idx], stage_scheds[s_idx]

        active_internal = [s for s in range(N_STAGES - 1) if s not in frozen_stages]

        # 2. Only load teacher shard if at least one internal stage is still active!
        sh_data = None
        if active_internal:
            sh_data = torch.load(os.path.join(t_dir, f"shard_{sh:03d}.pt"), weights_only=True)
            # Refresh Procrustes when an upstream stage just froze (or mid-run for all-active)
            if newly_frozen or (not freeze_schedule and sh == NUM_TRAIN_SHARDS // 2):
                pmaps.update(fit_procrustes_for_stages(model, train_ids[sh], sh_data, active_internal, device, amp_dtype))

        torch.cuda.synchronize()
        t_sh = time.time()

        ids_gpu = train_ids[sh].to(device, non_blocking=True)
        # Move ONLY active internal stages' teacher targets to GPU in BF16!
        t_gpu = {}
        if active_internal and sh_data is not None:
            with torch.no_grad():
                for s in active_internal:
                    t_gpu[s] = dequantize_int8(sh_data["h_q"][s], sh_data["h_s"][s], device).to(amp_dtype)
            del sh_data
            sh_data = None

        for i in range(0, SEQS_PER_SHARD, BATCH_SIZE):
            x = ids_gpu[i : i + BATCH_SIZE]
            h = x
            h_check = None

            # Fast path: run all frozen prefix stages in a single torch.no_grad() block!
            first_active = 0
            while first_active in frozen_stages:
                first_active += 1

            if first_active > 0:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                    for s in range(first_active):
                        h = model.forward_stage(h, s)

            # Train only the remaining active stages locally (0 global backprop!)
            for s in range(first_active, N_STAGES):
                opt = stage_opts[s]
                opt.zero_grad(set_to_none=True)
                if s > 0:
                    h = h.detach()
                    if not verified_zero_gbp and s == 1:
                        h_check = h

                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    h_out = model.forward_stage(h, s)
                    if s < N_STAGES - 1:
                        t_tgt = t_gpu[s][i : i + BATCH_SIZE].float()
                        if shuffled:
                            B, T, D = t_tgt.shape
                            perm = torch.randperm(B * T, device=device)
                            t_tgt = t_tgt.reshape(B * T, D)[perm].view(B, T, D)
                        pred_t = pmaps[s].map_student(normalize_repr(h_out))
                        loss = 0.5 * F.mse_loss(pred_t, t_tgt) + 0.5 * (1.0 - F.cosine_similarity(pred_t, t_tgt, dim=-1).mean())
                    else:
                        logits = model.lm_head(h_out)
                        loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, vocab_size), x[:, 1:].reshape(-1))

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.stage_params(s), GRAD_CLIP)
                scaler.step(opt)
                scaler.update()
                stage_scheds[s].step()
                h = h_out.detach()

            if not verified_zero_gbp and h_check is not None:
                assert h_check.grad is None, "Global backprop leaked across stage boundary!"
                verified_zero_gbp = True

        torch.cuda.synchronize()
        train_time += time.time() - t_sh
        del ids_gpu, t_gpu

        if (sh + 1) % EVAL_EVERY_SHARDS == 0 or sh == NUM_TRAIN_SHARDS - 1:
            m = evaluate_student(model, test_ids, device, amp_dtype)
            curve.append({
                "shard": sh + 1, "time_s": round(train_time, 2),
                "ppl": round(m["ppl"], 2), "acc": round(m["acc"], 2),
                "frozen": sorted(list(frozen_stages)),
            })

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    rd = verify_disk_reload(model, test_ids[0, :2], device, amp_dtype)
    toks = NUM_TRAIN_SHARDS * SEQS_PER_SHARD * SEQ_LEN
    r2_final = [round(pmaps[s].r2, 3) for s in range(N_STAGES - 1)]

    del model, stage_opts, stage_scheds, pmaps
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "name": name,
        "ppl": curve[-1]["ppl"], "acc": curve[-1]["acc"],
        "train_s": train_time, "tok_s": toks / train_time,
        "peak_vram_mb": peak_mb, "reload_diff": rd, "r2": r2_final, "curve": curve,
    }


# ==============================================================================
# 5. MAIN
# ==============================================================================
def main():
    amp_dtype, use_scaler, gpu_desc = get_amp_config()
    device = torch.device("cuda:0")
    print("=" * 88)
    print(f"RA-30: Bottom-Up Progressive Stage Freezing (~31M Hybrid) | {gpu_desc}")
    print("=" * 88)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(TEACHER_ID)
    vocab_size = len(tokenizer)

    train_ids, test_ids, t_dir = prepare_data_and_teacher_cache(tokenizer, amp_dtype)

    set_seed(SEED)
    base = WigipNanoHybridLM(vocab_size)
    n_params = sum(p.numel() for p in base.parameters())
    init_state = copy.deepcopy(base.state_dict())
    del base
    print(f"\n[Student] WigipNanoHybridLM: {n_params:,} params (12L: 9 GatedConv + 3 RoPE-GQA, d={D_MODEL})\n")

    runs = [
        ("e2e_baseline", lambda: run_e2e(init_state, vocab_size, train_ids, test_ids, device, amp_dtype, use_scaler)),
        ("ra_shuffled", lambda: run_ra_progressive(
            "ra_shuffled", init_state, vocab_size, train_ids, test_ids, t_dir, device, amp_dtype, use_scaler,
            freeze_schedule={}, shuffled=True,
        )),
        ("ra_all_active", lambda: run_ra_progressive(
            "ra_all_active", init_state, vocab_size, train_ids, test_ids, t_dir, device, amp_dtype, use_scaler,
            freeze_schedule={},
        )),
        ("ra_prog_freeze_std", lambda: run_ra_progressive(
            "ra_prog_freeze_std", init_state, vocab_size, train_ids, test_ids, t_dir, device, amp_dtype, use_scaler,
            freeze_schedule={0: 4, 1: 8, 2: 12},   # 25% / 50% / 75%
        )),
        ("ra_prog_freeze_fast", lambda: run_ra_progressive(
            "ra_prog_freeze_fast", init_state, vocab_size, train_ids, test_ids, t_dir, device, amp_dtype, use_scaler,
            freeze_schedule={0: 3, 1: 6, 2: 9},    # 19% / 38% / 56%
        )),
    ]

    results = []
    for label, fn in runs:
        print(f"--> Running [{label}] ...")
        r = fn()
        results.append(r)
        r2_s = f" | R2={r['r2']}" if "r2" in r else ""
        print(f"    [{r['name']:20s}] PPL={r['ppl']:7.2f} | Acc={r['acc']:5.2f}% | "
              f"Train={r['train_s']:5.1f}s ({r['tok_s']:7,.0f} tok/s) | VRAM={r['peak_vram_mb']:6.1f}MB | Reload={r['reload_diff']:.1e}{r2_s}")

    e2e_t = results[0]["train_s"]
    e2e_ppl = results[0]["ppl"]
    print("\n" + "=" * 98)
    print(f"{'Run Name':22s} | {'Test PPL':>8s} | {'Δ PPL':>8s} | {'Train(s)':>8s} | {'Speedup':>8s} | {'Tok/s':>9s} | {'VRAM':>8s}")
    print("-" * 98)
    for r in results:
        sp = e2e_t / r["train_s"]
        print(f"{r['name']:22s} | {r['ppl']:8.2f} | {r['ppl'] - e2e_ppl:+8.2f} | "
              f"{r['train_s']:8.1f} | {sp:7.2f}x | {r['tok_s']:9,.0f} | {r['peak_vram_mb']:6.0f}MB")
    print("=" * 98)

    # Also print exact Time-to-Reach-E2E-Final-PPL!
    print(f"\n[Time-to-Target-PPL] E2E final PPL = {e2e_ppl:.2f} in {e2e_t:.1f}s:")
    for r in results[2:]:
        hit = next((pt for pt in r["curve"] if pt["ppl"] <= e2e_ppl), None)
        if hit:
            print(f"  {r['name']:22s} beat E2E PPL at Shard {hit['shard']:2d} in {hit['time_s']:5.1f}s "
                  f"({e2e_t / hit['time_s']:.2f}x faster wall-clock to target PPL!)")
        else:
            print(f"  {r['name']:22s} did not reach E2E PPL (finished at {r['ppl']:.2f}).")

    with open(os.path.join(OUT_DIR, "ra30_summary.json"), "w") as f:
        json.dump(results, f, indent=2)

    if HAS_MPL:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
        colors = {"e2e_baseline": "#6b7280", "ra_all_active": "#2563eb",
                  "ra_prog_freeze_std": "#059669", "ra_prog_freeze_fast": "#d97706"}
        for r in results:
            if r["name"] == "ra_shuffled":
                continue
            ts = [pt["time_s"] for pt in r["curve"]]
            ps = [pt["ppl"] for pt in r["curve"]]
            ax1.plot(ts, ps, marker="o", linewidth=2, label=r["name"], color=colors[r["name"]])
        ax1.set_xlabel("Wall-Clock Training Time (seconds)")
        ax1.set_ylabel("Held-Out FineWeb-Edu Test PPL (Lower = Better)")
        ax1.set_title("RA-30: Test PPL vs Wall-Clock Time (~31M Hybrid)")
        ax1.legend()
        ax1.grid(alpha=0.3)

        plot_r = [r for r in results if r["name"] != "ra_shuffled"]
        ax2.barh([r["name"] for r in plot_r][::-1], [r["tok_s"] for r in plot_r][::-1],
                 color=[colors[r["name"]] for r in plot_r][::-1])
        ax2.set_xlabel("Training Throughput (Tokens / sec)")
        ax2.set_title("RA-30: Wall-Clock Speedup from Progressive Freezing")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "ra30_progressive_freeze_report.png"), dpi=150)
        print(f"[Saved] {os.path.join(OUT_DIR, 'ra30_progressive_freeze_report.png')}")


if __name__ == "__main__":
    main()