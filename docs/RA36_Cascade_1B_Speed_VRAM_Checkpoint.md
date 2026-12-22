# Representational Assimilation — RA-36 Checkpoint (1.02B Triple-Crown & Cascade Speed/VRAM Frontier)

**Date:** December 21, 2026

**Owner:** Krushna Dere (`Notty Bro` / `Avatar-5.5`)

**Model Family:** Wigip — **Wigip Delta** (1B edge), **Wigip Para** (3B–14B), **Wigip Evo** (35B+), **Wigip Lambda** (future flagship)

**Hardware Benchmarked:** Google Colab NVIDIA L4 (24 GB VRAM, Ada Lovelace `sm_89`, native BF16) + Live Kaggle 2× T4 (`RA-27`)

## 1. Headline Milestones

### A. RA-36 — 1.02B Triple-Crown Win on 1× NVIDIA L4 (`WigipDelta1B`)

For the first time at **1.02B scale** (`1,018,886,912` parameters: 4 stages × 6 layers = 24L hybrid, 20 `CausalGatedShortConv` + 4 `RoPEGQA`, `d=1792`, untied bottleneck `emb_dim=512`), 1-stage-at-a-time Cascade RA beat a **fair, `torch.compile`-optimized, compiled-CE E2E baseline** simultaneously on **VRAM, wall-clock speed, and perplexity** (`1.05M` FineWeb-Edu tokens, `gpt2-large` `k=256` PCA teacher targets, `B=8`, `SLICE=1024`, `Reload=0.0e+00`):

| Run Name (1.02B on L4) | Test PPL | Δ PPL | Acc | Train(s) | Raw Speed | Tok/s | Peak VRAM | VRAM Save | Time to Beat E2E | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| `e2e_1b_compiled` | 997.77 | +0.00 | 11.94% | 259.9s | 1.00× | 4,034 | 17,181 MB | 1.00× | — | 
| `cascade_1b_full` (`SEQ=256`) | **526.30** | **-471.48** | **16.43%** | 292.3s | 0.89× | 3,588 | **5,933 MB** | **2.90×** | 248.7s (**1.05×** faster) | 
| `cascade_1b_seq128` (`Ph0-2 SEQ=128`) | **583.80** | **-413.97** | 15.96% | **241.6s** | **1.08×** | **4,340** | **5,934 MB** | **2.90×** | **198.0s (1.31× faster)** | 

* **Sub-6 GB 1B Training:** `5,933 MB` (`5.93 GB`) peak VRAM — `2.90×` less than compiled E2E (`17.18 GB`) and `858 MB` lower than the live Kaggle `RA-27` run (`6.79 GB`).

* **Stage R² Alignment:** `cascade_1b_full` `[0.835, 0.677, 0.526]` | `cascade_1b_seq128` `[0.810, 0.652, 0.513]`.

* **Stage Timing Breakdown (`cascade_1b_seq128`):** Phases `[44.32, 42.56, 42.36, 69.80]s` | Handoffs `[14.08, 14.25, 14.24]s`.

### B. Live Kaggle 2× T4 `RA-27` Update (`Wigip Delta-1B`, `Qwen2.5-3B` Teacher)

Pure 0-GBP training continues stably at `510–511 tok/s`, `6,791 MB` VRAM, `14.5–15.5 GB` RAM:

* **Shard 60** (`7.86M` toks): `155.70` PPL | `21.46%` acc | CE `5.0479`

* **Shard 100** (`13.11M` toks): Refreshed Procrustes `R² = [0.819, 0.709, 0.679, 0.650, 0.585]`

* **Shard 120** (`15.73M` toks): **`112.20` PPL | `23.64%` acc | CE `4.7202` nats**

* **Shard 130** (`17.04M` toks): Steady at `511 tok/s`, `6,791 MB` VRAM, `14.5 GB` RAM

## 2. Scaling Proof: Why Cascade Gets Stronger at Larger Scale

At 104M, the fixed `~850 MB` Triton scratch buffer from `torch.compile(ce_chunk_fn)` and the `50k`-vocab `lm_head` dominate runtime and memory. At 1.02B, the 24-layer backbone (`965M` params) dominates, flipping Cascade into a simultaneous speed and VRAM win:

| Scale (Model) | E2E Compiled | Best Fast Cascade (`SEQ=128` Ph0-2) | Raw Speedup | Time-to-Beat-E2E | VRAM Ratio | Δ PPL | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **104M** (`RA-35`) | `703.20` PPL / `52.3s` / `3,137 MB` | `414.94` PPL / `54.2s` / `2,685 MB` | 0.96× | 1.29× (`40.5s`) | 1.17× | \-288.26 | 
| **1.02B** (`RA-36`) | `997.77` PPL / `259.9s` / `17,181 MB` | **`583.80` PPL / `241.6s` / `5,934 MB`** | **1.08×** | **1.31× (`198.0s`)** | **2.90×** | **-413.97** | 

## 3. Complete Speed & VRAM Lever Ledger (`RA-30` → `RA-36`)

| Exp | Lever Tested | Scale | Key Verified Result | Verdict | 
| ----- | ----- | ----- | ----- | ----- | 
| `RA-30` | Blind early progressive freezing (Shard 4) | 34M | `828.33` PPL vs `722.30` all-active (`R²=0.063` starved Stage 0) | **Rejected** | 
| `RA-30b` | **1-Stage-at-a-Time Bottom-Up Cascade** | 34M | `613.06` PPL (`-108.8` vs simultaneous RA), `1,663 MB` (`2.05×` VRAM save) | **Core Breakthrough** | 
| `RA-30c` | **Zero-Redundancy Prefix Handoff** (CPU BF16 buffer) | 34M | Cut Cascade `72.1s → 55.7s` (`617.30` PPL); confirmed `SLICE=4096` inflates VRAM | **Kept** (keep `SLICE=1024`) | 
| `RA-31` | 1-Stage-on-GPU Offloading at 104M + Shuffled Control | 104M | `355.43` PPL (`2,309 MB`, `2.01×` save) vs E2E `726.07` (`4,646 MB`), Shuffled `2,245.97` | **Kept** | 
| `RA-32` | **Lever #2: `k=256` PCA Subspace + `torch.compile`** | 104M | `372.45` PPL, `1,818 MB` (`1.98×` save vs compiled E2E), 5× smaller teacher cache (`65–73%` var) | **Kept** | 
| `RA-33` | `BATCH_INTERNAL=64` in Phases 0–2 | 104M | `+117` PPL (`489.40`) from 4× step starvation for `-1s`; caught unwarmed `eval()` JIT bug | **Rejected `B=64`**; kept eval pre-warm | 
| `RA-34` | **Lever #4: Compiled Chunked CE** + Lever #3: Top-64 KL | 104M | Compiled CE cut Ph3 `35.4s → 21.3s`, first wall-clock beat (`50.1s` vs `51.9s`); KL added `+3.25s` + `218s` cache & distorted 8-sh PPL (`847.76`) | **Kept Lever #4**; **Dropped KL for speed** | 
| `RA-35` | Lever #5 (`[8,8,8,10]`) + **Lever #6 (`SEQ=128` Ph0-2)** | 104M | `[8,8,8,10]` hit `1.69×` speed but lost `+230` PPL (`610–638`); `SEQ=128` full cut `10.6s` (`414.94` PPL, `1.29×` time-to-PPL) | **Rejected `[8,8,8,10]`**; **Kept Lever #6** | 
| `RA-36` | **Full Recipe at 1.02B (`WigipDelta1B`)** | **1.02B** | **`5.93 GB` VRAM (`2.90×` save), `1.08×` raw speed (`1.31×` time-to-PPL), `-414` to `-471` PPL** | **Locked-In 1B Recipe** | 

## 4. Locked-In Single-GPU Recipe & Non-Negotiable Invariants

**Locked-In Cascade RA Recipe (`RA-36`):**

1. **Architecture:** Untied bottleneck `tok_emb` / `lm_head`, hybrid `CausalGatedShortConv` + `RoPEGQA` (`dh=128`), `SwiGLU`, `RMSNorm`.

2. **Alignment:** Per-token `LayerNorm` (`normalize_repr`), lossless `S -> T` mean-centered Generalized Orthogonal Procrustes refreshed every 4 shards, compact `k=256` PCA teacher targets.

3. **Training & Memory:** 1-stage-at-a-time bottom-up Cascade with CPU stage offloading, zero-redundancy pinned BF16 prefix handoff, pre-warmed `train()` and `eval()` `torch.compile` graphs, compiled chunked CE (`SLICE=1024`), and causally exact `[:, :128]` prefix crops in Phases 0–2 (`cascade_1b_seq128` for speed; `SEQ=256` for max PPL).

4. **Scientific & Safety Invariants:** `0` copied teacher weights; `0` teacher tensors at inference; teacher deleted before student evaluation; disk reload verified `0.0e+00` on every run; matched Shuffled Controls and fair compiled E2E baselines; proxy-teacher frontier extraction kept private until anti-RA defenses are studied.

## 5. Active Artifacts & Next Steps

**Key Scripts in Workspace:**

* `ra31_cascade_100m_l4.py` (104M Cascade + Shuffled Control)

* `ra32_lever2_subspace_compile_100m_l4.py` (`k=256` PCA + `torch.compile`)

* `ra34_lever3_4_compiled_ce_kl_100m_l4.py` (Compiled Chunked CE + Top-64 KL ablation)

* `ra35_speed_vram_frontier_100m_l4.py` (104M Levers #5 & #6 Pareto frontier)

* `ra36_cascade_1b_vram_speed_l4.py` (**1.02B Triple-Crown benchmark**)

**Next Phase Options:**

1. **`Wigip Para-3B` OOM-Boundary Proof (Colab L4):** Run a 3B 6-stage Cascade RA vs E2E test on the same 24 GB L4 — demonstrating Cascade trains cleanly under \~10–12 GB while E2E OOMs.

2. **Lever #7 — Bubble-Free Multi-Chip Stage Pipeline (Kaggle 2× T4 / TRC TPU):** Stream all stages simultaneously across 2–4 chips with zero backward communication for `2×–4×` raw wall-clock speedup at zero quality loss.

3. **Google TRC Proposal & JAX/XLA Port:** Package `RA-26` through `RA-36` into a formal TRC application targeting `v4`/`v5e`/`v6e` slices for a `10B–50B` token `Wigip Delta-1B` / `Wigip Para-3B` pretraining run.