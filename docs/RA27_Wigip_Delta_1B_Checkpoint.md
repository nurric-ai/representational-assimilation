# RA-27 & Wigip Delta-1B — Research Checkpoint

**Date:** December 20, 2026

**Project:** Representational Assimilation (**RA**) — **Wigip** Model Family

**Owner:** Krushna Dere (`Notty Bro` / `Avatar-5.5`)

**Status:** RA-27 actively running on Kaggle 2× T4 (`RA_TRAINING_RUN1_PART2`); public `Wigip Delta-1B` (RA-26b) released on Hugging Face; TPU Research Cloud (TRC) & RA v2 (information-per-token) planning underway.

## 1. Model Family & Non-Negotiable Rules

* **Wigip Family Tiers:** `Wigip Delta` (edge / 1B class), `Wigip Para` (mid-size 3B–14B), `Wigip Evo` (frontier 35B+), `Wigip Lambda` (future flagship).

* **Zero Teacher Leakage:** `0` copied teacher weights; `0` teacher tensors or caches at inference; teachers permanently deleted before evaluation; disk reload max-abs-diff verified `< 1e-4` (`0.00e+00` achieved).

* **Honest Attribution:** Always separate **0-Global-BP RA** from **Seam-Weld Polish**, report full cumulative token counts, and pair runs with **Shuffled Target Controls** and fair warmed-up **E2E Backprop** baselines.

* **Safety / Release Stance:** Keep **proxy-teacher frontier extraction** (prefilling closed-API outputs through an open proxy teacher) private until anti-RA / proxy-distillation defenses are investigated. Clean open-data benchmarks (`FineWeb-Edu`, `Qwen2.5-3B` → `Wigip Delta-1B`) proceed openly.

## 2. Verified Experimental Progression (RA-24 → RA-27)

| Experiment | Hardware & Student | Teacher & Data | Mode & Tokens | Peak VRAM | Test PPL (Acc) | Notes | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **RA-24** | Kaggle T4, 33.37M GRU | WikiText-2 | 0-GBP RA, 2.1M | \~2.8× less at L=32 | **171.30** vs E2E 181.80 | `local_ra_exact_sliced` beat E2E | 
| **RA-25** | Kaggle T4, 32.55M TinyLlama | WikiText-2 | 0-GBP + 200 polish, 2.1M | 1.14 GB vs 1.47 GB (\~4.0× at L=32) | 174.06 → **163.59** vs E2E 167.20 | Pure Transformer student | 
| **RA-26** | Colab A100-40GB, `Wigip Delta-1B` (1.024B) | `VibeThinker-1.5B`, FineWeb-Edu | 0-GBP RA, 10.49M | **7.95 GB** vs E2E 28.51 GB (3.59× less) | **155.93** (21.34%) vs E2E 248.96 (18.83%) | Shuffled 2.1M control: 1,315.55 PPL (8.08%) | 
| **RA-26b** | Colab A100-40GB, `Wigip Delta-1B` | +10.49M fresh FineWeb-Edu | Seam-Weld Polish, 20.97M total | 18.39 GB | **100.72** (25.76%) | Released publicly on HF (BF16 `model.safetensors`); reload `0.00e+00` | 
| **RA-27 (Live)** | Kaggle 2× T4, `Wigip Delta-1B` | `Qwen/Qwen2.5-3B`, FineWeb-Edu | Pure 0-GBP RA (resumable to 100M) | **6.79 GB** GPU / 14.5–15.7 GB RAM | **155.70** (21.46%) at Shard 60 (7.86M) | Already beat RA-26's 10.49M finish with 25% fewer tokens | 

## 3. Live RA-27 Trajectory (`RA_TRAINING_RUN1_PART2`)

* **Setup:** `ra27_kaggle_2xt4_100m.py` — `cuda:0` frozen `Qwen/Qwen2.5-3B` teacher, `cuda:1` `Wigip Delta-1B` student, rectangular Procrustes (`1536 ↔ 2048`) refreshed every 50 shards, native FP16 Tensor Cores + `GradScaler`, disk-backed `/tmp/` stage optimizers + `libc.malloc_trim(0)`, split checkpointing, 11h session guard (`~510–519 tok/s`).

* **Resolved Engineering Blockers:**

  1. T4 software-emulated BF16 bug → gated BF16 behind `compute capability >= 8`.

  2. Multi-GPU `cudaErrorIllegalAddress` → removed `ThreadPoolExecutor` race and enforced explicit `torch.cuda.device(...)` + `synchronize()`.

  3. 30 GB System RAM OOM at Shards 20–21 → disk-backed `/tmp/` optimizers + split checkpointing + `malloc_trim(0)` stabilized RSS at `14.5–15.7 GB`.

| Checkpoint | Cumulative Tokens | Test PPL | Test Acc | CE (nats) | Comparison | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| Shard 20 | 2.62M | 334.01 | 17.44% | 5.8112 | \-31.4 PPL vs RA-26 (365.42); far ahead of E2E (574.12) | 
| Shard 40 | 5.24M | 204.69 | 19.72% | 5.3215 | \-35.0 PPL vs RA-26 (239.70); beat E2E 10.49M (248.96) at half the tokens | 
| Shard 50 | 6.55M | — | — | — | Refreshed Procrustes $R^2$: `[0.768, 0.646, 0.619, 0.584, 0.485]` (up from RA-26 `[0.634..0.514]`) | 
| Shard 60 | 7.86M | **155.70** | **21.46%** | **5.0479** | Beat RA-26's full 10.49M finish (155.93); -131.3 PPL vs E2E at 7.86M (286.96) | 

## 4. TPU Research Cloud (TRC) & Compute Scaling Plan

* **Expected Indie Grant:** Free temporary Cloud TPU quota (typically 30-day renewable window; 2026 grantees report spot `v6e`/`v5e` and on-demand/spot `v4` slices). Requires public sharing of research + TRC acknowledgment.

* **Prerequisites Before Applying:**

  1. Line up a verified GCP billing account/card (TPUs are free, but GCS storage & small driver VMs are billed).

  2. Port the student architecture away from sequential `nn.GRU` to TPU-friendly **gated short convolutions + SWA** (LFM3-style) or **chunked Kimi Delta Attention (KDA)** in JAX/Flax or PyTorch/XLA, validated first on the untouched **20h Kaggle TPU quota**.

* **Realistic Targets on TRC (`~10B–50B` RA tokens over 30 days on an 8-chip slice):**

  * **High confidence:** Beat matched E2E and challenge `Pythia-1B` (300B tokens) in the \~12–18 PPL range.

  * **Stretch (with renewals):** Approach `Llama-3.2-1B` / `Qwen2.5-1.5B` base PPL using a 7B–14B teacher.

  * **Out of reach for 1 slice:** `LFM3-1.7B` (22T tokens + 6-teacher MOPD) requires multi-pod scale or lab/grant backing unlocked by the 10B–50B proof.

## 5. RA v2 Research Agenda: Squeezing More Information Per Token

1. **Residual Delta (**$\Delta h$**) Supervision:** Supervise the stage transformation $\Delta h = h_{\text{out}} - h_{\text{in}}$ in Procrustes-aligned coordinates so stages cannot coast on the identity/residual stream.

2. **Sparse Top-**$K$ **Logit Distillation (Final Stage):** Cache top-64 / top-128 teacher logits per token and add KL divergence alongside hard-label CE to capture dark knowledge on ambiguous continuations.

3. **Hard-Token / Entropy Weighting:** Weight stage-local RA loss by teacher entropy or student-teacher surprise so gradient budget focuses on reasoning and factual tokens rather than easy function words.

4. **Chunk-Local Relational Geometry (**$H H^\top$ **/ CKA):** Match within-sequence token-to-token similarity matrices inside each stage to transfer attention/routing structure across incompatible architectures without extra parameters.

5. **Multi-Token Lookahead (MTP-RA):** Add a lightweight auxiliary head predicting $h_{t+1}$ / $t+2$ in teacher space to force earlier stages to build predictive representations.

6. **Multi-Teacher Assimilation:** Project domain-specialist teachers (e.g., math/code + general prose) into shared student stage coordinates to compound knowledge per token.

## 6. Immediate Next Steps

1. Monitor `RA_TRAINING_RUN1_PART2` through **Shard 80 (10.49M)**, **Shard 100 (13.11M)**, and Session 1 auto-save (\~21M), then resume Session 2 toward 50M–100M tokens.

2. Run RA-27 companion controls: warmed-up gradient-checkpointed `RUN_MODE="e2e"`, `RUN_MODE="shuffled"`, and exact test-slice `Qwen2.5-1.5B` / `3B` PPL floor check.

3. Prototype 1–2 high-leverage **RA v2** upgrades (starting with $\Delta h$ **Residual-Delta Loss + Top-**$K$ **Sparse KL**) on a fast 2M–5M ablation to measure the exact PPL gain per token before the TRC run.

4. Draft the TRC research proposal once RA-27 hits 20M–50M tokens with matched E2E and shuffled controls.