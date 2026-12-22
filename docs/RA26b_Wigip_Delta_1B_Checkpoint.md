# RA-26b Checkpoint: Wigip Delta-1B Public Release & RA-27 Roadmap

**Author:** Krushna Dere

**Project:** Representational Assimilation (RA) — Wigip Model Family (`Wigip Delta`, `Wigip Para`, `Wigip Evo`, `Wigip Lambda`)

**Date:** December 20, 2026

**Status:** RA-26 & RA-26b Complete (`100.72` PPL, `25.76%` Acc, `0.00e+00` reload diff) | Public HF Release Script Ready

## 1. Executive Milestone Summary

**Wigip Delta-1B** (`Hybrid1BStudentLM`, `1,024,117,248` parameters, **75% attention-free** with 18 Conv-GRU + 6 RoPE-GQA layers) completed both its **0-Global-BP Representational Assimilation** phase (RA-26, 10.49M FineWeb-Edu tokens) and its **Seam-Weld Polish** phase (RA-26b, +10.49M fresh non-overlapping FineWeb-Edu tokens = **20.97M total tokens**).

* **Zero copied teacher weights**; **zero teacher tensors or caches at inference**; verified exact disk reload (`max_abs_diff = 0.00e+00`).

* **3.59x lower peak VRAM** during RA-26 assimilation (`7.95 GB` vs. `28.51 GB` matched E2E) while cutting held-out test perplexity from `248.96` (E2E) to `155.93` (RA 0-GBP) at 10.49M tokens.

* **Seam-Weld Polish (RA-26b)** dropped held-out test perplexity another **-55.21 PPL** down to **`100.72` PPL** (`25.76%` next-token accuracy) over a 151,936-token vocabulary, with the curve still sloping downward at Step 640.

## 2. Verified Architecture & Training Metrics

### Model Geometry (`Hybrid1BStudentLM`)

* **Total Parameters:** `1,024,117,248` (`788,384,256` body + `235,732,992` untied factorized `151,936 <-> 768 <-> 1,536` embeddings)

* **Depth & Layout:** 24 layers = 6 stages x `[3x HybridRecurrentBlock (Conv1d-k4 + GRU + SwiGLU) + 1x HybridGQABlock (RoPE + 12Q/4KV GQA + SwiGLU)]`

* **Width & Context:** `D_MODEL = 1536`, `FFN_HIDDEN = 4096`, `SEQ_LEN = 512` (`max_len = 2048`)

* **Teacher (Training Only):** `WeiboAI/VibeThinker-1.5B` (`1.54B`, `L=28, D=1536, V=151,936`, taps `[5, 10, 14, 18, 23]`; reusable 10.49M prefill time `334.0s` = `31.4k tok/s` on A100-40GB)

### Benchmark Comparison (FineWeb-Edu Held-Out Test Set, Colab A100-SXM4-40GB)

| Arm / Stage | Total Tokens | Backprop Mode | Wall Time | Peak VRAM | Test PPL | Next-Token Acc | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| `e2e_1b_matched` (Baseline) | 10.49M | Full E2E | 1,641.6s | 28,510.6 MB | 248.96 | 18.83% | 
| `ra26_1b_shuffled` (Control) | 2.10M | 0-Global-BP | 418.9s | 7,946.2 MB | 1,315.55 | 8.08% | 
| **RA-26 Hybrid RA (Pre-Polish)** | **10.49M** | **0-Global-BP** | **2,090.3s** | **7,946.2 MB (3.59x less)** | **155.93** | **21.34%** | 
| **RA-26b Seam-Weld Polish** | **20.97M** | **+10.49M Grad-Ckpt E2E** | **2,238.4s** | **18,392.2 MB** | **100.72** | **25.76%** | 

* **RA-26 Stage-Local** $R^2$ **(5 stages):** True RA `[0.634, 0.568, 0.506, 0.475, 0.514]` vs. Shuffled Control `[-0.014, -0.013, -0.014, -0.016, -0.019]`.

* **RA-26b Polish Trajectory (`BS=32`, `MICRO_BS=8`, `WARMUP=60`, `LR_MAX=2.5e-4`):**

  * Step `0` (`+0.00M` fresh): `155.93` PPL | `21.34%` acc

  * Step `160` (`+2.62M` fresh): `168.38` PPL | `20.96%` acc (expected unfreezing dip across `.detach()` stage seams)

  * Step `320` (`+5.24M` fresh): `131.01` PPL | `23.34%` acc

  * Step `640` (`+10.49M` fresh): **`100.72` PPL** | **`25.76%` acc**

### Qualitative Assessment (5 Nucleus-Sampled Prompts, `T=0.7, top_p=0.9`)

* **Strengths:** Clean English syntax, punctuation, paragraph formatting, and consistent domain locking across mathematics, astronomy, machine learning, Python/software, and biology.

* **Expected Limits at 21M Tokens:** Factual accuracy and multi-sentence reasoning are not yet present (standard at 21M tokens even for dense Transformer baselines).

### Honest Scientific Caveats (Always Retain in Public Releases)

1. **Token Accounting:** Polished `100.72` PPL is at **20.97M total tokens** (`10.49M` RA + `10.49M` polish), whereas the RA-26 E2E baseline (`248.96` PPL) stopped at `10.49M` tokens. Direct apples-to-apples comparison is `155.93` vs. `248.96` at `10.49M`.

2. **Teacher Domain Mismatch:** `VibeThinker-1.5B` is a math/code-RL model (`1,000.41` PPL on raw FineWeb-Edu prose); never claim Wigip Delta-1B outperforms its teacher.

3. **Why RA Excels on LLMs vs. Image Diffusion:** LLMs have timestep-invariant semantic subspaces and discrete token snapping; image diffusion has timestep-shifting subspaces ($t \in [0, 1]$) and continuous iterative error compounding across 20–50 denoising steps (future diffusion RA requires timestep-bucketed Procrustes rotations + short E2E seam-weld).

## 3. Systems, Throughput & Scaling Physics

Anchored to measured RA-26 A100-40GB speeds (`31.4k tok/s` 1.5B prefill; `5.0k tok/s` 1B RA student) scaled by T4's \~4.8x lower FP16 Tensor Core compute and memory bandwidth:

| Target Scale | 3B Teacher Prefill (2x T4) | 1B Student RA Train (2x T4) | Total 2x T4 Time | Kaggle Free Quota (30 hr/wk) | 
| ----- | ----- | ----- | ----- | ----- | 
| **100M tokens (RA-27)** | \~3.5 hrs | \~11 hrs | **\~15 hrs** | **Half a week (2 sessions)** | 
| **1B tokens** | \~35 hrs | \~111 hrs | **\~146 hrs** | **\~5 weeks** | 
| **10B tokens** | \~347 hrs | \~1,111 hrs | **\~1,458 hrs** | **\~49 weeks (use grants)** | 

* **Storage vs. Live Streaming Rule:** Storing 5 tapped layers in INT8 takes \~`1.0 TB` per 100M tokens (3B teacher) and \~`10.2 TB` per 1B tokens. Because a 3B teacher on `cuda:0` (\~3.5k–4k tok/s) is \~3x faster than the 1B student on `cuda:1` (\~1.2k tok/s), **live streaming into RAM beats Hugging Face disk caching in both speed and cost** (0s extra wall time, 0 bytes uploaded). Offline caching only pays off when reusing a single 35B+ teacher pass across many student experiments.

* **Frontier-Scale Thesis (500B Student / 3T Teacher / 1T Tokens):** Offline target storage is impossible (\~327 EB); online FP8/INT8 streaming is mandatory. Crucially, `.detach()` stage walls eliminate backward pipeline dependencies across nodes (**zero-bubble decoupled parallel pipeline training**), slashing the cost of porting existing world knowledge into faster architectures so compute budgets go toward RL and reasoning.

## 4. Active Artifacts & Public Release

* `ra26_1b_hybrid_a100_ra.py` — 1.024B 0-Global-BP RA training & matched E2E benchmark

* `ra26b_1b_polish_and_eval.py` — Gradient-checkpointed BF16 seam-weld polish & qualitative eval

* `push_wigip_delta_1b_to_hf.py` — Converts FP32 `.pt` weights to BF16 `model.safetensors` (\~2.05 GB), bundles standalone `modeling_wigip.py`, `config.json`, tokenizer files, `ra26b_report.png`, `ra26b_summary.json`, an honest `README.md` Model Card, and backs up the pure 0-GBP checkpoint (`checkpoints/ra26_0gbp_pre_polish/model.safetensors`).

## 5. Next Milestone: RA-27 (Bulletproof 50M–100M Public Benchmark)

1. **Clean Base Teacher:** Replace math-RL `VibeThinker-1.5B` with **`Qwen/Qwen2.5-3B`** (clean general-domain base teacher), optionally testing 2-teacher triangulation (`Qwen2.5-3B + VibeThinker-1.5B`).

2. **Airtight E2E Baseline:** Give the matched 1.024B E2E baseline full **LR warmup + cosine decay + gradient checkpointing** and evaluate both E2E and RA+Polish at the **exact same final token count** (50M–100M tokens).

3. **Zero-Cost Resumable Kaggle 2x T4 Pipeline:** Pin teacher prefill to `cuda:0` and student RA training to `cuda:1` with automatic shard-level resume across 12-hour Kaggle commit sessions (\~15 hrs total for 100M tokens).

4. **Standard Downstream Benchmarks:** Add zero-shot **BLiMP** (and PIQA / ARC-Easy / HellaSwag at 100M tokens) plus token-matched comparisons against **`EleutherAI/pythia-1b`** early checkpoints—building the exact reproducible evidence package to apply for free **Google TPU Research Cloud (TRC)** or **Hugging Face / Modal** compute grants for the 1B–10B token breakthrough run.