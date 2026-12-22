# Representational Assimilation (RA) — RA-26 1.024B Checkpoint

**Owner:** Krushna Dere  
**Checkpoint Date:** 20 December 2026  
**Milestone:** RA-26 Passed — First 1.024B-Parameter Hybrid Student Trained with 0 Global Backprop in 7.95 GB VRAM  
**Verified Reference Script:** `ra26_1b_hybrid_a100_ra.py`  
**Saved Teacher-Free 1.024B Weights:** `RA26_1B_run/ra26_1b_student_teacher_free.pt`  
**Reference Runtime:** Google Colab A100-40GB (83.5 GB System RAM), Native BF16 + FlashAttention-2 (SDPA)

---

## 1. RA-26 Verified 1.024B Milestone Results

### Architecture & Setup
- **Teacher:** `WeiboAI/VibeThinker-1.5B` (`1,543,714,304` params, `L=28`, `D=1536`, `V=151,936`, BF16 `~3.1 GB`). Core taps: `[5, 10, 14, 18, 23]`. Permanently deleted from memory before student disk reload & evaluation.
- **Dataset:** `HuggingFaceFW/fineweb-edu` (`sample-10BT`, streaming) — **10,485,760 training tokens** (`20,480 × 512`, 40 rolling shards of `512 × 512` = 262k tokens), `128 × 512` val, `256 × 512` held-out test (strictly disjoint).
- **Student (`Hybrid1BStudentLM`):** **`1,024,117,248` total parameters** (`788,384,256` deep body + `235,732,992` untied factorized `151,936 ↔ 768 ↔ 1536` embeddings; **0 copied weights**; teacher-free disk reload `max_abs_diff = 0.00e+00`).
  - **24 layers** organized as **6 stages × `[3 Conv1d-GRU + 1 RoPE-GQA FlashAttention-2]`** (**75% attention-free**, 18 recurrent layers + 6 GQA attention layers).
  - **Core (Stages 0–4, 20 layers):** Trained via rolling-shard stage-local `MSE + 0.5 * Cosine` loss with zero prefix recomputation and CPU-offloaded inactive stage optimizers.
  - **Adapter (Stage 5, Layers 20–23 + `norm_f` + factorized `lm_head`):** Trained with exact Token-Sliced Cross-Entropy (0 gradient into Core).

### 5-Stage Core Assimilation $R^2$ (20 Deep Layers, 0 Global Backprop)
- **Shuffled Control:** `[-0.014, -0.013, -0.014, -0.016, -0.019]` *(zero leakage, zero anisotropy artifact)*
- **True VibeThinker Consensus:** **`[0.634, 0.568, 0.506, 0.475, 0.514]`**

### Main Benchmark Table (10.49M FineWeb-Edu Tokens, `SEQ_LEN=512`, A100-40GB)

| Arm | Tokens | Student Time | Peak VRAM (Abs) | Test PPL | Next-Tok Acc |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `e2e_1b_matched` (Full Global BP) | 10.49M | 1,641.6s | 28,510.6 MB | 248.96 | 18.83% |
| `ra26_1b_shuffled` (0 GBP Control) | 2.10M | 418.9s | 7,946.2 MB | 1,315.55 | 8.08% |
| `ra26_1b_hybrid_ra` (0 GBP, 0 Polish) | 10.49M | 2,090.3s* | **7,946.2 MB** | **155.93** | **21.34%** |

*\*Plus `334.0s` reusable teacher prefill across all 10.49M tokens.*

### Token-Efficiency Trajectory (RA vs Matched E2E)

| Shard / Tokens | 1.024B RA (0 GBP, 7.95 GB VRAM) | 1.024B E2E (Full BP, 28.51 GB VRAM) |
| :--- | :--- | :--- |
| Shard 10 (`2.62M` toks) | **365.42 PPL** (`16.61%` acc) | 574.12 PPL (`14.46%` acc) |
| Shard 20 (`5.24M` toks) | **239.70 PPL** (`18.50%` acc) | 386.48 PPL (`16.41%` acc) |
| Shard 30 (`7.86M` toks) | **179.90 PPL** (`20.44%` acc) | 286.96 PPL (`17.95%` acc) |
| Shard 40 (`10.49M` toks) | **155.93 PPL** (`21.34%` acc) | 248.96 PPL (`18.83%` acc) |

- **>2× Sample Efficiency:** 1.024B RA at **5.24M tokens (`239.70` PPL)** already beat 1.024B E2E at **10.49M tokens (`248.96` PPL)**.
- **3.59× Lower GPU VRAM:** `7.95 GB` vs `28.51 GB` (fits on an 8 GB consumer GPU while uncheckpointed E2E OOMs on a 24 GB L4/4090).
- **Qualitative Greedy Generation (`"In mathematics, a prime number is defined as"`):**
  - **1B E2E:** *"In mathematics, a prime number is defined as a result of the potential to be used to be used to be used to be used..."* (repetitive collapse)
  - **1B RA (0 GBP):** *"In mathematics, a prime number is defined as a function of a single unit. The term “the term” is used to describe a number of different types of materials."* (grammatical prose & punctuation)

### Honest Caveats & Guardrails Logged
1. **Teacher FineWeb-Edu PPL (`1,000.41`):** `VibeThinker-1.5B` is a math/code RL chat specialist; its output head is out-of-domain on raw web prose. Beating `1,000.41` does *not* mean the 10M-token student is smarter than VibeThinker — the honest win is **`155.93` vs `248.96` PPL** against matched 1B E2E.
2. **System RAM Offload:** Keeping GPU peak at `7.95 GB` used ~`34.3 GB` System RAM for inactive stage optimizers, and added ~27% wall-clock overhead vs A100-resident E2E (`2,090s` vs `1,642s`).
3. **E2E Warmup:** Neither arm used LR warmup in RA-26; future release benchmarks (**RA-27**) should use a clean base teacher (`Qwen/Qwen2.5-3B`, ~10 PPL) and include LR warmup + gradient checkpointing on E2E.

---

## 2. Full Experimental Arc (RA-15 → RA-26)

| Run | Scale & Student | Method | Verified Outcome |
| :--- | :--- | :--- | :--- |
| **RA-15b** | CIFAR-10 `Patch-Mixer` | 0-BP spatial ridge | **53.0%** vs 45.9% PCA-mixer vs 33.6% shuffled |
| **RA-18** | CIFAR-10 `TinyDiT-2x2` (2.79M) | 0-BP subspace init + EMA | `-14.7%` vs shuffled; **2.50×** speedup |
| **RA-20** | CIFAR-10 (4 CNNs → 0-BP) | 4-teacher Procrustes | Cos `-0.049 → 0.936`; **42.37%** beat all single teachers |
| **RA-23** | 33.4M 8L GRU (2.1M WT-2) | 3-LLM Procrustes (0 GBP) | **175.73** (0 GBP) / **174.07** (+polish) vs `174.36` E2E |
| **RA-24** | 33.4M 8L GRU (2.1M WT-2) | Token-Sliced CE + depth sweep | **171.30** (0 GBP, beat E2E `181.80`); **2.8×** less VRAM @ `L=32` |
| **RA-25** | 32.6M 8L Llama (2.1M WT-2) | RoPE+SwiGLU + Sliced CE | **174.06** (0 GBP) / **163.59** (+polish); **4.0×** less VRAM @ `L=32` |
| **RA-26** | **1.024B 24L Hybrid (10.5M FWE)** | **Rolling-shard 0-GBP RA** | **155.93 PPL vs 248.96 E2E (>2× sample eff., 7.95 vs 28.51 GB VRAM)** |

---

## 3. Immediate Next Step: RA-26b (Seam-Weld Polish & Release Eval)
- Load `RA26_1B_run/ra26_1b_student_teacher_free.pt` directly via `ra26b_1b_polish_and_eval.py`.
- Run **gradient-checkpointed low-LR E2E seam-weld polish** on fresh non-overlapping FineWeb-Edu tokens (`10.5M` default, scalable to `50M–200M` via checkpoint resume) with linear warmup + cosine decay + exact Token-Sliced CE.
- Benchmark held-out **FineWeb-Edu Test PPL** (identical test slice as RA-26) + **sample text generations** + teacher-free release checkpoint export.
