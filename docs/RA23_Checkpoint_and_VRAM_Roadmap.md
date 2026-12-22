# Representational Assimilation (RA) — RA-23 Checkpoint & VRAM Reduction Roadmap

**Owner:** Krushna Dere

**Checkpoint Date:** 19 December 2026

**Milestone:** RA-23 Passed (2.1M-Token 8-Layer Non-Transformer Recurrent LM, 0 Global Backprop)

**Verified Reference Script:** `ra23_deep_llm_multimillion.py`

**Reference Runtime:** Kaggle T4 GPU (16 GB VRAM), PyTorch AMP (FP16)

## 1. Core Thesis & Non-Negotiable Verification Rules

Representational Assimilation (RA) tests whether internal computation from frozen pretrained teacher(s) can be transferred into a **genuinely different student architecture** via geometric alignment (Generalized Orthogonal Procrustes) and **block/stage-local supervision (0 global backprop)**—eliminating $O(\text{depth})$ global backprop memory while maintaining competitive performance.

Every experiment from this checkpoint onward must satisfy five strict rules:

1. **Zero Copied Weights:** 0 parameters copied from any teacher into the student.

2. **Zero Teacher Dependency at Inference:** All teachers permanently deleted from VRAM before student evaluation; student saved to disk, reloaded cleanly, and verified with `max_abs_diff < 1e-4` (RA-23 verified `0.00e+00`).

3. **Explicit Accounting:** Distinguish strictly between **0-BP** (closed-form ridge / Procrustes) and **0-Global-BP** (stage/block-local AdamW with `.detach()` between stages). Report exact total, core, and adapter parameter counts.

4. **Matched Controls & Apples-to-Apples VRAM:** Every positive arm must beat a matched **Shuffled Target Control** and benchmark against a full **E2E Backprop** baseline using identical loss chunking and zero teachers on GPU.

5. **Brutal Honesty on Quirks:** Report negative results, failed ablations, and measurement artifacts explicitly.

## 2. RA-23 Verified Checkpoint Results

### Setup & Architecture

* **Teachers (3 distinct pretrained Transformers, shared 50,257 GPT-2 BPE tokenizer):**

  * `openai-community/gpt2` (`124.4M` params, WikiText-2 Test PPL `61.1`)

  * `EleutherAI/gpt-neo-125m` (`125.2M` params, WikiText-2 Test PPL `67.0`)

  * `openai-community/gpt2-medium` (`354.8M` params, WikiText-2 Test PPL `44.4`)

* **Dataset:** `Salesforce/wikitext` (`wikitext-2-raw-v1`), packed to `16,384 × 128` = **2,097,152 training tokens** (`256 × 128` val, `256 × 128` test).

* **Student:** 8-layer `DeepGatedRecurrentLM` (`D=256`, **33,367,040** total params; **7,634,944** recurrent core params; **0 attention**, **0 copied weights**).

  * Each `RecurrentBlock`: `LayerNorm → Causal Depthwise Conv1d (k=4) + SiLU → GRU → Sigmoid Gate Residual → LayerNorm → SwiGLU FFN (2.5×)`.

  * **Core (Blocks 0–5):** Trained in 3 independent 2-block stages (`450` local steps/stage, `MSE + 0.5 * Cosine` loss) targeting the 3-LLM mean-centered Procrustes consensus at 25%, 50%, and 75% depth. Zero gradient flows across stages.

  * **Adapter (Blocks 6–7 + `norm_f` + `lm_head`):** Trained for `1,200` steps with 4-chunk cross-entropy (`BATCH_SIZE=32`, `N_CHUNKS=4`, `cb=8`) with Core + `tok_emb` frozen.

* **Consensus Streaming:** Pass A calibrated unwhitened mean-centered PCA + 6-iteration Generalized Orthogonal Procrustes on `1,536` sequences (0 BP). Pass B streamed all `2.1M` tokens one teacher at a time into 3 FP16 CPU consensus buffers (`<4 GB` RAM), then deleted all teachers from VRAM.

### Geometric Alignment & Stage Assimilation

* **Centered Cross-LLM Procrustes Cosine (held-out val):**

  * Depth 1 (25%): `-0.09 → 0.68`

  * Depth 2 (50%): `0.06 → 0.73`

  * Depth 3 (75%): `0.00 → 0.73`

* **Stage-Local Held-Out** $R^2$ **(0 Global BP):**

  * Shuffled Control: `[0.529, 0.403, 0.267]`

  * True 3-LLM Consensus: **`[0.813, 0.786, 0.706]`**

### Main Benchmark Table (Teacher-Free Disk Reload Diff: `0.00e+00`)

| Arm | Training Mode | Wall Time | Pure Student VRAM $\Delta$ | Step 600 PPL | Final Test PPL | Next-Tok Acc | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| `e2e_from_scratch` | Full 8L E2E (4-chunk CE) | 290.3s | 2,598.8 MB | 212.11 | **174.36** | 25.69% | 
| `local_ra_shuffled` | 0 Global BP (Shuffled) | 207.2s | 2,456.4 MB | 758.39 | 531.92 | 16.75% | 
| `local_ra_zero_global_bp` | 0 Global BP (True 3-LLM) | **206.5s** | 2,456.4 MB | **197.02** | **175.73** | 24.35% | 
| `local_ra_plus_polish` | 0 Global BP + 200 E2E Polish | 255.1s\* | 1,181.6 MB† | — | **174.07** | 24.76% | 

*\*`local_ra_plus_polish` total student time = `206.5s` (stage-local + adapter) + `48.6s` (200 polish steps) = `255.1s`, still faster than `290.3s` E2E.*

*†Measurement caveat: `1,181.6 MB` for `local_ra_plus_polish` is a `base_mem` reset artifact (previous arm's cached allocations were still counted in `base_mem`). True apples-to-apples VRAM for polish is roughly equal to E2E (`~2,600 MB`).*

### Key Takeaways from RA-23

* **Matched E2E Without Global Backprop:** `local_ra_zero_global_bp` beat E2E at Step 600 (`197.02` vs `212.11`), reached **`99.3%` of E2E's NLL improvement** by Step 1200 (`175.73` vs `174.36`), and achieved **`51.2%` of GPT2-124M's NLL gap**—in **29% less student wall-clock time** (`206.5s` vs `290.3s`).

* **Outperformed E2E with 1/6th Polish:** Adding 200 light polish steps beat E2E outright (`174.07` vs `174.36`, `51.6%` of GPT2-124M gap) while still finishing faster (`255.1s` vs `290.3s`).

* **True Knowledge Transfer Proven:** Identical 0-global-BP architecture on shuffled targets collapsed to `531.92` PPL (`3.03×` worse), proving the 6 frozen recurrent core layers genuinely assimilated transferable multi-LLM computation.

## 3. Complete Experimental Arc (RA-15 → RA-23)

| Run | Domain & Student | Method | Verified Outcome | Key Lesson | 
| ----- | ----- | ----- | ----- | ----- | 
| **RA-15b** | CIFAR-10 Vision (`Patch-Mixer`) | 0-BP spatial ridge | **53.0%** vs 45.9% PCA-mixer vs 33.6% shuffled | Unwhitened PCA + spatial preservation unlocks 0-BP cross-arch transfer. | 
| **RA-17b** | CIFAR-10 Diffusion (`TinyDiT-4x4`, 3.33M) | 0-BP subspace RA init + `x0` AdamW | Rollout `0.0176` vs `0.0288` random (`1.3×` speedup) | Subspace init works; full-rank ridge destroys residual pathways. | 
| **RA-18** | CIFAR-10 Diffusion (`TinyDiT-2x2`, 2.79M) | 5-arm factorial + EMA (`0.995`) | `ra18_init_only` `-14.7%` vs shuffled; `init+align` **`2.50×`** speedup | Cleanly passed all controls; eliminated tile seams; `x0`-MSE caused low-`t` grain. | 
| **RA-19** | CIFAR-10 Diffusion (`TinyDiT-2x2`, 2.79M) | 0-Global-BP block-local + `v`-pred | `0.0311` vs `0.0782` shuffled (E2E `0.0160`) | `v`-pred killed graininess; pure 0-global-BP formed coherent images but trailed E2E. | 
| **RA-20** | CIFAR-10 Vision (4 CNNs → 0-BP) | 4-teacher Generalized Procrustes | Cos `-0.049 → 0.936`; 4-teacher **`42.37%`** beat all single teachers | Multi-architecture consensus triangulation beats every individual teacher. | 
| **RA-21** | Multi-LLM (`TinyGatedRecurrentLM`, 21.5M) | 3 LLMs → 4L 0-Global-BP (25–100%) | Middle cos `0.95–0.98`; Depth 4 collapsed (`0.44`, $R^2=0.19$) | Final LM layer is head-specific; FP32 `log_softmax` KD spiked VRAM. | 
| **RA-22** | Multi-LLM (`TinyGatedRecurrentLM`, 21.5M) | 25/50/75% middle core + fused CE | `802.05` vs `1858.66` shuffled (`381.04` E2E) | Exposed GPT-2's **anisotropy cone** (inflated shuffled $R^2$ to `0.93–0.97`). | 
| **RA-22b** | Multi-LLM (`TinyGatedRecurrentLM`, 21.5M) | Mean-centered core + cos/MSE | **`407.15`** PPL (`95.4%` E2E gap) at `775.6 MB` vs `2860.5 MB` | Mean-centering killed anisotropy cone and cut PPL in half; top-16 `T=1.5` KD hurt (`660.38`). | 
| **RA-23** | Multi-LLM (`DeepGatedRecurrentLM`, 33.4M) | 2.1M tokens, 8L, identical 4-chunk CE | **`175.73`** (0-GBP) / **`174.07`** (+polish) vs `174.36` E2E | Matched & beat 8L E2E in less wall-clock time; exposed `lm_head` CE as VRAM bottleneck. | 

## 4. Verified Engineering Playbook & Dead Ends Not to Repeat

### Verified Working Patterns

* **Anisotropy Cone Removal:** Always apply per-token `LayerNorm` followed by **corpus mean-centering** (`Z - Z.mean(dim=(0,1))`) and unit-RMS scaling before fitting Generalized Orthogonal Procrustes. Without this, GPT-2's constant mean vector wastes \~95% of MSE gradients.

* **Middle-Core Only (25%, 50%, 75%):** Never align the 100% final layer of a causal LM; let a lightweight local adapter (last 1–2 blocks + `lm_head`) map from the universal 75% semantic core to token logits.

* **cuDNN GRU Training Mode:** Always call `model.train()` at the top of every local stage/block loop; calling an eval helper (`eval_stage_r2`) puts `nn.GRU` in `.eval()` mode, which triggers a cuDNN backward `RuntimeError` if not reset.

* **Verified Fast Hugging Face Repos:** `Salesforce/wikitext` (`wikitext-2-raw-v1`), `openai-community/gpt2`, `EleutherAI/gpt-neo-125m`, `openai-community/gpt2-medium`, `uoft-cs/cifar10`, `google/ddpm-cifar10-32`, `chenyaofo/pytorch-cifar-models`.

### Dead Ends & Traps to Avoid

* **Legacy `"wikitext"` Dataset String:** Raises `HfUriError` on newer `huggingface_hub`; always use `"Salesforce/wikitext"`.

* **Top-K Renormalized Soft-Logit KD (`T=1.5`):** Discarding tail probabilities (`ranks 17..50257`) miscalibrated `lm_head` in RA-22b (`407.15 → 660.38` PPL). Use clean cross-entropy or full/properly calibrated distillation.

* **Keeping Teachers on GPU During Student Training:** Inflates peak VRAM measurements; always stream consensus offline and delete teachers + call `torch.cuda.empty_cache()` before measuring student VRAM.

* **Resetting `base_mem` Mid-Process Without Fresh Allocation Tracking:** Caused the `1,181.6 MB` artifact on `local_ra_plus_polish` in RA-23. Always measure absolute `torch.cuda.max_memory_allocated()` after a clean `gc.collect()` + `torch.cuda.empty_cache()`, and report both absolute peak and delta cleanly.

## 5. Next Phase (RA-24): VRAM Reduction Blueprint

### Root-Cause Diagnosis: Why Did RA-23 Still Use 2,456 MB?

In RA-23, `local_ra_zero_global_bp` only saved **142.4 MB** over full 8-layer E2E (`2,456.4 MB` vs `2,598.8 MB`). Inspecting `ra23_deep_llm_multimillion.py` reveals three exact causes:

1. **Logit & Cross-Entropy Materialization Dominates (\~1.5–1.8 GB):** In the adapter stage (`N_CHUNKS=4`, `cb=8`, `SEQ_LEN=128`), `logits = model.lm_head(model.norm_f(h))` creates a `[8, 128, 50257]` tensor (`51.5M` elements). Inside `F.cross_entropy`, PyTorch upcasts to FP32 for `log_softmax` and stores backward intermediates (`~206 MB` per FP32 copy × multiple buffers), completely dwarfing the `~142 MB` activation footprint of the 6 frozen `D=256` core layers.

2. **All 8 Layers + Full `50,257 × 256` Embeddings Held on GPU Simultaneously:** Even though Core Stages 0, 1, and 2 never use `lm_head` (12.87M params) or later blocks, and the Adapter Stage never backprops into `tok_emb` (12.87M params) or Blocks 0–5, the entire model sits on GPU the whole time.

3. **FP32 AdamW Optimizer States on Untied `lm_head` (`12.87M` params):** `lm_head` alone accounts for `38.6%` of total model parameters and requires `4×` its FP32 weight size in optimizer + gradient memory (`~206 MB` for weights, grads, `m`, and `v`).

### Concrete VRAM-Reduction Levers to Implement in RA-24

| Priority | Technique | Mechanism | Expected VRAM Impact | Risk to PPL | 
| ----- | ----- | ----- | ----- | ----- | 
| **1 (Highest)** | **Token-Sliced Fused Linear + CE** | Chunk `lm_head(h)` + `F.cross_entropy` over `128` or `256` tokens at a time (e.g., `16–32` micro-slices instead of `1,024` tokens at once) with gradient accumulation. | **Cuts peak logit/CE VRAM by 4×–8×** (`~1,500 MB → ~200 MB`). | **Zero** (mathematically identical gradients). | 
| **2 (High)** | **True Stage-at-a-Time GPU Residency** | Move only the active stage (e.g., 2 blocks) to GPU during training; keep frozen preceding stages' outputs cached/streamed in FP16 or run frozen prefix in `no_grad` without keeping `lm_head` on GPU during core stages. | Eliminates inactive weights & gradients from GPU during core stages (`O(1)` in depth). | **Zero** (exact same math). | 
| **3 (High)** | **Weight Tying or Low-Memory Optimizer** | (a) Tie `tok_emb.weight` and `lm_head.weight` (halves vocab params from `25.7M → 12.9M`), or (b) use **Adafactor / 8-bit Adam / SGD-momentum** on `lm_head` to cut optimizer state memory by 50–75%. | Saves `150–300 MB` at `D=256`, and **1–3+ GB** at `D=512–1024`. | Low (must verify tying compatibility with frozen `tok_emb` vs adapter-trained `lm_head`). | 
| **4 (Scale Proof)** | **Deep/Wide Scaling Stress Test** | Benchmark 0-Global-BP vs E2E at **16–24 layers (`D=512`)** (or longer `SEQ_LEN=512`) with identical Token-Sliced CE. | Exposes the true $O(1)$ **vs** $O(L)$ **VRAM gap** (where E2E activations/optimizers explode to 8–14 GB while Stage-Local RA stays flat under \~1.5–2 GB). | None (tests scaling hypothesis directly). | 

### Recommended Immediate Next Step (RA-24 Experiment Design)

1. **Part A (Sub-600 MB RA-23 Reproduction):** Apply **Token-Sliced Linear+CE** + **Stage-at-a-Time GPU Residency** + clean absolute VRAM tracking to the exact RA-23 8-layer `33.4M` student and verify we hit the same **`~175 PPL`** while crushing peak student VRAM from **`2,456 MB` down to `< 600–700 MB`**.

2. **Part B (**$O(1)$ **vs** $O(L)$ **Depth Scaling Benchmark):** Sweep depth `L ∈ {8, 16, 24, 32}` (or `D=512`, `SEQ_LEN=512`) with identical Token-Sliced CE on both E2E and 0-Global-BP RA, plotting peak VRAM vs. depth to prove flat $O(1)$ memory scaling on a single 16 GB T4.