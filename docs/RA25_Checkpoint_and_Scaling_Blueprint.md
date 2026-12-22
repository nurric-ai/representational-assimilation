# Representational Assimilation (RA) — RA-25 Checkpoint & 1B-Scale Blueprint

**Owner:** Krushna Dere

**Checkpoint Date:** 19 December 2026

**Milestone:** RA-25 Passed (Ultra-Low-VRAM 0-Global-BP Proven on Both 0-Attention Recurrent & Llama-Style Transformer Students)

**Verified Reference Scripts:** `ra23_deep_llm_multimillion.py`, `ra24_ultra_low_vram_ra.py`, `ra25_attention_student_ra.py`

**Reference Runtime:** Kaggle T4 / 2× T4 GPU (15–30 GiB VRAM), PyTorch AMP (FP16)

## 1. Core Thesis & Non-Negotiable Verification Rules

Representational Assimilation (RA) transfers internal computation from frozen pretrained teacher(s) into a **genuinely different student architecture** via geometric alignment (**Generalized Orthogonal Procrustes** on mean-centered middle-core states) and **stage-local supervision (0 global backprop)**—collapsing $O(\text{depth})$ global backprop activation and optimizer memory down to flat $O(1)$ per active stage.

Every experiment from this checkpoint onward must uphold five strict rules:

1. **Zero Copied Weights:** 0 parameters copied from any teacher into the student.

2. **Zero Teacher Dependency at Inference:** Teachers permanently deleted from VRAM before student evaluation; student saved to disk, reloaded cleanly, and verified with `max_abs_diff < 1e-4` (RA-23, RA-24, RA-25 all verified `0.00e+00`).

3. **Explicit Accounting:** Strictly separate **0-BP** (closed-form PCA/Procrustes/ridge), **0-Global-BP** (stage-local AdamW with `.detach()` walls), and **Light Polish** (low-LR seam welding). Report exact total and core parameter counts.

4. **Leak-Free Absolute VRAM & Matched Controls:** Always call `gc.collect()` + `torch.cuda.empty_cache()` + `reset_peak_memory_stats()` with zero dangling GPU model references between arms; benchmark against matched **Shuffled Controls** and **E2E Backprop** using identical loss chunking.

5. **Honest Reporting:** Log negative ablations and measurement quirks directly alongside wins.

## 2. Verified LLM Milestones (RA-23 → RA-25)

All three milestones used the exact same 3 shared-tokenizer pretrained teachers (`openai-community/gpt2`, `EleutherAI/gpt-neo-125m`, `openai-community/gpt2-medium`; 50,257 BPE vocab) and the full **2,097,152-token** `Salesforce/wikitext` (`wikitext-2-raw-v1`) training split (`16,384 × 128`), with mean-centered Procrustes consensus at 25%, 50%, and 75% depth.

### RA-24: Ultra-Low-VRAM 0-Attention Recurrent LM (`ra24_ultra_low_vram_ra.py`)

* **Student:** 8-layer `DeepGatedRecurrentLM` (`33,367,040` total params, 0 attention, 0 copied, reload `0.00e+00`). Offline 3-LLM prep: `309.0s`.

* **Breakthrough:** Exact **Token-Sliced Linear + Cross-Entropy** + stage-at-a-time GPU residency cut VRAM \~2× vs RA-23 (`2,456.4 MB → 1,285.3 MB`, \~`1,013 MB` without a `_` GPU reference leak from `shuffled`) while **beating E2E outright with 0 global backprop and 0 polish** (`171.30` vs `181.80` PPL).

* **Negative Ablation Logged:** `local_ra_extreme_low` (pure FP16 `lm_head` weights + unscaled `FactoredRMSpropAdam`) kept `24.20%` top-1 accuracy but blew up PPL to `637.23` due to FP16 tail-probability underflow/miscalibration. **Verdict:** Keep standard FP32-master AdamW + exact Token-Sliced CE.

| RA-24 Arm | Student Time | Peak VRAM (Abs) | vs RA-23 RA | Test PPL | Next-Tok Acc | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| `e2e_sliced_ce` | 374.3s | 1,257.0 MB | 1.95× less | 181.80 | 25.44% | 
| `local_ra_shuffled` | 371.0s | 1,013.0 MB | 2.42× less | 502.07 | 16.87% | 
| `local_ra_exact_sliced` (0 GBP) | **369.2s** | 1,285.3 MB\* | 1.91× less | **171.30** | 24.71% | 
| `local_ra_extreme_low` (FP16 head) | 584.7s | 1,262.6 MB | 1.95× less | 637.23 | 24.20% | 

*\*Included \~250 MB leaked from `local_ra_shuffled`'s returned model bound to `_`; fixed cleanly in RA-25.*

### RA-25: Attention Student (`TinyLlamaLM`) & Leak-Free VRAM (`ra25_attention_student_ra.py`)

* **Student:** 8-layer `TinyLlamaLM` (`32,551,680` total params, `5,114,880` core; **RoPE + RMSNorm + SwiGLU + Causal SDPA**; 0 copied weights; reload `0.00e+00`). Offline 3-LLM prep: `310.8s`; total run: `911.5s`.

* **Stage-Local Val** $R^2$ **(0 Global BP):** Shuffled `[0.521, 0.397, 0.263]` vs True 3-LLM **`[0.796, 0.784, 0.713]`**.

* **Breakthrough:** Pure 0-global-BP `local_ra_attn_true` saved `336 MB` vs E2E even at 8 layers (`1,135.0 MB` vs `1,471.3 MB`) and beat shuffled by `4.69×` (`174.06` vs `816.04` PPL). Adding **200 low-LR E2E polish steps (`+29.3s`, LR `6e-4`)** welded the 3 stage seams and hit **`163.59` PPL** — our **new all-time best** (`-3.61` PPL vs E2E Transformer, `-7.71` PPL vs RA-24 GRU).

| RA-25 Arm | Student Time | Peak VRAM (Abs) | Test PPL | vs RA-24 GRU (171.3) | Next-Tok Acc | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| `e2e_transformer` | 175.4s | 1,471.3 MB | 167.20 | \-4.10 | 25.92% | 
| `local_ra_attn_shuffled` | 175.8s | 1,135.7 MB | 816.04 | +644.74 | 12.83% | 
| `local_ra_attn_true` (0 GBP) | 176.7s | **1,135.0 MB** | 174.06 | +2.76 | 24.96% | 
| `local_ra_attn_polish` (+200 steps) | 206.0s | 1,469.7 MB | **163.59** | **-7.71** | 25.59% | 

* **Qualitative Sample (`"In the middle of the night, the"`):**

  * **E2E Transformer:** *"In the middle of the night, the first phase of the day , the first phase of the river 's main battery . The main battery of the guns were"* (repetitive loop)

  * **Local RA (0 GBP):** *"In the middle of the night, the show 's top @-@ selling , and the show 's top @-@ selling . " The show '"*

  * **Local RA + Polish:** *"In the middle of the night, the Australians were not able to hold the attack . = = = Second World War II = = ="* (coherent WikiText prose + section formatting)

### Verified $O(1)$ vs $O(L)$ Depth-Scaling Proof (RA-24 & RA-25 Part B)

| Model Family & Setting | Depth `L=8` (E2E vs RA) | Depth `L=16` (E2E vs RA) | Depth `L=24` (E2E vs RA) | Depth `L=32` (E2E vs RA) | VRAM Win @ `L=32` | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **GRU Recurrent** (`D=256, T=256`, RA-24) | \~1,550 vs \~950 MB | \~2,170 vs \~1,000 MB | \~2,740 vs \~1,090 MB | \~3,300 vs \~1,180 MB | **\~2.8× less** | 
| **Llama Transformer** (`D=256, T=512`, RA-25) | \~2,150 vs \~1,280 MB | \~3,350 vs \~1,300 MB | \~4,450 vs \~1,330 MB | \~5,520 vs \~1,390 MB | **\~4.0× less** | 

*Transformer E2E VRAM grows at **+1,120 MB per +8 layers** (almost 2× steeper than GRU's +580 MB), while Stage-Local RA stays virtually flat across all 32 layers.*

## 3. Complete Experimental Arc (RA-15 → RA-25)

| Run | Domain & Student | Method | Verified Result | 
| ----- | ----- | ----- | ----- | 
| **RA-15b** | CIFAR-10 Vision (`Patch-Mixer`) | 0-BP spatial ridge | **53.0%** vs 45.9% PCA-mixer vs 33.6% shuffled | 
| **RA-18** | CIFAR-10 Diffusion (`TinyDiT-2x2`, 2.79M) | 0-BP subspace RA init + EMA | `ra18_init_only` `-14.7%` vs shuffled; `init+align` **2.50×** speedup | 
| **RA-19** | CIFAR-10 Diffusion (`TinyDiT-2x2`, 2.79M) | 0-Global-BP block-local + `v`-pred | `0.0311` vs `0.0782` shuffled (E2E `0.0160`) | 
| **RA-20** | CIFAR-10 Vision (4 CNNs → 0-BP) | 4-teacher Generalized Procrustes | Cos `-0.049 → 0.936`; 4-teacher **42.37%** beat all single teachers | 
| **RA-22b** | Multi-LLM (`TinyGatedRecurrentLM`, 21.5M) | Mean-centered core (524k tokens) | **407.15** PPL (`95.4%` E2E gap) at `775.6 MB` vs `2,860.5 MB` | 
| **RA-23** | Multi-LLM (`DeepGatedRecurrentLM`, 33.4M) | 2.1M tokens, 8L, 4-chunk CE | **175.73** (0-GBP, 28.9% faster) / **174.07** (+polish) vs `174.36` E2E | 
| **RA-24** | Multi-LLM (`DeepGatedRecurrentLM`, 33.4M) | Exact Token-Sliced CE + depth sweep | **171.30** (0-GBP, beat E2E `181.80`); **2.8×** less VRAM at `L=32` | 
| **RA-25** | Multi-LLM (`TinyLlamaLM`, 32.6M, Attn) | RoPE+SwiGLU + Sliced CE + depth sweep | **174.06** (0-GBP) / **163.59** (+polish, beat E2E `167.20`); **4.0×** less VRAM at `L=32` | 

## 4. Verified Playbook & Dead Ends Not to Repeat

* **Always mean-center after per-token LayerNorm** (`Z - Z.mean(dim=(0,1))` + unit-RMS) before Procrustes to kill the anisotropy cone.

* **Align only the 25% / 50% / 75% middle core** with **2 blocks per stage** (lets 2-layer induction heads form locally); leave the last 2 blocks + `lm_head` as a local CE adapter.

* **Always use Exact Token-Sliced Linear + CE (`slice_tokens=128–256`)** with standard FP32-master AdamW + `GradScaler`. Never cast `lm_head` master weights to pure FP16 or use truncated top-16 `T=1.5` renormalized KD.

* **Always call `model.train()` at the top of every stage loop** (required for cuDNN GRU backward) and explicitly `.cpu()` + `del` finished arm models before `hard_reset_cuda()` so zero VRAM leaks across arms.

* **Always use `"Salesforce/wikitext"`** (never legacy `"wikitext"`).

## 5. Next Phase (RA-26+): Scaling to a Strong 14B–30B Teacher → 0.5B–1B Student

### Engineering Changes Required to Scale Up on Kaggle 2× T4 (30 GiB Total VRAM)

1. **4-Bit Teacher on 2× T4 (`device_map="auto"`):**

   * Load a strong modern 4-bit quantized teacher (e.g., **Qwen2.5-14B** \~9 GB, or a **30B-A3B MoE** \~17 GB across 2× T4 via `bitsandbytes` NF4) using its native tokenizer so the student inherits a modern large vocabulary and strong world knowledge.

2. **Rolling-Shard / On-the-Fly Streaming (Zero 100+ GB RAM Wall):**

   * At `D=1536–2048`, caching 10M+ tokens in RAM exceeds 100 GB. Instead, stream **rolling shards** (e.g., `250k–500k` tokens per shard from **HuggingFaceFW/fineweb-edu** `sample-10BT`) into a fixed `~2–4 GB` buffer, run local stage steps on that shard, and overwrite with the next shard.

3. **Low-VRAM Seam Polish (Preserving** $O(1)$ **VRAM at 1B Scale):**

   * Full E2E polish jumps back to full E2E VRAM (unusable at 1B on a 16 GB T4). Replace it with either:

     * **LoRA + Gradient Checkpointing Polish:** Freeze RA-assimilated FP16 base weights and polish rank-16 LoRA adapters across all layers (>90% less optimizer VRAM), or

     * **Sliding-Window Seam Polish (True 0-Global-BP):** Unfreeze only the 2 blocks straddling each stage boundary (`Blocks 1–2`, `3–4`, `5–6`, ...) one seam at a time.

4. **Real Benchmark Suite:**

   * Track held-out **FineWeb-Edu / WikiText-2 PPL** plus standard zero-shot multiple-choice benchmarks (**HellaSwag, ARC-Easy, PIQA**) against a matched compute-budget E2E baseline.