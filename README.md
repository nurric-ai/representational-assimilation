# Representational Assimilation (RA)

**Cross-architecture LLM pretraining from random initialization with zero global backpropagation and O(1)-stage VRAM.**

Representational Assimilation (**RA**) trains a genuinely different 1B-parameter student architecture (**Wigip Delta-1B**) from scratch using a frozen open-weight Transformer teacher (`Qwen/Qwen2.5-3B`) as a decoupled, stage-local geometric supervisor via **mean-centered Generalized Orthogonal Procrustes alignment** (`S -> T`).

Because gradients never cross stage boundaries (**zero global backpropagation**), peak training VRAM scales with a **single stage** instead of the full model—enabling 1B-parameter pretraining on **free Kaggle 2x Tesla T4** GPUs in **6.76 GB VRAM** with zero copied teacher weights and zero teacher tensors at inference.

---

## Core Scientific Guarantees

Every experiment in this repository enforces four strict rules:

1. **Zero copied teacher weights:** Student models initialize 100% randomly with a different architecture (`Hybrid1BStudentLM`, `1.024B` params, `D=1536`, `D_EMB=768`, `FFN=4096`, 6 stages).
2. **Zero teacher at inference:** Before final evaluation and text generation, the teacher model is deleted from memory and the student is reloaded standalone from disk (verified reload drift `0.0e+00`).
3. **Zero global backpropagation (0-GBP):** Each stage updates locally against its stage-matched geometric target (`S -> T`), eliminating the full-depth activation graph.
4. **Apples-to-apples controls:** Evaluated on deterministic held-out `FineWeb-Edu` shards (`256 x 512`) alongside fair end-to-end (E2E) backprop baselines and shuffled-target controls.

---

## Verified Experimental Milestones (`Wigip Delta-1B` on `FineWeb-Edu`)

| Run | Hardware | Teacher | Tokens | Val PPL | Val Acc | Peak VRAM | Speed / Note |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **RA-26** | 1x A100-40GB | `VibeThinker-1.5B` | Short | **155.93** *(vs E2E 248.96)* | — | **7.95 GB** *(3.59x less than E2E 28.51 GB)* | Pure 0-GBP beats E2E at 3.59x less VRAM |
| **RA-26b** | 1x A100-40GB | `VibeThinker-1.5B` | 20.97M | **100.72** | 25.76% | 7.95 GB | Standalone HF checkpoint |
| **RA-27** | Free Kaggle 2x T4 | `Qwen/Qwen2.5-3B` | 20.97M | **99.20** | 24.57% | **6.79 GB** | 510 tok/s; broke sub-100 PPL on free T4s |
| **RA-36** | Colab L4 (BF16) | `gpt2-large` | 1.05M | **583.80** *(vs compiled E2E 997.77)* | — | **5.93 GB** *(2.90x less than E2E 17.18 GB)* | Cascade 1B triple crown (1.08x raw / 1.31x time-to-PPL) |
| **RA-37** | Colab L4 (BF16) | `Qwen/Qwen2.5-3B` | 15.73M | **112.35** | 23.78% | ~6.0 GB | **4,608 tok/s** (56.9 min total); `0.0e+00` reload |
| **RA-38** | Free Kaggle 2x T4 | `Qwen/Qwen2.5-3B` | 56.36M (Win 8) | **84.48** | **26.38%** | **6.76 GB** | **993 tok/s** (1.95x RA-27 via Rolling-Window Cascade) |

---

## Repository Layout

```text
representational-assimilation/
├── experiments/
│   ├── flagship_1b/                  # Headline 1B Wigip Delta-1B runs (RA-26 -> RA-38)
│   ├── speed_and_cascade_ablations/  # Cascade, subspace PCA, & speed-frontier ablations (RA-28 -> RA-35)
│   └── foundational/                 # Early block-local, multi-teacher & low-VRAM proofs (RA-19 -> RA-25)
├── scripts/
│   └── push_wigip_delta_1b_to_hf.py  # Standalone Hugging Face Hub uploader
├── docs/                             # Milestone lab checkpoints (RA-23 -> RA-36)
├── requirements.txt
└── LICENSE                           # Apache-2.0
```

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the 1B Speed & VRAM Triple Crown on a Single 24 GB GPU (Colab L4 / RTX 3090 / 4090)
```bash
python3 experiments/flagship_1b/ra36_cascade_1b_vram_speed_l4.py
```

### 3. Train `Wigip Delta-1B` on Free Kaggle 2x Tesla T4
```bash
# Start fresh (RA-27 baseline)
python3 experiments/flagship_1b/ra27_kaggle_2xt4_100m.py

# Or resume with 1.95x faster Rolling-Window Cascade (RA-38)
python3 experiments/flagship_1b/ra38_kaggle_cascade_resume_2xt4.py
```

---

## Wigip Model Family Roadmap

- **Wigip Delta** — 1B edge models (active flagship in this repo)
- **Wigip Para** — 3B–14B mid-scale models
- **Wigip Evo** — 35B+ sparse/hybrid architectures
- **Wigip Lambda** — Future flagship scale

---

## Citation

If you use or build on Representational Assimilation in your research, please cite:

```bibtex
@misc{dere2026representational_assimilation,
  title  = {Representational Assimilation: Cross-Architecture LLM Pretraining with Zero Global Backpropagation},
  author = {Krushna Dere},
  year   = {2026},
  url    = {https://github.com/YOUR_USERNAME/representational-assimilation}
}
```

## License

Released under the **Apache License 2.0** (see `LICENSE`).
