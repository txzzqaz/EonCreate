# EonCreate

**Continuous-Time Spatiotemporal PDE Modules with Online Precision-Kalman Adaptation and Dynamic Capacity Control**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24772998.svg)](https://doi.org/10.5281/zenodo.24772998)
[![License: Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](LICENSE)
[![Docs: CC BY 4.0](https://img.shields.io/badge/Docs-CC%20BY%204.0-lightgrey.svg)](docs/LICENSE)

**EonCreate** (built on the Self-Organizing Resonant Continuum / Unified Homogeneous Continuum Tissue, `src/sorc/`) is a continuous-time modeling framework built around two operational constraints:

1. **Near-Time Continuity (NTC)**: Lipschitz continuous ODE/PDE state evolution between discrete events, exact time-rescaling invariance, constant $O(1)$ recurrent state memory, and reset-free stability on arbitrarily long streams.
2. **Task-Boundary-Free Continual Adaptation**: Zero external task IDs, zero domain-specific output heads, zero hard parameter freezing, exact `0.0` function-preserving structural operations (birth, mitosis/split, depth expansion), and strictly self-supervised internal capacity regulation (**Strict-A**).

> **Repository scope**: This repository distributes **source code, reproducible experiment scripts, JSON result logs, regression tests, and paper drafts/PDFs only**. Datasets and trained weight checkpoints are intentionally excluded (see [DATA_AND_MODELS.md](DATA_AND_MODELS.md)).

---

## Core Architecture (`src/sorc/`)

| Module | Role |
|---|---|
| [`src/sorc/fields.py`](src/sorc/fields.py) | Analytical 2nd-order damped excitable resonant modes ($\phi_{\text{exc}}$), Nagumo bistable latches, and zero-BPTT absorbing 4th-order skew-symmetric traveling waves |
| [`src/sorc/field2d.py`](src/sorc/field2d.py) | 9-scale progressive renormalization-group Maxwell-linear 2D multipole PDE (`0.0` superposition/odd-parity/vacuum/$M_s$ drift) |
| [`src/sorc/delta_field.py`](src/sorc/delta_field.py) | Multi-head continuous-time Gated Delta-Rule associative field ($O(1)$ state memory, bit-equivalent chunkwise WY parallelism, exact `0.0` neutral depth expansion) |
| [`src/sorc/precision.py`](src/sorc/precision.py) | Site-local Precision-Kalman update law (`SiteLocalPrecision`, `UnifiedPrecisionKalman`), directional soft contradiction melting, zero-data Bayesian coalescence, and precision-weighted SVD spectral compression |
| [`src/sorc/regulator.py`](src/sorc/regulator.py) | Strict-A sealed homeostatic ODE regulator, Student-$t$ ($\nu=3$) Bayesian routing, autonomous sheet birth, and transient spike pruning |
| [`src/sorc/tissue.py`](src/sorc/tissue.py) | Homogeneous `UnifiedFieldSheet` & `UnifiedContinuumTissue` (runs globally under `torch.set_grad_enabled(False)`) |
| [`src/sorc/interactive.py`](src/sorc/interactive.py) | `InteractiveUHCTAgent`: epistemically-gated isotropic token-trace Precision-Kalman personal memory for live zero-dataset dialogue teaching, contradiction rewriting, and active curiosity |
| [`src/sorc/eoncreate.py`](src/sorc/eoncreate.py) | Four-operator living topology (`EonCreateLivingTissue`: Birth, exact `0.0` Mitosis/Split, Coalesce, Shared-Trunk Factorization & deep hidden-state composition) |
| [`src/sorc/emergent.py`](src/sorc/emergent.py) | `EmergentContinuumField`: zero hardcoded trunk/branch split — completely homogeneous independently gated units with homeostatic metabolic regulation that spontaneously self-organize into shared trunk vs. specialist branches |

---

## Preprint Drafts & Documentation

- **English Preprint (arXiv style, v2.3)**: [PDF](docs/paper/EonCreate_Paper_Draft_v2.pdf) · [LaTeX](docs/paper/EonCreate_Paper_Draft_v2.tex) · [Markdown](docs/paper/EonCreate_Paper_Draft_v2.md)
- **Chinese Review Edition (中文审阅版, v2.3)**: [PDF](docs/paper/EonCreate_Paper_Draft_v2_ZH.pdf) · [LaTeX](docs/paper/EonCreate_Paper_Draft_v2_ZH.tex)
- **Architecture Specifications & Detailed Experiment Reviews (P0–P39)**: [`docs/`](docs/) (including [Roadmap 171](docs/171-EonCreate科学直觉先验与多学科演化部署路线-20261203.md)) and [`docs/reviews/`](docs/reviews/) (including [E299 Cluster Summary](docs/reviews/E299-EonCreate-集群139M七学科直觉-多模态-思考链与闭环工具调用-20261203.md))
- **Cluster Training & Multi-Paradigm Curriculum Guide**: [docs/CLUSTER_TRAINING_3080.md](docs/CLUSTER_TRAINING_3080.md)

---

## Key Empirical Highlights (P0–P31)

- **Zero-BPTT Non-Abelian Hierarchy (P13)**: On reset-free streams trained at $L=24$, causal absorbing traveling waves (`60 / 126` params, zero `.backward()`) reach **`98.7%` (Dyck-2)** and **`99.0%` (Dyck-3)** at $L=160$ (vs. BPTT GRU `~0.52` AUROC).
- **Real 2D Micromagnetics (`NeuralMAG`, P16/P18/P19)**: Trained from scratch on 630 official MuMax3 frames, the `43.8k`-parameter multipole operator achieves **`1.93%` relL2 / `4.36 Oe` MAE / `221.8 Oe` median worst-point** across all 150 official test frames (`1.80%` zero-shot non-square, `7.52 Oe` median $|\Delta H_c|$, `0.49%` 200-step LLG spin error, `1.34 ms` compiled at $512^2$) — outperforming a 140k-pretrained 1.27M U-Net (`5.52% / 15.19 Oe / 597.3 Oe`). The single-pass zero-autograd Kalman variant (**10,116 params**) reaches **`2.33%` relL2 / `126.0 Oe` worst-point / `0.81 ms`** eager, while sharing the same forward pass for zero-autograd field-to-English narration (`100.0%` geometry, `92.0%` texture, `86.7%` exact match).
- **Matched-Scale Language & Continual Learning (P20–P21, P25, P31)**: Against matched modern causal Transformers (RoPE + RMSNorm + SwiGLU + SDPA, fair `std=0.02` init), 4-layer `ContinuousGatedDeltaSheet` wins 4/4 on Top-1 across four 2 MB UTF-8 corpora (`TinyStoriesV2`, `PG-19`, `zh-Wikipedia`, `APPS`), beats sequential Transformers by **`-1.53 bpb`** in 4-domain continual streaming (`1.9207` vs. `3.4512` bpb), saturates naturally across **24 HuggingFace corpora** (`8 -> 7` sheets, `+0` new params on the final 7 novel datasets), and demonstrates spontaneous trunk/branch emergence in `EmergentContinuumField` (`1.7651` vs. `1.8048` bpb using only `31%` active compute).
- **Live Zero-Dataset Interactive Teaching & Bidirectional Self-Convergence (P22–P24, P26)**: Epistemically-gated personal Precision-Kalman memory learns 6 unseen user facts live in `1.31 s` (zero `.backward()`, `6/6` post-reset recall, `2/2` contradiction updates, `4/4` retention, `0.00%` base English PPL drift). Zero-data Bayesian coalescence contracts fragmented Lorenz-63 blocks `3 -> 1` and discovers exact intrinsic rank `3/8` (**7.68×** shrinkage) while refusing distinct laws (`L63` vs. `Rossler`, `BIC = -61,270`).
- **0.5B In-Place Attention Conversion & 10-Benchmark Evaluation (P28–P29)**: Replacing all 24 KV-cache attention layers of Apache-2.0 `Qwen2.5-0.5B-Instruct` with constant `2.62 MB` gated-delta fields in 13 minutes achieves `11.55` 5-domain PPL, flat `228.5 MB` extra VRAM at `L=16,384` (where native KV-cache OOMs on 8 GB VRAM), and `76.0%` overall retention across 10 standard LLM benchmarks (`85.7%–97.0%` on `ARC`/`PIQA`/`WinoGrande`/`HellaSwag`), while candidly reporting remaining gaps on multi-step `HumanEval`/`GSM8K` and verbatim passkey retrieval.
- **139M Cluster Scale-Up, 7-Discipline Scientific Intuition, Multimodal Probes & Closed-Loop Tool Use (P32–P39, Roadmap 171)**:
  - **Scientific Intuition -> Full-Text Papers (Roadmap 171, 139.4M / 64 homogeneous units, constant `3.0 MB` state)**: Training first on 60k 5-decimal simulators across 7 disciplines (Physics, 3D SDF Geometry, Algebra, Biology, Chemistry, Astronomy, Meteorology) + real databases (`QM9`, `SwissProt`, `MATH`, `CAMEL`, `SDSS`), then aligning on `171M` full-text papers (`arXiv`, `PubMed`, `peS2o`) produces **`16/16` held-out positive backward transfer** (`arXiv PPL: 77.72 -> 13.28`, `PubMed: 91.87 -> 18.66`, `sim_7disciplines: 3.02 -> 2.95`, `QM9: 3.21 -> 3.15`).
  - **Explicit `<think>` Chain-of-Thought & Closed-Loop Tool Agent (P35–P36)**: On 100 unseen multi-step reasoning problems, single-pass `<think>` lifts `EonCreate-139M` from `0.0% -> 36.0%` (`95.0%` quadratic factorization); attaching a real Python sandbox with live `<result>` injection directly into the constant `3.0 MB` $O(1)$ state (**zero prompt re-prefill**) lifts strictly unseen **OOD 3-digit** tasks to **`86.0%` exact accuracy** and **`100.0%` valid tool execution** (`95.0%` on 2-step tool chaining, `100.0%` abstention on conceptual no-tool queries).
  - **Single-Pass Real Speech & Vision Probes (P33–P34)**: On 15,132 real human bilingual utterances (`LibriSpeech + AISHELL-1`, single-pass), pure Mandarin speech lights up the same 32-unit language gates as Mandarin text (`cos = 0.9759, r = +0.9146`) with `84.1 ms` first-audio-frame latency; on 42k vision-text pairs (`ScienceQA / AI2D / ChartQA / Flickr8k / COCO / Pokemon`, single-pass), `ScienceQA` reaches `40.0%` while candidly reporting early-stage fine-grained perceptual limits under 1-epoch random-init membranes (see [E299](docs/reviews/E299-EonCreate-集群139M七学科直觉-多模态-思考链与闭环工具调用-20261203.md)).
  - **Official 8-Benchmark Lift, Zero-Autograd 1.85B Expansion & Frozen-GDN Latent-Flow T2I (P37–P39, [E300](docs/reviews/E300-EonCreate-P37官方8基准-P38零反传1.85B自扩展与P39-Qwen3.5-4B潜空间流文生图-20261204.md))**:
    - **P37 (2,400 official zero-shot questions)**: Roadmap 171 lifts `EonCreate-139M` on **`7/8`** standard benchmarks (`42.79% -> 44.50%`; **`4/4`** science benchmarks up `+2.25%`: `SciQ 56.67%`, `BoolQ 62.33%`, `PIQA 61.33%`, `WinoGrande 54.33%`, `ARC-E 35.67%`) using only `~0.5B` tokens and `~25M` active parameters.
    - **P38 (Breaking the training-VRAM ceiling)**: Under global `torch.set_grad_enabled(False)`, EonCreate autonomously expands `0.139B -> 1.851B` params (16 Bohning Precision-Kalman sheets, exact `0.0e+00` neutral birth, zero-ID reuse of math `sheet#5` at `d=0.84`) in **`4.19 GB` live VRAM (`2.46 B/param` -> `~12.9B` single-32 GB ceiling)** with `17/17` zero PPL forgetting.
    - **P39 (Awakening latent Rectified-Flow T2I on frozen native-GDN `Qwen3.5-4B`)**: Training a `113.6M` Cross-Attention latent Rectified-Flow DiT + `SDXL-VAE` for just **`9.9 min`** on `6,173` English-only images awakens recognizable `256²` held-out English synthesis AND **zero-shot Chinese-prompt image synthesis** (`docs/paper/figs/p39_*_grid.jpg`) with zero backbone forgetting.

---

## Quick Start

```bash
git clone https://github.com/txzzqaz/EonCreate.git
cd EonCreate
pip install -e .  # or: pip install torch numpy pytest tokenizers

# Run all 17 core automated regression tests (NTC, neutrality, zero-BPTT waves,
# 2D Maxwell linearity, Precision-Kalman coalescence, Gated-Delta WY, Interactive Agent, Emergent Field)
PYTHONPATH=src pytest -v tests/test_sorc_engine.py tests/test_omni_sorc.py
```

---

## License & Citation

| Scope | License | File |
|---|---|---|
| Source code (`src/`, `scripts/`, `tests/`, `experiments/`) | **Apache-2.0** | [LICENSE](LICENSE), [NOTICE](NOTICE) |
| Documentation & paper drafts (`docs/`, `*.md`) | **CC BY 4.0** | [docs/LICENSE](docs/LICENSE) |
| Datasets & trained weights | Not redistributed | [DATA_AND_MODELS.md](DATA_AND_MODELS.md) |
| Third-party dependencies | BSD / Apache / MIT | [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) |

See [CITATION.cff](CITATION.cff), [TRADEMARK.md](TRADEMARK.md), and [CONTRIBUTING.md](CONTRIBUTING.md).
