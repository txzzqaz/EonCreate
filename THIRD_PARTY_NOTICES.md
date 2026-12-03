# Third-party notices

This project is licensed outbound under **Apache-2.0** (code) and **CC BY 4.0**
(docs). All runtime dependencies below are permissively licensed and are
compatible with that outbound license: nothing here is GPL/AGPL, so no copyleft
obligation propagates into this repository.

## Runtime dependencies (imported by `src/`)

| Package | License | Copyright | Used by |
|---|---|---|---|
| `torch` | BSD-3-Clause | Meta Platforms, Inc. and affiliates | all of `src/sorc/` |
| `numpy` | BSD-3-Clause (plus bundled 0BSD/MIT/Zlib/CC0 components) | NumPy Developers | `src/sorc/tissue.py`, data pipelines |
| `scipy` | BSD-3-Clause (bundles OpenBLAS, LAPACK; GCC runtime libs under GPLv3 + GCC-exception, dynamically linked only) | SciPy Developers | analysis scripts, `experiments/` |
| `scikit-learn` | BSD-3-Clause | scikit-learn developers | `experiments/`, probes |
| `transformers` | Apache-2.0 | HuggingFace Inc. | `experiments/` (P27 distillation reference) |
| `tokenizers` | Apache-2.0 | HuggingFace Inc. | `scripts/chat_uhct.py`, BPE training |
| `huggingface-hub` | Apache-2.0 | HuggingFace Inc. | dataset download scripts |
| `matplotlib` | PSF-based matplotlib license (BSD-compatible) | Matplotlib Development Team | figures in `docs/` |

The `scipy` wheel bundles `libgfortran`/`libquadmath` (GPL-3.0-or-later **with
GCC Runtime Library Exception 3.1**) and `libscipy_openblas` (BSD-3-Clause).
These are dynamically linked system-level libraries shipped by the wheel itself,
not by this repository; they do not make this repository GPL. If you redistribute
a frozen binary that bundles them, ship the wheel's own license texts.

## Datasets (NOT redistributed)

Corpora referenced by `scripts/fetch_*.py` and `experiments/` are downloaded at
run time from their upstream sources and are **never** committed here
(`data/` is git-ignored). Each corpus keeps its upstream license; see
[`DATA_AND_MODELS.md`](DATA_AND_MODELS.md) for the per-corpus table and the
constraints that matter (in particular: `alpaca` is **CC BY-NC 4.0**, so weights
trained on it need a non-commercial review before commercial release).

## Model weights (NOT redistributed)

* `experiments/sorc/p23_ckpt/`, `p25_lifelong_ckpt/`, `p26*`, `p27*` — trained by
  this project; license them separately (see `DATA_AND_MODELS.md`).
* `Qwen/Qwen2.5-0.5B-Instruct` (Apache-2.0 per its model card at download time)
  is the teacher for the P27 distillation checkpoint. It is used locally only.
  **Verify the exact snapshot's LICENSE before publishing any distilled weights**,
  and keep the "Powered by Qwen" / Alibaba Cloud attribution out of any implied
  endorsement.

## External binaries (NOT redistributed)

* `tools/katago-cuda/` — KataGo engine binary. KataGo **code** is MIT; its
  **neural-net weights** carry separate terms. This directory is git-ignored and
  must stay that way. Redistributing the binary requires shipping KataGo's MIT
  notice; redistributing the `models/kata1-*.bin.gz` weights requires checking
  their own license first.
* `models/qwen2.5-0.5b-instruct/` — git-ignored, install via `huggingface-cli download`.

## Regenerating this file

```bash
pip install pip-licenses
pip-licenses --format=markdown --with-urls --with-authors \
  --packages torch numpy scipy scikit-learn transformers tokenizers huggingface-hub matplotlib \
  > THIRD_PARTY_NOTICES.md
```

Then re-append the Datasets / Weights / Binaries sections above.

## Attribution requirements you must preserve

* **BSD-3-Clause (torch, numpy, scipy, sklearn)**: keep the copyright notice,
  the three conditions, and the disclaimer. Do not use the copyright holders'
  names to endorse your derivative. For source distribution, pointing at this
  file plus `LICENSE` satisfies it; for binary distribution, reproduce the notice
  in your documentation or "about" screen.
* **Apache-2.0 (transformers, tokenizers, Qwen)**: ship `LICENSE`, keep `NOTICE`
  content, mark modified files.
* **CC BY 4.0 (this project's docs)**: attribute, link the license, indicate changes.
