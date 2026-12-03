# Data, weights and binaries: provenance and licensing

Principle: **the repository ships code, not corpora and not checkpoints.**
`data/`, `models/`, `runs/`, `archives/`, `dist/`, `pool/` and `*.pt` are
git-ignored. Everything below is reproduced by a script instead of a blob, so the
Apache-2.0 grant over this repository stays clean.

## 1. Corpora used in the P20–P27 experiments

| Corpus | Source | Upstream license (verify at fetch time) | Redistributable? |
|---|---|---|---|
| TinyStories / TinyStoriesV2 | `roneneldan/TinyStories` | CDLA-Sharing-1.0 | share-alike; do not commit |
| PG-19 | `deepmind/pg19` | Apache-2.0 | yes, but large — keep out of git |
| wikitext-103 | `salesforce/wikitext` | CC BY-SA 3.0 / 4.0 | share-alike; do not commit |
| zh-Wikipedia dump | Wikimedia dumps | CC BY-SA 4.0 + GFDL | share-alike; do not commit |
| APPS | `codeparrot/apps` | MIT (per dataset card) | do not commit |
| CodeAlpaca-20k | `sahil2801/CodeAlpaca-20k` | Apache-2.0 (per card) | do not commit |
| python-codes-25k | `flytech/python-codes-25k` | see card | do not commit |
| Alpaca / alpaca-zh | `tatsu-lab/alpaca`, `shibing624/alpaca-zh` | **CC BY-NC 4.0** (alpaca) | **non-commercial** — flag it |
| Dolly-15k | `databricks/databricks-dolly-15k` | CC BY-SA 3.0 | share-alike |
| OASST1 | `OpenAssistant/oasst1` | Apache-2.0 | do not commit |
| GSM8K | `openai/gsm8k` | MIT | do not commit |
| ag_news / dbpedia_14 / 20newsgroups | HF mirrors | see cards (20NG is per-post, effectively research use) | do not commit |
| cnn_dailymail / bbc_news / xsum | HF mirrors | see cards (news text: check terms) | do not commit |
| imdb / yelp / rotten_tomatoes | HF mirrors | see cards (IMDb non-commercial) | do not commit |
| squad / boolq / hellaswag / sciq | HF mirrors | CC BY-SA 4.0 / CC BY 3.0 / MIT / CC BY-NC 3.0 (SciQ) | do not commit |
| NeuralMAG handoff frames | `NeuralMAG_handoff_20261029` | research handoff, see its own terms | do not commit |

**Hard rule:** `data/` must never be tracked. `experiments/sorc/*.json` may contain
aggregate metrics — that is fine; raw corpus slices are not.

**Commercial-release warning:** any checkpoint trained on `alpaca` (CC BY-NC),
`imdb`, `SciQ` (NC), or scraped news carries a non-commercial taint. Decide the
weights license *after* excluding or re-training those mixtures.

## 2. Checkpoints produced by this project

| Checkpoint | Path (git-ignored) | Trained on | Suggested license |
|---|---|---|---|
| UHCT-12M dialogue | `experiments/sorc/p23_ckpt/uhct_12m_dialogue.pt` | TinyStoriesV2 + Dolly-15k + Alpaca | Apache-2.0 (if NC sources excluded) |
| EonCreate 7-sheet pool | `experiments/sorc/p25_lifelong_ckpt/sheet_S*.pt` | 24 corpora | review NC taint first |
| EonCreate-35M distilled | `experiments/sorc/p27_eoncreate_distill_ckpt/*.pt` | Qwen2.5-0.5B teacher | Apache-2.0 + Qwen attribution in NOTICE |
| NeuralMAG multipole | `experiments/sorc/sorc_field2d_neuralmag.pt` | 630 handoff frames | research handoff terms |

If you publish weights, publish them as **separate release assets** with:
1. a `MODEL_LICENSE` file (recommended default: Apache-2.0, same as code);
2. a `MODEL_CARD.md` (intended use, training data list, known limits — reuse
   §4 of the paper draft);
3. the exact `git` commit + config hash used to produce them;
4. the upstream attribution chain (Qwen, corpus licenses).

Do **not** put weights in the same tarball as the Apache-2.0 code if they carry a
different license — separate releases keep the boundary auditable.

## 3. Binaries and third-party weights (never commit)

| Path | What | License | Action |
|---|---|---|---|
| `tools/katago-cuda/katago` | KataGo engine binary | MIT (code); models separate | keep git-ignored; ship MIT notice if you ever distribute |
| `models/kata1-b18c384nbt.bin.gz`, `kata1-b40c256.bin.gz` | KataGo nets | check model terms | do not redistribute without review |
| `models/qwen2.5-0.5b-instruct/` | HF teacher | Apache-2.0 (verify snapshot) | download, don't commit |
| `dotnet/Agi2.WaveLine/runs/*.wl` | legacy checkpoints | project's own | keep ignored |
