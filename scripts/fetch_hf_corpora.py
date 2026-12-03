#!/usr/bin/env python3
"""Fetch 16 genuinely diverse, ungated HuggingFace datasets via https://hf-mirror.com
(plus 3 local corpora -> 19 total distinct real-world datasets!) into `data/hf_corpora/`
as clean UTF-8 train/eval binary shards (~1.5–2.0 MB train + 80 KB eval each).

Covers 8 broad macro-families so we can rigorously observe BOTH:
  - Early autonomous expansion across truly novel families (English prose, code, Chinese,
    math reasoning, science QA, news, movie/restaurant reviews, dialogue);
  - Genuine saturation & self-convergence once subsequent novel datasets fall inside the
    spanned semantic/syntactic manifold (NO new sheets born on consecutive novel datasets!).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
OUT_DIR = Path("data/hf_corpora")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = OUT_DIR / "_hf_cache"


def save_split(name: str, text_chunks: list[str], train_bytes: int = 1_500_000, eval_bytes: int = 80_000) -> dict:
    full = "\n\n".join(t.strip() for t in text_chunks if t and t.strip())
    raw = full.encode("utf-8", errors="ignore")
    if len(raw) < eval_bytes + 40_000:
        n_ev = max(16_000, len(raw) // 6)
        tr_b = raw[:-n_ev]
        ev_b = raw[-n_ev:]
    else:
        tr_b = raw[: min(train_bytes, len(raw) - eval_bytes)]
        ev_b = raw[len(tr_b) : len(tr_b) + eval_bytes]
    (OUT_DIR / f"{name}_train.bin").write_bytes(tr_b)
    (OUT_DIR / f"{name}_eval.bin").write_bytes(ev_b)
    info = {"name": name, "train_bytes": len(tr_b), "eval_bytes": len(ev_b)}
    print(f"  [OK] {name:24s} -> train={len(tr_b)/1e6:.2f} MB | eval={len(ev_b)/1e3:.1f} KB", flush=True)
    return info


def dl(repo: str, filename: str) -> Path:
    return Path(
        hf_hub_download(
            repo_id=repo,
            filename=filename,
            repo_type="dataset",
            endpoint="https://hf-mirror.com",
            cache_dir=str(CACHE_DIR),
        )
    )


def extract_parquet(path: Path, cols: list[str], limit_rows: int = 30000) -> list[str]:
    tbl = pq.read_table(path, columns=cols)
    n = min(len(tbl), limit_rows)
    data = [tbl[c].to_pylist()[:n] for c in cols]
    out = []
    for row in zip(*data):
        parts = [str(v).strip() for v in row if v is not None and str(v).strip()]
        if parts:
            out.append("\n".join(parts))
    return out


def extract_json_any(path: Path, keys: list[str], limit_rows: int = 15000) -> list[str]:
    txt = path.read_text(encoding="utf-8", errors="ignore").strip()
    out = []
    if txt.startswith("["):
        arr = json.loads(txt)
        for obj in arr[:limit_rows]:
            if isinstance(obj, dict):
                parts = [str(obj.get(k, "")).strip() for k in keys if str(obj.get(k, "")).strip()]
                if parts:
                    out.append("\n".join(parts))
    else:
        for i, line in enumerate(txt.splitlines()):
            if i >= limit_rows:
                break
            try:
                obj = json.loads(line)
                parts = [str(obj.get(k, "")).strip() for k in keys if str(obj.get(k, "")).strip()]
                if parts:
                    out.append("\n".join(parts))
            except Exception:
                continue
    return out


def main() -> None:
    t0 = time.time()
    print("=== Fetching 15 Compact Diverse HuggingFace Datasets via https://hf-mirror.com ===", flush=True)

    # All verified ungated compact files (0.4 MB – 40 MB each)
    jobs = [
        ("hf_wikitext103", "Salesforce/wikitext", "wikitext-103-raw-v1/train-00000-of-00002.parquet", "parquet", ["text"]),
        ("hf_gsm8k_math", "openai/gsm8k", "main/train-00000-of-00001.parquet", "parquet", ["question", "answer"]),
        ("hf_sciq_science", "allenai/sciq", "data/train-00000-of-00001.parquet", "parquet", ["question", "correct_answer", "support"]),
        ("hf_alpaca_en", "tatsu-lab/alpaca", "data/train-00000-of-00001-a09b74b3ef9c3b56.parquet", "parquet", ["instruction", "input", "output"]),
        ("hf_oasst1_chat", "OpenAssistant/oasst1", "data/train-00000-of-00001-b42a775f407cee45.parquet", "parquet", ["text"]),
        ("hf_ag_news", "fancyzhx/ag_news", "data/train-00000-of-00001.parquet", "parquet", ["text"]),
        ("hf_cnn_news", "abisee/cnn_dailymail", "3.0.0/validation-00000-of-00001.parquet", "parquet", ["article"]),
        ("hf_bbc_news", "SetFit/bbc-news", "test.jsonl", "json", ["text"]),
        ("hf_imdb_reviews", "stanfordnlp/imdb", "plain_text/train-00000-of-00001.parquet", "parquet", ["text"]),
        ("hf_yelp_reviews", "yelp_review_full", "yelp_review_full/test-00000-of-00001.parquet", "parquet", ["text"]),
        ("hf_squad_qa", "rajpurkar/squad", "plain_text/train-00000-of-00001.parquet", "parquet", ["context", "question"]),
        ("hf_20newsgroups", "SetFit/20_newsgroups", "test.jsonl", "json", ["text"]),
        ("hf_python_25k", "flytech/python-codes-25k", "python-codes-25k.json", "json", ["instruction", "output"]),
        ("hf_codealpaca", "sahil2801/CodeAlpaca-20k", "code_alpaca_20k.json", "json", ["instruction", "output"]),
        ("hf_alpaca_zh", "shibing624/alpaca-zh", "alpaca_gpt4_data_zh.json", "json", ["instruction", "output"]),
    ]

    manifest = []
    for name, repo, fname, kind, cols in jobs:
        if (OUT_DIR / f"{name}_train.bin").exists() and (OUT_DIR / f"{name}_eval.bin").exists():
            tr_n = (OUT_DIR / f"{name}_train.bin").stat().st_size
            ev_n = (OUT_DIR / f"{name}_eval.bin").stat().st_size
            print(f"  [CACHED] {name:24s} -> train={tr_n/1e6:.2f} MB | eval={ev_n/1e3:.1f} KB", flush=True)
            manifest.append({"name": name, "repo": repo, "train_bytes": tr_n, "eval_bytes": ev_n})
            continue
        try:
            p = dl(repo, fname)
            chunks = extract_parquet(p, cols) if kind == "parquet" else extract_json_any(p, cols)
            info = save_split(name, chunks)
            info["repo"] = repo
            manifest.append(info)
        except Exception as e:
            print(f"  [FAIL] {name} ({repo}): {e}", flush=True)

    # Add 3 local multi-GB corpora slices -> 18 total real-world corpora!
    for loc_name, tr_p, ev_p, skip in [
        ("local_tinystories", "data/text/tinystories-v2/TinyStoriesV2-GPT4-train.txt", "data/text/tinystories-v2/TinyStoriesV2-GPT4-valid.txt", 0),
        ("local_pg19_books", "data/text/pg19/train.txt", "data/text/pg19/test.txt", 4096),
        ("local_zh_wiki", "data/text/zh-wikipedia/train.txt", "data/text/zh-wikipedia/test.txt", 0),
    ]:
        with open(tr_p, "rb") as f:
            f.seek(skip); tb = f.read(1_500_000)
        with open(ev_p, "rb") as f:
            f.seek(skip); eb = f.read(80_000)
        (OUT_DIR / f"{loc_name}_train.bin").write_bytes(tb)
        (OUT_DIR / f"{loc_name}_eval.bin").write_bytes(eb)
        manifest.append({"name": loc_name, "repo": "local", "train_bytes": len(tb), "eval_bytes": len(eb)})
        print(f"  [LOCAL]  {loc_name:24s} -> train={len(tb)/1e6:.2f} MB | eval={len(eb)/1e3:.1f} KB", flush=True)

    (OUT_DIR / "manifest.json").write_text(json.dumps({"wall_s": round(time.time() - t0, 1), "corpora": manifest}, indent=2), encoding="utf-8")
    print(f"\nReady: {len(manifest)} diverse corpora downloaded/prepared in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
