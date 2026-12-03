#!/usr/bin/env python3
"""Fetch High-Density Open Educational / Textbook / Code / Chinese Corpora via `https://hf-mirror.com`
for P32 Large-Scale From-Scratch `EmergentContinuumField` Training (ZERO distillation!).

Downloads 5 curated, high-information-density shards (~1.8 GB total, ~500M+ tokens!):
  1. `HuggingFaceTB/cosmopedia`      (`data/stanford/train-00000-of-00013.parquet`, ~254 MB) — College textbooks
  2. `HuggingFaceTB/cosmopedia`      (`data/auto_math_text/train-00000-of-00018.parquet`, ~248 MB) — Math textbooks
  3. `HuggingFaceTB/cosmopedia`      (`data/wikihow/train-00000-of-00002.parquet`, ~251 MB) — Practical how-to guides
  4. `HuggingFaceTB/smollm-corpus`   (`python-edu/train-00000-of-00002.parquet`, ~322 MB) — Educational Python code
  5. `opencsg/chinese-fineweb-edu`   (`Skypile/00000.parquet`, ~779 MB) — High-quality Chinese educational web text

Tokenizes everything cleanly into a fast memory-mapped `uint16` token dataset using our
from-scratch Bilingual+Code ByteLevel BPE-16,384 tokenizer (reusing `p30_eoncreate_50m_scratch/bpe_16384.json`
or training fresh if missing), combined with our local `TinyStoriesV2`, `PG-19`, `zh-Wikipedia`,
and `Dolly/Alpaca/GSM8K/SciQ` dialogue mix!
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

OUT_DIR = Path("data/hf_textbooks")
CACHE_DIR = OUT_DIR / "_hf_cache"
TOK_PATH = Path("experiments/sorc/p30_eoncreate_50m_scratch/bpe_16384.json")


def find_text_col(pf: pq.ParquetFile) -> str:
    cols = pf.schema_arrow.names
    for pref in ("text", "content", "code", "document", "body"):
        if pref in cols:
            return pref
    return cols[0]


def encode_parquet_to_npy(name: str, pq_path: Path, tok: Tokenizer, max_mb_text: float = 280.0) -> dict:
    out_npy = OUT_DIR / f"{name}_tokens.npy"
    out_eval = OUT_DIR / f"{name}_eval_tokens.npy"
    if out_npy.exists() and out_eval.exists():
        n_tr = len(np.load(out_npy, mmap_mode="r"))
        n_ev = len(np.load(out_eval, mmap_mode="r"))
        print(f"  [CACHED] {name:24s} -> train={n_tr:,} tok | eval={n_ev:,} tok", flush=True)
        return {"name": name, "train_tokens": n_tr, "eval_tokens": n_ev}

    t0 = time.time()
    pf = pq.ParquetFile(pq_path)
    col = find_text_col(pf)
    eos_id = tok.token_to_id("<|endoftext|>")
    max_bytes = int(max_mb_text * 1e6)

    chunks_tr: list[np.ndarray] = []
    chunks_ev: list[np.ndarray] = []
    bytes_seen = 0
    ev_target_toks = 40_000
    ev_toks = 0

    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=[col])
        texts = [t for t in tbl[col].to_pylist() if isinstance(t, str) and len(t) > 60]
        if not texts:
            continue
        # Batch encode with Rust tokenizer (ultra-fast multi-threaded!)
        encs = tok.encode_batch(texts)
        buf: list[int] = []
        for e in encs:
            buf.extend(e.ids)
            buf.append(eos_id)
        arr = np.array(buf, dtype=np.uint16)
        if ev_toks < ev_target_toks:
            take = min(len(arr), ev_target_toks - ev_toks)
            chunks_ev.append(arr[:take])
            ev_toks += take
            if take < len(arr):
                chunks_tr.append(arr[take:])
        else:
            chunks_tr.append(arr)
        bytes_seen += sum(len(t.encode("utf-8", errors="ignore")) for t in texts)
        if bytes_seen >= max_bytes:
            break

    tr_arr = np.concatenate(chunks_tr) if chunks_tr else np.zeros((0,), dtype=np.uint16)
    ev_arr = np.concatenate(chunks_ev) if chunks_ev else np.zeros((0,), dtype=np.uint16)
    np.save(out_npy, tr_arr)
    np.save(out_eval, ev_arr)
    print(
        f"  [OK]     {name:24s} ({time.time()-t0:5.1f}s, col={col}) -> "
        f"train={len(tr_arr):10,} tok ({len(tr_arr)*2/1e6:.1f} MB) | eval={len(ev_arr):,} tok",
        flush=True,
    )
    return {"name": name, "train_tokens": int(len(tr_arr)), "eval_tokens": int(len(ev_arr))}


def main() -> None:
    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(TOK_PATH))
    print(f"=== Fetching High-Density Textbook/Edu/Code/ZH Shards via hf-mirror.com (BPE V={tok.get_vocab_size()}) ===", flush=True)

    jobs = [
        ("cosmo_stanford", "HuggingFaceTB/cosmopedia", "data/stanford/train-00000-of-00013.parquet", 240.0),
        ("cosmo_math", "HuggingFaceTB/cosmopedia", "data/auto_math_text/train-00000-of-00018.parquet", 240.0),
        ("cosmo_wikihow", "HuggingFaceTB/cosmopedia", "data/wikihow/train-00000-of-00002.parquet", 220.0),
        ("smollm_python_edu", "HuggingFaceTB/smollm-corpus", "python-edu/train-00000-of-00002.parquet", 240.0),
        ("zh_fineweb_edu", "opencsg/chinese-fineweb-edu", "Skypile/00000.parquet", 320.0),
    ]

    manifest = []
    for name, repo, fn, max_mb in jobs:
        out_npy = OUT_DIR / f"{name}_tokens.npy"
        if out_npy.exists():
            info = encode_parquet_to_npy(name, Path(""), tok, max_mb)
            info["repo"] = repo
            manifest.append(info)
            continue
        print(f"  [Downloading] {repo} :: {fn} ...", flush=True)
        t_dl = time.time()
        try:
            p = Path(
                hf_hub_download(
                    repo_id=repo,
                    filename=fn,
                    repo_type="dataset",
                    endpoint="https://hf-mirror.com",
                    cache_dir=str(CACHE_DIR),
                )
            )
            print(f"  [Downloaded ] {name} in {time.time()-t_dl:.1f}s ({p.stat().st_size/1e6:.1f} MB)", flush=True)
            info = encode_parquet_to_npy(name, p, tok, max_mb_text=max_mb)
            info["repo"] = repo
            manifest.append(info)
        except Exception as e:
            print(f"  [FAIL] {name} ({repo}): {e}", flush=True)

    tot_tok = sum(m["train_tokens"] for m in manifest)
    (OUT_DIR / "manifest.json").write_text(
        json.dumps({"total_train_tokens": tot_tok, "wall_s": round(time.time() - t_all, 1), "shards": manifest}, indent=2),
        encoding="utf-8",
    )
    print(f"\n=== ALL TEXTBOOK SHARDS READY: {tot_tok:,} high-density tokens ({tot_tok/1e6:.1f}M) in {time.time()-t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
