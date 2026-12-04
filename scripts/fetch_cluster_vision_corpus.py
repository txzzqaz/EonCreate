#!/usr/bin/env python3
"""Cluster-Direct Compact Vision-Understanding & Text-to-Image Dataset Fetcher (ZERO local disk!).

Downloads 6 compact, self-contained (embedded JPEG/PNG bytes inside Parquet) datasets directly
to `/home/jiangyihan/eoncreate/data/vision/` on the cluster via `https://hf-mirror.com`:

  Image Understanding (VQA / Scientific Diagrams / Charts):
    1. `derek-thomas/ScienceQA`  (scientific diagrams + lectures + Q&A)
    2. `lmms-lab/ai2d`           (biology/physics/earth-science diagrams + Q&A)
    3. `HuggingFaceM4/ChartQA`   (numerical charts + Q&A)

  Text-to-Image & Image Captioning (Real Photos + Stylized Generation):
    4. `jxie/flickr8k`                    (8,000 real photographs with 5 captions each)
    5. `reach-vb/pokemon-blip-captions`   (stylized T2I fast benchmark, 99.7 MB)
    6. `lmms-lab/COCO-Caption2017`        (1 compact shard of real-world scenes + rich captions)
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

BASE = Path("/home/jiangyihan/eoncreate")
OUT_DIR = BASE / "data/vision"
CACHE_DIR = OUT_DIR / "_dl_cache"


def fetch_parquets(name: str, repo: str, max_files: int = 2, split_hint: str = "train") -> dict:
    sub = OUT_DIR / name
    sub.mkdir(parents=True, exist_ok=True)
    done_flag = sub / "_DONE.json"
    if done_flag.exists():
        info = json.loads(done_flag.read_text(encoding="utf-8"))
        print(f"  [CACHED] {name:20s} ({repo}) -> {info['files']} files, {info['total_mb']} MB, {info['rows']} rows", flush=True)
        return info

    api = HfApi(endpoint="https://hf-mirror.com")
    fs = [f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet")]
    # Prefer matching split_hint first, plus 1 test/val shard if available!
    tr_fs = [f for f in fs if split_hint in f.lower()]
    ev_fs = [f for f in fs if ("test" in f.lower() or "val" in f.lower()) and f not in tr_fs]
    chosen = tr_fs[:max_files] + ev_fs[:1]
    if not chosen:
        chosen = fs[:max_files]

    t0 = time.time()
    saved_files = []
    tot_rows = 0
    tot_bytes = 0
    for fn in chosen:
        dst = sub / Path(fn).name
        if not dst.exists():
            p = Path(
                hf_hub_download(
                    repo_id=repo,
                    filename=fn,
                    repo_type="dataset",
                    endpoint="https://hf-mirror.com",
                    cache_dir=str(CACHE_DIR),
                )
            )
            shutil.copy2(p, dst)
        pf = pq.ParquetFile(dst)
        tot_rows += pf.metadata.num_rows
        tot_bytes += dst.stat().st_size
        saved_files.append({"file": dst.name, "rows": pf.metadata.num_rows, "cols": pf.schema_arrow.names})

    info = {
        "name": name,
        "repo": repo,
        "files": len(saved_files),
        "rows": tot_rows,
        "total_mb": round(tot_bytes / 1e6, 1),
        "wall_s": round(time.time() - t0, 1),
        "shards": saved_files,
    }
    done_flag.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"  [OK]     {name:20s} ({info['wall_s']:5.1f}s) -> {info['files']} parquet(s), {info['total_mb']:6.1f} MB, {info['rows']:,} rows", flush=True)
    return info


def main() -> None:
    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Cluster-Direct Compact Vision-Understanding & Text-to-Image Fetch ===", flush=True)
    jobs = [
        ("scienceqa_img", "derek-thomas/ScienceQA", 1, "train"),
        ("ai2d_diagrams", "lmms-lab/ai2d", 2, "test"),
        ("chartqa", "HuggingFaceM4/ChartQA", 1, "train"),
        ("flickr8k", "jxie/flickr8k", 1, "train"),
        ("pokemon_t2i", "reach-vb/pokemon-blip-captions", 1, "train"),
        ("coco_caption_1sh", "lmms-lab/COCO-Caption2017", 1, "val"),
    ]
    manifest = []
    for name, repo, mf, sh in jobs:
        try:
            manifest.append(fetch_parquets(name, repo, max_files=mf, split_hint=sh))
        except Exception as e:
            print(f"  [FAIL]   {name:20s} ({repo}): {e}", flush=True)

    shutil.rmtree(CACHE_DIR, ignore_errors=True)
    tot_mb = round(sum(m["total_mb"] for m in manifest), 1)
    tot_rows = sum(m["rows"] for m in manifest)
    (OUT_DIR / "manifest.json").write_text(
        json.dumps({"total_mb": tot_mb, "total_rows": tot_rows, "wall_s": round(time.time() - t_all, 1), "datasets": manifest}, indent=2),
        encoding="utf-8",
    )
    print(f"\n=== ALL VISION DATASETS READY ON CLUSTER: {tot_rows:,} image-text items ({tot_mb} MB) in {time.time()-t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
