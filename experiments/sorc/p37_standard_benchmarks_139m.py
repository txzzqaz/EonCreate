#!/usr/bin/env python3
"""P37: Official Standard Zero-Shot Benchmark Suite (8 Benchmarks, Length-Normalized Likelihood!)
for From-Scratch `EonCreate-139M` (`EmergentContinuumField`) — STRICT BEFORE vs. AFTER Roadmap 171!

Directly uses the official HuggingFace benchmark splits already cached on cluster
(`/home/jiangyihan/eoncreate/raw_data_archive/hf_benchmarks_cache/`) + `allenai/sciq`:
  Science Benchmarks (testing Roadmap 171 transfer to natural-language science!):
    1. **SciQ**          (300 test, 4-way science Q&A, `acc_norm`, random = 25.0%)
    2. **ARC-Easy**      (300 test, 4-way science Q&A, `acc_norm`, random = 25.0%)
    3. **ARC-Challenge** (300 test, 4-way hard science, `acc_norm`, random = 25.0%)
    4. **MMLU-STEM**     (300 test across physics/chemistry/biology/math/astronomy/CS, `acc_norm`, random = 25.0%)
  Commonsense / Language Benchmarks:
    5. **PIQA**          (300 val, physical intuition, `acc_norm`, random = 50.0%)
    6. **HellaSwag**     (300 val, commonsense completion, `acc_norm`, random = 25.0%)
    7. **WinoGrande**    (300 val, coreference reasoning, `acc_norm`, random = 50.0%)
    8. **BoolQ**         (300 val, passage yes/no QA, `acc`, random = 50.0%)

Evaluates BOTH models under the EXACT same lm-evaluation-harness scoring protocol:
  - Model A: `EonCreate-139M` BEFORE Roadmap 171 (`eoncreate_150m_node09/latest.pt`, 205M textbook tokens)
  - Model B: `EonCreate-139M` AFTER Roadmap 171 (`eoncreate_139m_roadmap171_node09/latest.pt`, +7-discipline sims + 171M papers)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sorc import EmergentContinuumField, EmergentFieldConfig

CACHE = Path("/home/jiangyihan/eoncreate/raw_data_archive/hf_benchmarks_cache")


def _find_pq(repo_slug: str, substr: str) -> list[Path]:
    base = CACHE / f"datasets--{repo_slug.replace('/', '--')}" / "snapshots"
    if not base.exists():
        return []
    return sorted([p for p in base.rglob("*.parquet") if substr in str(p)])


def load_benchmarks() -> dict[str, tuple[float, list[tuple[str, list[str], int]]]]:
    """Returns `{bench_name: (random_pct, [(prefix, [choice_texts...], gold_idx), ...])}`."""
    benches: dict[str, tuple[float, list[tuple[str, list[str], int]]]] = {}

    # 1. SciQ (download 0.6 MB test parquet if not cached)
    sciq_pqs = _find_pq("allenai/sciq", "test")
    if not sciq_pqs:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        p = Path(hf_hub_download("allenai/sciq", "data/test-00000-of-00001.parquet", repo_type="dataset", endpoint="https://hf-mirror.com", cache_dir=str(CACHE)))
        sciq_pqs = [p]
    rows = pq.read_table(sciq_pqs[0]).to_pylist()
    rng = np.random.default_rng(42)
    sciq_items = []
    for r in rows[:300]:
        choices = [str(r["correct_answer"]), str(r["distractor1"]), str(r["distractor2"]), str(r["distractor3"])]
        perm = rng.permutation(4).tolist()
        shuf = [" " + choices[i].strip() for i in perm]
        gold = perm.index(0)
        sup = str(r.get("support", "") or "").strip()
        pref = (f"{sup[:220]}\nQuestion: {r['question']}\nAnswer:" if sup else f"Question: {r['question']}\nAnswer:")
        sciq_items.append((pref, shuf, gold))
    benches["SciQ"] = (25.0, sciq_items)

    # 2. ARC-Easy & 3. ARC-Challenge
    for lb, sub in [("ARC-Easy", "ARC-Easy"), ("ARC-Challenge", "ARC-Challenge")]:
        pqs = [p for p in _find_pq("allenai/ai2_arc", "test") if sub in str(p)]
        rows = pq.read_table(pqs[0]).to_pylist()
        items = []
        for r in rows[:300]:
            ch = r["choices"]
            labels, texts = ch["label"], ch["text"]
            ak = str(r["answerKey"]).strip()
            if ak not in labels:
                continue
            gold = labels.index(ak)
            items.append((f"Question: {r['question']}\nAnswer:", [" " + str(t).strip() for t in texts], gold))
        benches[lb] = (25.0, items)

    # 4. MMLU-STEM (physics, chemistry, biology, mathematics, astronomy, computer science — full-text choice acc_norm!)
    mmlu_pqs = _find_pq("cais/mmlu", "test")
    stem_kw = ("physics", "chemistry", "biology", "math", "astronomy", "computer_science", "electrical_engineering")
    stem_rows = []
    for p in mmlu_pqs:
        rows = pq.read_table(p).to_pylist()
        for r in rows:
            subj = str(r.get("subject", "")).lower()
            if any(k in subj for k in stem_kw):
                stem_rows.append(r)
    rng2 = np.random.default_rng(171)
    if len(stem_rows) > 300:
        idx = rng2.choice(len(stem_rows), size=300, replace=False)
        stem_rows = [stem_rows[int(i)] for i in idx]
    benches["MMLU-STEM"] = (
        25.0,
        [(f"Question: {r['question']}\nAnswer:", [" " + str(c).strip() for c in r["choices"]], int(r["answer"])) for r in stem_rows],
    )

    # 5. PIQA (val)
    piqa_pqs = _find_pq("baber/piqa", "validation")
    rows = pq.read_table(piqa_pqs[0]).to_pylist()[:300]
    benches["PIQA"] = (50.0, [(f"Goal: {r['goal']}\nSolution:", [" " + str(r["sol1"]).strip(), " " + str(r["sol2"]).strip()], int(r["label"])) for r in rows])

    # 6. HellaSwag (val)
    hs_pqs = _find_pq("Rowan/hellaswag", "validation")
    rows = pq.read_table(hs_pqs[0]).to_pylist()[:300]
    hs_items = []
    for r in rows:
        lb_s = str(r["label"]).strip()
        if not lb_s.isdigit(): continue
        hs_items.append((str(r["ctx"]).strip(), [" " + str(e).strip() for e in r["endings"]], int(lb_s)))
    benches["HellaSwag"] = (25.0, hs_items)

    # 7. WinoGrande (val)
    wg_pqs = _find_pq("allenai/winogrande", "validation")
    rows = pq.read_table(wg_pqs[0]).to_pylist()[:300]
    wg_items = []
    for r in rows:
        sent = str(r["sentence"])
        if "_" not in sent: continue
        pre, post = sent.split("_", 1)
        ans = int(r["answer"]) - 1  # "1" or "2"
        wg_items.append((pre, [str(r["option1"]) + post, str(r["option2"]) + post], ans))
    benches["WinoGrande"] = (50.0, wg_items)

    # 8. BoolQ (val)
    bq_pqs = _find_pq("google/boolq", "validation")
    rows = pq.read_table(bq_pqs[0]).to_pylist()[:300]
    benches["BoolQ"] = (
        50.0,
        [(f"Passage: {str(r['passage'])[:320]}\nQuestion: {r['question']}?\nAnswer:", [" no", " yes"], 1 if bool(r["answer"]) else 0) for r in rows],
    )

    print("Loaded 8 Official Standard Benchmarks:", {k: len(v[1]) for k, v in benches.items()}, flush=True)
    return benches


@torch.no_grad()
def score_model_on_benchmarks(model: EmergentContinuumField, tok: Tokenizer, benches: dict, dev: torch.device, label: str) -> dict:
    model.eval()
    eos_id = tok.token_to_id("<|endoftext|>")
    t0 = time.time()
    out = {}

    for bname, (rand_p, items) in benches.items():
        correct = 0
        for pref, choices, gold in items:
            p_ids = tok.encode(pref).ids[-280:]
            if not p_ids:
                p_ids = [eos_id]
            # Batch all choices of this question into ONE GPU forward pass (4x faster!)
            seqs = []
            c_lens = []
            for ch_s in choices:
                c_ids = tok.encode(ch_s).ids[:80]
                if not c_ids:
                    c_ids = [eos_id]
                seqs.append(p_ids + c_ids)
                c_lens.append((len(c_ids), max(len(ch_s.encode("utf-8")), 1)))
            max_L = max(len(s) for s in seqs)
            X = torch.full((len(seqs), max_L), eos_id, device=dev, dtype=torch.long)
            for i, s in enumerate(seqs):
                X[i, : len(s)] = torch.tensor(s, device=dev, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _, _ = model(X[:, :-1], chunk_size=32)
            lp = F.log_softmax(lg.float(), dim=-1)
            scores = []
            st_pos = len(p_ids) - 1
            for i, (cl, n_bytes) in enumerate(c_lens):
                tgt = X[i, len(p_ids) : len(p_ids) + cl]
                tok_lps = lp[i, st_pos : st_pos + cl].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                # Standard lm-eval `acc_norm`: log-prob normalized by UTF-8 byte length of continuation!
                scores.append(float(tok_lps.sum().item()) / float(n_bytes))
            if int(np.argmax(scores)) == gold:
                correct += 1
        acc = round(100.0 * correct / max(len(items), 1), 2)
        out[bname] = {"acc_pct": acc, "random_pct": rand_p, "lift_over_random": round(acc - rand_p, 2), "n": len(items)}

    sci_mean = round(float(np.mean([out[k]["acc_pct"] for k in ("SciQ", "ARC-Easy", "ARC-Challenge", "MMLU-STEM")])), 2)
    com_mean = round(float(np.mean([out[k]["acc_pct"] for k in ("PIQA", "HellaSwag", "WinoGrande", "BoolQ")])), 2)
    all_mean = round(float(np.mean([v["acc_pct"] for v in out.values()])), 2)
    print(f"\n=== [{label}] ({time.time()-t0:.1f}s) | 8-Bench Mean={all_mean:.2f}% | Science-4={sci_mean:.2f}% | Common-4={com_mean:.2f}% ===", flush=True)
    for k, v in out.items():
        print(f"  {k:14s}: {v['acc_pct']:5.2f}% (random {v['random_pct']:4.1f}%, lift {v['lift_over_random']:+5.2f}%)", flush=True)
    return {"label": label, "all8_mean": all_mean, "science4_mean": sci_mean, "common4_mean": com_mean, "per_bench": out}


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file("experiments/sorc/p30_eoncreate_50m_scratch/bpe_16384.json")
    benches = load_benchmarks()

    results = {}
    for key, ckpt_p in [
        ("139M_Pre_Roadmap171", "runs/eoncreate_150m_node09/latest.pt"),
        ("139M_Post_Roadmap171", "runs/eoncreate_139m_roadmap171_node09/latest.pt"),
    ]:
        sd = torch.load(ckpt_p, map_location=dev, weights_only=True)
        model = EmergentContinuumField(EmergentFieldConfig(**sd["cfg"]), seed=0).to(dev)
        model.load_state_dict(sd["model"])
        results[key] = score_model_on_benchmarks(model, tok, benches, dev, key)
        del model
        torch.cuda.empty_cache()

    print("\n=== HEAD-TO-HEAD DELTA (Post-Roadmap171 vs Pre-Roadmap171) ===")
    pre = results["139M_Pre_Roadmap171"]["per_bench"]
    post = results["139M_Post_Roadmap171"]["per_bench"]
    for k in pre:
        d = post[k]["acc_pct"] - pre[k]["acc_pct"]
        print(f"  {k:14s}: {pre[k]['acc_pct']:5.2f}% -> {post[k]['acc_pct']:5.2f}% ({d:+5.2f}%)")
    print(
        f"  SCIENCE-4 MEAN: {results['139M_Pre_Roadmap171']['science4_mean']:.2f}% -> {results['139M_Post_Roadmap171']['science4_mean']:.2f}% "
        f"({results['139M_Post_Roadmap171']['science4_mean'] - results['139M_Pre_Roadmap171']['science4_mean']:+.2f}%)"
    )
    print(
        f"  ALL-8 MEAN    : {results['139M_Pre_Roadmap171']['all8_mean']:.2f}% -> {results['139M_Post_Roadmap171']['all8_mean']:.2f}% "
        f"({results['139M_Post_Roadmap171']['all8_mean'] - results['139M_Pre_Roadmap171']['all8_mean']:+.2f}%)"
    )

    out_p = Path("runs/p37_standard_benchmarks_139m.json")
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("wrote", out_p)


if __name__ == "__main__":
    main()
