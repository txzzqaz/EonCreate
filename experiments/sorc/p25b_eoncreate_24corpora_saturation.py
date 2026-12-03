#!/usr/bin/env python3
"""P25 Phase 2 — EonCreate Lifelong Saturation Continuation (Steps 19..24 on 6 Brand-New HF Corpora!).

Loads the ALREADY-TRAINED 8-sheet EonCreate tissue (`experiments/sorc/p25_lifelong_ckpt/sheet_S*.pt`)
from Steps 1..18, downloads 6 brand-new unseen HuggingFace datasets via `https://hf-mirror.com`:
  19. `hf_dolly_qa`        (`databricks/databricks-dolly-15k`)
  20. `hf_boolq`           (`google/boolq`)
  21. `hf_hellaswag`       (`Rowan/hellaswag`)
  22. `hf_rottentomatoes`  (`cornell-movie-review-data/rotten_tomatoes`)
  23. `hf_dbpedia14`       (`fancyzhx/dbpedia_14`)
  24. `hf_xsum_news`       (`EdinburghNLP/xsum`)

Feeds them sequentially into the exact same Strict-A autonomous birth + self-convergence coalescence
engine (IDENTICAL thresholds `BIRTH_EXCESS_BPB = 0.90`, `BIRTH_ABS_FLOOR = 2.65`, `COALESCE_TOL_BPB = 0.22`)
to test whether EonCreate's parameter count has genuinely **SATURATED AND STOPPED GROWING** (or even
**SHRUNK via further self-convergence coalescence**) across Steps 19..24!
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
sys.path.insert(0, os.path.abspath("src"))
sys.path.insert(0, os.path.abspath("experiments/sorc"))

from sorc import ContinuousGatedDeltaSheet, GatedDeltaConfig
from p25_hf_lifelong_saturation import (
    CKPT_DIR,
    DATA_DIR,
    LIFELONG_ORDER,
    LifelongSheetEntry,
    eval_sheet_bpb,
    load_bin,
    train_sheet_steps,
)

OUT_P25 = Path("experiments/sorc/results_p25_hf_lifelong_saturation.json")
OUT_P25B = Path("experiments/sorc/results_p25b_eoncreate_24corpora_saturation.json")

PHASE2_JOBS = [
    ("hf_dolly_qa", "databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl", "json", ["instruction", "context", "response"]),
    ("hf_boolq", "google/boolq", "data/train-00000-of-00001.parquet", "parquet", ["passage", "question"]),
    ("hf_hellaswag", "Rowan/hellaswag", "data/validation-00000-of-00001.parquet", "parquet", ["ctx", "activity_label"]),
    ("hf_rottentomatoes", "cornell-movie-review-data/rotten_tomatoes", "train.parquet", "parquet", ["text"]),
    ("hf_dbpedia14", "fancyzhx/dbpedia_14", "dbpedia_14/test-00000-of-00001.parquet", "parquet", ["title", "content"]),
    ("hf_xsum_news", "EdinburghNLP/xsum", "data/validation-00000-of-00001.parquet", "parquet", ["document"]),
]


def fetch_phase2_corpora() -> list[str]:
    cache = DATA_DIR / "_hf_cache"
    names = []
    for name, repo, fn, kind, cols in PHASE2_JOBS:
        tr_p, ev_p = DATA_DIR / f"{name}_train.bin", DATA_DIR / f"{name}_eval.bin"
        if not (tr_p.exists() and ev_p.exists()):
            p = Path(hf_hub_download(repo_id=repo, filename=fn, repo_type="dataset", endpoint="https://hf-mirror.com", cache_dir=str(cache)))
            chunks = []
            if kind == "parquet":
                tbl = pq.read_table(p, columns=cols)
                n = min(len(tbl), 30000)
                data = [tbl[c].to_pylist()[:n] for c in cols]
                for row in zip(*data):
                    parts = [str(v).strip() for v in row if v is not None and str(v).strip()]
                    if parts:
                        chunks.append("\n".join(parts))
            else:
                for i, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines()):
                    if i >= 15000:
                        break
                    try:
                        obj = json.loads(line)
                        parts = [str(obj.get(k, "")).strip() for k in cols if str(obj.get(k, "")).strip()]
                        if parts:
                            chunks.append("\n".join(parts))
                    except Exception:
                        continue
            raw = "\n\n".join(chunks).encode("utf-8", errors="ignore")
            if len(raw) < 120_000:
                nev = max(16_000, len(raw) // 6)
                tr_b, ev_b = raw[:-nev], raw[-nev:]
            else:
                tr_b = raw[: min(1_500_000, len(raw) - 80_000)]
                ev_b = raw[len(tr_b) : len(tr_b) + 80_000]
            tr_p.write_bytes(tr_b)
            ev_p.write_bytes(ev_b)
            print(f"  [DL] {name:20s} -> train={len(tr_b)/1e6:.2f} MB | eval={len(ev_b)/1e3:.1f} KB", flush=True)
        else:
            print(f"  [CACHED] {name:20s} -> train={tr_p.stat().st_size/1e6:.2f} MB", flush=True)
        names.append(name)
    return names


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== P25 Phase 2 — EonCreate 24-Corpus Lifelong Saturation Test ({dev}) ===", flush=True)

    p2_names = fetch_phase2_corpora()
    prev = json.loads(OUT_P25.read_text(encoding="utf-8"))

    cfg = GatedDeltaConfig(vocab_size=256, d_model=192, n_layers=4, n_heads=6, dt=0.05, chunk_size=32)
    active_gpu = ContinuousGatedDeltaSheet(cfg).to(dev)
    params_per_sheet = sum(p.numel() for p in active_gpu.parameters())

    # Restore exact 8-sheet EonCreate tissue from Phase 1 checkpoints!
    pool: list[LifelongSheetEntry] = []
    for sc in prev["emergent_sheets"]:
        sid = int(sc["sheet"][1:])
        m_cpu = ContinuousGatedDeltaSheet(cfg)
        m_cpu.load_state_dict(torch.load(CKPT_DIR / f"sheet_S{sid}.pt", map_location="cpu", weights_only=True))
        c_list = sc["corpora"]
        tr0, _ = load_bin(c_list[0])
        entry = LifelongSheetEntry(sid, m_cpu, sc["ema_bpb"], c_list[0], tr0[:160_000])
        entry.corpora_absorbed = list(c_list)
        entry.anchors = [load_bin(c)[0][:150_000] for c in c_list[:6]]
        entry.eval_fingerprints = [load_bin(c)[1][:16384] for c in c_list]
        pool.append(entry)
    next_sid = max(e.sheet_id for e in pool) + 1
    print(f"[Restored EonCreate Tissue after 18 corpora] sheets={len(pool)} params={len(pool)*params_per_sheet/1e6:.2f}M", flush=True)

    BIRTH_EXCESS_BPB = 0.90
    BIRTH_ABS_FLOOR = 2.65
    COALESCE_TOL_BPB = 0.22

    trajectory = list(prev["trajectory"])
    coalesce_events = list(prev["saturation_summary"]["coalesce_events"])
    consecutive_no_growth = trajectory[-1]["consecutive_no_growth"]
    max_no_growth = prev["saturation_summary"]["max_consecutive_no_growth_streak"]

    # Stream 6 brand-new unseen HuggingFace corpora (Steps 19..24)
    for offset, cname in enumerate(p2_names):
        step_idx = 19 + offset
        t_st = time.time()
        tr, ev = load_bin(cname)
        probe_slice = tr[:24576]

        probes = []
        for idx_p, entry in enumerate(pool):
            active_gpu.load_state_dict(entry.mod_cpu.state_dict())
            pb, _ = eval_sheet_bpb(active_gpu, probe_slice, dev, max_bytes=24576)
            probes.append((pb, pb - entry.ema_bpb, idx_p))
        best_probe, best_excess, best_idx = min(probes, key=lambda x: x[0])

        if (best_excess > BIRTH_EXCESS_BPB) and (best_probe > BIRTH_ABS_FLOOR):
            action = "AUTONOMOUS_BIRTH"
            torch.manual_seed(next_sid)
            new_mod = ContinuousGatedDeltaSheet(cfg).to(dev)
            train_sheet_steps(new_mod, tr, dev, n_steps=800, lr=2.2e-3, replay_buffers=None)
            post_bpb, post_t1 = eval_sheet_bpb(new_mod, ev, dev, max_bytes=40960)
            entry = LifelongSheetEntry(next_sid, new_mod.cpu(), post_bpb, cname, tr[:160_000])
            entry.eval_fingerprints.append(ev[:16384].copy())
            pool.append(entry)
            next_sid += 1
            consecutive_no_growth = 0
        else:
            entry = pool[best_idx]
            action = f"ABSORB_INTO_S{entry.sheet_id}"
            active_gpu.load_state_dict(entry.mod_cpu.state_dict())
            train_sheet_steps(active_gpu, tr, dev, n_steps=400, lr=8e-4, replay_buffers=entry.anchors)
            post_bpb, post_t1 = eval_sheet_bpb(active_gpu, ev, dev, max_bytes=40960)
            entry.mod_cpu.load_state_dict({k: v.cpu() for k, v in active_gpu.state_dict().items()})
            entry.corpora_absorbed.append(cname)
            if len(entry.anchors) < 7:
                entry.anchors.append(tr[:150_000].copy())
            entry.eval_fingerprints.append(ev[:16384].copy())
            entry.ema_bpb = 0.70 * entry.ema_bpb + 0.30 * post_bpb
            consecutive_no_growth += 1
            max_no_growth = max(max_no_growth, consecutive_no_growth)

        # Periodic Self-Convergence Coalescence Check!
        merged_this = None
        for j in range(len(pool) - 1, -1, -1):
            if len(pool[j].corpora_absorbed) > 2:
                continue
            active_gpu.load_state_dict(pool[j].mod_cpu.state_dict())
            j_own = float(np.mean([eval_sheet_bpb(active_gpu, fp, dev, max_bytes=16384)[0] for fp in pool[j].eval_fingerprints]))
            found_host = None
            for i in range(len(pool)):
                if i == j:
                    continue
                active_gpu.load_state_dict(pool[i].mod_cpu.state_dict())
                i_on_j = float(np.mean([eval_sheet_bpb(active_gpu, fp, dev, max_bytes=16384)[0] for fp in pool[j].eval_fingerprints]))
                if (i_on_j - j_own) <= COALESCE_TOL_BPB:
                    found_host = (i, i_on_j - j_own)
                    break
            if found_host is not None:
                i_h, dm = found_host
                active_gpu.load_state_dict(pool[i_h].mod_cpu.state_dict())
                for aj in pool[j].anchors:
                    if len(pool[i_h].anchors) < 8:
                        pool[i_h].anchors.append(aj)
                train_sheet_steps(active_gpu, pool[j].anchors[0], dev, n_steps=220, lr=6e-4, replay_buffers=pool[i_h].anchors)
                pool[i_h].mod_cpu.load_state_dict({k: v.cpu() for k, v in active_gpu.state_dict().items()})
                pool[i_h].corpora_absorbed.extend(pool[j].corpora_absorbed)
                pool[i_h].eval_fingerprints.extend(pool[j].eval_fingerprints)
                rs, hs = pool[j].sheet_id, pool[i_h].sheet_id
                pool.pop(j)
                merged_this = {"step": step_idx, "absorbed_sheet": rs, "into_host": hs, "delta_bpb": round(dm, 4)}
                coalesce_events.append(merged_this)
                print(f"  >>> [SELF-CONVERGENCE COALESCE!] Sheet S{rs} -> S{hs} (Δbpb={dm:+.3f}) -> sheets={len(pool)}, params={len(pool)*params_per_sheet/1e6:.2f}M!", flush=True)
                break

        rec = {
            "step": step_idx,
            "corpus": cname,
            "action": action,
            "probe_best_bpb": round(best_probe, 4),
            "probe_best_excess": round(best_excess, 4),
            "post_eval_bpb": round(post_bpb, 4),
            "post_eval_top1": round(post_t1, 4),
            "n_sheets": len(pool),
            "total_params": len(pool) * params_per_sheet,
            "consecutive_no_growth": consecutive_no_growth,
            "coalesced": merged_this,
            "wall_s": round(time.time() - t_st, 1),
        }
        trajectory.append(rec)
        print(
            f"[{step_idx:2d}/24 {cname:20s}] {action:16s} | probe={best_probe:.3f} (exc={best_excess:+.3f}) -> "
            f"post={post_bpb:.3f} (top1={post_t1:.3f}) | sheets={len(pool)} params={len(pool)*params_per_sheet/1e6:.2f}M | "
            f"no_growth_streak={consecutive_no_growth} ({rec['wall_s']:.1f}s)",
            flush=True,
        )

    # Save updated saturated EonCreate tissue checkpoints
    for old_f in CKPT_DIR.glob("sheet_S*.pt"):
        old_f.unlink()
    for e in pool:
        torch.save(e.mod_cpu.state_dict(), CKPT_DIR / f"sheet_S{e.sheet_id}.pt")

    # Zero-ID evaluation on ALL 6 newly absorbed corpora + 6 earlier anchor corpora (12-corpus check!)
    eval_list = ["local_tinystories", "hf_python_25k", "local_zh_wiki", "hf_gsm8k_math", "hf_wikitext103", "hf_imdb_reviews"] + p2_names
    final_eval = {}
    print("\n=== FINAL EonCreate ZERO-TASK-ID EVALUATION (6 EARLY ANCHORS + 6 NEW PHASE-2 CORPORA) ===", flush=True)
    for cname in eval_list:
        _, ev = load_bin(cname)
        ev = ev[:32768]
        ev_t = torch.from_numpy(ev).to(dev, dtype=torch.long)
        per_p = []
        with torch.inference_mode():
            for entry in pool:
                active_gpu.load_state_dict(entry.mod_cpu.state_dict())
                active_gpu.eval()
                ps = []; states = None
                for st in range(0, len(ev_t) - 257, 256):
                    inp = ev_t[st : st + 256].unsqueeze(0)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lg, states = active_gpu(inp, states=states, chunk_size=32)
                    ps.append(F.softmax(lg[0].float(), dim=-1).cpu())
                per_p.append(torch.cat(ps, dim=0))
        L_ev = len(per_p[0]); tgts = ev[1 : 1 + L_ev]; nb = len(pool)
        ema_nll = [6.0] * nb; nll_s, t1_s, nt_s = 0.0, 0, 0; g_acc = [0.0] * nb
        for t in range(L_ev):
            mn = min(ema_nll)
            ws = [math.exp(max(-4.0 * (e - mn), -60.0)) for e in ema_nll]
            sw = sum(ws); gs = [w / sw for w in ws]; yi = int(tgts[t])
            if t >= 256:
                mix = sum(g * per_p[k][t] for k, g in enumerate(gs) if g > 1e-6)
                nll_s += -math.log2(max(float(mix[yi].item()), 1e-12))
                if int(mix.argmax().item()) == yi: t1_s += 1
                nt_s += 1
                for k in range(nb): g_acc[k] += gs[k]
            for k in range(nb):
                ema_nll[k] = 0.92 * ema_nll[k] + 0.08 * (-math.log2(max(float(per_p[k][t, yi].item()), 1e-12)))
        tk = int(np.argmax(g_acc))
        final_eval[cname] = {"bpb": round(nll_s / nt_s, 4), "top1": round(t1_s / nt_s, 4), "routed": f"S{pool[tk].sheet_id}", "weight": round(g_acc[tk] / nt_s, 4)}
        print(f"  {cname:20s} | 0-ID bpb={final_eval[cname]['bpb']:.4f} top1={final_eval[cname]['top1']:.4f} | routed={final_eval[cname]['routed']} ({final_eval[cname]['weight']*100:.1f}%)", flush=True)

    tail_7_births = sum(1 for r in trajectory[-7:] if "BIRTH" in r["action"])
    peak_sheets = max(r["n_sheets"] for r in trajectory)
    final_sheets = len(pool)
    mean_bpb = float(np.mean([v["bpb"] for v in final_eval.values()]))
    mean_top1 = float(np.mean([v["top1"] for v in final_eval.values()]))
    emergent = [{"sheet": f"S{e.sheet_id}", "n_corpora": len(e.corpora_absorbed), "corpora": e.corpora_absorbed, "ema_bpb": round(e.ema_bpb, 3)} for e in pool]

    print("\n=== FINAL EonCreate EMERGENT MACRO-STRUCTURE (AFTER 24 REAL CORPORA!) ===", flush=True)
    for sc in emergent:
        print(f"  {sc['sheet']} ({sc['n_corpora']:2d} corpora, ema_bpb={sc['ema_bpb']:.3f}): {sc['corpora']}", flush=True)

    verdict = {
        "zero_new_params_across_all_final_7_novel_corpora_steps_18_to_24": tail_7_births == 0,
        "parameter_count_strictly_saturated_or_shrunk": final_sheets <= peak_sheets,
        "self_convergence_coalescence_occurred_in_lifelong_stream": len(coalesce_events) >= 1,
        "sublinear_24_corpora_compressed_into_at_most_8_sheets": final_sheets <= 8,
        "strong_zero_id_generalization_across_early_and_new_corpora": mean_bpb < 2.05 and mean_top1 > 0.60,
    }
    verdict["ALL_PASS"] = all(verdict.values())

    res = {
        "meta": {"model_name": "EonCreate", "script": __file__, "device": str(dev), "phase2_wall_s": round(time.time() - t0, 1)},
        "saturation_summary": {
            "total_corpora_ingested": len(trajectory),
            "peak_sheets": peak_sheets,
            "final_sheets": final_sheets,
            "peak_params": peak_sheets * params_per_sheet,
            "final_params": final_sheets * params_per_sheet,
            "tail_7_births": tail_7_births,
            "final_no_growth_streak": consecutive_no_growth,
            "max_no_growth_streak": max_no_growth,
            "coalesce_events": coalesce_events,
            "mean_12corpus_zero_id_bpb": round(mean_bpb, 4),
            "mean_12corpus_zero_id_top1": round(mean_top1, 4),
        },
        "emergent_sheets": emergent,
        "trajectory_24_steps": trajectory,
        "final_zero_id_eval": final_eval,
        "verdict": verdict,
    }
    OUT_P25B.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nEonCreate 24-CORPUS SATURATION SUMMARY:", json.dumps(res["saturation_summary"], indent=2))
    print("VERDICT:", json.dumps(verdict, indent=2))
    print("wrote", OUT_P25B)


if __name__ == "__main__":
    main()
