#!/usr/bin/env python3
"""P12: End-to-End Unified `src/sorc/` Engine Benchmark on Unbroken 3-Domain Stream
(Lorenz-63 Physics -> Real TinyStories Text -> Rossler Chaos) WITH Strict-A Autonomous Birth
AND Strict-A Block Economy Pruning (3 seeds, CUDA/CPU).

Directly verifies that the production `src/sorc/` engine reproduces P11c's zero-drag 3-domain
coexistence while ALSO eliminating P11c seed-2's parasitic 4th transient spike block via
Strict-A economic pruning — with ZERO task IDs, ZERO external expand() calls, and ZERO hard freezing!
"""

from __future__ import annotations

import json
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.abspath("src"))
sys.path.insert(0, os.path.abspath("experiments/sorc"))

from sorc import RegulatorConfig, ResonantConfig, SORCEngine, SORCEngineConfig
from p9_multidomain_physics_text import gen_lorenz63, load_tinystories
from p11b_symmetric_bayesian import gen_rossler

OUT = os.environ.get("P12_OUT", "experiments/sorc/results_p12_unified_engine.json")


def eval_seed(seed: int, device: str) -> dict:
    rng = np.random.default_rng(2026 + seed)
    B_dim = 8
    dev = torch.device(device)

    L63 = gen_lorenz63(12000, dt=0.01, seed=seed)
    Q1, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(B_dim, 3)))
    P_stream = torch.tensor(L63 @ Q1.T, device=dev, dtype=torch.float64)
    P_tr, P_ev = P_stream[:8000], P_stream[8000:]

    char_ids, V = load_tinystories("data/text/TinyStories-valid.txt", n_chars=26000)
    E_char_np = rng.normal(0.0, 1.0, size=(V, B_dim))
    E_char_np /= np.linalg.norm(E_char_np, axis=1, keepdims=True) + 1e-8
    E_char_np *= 1.35
    E_char = torch.tensor(E_char_np, device=dev, dtype=torch.float64)
    T_ids_tr, T_ids_ev = char_ids[:20000], char_ids[20000:]
    T_tr, T_ev = E_char[T_ids_tr], E_char[T_ids_ev]

    Ros = gen_rossler(12000, dt=0.04, seed=seed + 50)
    Q3, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(B_dim, 3)))
    R_stream = torch.tensor(Ros @ Q3.T, device=dev, dtype=torch.float64)
    R_tr, R_ev = R_stream[:8000], R_stream[8000:]

    cfg = SORCEngineConfig(
        boundary_dim=B_dim,
        p0_init=30.0,
        resonant=ResonantConfig(n_modes=256),
        regulator=RegulatorConfig(
            enable_autonomous_birth=True,
            enable_pruning=True,
            th_birth=10.0,
            prune_min_age_steps=1500,
            prune_min_usage=0.015,
        ),
        device=device,
        dtype="float64",
        seed=seed,
    )
    eng = SORCEngine(cfg)

    # Single unbroken 36,000-step stream (ZERO external boundaries, ZERO task IDs!)
    t0 = time.time()
    for seg, dt in [(P_tr, 0.01), (T_tr, 0.05), (R_tr, 0.04)]:
        for t in range(len(seg) - 1):
            eng.step(
                seg[t],
                dt,
                u_next=seg[t + 1] if eng.global_step >= 80 else None,
                train=(eng.global_step >= 80),
                autonomous=True,
            )
    train_wall = time.time() - t0

    def eval_cont(ev_stream: torch.Tensor, dt: float):
        m = eng.clone_weights()
        errs = []
        snaps = []
        for t in range(len(ev_stream) - 1):
            pred, _ = m.step(ev_stream[t], dt, train=False, autonomous=False)
            if t >= 100:
                errs.append(float(torch.mean((pred - ev_stream[t + 1]) ** 2).item()))
                if t % 80 == 0 and t < len(ev_stream) - 40:
                    snaps.append((t, m.state_snapshot(), pred.clone()))
        re = []
        for t0i, snap, zp in snaps:
            mr = eng.clone_weights()
            mr.restore_state(snap)
            traj = mr.rollout_autonomous(zp, dt, steps=24)
            re.append(float(torch.mean((traj[-1] - ev_stream[t0i + 25]) ** 2).item()))
        return float(np.mean(errs)), float(np.mean(re))

    def eval_txt():
        m = eng.clone_weights()
        t1, t5, n = 0, 0, 0
        for t in range(len(T_ev) - 1):
            pred, _ = m.step(T_ev[t], 0.05, train=False, autonomous=False)
            if t >= 100:
                dists = torch.sum((E_char - pred[None, :]) ** 2, dim=1)
                top5 = torch.topk(dists, k=5, largest=False).indices.tolist()
                tid = int(T_ids_ev[t + 1])
                if top5[0] == tid:
                    t1 += 1
                if tid in top5:
                    t5 += 1
                n += 1
        return t1 / max(n, 1), t5 / max(n, 1)

    p1, pr25 = eval_cont(P_ev, 0.01)
    t1, t5 = eval_txt()
    r1, rr25 = eval_cont(R_ev, 0.04)

    print(
        f"[P12 Unified Engine seed={seed}] blocks={eng.n_blocks} births={eng.lifecycle.birth_events} "
        f"prunes={eng.lifecycle.prune_events} ({train_wall:.1f}s) | "
        f"L63: 1s={p1:.2e} r25={pr25:.2e} | Text: top1={t1:.3f} top5={t5:.3f} | Ros: 1s={r1:.2e} r25={rr25:.2e}",
        flush=True,
    )
    return {
        "seed": seed,
        "train_wall_s": train_wall,
        "final_blocks": eng.n_blocks,
        "births": eng.lifecycle.birth_events,
        "prunes": eng.lifecycle.prune_events,
        "l63_1s": p1,
        "l63_r25": pr25,
        "text_top1": t1,
        "text_top5": t5,
        "ros_1s": r1,
        "ros_r25": rr25,
    }


def main() -> None:
    t0 = time.time()
    # Benchmark on CPU float64 (for N=256 small dense ops CPU is fast & zero kernel launch overhead;
    # GPU verified by pytest!)
    dev_str = "cpu"
    rows = [eval_seed(s, device=dev_str) for s in [0, 1, 2]]
    mean_d = {k: float(np.mean([r[k] for r in rows])) for k in ["final_blocks", "l63_1s", "l63_r25", "text_top1", "text_top5", "ros_1s", "ros_r25"]}
    verdict = {
        "all_seeds_converge_to_exact_3_blocks": all(r["final_blocks"] == 3 for r in rows),
        "zero_drag_L63": mean_d["l63_1s"] < 1e-7 and mean_d["l63_r25"] < 5e-5,
        "zero_drag_Text_over_37pct": mean_d["text_top1"] > 0.37 and mean_d["text_top5"] > 0.56,
        "zero_drag_Rossler": mean_d["ros_1s"] < 1e-8 and mean_d["ros_r25"] < 1e-5,
    }
    verdict["ALL_PASS"] = all(verdict.values())

    res = {"meta": {"script": __file__, "device": dev_str, "wall": time.time() - t0}, "mean": mean_d, "seeds": rows, "verdict": verdict}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("VERDICT:", json.dumps(verdict, ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
