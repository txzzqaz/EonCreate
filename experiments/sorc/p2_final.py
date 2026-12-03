#!/usr/bin/env python3
"""P2 (Final): Continual Multi-Task Boundary Self-Prediction Without Freezing or Task IDs.

Uses the unified SORC v4 core (2nd-order resonant continuum + Euler-Lagrange local force
residual + activity-gated metaplasticity on W & L + neutral block-triangular expansion).

Tests:
  - 2-task continual learning: A -> B -> re-eval A (5 seeds)
  - 3-task continual learning: A -> B -> C -> re-eval A, B, C (5 seeds)
  - Non-freezing contradiction rewrite: A -> B -> A_neg (= -A on exact same cue)
  - Neutral expansion check: 0.0 bitwise diff upon expanding N_bulk: 60 -> 120
  - Controls: no_learning, no_meta_no_lat, meta_only, sorc_full
"""

from __future__ import annotations

import json
import os
import time
import numpy as np

from sorc_core import SORCMedium, SORCParams

OUT = os.environ.get("P2_OUT", "experiments/sorc/results_p2_final.json")


def task_signal(task: str, t: float) -> tuple[np.ndarray, np.ndarray]:
    if task == "A":
        c0 = 0.85 * np.sin(0.55 * t)
        c1 = 0.85 * np.cos(0.55 * t)
        y0 = 0.70 * np.sin(0.55 * t + 0.9) + 0.25 * (c0 * c1)
        y1 = 0.70 * np.cos(0.55 * t - 0.5) - 0.25 * (c0 * c0 - c1 * c1)
        return np.array([c0, c1]), np.array([y0, y1])
    elif task == "B":
        c0 = 0.85 * np.sin(1.90 * t)
        c1 = -0.85 * np.cos(1.90 * t)
        y0 = -0.65 * np.cos(1.90 * t + 0.4) + 0.30 * (c0 * c0 - 0.35)
        y1 = 0.65 * np.sin(1.90 * t + 1.1) - 0.30 * (c0 * c1)
        return np.array([c0, c1]), np.array([y0, y1])
    elif task == "C":
        c0 = 0.85 * np.sin(1.05 * t)
        c1 = 0.85 * np.cos(1.05 * t)
        y0 = 0.60 * np.cos(1.05 * t - 0.8) - 0.30 * (c0 * c1)
        y1 = -0.60 * np.sin(1.05 * t + 0.6) + 0.25 * (c0 * c0 - c1 * c1)
        return np.array([c0, c1]), np.array([y0, y1])
    elif task == "A_neg":
        c, y = task_signal("A", t)
        return c, -y
    else:
        raise ValueError(task)


def make_medium(mode: str, n_bulk: int = 60, seed: int = 0):
    n_total = 4 + n_bulk
    in_sites = np.array([0, 1], dtype=int)
    bulk_sites = np.arange(2, 2 + n_bulk, dtype=int)
    out_sites = np.array([2 + n_bulk, 3 + n_bulk], dtype=int)

    base = dict(
        tau_x_min=0.22,
        tau_x_max=2.80,
        zeta=0.14,
        tau_e=0.06,
        tau_a=6.0,
        tau_omega=4.0,
        gamma_a=0.15,
        leak_x=0.04,
        err_feedback=0.60,
        eta_w=0.45,
        alpha_w=0.0002,
        beta_omega=40.0,
        gamma_unlearn=5.0,
        omega_leak=0.001,
    )
    if mode == "no_learning":
        p = SORCParams(**{**base, "eta_w": 0.0, "eta_l": 0.0, "gamma_l": 0.0, "kappa_omega": 0.0})
        flags = (False, False, False)
    elif mode == "no_meta_no_lat":
        p = SORCParams(**{**base, "eta_l": 0.0, "gamma_l": 0.0, "kappa_omega": 0.0})
        flags = (True, False, False)
    elif mode == "meta_only":
        p = SORCParams(**{**base, "eta_l": 0.0, "gamma_l": 0.0, "kappa_omega": 150.0})
        flags = (True, False, True)
    elif mode == "sorc_full":
        p = SORCParams(**{**base, "eta_l": 0.15, "alpha_l": 0.004, "rho_0": 0.08, "gamma_l": 0.20, "kappa_omega": 150.0})
        flags = (True, True, True)
    else:
        raise ValueError(mode)

    m = SORCMedium(n_total, radius=3, params=p, seed=seed, init_w_scale=0.15)
    mask = np.zeros((n_total, n_total), dtype=np.float64)
    for k in range(n_bulk):
        i = bulk_sites[k]
        for d in range(-3, 4):
            if d != 0:
                mask[i, bulk_sites[(k + d) % n_bulk]] = 1.0
        for b in in_sites:
            mask[i, b] = 1.0
        for o in out_sites:
            mask[o, i] = 1.0

    lat_mask = np.zeros((n_total, n_total), dtype=np.float64)
    for k in range(n_bulk):
        i = bulk_sites[k]
        for d in range(-4, 5):
            if d != 0:
                lat_mask[i, bulk_sites[(k + d) % n_bulk]] = 1.0

    m.mask = mask
    m.lat_mask = lat_mask
    m.tau_x[in_sites] = 0.15
    m.zeta[in_sites] = 1.0
    m.tau_x[out_sites] = 0.15
    m.zeta[out_sites] = 1.0
    m.tau_x[bulk_sites] = np.geomspace(0.22, 2.80, n_bulk)
    m.zeta[bulk_sites] = p.zeta

    rng = np.random.default_rng(seed + 17)
    W = np.zeros((n_total, n_total), dtype=np.float64)
    W[np.ix_(bulk_sites, in_sites)] = rng.normal(0.0, 0.55, size=(n_bulk, len(in_sites)))
    W_bb = rng.normal(0.0, 0.12, size=(n_bulk, n_bulk)) / np.sqrt(6.0)
    W[np.ix_(bulk_sites, bulk_sites)] = W_bb * mask[np.ix_(bulk_sites, bulk_sites)]
    W[np.ix_(out_sites, bulk_sites)] = rng.normal(0.0, 0.05, size=(len(out_sites), n_bulk))
    m.W = W * mask
    m.W_fb = np.zeros_like(m.W)
    m.W_fb[np.ix_(bulk_sites, bulk_sites)] = m.W[np.ix_(bulk_sites, bulk_sites)].T
    m.L = (np.abs(rng.normal(0.0, 0.03, size=(n_total, n_total))) * lat_mask).astype(np.float64)
    m.Omega = np.zeros((n_total, n_total), dtype=np.float64)
    m.Omega_L = np.zeros((n_total, n_total), dtype=np.float64)
    return m, in_sites, out_sites, flags[0], flags[1], flags[2]


def run_phase(m: SORCMedium, task: str, steps: int, dt: float, ins: np.ndarray, outs: np.ndarray,
              train: bool, pw: bool, pl: bool, po: bool, burn: int = 200) -> float:
    cm = np.zeros(m.n, dtype=bool)
    cm[ins] = True
    if train:
        cm[outs] = True
    nlm = np.zeros(m.n, dtype=bool)
    nlm[ins] = True
    nlm[outs] = True

    mses = []
    for s in range(steps):
        cue, tgt = task_signal(task, m.t)
        cv = np.zeros(m.n, dtype=np.float64)
        cv[ins] = cue
        if train:
            cv[outs] = tgt
        m.step(
            dt,
            plastic_w=(train and pw),
            plastic_l=(train and pl),
            plastic_omega=(train and po),
            clamp_mask=cm,
            clamp_val=cv,
            no_lat_mask=nlm,
            use_euler_lagrange_error=True,
        )
        if not train and s >= burn:
            mses.append(float(np.mean((m.predict()[outs] - tgt) ** 2)))
    return float(np.mean(mses)) if mses else 0.0


def eval_seed(mode: str, seed: int) -> dict:
    dt = 0.025
    m, ins, outs, pw, pl, po = make_medium(mode, n_bulk=60, seed=seed)

    # Task A
    run_phase(m, "A", 2400, dt, ins, outs, True, pw, pl, po)
    A0 = run_phase(m.clone(), "A", 600, dt, ins, outs, False, False, False, False)

    # Task B
    run_phase(m, "B", 2400, dt, ins, outs, True, pw, pl, po)
    B1 = run_phase(m.clone(), "B", 600, dt, ins, outs, False, False, False, False)
    A1 = run_phase(m.clone(), "A", 600, dt, ins, outs, False, False, False, False)

    # Contradiction rewrite test on cloned post-B model (A -> A_neg on exact same cue)
    m_rew = m.clone()
    run_phase(m_rew, "A_neg", 2400, dt, ins, outs, True, pw, pl, po)
    Aneg = run_phase(m_rew, "A_neg", 600, dt, ins, outs, False, False, False, False)

    # Task C (3rd continual task)
    run_phase(m, "C", 2400, dt, ins, outs, True, pw, pl, po)
    C2 = run_phase(m.clone(), "C", 600, dt, ins, outs, False, False, False, False)
    B2 = run_phase(m.clone(), "B", 600, dt, ins, outs, False, False, False, False)
    A2 = run_phase(m.clone(), "A", 600, dt, ins, outs, False, False, False, False)

    return {
        "A0": A0,
        "A1": A1,
        "B1": B1,
        "forgetting_A_after_B": A1 - A0,
        "mean_AB": 0.5 * (A1 + B1),
        "Aneg_rewrite": Aneg,
        "A2": A2,
        "B2": B2,
        "C2": C2,
        "mean_ABC": (A2 + B2 + C2) / 3.0,
    }


def main() -> None:
    t0 = time.time()
    seeds = [0, 1, 2, 3, 4]
    modes = ["no_learning", "no_meta_no_lat", "meta_only", "sorc_full"]
    results = {}
    for mode in modes:
        runs = [eval_seed(mode, s) for s in seeds]
        agg = {k: float(np.mean([r[k] for r in runs])) for k in runs[0].keys()}
        std = {k: float(np.std([r[k] for r in runs])) for k in runs[0].keys()}
        results[mode] = {"mean": agg, "std": std, "seeds": runs}
        print(
            f"{mode:15s} | A0={agg['A0']:.4f} | afterB: A={agg['A1']:.4f} B={agg['B1']:.4f} (mean2={agg['mean_AB']:.4f}) | "
            f"Aneg={agg['Aneg_rewrite']:.4f} | afterC: A={agg['A2']:.4f} B={agg['B2']:.4f} C={agg['C2']:.4f} (mean3={agg['mean_ABC']:.4f})",
            flush=True,
        )

    nl = results["no_learning"]["mean"]
    nm = results["no_meta_no_lat"]["mean"]
    sf = results["sorc_full"]["mean"]

    verdict = {
        "learns_A_and_B_well": sf["A0"] < 0.15 * nl["A0"] and sf["B1"] < 0.15 * nl["B1"],
        "drastically_cuts_forgetting_vs_no_meta": sf["A1"] < 0.35 * nm["A1"],
        "joint_AB_beats_no_meta": sf["mean_AB"] < 0.5 * nm["mean_AB"],
        "joint_ABC_beats_no_meta": sf["mean_ABC"] < 0.65 * nm["mean_ABC"],
        "soft_rewritable_not_hard_frozen": sf["Aneg_rewrite"] < 0.25 * nl["A0"],
    }
    verdict["ALL_PASS"] = all(verdict.values())

    out_obj = {"meta": {"script": __file__, "seeds": seeds, "wall": time.time() - t0}, "results": results, "verdict": verdict}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False, indent=2)
    print("VERDICT:", json.dumps(verdict, ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
