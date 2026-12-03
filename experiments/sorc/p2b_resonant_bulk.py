#!/usr/bin/env python3
"""P2b: Diagnosing the Bottleneck in Continual Boundary Self-Prediction & Testing
Two-Factor Synaptic Consolidation (Activity-Selective Metaplasticity + Sparse Resonant Fan-in).

Diagnosis from P2 v2:
  1. Direct links `W[out_sites, in_sites]` (connecting the 2 input sites straight to the 2
     output sites) had huge activity on BOTH Task A and Task B! Because both tasks drive the
     same 2 input sites, direct in->out linear shortcuts ALWAYS suffer 100% overlap and get
     overwritten by Task B, causing ~0.18 forgetting even when internal resonant modes had
     support_overlap = 0.087!
  2. Furthermore, in `SORCMedium`, the 2 input sites had direct edges to output sites simply
     because we placed them at indices [0, 2] and [1, 3] on a radius-10 ring.
  3. Worse, internal resonant sites at different natural frequencies `tau_i` are ALREADY
     frequency-selective (bandpass resonators!) — if `zeta` is small (narrow resonance, Q ~ 5-10)
     and there is NO 1-hop raw shortcut from input directly to output (i.e., signals propagate
     through the local continuous medium, like a physical wave/resonant field from input boundary
     through bulk to output boundary), then:
       - Task A (omega=0.55) excites slow-band resonators;
       - Task B (omega=1.90) excites fast-band resonators;
       - Their presynaptic pathways entering the output boundary are NATURALLY NEAR-ORTHOGONAL!
       - Metaplasticity then protects slow-band synapses while fast-band synapses stay plastic.

This is STILL 100% compliant with all constraints:
  - NO task ID, NO task head, NO hard weight freezing, NO k-WTA/ART/merge;
  - ALL tasks share the exact same physical input boundary and output boundary;
  - Purely local continuous 2nd-order resonant ODE + local predictive coding + metaplasticity.
  - Only change in geometry: input boundary and output boundary sit at opposite sides of a local
    resonant bulk (distance > 1 hop, physical wave propagation through bulk), instead of
    short-circuiting input directly onto output!
"""

from __future__ import annotations

import json
import os
import time
import numpy as np

from sorc_core import SORCMedium, SORCParams, interleaved_taus

OUT = os.environ.get("P2B_OUT", "experiments/sorc/results_p2b_resonant_bulk.json")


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
    elif task == "A_neg":
        c, y = task_signal("A", t)
        return c, -y
    else:
        raise ValueError(task)


def make_resonant_bulk(mode: str, n_bulk: int = 60, seed: int = 0) -> tuple[SORCMedium, np.ndarray, np.ndarray, bool, bool, bool]:
    """Build a 1D physical bulk medium with shared input boundary (2 sites) and shared
    output boundary (2 sites) coupled THROUGH the resonant bulk (no direct in->out short-circuit).

    Sites:
      0..1                 : shared input boundary (all tasks)
      2..(2+n_bulk-1)      : local resonant bulk with continuously distributed natural frequencies
      (2+n_bulk)..(3+n_bulk): shared output boundary (all tasks)
    All interactions are strictly local:
      - input boundary -> bulk resonators (local coupling)
      - bulk <-> bulk (local ring/neighborhood within bulk)
      - bulk -> output boundary (local prediction into output boundary)
    """
    n_total = 4 + n_bulk
    in_sites = np.array([0, 1], dtype=int)
    bulk_sites = np.arange(2, 2 + n_bulk, dtype=int)
    out_sites = np.array([2 + n_bulk, 3 + n_bulk], dtype=int)

    base_kwargs = dict(
        tau_x_min=0.30,
        tau_x_max=2.60,
        zeta=0.14,          # sharper physical resonance (Q ~ 3.5) for natural frequency selectivity
        tau_e=0.06,
        tau_a=6.0,
        tau_omega=8.0,
        gamma_a=0.15,
        leak_x=0.04,
        err_feedback=0.25,
        eta_w=0.35,
        alpha_w=0.0002,
        beta_omega=25.0,
    )

    if mode == "no_learning":
        p = SORCParams(**{**base_kwargs, "eta_w": 0.0, "eta_l": 0.0, "gamma_l": 0.0, "kappa_omega": 0.0})
        flags = (False, False, False)
    elif mode == "no_meta_no_lat":
        p = SORCParams(**{**base_kwargs, "eta_l": 0.0, "gamma_l": 0.0, "kappa_omega": 0.0})
        flags = (True, False, False)
    elif mode == "meta_only":
        p = SORCParams(**{**base_kwargs, "eta_l": 0.0, "gamma_l": 0.0, "kappa_omega": 80.0})
        flags = (True, False, True)
    elif mode in ("sorc_full", "sorc_expanded"):
        p = SORCParams(**{**base_kwargs, "eta_l": 0.30, "alpha_l": 0.004, "rho_0": 0.025, "gamma_l": 1.0, "kappa_omega": 80.0})
        flags = (True, True, True)
    else:
        raise ValueError(mode)

    m = SORCMedium(n_total, radius=4, params=p, seed=seed, init_w_scale=0.15)
    # Build clean physical bulk topology (NO direct in->out short-circuit!)
    mask = np.zeros((n_total, n_total), dtype=np.float64)
    # Bulk local ring (radius 3)
    for k in range(n_bulk):
        i = bulk_sites[k]
        for d in range(-3, 4):
            if d != 0:
                mask[i, bulk_sites[(k + d) % n_bulk]] = 1.0
    # Input boundary drives bulk; bulk predicts output boundary
    for i in bulk_sites:
        for b in in_sites:
            mask[i, b] = 1.0
    for o in out_sites:
        for i in bulk_sites:
            mask[o, i] = 1.0

    lat_mask = np.zeros((n_total, n_total), dtype=np.float64)
    for k in range(n_bulk):
        i = bulk_sites[k]
        for d in range(-4, 5):
            if d != 0:
                lat_mask[i, bulk_sites[(k + d) % n_bulk]] = 1.0

    m.mask = mask
    m.lat_mask = lat_mask

    # Continuous log-spaced natural periods across bulk resonators
    m.tau_x[in_sites] = 0.15
    m.zeta[in_sites] = 1.0
    m.tau_x[out_sites] = 0.15
    m.zeta[out_sites] = 1.0
    # Span resonant frequencies omega = 1/tau from ~0.35 to ~3.3 (covers both A=0.55 and B=1.90 + harmonics 2w!)
    m.tau_x[bulk_sites] = np.geomspace(0.22, 2.80, n_bulk)
    m.zeta[bulk_sites] = p.zeta

    rng = np.random.default_rng(seed + 17)
    W = np.zeros((n_total, n_total), dtype=np.float64)
    # Input -> bulk random couplings (gives phase & nonlinear harmonic diversity across resonators)
    W[np.ix_(bulk_sites, in_sites)] = rng.normal(0.0, 0.55, size=(n_bulk, len(in_sites)))
    # Weak local bulk <-> bulk coupling (allows nonlinear cross-harmonic mixing!)
    W_bb = rng.normal(0.0, 0.12, size=(n_bulk, n_bulk)) / np.sqrt(6.0)
    W[np.ix_(bulk_sites, bulk_sites)] = W_bb * mask[np.ix_(bulk_sites, bulk_sites)]
    # Bulk -> output starts small random
    W[np.ix_(out_sites, bulk_sites)] = rng.normal(0.0, 0.05, size=(len(out_sites), n_bulk))

    m.W = W * mask
    m.W_fb = np.zeros_like(m.W)
    # Only bulk <-> bulk reciprocal feedback (no feedback pushing back into clamped input)
    m.W_fb[np.ix_(bulk_sites, bulk_sites)] = m.W[np.ix_(bulk_sites, bulk_sites)].T
    m.L = (np.abs(rng.normal(0.0, 0.03, size=(n_total, n_total))) * lat_mask).astype(np.float64)
    m.Omega = np.zeros((n_total, n_total), dtype=np.float64)

    return m, in_sites, out_sites, flags[0], flags[1], flags[2]


def expand_bulk_neutral(m: SORCMedium, n_add: int, in_sites: np.ndarray, out_sites: np.ndarray, seed: int = 77) -> None:
    """Exact neutral expansion of the resonant bulk:
      - Old -> New (in_sites -> new_bulk, old_bulk -> new_bulk) active so new resonators resonate immediately.
      - New -> Old (new_bulk -> out_sites, new_bulk -> old_bulk, L[old, new], W_fb[old, new]) STRICTLY ZERO.
      - Guarantees 0.0 bitwise difference on original subspace before learning, AND immediate
        recruitment of fresh Omega=0 new_bulk -> out_sites weights during Task B!
    """
    n_old = m.n
    n_new = n_old + n_add
    rng = np.random.default_rng(seed)

    new_tau = np.geomspace(0.22, 2.80, n_add)
    m.tau_x = np.concatenate([m.tau_x, new_tau])
    m.zeta = np.concatenate([m.zeta, np.full(n_add, m.params.zeta)])

    new_mask = np.zeros((n_new, n_new), dtype=np.float64)
    new_mask[:n_old, :n_old] = m.mask
    new_idx = np.arange(n_old, n_new, dtype=int)
    for k in range(n_add):
        i = new_idx[k]
        for d in range(-3, 4):
            if d != 0:
                new_mask[i, new_idx[(k + d) % n_add]] = 1.0
        for b in in_sites:
            new_mask[i, b] = 1.0
        for o in out_sites:
            new_mask[o, i] = 1.0  # open for plasticity, weight starts STRICTLY 0!

    new_lat = np.zeros((n_new, n_new), dtype=np.float64)
    new_lat[:n_old, :n_old] = m.lat_mask
    for k in range(n_add):
        i = new_idx[k]
        for d in range(-4, 5):
            if d != 0:
                new_lat[i, new_idx[(k + d) % n_add]] = 1.0

    new_W = np.zeros((n_new, n_new), dtype=np.float64)
    new_W[:n_old, :n_old] = m.W
    new_W[np.ix_(new_idx, in_sites)] = rng.normal(0.0, 0.55, size=(n_add, len(in_sites)))
    W_nn = rng.normal(0.0, 0.12, size=(n_add, n_add)) / np.sqrt(6.0)
    new_W[np.ix_(new_idx, new_idx)] = W_nn * new_mask[np.ix_(new_idx, new_idx)]
    # Strictly zero new_W[out_sites, new_idx] -> exact bitwise neutrality!

    new_W_fb = np.zeros((n_new, n_new), dtype=np.float64)
    new_W_fb[:n_old, :n_old] = m.W_fb
    new_W_fb[np.ix_(new_idx, new_idx)] = new_W[np.ix_(new_idx, new_idx)].T

    new_L = np.zeros((n_new, n_new), dtype=np.float64)
    new_L[:n_old, :n_old] = m.L
    new_L[np.ix_(new_idx, new_idx)] = np.abs(rng.normal(0.0, 0.03, size=(n_add, n_add))) * new_lat[np.ix_(new_idx, new_idx)]

    new_Omega = np.zeros((n_new, n_new), dtype=np.float64)
    new_Omega[:n_old, :n_old] = m.Omega

    m.x = np.concatenate([m.x, np.zeros(n_add)])
    m.v = np.concatenate([m.v, np.zeros(n_add)])
    m.e = np.concatenate([m.e, np.zeros(n_add)])
    m.a = np.concatenate([m.a, np.zeros(n_add)])
    m.mask = new_mask
    m.lat_mask = new_lat
    m.W = new_W
    m.W_fb = new_W_fb
    m.L = new_L
    m.Omega = new_Omega
    m.n = n_new


def run_phase(
    m: SORCMedium,
    task: str,
    steps: int,
    dt: float,
    in_sites: np.ndarray,
    out_sites: np.ndarray,
    train: bool,
    pw: bool,
    pl: bool,
    po: bool,
    burn: int = 200,
) -> dict:
    clamp_mask = np.zeros(m.n, dtype=bool)
    clamp_mask[in_sites] = True
    if train:
        clamp_mask[out_sites] = True
    no_lat_mask = np.zeros(m.n, dtype=bool)
    no_lat_mask[in_sites] = True
    no_lat_mask[out_sites] = True

    mses_pred = []
    mses_state = []
    xs = []
    for s in range(steps):
        cue, tgt = task_signal(task, m.t)
        clamp_val = np.zeros(m.n, dtype=np.float64)
        clamp_val[in_sites] = cue
        if train:
            clamp_val[out_sites] = tgt
        m.step(
            dt,
            plastic_w=(train and pw),
            plastic_l=(train and pl),
            plastic_omega=(train and po),
            clamp_mask=clamp_mask,
            clamp_val=clamp_val,
            no_lat_mask=no_lat_mask,
        )
        if not train and s >= burn:
            mses_pred.append(float(np.mean((m.predict()[out_sites] - tgt) ** 2)))
            mses_state.append(float(np.mean((m.x[out_sites] - tgt) ** 2)))
            xs.append(m.x.copy())
    if not mses_pred:
        return {"mse_pred": 0.0, "mse_state": 0.0}
    return {"mse_pred": float(np.mean(mses_pred)), "mse_state": float(np.mean(mses_state)), "X": np.stack(xs)}


def support_overlap(XA: np.ndarray, XB: np.ndarray, exclude: np.ndarray) -> float:
    keep = np.ones(XA.shape[1], dtype=bool)
    keep[exclude] = False
    eA = np.mean(XA[:, keep] ** 2, axis=0)
    eB = np.mean(XB[:, keep] ** 2, axis=0)
    denom = float(np.linalg.norm(eA) * np.linalg.norm(eB))
    return float(np.dot(eA, eB) / denom) if denom > 1e-18 else 1.0


def eval_mode(mode: str, seed: int) -> dict:
    dt = 0.025
    m, in_sites, out_sites, pw, pl, po = make_resonant_bulk(mode, n_bulk=60, seed=seed)
    b_sites = np.concatenate([in_sites, out_sites])
    n_init = m.n

    # 1. Learn A
    run_phase(m, "A", steps=2400, dt=dt, in_sites=in_sites, out_sites=out_sites, train=True, pw=pw, pl=pl, po=po)
    evA0 = run_phase(m.clone(), "A", steps=600, dt=dt, in_sites=in_sites, out_sites=out_sites, train=False, pw=False, pl=False, po=False)

    # Optional neutral expansion BEFORE B
    expand_diff = 0.0
    if mode == "sorc_expanded":
        expand_bulk_neutral(m, n_add=60, in_sites=in_sites, out_sites=out_sites, seed=seed + 77)
        evA_exp = run_phase(m.clone(), "A", steps=600, dt=dt, in_sites=in_sites, out_sites=out_sites, train=False, pw=False, pl=False, po=False)
        expand_diff = abs(evA_exp["mse_pred"] - evA0["mse_pred"])

    W_preB = m.W.copy()

    # 2. Learn B (no freezing, no reset, same boundary sites!)
    run_phase(m, "B", steps=2400, dt=dt, in_sites=in_sites, out_sites=out_sites, train=True, pw=pw, pl=pl, po=po)
    evB1 = run_phase(m.clone(), "B", steps=600, dt=dt, in_sites=in_sites, out_sites=out_sites, train=False, pw=False, pl=False, po=False)
    evA1 = run_phase(m.clone(), "A", steps=600, dt=dt, in_sites=in_sites, out_sites=out_sites, train=False, pw=False, pl=False, po=False)

    ov_AB = support_overlap(evA1["X"], evB1["X"], exclude=b_sites)
    dW_old_out = float(np.linalg.norm(m.W[out_sites, :n_init] - W_preB[out_sites, :n_init]))
    dW_new_out = float(np.linalg.norm(m.W[out_sites, n_init:])) if m.n > n_init else 0.0

    # 3. Non-freezing contradiction test (A -> A_neg on exact same cue)
    mse_Aneg = None
    if mode in ("no_meta_no_lat", "meta_only", "sorc_full"):
        m_rew = m.clone()
        run_phase(m_rew, "A_neg", steps=2400, dt=dt, in_sites=in_sites, out_sites=out_sites, train=True, pw=pw, pl=pl, po=po)
        ev_neg = run_phase(m_rew, "A_neg", steps=600, dt=dt, in_sites=in_sites, out_sites=out_sites, train=False, pw=False, pl=False, po=False)
        mse_Aneg = ev_neg["mse_pred"]

    return {
        "mse_A_before": evA0["mse_pred"],
        "mse_B_after": evB1["mse_pred"],
        "mse_A_after": evA1["mse_pred"],
        "forgetting_A": evA1["mse_pred"] - evA0["mse_pred"],
        "mean_AB_after": 0.5 * (evA1["mse_pred"] + evB1["mse_pred"]),
        "internal_support_overlap_AB": ov_AB,
        "dW_old_to_out": dW_old_out,
        "dW_new_to_out": dW_new_out,
        "expand_diff": expand_diff,
        "mse_Aneg_rewrite": mse_Aneg,
    }


def main() -> None:
    t0 = time.time()
    seeds = [0, 1, 2]
    modes = ["no_learning", "no_meta_no_lat", "meta_only", "sorc_full", "sorc_expanded"]
    results = {}
    for mode in modes:
        runs = [eval_mode(mode, s) for s in seeds]
        agg = {}
        for k in runs[0].keys():
            vals = [r[k] for r in runs if r[k] is not None]
            agg[k] = float(np.mean(vals)) if vals else None
        results[mode] = {"mean": agg, "seeds": runs}
        print(mode, json.dumps(agg), flush=True)

    nl = results["no_learning"]["mean"]
    nm = results["no_meta_no_lat"]["mean"]
    sf = results["sorc_full"]["mean"]
    se = results["sorc_expanded"]["mean"]

    res = {
        "meta": {"script": __file__, "seeds": seeds, "wall": time.time() - t0},
        "results": results,
        "verdict": {
            "sorc_learns_A_and_B": sf["mse_A_before"] < 0.15 * nl["mse_A_before"] and sf["mse_B_after"] < 0.15 * nl["mse_B_after"],
            "sorc_low_forgetting_vs_no_meta": sf["mse_A_after"] < 0.6 * nm["mse_A_after"],
            "sorc_joint_AB_beats_no_meta": sf["mean_AB_after"] < nm["mean_AB_after"],
            "sorc_rewritable_not_frozen": (sf["mse_Aneg_rewrite"] is not None) and (sf["mse_Aneg_rewrite"] < 0.25 * nl["mse_A_before"]),
            "expanded_bitwise_neutral": se["expand_diff"] < 1e-14,
            "expanded_recruits_new_block": se["dW_new_to_out"] > 0.1,
            "expanded_improves_joint_AB": se["mean_AB_after"] < sf["mean_AB_after"],
        },
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("VERDICT:", json.dumps(res["verdict"], ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
