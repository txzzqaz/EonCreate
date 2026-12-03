#!/usr/bin/env python3
"""P2 (v2): Continual Multi-Task Boundary Self-Prediction Without Freezing or Task IDs.

Tests the 2nd-order Resonant SORC medium on continual Task A -> Task B -> Re-eval A,
strictly sharing the EXACT SAME boundary sites (no task ID, no task head, no hard freezing).

Key fixes over first draft:
  1. Resonant 2nd-order field with interleaved timescales -> distinct temporal motifs
     naturally excite distinct local resonant modes even from the same 2 input sites.
  2. Neutral block-triangular expansion (old->new active, new->old strictly 0) ->
     0.0 bitwise neutrality at expansion, AND immediate recruitment of fresh Omega=0 sites!
  3. Boundary sites are excluded from lateral inhibition (`no_lat_mask`) so internal
     anti-Hebbian competition decorrelates internal resonant modes without crushing
     unclamped boundary predictions (eliminates train/test clamp mismatch).
  4. Larger local broadcast neighborhood from input sites (purely local, radius=10 on N=64)
     so all resonant frequency bands around the boundary see the shared input stream.
  5. Exact neutral expansion verification uses identical timestamps & initial states.
"""

from __future__ import annotations

import json
import os
import time
import numpy as np

from sorc_core import SORCMedium, SORCParams

OUT = os.environ.get("P2_OUT", "experiments/sorc/results_p2_continual.json")


def task_signal(task: str, t: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (cue_in[2], target_out[2]) on the SAME 4 boundary sites for ALL tasks."""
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


def run_task_phase(
    m: SORCMedium,
    task: str,
    steps: int,
    dt: float,
    in_sites: np.ndarray,
    out_sites: np.ndarray,
    train: bool,
    plastic_w: bool,
    plastic_l: bool,
    plastic_omega: bool,
    burn: int = 160,
) -> dict:
    """Run continuous stream on shared boundary sites (NO external readout head)."""
    clamp_mask = np.zeros(m.n, dtype=bool)
    clamp_mask[in_sites] = True
    if train:
        clamp_mask[out_sites] = True

    no_lat_mask = np.zeros(m.n, dtype=bool)
    no_lat_mask[in_sites] = True
    no_lat_mask[out_sites] = True

    mses_x = []
    mses_pred = []
    xs_internal = []
    for s in range(steps):
        cue, tgt = task_signal(task, m.t)
        clamp_val = np.zeros(m.n, dtype=np.float64)
        clamp_val[in_sites] = cue
        if train:
            clamp_val[out_sites] = tgt

        m.step(
            dt,
            u_cont=None,
            plastic_w=(train and plastic_w),
            plastic_l=(train and plastic_l),
            plastic_omega=(train and plastic_omega),
            clamp_mask=clamp_mask,
            clamp_val=clamp_val,
            no_lat_mask=no_lat_mask,
        )
        if not train and s >= burn:
            y_state = m.x[out_sites]
            y_pred = m.predict()[out_sites]
            mses_x.append(float(np.mean((y_state - tgt) ** 2)))
            mses_pred.append(float(np.mean((y_pred - tgt) ** 2)))
            xs_internal.append(m.x.copy())

    if not mses_x:
        return {"mse_state": 0.0, "mse_pred": 0.0}
    return {
        "mse_state": float(np.mean(mses_x)),
        "mse_pred": float(np.mean(mses_pred)),
        "X": np.stack(xs_internal),
    }


def support_overlap(XA: np.ndarray, XB: np.ndarray, exclude: np.ndarray) -> float:
    keep = np.ones(XA.shape[1], dtype=bool)
    keep[exclude] = False
    eA = np.mean(XA[:, keep] ** 2, axis=0)
    eB = np.mean(XB[:, keep] ** 2, axis=0)
    denom = float(np.linalg.norm(eA) * np.linalg.norm(eB))
    return float(np.dot(eA, eB) / denom) if denom > 1e-18 else 1.0


def build_medium(mode: str, n: int, seed: int) -> tuple[SORCMedium, bool, bool, bool]:
    base_kwargs = dict(
        tau_x_min=0.35,
        tau_x_max=2.40,
        zeta=0.22,
        tau_e=0.08,
        tau_a=5.0,
        tau_omega=12.0,
        gamma_a=0.12,
        leak_x=0.05,
        err_feedback=0.35,
        eta_w=0.28,
        alpha_w=0.0003,
        beta_omega=20.0,
    )
    if mode == "no_learning":
        p = SORCParams(**{**base_kwargs, "eta_w": 0.0, "eta_l": 0.0, "gamma_l": 0.0, "kappa_omega": 0.0})
        m = SORCMedium(n, radius=10, params=p, seed=seed, init_w_scale=0.30)
        return m, False, False, False
    elif mode == "no_meta_no_lat":
        p = SORCParams(**{**base_kwargs, "eta_l": 0.0, "gamma_l": 0.0, "kappa_omega": 0.0})
        m = SORCMedium(n, radius=10, params=p, seed=seed, init_w_scale=0.30)
        return m, True, False, False
    elif mode == "meta_only":
        p = SORCParams(**{**base_kwargs, "eta_l": 0.0, "gamma_l": 0.0, "kappa_omega": 40.0})
        m = SORCMedium(n, radius=10, params=p, seed=seed, init_w_scale=0.30)
        return m, True, False, True
    elif mode in ("sorc_full", "sorc_expanded"):
        p = SORCParams(
            **{
                **base_kwargs,
                "eta_l": 0.25,
                "alpha_l": 0.005,
                "rho_0": 0.03,
                "gamma_l": 0.90,
                "kappa_omega": 40.0,
            }
        )
        m = SORCMedium(n, radius=10, params=p, seed=seed, init_w_scale=0.30)
        return m, True, True, True
    else:
        raise ValueError(mode)


def eval_mode(mode: str, seed: int) -> dict:
    dt = 0.025
    n_init = 64
    in_sites = np.array([0, 2], dtype=int)
    out_sites = np.array([1, 3], dtype=int)
    b_sites = np.concatenate([in_sites, out_sites])

    m, pw, pl, po = build_medium(mode, n_init, seed)
    # Boundary sites are fast overdamped sensors/actuators (no resonance lag on boundary)
    m.tau_x[b_sites] = 0.20
    m.zeta[b_sites] = 1.0

    # 1. Learn Task A
    run_task_phase(m, "A", steps=2200, dt=dt, in_sites=in_sites, out_sites=out_sites,
                   train=True, plastic_w=pw, plastic_l=pl, plastic_omega=po)

    # Evaluate A on a cloned snapshot (so eval does not shift time before expansion test)
    evA_before = run_task_phase(m.clone(), "A", steps=550, dt=dt, in_sites=in_sites, out_sites=out_sites,
                                train=False, plastic_w=False, plastic_l=False, plastic_omega=False)

    # Optional neutral expansion BEFORE Task B
    expand_diff = 0.0
    if mode == "sorc_expanded":
        m.expand_neutral(64, cross_radius=10, init_in_scale=0.35, seed=seed + 50)
        # Open local neighborhood bridges near boundary sites (new->old weights remain STRICTLY 0!)
        rng_b = np.random.default_rng(seed + 99)
        for b in b_sites:
            for j in range(64, 80):
                m.mask[b, j] = 1.0
                m.mask[j, b] = 1.0
                m.lat_mask[b, j] = 1.0
                m.lat_mask[j, b] = 1.0
                # Feed-in from input sites to new resonant block (strictly zero feed-out!)
                if b in in_sites:
                    m.W[j, b] = float(rng_b.normal(0.0, 0.35))
        evA_post_exp = run_task_phase(m.clone(), "A", steps=550, dt=dt, in_sites=in_sites, out_sites=out_sites,
                                      train=False, plastic_w=False, plastic_l=False, plastic_omega=False)
        expand_diff = abs(evA_post_exp["mse_pred"] - evA_before["mse_pred"])

    W_before_B = m.W.copy()

    # 2. Learn Task B (NO freezing, NO reset, SAME boundary sites)
    run_task_phase(m, "B", steps=2200, dt=dt, in_sites=in_sites, out_sites=out_sites,
                   train=True, plastic_w=pw, plastic_l=pl, plastic_omega=po)

    evB_after = run_task_phase(m.clone(), "B", steps=550, dt=dt, in_sites=in_sites, out_sites=out_sites,
                               train=False, plastic_w=False, plastic_l=False, plastic_omega=False)
    evA_after = run_task_phase(m.clone(), "A", steps=550, dt=dt, in_sites=in_sites, out_sites=out_sites,
                               train=False, plastic_w=False, plastic_l=False, plastic_omega=False)

    dW_old = float(np.linalg.norm(m.W[:n_init, :n_init] - W_before_B[:n_init, :n_init]))
    dW_new_to_out = float(np.linalg.norm(m.W[out_sites, n_init:])) if m.n > n_init else 0.0
    dW_old_to_out = float(np.linalg.norm(m.W[out_sites, :n_init] - W_before_B[out_sites, :n_init]))
    ov_AB = support_overlap(evA_after["X"], evB_after["X"], exclude=b_sites)

    # 3. Non-freezing rewrite check: contradict A with A_neg on exact same cue
    mse_Aneg = None
    if mode in ("no_meta_no_lat", "meta_only", "sorc_full"):
        m_rew = m.clone()
        run_task_phase(m_rew, "A_neg", steps=2200, dt=dt, in_sites=in_sites, out_sites=out_sites,
                       train=True, plastic_w=pw, plastic_l=pl, plastic_omega=po)
        ev_neg = run_task_phase(m_rew, "A_neg", steps=550, dt=dt, in_sites=in_sites, out_sites=out_sites,
                                train=False, plastic_w=False, plastic_l=False, plastic_omega=False)
        mse_Aneg = ev_neg["mse_pred"]

    return {
        "mse_A_before": evA_before["mse_pred"],
        "mse_A_state_before": evA_before["mse_state"],
        "mse_B_after": evB_after["mse_pred"],
        "mse_A_after": evA_after["mse_pred"],
        "forgetting_A": evA_after["mse_pred"] - evA_before["mse_pred"],
        "mean_AB_after": 0.5 * (evA_after["mse_pred"] + evB_after["mse_pred"]),
        "internal_support_overlap_AB": ov_AB,
        "dW_old": dW_old,
        "dW_old_to_out": dW_old_to_out,
        "dW_new_to_out": dW_new_to_out,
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

    res = {
        "meta": {"script": __file__, "seeds": seeds, "wall": time.time() - t0},
        "results": results,
    }
    nl = results["no_learning"]["mean"]
    nm = results["no_meta_no_lat"]["mean"]
    sf = results["sorc_full"]["mean"]
    se = results["sorc_expanded"]["mean"]

    res["verdict"] = {
        "sorc_learns_A_and_B_over_baseline": sf["mse_A_before"] < 0.20 * nl["mse_A_before"] and sf["mse_B_after"] < 0.20 * nl["mse_B_after"],
        "sorc_reduces_forgetting_vs_no_meta": sf["mse_A_after"] < nm["mse_A_after"],
        "sorc_better_joint_AB_than_no_meta": sf["mean_AB_after"] < nm["mean_AB_after"],
        "sorc_still_rewritable_not_frozen": (sf["mse_Aneg_rewrite"] is not None) and (sf["mse_Aneg_rewrite"] < 0.35 * nl["mse_A_before"]),
        "expanded_bitwise_neutral": se["expand_diff"] < 1e-14,
        "expanded_recruits_new_block": se["dW_new_to_out"] > 0.1,
        "expanded_improves_joint_AB_over_fixed": se["mean_AB_after"] < sf["mean_AB_after"],
    }

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("VERDICT:", json.dumps(res["verdict"], ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
