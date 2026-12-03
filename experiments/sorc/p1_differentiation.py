#!/usr/bin/env python3
"""P1: Spontaneous Differentiation & Sparse Activation (Breaking U0/T0 Collapse).

Test whether purely local predictive error + anti-Hebbian lateral inhibition (SORC)
spontaneously differentiates two alternating drives A and B into low-overlap,
sparsely-activated substructures WITHOUT:
  - task IDs or task-specific heads
  - hand-crafted k-WTA / ART / vigilance / prototypes / clustering
  - splitting the network manually into left/right halves

Both drives A and B are injected through the SAME full-space random projection (dense/overlapping
support across the medium), so any spatial/subspace separation MUST emerge from dynamics & plasticity.

Controls:
  1. frozen_control: no plasticity (fixed random local medium)
  2. pure_hebbian: U0-style Hebbian + row L2 normalization (known to increase overlap)
  3. sorc_full: local predictive coding + anti-Hebbian lateral inhibition + metaplasticity
  4. sorc_no_lat: predictive coding without anti-Hebbian lateral inhibition (ablation)

Also tests scaling N in {64, 128, 256} to check whether active fraction (PR / N) shrinks with N.
"""

from __future__ import annotations

import json
import os
import time
import numpy as np

from sorc_core import SORCMedium, SORCParams, phi

OUT = os.environ.get("P1_OUT", "experiments/sorc/results_p1_differentiation.json")


def participation_ratio(X: np.ndarray) -> float:
    """Effective dimension (PR) of activity snapshots X (T, N)."""
    Xc = X - X.mean(axis=0, keepdims=True)
    C = (Xc.T @ Xc) / max(len(X) - 1, 1)
    eig = np.linalg.eigvalsh(C)
    eig = np.maximum(eig, 0.0)
    s1 = float(np.sum(eig))
    s2 = float(np.sum(eig * eig))
    if s2 <= 1e-18:
        return 0.0
    return (s1 * s1) / s2


def subspace_overlap(XA: np.ndarray, XB: np.ndarray, k: int = 5) -> float:
    """Mean squared cosine similarity between top-k principal subspaces of A and B."""
    def top_basis(X: np.ndarray) -> np.ndarray:
        Xc = X - X.mean(axis=0, keepdims=True)
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        return Vt[:k].T  # (N, k)

    UA = top_basis(XA)
    UB = top_basis(XB)
    M = UA.T @ UB
    return float(np.sum(M * M) / k)


def support_overlap(XA: np.ndarray, XB: np.ndarray) -> float:
    """Cosine similarity of per-site mean activity energy profiles <x_i^2> under A vs B."""
    eA = np.mean(XA * XA, axis=0)
    eB = np.mean(XB * XB, axis=0)
    denom = float(np.linalg.norm(eA) * np.linalg.norm(eB))
    if denom <= 1e-18:
        return 1.0
    return float(np.dot(eA, eB) / denom)


def active_fraction(X: np.ndarray) -> float:
    """Hoyer/energy concentration: effective active site fraction (sum e_i)^2 / (N * sum e_i^2)."""
    e = np.mean(X * X, axis=0)
    s1 = float(np.sum(e))
    s2 = float(np.sum(e * e))
    if s2 <= 1e-18:
        return 0.0
    return (s1 * s1) / (len(e) * s2)


def make_drives(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Two distinct spatiotemporal patterns spanning the ENTIRE medium (no manual half-split)."""
    rng = np.random.default_rng(seed)
    pA = rng.normal(0.0, 0.65, size=n)
    pB = rng.normal(0.0, 0.65, size=n)
    # Deliberately introduce partial positive correlation so separation is non-trivial
    pB = 0.3 * pA + np.sqrt(1.0 - 0.09) * pB
    return pA, pB


def run_condition(mode: str, n: int = 64, seed: int = 0) -> dict:
    dt = 0.025
    pA, pB = make_drives(n, seed + 100)
    params = SORCParams(
        eta_w=0.12,
        eta_l=0.45,
        rho_0=0.02,
        gamma_l=2.5,
        gamma_a=0.45,
        alpha_l=0.005,
        kappa_omega=6.0,
    )
    m = SORCMedium(n, radius=5, params=params, seed=seed)

    def u_A(t: float) -> np.ndarray:
        return pA * np.sin(0.7 * t)

    def u_B(t: float) -> np.ndarray:
        return pB * np.cos(1.6 * t)

    # Alternating continuous stream (no resets between episodes!)
    n_blocks = 8
    steps_per_block = 300
    for blk in range(n_blocks):
        fn = u_A if (blk % 2 == 0) else u_B
        for _ in range(steps_per_block):
            if mode == "frozen_control":
                m.step(dt, u_fn=fn, plastic_w=False, plastic_l=False, plastic_omega=False)
            elif mode == "pure_hebbian":
                m.step(dt, u_fn=fn, plastic_w=False, plastic_l=False, plastic_omega=False)
                # U0-style local Hebbian + row L2 norm
                px = phi(m.x)
                m.W = (m.W + dt * 0.05 * (np.outer(px, px) - 0.01 * m.W)) * m.mask
                norms = np.linalg.norm(m.W, axis=1, keepdims=True)
                m.W = np.where(norms > 1e-12, m.W / np.maximum(norms, 1e-12), m.W)
            elif mode == "sorc_no_lat":
                m.step(dt, u_fn=fn, plastic_w=True, plastic_l=False, plastic_omega=True)
            elif mode == "sorc_full":
                m.step(dt, u_fn=fn, plastic_w=True, plastic_l=True, plastic_omega=True)
            else:
                raise ValueError(mode)

    # Probe phase (plasticity off, continuous evaluation without reset)
    def probe(fn):
        xs = []
        errs = []
        for s in range(250):
            m.step(dt, u_fn=fn, plastic_w=False, plastic_l=False, plastic_omega=False)
            if s >= 50:
                xs.append(m.x.copy())
                u_now = fn(m.t)
                errs.append(float(np.mean((m.x - m.predict(m.x, u_now)) ** 2)))
        return np.stack(xs), float(np.mean(errs))

    XA, errA = probe(u_A)
    XB, errB = probe(u_B)

    return {
        "N": n,
        "PR_A": participation_ratio(XA),
        "PR_B": participation_ratio(XB),
        "active_frac_A": active_fraction(XA),
        "active_frac_B": active_fraction(XB),
        "subspace_overlap_k5": subspace_overlap(XA, XB, k=5),
        "support_overlap": support_overlap(XA, XB),
        "pred_mse_A": errA,
        "pred_mse_B": errB,
        "mean_L": float(np.mean(m.L[m.lat_mask > 0])),
        "mean_Omega": float(np.mean(m.Omega[m.mask > 0])),
    }


def main() -> None:
    t0 = time.time()
    seeds = [0, 1, 2]
    modes = ["frozen_control", "pure_hebbian", "sorc_no_lat", "sorc_full"]

    per_mode = {}
    for mode in modes:
        runs = [run_condition(mode, n=64, seed=s) for s in seeds]
        agg = {
            k: float(np.mean([r[k] for r in runs]))
            for k in runs[0].keys()
            if k != "N"
        }
        per_mode[mode] = {"mean": agg, "seeds": runs}
        print(mode, json.dumps(agg), flush=True)

    # Scaling check for sorc_full across N in {64, 128, 256}
    scaling = {}
    for n in [64, 128, 256]:
        r = run_condition("sorc_full", n=n, seed=0)
        scaling[str(n)] = {
            "PR_A_over_N": r["PR_A"] / n,
            "PR_B_over_N": r["PR_B"] / n,
            "active_frac_A": r["active_frac_A"],
            "active_frac_B": r["active_frac_B"],
            "support_overlap": r["support_overlap"],
            "subspace_overlap_k5": r["subspace_overlap_k5"],
        }
        print(f"scale N={n}", json.dumps(scaling[str(n)]), flush=True)

    res = {
        "meta": {"script": __file__, "seeds": seeds, "wall": time.time() - t0},
        "comparison_N64": per_mode,
        "scaling_sorc_full": scaling,
    }

    sf = per_mode["sorc_full"]["mean"]
    fc = per_mode["frozen_control"]["mean"]
    ph = per_mode["pure_hebbian"]["mean"]
    res["verdict"] = {
        "overlap_lower_than_frozen": sf["support_overlap"] < fc["support_overlap"],
        "overlap_lower_than_hebbian": sf["support_overlap"] < ph["support_overlap"],
        "subspace_overlap_lower_than_frozen": sf["subspace_overlap_k5"] < fc["subspace_overlap_k5"],
        "sparser_than_frozen": sf["active_frac_A"] < fc["active_frac_A"] and sf["active_frac_B"] < fc["active_frac_B"],
        "lower_pred_error_than_frozen": sf["pred_mse_A"] < fc["pred_mse_A"] and sf["pred_mse_B"] < fc["pred_mse_B"],
    }

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("VERDICT:", json.dumps(res["verdict"], ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
