#!/usr/bin/env python3
"""P4: Cross-Task Compositional Reuse & Positive Transfer (CS) + Excitable Sparse P2 Confirmation.

Part A — Compositional Positive Transfer (CS):
  - Tasks share the EXACT SAME boundary sites (no task IDs, no task heads, no module stitching).
  - Primitive tasks:
      * Task A: low-frequency nonlinear map on w_A = 0.55
      * Task B: high-frequency nonlinear map on w_B = 1.90
  - Compositional target task T_AB:
      * Input cue = superposition of both frequency streams: c_AB(t) = 0.65 * c_A(t) + 0.65 * c_B(t)
      * Output target = superposition of both nonlinear outputs: y_AB(t) = 0.65 * y_A(t) + 0.65 * y_B(t)
  - Compares on the EXACT SAME few-shot/short adaptation budget (0 steps = zero-shot, 100, 300, 600 steps):
      1. from_scratch: fresh SORC medium learning T_AB from random initialization
      2. after_A_and_B: SORC medium that previously learned A then B sequentially (NO freezing, NO task ID)
      3. after_unrelated: control medium that previously learned two unrelated frequencies (w=0.95, w=2.70)
         to verify transfer comes from genuine structural reuse, not generic weight warmup!

Part B — 5-Seed Confirmation of Excitable Threshold SORC v5 on 3-Task Continual Learning (A->B->C):
  - Verifies whether adding smooth excitable threshold `exc_th = 0.55, zeta = 0.10` consistently
    reduces 3-task forgetting and cross-task overlap across 5 seeds while keeping contradiction
    rewriting (`A_neg`) intact.
"""

from __future__ import annotations

import json
import os
import time
import numpy as np

from sorc_core import SORCMedium, SORCParams, phi

OUT = os.environ.get("P4_OUT", "experiments/sorc/results_p4_transfer_exc.json")


def task_sig(task: str, t: float) -> tuple[np.ndarray, np.ndarray]:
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
    elif task == "U1":
        # Unrelated control task 1 (freq 0.95, opposite target structure)
        c0 = 0.85 * np.sin(0.95 * t)
        c1 = 0.85 * np.cos(0.95 * t)
        y0 = -0.65 * np.sin(0.95 * t - 0.7)
        y1 = 0.65 * np.cos(0.95 * t + 1.2)
        return np.array([c0, c1]), np.array([y0, y1])
    elif task == "U2":
        # Unrelated control task 2 (freq 2.75)
        c0 = 0.85 * np.sin(2.75 * t)
        c1 = -0.85 * np.cos(2.75 * t)
        y0 = 0.65 * np.cos(2.75 * t - 0.3)
        y1 = -0.65 * np.sin(2.75 * t + 0.8)
        return np.array([c0, c1]), np.array([y0, y1])
    elif task == "AB_comp":
        cA, yA = task_sig("A", t)
        cB, yB = task_sig("B", t)
        return 0.70 * cA + 0.70 * cB, 0.70 * yA + 0.70 * yB
    elif task == "A_neg":
        c, y = task_sig("A", t)
        return c, -y
    else:
        raise ValueError(task)


def build_sorc_bulk(n_bulk: int = 80, exc_th: float = 0.55, zeta: float = 0.10, kappa: float = 200.0, seed: int = 0):
    n_total = 4 + n_bulk
    in_sites = np.array([0, 1], dtype=int)
    bulk_sites = np.arange(2, 2 + n_bulk, dtype=int)
    out_sites = np.array([2 + n_bulk, 3 + n_bulk], dtype=int)

    p = SORCParams(
        tau_x_min=0.22,
        tau_x_max=2.80,
        zeta=zeta,
        exc_th=exc_th,
        tau_e=0.06,
        tau_a=6.0,
        tau_omega=3.5,
        gamma_a=0.14,
        gamma_l=0.20,
        leak_x=0.04,
        err_feedback=0.55,
        eta_w=0.60,
        alpha_w=0.0002,
        eta_l=0.15,
        alpha_l=0.004,
        rho_0=0.08,
        beta_omega=50.0,
        kappa_omega=kappa,
        gamma_unlearn=5.0,
        omega_leak=0.001,
    )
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
    m.exc_th[in_sites] = 0.0
    m.tau_x[out_sites] = 0.15
    m.zeta[out_sites] = 1.0
    m.exc_th[out_sites] = 0.0
    m.tau_x[bulk_sites] = np.geomspace(0.22, 2.80, n_bulk)
    m.zeta[bulk_sites] = zeta
    m.exc_th[bulk_sites] = exc_th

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
    return m, in_sites, out_sites, bulk_sites


def run_phase(m: SORCMedium, task: str, steps: int, dt: float, ins: np.ndarray, outs: np.ndarray,
              train: bool, burn: int = 200) -> dict:
    cm = np.zeros(m.n, dtype=bool)
    cm[ins] = True
    if train:
        cm[outs] = True
    nlm = np.zeros(m.n, dtype=bool)
    nlm[ins] = True
    nlm[outs] = True

    mses = []
    pxs = []
    for s in range(steps):
        cue, tgt = task_sig(task, m.t)
        cv = np.zeros(m.n, dtype=np.float64)
        cv[ins] = cue
        if train:
            cv[outs] = tgt
        m.step(
            dt,
            plastic_w=train,
            plastic_l=train,
            plastic_omega=train,
            clamp_mask=cm,
            clamp_val=cv,
            no_lat_mask=nlm,
            use_euler_lagrange_error=True,
        )
        if not train and s >= burn:
            mses.append(float(np.mean((m.predict()[outs] - tgt) ** 2)))
            pxs.append(phi(m.x, m.exc_th).copy())
    return {"mse": float(np.mean(mses)) if mses else 0.0, "PX": np.stack(pxs) if pxs else None}


def run_part_a_transfer(seeds=(0, 1, 2, 3, 4)) -> dict:
    dt = 0.025
    budgets = [0, 150, 400, 900]
    agg = {cond: {str(b): [] for b in budgets} for cond in ["from_scratch", "after_unrelated_U1U2", "after_AB_transfer"]}
    reuse_cosines = []

    for s in seeds:
        # 1. Fresh from scratch
        m_fresh, ins, outs, bulk = build_sorc_bulk(n_bulk=80, exc_th=0.55, zeta=0.10, kappa=200.0, seed=s)
        # 2. Pre-trained on A then B
        m_ab = m_fresh.clone()
        run_phase(m_ab, "A", 2200, dt, ins, outs, train=True)
        evA = run_phase(m_ab.clone(), "A", 550, dt, ins, outs, train=False)
        run_phase(m_ab, "B", 2200, dt, ins, outs, train=True)
        evB = run_phase(m_ab.clone(), "B", 550, dt, ins, outs, train=False)
        # 3. Control: pre-trained on unrelated U1 then U2
        m_un = m_fresh.clone()
        run_phase(m_un, "U1", 2200, dt, ins, outs, train=True)
        run_phase(m_un, "U2", 2200, dt, ins, outs, train=True)

        # Measure active mode reuse: does AB_comp activate the union of A & B modes?
        evAB_zero = run_phase(m_ab.clone(), "AB_comp", 550, dt, ins, outs, train=False)
        eA = np.mean(evA["PX"][:, bulk] ** 2, axis=0)
        eB = np.mean(evB["PX"][:, bulk] ** 2, axis=0)
        eAB = np.mean(evAB_zero["PX"][:, bulk] ** 2, axis=0)
        e_union = eA + eB
        cos_reuse = float(np.dot(eAB, e_union) / (np.linalg.norm(eAB) * np.linalg.norm(e_union) + 1e-12))
        reuse_cosines.append(cos_reuse)

        for cond, base_m in [
            ("from_scratch", m_fresh),
            ("after_unrelated_U1U2", m_un),
            ("after_AB_transfer", m_ab),
        ]:
            mm = base_m.clone()
            prev_b = 0
            for b in budgets:
                if b > prev_b:
                    run_phase(mm, "AB_comp", b - prev_b, dt, ins, outs, train=True)
                ev = run_phase(mm.clone(), "AB_comp", 550, dt, ins, outs, train=False)
                agg[cond][str(b)].append(ev["mse"])
                prev_b = b

    summary = {
        cond: {b: float(np.mean(vals)) for b, vals in bdict.items()}
        for cond, bdict in agg.items()
    }
    summary["mean_shared_mode_cosine_AB_vs_union"] = float(np.mean(reuse_cosines))
    for cond in ["from_scratch", "after_unrelated_U1U2", "after_AB_transfer"]:
        row = " ".join(f"step{b}={summary[cond][str(b)]:.4f}" for b in budgets)
        print(f"[Part A Transfer] {cond:22s} | {row}", flush=True)
    print(f"[Part A Transfer] shared mode cosine(AB, A+B) = {summary['mean_shared_mode_cosine_AB_vs_union']:.3f}", flush=True)
    return summary


def run_part_b_exc_5seed(seeds=(0, 1, 2, 3, 4)) -> dict:
    dt = 0.025
    out = {}
    for label, exc_th in [("tanh_th0.00", 0.0), ("excitable_th0.55", 0.55)]:
        runs = []
        for s in seeds:
            m, ins, outs, bulk = build_sorc_bulk(n_bulk=80, exc_th=exc_th, zeta=0.10, kappa=200.0, seed=s)
            run_phase(m, "A", 2200, dt, ins, outs, train=True)
            A0 = run_phase(m.clone(), "A", 550, dt, ins, outs, train=False)["mse"]
            run_phase(m, "B", 2200, dt, ins, outs, train=True)
            B1 = run_phase(m.clone(), "B", 550, dt, ins, outs, train=False)["mse"]
            A1 = run_phase(m.clone(), "A", 550, dt, ins, outs, train=False)["mse"]
            m_rew = m.clone()
            run_phase(m_rew, "A_neg", 2200, dt, ins, outs, train=True)
            Aneg = run_phase(m_rew, "A_neg", 550, dt, ins, outs, train=False)["mse"]
            run_phase(m, "C", 2200, dt, ins, outs, train=True)
            evC = run_phase(m.clone(), "C", 550, dt, ins, outs, train=False)
            evB = run_phase(m.clone(), "B", 550, dt, ins, outs, train=False)
            evA = run_phase(m.clone(), "A", 550, dt, ins, outs, train=False)
            eA = np.mean(evA["PX"][:, bulk] ** 2, axis=0)
            actA = float(np.sum(eA) ** 2 / (len(eA) * np.sum(eA ** 2) + 1e-12))
            runs.append({
                "A0": A0, "A1": A1, "B1": B1, "mean_AB": 0.5 * (A1 + B1),
                "A2": evA["mse"], "B2": evB["mse"], "C2": evC["mse"],
                "mean_ABC": (evA["mse"] + evB["mse"] + evC["mse"]) / 3.0,
                "Aneg": Aneg, "active_frac_A": actA,
            })
        mean_d = {k: float(np.mean([r[k] for r in runs])) for k in runs[0].keys()}
        out[label] = {"mean": mean_d, "seeds": runs}
        print(
            f"[Part B 3-Task] {label:18s} | A0={mean_d['A0']:.4f} | AB: A={mean_d['A1']:.4f} B={mean_d['B1']:.4f} | "
            f"ABC: A={mean_d['A2']:.4f} B={mean_d['B2']:.4f} C={mean_d['C2']:.4f} (mean3={mean_d['mean_ABC']:.4f}) | "
            f"actA={mean_d['active_frac_A']:.3f} | Aneg={mean_d['Aneg']:.4f}",
            flush=True,
        )
    return out


def main() -> None:
    t0 = time.time()
    part_a = run_part_a_transfer()
    part_b = run_part_b_exc_5seed()

    verdict = {
        "zero_shot_compositional_transfer_beats_scratch": (
            part_a["after_AB_transfer"]["0"] < 0.5 * part_a["from_scratch"]["0"]
        ),
        "zero_shot_compositional_transfer_beats_unrelated": (
            part_a["after_AB_transfer"]["0"] < 0.5 * part_a["after_unrelated_U1U2"]["0"]
        ),
        "few_shot_150_transfer_beats_both_controls": (
            part_a["after_AB_transfer"]["150"] < part_a["from_scratch"]["150"]
            and part_a["after_AB_transfer"]["150"] < part_a["after_unrelated_U1U2"]["150"]
        ),
        "shared_modes_reused_over_0.75": part_a["mean_shared_mode_cosine_AB_vs_union"] > 0.75,
        "excitable_cuts_3task_mse_and_sparsifies": (
            part_b["excitable_th0.55"]["mean"]["mean_ABC"] < part_b["tanh_th0.00"]["mean"]["mean_ABC"]
            and part_b["excitable_th0.55"]["mean"]["active_frac_A"] < 0.65 * part_b["tanh_th0.00"]["mean"]["active_frac_A"]
        ),
        "excitable_stays_soft_rewritable": part_b["excitable_th0.55"]["mean"]["Aneg"] < 0.04,
    }
    verdict["ALL_PASS"] = all(verdict.values())

    res = {
        "meta": {"script": __file__, "wall": time.time() - t0},
        "part_a_transfer": part_a,
        "part_b_excitable_5seed": part_b,
        "verdict": verdict,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("VERDICT:", json.dumps(verdict, ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
