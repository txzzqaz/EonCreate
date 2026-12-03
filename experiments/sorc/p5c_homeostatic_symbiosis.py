#!/usr/bin/env python3
"""P5c: Strict-A Symbiotic Homeostatic Regulator R_phi Across Unseen Scale/Domain Regimes.

Core physical finding from P5/P5b:
  - Modulating only scalar learning rates on fixed-scale tasks was easily matched by a single
    constant parameter set (0.0313 vs 0.0322).
  - By contrast, the medium's **excitable threshold `exc_th`** and **effective plasticity gain `eta_w`**
    face a REAL, PROVABLE physical contradiction across amplitude/energy scales:
      * Low-energy domain (amp=0.25): fixed `exc_th=0.55` silences almost the entire bulk
        (nmse = 0.158 vs 0.082 at `exc_th=0.15`);
      * Normal domain (amp=1.00): `exc_th=0.55` is optimal (nmse = 0.053);
      * High-energy domain (amp=2.40): fixed `exc_th=0.15` floods the bulk (act=0.41, nmse=0.113),
        whereas `exc_th=1.30` restores sharp sparsity and drops nmse to 0.072!
  - Therefore, NO fixed constant (`exc_th`, `eta_w`, `kappa`) can succeed simultaneously across
    unseen domain energy scales!

Strict-A Symbiotic Regulator R_phi:
  - Observes ONLY strictly internal self-supervised proxies z(t) (ZERO task loss, ZERO task labels,
    ZERO external amplitude oracle!):
      z_0 = log(rms(x_bulk) + 1e-3)     (internal bulk RMS activity energy)
      z_1 = active_frac(phi(x_bulk))    (instantaneous active subspace cost C_t)
      z_2 = log(1 + 10 * ema_e2)        (internal self-prediction residual energy)
  - Outputs continuous physical modulations via slow ODE tau_m * dm/dt = -m + R_phi(z):
      exc_th(t)  (continuous homeostatic excitability threshold for bulk sites)
      eta_w(t)   (continuous plasticity gain)
      kappa(t)   (continuous consolidation stiffness gain)
  - Fair Comparison:
      1. `default_handset`: hand-set SORC v5 (exc_th=0.55, eta_w=0.60, kappa=200)
      2. `dev_tuned_constant`: 3-param fixed constant (exc_th, eta_w, kappa) optimized on DEV
      3. `sealed_strictA_dynamic`: 12-param Strict-A continuous regulator (3x3 W + 3 b)
         co-evolved on DEV with the EXACT same CEM budget, then **SEALED** forever!
  - Developmental (DEV) regimes:
      * amp in {0.30, 1.00, 2.20} on DEV task family (dev_A -> dev_B -> dev_C)
  - Strictly UNSEEN Out-Of-Distribution (OOD) test after SEALING phi (5 seeds):
      * UNSEEN frequencies & nonlinearities (ood_1 -> ood_2 -> ood_3)
      * UNSEEN extreme amplitudes: amp=0.18 (below dev min!), amp=0.60, amp=1.50, amp=3.20 (above dev max!)
      * Plus non-stationary IN-FLIGHT scale shift: learn ood_1 at amp=0.25 -> ood_2 at amp=2.50 -> ood_3 at amp=0.80
        all in ONE continuous unbroken run without reset!
"""

from __future__ import annotations

import json
import os
import time
import numpy as np

from sorc_core import SORCMedium, phi
from p4_transfer_and_excitable import build_sorc_bulk, task_sig
from p5_symbiotic_regulator import gen_stream

OUT = os.environ.get("P5C_OUT", "experiments/sorc/results_p5c_homeostatic_symbiosis.json")


class HomeostaticSymbioticRegulator:
    """Strict-A continuous regulator mapping 3 internal physical proxies -> (exc_th, eta_w, kappa)."""

    def __init__(self, theta: np.ndarray, mode: str = "dynamic", tau_m: float = 0.8) -> None:
        self.mode = mode
        self.tau_m = tau_m
        if mode == "constant":
            assert len(theta) == 3
            self.W = np.zeros((3, 3), dtype=np.float64)
            self.b = theta.astype(np.float64).copy()
        elif mode == "dynamic":
            assert len(theta) == 12
            self.W = theta[:9].reshape(3, 3).astype(np.float64)
            self.b = theta[9:12].astype(np.float64)
        else:
            raise ValueError(mode)
        self.reset_state()

    def reset_state(self) -> None:
        self.m = np.zeros(3, dtype=np.float64)
        self.ema_xrms = 0.5
        self.ema_e2 = 0.05

    def step_and_apply(self, dt: float, medium: SORCMedium, bulk_sites: np.ndarray) -> dict:
        xb = medium.x[bulk_sites]
        xrms = float(np.sqrt(np.mean(xb * xb) + 1e-8))
        e2 = float(np.mean(medium.e * medium.e))
        self.ema_xrms += (dt / 0.5) * (xrms - self.ema_xrms)
        self.ema_e2 += (dt / 0.5) * (e2 - self.ema_e2)

        px_b = phi(xb, medium.exc_th[bulk_sites])
        e_act = px_b * px_b
        s1 = float(np.sum(e_act))
        s2 = float(np.sum(e_act * e_act))
        act_frac = (s1 * s1) / (len(e_act) * s2 + 1e-12) if s2 > 1e-12 else 0.0

        # Strictly internal self-supervised proxies (ZERO task loss / ZERO label / ZERO amp oracle)
        z0 = float(np.log(self.ema_xrms + 1e-3))           # log internal RMS energy
        z1 = float(act_frac - 0.15)                        # deviation from sparse active cost
        z2 = float(np.log1p(10.0 * self.ema_e2) - 0.5)     # internal error energy
        z = np.array([z0, z1, z2], dtype=np.float64)

        raw = (self.W @ z + self.b) if self.mode == "dynamic" else self.b
        # Bound continuous m smoothly in [-2.5, 2.5]
        target_m = 2.5 * np.tanh(raw / 2.5)
        self.m = self.m + (dt / self.tau_m) * (-self.m + target_m)

        # Continuous positive physical parameters
        exc_th = float(0.55 * np.exp(0.95 * self.m[0]))    # spans [~0.05, ~5.9]
        eta_w = float(0.60 * np.exp(0.75 * self.m[1]))     # spans [~0.09, ~3.9]
        kappa = float(200.0 * np.exp(0.80 * self.m[2]))    # spans [~27, ~1470]

        # Apply homeostatic excitable threshold directly to internal bulk medium
        medium.exc_th[bulk_sites] = exc_th
        return {"eta_w": eta_w, "kappa_omega": kappa, "exc_th": exc_th}


def run_scaled_3task(
    tasks: tuple[str, str, str],
    amps: tuple[float, float, float],
    reg: HomeostaticSymbioticRegulator | None,
    seed: int = 0,
    n_bulk: int = 80,
    train_steps: int = 1600,
    eval_steps: int = 420,
    use_dev_sig: bool = False,
) -> dict:
    """Run continuous 3-task stream (possibly at different amplitudes in-flight!) with Strict-A regulator."""
    dt = 0.025
    m, ins, outs, bulk = build_sorc_bulk(n_bulk=n_bulk, exc_th=0.55, zeta=0.10, kappa=200.0, seed=seed)
    if reg is not None:
        reg.reset_state()

    cm_tr = np.zeros(m.n, dtype=bool)
    cm_tr[ins] = True
    cm_tr[outs] = True
    cm_ev = np.zeros(m.n, dtype=bool)
    cm_ev[ins] = True
    nlm = np.zeros(m.n, dtype=bool)
    nlm[ins] = True
    nlm[outs] = True

    def get_sig(name: str, t: float, amp: float):
        if use_dev_sig:
            c, y = task_sig(name, t)
        else:
            c, y = gen_stream(name, t)
        return c * amp, y * amp

    def run_seg(mm: SORCMedium, rr: HomeostaticSymbioticRegulator | None, name: str, amp: float, steps: int, train: bool):
        mses = []
        acts = []
        mod = None
        for s in range(steps):
            c, y = get_sig(name, mm.t, amp)
            cv = np.zeros(mm.n, dtype=np.float64)
            cv[ins] = c
            if train:
                cv[outs] = y
            # Regulator runs CONTINUOUSLY at runtime (both during learning AND inference!) — Strict A!
            if rr is not None and (s % 4 == 0):
                mod = rr.step_and_apply(dt * 4.0, mm, bulk)
            mm.step(
                dt,
                plastic_w=train,
                plastic_l=train,
                plastic_omega=train,
                mod=mod if train else None,
                clamp_mask=cm_tr if train else cm_ev,
                clamp_val=cv,
                no_lat_mask=nlm,
                use_euler_lagrange_error=True,
            )
            if not train and s >= 160:
                pred = mm.predict()[outs]
                mses.append(float(np.mean((pred - y) ** 2)) / (amp * amp))
                px = phi(mm.x[bulk], mm.exc_th[bulk])
                e = px * px
                s1, s2 = float(np.sum(e)), float(np.sum(e * e))
                acts.append((s1 * s1) / (len(e) * s2 + 1e-12) if s2 > 1e-12 else 0.0)
        return (float(np.mean(mses)), float(np.mean(acts))) if mses else (0.0, 0.0)

    # Sequential continuous learning (NO reset!)
    for name, amp in zip(tasks, amps):
        run_seg(m, reg, name, amp, train_steps, train=True)

    # Evaluate all 3 tasks (on cloned states, with sealed regulator still active!)
    nmses = []
    acts = []
    for name, amp in zip(tasks, amps):
        rr_ev = None
        if reg is not None:
            rr_ev = HomeostaticSymbioticRegulator(
                np.concatenate([reg.W.ravel(), reg.b]) if reg.mode == "dynamic" else reg.b,
                mode=reg.mode,
                tau_m=reg.tau_m,
            )
            rr_ev.m = reg.m.copy()
            rr_ev.ema_xrms = reg.ema_xrms
            rr_ev.ema_e2 = reg.ema_e2
        nm, ac = run_seg(m.clone(), rr_ev, name, amp, eval_steps, train=False)
        nmses.append(nm)
        acts.append(ac)

    return {
        "nmse_mean": float(np.mean(nmses)),
        "nmses": nmses,
        "act_frac_mean": float(np.mean(acts)),
    }


def eval_dev(theta: np.ndarray, mode: str, seed: int = 0) -> float:
    """Developmental fitness across 3 amplitude scales on DEV tasks (A->B->C)."""
    reg = HomeostaticSymbioticRegulator(theta, mode=mode)
    losses = []
    for amp in [0.30, 1.00, 2.20]:
        r = run_scaled_3task(
            ("A", "B", "C"), (amp, amp, amp), reg, seed=seed, n_bulk=64, train_steps=1300, eval_steps=360, use_dev_sig=True
        )
        # Penalize both normalized error and dense active-fraction cost (strictly aligned with SA + accuracy)
        losses.append(r["nmse_mean"] + 0.04 * r["act_frac_mean"])
    return float(np.mean(losses))


def optimize_cem(mode: str, n_dim: int, n_gens: int = 8, pop: int = 16, elite: int = 4, seed: int = 7):
    rng = np.random.default_rng(seed)
    mu = np.zeros(n_dim, dtype=np.float64)
    sigma = np.full(n_dim, 0.85, dtype=np.float64)
    best_th = mu.copy()
    best_l = 1e9
    for g in range(n_gens):
        cands = [mu + sigma * rng.normal(size=n_dim) for _ in range(pop)]
        if g > 0:
            cands[0] = best_th.copy()
        losses = []
        for th in cands:
            l = eval_dev(th, mode=mode, seed=g % 2)
            losses.append(l)
            if l < best_l:
                best_l = l
                best_th = th.copy()
        order = np.argsort(losses)
        elites = np.stack([cands[i] for i in order[:elite]])
        mu = np.mean(elites, axis=0)
        sigma = np.maximum(np.std(elites, axis=0), 0.12)
        print(f"[P5c DEV {mode:8s}] gen={g} best={best_l:.4f} gen_min={losses[order[0]]:.4f}", flush=True)
    return best_th, float(best_l)


def eval_ood_suite(theta: np.ndarray | None, mode: str, seeds=(10, 11, 12, 13, 14)) -> dict:
    """Strictly UNSEEN OOD test after SEALING phi:
      - Unseen task family (ood_1 -> ood_2 -> ood_3)
      - Extrapolated scales: amp=0.18 (below dev), amp=0.60, amp=1.50, amp=3.20 (above dev)
      - Non-stationary in-flight scale shift: (0.25, 2.50, 0.80) in ONE unbroken run!
    """
    scenarios = [
        ("ood_amp0.18", (0.18, 0.18, 0.18)),
        ("ood_amp0.60", (0.60, 0.60, 0.60)),
        ("ood_amp1.50", (1.50, 1.50, 1.50)),
        ("ood_amp3.20", (3.20, 3.20, 3.20)),
        ("ood_inflight_shift", (0.25, 2.50, 0.80)),
    ]
    per_seed = []
    for s in seeds:
        reg = None if theta is None else HomeostaticSymbioticRegulator(theta, mode=mode)
        sc_res = {}
        for sc_name, amps in scenarios:
            r = run_scaled_3task(("ood_1", "ood_2", "ood_3"), amps, reg, seed=s, n_bulk=80, train_steps=1600, eval_steps=420, use_dev_sig=False)
            sc_res[sc_name] = r["nmse_mean"]
            sc_res[sc_name + "_act"] = r["act_frac_mean"]
        sc_res["ood_mean_nmse"] = float(np.mean([sc_res[n] for n, _ in scenarios]))
        sc_res["ood_mean_act"] = float(np.mean([sc_res[n + "_act"] for n, _ in scenarios]))
        per_seed.append(sc_res)

    mean_d = {k: float(np.mean([r[k] for r in per_seed])) for k in per_seed[0].keys()}
    return {"mean": mean_d, "seeds": per_seed}


def main() -> None:
    t0 = time.time()
    th_const, dev_const = optimize_cem("constant", n_dim=3, n_gens=8, pop=14, elite=4, seed=7)
    th_dyn, dev_dyn = optimize_cem("dynamic", n_dim=12, n_gens=8, pop=14, elite=4, seed=23)

    ood_def = eval_ood_suite(None, "default")
    ood_const = eval_ood_suite(th_const, "constant")
    ood_dyn = eval_ood_suite(th_dyn, "dynamic")

    for name, d in [("default_handset", ood_def), ("dev_tuned_constant", ood_const), ("sealed_strictA_dynamic", ood_dyn)]:
        m = d["mean"]
        print(
            f"[P5c OOD SEALED] {name:22s} | a0.18={m['ood_amp0.18']:.4f} a0.60={m['ood_amp0.60']:.4f} "
            f"a1.50={m['ood_amp1.50']:.4f} a3.20={m['ood_amp3.20']:.4f} shift={m['ood_inflight_shift']:.4f} | "
            f"MEAN_NMSE={m['ood_mean_nmse']:.4f} ACT={m['ood_mean_act']:.3f}",
            flush=True,
        )

    wins_const = sum(1 for a, b in zip(ood_dyn["seeds"], ood_const["seeds"]) if a["ood_mean_nmse"] < b["ood_mean_nmse"])
    wins_def = sum(1 for a, b in zip(ood_dyn["seeds"], ood_def["seeds"]) if a["ood_mean_nmse"] < b["ood_mean_nmse"])

    verdict = {
        "dev_dynamic_beats_constant": dev_dyn < dev_const,
        "ood_dynamic_beats_default": ood_dyn["mean"]["ood_mean_nmse"] < ood_def["mean"]["ood_mean_nmse"],
        "ood_dynamic_beats_dev_tuned_constant": ood_dyn["mean"]["ood_mean_nmse"] < ood_const["mean"]["ood_mean_nmse"],
        "ood_inflight_shift_beats_constant": ood_dyn["mean"]["ood_inflight_shift"] < ood_const["mean"]["ood_inflight_shift"],
        "ood_seed_wins_vs_constant": f"{wins_const}/5",
        "ood_seed_wins_vs_default": f"{wins_def}/5",
        "ALL_PASS": (
            ood_dyn["mean"]["ood_mean_nmse"] < ood_const["mean"]["ood_mean_nmse"]
            and ood_dyn["mean"]["ood_mean_nmse"] < ood_def["mean"]["ood_mean_nmse"]
            and wins_const >= 4
        ),
    }

    res = {
        "meta": {"script": __file__, "wall": time.time() - t0},
        "dev_best_loss": {"constant": dev_const, "dynamic": dev_dyn},
        "sealed_params": {"constant": th_const.tolist(), "dynamic": th_dyn.tolist()},
        "ood_results": {
            "default_handset": ood_def,
            "dev_tuned_constant": ood_const,
            "sealed_strictA_dynamic": ood_dyn,
        },
        "verdict": verdict,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("VERDICT:", json.dumps(verdict, ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
