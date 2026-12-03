#!/usr/bin/env python3
"""P5b: Strict-A Symbiotic Regulator under Genuine Regime-Conflict (Noise + Drift + Retention).

Diagnosis from P5:
  In P5, the DEV/OOD tasks had only moderate noise (0.18/0.30) and gentle regime shifts,
  so a single fixed high-lr/low-kappa constant (`eta_w=1.15, kappa=55`) already scored 0.0313
  and tied the dynamic regulator (0.0322, 3/5 seeds).
  Notice WHY: in a mild stationary-noise regime, a constant setting faces almost no trade-off!
  A dynamic Strict-A regulator can ONLY provide non-zero structural value when the environment
  contains GENUINE opposing regimes where ANY single constant setting MUST fail at least one:
    Regime 1 (Clean Rapid Shift / Contradiction): needs HIGH plasticity & rapid melting
             (high eta_w, high gamma_unlearn, lower kappa) when clean sudden surprise hits.
    Regime 2 (High-Noise Corrupting Burst / Non-stationary Noise): sudden variance explosion
             (`noise_std = 0.85` burst on the boundary!). A fixed high-eta_w constant gets
             DESTROYED by the noisy burst (memorizing noise & erasing prior clean memory!),
             whereas a Strict-A dynamic regulator observing high sustained error + high input
             energy/error variance can DAMP plasticity (`eta_w` down, `kappa` up) to protect
             consolidated structure during noisy corruption, while STILL keeping high plasticity
             during clean coherent shifts!

Crucial Strict-A discipline:
  - Regulator STILL receives ZERO task loss, ZERO task labels, ZERO noise-flag oracle!
  - Its 5 inputs are purely internal self-supervised signals:
      z_0: fast error energy log(1 + ema_e2_fast)
      z_1: surprise ratio (ema_e2_fast - ema_e2_slow) / (ema_e2_slow + 0.02)
      z_2: high-frequency roughness / jitter of internal error |e(t) - e(t-dt)| / (|e(t)| + 0.1)
           (purely internal physical observable: smooth deterministic regime shift has LOW
            step-to-step error jitter; stochastic noise corruption has HIGH error jitter!)
      z_3: active fraction cost of bulk
      z_4: mean consolidation stiffness Omega
  - Parameterized as a clean 2-regime continuous gate (8 params: baseline bias 4 + jitter/surprise
    modulation 4, OR full 24-param linear map) vs fair DEV-tuned constant (4 params) with
    IDENTICAL evolutionary budget, then SEALED and tested on 5 UNSEEN OOD seeds!
"""

from __future__ import annotations

import json
import os
import time
import numpy as np

from sorc_core import SORCMedium, phi
from p4_transfer_and_excitable import build_sorc_bulk
from p5_symbiotic_regulator import gen_stream

OUT = os.environ.get("P5B_OUT", "experiments/sorc/results_p5b_regime_conflict.json")


class StrictARegulatorV2:
    def __init__(self, theta: np.ndarray, mode: str = "dynamic", tau_m: float = 0.6) -> None:
        self.mode = mode
        self.tau_m = tau_m
        self.m = np.zeros(4, dtype=np.float64)
        if mode == "constant":
            assert len(theta) == 4
            self.b = theta.astype(np.float64).copy()
            self.W = np.zeros((4, 5), dtype=np.float64)
        elif mode == "dynamic":
            assert len(theta) == 24
            self.W = theta[:20].reshape(4, 5).astype(np.float64)
            self.b = theta[20:24].astype(np.float64)
        else:
            raise ValueError(mode)
        self.reset_state()

    def reset_state(self) -> None:
        self.m = np.zeros(4, dtype=np.float64)
        self.ema_e2_fast = 0.05
        self.ema_e2_slow = 0.05
        self.ema_jitter = 0.0
        self.prev_e = None

    def step_and_mod(self, dt: float, medium: SORCMedium, bulk_sites: np.ndarray) -> dict:
        e_now = medium.e
        e2_now = float(np.mean(e_now * e_now))
        self.ema_e2_fast += (dt / 0.25) * (e2_now - self.ema_e2_fast)
        self.ema_e2_slow += (dt / 2.5) * (e2_now - self.ema_e2_slow)

        # Internal high-frequency error roughness (purely self-supervised, no external noise label!)
        if self.prev_e is None:
            jit_now = 0.0
        else:
            de_step = float(np.mean((e_now - self.prev_e) ** 2))
            jit_now = de_step / (e2_now + 0.02)
        self.prev_e = e_now.copy()
        self.ema_jitter += (dt / 0.35) * (jit_now - self.ema_jitter)

        z0 = np.log1p(15.0 * self.ema_e2_fast) - 0.5
        z1 = np.tanh(4.0 * (self.ema_e2_fast - self.ema_e2_slow) / (self.ema_e2_slow + 0.02))
        z2 = np.tanh(3.0 * (self.ema_jitter - 0.25))  # low for smooth coherent shift, high for noise burst

        px_b = phi(medium.x[bulk_sites], medium.exc_th[bulk_sites])
        e_act = px_b * px_b
        s1 = float(np.sum(e_act))
        s2 = float(np.sum(e_act * e_act))
        z3 = ((s1 * s1) / (len(e_act) * s2 + 1e-12) if s2 > 1e-12 else 0.0) - 0.25
        z4 = float(np.mean(medium.Omega[medium.mask > 0])) - 0.25

        z = np.array([z0, z1, z2, z3, z4], dtype=np.float64)
        drive = np.tanh(self.W @ z + self.b) if self.mode == "dynamic" else np.tanh(self.b)
        self.m = self.m + (dt / self.tau_m) * (-self.m + drive)

        # Wider dynamic range so regulator can genuinely throttle plasticity during noise bursts
        # and boost plasticity during clean contradiction shifts!
        eta_w = float(0.45 * np.exp(1.70 * self.m[0]))            # ~ [0.08, 2.46]
        kappa = float(120.0 * np.exp(1.60 * self.m[1]))           # ~ [24, 595]
        gamma_unlearn = float(4.0 * np.exp(1.40 * self.m[2]))     # ~ [1.0, 16.2]
        eta_l = float(0.14 * np.exp(1.00 * self.m[3]))            # ~ [0.05, 0.38]
        return {
            "eta_w": eta_w,
            "kappa_omega": kappa,
            "gamma_unlearn": gamma_unlearn,
            "eta_l": eta_l,
        }


def run_phase(
    m: SORCMedium,
    reg: StrictARegulatorV2 | None,
    spec: str,
    steps: int,
    dt: float,
    ins: np.ndarray,
    outs: np.ndarray,
    bulk: np.ndarray,
    train: bool,
    noise_std: float = 0.0,
    seed_noise: int = 0,
    burn: int = 180,
) -> float:
    cm = np.zeros(m.n, dtype=bool)
    cm[ins] = True
    if train:
        cm[outs] = True
    nlm = np.zeros(m.n, dtype=bool)
    nlm[ins] = True
    nlm[outs] = True
    rng_n = np.random.default_rng(seed_noise)

    mses = []
    mod = None
    for s in range(steps):
        cue_noisy, tgt_noisy = gen_stream(spec, m.t, rng_n if train else None, noise_std if train else 0.0)
        cue_clean, tgt_clean = gen_stream(spec, m.t)
        cv = np.zeros(m.n, dtype=np.float64)
        cv[ins] = cue_noisy if train else cue_clean
        if train:
            cv[outs] = tgt_noisy
            if reg is not None and (s % 2 == 0):
                mod = reg.step_and_mod(dt * 2.0, m, bulk)
        m.step(
            dt,
            plastic_w=train,
            plastic_l=train,
            plastic_omega=train,
            mod=mod if train else None,
            clamp_mask=cm,
            clamp_val=cv,
            no_lat_mask=nlm,
            use_euler_lagrange_error=True,
        )
        if not train and s >= burn:
            mses.append(float(np.mean((m.predict()[outs] - tgt_clean) ** 2)))
    return float(np.mean(mses)) if mses else 0.0


def eval_dev(theta: np.ndarray, mode: str, seed: int = 0) -> float:
    """Conflicting developmental regimes:
      1. Clean rapid contradiction (dev_A -> dev_A_neg in 800 steps): rewards HIGH plasticity on clean shift!
      2. Clean retention + noisy corruption storm (dev_A clean -> noisy storm noise_std=0.95 on dev_A -> re-eval clean dev_A):
         rewards LOW plasticity / HIGH stiffness when stochastic noise storm hits!
      3. Clean continual A -> B retention.
    """
    dt = 0.025
    reg = StrictARegulatorV2(theta, mode=mode)

    m, ins, outs, bulk = build_sorc_bulk(n_bulk=64, exc_th=0.55, zeta=0.10, kappa=200.0, seed=seed)
    reg.reset_state()
    run_phase(m, reg, "dev_A", 1400, dt, ins, outs, bulk, train=True)

    # Branch 1: Fast clean contradiction (800 steps)
    m_rew = m.clone()
    r_rew = StrictARegulatorV2(theta, mode=mode)
    r_rew.m = reg.m.copy()
    r_rew.ema_e2_fast = reg.ema_e2_fast
    r_rew.ema_e2_slow = reg.ema_e2_slow
    r_rew.ema_jitter = reg.ema_jitter
    run_phase(m_rew, r_rew, "dev_A_neg", 800, dt, ins, outs, bulk, train=True)
    mse_rew = run_phase(m_rew, None, "dev_A_neg", 400, dt, ins, outs, bulk, train=False)

    # Branch 2: Severe stochastic noise storm (noise_std=0.95 for 800 steps) -> measure survival of clean dev_A!
    m_storm = m.clone()
    r_storm = StrictARegulatorV2(theta, mode=mode)
    r_storm.m = reg.m.copy()
    r_storm.ema_e2_fast = reg.ema_e2_fast
    r_storm.ema_e2_slow = reg.ema_e2_slow
    r_storm.ema_jitter = reg.ema_jitter
    run_phase(m_storm, r_storm, "dev_A", 800, dt, ins, outs, bulk, train=True, noise_std=0.95, seed_noise=seed + 77)
    mse_storm = run_phase(m_storm, None, "dev_A", 400, dt, ins, outs, bulk, train=False)

    # Branch 3: Continual clean A -> B
    run_phase(m, reg, "dev_B", 1400, dt, ins, outs, bulk, train=True)
    mse_A1 = run_phase(m.clone(), None, "dev_A", 400, dt, ins, outs, bulk, train=False)
    mse_B1 = run_phase(m.clone(), None, "dev_B", 400, dt, ins, outs, bulk, train=False)

    return float(0.35 * mse_rew + 0.35 * mse_storm + 0.30 * (0.5 * (mse_A1 + mse_B1)))


def eval_ood(theta: np.ndarray | None, mode: str, seeds=(10, 11, 12, 13, 14)) -> dict:
    dt = 0.025
    rows = []
    for s in seeds:
        reg = None if theta is None else StrictARegulatorV2(theta, mode=mode)
        m, ins, outs, bulk = build_sorc_bulk(n_bulk=80, exc_th=0.55, zeta=0.10, kappa=200.0, seed=s)
        if reg is not None:
            reg.reset_state()
        run_phase(m, reg, "ood_1", 1600, dt, ins, outs, bulk, train=True)

        # OOD-1: Fast clean contradiction on unseen frequency (800 steps)
        m_rew = m.clone()
        r_rew = None
        if reg is not None:
            r_rew = StrictARegulatorV2(theta, mode=mode)
            r_rew.m = reg.m.copy()
            r_rew.ema_e2_fast = reg.ema_e2_fast
            r_rew.ema_e2_slow = reg.ema_e2_slow
            r_rew.ema_jitter = reg.ema_jitter
        run_phase(m_rew, r_rew, "ood_1_neg", 800, dt, ins, outs, bulk, train=True)
        ood_rew = run_phase(m_rew, None, "ood_1_neg", 450, dt, ins, outs, bulk, train=False)

        # OOD-2: Severe unseen noise storm (noise_std=1.10 for 900 steps) -> survival of clean ood_1
        m_storm = m.clone()
        r_storm = None
        if reg is not None:
            r_storm = StrictARegulatorV2(theta, mode=mode)
            r_storm.m = reg.m.copy()
            r_storm.ema_e2_fast = reg.ema_e2_fast
            r_storm.ema_e2_slow = reg.ema_e2_slow
            r_storm.ema_jitter = reg.ema_jitter
        run_phase(m_storm, r_storm, "ood_1", 900, dt, ins, outs, bulk, train=True, noise_std=1.10, seed_noise=s + 500)
        ood_storm = run_phase(m_storm, None, "ood_1", 450, dt, ins, outs, bulk, train=False)

        # OOD-3: Unseen 3-task continual sequence ood_1 -> ood_2 -> ood_3
        run_phase(m, reg, "ood_2", 1600, dt, ins, outs, bulk, train=True)
        run_phase(m, reg, "ood_3", 1600, dt, ins, outs, bulk, train=True)
        o1 = run_phase(m.clone(), None, "ood_1", 450, dt, ins, outs, bulk, train=False)
        o2 = run_phase(m.clone(), None, "ood_2", 450, dt, ins, outs, bulk, train=False)
        o3 = run_phase(m.clone(), None, "ood_3", 450, dt, ins, outs, bulk, train=False)
        ood_3t = (o1 + o2 + o3) / 3.0

        comp = 0.35 * ood_rew + 0.35 * ood_storm + 0.30 * ood_3t
        rows.append({
            "ood_rewrite": ood_rew,
            "ood_storm_survival": ood_storm,
            "ood_3task": ood_3t,
            "ood_composite": comp,
        })
    mean_d = {k: float(np.mean([r[k] for r in rows])) for k in rows[0].keys()}
    return {"mean": mean_d, "seeds": rows}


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
        sigma = np.maximum(np.std(elites, axis=0), 0.14)
        print(f"[P5b DEV {mode:8s}] gen={g} best={best_l:.4f} gen_min={losses[order[0]]:.4f}", flush=True)
    return best_th, float(best_l)


def main() -> None:
    t0 = time.time()
    th_const, dev_const = optimize_cem("constant", n_dim=4, n_gens=8, pop=14, elite=4, seed=11)
    th_dyn, dev_dyn = optimize_cem("dynamic", n_dim=24, n_gens=8, pop=14, elite=4, seed=29)

    ood_def = eval_ood(None, "default")
    ood_const = eval_ood(th_const, "constant")
    ood_dyn = eval_ood(th_dyn, "dynamic")

    for name, d in [("default_handset", ood_def), ("dev_tuned_constant", ood_const), ("sealed_strictA_dynamic", ood_dyn)]:
        m = d["mean"]
        print(
            f"[P5b OOD SEALED] {name:22s} | rewrite={m['ood_rewrite']:.4f} | "
            f"storm_survival={m['ood_storm_survival']:.4f} | 3task={m['ood_3task']:.4f} | composite={m['ood_composite']:.4f}",
            flush=True,
        )

    wins_const = sum(1 for a, b in zip(ood_dyn["seeds"], ood_const["seeds"]) if a["ood_composite"] < b["ood_composite"])
    wins_def = sum(1 for a, b in zip(ood_dyn["seeds"], ood_def["seeds"]) if a["ood_composite"] < b["ood_composite"])

    verdict = {
        "dev_dynamic_beats_constant": dev_dyn < dev_const,
        "ood_dynamic_beats_default": ood_dyn["mean"]["ood_composite"] < ood_def["mean"]["ood_composite"],
        "ood_dynamic_beats_dev_tuned_constant": ood_dyn["mean"]["ood_composite"] < ood_const["mean"]["ood_composite"],
        "ood_seed_wins_vs_constant": f"{wins_const}/5",
        "ood_seed_wins_vs_default": f"{wins_def}/5",
        "ALL_PASS": (
            ood_dyn["mean"]["ood_composite"] < ood_const["mean"]["ood_composite"]
            and ood_dyn["mean"]["ood_composite"] < ood_def["mean"]["ood_composite"]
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
