#!/usr/bin/env python3
"""P5: Strict-A Symbiotic Regulator R_phi (Developmental Co-Evolution -> Seal -> Unseen Regime Test).

Strictly satisfies the owner's Symbiosis requirement (docs/139, 143, 145):
  1. Regulator state m(t) evolves continuously:
         tau_m * dm/dt = -m + R_phi(z(t))
  2. STRICT A (Zero task-loss / zero task-label leakage at runtime):
     Regulator input z(t) consists EXCLUSIVELY of self-supervised internal proxies + costs:
         z_0 = log(1 + ema_e2)            (local internal self-prediction error energy)
         z_1 = d(ema_e2)/dt               (surprise / regime-change derivative!)
         z_2 = active_fraction(phi(x))    (instantaneous active subspace cost)
         z_3 = mean_Omega                 (average synaptic stiffness / consolidation level)
         z_4 = weight_flux                (recent rate of synaptic change)
     NO task loss l_T, NO task ID, NO boundary notification enters R_phi!
  3. Continuous outputs m(t) modulate ONLY continuous physical quantities (no structural primitives):
         eta_w(m)         in [0.10, 1.40]  (plasticity gain)
         kappa_omega(m)   in [10.0, 400.0] (consolidation stiffness gain)
         gamma_unlearn(m) in [0.5, 12.0]   (contradiction melting rate)
         eta_l(m)         in [0.02, 0.50]  (lateral decorrelation rate)
  4. Developmental Co-Evolution -> SEAL -> Out-of-Distribution Test:
     - Developmental environments (DEV):
         * Dev-1: Continual non-overlapping regimes (A -> B -> re-eval A)
         * Dev-2: Contradictory regime shift (A -> A_neg -> eval A_neg)
         * Dev-3: Noisy regime (A + observation noise -> B + noise -> re-eval A)
       Optimize phi (a compact 2-layer continuous MLP, ~44 params) using evolutionary search
       (CEM / NES) on DEV tasks, trading off retention + adaptation + rewrite + active cost.
     - SEAL phi: freeze phi permanently!
     - Test on COMPLETELY UNSEEN OOD environments (never seen during development):
         * OOD-1: 3-task continual sequence with UNSEEN frequencies (w=0.40 -> 1.35 -> 2.30)
                  and UNSEEN nonlinearities!
         * OOD-2: Unseen frequency contradiction rewrite (X -> X_neg) at different amplitude!
         * OOD-3: High-noise continual shift (2.5x noise, unseen frequencies)!
     - Baselines (fairly tuned on DEV with the EXACT same evolutionary search budget!):
         * Best Fixed-Constant Regulator (constant eta_w, kappa, gamma_unlearn, eta_l found on DEV)
         * Default hand-set SORC params (from P4)
     - Kill criterion: Sealed dynamic Strict-A R_phi MUST beat BOTH default SORC AND the
       DEV-optimized best fixed-constant baseline on UNSEEN OOD tasks!
       (Prevents repeating the G2 mistake where dynamic growth added 0% over fixed params!)
"""

from __future__ import annotations

import json
import os
import time
import numpy as np

from sorc_core import SORCMedium, SORCParams, phi
from p4_transfer_and_excitable import build_sorc_bulk

OUT = os.environ.get("P5_OUT", "experiments/sorc/results_p5_symbiotic_regulator.json")


def gen_stream(spec: str, t: float, rng_noise: np.random.Generator | None = None, noise_std: float = 0.0):
    """Unified continuous task streams (DEV family vs strictly UNSEEN OOD family)."""
    if spec == "dev_A":
        c0, c1 = 0.85 * np.sin(0.55 * t), 0.85 * np.cos(0.55 * t)
        y0 = 0.70 * np.sin(0.55 * t + 0.9) + 0.25 * c0 * c1
        y1 = 0.70 * np.cos(0.55 * t - 0.5) - 0.25 * (c0 * c0 - c1 * c1)
    elif spec == "dev_B":
        c0, c1 = 0.85 * np.sin(1.90 * t), -0.85 * np.cos(1.90 * t)
        y0 = -0.65 * np.cos(1.90 * t + 0.4) + 0.30 * (c0 * c0 - 0.35)
        y1 = 0.65 * np.sin(1.90 * t + 1.1) - 0.30 * c0 * c1
    elif spec == "dev_A_neg":
        c, y = gen_stream("dev_A", t)
        return c, -y
    # ---- STRICTLY UNSEEN OOD FAMILY (new freqs, new amplitudes, new nonlinearities) ----
    elif spec == "ood_1":
        c0, c1 = 0.75 * np.sin(0.42 * t + 0.3), 0.75 * np.cos(0.42 * t - 0.2)
        y0 = 0.65 * np.cos(0.42 * t + 1.1) + 0.30 * (c0 ** 3)
        y1 = -0.65 * np.sin(0.42 * t - 0.6) + 0.25 * c0 * c1
    elif spec == "ood_2":
        c0, c1 = 0.90 * np.sin(1.32 * t), 0.90 * np.cos(1.32 * t + 0.5)
        y0 = -0.60 * np.sin(1.32 * t - 0.9) + 0.25 * (c1 * c1 - 0.4)
        y1 = 0.60 * np.cos(1.32 * t + 0.7) - 0.25 * c0 * c1
    elif spec == "ood_3":
        c0, c1 = 0.80 * np.sin(2.35 * t), -0.80 * np.cos(2.35 * t)
        y0 = 0.65 * np.sin(2.35 * t + 1.3) - 0.25 * (c0 * c0 - c1 * c1)
        y1 = -0.65 * np.cos(2.35 * t - 0.4) + 0.30 * c0 * c1
    elif spec == "ood_1_neg":
        c, y = gen_stream("ood_1", t)
        return c, -y
    else:
        raise ValueError(spec)

    c = np.array([c0, c1], dtype=np.float64)
    y = np.array([y0, y1], dtype=np.float64)
    if noise_std > 0.0 and rng_noise is not None:
        c = c + rng_noise.normal(0.0, noise_std, size=2)
        y = y + rng_noise.normal(0.0, noise_std, size=2)
    return c, y


class SymbioticRegulator:
    """Strict-A continuous-time symbiotic regulator R_phi: z(t) -> continuous modulations m(t).

    Parameter vector `theta` either encodes:
      - `mode="constant"`: 4 raw biases (constant modulation ignoring z(t), fair fixed-param control)
      - `mode="dynamic"`: linear+tanh continuous feedback over 5 Strict-A self-supervised proxies
                          (4 x 6 = 24 params: weight matrix W_r (4, 5) + bias b_r (4,))
    """

    def __init__(self, theta: np.ndarray, mode: str = "dynamic", tau_m: float = 1.2) -> None:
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

        # Running internal self-supervised proxy traces (Strict A!)
        self.ema_e2_fast = 0.1
        self.ema_e2_slow = 0.1
        self.prev_W_norm = None

    def reset_state(self) -> None:
        self.m = np.zeros(4, dtype=np.float64)
        self.ema_e2_fast = 0.1
        self.ema_e2_slow = 0.1
        self.prev_W_norm = None

    def step_and_mod(self, dt: float, medium: SORCMedium, bulk_sites: np.ndarray) -> dict:
        """Compute Strict-A proxies z(t) from internal state only and advance dm/dt."""
        # Proxy 0 & 1: local self-prediction error energy & surprise derivative (NO external task loss!)
        e2_now = float(np.mean(medium.e * medium.e))
        self.ema_e2_fast += (dt / 0.35) * (e2_now - self.ema_e2_fast)
        self.ema_e2_slow += (dt / 3.0) * (e2_now - self.ema_e2_slow)
        z0 = np.log1p(15.0 * self.ema_e2_fast) - 0.5
        z1 = np.tanh(5.0 * (self.ema_e2_fast - self.ema_e2_slow) / (self.ema_e2_slow + 0.02))

        # Proxy 2: active fraction cost (strictly internal!)
        px_b = phi(medium.x[bulk_sites], medium.exc_th[bulk_sites])
        e_act = px_b * px_b
        s1 = float(np.sum(e_act))
        s2 = float(np.sum(e_act * e_act))
        act_frac = (s1 * s1) / (len(e_act) * s2 + 1e-12) if s2 > 1e-12 else 0.0
        z2 = act_frac - 0.25

        # Proxy 3: average synaptic consolidation stiffness
        mean_om = float(np.mean(medium.Omega[medium.mask > 0]))
        z3 = mean_om - 0.25

        # Proxy 4: recent weight flux proxy
        wn = float(np.linalg.norm(medium.W))
        flux = 0.0 if self.prev_W_norm is None else abs(wn - self.prev_W_norm) / max(dt, 1e-6)
        self.prev_W_norm = wn
        z4 = np.tanh(0.5 * flux) - 0.2

        z = np.array([z0, z1, z2, z3, z4], dtype=np.float64)
        drive = np.tanh(self.W @ z + self.b) if self.mode == "dynamic" else np.tanh(self.b)
        self.m = self.m + (dt / self.tau_m) * (-self.m + drive)

        # Map continuous m in (-1, 1)^4 to continuous physical rates (log-linear ranges)
        eta_w = float(0.45 * np.exp(1.15 * self.m[0]))            # ~ [0.14, 1.42]
        kappa = float(120.0 * np.exp(1.40 * self.m[1]))           # ~ [30, 485]
        gamma_unlearn = float(4.0 * np.exp(1.20 * self.m[2]))     # ~ [1.2, 13.3]
        eta_l = float(0.14 * np.exp(1.00 * self.m[3]))            # ~ [0.05, 0.38]
        return {
            "eta_w": eta_w,
            "kappa_omega": kappa,
            "gamma_unlearn": gamma_unlearn,
            "eta_l": eta_l,
        }


def run_stream_phase(
    m: SORCMedium,
    reg: SymbioticRegulator | None,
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
            if reg is not None and (s % 4 == 0):
                mod = reg.step_and_mod(dt * 4.0, m, bulk)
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


def eval_dev_suite(theta: np.ndarray, mode: str, seed: int = 0) -> float:
    """Developmental fitness combining:
      (1) Continual retention A->B (mean of A1 & B1)
      (2) Soft contradiction rewrite A->A_neg (fast rewrite budget 1200 steps)
      (3) Noisy continual A->B (noise_std=0.18)
    """
    dt = 0.025
    reg = SymbioticRegulator(theta, mode=mode)

    # Scenario 1: clean continual A -> B
    m1, ins, outs, bulk = build_sorc_bulk(n_bulk=64, exc_th=0.55, zeta=0.10, kappa=200.0, seed=seed)
    reg.reset_state()
    run_stream_phase(m1, reg, "dev_A", 1400, dt, ins, outs, bulk, train=True)
    # Branch for contradiction rewrite (short budget 1100 steps -> rewards rapid surprise-triggered melting!)
    m_rew = m1.clone()
    reg_rew = SymbioticRegulator(theta, mode=mode)
    reg_rew.m = reg.m.copy()
    reg_rew.ema_e2_fast = reg.ema_e2_fast
    reg_rew.ema_e2_slow = reg.ema_e2_slow
    run_stream_phase(m_rew, reg_rew, "dev_A_neg", 1100, dt, ins, outs, bulk, train=True)
    mse_rew = run_stream_phase(m_rew, None, "dev_A_neg", 420, dt, ins, outs, bulk, train=False)

    # Continue Scenario 1 with B
    run_stream_phase(m1, reg, "dev_B", 1400, dt, ins, outs, bulk, train=True)
    mse_A1 = run_stream_phase(m1.clone(), None, "dev_A", 420, dt, ins, outs, bulk, train=False)
    mse_B1 = run_stream_phase(m1.clone(), None, "dev_B", 420, dt, ins, outs, bulk, train=False)

    # Scenario 2: noisy continual A -> B (tests noise robustness of regulator)
    m2, ins, outs, bulk = build_sorc_bulk(n_bulk=64, exc_th=0.55, zeta=0.10, kappa=200.0, seed=seed + 31)
    reg.reset_state()
    run_stream_phase(m2, reg, "dev_A", 1400, dt, ins, outs, bulk, train=True, noise_std=0.18, seed_noise=101)
    run_stream_phase(m2, reg, "dev_B", 1400, dt, ins, outs, bulk, train=True, noise_std=0.18, seed_noise=202)
    mse_nA = run_stream_phase(m2.clone(), None, "dev_A", 420, dt, ins, outs, bulk, train=False)
    mse_nB = run_stream_phase(m2.clone(), None, "dev_B", 420, dt, ins, outs, bulk, train=False)

    return float(0.40 * (0.5 * (mse_A1 + mse_B1)) + 0.35 * mse_rew + 0.25 * (0.5 * (mse_nA + mse_nB)))


def eval_ood_suite(theta: np.ndarray | None, mode: str, seeds=(10, 11, 12, 13, 14)) -> dict:
    """Strictly UNSEEN OOD evaluation after SEALING phi (no parameter updates to phi!)."""
    dt = 0.025
    rows = []
    for s in seeds:
        reg = None if theta is None else SymbioticRegulator(theta, mode=mode)

        # OOD-1: 3-task unseen frequency continual sequence (ood_1 -> ood_2 -> ood_3)
        m1, ins, outs, bulk = build_sorc_bulk(n_bulk=80, exc_th=0.55, zeta=0.10, kappa=200.0, seed=s)
        if reg is not None:
            reg.reset_state()
        run_stream_phase(m1, reg, "ood_1", 1800, dt, ins, outs, bulk, train=True)

        # OOD-2: Unseen contradiction rewrite (ood_1 -> ood_1_neg in 1100 steps)
        m_rew = m1.clone()
        reg_rew = None
        if reg is not None:
            reg_rew = SymbioticRegulator(theta, mode=mode)
            reg_rew.m = reg.m.copy()
            reg_rew.ema_e2_fast = reg.ema_e2_fast
            reg_rew.ema_e2_slow = reg.ema_e2_slow
        run_stream_phase(m_rew, reg_rew, "ood_1_neg", 1100, dt, ins, outs, bulk, train=True)
        ood_rew = run_stream_phase(m_rew, None, "ood_1_neg", 500, dt, ins, outs, bulk, train=False)

        # Continue OOD-1: learn ood_2 then ood_3
        run_stream_phase(m1, reg, "ood_2", 1800, dt, ins, outs, bulk, train=True)
        run_stream_phase(m1, reg, "ood_3", 1800, dt, ins, outs, bulk, train=True)
        o1 = run_stream_phase(m1.clone(), None, "ood_1", 500, dt, ins, outs, bulk, train=False)
        o2 = run_stream_phase(m1.clone(), None, "ood_2", 500, dt, ins, outs, bulk, train=False)
        o3 = run_stream_phase(m1.clone(), None, "ood_3", 500, dt, ins, outs, bulk, train=False)
        ood_3task = (o1 + o2 + o3) / 3.0

        # OOD-3: High-noise (0.30) unseen 2-task continual shift (ood_1 -> ood_3)
        m3, ins, outs, bulk = build_sorc_bulk(n_bulk=80, exc_th=0.55, zeta=0.10, kappa=200.0, seed=s + 50)
        if reg is not None:
            reg.reset_state()
        run_stream_phase(m3, reg, "ood_1", 1600, dt, ins, outs, bulk, train=True, noise_std=0.30, seed_noise=s + 300)
        run_stream_phase(m3, reg, "ood_3", 1600, dt, ins, outs, bulk, train=True, noise_std=0.30, seed_noise=s + 400)
        n1 = run_stream_phase(m3.clone(), None, "ood_1", 500, dt, ins, outs, bulk, train=False)
        n3 = run_stream_phase(m3.clone(), None, "ood_3", 500, dt, ins, outs, bulk, train=False)
        ood_noisy = 0.5 * (n1 + n3)

        composite = 0.40 * ood_3task + 0.35 * ood_rew + 0.25 * ood_noisy
        rows.append({
            "ood_3task_mean": ood_3task,
            "ood_1": o1, "ood_2": o2, "ood_3": o3,
            "ood_rewrite": ood_rew,
            "ood_noisy_mean": ood_noisy,
            "ood_composite": composite,
        })

    mean_d = {k: float(np.mean([r[k] for r in rows])) for k in rows[0].keys()}
    std_d = {k: float(np.std([r[k] for r in rows])) for k in rows[0].keys()}
    return {"mean": mean_d, "std": std_d, "seeds": rows}


def optimize_cem(mode: str, n_dim: int, n_gens: int = 8, pop: int = 16, elite: int = 4, seed: int = 7) -> tuple[np.ndarray, float]:
    """Developmental evolutionary search (Cross-Entropy Method) for regulator parameters phi."""
    rng = np.random.default_rng(seed)
    mu = np.zeros(n_dim, dtype=np.float64)
    sigma = np.full(n_dim, 0.75, dtype=np.float64)
    best_theta = mu.copy()
    best_loss = 1e9

    for g in range(n_gens):
        cands = [mu + sigma * rng.normal(size=n_dim) for _ in range(pop)]
        if g > 0:
            cands[0] = best_theta.copy()
        losses = []
        for th in cands:
            # Evaluate on rotating dev seed for robustness
            l = eval_dev_suite(th, mode=mode, seed=g % 2)
            losses.append(l)
            if l < best_loss:
                best_loss = l
                best_theta = th.copy()
        order = np.argsort(losses)
        elites = np.stack([cands[i] for i in order[:elite]])
        mu = np.mean(elites, axis=0)
        sigma = np.maximum(np.std(elites, axis=0), 0.12)
        print(f"[DEV CEM {mode:8s}] gen={g} best_dev={best_loss:.4f} gen_min={losses[order[0]]:.4f}", flush=True)
    return best_theta, float(best_loss)


def main() -> None:
    t0 = time.time()
    # 1. Developmental co-evolution for BOTH constant-regulator baseline and dynamic Strict-A R_phi
    #    with IDENTICAL evolutionary budget so the comparison is 100% fair!
    theta_const, dev_const = optimize_cem("constant", n_dim=4, n_gens=7, pop=14, elite=4, seed=7)
    theta_dyn, dev_dyn = optimize_cem("dynamic", n_dim=24, n_gens=7, pop=14, elite=4, seed=19)

    # 2. SEAL phi and evaluate on 5 unseen OOD seeds
    ood_default = eval_ood_suite(None, mode="default")
    ood_const = eval_ood_suite(theta_const, mode="constant")
    ood_dyn = eval_ood_suite(theta_dyn, mode="dynamic")

    for name, d in [("default_handset", ood_default), ("dev_tuned_constant", ood_const), ("sealed_strictA_dynamic", ood_dyn)]:
        m = d["mean"]
        print(
            f"[OOD SEALED] {name:22s} | 3task={m['ood_3task_mean']:.4f} (o1={m['ood_1']:.4f} o2={m['ood_2']:.4f} o3={m['ood_3']:.4f}) | "
            f"rewrite={m['ood_rewrite']:.4f} | noisy={m['ood_noisy_mean']:.4f} | composite={m['ood_composite']:.4f}",
            flush=True,
        )

    # Paired seed wins of dynamic vs constant
    dyn_wins_vs_const = sum(
        1 for rd, rc in zip(ood_dyn["seeds"], ood_const["seeds"])
        if rd["ood_composite"] < rc["ood_composite"]
    )
    dyn_wins_vs_default = sum(
        1 for rd, r0 in zip(ood_dyn["seeds"], ood_default["seeds"])
        if rd["ood_composite"] < r0["ood_composite"]
    )

    verdict = {
        "dev_dynamic_beats_constant": dev_dyn < dev_const,
        "ood_dynamic_beats_default": ood_dyn["mean"]["ood_composite"] < ood_default["mean"]["ood_composite"],
        "ood_dynamic_beats_dev_tuned_constant": ood_dyn["mean"]["ood_composite"] < ood_const["mean"]["ood_composite"],
        "ood_seed_wins_vs_constant": f"{dyn_wins_vs_const}/5",
        "ood_seed_wins_vs_default": f"{dyn_wins_vs_default}/5",
    }

    res = {
        "meta": {"script": __file__, "wall": time.time() - t0},
        "dev_best_loss": {"constant": dev_const, "dynamic": dev_dyn},
        "sealed_params": {"constant": theta_const.tolist(), "dynamic": theta_dyn.tolist()},
        "ood_results": {
            "default_handset": ood_default,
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
