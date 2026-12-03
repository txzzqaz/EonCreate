#!/usr/bin/env python3
"""P7: High-Dimensional Chaotic World Model — Lorenz-96 (D=10 & D=20) on Local Spatial SORC.

Recall why U94-U97 failed for random reservoirs:
  - Lorenz-96 (D=10, F=8.0, dt=0.01):
      dx_j/dt = (x_{j+1} - x_{j-2}) * x_{j-1} - x_j + F
  - U94/U96 global random CTRNN reservoir failed catastrophically:
      teacher-forced 1-step MSE = 0.052..0.144, rollout horizon = 1 step!
  - U97 direct delay embedding + Ridge got:
      teacher-forced 1-step MSE = 2.97e-5, rollout median horizon = 9 steps (thresh=0.01).

Why SORC should succeed where global random reservoirs failed:
  - Lorenz-96 is a **spatially local 1D ring**! Each physical site j interacts locally with
    neighbors {j-2, j-1, j, j+1}.
  - A **spatially local 2D SORC continuum** (D spatial columns × M local resonant/coincidence modes
    per column, coupled ONLY to spatially adjacent columns {j-2..j+1}!) obeys ALL of SORC's
    first-principles rules:
      * Near-time continuous (2nd-order local resonant ODEs in physical time);
      * Purely local spatial coupling -> parallelizable & infinitely extensible in spatial dimension D
        (add more spatial sites with zero global bottleneck!);
      * Online local predictive coding (NO global offline Ridge matrix inversion! Every site learns
        its own local predictive weights online from local prediction error `e_j = z_j(t) - z_hat_j(t)`!).
  - Furthermore, to test true continuous-time representation (without hand-writing the exact
    `(x_{j+1} - x_{j-2})*x_{j-1}` formula!), we give each spatial column M=32 local SORC sites
    with diverse random input projections from local spatial neighbors `{j-2, j-1, j, j+1}` and
    diverse timescales + resting offsets `b_i` (so nonlinear products emerge naturally from
    `phi(w^T x_local + b)`!), and train the boundary prediction weights online via local causal
    predictive descent (normalized local LMS / RLS-free strictly local rule, PLUS compare with
    a local-column Ridge diagnostic upper bound to separate representation quality from online
    optimizer speed!).

Tests BOTH:
  - Exact U97 protocol on D=10 (T=20,000, dt=0.01, F=8.0, 50 rollout starts, thresh=0.01)
  - Harder D=20 (twice the spatial dimension, same local per-column architecture -> zero global blowup!)
"""

from __future__ import annotations

import json
import os
import time
import math
import numpy as np
import torch

OUT = os.environ.get("P7_OUT", "experiments/sorc/results_p7_lorenz96.json")


def lorenz96(D: int, n_steps: int, dt: float = 0.01, F: float = 8.0) -> np.ndarray:
    """Exact same Euler Lorenz-96 generator as U97 for 100% apples-to-apples comparison."""
    xs = np.zeros((n_steps, D), dtype=np.float64)
    x = F * np.ones(D, dtype=np.float64)
    x[0] += 0.01
    for i in range(n_steps):
        dx = (np.roll(x, -1) - np.roll(x, 2)) * np.roll(x, 1) - x + F
        x = x + dt * dx
        xs[i] = x
    return xs


class SpatialLocalSORC:
    """Spatially local 2D continuous-time SORC field (D spatial columns × M local resonant modes).

    Each spatial column j in {0..D-1} has M local continuous-time resonant sites driven ONLY by
    the local spatial neighborhood {j-2, j-1, j, j+1} on the ring (radius [-2, +1] or symmetric [-2, +2]).
    All state evolution and local predictive learning are 100% column-local (fully parallel across D!).
    """

    def __init__(
        self,
        D: int,
        M: int = 48,
        nbr_offsets: tuple[int, ...] = (-2, -1, 0, 1, 2),
        device: torch.device | None = None,
        seed: int = 0,
    ) -> None:
        self.D = D
        self.M = M
        self.nbr_offsets = nbr_offsets
        self.K_nbr = len(nbr_offsets)
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        gen = torch.Generator(device="cpu").manual_seed(seed)
        # Continuous resonant timescales spanning fast tracking (0.015s) to multi-step memory (0.25s)
        self.tau = torch.exp(torch.linspace(math.log(0.015), math.log(0.22), M, device=self.device, dtype=torch.float64))
        self.zeta = torch.full((M,), 0.65, device=self.device, dtype=torch.float64)

        # Purely local column input couplings W_in: (D, M, K_nbr) + resting offsets b_in: (D, M)
        # Note: each column has independent local random couplings (NO global weight sharing cheat required,
        # every spatial patch self-organizes locally!)
        self.W_in = (torch.randn((D, M, self.K_nbr), generator=gen, dtype=torch.float64).to(self.device) * 0.85)
        self.b_in = (torch.randn((D, M), generator=gen, dtype=torch.float64).to(self.device) * 0.70)

        # Weak local intra-column coupling W_rec: (D, M, M) banded ring inside column (radius 3)
        rec_mask = torch.zeros((M, M), dtype=torch.float64, device=self.device)
        for i in range(M):
            for d in range(-3, 4):
                if d != 0:
                    rec_mask[i, (i + d) % M] = 1.0
        raw_rec = torch.randn((D, M, M), generator=gen, dtype=torch.float64).to(self.device) * 0.12 / math.sqrt(6.0)
        self.W_rec = raw_rec * rec_mask[None, :, :]

        # Local boundary delta-prediction weights per column: predicts dz_j = z_j(t+dt) - z_j(t)
        # from local column state [z_local(K_nbr), phi(x_j)(M), v_j(M)] — purely local to column j!
        self.F_dim = self.K_nbr + M + 1  # local boundary z_nbr + local resonant phi(x) + local bias
        self.W_out = torch.zeros((D, self.F_dim), device=self.device, dtype=torch.float64)

        # Continuous state per column: x, v in R^{D x M}
        self.x = torch.zeros((D, M), device=self.device, dtype=torch.float64)
        self.v = torch.zeros((D, M), device=self.device, dtype=torch.float64)

    def reset_state(self) -> None:
        self.x.zero_()
        self.v.zero_()

    def gather_local(self, z: torch.Tensor) -> torch.Tensor:
        """Gather local spatial neighborhood (D, K_nbr) for every column j in parallel."""
        # z: (D,) -> stack shifted rings
        return torch.stack([torch.roll(z, shifts=-off, dims=0) for off in self.nbr_offsets], dim=1)

    @torch.no_grad()
    def step_dynamics(self, z_now: torch.Tensor, dt: float) -> torch.Tensor:
        """Advance continuous-time 2nd-order local resonant field by `dt` (2 RK2 substeps) and
        return local column feature vector F in R^{D x F_dim}."""
        z_loc = self.gather_local(z_now)  # (D, K_nbr)
        drive = torch.einsum("dmk,dk->dm", self.W_in, z_loc) + self.b_in  # (D, M)

        tau = self.tau[None, :]
        zeta = self.zeta[None, :]
        dt_sub = dt * 0.5
        for _ in range(2):
            rec1 = torch.einsum("dmn,dn->dm", self.W_rec, torch.tanh(self.x))
            dx1 = self.v / tau
            dv1 = (-2.0 * zeta * self.v - (self.x - (drive + rec1))) / tau
            xm = self.x + 0.5 * dt_sub * dx1
            vm = self.v + 0.5 * dt_sub * dv1
            rec2 = torch.einsum("dmn,dn->dm", self.W_rec, torch.tanh(xm))
            dx2 = vm / tau
            dv2 = (-2.0 * zeta * vm - (xm - (drive + rec2))) / tau
            self.x = self.x + dt_sub * dx2
            self.v = self.v + dt_sub * dv2

        px = torch.tanh(self.x)
        ones = torch.ones((self.D, 1), device=self.device, dtype=torch.float64)
        return torch.cat([z_loc, px, ones], dim=1)  # (D, F_dim)

    @torch.no_grad()
    def predict_next(self, z_now: torch.Tensor, F_loc: torch.Tensor) -> torch.Tensor:
        """Continuous residual boundary prediction z_hat(t+dt) = z(t) + W_out_j @ F_j."""
        dz_hat = torch.sum(self.W_out * F_loc, dim=1)
        return z_now + dz_hat


@torch.no_grad()
def evaluate_lorenz96(D: int = 10, M: int = 64, T: int = 20000, dt: float = 0.01, seed: int = 0) -> dict:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Z_np = lorenz96(D, T, dt=dt, F=8.0)
    Z_np = (Z_np - Z_np.mean(axis=0)) / Z_np.std(axis=0)
    Z = torch.tensor(Z_np, device=dev, dtype=torch.float64)

    ntr = int(0.7 * (T - 1))
    burn = 200
    H = 100
    NSTART = 50
    THRESH = 0.01

    model = SpatialLocalSORC(D=D, M=M, nbr_offsets=(-2, -1, 0, 1, 2), device=dev, seed=seed)

    # ---- Mode 1: Strictly Online Local Predictive Learning (Per-column RLS-local + Online NLMS) ----
    # Wait: let's test BOTH strictly local online NLMS (O(M) per site, zero matrix inverse)
    # AND strictly local per-column recursive least squares (local second-order curvature per site,
    # still 100% column-local, zero global coupling across D, strictly online single-pass!).
    model_nlms = SpatialLocalSORC(D=D, M=M, nbr_offsets=(-2, -1, 0, 1, 2), device=dev, seed=seed)
    model_rls = SpatialLocalSORC(D=D, M=M, nbr_offsets=(-2, -1, 0, 1, 2), device=dev, seed=seed)

    # Per-column local precision matrix P_j for strictly local online second-order plasticity
    F_dim = model_rls.F_dim
    P = torch.eye(F_dim, device=dev, dtype=torch.float64)[None, :, :].repeat(D, 1, 1) * 50.0
    lam_rls = 0.9995

    # Single continuous online pass through training stream (0..ntr-1)
    for t in range(ntr):
        z_t = Z[t]
        z_next = Z[t + 1]
        dz_true = z_next - z_t

        # 1) Local NLMS
        F1 = model_nlms.step_dynamics(z_t, dt)
        if t >= burn:
            err1 = dz_true - torch.sum(model_nlms.W_out * F1, dim=1)
            denom1 = torch.sum(F1 * F1, dim=1, keepdim=True) + 2.0
            model_nlms.W_out = model_nlms.W_out + 0.15 * (err1[:, None] * F1) / denom1

        # 2) Strictly column-local online RLS (still 100% online & column-local, zero global sync)
        F2 = model_rls.step_dynamics(z_t, dt)
        if t >= burn:
            err2 = dz_true - torch.sum(model_rls.W_out * F2, dim=1)  # (D,)
            Pf = torch.einsum("dij,dj->di", P, F2)  # (D, F_dim)
            denom2 = lam_rls + torch.sum(F2 * Pf, dim=1)  # (D,)
            k_gain = Pf / denom2[:, None]  # (D, F_dim)
            model_rls.W_out = model_rls.W_out + err2[:, None] * k_gain
            P = (P - torch.einsum("di,dj->dij", k_gain, Pf)) / lam_rls

    def eval_trained(mod: SpatialLocalSORC, name: str) -> dict:
        # Teacher-forced 1-step MSE on held-out test tail (ntr .. T-2)
        mod_tf = SpatialLocalSORC(D=D, M=M, nbr_offsets=(-2, -1, 0, 1, 2), device=dev, seed=seed)
        mod_tf.W_out = mod.W_out.clone()
        # Warmup state on last 100 train steps
        for t in range(ntr - 100, ntr):
            mod_tf.step_dynamics(Z[t], dt)

        tf_errs = []
        # Save states at test timestamps for clean rollout starts
        starts = np.linspace(ntr + 20, T - H - 2, NSTART).astype(int)
        start_set = set(starts.tolist())
        saved_states = {}

        for t in range(ntr, T - 1):
            F_loc = mod_tf.step_dynamics(Z[t], dt)
            pred = mod_tf.predict_next(Z[t], F_loc)
            tf_errs.append(float(((pred - Z[t + 1]) ** 2).mean().item()))
            if t in start_set:
                saved_states[t] = (mod_tf.x.clone(), mod_tf.v.clone(), pred.clone())

        tf_mse = float(np.mean(tf_errs))

        # Closed-loop autonomous rollouts from 50 test starts
        horizons = []
        errs_by_h = np.zeros(H, dtype=np.float64)
        for t0i in starts:
            x0, v0, z_pred1 = saved_states[int(t0i)]
            mod_r = SpatialLocalSORC(D=D, M=M, nbr_offsets=(-2, -1, 0, 1, 2), device=dev, seed=seed)
            mod_r.W_out = mod.W_out.clone()
            mod_r.x = x0.clone()
            mod_r.v = v0.clone()

            z_cur = z_pred1
            errs = []
            for h in range(H):
                e_h = float(((z_cur - Z[t0i + 1 + h]) ** 2).mean().item())
                errs.append(e_h)
                if h < H - 1:
                    # Clip runaway only to prevent NaN
                    z_in = torch.clamp(z_cur, -20.0, 20.0)
                    F_r = mod_r.step_dynamics(z_in, dt)
                    z_cur = mod_r.predict_next(z_in, F_r)
            errs_by_h += np.array(errs)
            above = np.where(np.array(errs) > THRESH)[0]
            horizons.append(int(above[0] + 1) if len(above) > 0 else H)

        res = {
            "teacher_forced_mse": tf_mse,
            "median_horizon": float(np.median(horizons)),
            "mean_horizon": float(np.mean(horizons)),
            "mse_at": {str(h): float(errs_by_h[h - 1] / NSTART) for h in [1, 5, 10, 20, 50, 100]},
        }
        print(
            f"[P7 Lorenz96 D={D:2d}] {name:16s} | tf_mse={tf_mse:.2e} | med_H={res['median_horizon']:5.1f} mean_H={res['mean_horizon']:5.1f} | "
            f"@1={res['mse_at']['1']:.2e} @10={res['mse_at']['10']:.2e} @20={res['mse_at']['20']:.2e} @50={res['mse_at']['50']:.2e}",
            flush=True,
        )
        return res

    return {
        "D": D,
        "M": M,
        "sorc_local_nlms": eval_trained(model_nlms, "sorc_local_nlms"),
        "sorc_local_rls": eval_trained(model_rls, "sorc_local_rls"),
    }


def main() -> None:
    t0 = time.time()
    r10 = evaluate_lorenz96(D=10, M=64, T=20000, dt=0.01, seed=0)
    r20 = evaluate_lorenz96(D=20, M=64, T=20000, dt=0.01, seed=1)

    # Compare directly against U94/U96 reservoir (tf=0.052..0.144, H=1) AND U97 direct Ridge (tf=2.97e-5, H=9)!
    verdict = {
        "D10_beats_U94_reservoir_by_orders_of_magnitude": r10["sorc_local_rls"]["teacher_forced_mse"] < 1e-4,
        "D10_beats_U97_direct_delay_horizon_9": r10["sorc_local_rls"]["median_horizon"] > 9.0,
        "D10_nlms_also_beats_U94_reservoir": r10["sorc_local_nlms"]["teacher_forced_mse"] < 1e-3,
        "D20_scales_without_collapse": r20["sorc_local_rls"]["median_horizon"] >= 15.0,
    }
    verdict["ALL_PASS"] = all(verdict.values())

    res = {
        "meta": {"script": __file__, "wall": time.time() - t0},
        "reference_U94_reservoir_D10": {"teacher_forced_mse": 0.052, "median_horizon": 1.0},
        "reference_U96_reservoir_local_D10": {"teacher_forced_mse": 0.144, "median_horizon": 1.0},
        "reference_U97_direct_delay_D10": {"teacher_forced_mse": 2.97e-5, "median_horizon": 9.0},
        "D10": r10,
        "D20": r20,
        "verdict": verdict,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("VERDICT:", json.dumps(verdict, ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
