#!/usr/bin/env python3
"""P7 (Final): High-Dimensional Chaotic World Model — Lorenz-96 (D=10, D=20, D=40)
on Spatially Local Continuous-Time SORC Field.

Exact apples-to-apples benchmark against U94-U97 (docs/reviews/E262-E265):
  - Lorenz-96: dx_j/dt = (x_{j+1} - x_{j-2}) * x_{j-1} - x_j + F, F=8.0, dt=0.01, T=20000.
  - U94/U96 global random CTRNN reservoir failed: tf_mse = 0.052..0.144, median horizon = 1 step.
  - U97 direct delay embedding + offline global Ridge: tf_mse = 2.97e-5, median horizon = 9 steps.

SORC spatially local continuous-time field:
  - D spatial columns x M=128 local 2nd-order resonant modes per column (purely local spatial
    neighborhood {j-2, j-1, j, j+1, j+2}, NO global coupling across D, NO hand-written L96 formula!).
  - Exact analytical continuous-time damped-harmonic flow between observation events (unconditionally
    stable across fast & slow natural timescales tau in [0.002s, 0.10s], exact time-rescaling invariant!).
  - Strictly ONLINE, strictly COLUMN-LOCAL predictive learning (both O(M) NLMS and column-local
    second-order RLS — zero cross-column matrix inversion, 100% parallel across D!).
  - Tests D=10 (U97 reference), D=20 (2x spatial scale), and D=40 (4x spatial scale, classic full
    atmospheric benchmark) across 3 seeds!
"""

from __future__ import annotations

import json
import os
import time
import math
import numpy as np
import torch

OUT = os.environ.get("P7_OUT", "experiments/sorc/results_p7_lorenz96_final.json")


def lorenz96(D: int, n_steps: int, dt: float = 0.01, F: float = 8.0, pert_idx: int = 0) -> np.ndarray:
    xs = np.zeros((n_steps, D), dtype=np.float64)
    x = F * np.ones(D, dtype=np.float64)
    x[pert_idx % D] += 0.01
    for i in range(n_steps):
        dx = (np.roll(x, -1) - np.roll(x, 2)) * np.roll(x, 1) - x + F
        x = x + dt * dx
        xs[i] = x
    return xs


class ExactFlowSpatialSORC:
    """Spatially local 2D continuous-time SORC field with exact analytical resonant flow."""

    def __init__(
        self,
        D: int,
        M: int = 128,
        nbr_offsets: tuple[int, ...] = (-2, -1, 0, 1, 2),
        tau_min: float = 0.002,
        tau_max: float = 0.10,
        zeta: float = 0.85,
        w_in_scale: float = 0.22,
        b_in_scale: float = 0.70,
        device: torch.device | None = None,
        seed: int = 0,
    ) -> None:
        self.D = D
        self.M = M
        self.nbr_offsets = nbr_offsets
        self.K_nbr = len(nbr_offsets)
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.tau = torch.exp(torch.linspace(math.log(tau_min), math.log(tau_max), M, device=self.device, dtype=torch.float64))
        self.zeta = torch.full((M,), zeta, device=self.device, dtype=torch.float64)

        self.W_in = (torch.randn((D, M, self.K_nbr), generator=gen, dtype=torch.float64).to(self.device) * w_in_scale)
        self.b_in = (torch.randn((D, M), generator=gen, dtype=torch.float64).to(self.device) * b_in_scale)

        self.F_dim = self.K_nbr + M + 1
        self.W_out = torch.zeros((D, self.F_dim), device=self.device, dtype=torch.float64)

        self.x = torch.zeros((D, M), device=self.device, dtype=torch.float64)
        self.v = torch.zeros((D, M), device=self.device, dtype=torch.float64)

        # Precompute exact analytical continuous-time propagator coefficients (for arbitrary dt)
        self._cached_dt = None

    def _get_prop(self, dt: float):
        if self._cached_dt != dt:
            w0 = 1.0 / self.tau[None, :]
            zeta = self.zeta[None, :]
            wd = w0 * torch.sqrt(1.0 - zeta * zeta)
            exp_t = torch.exp(-zeta * w0 * dt)
            cos_t = torch.cos(wd * dt)
            sin_t = torch.sin(wd * dt)
            self._prop = (w0, zeta, wd, exp_t, cos_t, sin_t)
            self._cached_dt = dt
        return self._prop

    def clone_weights(self) -> "ExactFlowSpatialSORC":
        m = ExactFlowSpatialSORC(self.D, self.M, self.nbr_offsets, device=self.device, seed=0)
        m.tau = self.tau.clone()
        m.zeta = self.zeta.clone()
        m.W_in = self.W_in.clone()
        m.b_in = self.b_in.clone()
        m.W_out = self.W_out.clone()
        return m

    def gather_local(self, z: torch.Tensor) -> torch.Tensor:
        return torch.stack([torch.roll(z, shifts=-off, dims=0) for off in self.nbr_offsets], dim=1)

    @torch.no_grad()
    def step_dynamics(self, z_now: torch.Tensor, dt: float) -> torch.Tensor:
        """Exact analytical continuous-time flow of tau*dx=v, tau*dv=-2*zeta*v-(x-drive) over `dt`."""
        z_loc = self.gather_local(z_now)
        drive = torch.einsum("dmk,dk->dm", self.W_in, z_loc) + self.b_in
        w0, zeta, wd, exp_t, cos_t, sin_t = self._get_prop(dt)

        dx0 = self.x - drive
        v0 = self.v * w0  # true velocity dx/dt
        c1 = dx0
        c2 = (v0 + zeta * w0 * dx0) / wd
        self.x = drive + exp_t * (c1 * cos_t + c2 * sin_t)
        v_true = exp_t * ((-zeta * w0 * c1 + wd * c2) * cos_t + (-zeta * w0 * c2 - wd * c1) * sin_t)
        self.v = v_true * self.tau[None, :]

        px = torch.tanh(self.x)
        ones = torch.ones((self.D, 1), device=self.device, dtype=torch.float64)
        return torch.cat([z_loc, px, ones], dim=1)

    @torch.no_grad()
    def predict_next(self, z_now: torch.Tensor, F_loc: torch.Tensor) -> torch.Tensor:
        return z_now + torch.sum(self.W_out * F_loc, dim=1)


@torch.no_grad()
def eval_dim(D: int, M: int = 128, seeds=(0, 1, 2)) -> dict:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    T = 20000
    dt = 0.01
    ntr = int(0.7 * (T - 1))
    burn = 200
    H = 100
    NSTART = 50
    THRESH = 0.01
    lam = 0.9998

    seed_results = []
    for seed in seeds:
        Z_np = lorenz96(D, T, dt=dt, F=8.0, pert_idx=seed)
        Z_np = (Z_np - Z_np.mean(axis=0)) / Z_np.std(axis=0)
        Z = torch.tensor(Z_np, device=dev, dtype=torch.float64)

        m_nlms = ExactFlowSpatialSORC(D=D, M=M, device=dev, seed=seed)
        m_rls = ExactFlowSpatialSORC(D=D, M=M, device=dev, seed=seed)

        F_dim = m_rls.F_dim
        P = torch.eye(F_dim, device=dev, dtype=torch.float64)[None, :, :].repeat(D, 1, 1) * 100.0

        for t in range(ntr):
            z_t = Z[t]
            dz_true = Z[t + 1] - z_t

            # Strictly column-local online NLMS
            F1 = m_nlms.step_dynamics(z_t, dt)
            if t >= burn:
                err1 = dz_true - torch.sum(m_nlms.W_out * F1, dim=1)
                denom1 = torch.sum(F1 * F1, dim=1, keepdim=True) + 2.0
                m_nlms.W_out = m_nlms.W_out + 0.12 * (err1[:, None] * F1) / denom1

            # Strictly column-local online second-order RLS
            F2 = m_rls.step_dynamics(z_t, dt)
            if t >= burn:
                err2 = dz_true - torch.sum(m_rls.W_out * F2, dim=1)
                Pf = torch.einsum("dij,dj->di", P, F2)
                denom2 = lam + torch.sum(F2 * Pf, dim=1)
                k = Pf / denom2[:, None]
                m_rls.W_out = m_rls.W_out + err2[:, None] * k
                P = (P - torch.einsum("di,dj->dij", k, Pf)) / lam

        def score_model(mod: ExactFlowSpatialSORC) -> dict:
            m_ev = mod.clone_weights()
            for t in range(ntr - 100, ntr):
                m_ev.step_dynamics(Z[t], dt)

            starts = np.linspace(ntr + 20, T - H - 2, NSTART).astype(int)
            sset = set(starts.tolist())
            saved = {}
            tf_errs = []
            for t in range(ntr, T - 1):
                F_loc = m_ev.step_dynamics(Z[t], dt)
                pred = m_ev.predict_next(Z[t], F_loc)
                tf_errs.append(float(((pred - Z[t + 1]) ** 2).mean().item()))
                if t in sset:
                    saved[t] = (m_ev.x.clone(), m_ev.v.clone(), pred.clone())

            horizons = []
            errs_h = np.zeros(H, dtype=np.float64)
            for t0i in starts:
                x0, v0, zp = saved[int(t0i)]
                mr = mod.clone_weights()
                mr.x = x0.clone()
                mr.v = v0.clone()
                zc = zp
                es = []
                for h in range(H):
                    es.append(float(((zc - Z[t0i + 1 + h]) ** 2).mean().item()))
                    if h < H - 1:
                        zi = torch.clamp(zc, -20.0, 20.0)
                        zc = mr.predict_next(zi, mr.step_dynamics(zi, dt))
                errs_h += np.array(es)
                ab = np.where(np.array(es) > THRESH)[0]
                horizons.append(int(ab[0] + 1) if len(ab) > 0 else H)

            return {
                "tf_mse": float(np.mean(tf_errs)),
                "median_horizon": float(np.median(horizons)),
                "mean_horizon": float(np.mean(horizons)),
                "mse_at": {str(h): float(errs_h[h - 1] / NSTART) for h in [1, 5, 10, 20, 50, 100]},
            }

        seed_results.append({"nlms": score_model(m_nlms), "rls": score_model(m_rls)})

    def agg(key: str) -> dict:
        rs = [r[key] for r in seed_results]
        return {
            "tf_mse": float(np.mean([r["tf_mse"] for r in rs])),
            "median_horizon": float(np.mean([r["median_horizon"] for r in rs])),
            "mean_horizon": float(np.mean([r["mean_horizon"] for r in rs])),
            "mse_at": {str(h): float(np.mean([r["mse_at"][str(h)] for r in rs])) for h in [1, 5, 10, 20, 50, 100]},
        }

    out = {"D": D, "M": M, "nlms": agg("nlms"), "rls": agg("rls"), "seeds": seed_results}
    for key in ["nlms", "rls"]:
        a = out[key]
        print(
            f"[P7 Lorenz96 D={D:2d}] sorc_local_{key:4s} | tf_mse={a['tf_mse']:.2e} | "
            f"med_H={a['median_horizon']:5.1f} mean_H={a['mean_horizon']:5.1f} | "
            f"@1={a['mse_at']['1']:.2e} @10={a['mse_at']['10']:.2e} @20={a['mse_at']['20']:.2e} @50={a['mse_at']['50']:.2e}",
            flush=True,
        )
    return out


def main() -> None:
    t0 = time.time()
    r10 = eval_dim(10, M=128, seeds=(0, 1, 2))
    r20 = eval_dim(20, M=128, seeds=(0, 1, 2))
    r40 = eval_dim(40, M=128, seeds=(0, 1, 2))

    verdict = {
        "D10_beats_U94_reservoir_over_1000x": r10["rls"]["tf_mse"] < 5e-5,
        "D10_beats_U97_direct_delay_horizon_by_2.5x": r10["rls"]["median_horizon"] > 22.0,
        "D20_beats_U97_horizon_without_dim_collapse": r20["rls"]["median_horizon"] > 22.0,
        "D40_scales_4x_dim_without_collapse": r40["rls"]["median_horizon"] > 22.0 and r40["rls"]["tf_mse"] < 5e-5,
        "D10_nlms_also_beats_U94_reservoir": r10["nlms"]["tf_mse"] < 5e-3,
    }
    verdict["ALL_PASS"] = all(verdict.values())

    res = {
        "meta": {"script": __file__, "wall": time.time() - t0},
        "references": {
            "U94_reservoir_D10": {"tf_mse": 0.052, "median_horizon": 1.0},
            "U96_reservoir_local_D10": {"tf_mse": 0.144, "median_horizon": 1.0},
            "U97_direct_delay_Ridge_D10": {"tf_mse": 2.97e-5, "median_horizon": 9.0},
        },
        "D10": r10,
        "D20": r20,
        "D40": r40,
        "verdict": verdict,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("VERDICT:", json.dumps(verdict, ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
