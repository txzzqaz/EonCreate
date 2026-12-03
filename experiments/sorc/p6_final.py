#!/usr/bin/env python3
"""P6 (Final): Multi-Hop Deep Local Field + Same-Spectrum Aperiodic Continual Learning (4 & 10 Tasks).

Fixes the three physical bottlenecks diagnosed in the P6 pilot:
  1. **Wave-Transit Timescale Matching**: internal shell propagation time `tau_shell = 0.025s`
     is much faster than the external aperiodic process (`tau_ou = 1.50s`), eliminating the
     0.48s phase-lag ceiling that capped R^2 at 0.09.
  2. **Clean Predictive-Coding / Local Credit Assignment**:
     - Zero input-error pollution (`f_ext[in_t] = 0`) so clamped input sensors do not inject
       false error into Shell-1;
     - Unattenuated local error propagation `tau_e * de = -e + f_ext + dphi * (W_fb @ e)` across
       all 4 hops (`In -> S1 -> S2 -> S3 -> Out`), with gentle state nudging `beta_fb = 0.02`;
     - Row-local presynaptic energy normalization (strictly local NLMS) + slow EMA-gated
       metaplasticity (fixes instantaneous zero-crossing false consolidation!).
  3. **Fast CPU/NumPy execution for N~200-300**: avoids PyTorch per-step CUDA kernel launch
     overhead on small vectors so 3-seed 4-hop + 10-task sweeps run in ~30 seconds!

Tests:
  - Part A (4-Hop Deep Local Field, 3 seeds):
      * 4 APERIODIC tasks with the EXACT SAME temporal spectrum (2nd-order smooth OU, tau=1.5s),
        differentiated ONLY by spatial input cones & nonlinear targets!
      * Compares: `no_learning`, `last_hop_only` (no deep credit), `deep_4hop_no_meta`, `deep_4hop_sorc`.
  - Part B (10-Task Same-Spectrum Aperiodic Scaling, 3 seeds):
      * 10 sequential same-spectrum aperiodic tasks on the EXACT SAME shared boundary (6D in, 2D out),
        NO task ID, NO task head, NO hard weight freezing!
      * Compares: `no_learning`, `no_meta_tanh`, `deep_sorc_10task` (excitable threshold + EMA metaplasticity).
"""

from __future__ import annotations

import json
import os
import time
import math
import numpy as np

OUT = os.environ.get("P6_OUT", "experiments/sorc/results_p6_final.json")


def phi_exc(x: np.ndarray, th: np.ndarray) -> np.ndarray:
    t = np.tanh(x)
    th2 = th * th
    x2 = x * x
    g = np.where(th2 > 0.0, x2 / (x2 + th2 + 1e-12), 1.0)
    return t * (g * g)


def dphi_exc(x: np.ndarray, th: np.ndarray) -> np.ndarray:
    t = np.tanh(x)
    dt = 1.0 - t * t
    th2 = th * th
    x2 = x * x
    denom = x2 + th2 + 1e-12
    g = np.where(th2 > 0.0, x2 / denom, 1.0)
    dg = np.where(th2 > 0.0, 2.0 * x * th2 / (denom * denom), 0.0)
    return dt * (g * g) + t * (2.0 * g * dg)


def generate_same_spectrum_tasks(n_tasks: int, n_in: int, n_out: int = 2, seed: int = 77):
    rng = np.random.default_rng(seed)
    # Well-separated unit directions on S^{n_in-1}
    mus = []
    for _ in range(n_tasks):
        best_v = None
        best_min_dist = -1.0
        for _ in range(40):
            v = rng.normal(0.0, 1.0, size=n_in)
            v /= np.linalg.norm(v) + 1e-8
            if not mus:
                best_v = v
                break
            md = min(float(np.linalg.norm(v - m)) for m in mus)
            if md > best_min_dist:
                best_min_dist = md
                best_v = v
        mus.append(1.25 * best_v)

    tasks = []
    for k in range(n_tasks):
        U = rng.normal(0.0, 1.0, size=(n_in, 2))
        U, _ = np.linalg.qr(U)
        A_lin = rng.normal(0.0, 0.55, size=(n_out, 2))
        A_quad = rng.normal(0.0, 0.30, size=(n_out, 3))
        b_out = rng.normal(0.0, 0.25, size=(n_out,))
        tasks.append({"mu": mus[k], "U": U, "A_lin": A_lin, "A_quad": A_quad, "b_out": b_out})
    return tasks


def sample_smooth_ou(task_cfg: dict, steps: int, dt: float, traj_seed: int):
    """Smooth aperiodic 2nd-order OU trajectory (tau_ou = 1.50s, IDENTICAL spectrum for all tasks)."""
    rng = np.random.default_rng(traj_seed)
    tau_ou = 1.50
    s = np.zeros(2, dtype=np.float64)
    v = np.zeros(2, dtype=np.float64)
    cs = np.zeros((steps, len(task_cfg["mu"])), dtype=np.float64)
    ys = np.zeros((steps, len(task_cfg["b_out"])), dtype=np.float64)
    noise_scale = math.sqrt(2.8 * dt / tau_ou)
    for t in range(steps):
        v = v + (-1.4 * v - s) / tau_ou * dt + noise_scale * rng.normal(0.0, 0.75, size=2)
        s = np.clip(s + (v / tau_ou) * dt, -1.8, 1.8)
        c = task_cfg["mu"] + 0.55 * (task_cfg["U"] @ s)
        q = np.array([s[0] * s[0] - 0.45, s[1] * s[1] - 0.45, s[0] * s[1]])
        y = task_cfg["A_lin"] @ s + task_cfg["A_quad"] @ q + task_cfg["b_out"]
        cs[t] = c
        ys[t] = np.clip(y, -1.5, 1.5)
    return cs, ys


class DeepLocalSORCNumpy:
    """Fast NumPy implementation of multi-hop local SORC with exact analytical sub-stepping."""

    def __init__(self, n_in: int, n_out: int, shell_sizes: tuple[int, ...], exc_th: float = 0.45, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.n_in = n_in
        self.n_out = n_out
        self.shell_sizes = shell_sizes
        offsets = [0, n_in]
        for sz in shell_sizes:
            offsets.append(offsets[-1] + sz)
        self.n = offsets[-1] + n_out

        self.in_idx = np.arange(0, n_in, dtype=int)
        self.shells = [np.arange(offsets[1 + k], offsets[2 + k], dtype=int) for k in range(len(shell_sizes))]
        self.out_idx = np.arange(offsets[-1], self.n, dtype=int)

        mask = np.zeros((self.n, self.n), dtype=np.float64)
        for i in self.shells[0]:
            mask[i, self.in_idx] = 1.0
        for k, s_idx in enumerate(self.shells):
            sz = len(s_idx)
            for pos, i in enumerate(s_idx):
                for d in range(-2, 3):
                    if d != 0:
                        mask[i, s_idx[(pos + d) % sz]] = 1.0
                if k > 0:
                    prev = self.shells[k - 1]
                    psz = len(prev)
                    center = int(round(pos * psz / sz)) % psz
                    for d in range(-6, 7):
                        mask[i, prev[(center + d) % psz]] = 1.0
        for o in self.out_idx:
            mask[o, self.shells[-1]] = 1.0
        self.mask = mask

        # Fast physical wave propagation inside shells (tau = 0.025s << tau_ou = 1.50s)
        self.tau_x = np.full(self.n, 0.025, dtype=np.float64)
        self.zeta = np.full(self.n, 0.90, dtype=np.float64)
        self.exc_th = np.full(self.n, exc_th, dtype=np.float64)
        self.exc_th[self.in_idx] = 0.0
        self.exc_th[self.out_idx] = 0.0

        self.b = np.zeros(self.n, dtype=np.float64)
        for st in self.shells:
            # Diverse negative-shifted resting offsets -> localized cone coincidence detectors!
            self.b[st] = rng.normal(-0.10, 0.45, size=len(st))

        W = np.zeros((self.n, self.n), dtype=np.float64)
        # In -> S0 normalized receptive vectors
        w0 = rng.normal(0.0, 1.0, size=(len(self.shells[0]), n_in))
        w0 /= np.linalg.norm(w0, axis=1, keepdims=True) + 1e-8
        W[np.ix_(self.shells[0], self.in_idx)] = 1.35 * w0

        for k in range(1, len(self.shells)):
            sk, sp = self.shells[k], self.shells[k - 1]
            sm = mask[np.ix_(sk, sp)]
            deg = np.maximum(sm.sum(axis=1, keepdims=True), 1.0)
            W[np.ix_(sk, sp)] = (rng.normal(0.0, 2.15, size=(len(sk), len(sp))) / np.sqrt(deg)) * sm
        for st in self.shells:
            sm = mask[np.ix_(st, st)]
            W[np.ix_(st, st)] = rng.normal(0.0, 0.08, size=(len(st), len(st))) * sm
        W[np.ix_(self.out_idx, self.shells[-1])] = rng.normal(0.0, 0.04, size=(n_out, len(self.shells[-1])))

        self.W = W * mask
        self.W_fb = self.W.T.copy()
        self.W_fb[self.in_idx, :] = 0.0
        self.Omega = np.zeros_like(self.W)

        self.x = np.zeros(self.n, dtype=np.float64)
        self.v = np.zeros(self.n, dtype=np.float64)
        self.e = np.zeros(self.n, dtype=np.float64)
        self.ema_e2 = np.full(self.n, 0.4, dtype=np.float64)

    def clone(self) -> "DeepLocalSORCNumpy":
        m = DeepLocalSORCNumpy(self.n_in, self.n_out, self.shell_sizes, exc_th=0.0, seed=0)
        m.n = self.n
        m.in_idx = self.in_idx.copy()
        m.shells = [s.copy() for s in self.shells]
        m.out_idx = self.out_idx.copy()
        m.mask = self.mask.copy()
        m.tau_x = self.tau_x.copy()
        m.zeta = self.zeta.copy()
        m.exc_th = self.exc_th.copy()
        m.b = self.b.copy()
        m.W = self.W.copy()
        m.W_fb = self.W_fb.copy()
        m.Omega = self.Omega.copy()
        m.x = self.x.copy()
        m.v = self.v.copy()
        m.e = self.e.copy()
        m.ema_e2 = self.ema_e2.copy()
        return m

    def run_traj(
        self,
        cs: np.ndarray,
        ys: np.ndarray,
        dt: float,
        train: bool,
        deep_credit: bool,
        use_meta: bool,
        eta: float = 1.6,
        kappa: float = 180.0,
        last_hop_only: bool = False,
        burn: int = 80,
    ) -> float:
        cm = np.zeros(self.n, dtype=bool)
        cm[self.in_idx] = True
        if train:
            cm[self.out_idx] = True

        sub_dt = dt / 4.0
        beta_fb = 0.02 if (train and deep_credit) else 0.0
        es = 0.0
        ne = 0
        cv = np.zeros(self.n, dtype=np.float64)

        if last_hop_only:
            upd_mask = np.zeros_like(self.mask)
            upd_mask[self.out_idx, :] = self.mask[self.out_idx, :]
        else:
            upd_mask = self.mask

        for s in range(len(cs)):
            cv.fill(0.0)
            cv[self.in_idx] = cs[s]
            if train:
                cv[self.out_idx] = ys[s]

            for _ in range(4):
                px = phi_exc(self.x, self.exc_th)
                pred = self.W @ px + self.b
                if deep_credit:
                    dpx = dphi_exc(self.x, self.exc_th)
                    recip = dpx * (self.W_fb @ self.e)
                else:
                    recip = 0.0
                dx = self.v / self.tau_x
                dv = (-2.0 * self.zeta * self.v - (self.x - pred) + beta_fb * recip - 0.02 * self.x) / self.tau_x
                dx[cm] = (cv[cm] - self.x[cm]) / 0.015
                dv[cm] = -self.v[cm] / 0.015

                f_ext = np.zeros(self.n, dtype=np.float64)
                if train:
                    f_ext[self.out_idx] = self.x[self.out_idx] - pred[self.out_idx]
                de = (-self.e + f_ext + (recip if deep_credit else 0.0)) / 0.015

                self.x += sub_dt * dx
                self.v += sub_dt * dv
                self.e += sub_dt * de

            if train:
                pxm = phi_exc(self.x, self.exc_th)
                px2m = pxm * pxm
                row_E = (self.mask @ px2m) + 0.5
                self.ema_e2 += (dt / 2.0) * (self.e * self.e - self.ema_e2)
                denom_w = (1.0 + kappa * self.Omega) if use_meta else 1.0
                dW = ((eta / (row_E[:, None] * denom_w)) * np.outer(self.e, pxm) - (1e-4 / denom_w) * self.W) * upd_mask
                self.W = np.clip(self.W + dt * dW, -4.0, 4.0) * self.mask
                self.W_fb = self.W.T.copy()
                self.W_fb[self.in_idx, :] = 0.0
                if use_meta:
                    be2 = 45.0 * self.ema_e2
                    good = 1.0 / (1.0 + be2)
                    bad = be2 / (1.0 + be2)
                    dOm = ((np.outer(good, px2m) * (1.0 - self.Omega) - 4.0 * np.outer(bad, px2m) * self.Omega - 0.001 * self.Omega) / 5.0) * upd_mask
                    self.Omega = np.clip(self.Omega + dt * dOm, 0.0, 1.0) * self.mask

            if not train and s >= burn:
                pred_out = (self.W[self.out_idx] @ phi_exc(self.x, self.exc_th)) + self.b[self.out_idx]
                es += float(np.mean((pred_out - ys[s]) ** 2))
                ne += 1
        return es / max(ne, 1)


def run_part_a(seeds=(0, 1, 2)) -> dict:
    dt = 0.025
    tasks = generate_same_spectrum_tasks(4, n_in=4, n_out=2, seed=77)
    modes = ["no_learning", "last_hop_only", "deep_4hop_no_meta", "deep_4hop_sorc"]
    out = {}

    # Measure mean target variance across seeds
    ev0 = [sample_smooth_ou(tasks[k], 600, dt, 900 + k)[1][80:] for k in range(4)]
    mean_var = float(np.mean([np.var(y) for y in ev0]))

    for mode in modes:
        rows = []
        for s in seeds:
            m = DeepLocalSORCNumpy(4, 2, (96, 96, 96), exc_th=0.45, seed=s)
            W0 = m.W.copy()
            tr = [sample_smooth_ou(tasks[k], 2400, dt, 500 + 10 * s + k) for k in range(4)]
            ev = [sample_smooth_ou(tasks[k], 600, dt, 900 + 10 * s + k) for k in range(4)]

            deep = mode in ("deep_4hop_no_meta", "deep_4hop_sorc")
            meta = mode in ("last_hop_only", "deep_4hop_sorc")
            lho = mode == "last_hop_only"
            do_train = mode != "no_learning"

            t0b = None
            for k in range(4):
                if do_train:
                    m.run_traj(tr[k][0], tr[k][1], dt, True, deep, meta, eta=1.6, kappa=180.0, last_hop_only=lho)
                if k == 0:
                    t0b = m.clone().run_traj(ev[0][0], ev[0][1], dt, False, False, False)

            mses = [m.clone().run_traj(ev[k][0], ev[k][1], dt, False, False, False) for k in range(4)]
            dWs = [
                float(np.linalg.norm(m.W[np.ix_(m.shells[0], m.in_idx)] - W0[np.ix_(m.shells[0], m.in_idx)])),
                float(np.linalg.norm(m.W[np.ix_(m.shells[1], m.shells[0])] - W0[np.ix_(m.shells[1], m.shells[0])])),
                float(np.linalg.norm(m.W[np.ix_(m.shells[2], m.shells[1])] - W0[np.ix_(m.shells[2], m.shells[1])])),
                float(np.linalg.norm(m.W[np.ix_(m.out_idx, m.shells[2])] - W0[np.ix_(m.out_idx, m.shells[2])])),
            ]
            rows.append({
                "T0_before": t0b,
                "T0_after": mses[0],
                "forgetting_T0": mses[0] - t0b,
                "mean_4task": float(np.mean(mses)),
                "R2_4task": float(1.0 - np.mean(mses) / mean_var),
                "dW_hops": dWs,
            })
        mean_d = {
            k: float(np.mean([r[k] for r in rows])) if k != "dW_hops" else [float(np.mean([r["dW_hops"][h] for r in rows])) for h in range(4)]
            for k in rows[0].keys()
        }
        out[mode] = {"mean": mean_d, "seeds": rows}
        print(
            f"[P6-A 4-Hop Aperiodic] {mode:18s} | T0: {mean_d['T0_before']:.4f}->{mean_d['T0_after']:.4f} | "
            f"mean4={mean_d['mean_4task']:.4f} (R2={mean_d['R2_4task']:.3f}) | dW_hops={[round(x,3) for x in mean_d['dW_hops']]}",
            flush=True,
        )
    out["target_mean_var"] = mean_var
    return out


def run_part_b(seeds=(0, 1, 2)) -> dict:
    dt = 0.025
    n_tasks = 10
    tasks = generate_same_spectrum_tasks(n_tasks, n_in=6, n_out=2, seed=202)
    ev0 = [sample_smooth_ou(tasks[k], 500, dt, 2500 + k)[1][80:] for k in range(n_tasks)]
    mean_var = float(np.mean([np.var(y) for y in ev0]))

    out = {}
    for mode, exc_th, meta in [
        ("no_learning", 0.55, False),
        ("no_meta_tanh", 0.0, False),
        ("deep_sorc_10task", 0.55, True),
    ]:
        rows = []
        for s in seeds:
            m = DeepLocalSORCNumpy(6, 2, (128, 128), exc_th=exc_th, seed=s)
            tr = [sample_smooth_ou(tasks[k], 1800, dt, 1500 + 20 * s + k) for k in range(n_tasks)]
            ev = [sample_smooth_ou(tasks[k], 500, dt, 2500 + 20 * s + k) for k in range(n_tasks)]
            do_train = mode != "no_learning"

            imm = []
            for k in range(n_tasks):
                if do_train:
                    m.run_traj(tr[k][0], tr[k][1], dt, True, True, meta, eta=1.6, kappa=260.0)
                imm.append(m.clone().run_traj(ev[k][0], ev[k][1], dt, False, False, False))
            fin = [m.clone().run_traj(ev[k][0], ev[k][1], dt, False, False, False) for k in range(n_tasks)]
            rows.append({
                "mean_imm": float(np.mean(imm)),
                "mean_final10": float(np.mean(fin)),
                "R2_final10": float(1.0 - np.mean(fin) / mean_var),
                "first5_final": float(np.mean(fin[:5])),
                "last5_final": float(np.mean(fin[5:])),
                "avg_forgetting": float(np.mean(np.array(fin) - np.array(imm))),
            })
        mean_d = {k: float(np.mean([r[k] for r in rows])) for k in rows[0].keys()}
        out[mode] = {"mean": mean_d, "seeds": rows}
        print(
            f"[P6-B 10-Task Aperiodic] {mode:18s} | imm={mean_d['mean_imm']:.4f} | "
            f"final10={mean_d['mean_final10']:.4f} (R2={mean_d['R2_final10']:.3f}, f5={mean_d['first5_final']:.4f}, l5={mean_d['last5_final']:.4f}) | "
            f"avg_fgt={mean_d['avg_forgetting']:+.4f}",
            flush=True,
        )
    out["target_mean_var"] = mean_var
    return out


def main() -> None:
    t0 = time.time()
    part_a = run_part_a()
    part_b = run_part_b()

    a_s = part_a["deep_4hop_sorc"]["mean"]
    a_nm = part_a["deep_4hop_no_meta"]["mean"]
    a_lh = part_a["last_hop_only"]["mean"]
    b_s = part_b["deep_sorc_10task"]["mean"]
    b_nm = part_b["no_meta_tanh"]["mean"]

    verdict = {
        "part_a_credit_reaches_all_4_hops": all(x > 0.05 for x in a_s["dW_hops"]),
        "part_a_positive_R2_all_4_aperiodic_tasks": a_s["R2_4task"] > 0.45,
        "part_a_4hop_sorc_beats_no_meta": a_s["mean_4task"] < a_nm["mean_4task"],
        "part_a_4hop_sorc_beats_last_hop_only": a_s["mean_4task"] < a_lh["mean_4task"],
        "part_b_10task_positive_R2": b_s["R2_final10"] > 0.35,
        "part_b_10task_sorc_beats_no_meta_tanh": b_s["mean_final10"] < b_nm["mean_final10"],
        "part_b_10task_cuts_forgetting": b_s["avg_forgetting"] < 0.5 * b_nm["avg_forgetting"],
    }
    verdict["ALL_PASS"] = all(verdict.values())

    res = {"meta": {"script": __file__, "wall": time.time() - t0}, "part_a": part_a, "part_b": part_b, "verdict": verdict}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("VERDICT:", json.dumps(verdict, ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
