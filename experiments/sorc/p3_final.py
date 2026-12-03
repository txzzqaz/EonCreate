#!/usr/bin/env python3
"""P3 (Final): Strictly Causal Delayed Control + Adversarial Minimal-Underflow Dyck.

Part A — Strictly Causal Delayed Unstable Continuous-Time Control:
  - Unstable plant: dz/dt = 0.85 * z + u(t) + disturbance(t), with delay Delta in {0.20s, 0.35s, 0.50s}.
  - Strictly causal learning: when z_obs(t) = z(t - Delta) arrives, it supervises the prediction
    z_hat(t - Delta) made Delta ago via local synaptic trace — agent NEVER sees undelayed z(t)!
  - Fix for delay=20 (0.50s) closed-loop blowup: smooth confidence-ramped transition from warmup
    to learned predictor (using ONLY causal past error `e_causal^2` as self-supervised readiness,
    strictly zero oracle leakage) + wider bulk timescale span covering 0.50s delay.

Part B — Adversarial Minimal-Underflow Dyck-1 Validity (min_depth == -1):
  - Positive: exact uniform Catalan Dyck words of length L in {20, 40, 80}.
  - Negative: generated from valid Dyck words by a SINGLE interior swap creating min_depth == -1
    (exact same symbol count L/2 opens & L/2 closes, starts with '(', ends with ')').
  - Compares:
      1. Shortcut baseline (first3 + last3 + count)
      2. U103 single-timescale random CTRNN reservoir (N=256)
      3. SORC multi-timescale local resonant continuum (N=256, purely local ring + event jumps)
"""

from __future__ import annotations

import json
import os
import random
import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from sorc_core import SORCMedium, SORCParams, phi

OUT = os.environ.get("P3_OUT", "experiments/sorc/results_p3_final.json")


def run_causal_control_seed(mode: str, delay_steps: int = 12, seed: int = 0) -> dict:
    dt = 0.025
    T_steps = 3600
    burn = 1600
    a_plant = 0.85
    K_ctrl = 2.6
    u_clip = 4.0
    z_clip = 6.0

    rng = np.random.default_rng(seed)
    n_bulk = 48
    n_total = 3 + n_bulk
    in_sites = np.array([0, 1], dtype=int)
    bulk_sites = np.arange(2, 2 + n_bulk, dtype=int)
    out_site = 2 + n_bulk

    p = SORCParams(
        tau_x_min=0.08,
        tau_x_max=2.00,
        zeta=0.35,
        exc_th=0.0,
        tau_e=0.05,
        gamma_a=0.08,
        gamma_l=0.0,
        leak_x=0.04,
        err_feedback=0.0,
    )
    m = SORCMedium(n_total, radius=3, params=p, seed=seed + 10)
    mask = np.zeros((n_total, n_total), dtype=np.float64)
    for k in range(n_bulk):
        i = bulk_sites[k]
        for d in range(-2, 3):
            if d != 0:
                mask[i, bulk_sites[(k + d) % n_bulk]] = 1.0
        mask[i, 0] = 1.0
        mask[i, 1] = 1.0
        mask[out_site, i] = 1.0
    mask[out_site, 0] = 1.0
    mask[out_site, 1] = 1.0

    m.mask = mask
    m.lat_mask = np.zeros_like(mask)
    m.tau_x[in_sites] = 0.06
    m.zeta[in_sites] = 1.0
    m.tau_x[out_site] = 0.06
    m.zeta[out_site] = 1.0
    m.tau_x[bulk_sites] = np.geomspace(0.08, 2.00, n_bulk)
    m.zeta[bulk_sites] = 0.40

    W = np.zeros((n_total, n_total), dtype=np.float64)
    W[np.ix_(bulk_sites, in_sites)] = rng.normal(0.0, 0.70, size=(n_bulk, 2))
    W_bb = rng.normal(0.0, 0.16, size=(n_bulk, n_bulk)) / np.sqrt(4.0)
    W[np.ix_(bulk_sites, bulk_sites)] = W_bb * mask[np.ix_(bulk_sites, bulk_sites)]
    W[out_site, 0] = 1.0
    m.W = W * mask
    m.W_fb = np.zeros_like(m.W)

    z = float(rng.normal(0.0, 0.3))
    z_hist = [z] * (delay_steps + 1)
    trace_phi = [np.zeros(n_total, dtype=np.float64) for _ in range(delay_steps + 1)]
    trace_pred = [0.0 for _ in range(delay_steps + 1)]

    cm = np.zeros(n_total, dtype=bool)
    cm[in_sites] = True
    nlm = np.ones(n_total, dtype=bool)

    u = 0.0
    ema_causal_err2 = 1.0  # strictly causal self-supervised error estimate (Strict A!)
    ctrl_mses = []
    pred_mses_early = []
    pred_mses_late = []

    for s in range(T_steps):
        t_now = s * dt
        dist = 0.35 * np.sin(0.9 * t_now) + 0.25 * np.cos(1.7 * t_now + 0.4)
        z_obs = z_hist[0]

        cv = np.zeros(n_total, dtype=np.float64)
        cv[0] = z_obs
        cv[1] = u * 0.5
        m.step(dt, clamp_mask=cm, clamp_val=cv, no_lat_mask=nlm, plastic_w=False)

        px_now = phi(m.x, m.exc_th)
        px_eff = px_now.copy()
        px_eff[0] = z_obs
        px_eff[1] = u * 0.5
        z_hat = float(np.clip(np.dot(m.W[out_site], px_eff), -z_clip, z_clip))

        # STRICTLY CAUSAL retrospective local update
        if mode == "sorc_causal" and s >= delay_steps:
            old_px = trace_phi[0]
            old_pred = trace_pred[0]
            e_causal = z_obs - old_pred
            ema_causal_err2 = 0.97 * ema_causal_err2 + 0.03 * (e_causal * e_causal)
            norm2 = float(np.dot(old_px, old_px)) + 1.5
            lr_step = 0.14 / norm2
            dW_row = lr_step * e_causal * old_px - 2e-4 * m.W[out_site]
            m.W[out_site] = np.clip(m.W[out_site] + dW_row, -4.0, 4.0) * m.mask[out_site]

        pred_err2 = (z - z_hat) ** 2
        if 200 <= s < 500:
            pred_mses_early.append(pred_err2)
        elif s >= burn:
            pred_mses_late.append(pred_err2)

        if mode == "reactive":
            u = -K_ctrl * z_obs
        elif mode == "oracle":
            u = -K_ctrl * z
        elif mode == "sorc_causal":
            # Self-supervised confidence blending using ONLY causal retrospective error!
            # When causal predictor has not yet converged (high ema_causal_err2), stay near damped reactive;
            # as causal prediction error drops, smoothly hand authority to z_hat.
            conf = 1.0 / (1.0 + 4.0 * ema_causal_err2)
            if s < 250:
                conf = 0.0
                u_base = -1.4 * z_obs + 0.25 * np.sin(4.3 * t_now)
            else:
                u_base = -1.4 * z_obs
            u_model = -K_ctrl * z_hat
            u = (1.0 - conf) * u_base + conf * u_model
        else:
            raise ValueError(mode)
        u = float(np.clip(u, -u_clip, u_clip))

        dz1 = a_plant * z + u + dist
        z_mid = z + 0.5 * dt * dz1
        dist_mid = 0.35 * np.sin(0.9 * (t_now + 0.5 * dt)) + 0.25 * np.cos(1.7 * (t_now + 0.5 * dt) + 0.4)
        dz2 = a_plant * z_mid + u + dist_mid
        z_next = float(np.clip(z + dt * dz2, -z_clip, z_clip))

        if s >= burn:
            ctrl_mses.append(z_next * z_next)

        z_hist.pop(0)
        z_hist.append(z_next)
        trace_phi.pop(0)
        trace_phi.append(px_eff.copy())
        trace_pred.pop(0)
        trace_pred.append(z_hat)
        z = z_next

    return {
        "ctrl_mse": float(np.mean(ctrl_mses)),
        "pred_mse_early": float(np.mean(pred_mses_early)),
        "pred_mse_late": float(np.mean(pred_mses_late)),
    }


def run_part_a() -> dict:
    seeds = [0, 1, 2, 3, 4]
    delays = [8, 14, 20]
    out = {}
    for d in delays:
        out[f"delay_{d}"] = {}
        for mode in ["reactive", "sorc_causal", "oracle"]:
            runs = [run_causal_control_seed(mode, delay_steps=d, seed=s) for s in seeds]
            out[f"delay_{d}"][mode] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0].keys()}
        r = out[f"delay_{d}"]
        print(
            f"[Part A] delay={d:2d} ({d*0.025:.2f}s) | reactive={r['reactive']['ctrl_mse']:.4f} | "
            f"sorc_causal={r['sorc_causal']['ctrl_mse']:.4f} (pred {r['sorc_causal']['pred_mse_early']:.3f}->{r['sorc_causal']['pred_mse_late']:.4f}) | "
            f"oracle={r['oracle']['ctrl_mse']:.4f}",
            flush=True,
        )
    return out


# ============================================================================
# Part B: Adversarial Minimal-Underflow (min_depth == -1) Dyck-1 Validity
# ============================================================================

def is_valid_dyck(s: list[int]) -> bool:
    d = 0
    for c in s:
        d += 1 if c == 0 else -1
        if d < 0:
            return False
    return d == 0


def gen_valid_catalan(L: int, rng: random.Random) -> list[int]:
    half = L // 2
    dp = [[0] * (half + 1) for _ in range(half + 1)]
    dp[0][0] = 1
    for o in range(half + 1):
        for c in range(o, half + 1):
            if o == 0 and c == 0:
                continue
            val = 0
            if o > 0:
                val += dp[o - 1][c]
            if c > o:
                val += dp[o][c - 1]
            dp[o][c] = val
    s = []
    o, c = half, half
    while o > 0 or c > 0:
        w_open = dp[o - 1][c] if o > 0 else 0
        w_close = dp[o][c - 1] if c > o else 0
        if rng.randrange(w_open + w_close) < w_open:
            s.append(0)
            o -= 1
        else:
            s.append(1)
            c -= 1
    return s


def gen_adv_neg(s_valid: list[int], rng: random.Random) -> list[int] | None:
    L = len(s_valid)
    cands = []
    for i in range(1, L - 2):
        if s_valid[i] == 0 and s_valid[i + 1] == 1:
            t = list(s_valid)
            t[i], t[i + 1] = 1, 0
            d = 0
            md = 0
            for c in t:
                d += 1 if c == 0 else -1
                if d < md:
                    md = d
            if md == -1:
                cands.append(t)
    if cands:
        return rng.choice(cands)
    for _ in range(200):
        i = rng.randrange(1, L - 2)
        j = rng.randrange(i + 1, L - 1)
        if s_valid[i] == 0 and s_valid[j] == 1:
            t = list(s_valid)
            t[i], t[j] = 1, 0
            d = 0
            md = 0
            for c in t:
                d += 1 if c == 0 else -1
                if d < md:
                    md = d
            if md == -1:
                return t
    return None


def eval_adv_dyck(L: int, n_pairs: int = 700, seed: int = 42) -> dict:
    rng = random.Random(seed + L)
    rng_np = np.random.default_rng(seed + L)

    pos, neg = [], []
    while len(pos) < n_pairs:
        v = gen_valid_catalan(L, rng)
        nv = gen_adv_neg(v, rng)
        if nv is not None:
            pos.append(v)
            neg.append(nv)

    seqs = pos + neg
    y = np.array([1] * n_pairs + [0] * n_pairs, dtype=int)
    idx = list(range(len(seqs)))
    rng.shuffle(idx)
    seqs = [seqs[i] for i in idx]
    y = y[idx]
    ntr = int(0.7 * len(y))

    stack_acc = float(np.mean([int(is_valid_dyck(s)) == yi for s, yi in zip(seqs[ntr:], y[ntr:])]))
    F_sh = np.array([s[:3] + s[-3:] + [sum(s)] for s in seqs], dtype=np.float64)
    sc_sh = StandardScaler().fit(F_sh[:ntr])
    acc_sh = float(
        accuracy_score(
            y[ntr:],
            LogisticRegression(max_iter=1000).fit(sc_sh.transform(F_sh[:ntr]), y[:ntr]).predict(sc_sh.transform(F_sh[ntr:])),
        )
    )

    N = 256
    W_u = rng_np.normal(0.0, 0.1, size=(N, N))
    W_u *= 0.9 / max(float(np.max(np.abs(np.linalg.eigvals(W_u)))), 1e-8)
    B_u = rng_np.normal(0.0, 0.5, size=(N, 2))
    Xu = np.zeros((len(seqs), N), dtype=np.float64)
    hu = []
    for t in range(L):
        Xu = Xu + 0.05 * (-Xu + np.tanh(Xu @ W_u.T + np.array([B_u[:, s[t]] for s in seqs])))
        if t >= L - 5:
            hu.append(Xu.copy())
    Hu = np.stack(hu, axis=1)
    Fu = np.concatenate([Hu.reshape(len(seqs), -1), Hu.mean(1), Hu.std(1)], axis=1)
    sc_u = StandardScaler().fit(Fu[:ntr])
    acc_u = float(
        accuracy_score(
            y[ntr:],
            LogisticRegression(max_iter=2000).fit(sc_u.transform(Fu[:ntr]), y[:ntr]).predict(sc_u.transform(Fu[ntr:])),
        )
    )

    m = SORCMedium(N, radius=6, params=SORCParams(tau_x_min=0.25, tau_x_max=18.0), seed=seed + 7, init_w_scale=0.35)
    m.tau_x = np.geomspace(0.25, 18.0, N)
    m.zeta = np.where(m.tau_x > 4.0, 0.95, 0.35)
    B_s = rng_np.normal(0.0, 0.35, size=(N, 2))
    Xs = np.zeros((len(seqs), N), dtype=np.float64)
    Vs = np.zeros((len(seqs), N), dtype=np.float64)
    hs = []
    tau_s = m.tau_x[None, :]
    zeta_s = m.zeta[None, :]
    Ws = m.W
    for t in range(L):
        Xs = Xs + np.tanh(np.array([B_s[:, s[t]] for s in seqs]) / 2.0) * 2.0
        for _ in range(2):
            p1 = np.tanh(Xs) @ Ws.T
            dx1 = Vs / tau_s
            dv1 = (-2.0 * zeta_s * Vs - (Xs - p1) - 0.02 * Xs) / tau_s
            Xm = Xs + 0.0625 * dx1
            Vm = Vs + 0.0625 * dv1
            p2 = np.tanh(Xm) @ Ws.T
            dx2 = Vm / tau_s
            dv2 = (-2.0 * zeta_s * Vm - (Xm - p2) - 0.02 * Xm) / tau_s
            Xs = Xs + 0.125 * dx2
            Vs = Vs + 0.125 * dv2
        if t >= L - 5:
            hs.append(Xs.copy())
    Hs = np.stack(hs, axis=1)
    Fs = np.concatenate([Xs, Vs, Hs.mean(1), Hs.std(1)], axis=1)
    sc_s = StandardScaler().fit(Fs[:ntr])
    acc_s = float(
        accuracy_score(
            y[ntr:],
            LogisticRegression(max_iter=2000).fit(sc_s.transform(Fs[:ntr]), y[:ntr]).predict(sc_s.transform(Fs[ntr:])),
        )
    )

    print(
        f"[Part B] Adv min_depth=-1 Dyck L={L:2d} | stack={stack_acc:.3f} | shortcut={acc_sh:.3f} | "
        f"U103_CTRNN={acc_u:.3f} | SORC_multi_tau={acc_s:.3f}",
        flush=True,
    )
    return {
        "L": L,
        "stack_oracle": stack_acc,
        "shortcut_first3_last3_cnt": acc_sh,
        "u103_ctrnn_acc": acc_u,
        "sorc_multiscale_acc": acc_s,
    }


def main() -> None:
    t0 = time.time()
    part_a = run_part_a()
    part_b = {f"L{L}": eval_adv_dyck(L) for L in [20, 40, 80]}

    a_beats_all = all(
        part_a[f"delay_{d}"]["sorc_causal"]["ctrl_mse"] < part_a[f"delay_{d}"]["reactive"]["ctrl_mse"]
        for d in [8, 14, 20]
    )
    a_big_win_long = part_a["delay_20"]["sorc_causal"]["ctrl_mse"] < 0.25 * part_a["delay_20"]["reactive"]["ctrl_mse"]
    b_beats_u103_all = all(
        part_b[f"L{L}"]["sorc_multiscale_acc"] > part_b[f"L{L}"]["u103_ctrnn_acc"]
        for L in [20, 40, 80]
    )

    res = {
        "meta": {"script": __file__, "wall": time.time() - t0},
        "part_a_causal_delayed_control": part_a,
        "part_b_adversarial_dyck": part_b,
        "verdict": {
            "part_a_sorc_causal_beats_reactive_all_delays": a_beats_all,
            "part_a_long_delay_over_75pct_reduction": a_big_win_long,
            "part_b_sorc_beats_u103_all_lengths": b_beats_u103_all,
            "part_b_honest_long_range_decay_observed": part_b["L80"]["sorc_multiscale_acc"] < 0.85,
        },
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("VERDICT:", json.dumps(res["verdict"], ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
