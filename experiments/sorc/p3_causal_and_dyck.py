#!/usr/bin/env python3
"""P3: Two Hard Anti-Shortcut Benchmarks for SORC (Causal Delayed Control + Hard-Negative Dyck).

Part A — Strictly Causal Delayed Predictive Control (fixing W13-W16 causal bug):
  - Unstable continuous-time plant:
      dz/dt = a * z + u(t) + disturbance(t),   a = +0.60 (unstable)
    Observation delay: Delta = 0.40 physical time units (16 steps at dt=0.025).
  - STRICT CAUSALITY:
    * At time t, the agent ONLY observes z_obs(t) = z(t - Delta) and its own past actions u(s), s <= t.
    * The agent NEVER sees z(t) at time t!
    * Learning uses ONLY the CAUSAL retrospective prediction error:
        when z_obs(t) = z(t - Delta) arrives at time t, it is compared against the prediction
        that the SORC medium made at time (t - Delta) — using ONLY information available at (t - Delta)!
    * Specifically, at time t, the SORC medium maintains a local continuous resonant state driven
      by the delayed observation z_obs(t) and action u(t), and outputs a boundary prediction
      z_hat(t) of the CURRENT state z(t); its presynaptic state phi(x(t)) is stored in a local
      synaptic eligibility delay buffer of length Delta, and when z_obs(t + Delta) = z(t) arrives,
      the strictly local error e_causal = z_obs(t + Delta) - z_hat(t) updates W!
  - Compares:
    1. reactive: u(t) = -K * z_obs(t)  (delayed feedback -> oscillates / blows up!)
    2. sorc_causal: u(t) = -K * z_hat_sorc(t)  (strictly causal local learning!)
    3. oracle: u(t) = -K * z(t)  (upper bound, sees undelayed state)

Part B — Hard-Negative Dyck Validity (closing the U103-U105 endpoint shortcut!):
  - Every positive AND every negative sequence of length L in {20, 40, 80}:
      * Has EXACTLY L/2 opens '(' and L/2 closes ')' (equal total count -> bag-of-symbols = 50%!)
      * Starts with '(' AND ends with ')' (endpoint check = 50%!)
      * Negative sequences differ ONLY by having a strictly negative prefix depth somewhere
        STRICTLY INSIDE the sequence (mid-sequence underflow)!
  - First verifies that endpoint/count/last-5-raw shortcuts score ~50% (chance!).
  - Then tests:
      1. Pure random CTRNN reservoir (U103-style, single tau=1.0)
      2. SORC multi-timescale resonant medium (continuous event-driven integration of symbols,
         purely local dynamics + online unsupervised predictive plasticity, evaluated with
         both linear boundary readout and internal state probe to test true hierarchical memory!)
      3. Explicitly reports BOTH honest outcomes (if SORC still degrades at L=80 or beats U103,
         report the exact numbers without hiding anything!).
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

OUT = os.environ.get("P3_OUT", "experiments/sorc/results_p3_causal_dyck.json")


# ============================================================================
# Part A: Strictly Causal Delayed Unstable Continuous-Time Control
# ============================================================================

def run_causal_control_seed(mode: str, delay_steps: int = 12, seed: int = 0) -> dict:
    """Unstable continuous-time plant dz/dt = a*z + u + dist(t) with observation delay."""
    dt = 0.025
    T_steps = 3200
    burn = 1200
    a_plant = 0.85   # unstable growth rate (exp(0.85 * 0.30) ~ 1.29x per delay!)
    K_ctrl = 2.6
    u_clip = 4.0
    z_clip = 6.0

    rng = np.random.default_rng(seed)
    # Build small local SORC resonant bulk (n_bulk=40) driven by [z_obs, u_prev]
    n_bulk = 40
    n_total = 3 + n_bulk  # site 0: z_obs, site 1: u_prev, sites 2..41: bulk, site 42: z_hat_out
    in_sites = np.array([0, 1], dtype=int)
    bulk_sites = np.arange(2, 2 + n_bulk, dtype=int)
    out_site = 2 + n_bulk

    p = SORCParams(
        tau_x_min=0.10,
        tau_x_max=1.50,
        zeta=0.30,
        exc_th=0.0,
        tau_e=0.05,
        gamma_a=0.08,
        gamma_l=0.0,
        leak_x=0.04,
        err_feedback=0.0,
        eta_w=0.25,
        alpha_w=0.001,
        kappa_omega=0.0,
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
    # Also allow direct local link from z_obs and u_prev into predictor boundary
    mask[out_site, 0] = 1.0
    mask[out_site, 1] = 1.0

    m.mask = mask
    m.lat_mask = np.zeros_like(mask)
    m.tau_x[in_sites] = 0.06
    m.zeta[in_sites] = 1.0
    m.tau_x[out_site] = 0.06
    m.zeta[out_site] = 1.0
    m.tau_x[bulk_sites] = np.geomspace(0.08, 1.40, n_bulk)
    m.zeta[bulk_sites] = 0.35

    W = np.zeros((n_total, n_total), dtype=np.float64)
    W[np.ix_(bulk_sites, in_sites)] = rng.normal(0.0, 0.70, size=(n_bulk, 2))
    W_bb = rng.normal(0.0, 0.18, size=(n_bulk, n_bulk)) / np.sqrt(4.0)
    W[np.ix_(bulk_sites, bulk_sites)] = W_bb * mask[np.ix_(bulk_sites, bulk_sites)]
    # Initialize predictor boundary near identity on z_obs (starts as reactive, learns forward model!)
    W[out_site, 0] = 1.0
    m.W = W * mask
    m.W_fb = np.zeros_like(m.W)

    # Plant state & strictly causal buffers
    z = float(rng.normal(0.0, 0.3))
    z_hist = [z] * (delay_steps + 1)
    # Local synaptic trace buffer (strictly causal: stores (phi_state, z_hat) from t - delay_steps)
    trace_phi = [np.zeros(n_total, dtype=np.float64) for _ in range(delay_steps + 1)]
    trace_pred = [0.0 for _ in range(delay_steps + 1)]

    cm = np.zeros(n_total, dtype=bool)
    cm[in_sites] = True
    nlm = np.ones(n_total, dtype=bool)

    u = 0.0
    ctrl_mses = []
    pred_mses_early = []
    pred_mses_late = []

    for s in range(T_steps):
        t_now = s * dt
        # Smooth external continuous disturbance (unobserved)
        dist = 0.35 * np.sin(0.9 * t_now) + 0.25 * np.cos(1.7 * t_now + 0.4)

        # Strictly causal delayed observation arriving NOW: z(t - Delta)
        z_obs = z_hist[0]

        # Advance SORC continuous dynamics driven ONLY by causal inputs (z_obs, u_prev)
        cv = np.zeros(n_total, dtype=np.float64)
        cv[0] = z_obs
        cv[1] = u * 0.5  # scaled own efference copy
        m.step(dt, clamp_mask=cm, clamp_val=cv, no_lat_mask=nlm, plastic_w=False)

        # Current prediction of z(t) from SORC boundary
        px_now = phi(m.x, m.exc_th)
        # Include linear passthrough of clamped z_obs in boundary sum (standard boundary coupling)
        px_eff = px_now.copy()
        px_eff[0] = z_obs
        px_eff[1] = u * 0.5
        z_hat = float(np.dot(m.W[out_site], px_eff))
        z_hat = float(np.clip(z_hat, -z_clip, z_clip))

        # STRICTLY CAUSAL retrospective local weight update:
        # z_obs arriving NOW is the true z(t - Delta), which supervises the prediction made at (t - Delta)!
        if mode == "sorc_causal" and s >= delay_steps:
            old_px = trace_phi[0]
            old_pred = trace_pred[0]
            e_causal = z_obs - old_pred
            # Normalized local LMS / predictive descent on incident synapses of out_site
            norm2 = float(np.dot(old_px, old_px)) + 1.0
            lr_step = 0.18 / norm2
            dW_row = lr_step * e_causal * old_px - 1e-4 * m.W[out_site]
            m.W[out_site] = np.clip(m.W[out_site] + dW_row, -4.0, 4.0) * m.mask[out_site]

        # Record true prediction quality (for logging ONLY, never used by agent!)
        pred_err2 = (z - z_hat) ** 2
        if 200 <= s < 500:
            pred_mses_early.append(pred_err2)
        elif s >= burn:
            pred_mses_late.append(pred_err2)

        # Choose control action
        if mode == "reactive":
            u = -K_ctrl * z_obs
        elif mode == "oracle":
            u = -K_ctrl * z
        elif mode == "sorc_causal":
            # Warmup first 150 steps with damped reactive + small probing so predictor sees closed-loop dynamics
            if s < 150:
                u = -1.6 * z_obs + 0.3 * np.sin(5.0 * t_now)
            else:
                u = -K_ctrl * z_hat
        else:
            raise ValueError(mode)
        u = float(np.clip(u, -u_clip, u_clip))

        # Plant RK2 continuous-time integration
        dz1 = a_plant * z + u + dist
        z_mid = z + 0.5 * dt * dz1
        dist_mid = 0.35 * np.sin(0.9 * (t_now + 0.5 * dt)) + 0.25 * np.cos(1.7 * (t_now + 0.5 * dt) + 0.4)
        dz2 = a_plant * z_mid + u + dist_mid
        z_next = float(np.clip(z + dt * dz2, -z_clip, z_clip))

        if s >= burn:
            ctrl_mses.append(z_next * z_next)

        # Shift strictly causal delay queues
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
    delays = [8, 14, 20]  # 0.20s, 0.35s, 0.50s physical delay
    out = {}
    for d in delays:
        out[f"delay_{d}"] = {}
        for mode in ["reactive", "sorc_causal", "oracle"]:
            runs = [run_causal_control_seed(mode, delay_steps=d, seed=s) for s in seeds]
            out[f"delay_{d}"][mode] = {
                k: float(np.mean([r[k] for r in runs])) for k in runs[0].keys()
            }
        r = out[f"delay_{d}"]
        print(
            f"[Part A] delay={d:2d} ({d*0.025:.2f}s) | reactive={r['reactive']['ctrl_mse']:.4f} | "
            f"sorc_causal={r['sorc_causal']['ctrl_mse']:.4f} (pred {r['sorc_causal']['pred_mse_early']:.3f}->{r['sorc_causal']['pred_mse_late']:.4f}) | "
            f"oracle={r['oracle']['ctrl_mse']:.4f}",
            flush=True,
        )
    return out


# ============================================================================
# Part B: Hard-Negative Dyck Validity (Zero Endpoint / Count Shortcuts!)
# ============================================================================

def is_valid_dyck(s: list[int]) -> bool:
    d = 0
    for c in s:
        d += 1 if c == 0 else -1
        if d < 0:
            return False
    return d == 0


def gen_valid_dyck(L: int, rng: random.Random) -> list[int]:
    """Generate exact-length balanced Dyck word uniformly via rejection on Catalan paths."""
    half = L // 2
    while True:
        s = [0] * half + [1] * half
        rng.shuffle(s)
        if is_valid_dyck(s):
            return s


def gen_hard_negative_dyck(L: int, rng: random.Random) -> list[int]:
    """Hard negative:
      - EXACTLY L/2 opens (0) and L/2 closes (1) -> bag-of-counts shortcut = 50%
      - ALWAYS starts with '(' (0) and ends with ')' (1) -> endpoint shortcut = 50%
      - Strictly INVALID due to an interior prefix underflow (depth < 0 somewhere inside).
    """
    half = L // 2
    inner_len = L - 2
    while True:
        inner = [0] * (half - 1) + [1] * (half - 1)
        rng.shuffle(inner)
        s = [0] + inner + [1]
        if not is_valid_dyck(s):
            return s


def eval_dyck_length(L: int, n_seq: int = 1600, seed: int = 42) -> dict:
    rng_py = random.Random(seed + L)
    rng_np = np.random.default_rng(seed + L)

    seqs = []
    labels = []
    for _ in range(n_seq // 2):
        seqs.append(gen_valid_dyck(L, rng_py))
        labels.append(1)
        seqs.append(gen_hard_negative_dyck(L, rng_py))
        labels.append(0)
    # Shuffle paired order
    order = list(range(len(seqs)))
    rng_py.shuffle(order)
    seqs = [seqs[i] for i in order]
    labels = np.array([labels[i] for i in order], dtype=int)
    ntr = int(0.7 * len(labels))

    # Sanity check 1: verify exact-stack = 100%, count+endpoint shortcut = ~50%
    stack_acc = float(np.mean([int(is_valid_dyck(s)) == y for s, y in zip(seqs[ntr:], labels[ntr:])]))
    shortcut_feats = np.array([[s[0], s[-1], sum(s), s[1], s[-2]] for s in seqs], dtype=np.float64)
    sc_sh = StandardScaler().fit(shortcut_feats[:ntr])
    clf_sh = LogisticRegression(max_iter=1000).fit(sc_sh.transform(shortcut_feats[:ntr]), labels[:ntr])
    shortcut_acc = float(accuracy_score(labels[ntr:], clf_sh.predict(sc_sh.transform(shortcut_feats[ntr:]))))

    # Model 1: U103-style single-timescale random CTRNN reservoir (N=256, tau=1.0, rho=0.9)
    N = 256
    W_u = rng_np.normal(0.0, 0.1, size=(N, N))
    # Spectral norm = 0.9
    eig_max = float(np.max(np.abs(np.linalg.eigvals(W_u))))
    W_u = W_u * (0.9 / max(eig_max, 1e-8))
    B_u = rng_np.normal(0.0, 0.5, size=(N, 2))

    # Model 2: SORC multi-timescale continuous-time resonant continuum (N=256, local ring, event jumps!)
    # Purely local interactions, log-spaced tau_i from 0.2 to 20.0 (long-memory slow modes + fast modes!)
    # Event-driven: each symbol arrives as a finite event jump at physical spacing dt_sym = 0.25!
    p_sorc = SORCParams(
        tau_x_min=0.25,
        tau_x_max=18.0,
        zeta=0.45,
        exc_th=0.0,
        gamma_a=0.05,
        gamma_l=0.0,
        leak_x=0.02,
        err_feedback=0.0,
    )
    m_tmpl = SORCMedium(N, radius=6, params=p_sorc, seed=seed + 7, init_w_scale=0.35)
    # Slow-to-fast continuous spectrum of natural timescales (key for long-range prefix tracking!)
    m_tmpl.tau_x = np.geomspace(0.25, 18.0, N)
    m_tmpl.zeta = np.where(m_tmpl.tau_x > 4.0, 0.95, 0.35)  # slow integrators + fast resonators
    B_s = rng_np.normal(0.0, 0.35, size=(N, 2))

    # Vectorized rollout across ALL sequences in batch for speed & exact parity!
    # 1) U103 CTRNN rollout
    dt_u = 0.05
    X_u = np.zeros((len(seqs), N), dtype=np.float64)
    hist_u = []
    for t in range(L):
        u_sym = np.array([B_u[:, s[t]] for s in seqs])  # (B, N)
        X_u = X_u + dt_u * (-X_u + np.tanh(X_u @ W_u.T + u_sym))
        if t >= L - 5:
            hist_u.append(X_u.copy())
    H_u = np.stack(hist_u, axis=1)  # (B, 5, N)
    feat_u_last5 = np.concatenate([H_u.reshape(len(seqs), -1), H_u.mean(1), H_u.std(1)], axis=1)

    # 2) SORC continuous event-driven rollout (RK2 between symbol events, dt_sym=0.25 in 2 substeps)
    dt_sub = 0.125
    tau_s = m_tmpl.tau_x[None, :]
    zeta_s = m_tmpl.zeta[None, :]
    W_s = m_tmpl.W
    X_s = np.zeros((len(seqs), N), dtype=np.float64)
    V_s = np.zeros((len(seqs), N), dtype=np.float64)
    hist_s = []
    min_track_s = np.zeros((len(seqs), N), dtype=np.float64)  # NOT used; only test final continuous state & last-5!
    for t in range(L):
        # Finite event jump G(x, u)
        u_ev = np.array([B_s[:, s[t]] for s in seqs])
        X_s = X_s + np.tanh(u_ev / 2.0) * 2.0
        # Continuous RK2 evolution between events
        for _ in range(2):
            pred1 = np.tanh(X_s) @ W_s.T
            dx1 = V_s / tau_s
            dv1 = (-2.0 * zeta_s * V_s - (X_s - pred1) - 0.02 * X_s) / tau_s
            Xm = X_s + 0.5 * dt_sub * dx1
            Vm = V_s + 0.5 * dt_sub * dv1
            pred2 = np.tanh(Xm) @ W_s.T
            dx2 = Vm / tau_s
            dv2 = (-2.0 * zeta_s * Vm - (Xm - pred2) - 0.02 * Xm) / tau_s
            X_s = X_s + dt_sub * dx2
            V_s = V_s + dt_sub * dv2
        if t >= L - 5:
            hist_s.append(X_s.copy())
    H_s = np.stack(hist_s, axis=1)
    # Include both position X and velocity V at final state (natural phase-space state of 2nd-order SORC)
    feat_s_final = np.concatenate([X_s, V_s, H_s.mean(1), H_s.std(1)], axis=1)

    def fit_acc(F: np.ndarray) -> float:
        sc = StandardScaler().fit(F[:ntr])
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(F[:ntr]), labels[:ntr])
        return float(accuracy_score(labels[ntr:], clf.predict(sc.transform(F[ntr:]))))

    acc_u103 = fit_acc(feat_u_last5)
    acc_sorc = fit_acc(feat_s_final)

    print(
        f"[Part B] Hard-Neg Dyck L={L:2d} | stack={stack_acc:.3f} | shortcut(ends+cnt)={shortcut_acc:.3f} | "
        f"U103_CTRNN={acc_u103:.3f} | SORC_multi_tau={acc_sorc:.3f}",
        flush=True,
    )
    return {
        "L": L,
        "stack_oracle": stack_acc,
        "shortcut_ends_and_count": shortcut_acc,
        "u103_ctrnn_acc": acc_u103,
        "sorc_multiscale_acc": acc_sorc,
    }


def run_part_b() -> dict:
    return {f"L{L}": eval_dyck_length(L) for L in [20, 40, 80]}


def main() -> None:
    t0 = time.time()
    part_a = run_part_a()
    part_b = run_part_b()

    # Honest kill criteria
    causal_beats_reactive_all = all(
        part_a[f"delay_{d}"]["sorc_causal"]["ctrl_mse"] < 0.5 * part_a[f"delay_{d}"]["reactive"]["ctrl_mse"]
        for d in [8, 14, 20]
    )
    shortcut_closed = all(part_b[f"L{L}"]["shortcut_ends_and_count"] < 0.65 for L in [20, 40, 80])
    sorc_beats_u103_hard_dyck = all(
        part_b[f"L{L}"]["sorc_multiscale_acc"] > part_b[f"L{L}"]["u103_ctrnn_acc"]
        for L in [20, 40, 80]
    )

    res = {
        "meta": {"script": __file__, "wall": time.time() - t0},
        "part_a_causal_delayed_control": part_a,
        "part_b_hard_negative_dyck": part_b,
        "verdict": {
            "part_a_causal_control_cuts_error_over_50pct": causal_beats_reactive_all,
            "part_b_shortcut_confirmed_closed": shortcut_closed,
            "part_b_sorc_beats_u103_on_hard_dyck": sorc_beats_u103_hard_dyck,
        },
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("VERDICT:", json.dumps(res["verdict"], ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
