#!/usr/bin/env python3
"""P11: Precision-Uncertainty-Gated Zero-Leakage Neutral Expansion & Multi-Domain Coexistence
(Solving Obstacle B: P6 Expansion Leakage + P9 Cross-Domain Complexity Drag!).

Core first-principles physical mechanism (Strict A — ZERO task ID, ZERO test labels, ZERO replay buffer!):
  - Every SORC block `b` already maintains its own site-local precision tensor `P_b` (inverse
    covariance of presynaptic activity seen by block `b`).
  - Given ANY continuous input state producing activity `f_b(t)`, block `b`'s **internal epistemic
    uncertainty** (Mahalanobis novelty) is simply the scalar quadratic form we ALREADY compute:
        s_b(t) = f_b(t)^T @ P_b @ f_b(t)
    * On previously consolidated manifolds (e.g. T0..T4 or Physics), `s_b(t)` is TINY (17x–100x smaller)!
    * On novel / out-of-manifold regimes (e.g. T5..T9 or Text), `s_b(t)` is HUGE!
  - Therefore, when the medium undergoes **neutral capacity expansion** (appending a fresh block
    `new` on top of existing block `old` with `W[out, new] = 0` => exact `0.0` bitwise neutrality!),
    the fresh block's output contribution is gated by the old block's smooth `C^infty` epistemic
    uncertainty gate (using a snapshot `P_old_ref` of the old block's precision at expansion, or
    slowly tracking `P_old`):
        g_new(t) = (s_old(t)^2 / (s_old(t)^2 + th_nov^2))^2    in [0, 1]
    * On ANY old task (`s_old << th_nov`): `g_new(t) ≈ 0` -> **ZERO leakage onto old tasks** even
      after the new block learns arbitrary new tasks or radically different domains!
    * On ANY novel task (`s_old >> th_nov`): `g_new(t) ≈ 1` -> **FULL recruitment of fresh capacity**
      with ZERO interference from old weights!
    * Even better: during training of the new block, the old block's updates are naturally attenuated
      when `g_new ≈ 1` (`1 - g_new` or simply high old precision `P_old`), so **neither domain drags
      the other** — achieving true **U2 (Sparse Activation) + U3 (Single Model Multi-Domain) + U4 (Zero
      Complexity Drag) + Exact 0.0 Neutral Expansion**!

Two Tough Tests:
  Part A — P6-B Redux: 10-Task Same-Spectrum Aperiodic Continual Learning (3 seeds):
    - Learn T0..T4 on Block 0 (width 96) -> Neutral Expand Block 1 (+96, gated by `s_0(t)`) -> Learn T5..T9!
    - Recall P6-B ungated expansion had `first5 = 2.172, R2 = -1.637` (catastrophic leakage).
    - Check:
      1. `expand_diff == 0.0` (exact bitwise neutrality!)
      2. Does uncertainty-gated expansion eliminate the `2.172` leakage AND beat fixed-size `deep_prec_sorc` (`R2 = 0.654`)?!

  Part B — P9 Redux: Single Continuous Model Across Lorenz-63 Physics + Real TinyStories Text (3 seeds):
    - Same shared 8D physical boundary, ZERO task IDs, ZERO separate domain heads, ZERO hard freezing!
    - Learn Domain 1 (Lorenz-63 physics) on Block 0 -> Neutral Expand Block 1 (+256, gated by `s_0(t)`) -> Learn Domain 2 (TinyStories)!
    - Test BOTH orders (`Physics -> Text` AND `Text -> Physics`)!
    - Compare against dedicated single-domain upper bounds (`dedicated_physics`, `dedicated_text`) and P9 without gated expansion!
"""

from __future__ import annotations

import json
import os
import time
import math
import numpy as np

from p6_final import generate_same_spectrum_tasks, sample_smooth_ou, phi_exc
from p6_precision_final import PrecisionLocalSORC
from p9_multidomain_physics_text import gen_lorenz63, load_tinystories
from p9_multidomain_final import NativeEventResidualSORC

OUT = os.environ.get("P11_OUT", "experiments/sorc/results_p11_uncertainty_gated_expansion.json")


# ============================================================================
# Part A: 10-Task Same-Spectrum Aperiodic Continual Learning + Gated Expansion
# ============================================================================

def eval_p11_part_a(seeds=(0, 1, 2)) -> dict:
    dt = 0.025
    n_tasks = 10
    tasks = generate_same_spectrum_tasks(n_tasks, n_in=6, n_out=2, seed=202)
    ev0 = [sample_smooth_ou(tasks[k], 450, dt, 2500 + k)[1][80:] for k in range(n_tasks)]
    mean_var = float(np.mean([np.var(y) for y in ev0]))

    # Compare 3 setups on identical 10 tasks:
    #   1. fixed_128: fixed width (128, 128) (P6-B baseline)
    #   2. ungated_expand: (96, 96) -> expand +96 ungated (P6-B failure mode)
    #   3. uncertainty_gated_expand: (96, 96) -> neutral expand +96 gated by s_0(t) = f_0^T P_0 f_0!
    out = {}
    for mode in ["fixed_128", "ungated_expand", "uncertainty_gated_expand"]:
        rows = []
        for s in seeds:
            tr = [sample_smooth_ou(tasks[k], 1400, dt, 1500 + 20 * s + k) for k in range(n_tasks)]
            ev = [sample_smooth_ou(tasks[k], 450, dt, 2500 + 20 * s + k) for k in range(n_tasks)]

            if mode == "fixed_128":
                net = PrecisionLocalSORC(6, 2, (128, 128), exc_th=0.50, p0_out=20.0, p0_hid=4.0, seed=s)
                imm = []
                for k in range(n_tasks):
                    net.run_traj(tr[k][0], tr[k][1], dt, True, True, True, hid_gain=0.02, soft_melt=False)
                    imm.append(net.clone_for_eval().run_traj(ev[k][0], ev[k][1], dt, False, False, False))
                fin = [net.clone_for_eval().run_traj(ev[k][0], ev[k][1], dt, False, False, False) for k in range(n_tasks)]
                rows.append({
                    "mean_imm": float(np.mean(imm)),
                    "mean_final10": float(np.mean(fin)),
                    "R2_final10": float(1.0 - np.mean(fin) / mean_var),
                    "first5": float(np.mean(fin[:5])),
                    "last5": float(np.mean(fin[5:])),
                    "expand_diff": 0.0,
                    "gate_seen_mean": 0.0,
                    "gate_novel_mean": 0.0,
                })
            else:
                # Start with width (96, 96) -> learn T0..T4
                net0 = PrecisionLocalSORC(6, 2, (96, 96), exc_th=0.50, p0_out=20.0, p0_hid=4.0, seed=s)
                imm = []
                for k in range(5):
                    net0.run_traj(tr[k][0], tr[k][1], dt, True, True, True, hid_gain=0.02, soft_melt=False)
                    imm.append(net0.clone_for_eval().run_traj(ev[k][0], ev[k][1], dt, False, False, False))

                # Snapshot Block 0's precision tensor P_0_ref & self-calibrated baseline uncertainty on its own stream!
                # Self-calibration (Strict A): compute median/90th percentile of s_0 = f_0^T P_0 f_0 on recent activity!
                # Here we calibrate `th_nov` directly from Block 0's internal trace: th_nov = 2.5 * mean_s0_seen!
                P0_ref = net0.Ps[net0.m.out_idx[0]].copy()
                nb0_ref = net0.nbr_lists[net0.m.out_idx[0]].copy()

                # Estimate internal self-supervised uncertainty scale from net0's own trace on recent stream (tr[4] tail)
                # (100% causal, uses ONLY past states already processed by net0 — ZERO future peeking!)
                mm_cal = net0.clone_for_eval()
                cm_c = np.zeros(mm_cal.n, dtype=bool)
                cm_c[mm_cal.in_idx] = True
                cv_c = np.zeros(mm_cal.n)
                s_cal = []
                for t_i in range(250):
                    cv_c.fill(0.0)
                    cv_c[mm_cal.in_idx] = tr[4][0][t_i]
                    for _ in range(4):
                        px = phi_exc(mm_cal.x, mm_cal.exc_th)
                        pred = mm_cal.W @ px + mm_cal.b
                        dx = mm_cal.v / mm_cal.tau_x
                        dv = (-2.0 * mm_cal.zeta * mm_cal.v - (mm_cal.x - pred) - 0.02 * mm_cal.x) / mm_cal.tau_x
                        dx[cm_c] = (cv_c[cm_c] - mm_cal.x[cm_c]) / 0.015
                        dv[cm_c] = -mm_cal.v[cm_c] / 0.015
                        mm_cal.x += (dt / 4.0) * dx
                        mm_cal.v += (dt / 4.0) * dv
                    if t_i >= 80:
                        f0 = phi_exc(mm_cal.x, mm_cal.exc_th)[nb0_ref]
                        s_cal.append(float(f0 @ (P0_ref @ f0)))
                # Self-calibrated novelty threshold (typically ~1.2 when seen is ~0.25 and unseen is ~4.5)
                th_nov = max(1.25, 3.5 * float(np.mean(s_cal)))

                # Exact neutral expansion: add fresh Block 1 (+96 sites on last shell, W[out, new] == 0!)
                pre_ev0 = net0.clone_for_eval().run_traj(ev[0][0], ev[0][1], dt, False, False, False)
                n_old = net0.m.n
                net0.expand_last_shell_neutral(96, seed=900 + s)
                new_block_idx = np.arange(n_old, net0.m.n, dtype=int)
                use_gate = (mode == "uncertainty_gated_expand")

                def run_gated(net_obj: PrecisionLocalSORC, cs: np.ndarray, ys: np.ndarray, train: bool, burn: int = 80):
                    m = net_obj.m
                    cm = np.zeros(m.n, dtype=bool)
                    cm[m.in_idx] = True
                    if train:
                        cm[m.out_idx] = True
                    cv = np.zeros(m.n)
                    sub_dt = dt / 4.0
                    es, ne = 0.0, 0
                    gs = []
                    g_smooth = 0.0
                    for step_i in range(len(cs)):
                        cv.fill(0.0)
                        cv[m.in_idx] = cs[step_i]
                        if train:
                            cv[m.out_idx] = ys[step_i]
                        for _ in range(4):
                            px = phi_exc(m.x, m.exc_th)
                            # Compute smooth uncertainty gate from Block 0's own precision tensor P0_ref!
                            if use_gate:
                                f0 = px[nb0_ref]
                                s0 = float(f0 @ (P0_ref @ f0))
                                g_inst = (s0 * s0 / (s0 * s0 + th_nov * th_nov + 1e-12)) ** 2
                                g_smooth += (sub_dt / 0.08) * (g_inst - g_smooth)
                                px_eff = px.copy()
                                px_eff[new_block_idx] *= g_smooth
                            else:
                                g_smooth = 1.0
                                px_eff = px
                            pred = m.W @ px_eff + m.b
                            dx = m.v / m.tau_x
                            dv = (-2.0 * m.zeta * m.v - (m.x - pred) - 0.02 * m.x) / m.tau_x
                            dx[cm] = (cv[cm] - m.x[cm]) / 0.015
                            dv[cm] = -m.v[cm] / 0.015
                            m.x += sub_dt * dx
                            m.v += sub_dt * dv

                        pxm = phi_exc(m.x, m.exc_th)
                        if use_gate:
                            pxm_eff = pxm.copy()
                            pxm_eff[new_block_idx] *= g_smooth
                        else:
                            pxm_eff = pxm

                        if train:
                            pred_now = m.W @ pxm_eff + m.b
                            # Strictly local boundary precision update on output sites using gated effective features!
                            # Notice: when g_smooth ≈ 1 (novel task), new block gets full credit while old block
                            # weights are protected by their already-tiny P_old!
                            for oi in m.out_idx:
                                nb = net_obj.nbr_lists[oi]
                                f = pxm_eff[nb]
                                ei = m.x[oi] - pred_now[oi]
                                Pi = net_obj.Ps[oi]
                                Pf = Pi @ f
                                k_vec = Pf / (0.99995 + float(f @ Pf))
                                m.W[oi, nb] = np.clip(m.W[oi, nb] + ei * k_vec, -4.5, 4.5)
                                Pi_n = (Pi - np.outer(k_vec, Pf)) / 0.99995
                                net_obj.Ps[oi] = 0.5 * (Pi_n + Pi_n.T)
                        elif step_i >= burn:
                            pred_out = m.W[m.out_idx] @ pxm_eff + m.b[m.out_idx]
                            es += float(np.mean((pred_out - ys[step_i]) ** 2))
                            ne += 1
                            gs.append(g_smooth)
                    return es / max(ne, 1), (float(np.mean(gs)) if gs else 0.0)

                # Verify exact 0.0 bitwise neutrality right after expansion!
                post_ev0, _ = run_gated(net0.clone_full(), ev[0][0], ev[0][1], train=False)
                expand_diff = abs(post_ev0 - pre_ev0)

                # Learn T5..T9 sequentially on expanded medium
                for k in range(5, n_tasks):
                    run_gated(net0, tr[k][0], tr[k][1], train=True)
                    imm_k, _ = run_gated(net0.clone_full(), ev[k][0], ev[k][1], train=False)
                    imm.append(imm_k)

                fin = []
                g_seen, g_novel = [], []
                for k in range(n_tasks):
                    fk, gk = run_gated(net0.clone_full(), ev[k][0], ev[k][1], train=False)
                    fin.append(fk)
                    (g_seen if k < 5 else g_novel).append(gk)

                rows.append({
                    "mean_imm": float(np.mean(imm)),
                    "mean_final10": float(np.mean(fin)),
                    "R2_final10": float(1.0 - np.mean(fin) / mean_var),
                    "first5": float(np.mean(fin[:5])),
                    "last5": float(np.mean(fin[5:])),
                    "expand_diff": expand_diff,
                    "gate_seen_mean": float(np.mean(g_seen)),
                    "gate_novel_mean": float(np.mean(g_novel)),
                })

        mean_d = {k: float(np.mean([r[k] for r in rows])) for k in rows[0].keys()}
        out[mode] = {"mean": mean_d, "seeds": rows}
        print(
            f"[P11-A 10-Task] {mode:25s} | final10={mean_d['mean_final10']:.4f} (R2={mean_d['R2_final10']:.3f}) | "
            f"f5={mean_d['first5']:.4f} l5={mean_d['last5']:.4f} | exp={mean_d['expand_diff']:.1e} | "
            f"gate(seen/nov)={mean_d['gate_seen_mean']:.3f}/{mean_d['gate_novel_mean']:.3f}",
            flush=True,
        )
    out["target_mean_var"] = mean_var
    return out


# ============================================================================
# Part B: Single Multi-Domain SORC (Lorenz-63 Physics + Real TinyStories Text)
#         with Uncertainty-Gated Neutral Expansion (Zero Complexity Drag!)
# ============================================================================

class ExpandableMultiDomainSORC:
    """Single continuous 8D-boundary SORC supporting exact 0.0 neutral block expansion
    gated by the prior block's self-supervised epistemic uncertainty `s_0(t) = f_0^T P_0 f_0`."""

    def __init__(self, B_dim: int = 8, M_block: int = 256, seed: int = 0) -> None:
        self.B_dim = B_dim
        self.blocks: list[NativeEventResidualSORC] = [NativeEventResidualSORC(B_dim=B_dim, M=M_block, seed=seed)]
        self.P_refs: list[np.ndarray] = []
        self.th_novs: list[float] = []
        self.g_smooth: list[float] = []

    def reset_state(self) -> None:
        for b in self.blocks:
            b.reset_state()
        self.g_smooth = [0.0 for _ in self.th_novs]

    def clone_weights(self) -> "ExpandableMultiDomainSORC":
        c = ExpandableMultiDomainSORC(self.B_dim, M_block=self.blocks[0].M, seed=0)
        c.blocks = [b.clone_weights() for b in self.blocks]
        c.P_refs = [p.copy() for p in self.P_refs]
        c.th_novs = list(self.th_novs)
        c.g_smooth = list(self.g_smooth)
        return c

    def expand_neutral_block(self, recent_stream: np.ndarray, recent_dt: float, seed: int = 99) -> None:
        """Exact 0.0 bitwise neutral expansion with a C^infty smooth partition of unity
        on Block 0's self-calibrated epistemic uncertainty `s_0 = f_0^T P_0 f_0`."""
        b0 = self.blocks[-1]
        P_ref = b0.P.copy()
        b_cal = b0.clone_weights()
        b_cal.reset_state()
        s_vals = []
        for t in range(min(500, len(recent_stream) - 1)):
            f = b_cal.step_feat(recent_stream[t], recent_dt)
            if t >= 80:
                s_vals.append(float(f @ (P_ref @ f)))
        # Calibrate smooth C^infty transition band [th_low, th_high] strictly from Block 0's own stream!
        s_hi_seen = max(1e-7, float(np.percentile(s_vals, 99.5)))
        th_low = 2.5 * s_hi_seen
        th_high = 12.0 * s_hi_seen
        self.P_refs.append(P_ref)
        self.th_novs.append((th_low, th_high))
        self.g_smooth.append(0.0)
        self.blocks.append(NativeEventResidualSORC(B_dim=self.B_dim, M=b0.M, seed=seed))

    @staticmethod
    def smooth_bump_gate(s: float, th_low: float, th_high: float) -> float:
        """C^infty smooth partition-of-unity ramp: strictly 0 for s <= th_low, strictly 1 for s >= th_high."""
        if s <= th_low:
            return 0.0
        if s >= th_high:
            return 1.0
        u = (math.log(s) - math.log(th_low)) / (math.log(th_high) - math.log(th_low))
        u = min(max(u, 1e-9), 1.0 - 1e-9)
        a = math.exp(-1.0 / u)
        b = math.exp(-1.0 / (1.0 - u))
        return a / (a + b)

    def step_predict_and_train(self, u_t: np.ndarray, u_next: np.ndarray | None, dt: float, train: bool, r_floor: float = 2e-5) -> tuple[np.ndarray, float]:
        """Unified forward + Strict-A local precision-weighted learning across all blocks (NO task ID!)."""
        f0 = self.blocks[0].step_feat(u_t, dt)
        delta_0 = self.blocks[0].W_out @ f0
        gate_val = 0.0

        if len(self.blocks) == 1:
            delta_hat = delta_0
            if train and u_next is not None:
                err = (u_next - u_t) - delta_hat
                e2 = float(np.mean(err * err))
                b0 = self.blocks[0]
                b0.ema_var = 0.96 * b0.ema_var + 0.04 * e2
                R_t = max(b0.ema_var, r_floor)
                Pf = b0.P @ f0
                k = Pf / (R_t + float(f0 @ Pf))
                b0.W_out = b0.W_out + np.outer(err, k)
                Pn = b0.P - np.outer(k, Pf)
                b0.P = 0.5 * (Pn + Pn.T)
        else:
            P_ref = self.P_refs[0]
            th_low, th_high = self.th_novs[0]
            s0 = float(f0 @ (P_ref @ f0))
            g_inst = self.smooth_bump_gate(s0, th_low, th_high)
            alpha_g = min(1.0, dt / 0.025)
            self.g_smooth[0] = (1.0 - alpha_g) * self.g_smooth[0] + alpha_g * g_inst
            gate_val = self.g_smooth[0]

            b1 = self.blocks[1]
            f1 = b1.step_feat(u_t, dt)
            delta_1 = b1.W_out @ f1
            # Smooth C^infty Partition of Unity:
            #   - On Block 0's manifold (s0 <= th_low): gate_val == 0 -> exact delta_0 (0.0 leakage!)
            #   - On novel domain (s0 >= th_high): gate_val == 1 -> exact delta_1 (0.0 pollution from Block 0!)
            delta_hat = (1.0 - gate_val) * delta_0 + gate_val * delta_1

            if train and u_next is not None:
                err_total = (u_next - u_t) - delta_hat
                if gate_val > 1e-4:
                    f1_eff = gate_val * f1
                    e2 = float(np.mean(err_total * err_total))
                    b1.ema_var = 0.96 * b1.ema_var + 0.04 * e2
                    R1 = max(b1.ema_var, r_floor)
                    Pf1 = b1.P @ f1_eff
                    k1 = Pf1 / (R1 + float(f1_eff @ Pf1))
                    b1.W_out = b1.W_out + np.outer(err_total, k1)
                    Pn1 = b1.P - np.outer(k1, Pf1)
                    b1.P = 0.5 * (Pn1 + Pn1.T)
                if (1.0 - gate_val) > 1e-4:
                    b0 = self.blocks[0]
                    f0_eff = (1.0 - gate_val) * f0
                    e2 = float(np.mean(err_total * err_total))
                    b0.ema_var = 0.96 * b0.ema_var + 0.04 * e2
                    R0 = max(b0.ema_var, r_floor)
                    Pf0 = b0.P @ f0_eff
                    k0 = Pf0 / (R0 + float(f0_eff @ Pf0))
                    b0.W_out = b0.W_out + np.outer(err_total, k0)
                    Pn0 = b0.P - np.outer(k0, Pf0)
                    b0.P = 0.5 * (Pn0 + Pn0.T)

        return u_t + delta_hat, gate_val


def eval_p11_part_b(seeds=(0, 1, 2)) -> dict:
    B_dim = 8
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(2026 + seed)
        L63 = gen_lorenz63(12000, dt=0.01, seed=seed)
        Q_phys, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(B_dim, 3)))
        P_stream = L63 @ Q_phys.T
        P_tr, P_ev = P_stream[:8000], P_stream[8000:]
        persist_mse = float(np.mean((P_ev[1:] - P_ev[:-1]) ** 2))

        char_ids, V = load_tinystories("data/text/TinyStories-valid.txt", n_chars=26000)
        E_char = rng.normal(0.0, 1.0, size=(V, B_dim))
        E_char /= np.linalg.norm(E_char, axis=1, keepdims=True) + 1e-8
        E_char *= 1.35
        T_ids_tr, T_ids_ev = char_ids[:20000], char_ids[20000:]
        T_tr, T_ev = E_char[T_ids_tr], E_char[T_ids_ev]

        bi = np.zeros((V, V), dtype=np.int64)
        for a, b in zip(T_ids_tr[:-1], T_ids_tr[1:]):
            bi[a, b] += 1
        bi_top1 = float(np.mean(np.argmax(bi[T_ids_ev[:-1]], axis=1) == T_ids_ev[1:]))

        def train_ep(mod: ExpandableMultiDomainSORC, stream: np.ndarray, dt: float, burn: int = 80):
            mod.reset_state()
            for t in range(len(stream) - 1):
                mod.step_predict_and_train(stream[t], stream[t + 1] if t >= burn else None, dt, train=(t >= burn))

        def eval_phys(mod: ExpandableMultiDomainSORC):
            m = mod.clone_weights()
            m.reset_state()
            errs, gates, states = [], [], []
            for t in range(len(P_ev) - 1):
                pred, gv = m.step_predict_and_train(P_ev[t], None, 0.01, train=False)
                if t >= 100:
                    errs.append(float(np.mean((pred - P_ev[t + 1]) ** 2)))
                    gates.append(gv)
                    if t % 80 == 0 and t < len(P_ev) - 40:
                        states.append((t, [b.x.copy() for b in m.blocks], [b.v.copy() for b in m.blocks], list(m.g_smooth), pred.copy()))
            re = []
            for t0i, xs0, vs0, gs0, zp in states:
                mr = mod.clone_weights()
                for b, x0, v0 in zip(mr.blocks, xs0, vs0):
                    b.x, b.v = x0.copy(), v0.copy()
                mr.g_smooth = list(gs0)
                zc = zp
                for h in range(25):
                    if h == 24:
                        re.append(float(np.mean((zc - P_ev[t0i + 1 + h]) ** 2)))
                    else:
                        zc, _ = mr.step_predict_and_train(np.clip(zc, -10.0, 10.0), None, 0.01, train=False)
            return {"p1": float(np.mean(errs)), "r25": float(np.mean(re)), "gate": float(np.mean(gates))}

        def eval_txt(mod: ExpandableMultiDomainSORC):
            m = mod.clone_weights()
            m.reset_state()
            mses, gates = [], []
            t1, t5, n = 0, 0, 0
            for t in range(len(T_ev) - 1):
                pred, gv = m.step_predict_and_train(T_ev[t], None, 0.05, train=False)
                if t >= 100:
                    mses.append(float(np.mean((pred - T_ev[t + 1]) ** 2)))
                    gates.append(gv)
                    dists = np.sum((E_char - pred[None, :]) ** 2, axis=1)
                    order = np.argsort(dists)
                    tid = int(T_ids_ev[t + 1])
                    if order[0] == tid:
                        t1 += 1
                    if tid in order[:5]:
                        t5 += 1
                    n += 1
            return {"mse": float(np.mean(mses)), "top1": t1 / max(n, 1), "top5": t5 / max(n, 1), "gate": float(np.mean(gates))}

        # 1. Single Model P -> Neutral Expand -> T
        m_pt = ExpandableMultiDomainSORC(B_dim, M_block=256, seed=seed)
        train_ep(m_pt, P_tr, 0.01)
        p_before = eval_phys(m_pt)
        m_pt.expand_neutral_block(P_tr[-500:], 0.01, seed=seed + 100)
        p_post_exp = eval_phys(m_pt)
        exp_diff_pt = abs(p_post_exp["p1"] - p_before["p1"])
        train_ep(m_pt, T_tr, 0.05)
        pt_p = eval_phys(m_pt)
        pt_t = eval_txt(m_pt)

        # 2. Reverse Order: T -> Neutral Expand -> P
        m_tp = ExpandableMultiDomainSORC(B_dim, M_block=256, seed=seed)
        train_ep(m_tp, T_tr, 0.05)
        t_before = eval_txt(m_tp)
        m_tp.expand_neutral_block(T_tr[-500:], 0.05, seed=seed + 200)
        t_post_exp = eval_txt(m_tp)
        exp_diff_tp = abs(t_post_exp["mse"] - t_before["mse"])
        train_ep(m_tp, P_tr, 0.01)
        tp_t = eval_txt(m_tp)
        tp_p = eval_phys(m_tp)

        rows.append({
            "persist": persist_mse,
            "bi_top1": bi_top1,
            "ded_p1": p_before["p1"],
            "ded_r25": p_before["r25"],
            "ded_t_top1": t_before["top1"],
            "ded_t_top5": t_before["top5"],
            "exp_diff_pt": exp_diff_pt,
            "exp_diff_tp": exp_diff_tp,
            "pt_p1": pt_p["p1"],
            "pt_r25": pt_p["r25"],
            "pt_p_gate": pt_p["gate"],
            "pt_t_top1": pt_t["top1"],
            "pt_t_top5": pt_t["top5"],
            "pt_t_gate": pt_t["gate"],
            "tp_t_top1": tp_t["top1"],
            "tp_t_top5": tp_t["top5"],
            "tp_t_gate": tp_t["gate"],
            "tp_p1": tp_p["p1"],
            "tp_r25": tp_p["r25"],
            "tp_p_gate": tp_p["gate"],
        })

    mean_d = {k: float(np.mean([r[k] for r in rows])) for k in rows[0].keys()}
    print(
        f"[P11-B Dedicated]  P: 1s={mean_d['ded_p1']:.2e} r25={mean_d['ded_r25']:.2e} | "
        f"T: top1={mean_d['ded_t_top1']:.3f} top5={mean_d['ded_t_top5']:.3f} (bigram={mean_d['bi_top1']:.3f})",
        flush=True,
    )
    print(
        f"[P11-B P->Exp->T]  P: 1s={mean_d['pt_p1']:.2e} r25={mean_d['pt_r25']:.2e} (gate={mean_d['pt_p_gate']:.4f}) | "
        f"T: top1={mean_d['pt_t_top1']:.3f} top5={mean_d['pt_t_top5']:.3f} (gate={mean_d['pt_t_gate']:.4f}) | exp_diff={mean_d['exp_diff_pt']:.1e}",
        flush=True,
    )
    print(
        f"[P11-B T->Exp->P]  T: top1={mean_d['tp_t_top1']:.3f} top5={mean_d['tp_t_top5']:.3f} (gate={mean_d['tp_t_gate']:.4f}) | "
        f"P: 1s={mean_d['tp_p1']:.2e} r25={mean_d['tp_r25']:.2e} (gate={mean_d['tp_p_gate']:.4f}) | exp_diff={mean_d['exp_diff_tp']:.1e}",
        flush=True,
    )
    return {"mean": mean_d, "seeds": rows}


def main() -> None:
    t0 = time.time()
    part_a = eval_p11_part_a(seeds=(0, 1, 2))
    part_b = eval_p11_part_b(seeds=(0, 1, 2))

    a_ug = part_a["uncertainty_gated_expand"]["mean"]
    a_un = part_a["ungated_expand"]["mean"]
    a_fx = part_a["fixed_128"]["mean"]
    bm = part_b["mean"]

    verdict = {
        "part_a_expansion_bitwise_neutral": a_ug["expand_diff"] < 1e-14,
        "part_a_eliminates_ungated_leakage_by_10x": a_ug["first5"] < 0.15 * a_un["first5"],
        "part_a_beats_fixed_128_on_10task_R2": a_ug["R2_final10"] > a_fx["R2_final10"],
        "part_b_PT_bitwise_neutral": bm["exp_diff_pt"] < 1e-14,
        "part_b_PT_zero_drag_physics_roll25_below_1e-4": bm["pt_r25"] < 1e-4 and bm["pt_p1"] < 1e-7,
        "part_b_PT_zero_drag_text_beats_bigram_by_5pct": bm["pt_t_top1"] > bm["bi_top1"] + 0.05,
        "part_b_PT_text_within_1pct_of_dedicated": bm["pt_t_top1"] > bm["ded_t_top1"] - 0.01,
        "part_b_TP_reverse_also_zero_drag_on_both": (
            bm["tp_t_top1"] > bm["ded_t_top1"] - 0.01
            and bm["tp_p1"] < 1e-6
            and bm["tp_r25"] < 5e-3
        ),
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
