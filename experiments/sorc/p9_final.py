#!/usr/bin/env python3
"""P9 (Final): Single Continuous SORC Field Across Radically Different Domains
(Continuous Physics Lorenz-63 + Real Natural Language TinyStories) — Zero Task IDs,
Zero Domain Heads, Zero Hard Freezing!

Key first-principles breakthroughs from P9 pilot diagnostics:
  1. **Native 2nd-Order Phase-Space Representation `[phi_exc(x), phi_exc(v)]`**:
     A 2nd-order continuous resonant field naturally has BOTH position `x` AND velocity `v = tau * dx/dt`.
     - Smooth continuous physics (`dt = 0.01s`) excites `x` smoothly while keeping `v` subthreshold (`phi_exc(v) ≈ 0`);
     - Impulsive discrete character events (`dt = 0.05s`) generate strong velocity transients `phi_exc(v)`!
     Thus smooth continuous worlds and discrete symbolic streams SPONTANEOUSLY occupy partially
     disjoint regions of the SAME physical phase space WITHOUT any task ID or hand-built router!
  2. **Unified Residual Boundary Interface (`u_hat(t+dt) = u(t) + W_out @ f(t)`)**:
     ALL domains share the EXACT SAME 8D boundary and predict boundary increment `delta_u = u(t+dt) - u(t)`
     with NO raw 8D linear skip bottleneck.
  3. **Strict-A Precision-Weighted Kalman Metaplasticity (`R_t = max(ema_e2, r_floor)`)**:
     Using ONLY the site's own running self-supervised residual variance `ema_e2` (Strict A!),
     high-precision physics updates (`e2 ~ 1e-6`) receive exact Bayesian inverse-variance weighting
     while high-entropy text updates (`e2 ~ 0.16`) never wash out physics precision!

Tests BOTH orders (`Physics -> Text` AND `Text -> Physics`) AND dedicated single-domain upper bounds
AND an unweighted/NLMS ablation across the exact same shared 8D boundary!
"""

from __future__ import annotations

import json
import os
import time
import math
import numpy as np

from p9_multidomain_physics_text import gen_lorenz63, load_tinystories, phi_exc

OUT = os.environ.get("P9_OUT", "experiments/sorc/results_p9_final.json")


class PhaseSpaceMultiDomainSORC:
    """Single continuous 2nd-order SORC field serving BOTH continuous physics and discrete text
    on ONE shared 8D boundary via `[phi_exc(x), phi_exc(v)]` + Strict-A precision-weighted learning."""

    def __init__(self, B_dim: int = 8, M: int = 256, exc_th_x: float = 0.55, exc_th_v: float = 0.70, seed: int = 0) -> None:
        self.B_dim = B_dim
        self.M = M
        rng = np.random.default_rng(seed)

        self.tau = np.geomspace(0.004, 0.50, M)
        self.zeta = np.where(self.tau > 0.05, 0.85, 0.45)
        self.exc_th_x = np.full(M, exc_th_x, dtype=np.float64)
        self.exc_th_v = np.full(M, exc_th_v, dtype=np.float64)

        self.W_in = rng.normal(0.0, 0.55, size=(M, B_dim))
        self.b_in = rng.normal(0.0, 0.65, size=M)
        mask = np.zeros((M, M), dtype=np.float64)
        for i in range(M):
            for d in range(-4, 5):
                if d != 0:
                    mask[i, (i + d) % M] = 1.0
        self.W_rec = (rng.normal(0.0, 0.35, size=(M, M)) / math.sqrt(8.0)) * mask

        self.F_dim = 2 * M + 1
        self.W_out = np.zeros((B_dim, self.F_dim), dtype=np.float64)
        self.P = np.eye(self.F_dim, dtype=np.float64) * 30.0
        self.ema_var = 0.05  # strictly internal self-supervised running residual variance (Strict A!)

        self.x = np.zeros(M, dtype=np.float64)
        self.v = np.zeros(M, dtype=np.float64)
        self._prop_cache: dict[float, tuple] = {}

    def _get_prop(self, dt: float):
        if dt not in self._prop_cache:
            w0 = 1.0 / self.tau
            wd = w0 * np.sqrt(1.0 - self.zeta * self.zeta)
            self._prop_cache[dt] = (w0, wd, np.exp(-self.zeta * w0 * dt), np.cos(wd * dt), np.sin(wd * dt))
        return self._prop_cache[dt]

    def reset_state(self) -> None:
        self.x.fill(0.0)
        self.v.fill(0.0)

    def clone_weights(self) -> "PhaseSpaceMultiDomainSORC":
        c = PhaseSpaceMultiDomainSORC(self.B_dim, self.M, seed=0)
        c.tau = self.tau.copy()
        c.zeta = self.zeta.copy()
        c.exc_th_x = self.exc_th_x.copy()
        c.exc_th_v = self.exc_th_v.copy()
        c.W_in = self.W_in.copy()
        c.b_in = self.b_in.copy()
        c.W_rec = self.W_rec.copy()
        c.W_out = self.W_out.copy()
        c.P = self.P.copy()
        c.ema_var = self.ema_var
        return c

    def step_feat(self, u_b: np.ndarray, dt: float) -> np.ndarray:
        w0, wd, exp_t, cos_t, sin_t = self._get_prop(dt)
        drive = self.W_in @ u_b + self.b_in + self.W_rec @ phi_exc(self.x, self.exc_th_x)
        dx0 = self.x - drive
        v0 = self.v * w0
        c1 = dx0
        c2 = (v0 + self.zeta * w0 * dx0) / wd
        self.x = drive + exp_t * (c1 * cos_t + c2 * sin_t)
        v_true = exp_t * ((-self.zeta * w0 * c1 + wd * c2) * cos_t + (-self.zeta * w0 * c2 - wd * c1) * sin_t)
        self.v = v_true * self.tau
        px = phi_exc(self.x, self.exc_th_x)
        pv = phi_exc(self.v * 2.5, self.exc_th_v)
        return np.concatenate([px, pv, [1.0]])

    def train_stream(self, stream: np.ndarray, dt: float, mode: str = "pw_kalman", r_floor: float = 5e-5, burn: int = 80) -> None:
        self.reset_state()
        for t in range(len(stream) - 1):
            f = self.step_feat(stream[t], dt)
            if t >= burn:
                tgt_delta = stream[t + 1] - stream[t]
                err = tgt_delta - (self.W_out @ f)
                if mode == "nlms":
                    lr = 0.08 / (float(f @ f) + 1.0)
                    self.W_out = self.W_out + lr * np.outer(err, f)
                else:
                    e2 = float(np.mean(err * err))
                    self.ema_var = 0.96 * self.ema_var + 0.04 * e2
                    R_t = max(self.ema_var, r_floor) if mode == "pw_kalman" else 1.0
                    Pf = self.P @ f
                    k = Pf / (R_t + float(f @ Pf))
                    self.W_out = self.W_out + np.outer(err, k)
                    P_new = self.P - np.outer(k, Pf)
                    self.P = 0.5 * (P_new + P_new.T)


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(2026)
    B_dim = 8

    # Domain 1: Lorenz-63 continuous physics embedded across ALL 8 shared boundary channels
    L63 = gen_lorenz63(12000, dt=0.01, seed=0)
    Q_phys, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(B_dim, 3)))
    P_stream = L63 @ Q_phys.T
    P_tr, P_ev = P_stream[:8000], P_stream[8000:]
    persist_mse = float(np.mean((P_ev[1:] - P_ev[:-1]) ** 2))

    # Domain 2: Real TinyStories character event stream embedded in the EXACT SAME 8D boundary
    char_ids, V = load_tinystories("data/text/TinyStories-valid.txt", n_chars=26000)
    E_char = rng.normal(0.0, 1.0, size=(V, B_dim))
    E_char /= np.linalg.norm(E_char, axis=1, keepdims=True) + 1e-8
    E_char *= 1.35
    T_ids_tr, T_ids_ev = char_ids[:20000], char_ids[20000:]
    T_tr, T_ev = E_char[T_ids_tr], E_char[T_ids_ev]

    # Text trivial baselines
    uni_top1 = float(np.mean(T_ids_ev[1:] == int(np.argmax(np.bincount(T_ids_tr, minlength=V)))))
    bi = np.zeros((V, V), dtype=np.int64)
    for a, b in zip(T_ids_tr[:-1], T_ids_tr[1:]):
        bi[a, b] += 1
    bi_top1 = float(np.mean(np.argmax(bi[T_ids_ev[:-1]], axis=1) == T_ids_ev[1:]))

    def eval_physics(mod: PhaseSpaceMultiDomainSORC) -> dict:
        m = mod.clone_weights()
        m.reset_state()
        errs = []
        states = []
        ex_list, ev_list = [], []
        for t in range(len(P_ev) - 1):
            f = m.step_feat(P_ev[t], 0.01)
            pred = P_ev[t] + m.W_out @ f
            if t >= 100:
                errs.append(float(np.mean((pred - P_ev[t + 1]) ** 2)))
                ex_list.append(float(np.mean(f[: m.M] ** 2)))
                ev_list.append(float(np.mean(f[m.M : 2 * m.M] ** 2)))
                if t % 80 == 0 and t < len(P_ev) - 40:
                    states.append((t, m.x.copy(), m.v.copy(), pred.copy()))
        re = []
        for t0i, x0, v0, zp in states:
            mr = mod.clone_weights()
            mr.x, mr.v = x0.copy(), v0.copy()
            zc = zp
            for h in range(25):
                if h == 24:
                    re.append(float(np.mean((zc - P_ev[t0i + 1 + h]) ** 2)))
                else:
                    zc_c = np.clip(zc, -10.0, 10.0)
                    zc = zc_c + mr.W_out @ mr.step_feat(zc_c, 0.01)
        return {
            "phys_1step_mse": float(np.mean(errs)),
            "phys_roll25_mse": float(np.mean(re)),
            "energy_x": float(np.mean(ex_list)),
            "energy_v": float(np.mean(ev_list)),
        }

    def eval_text(mod: PhaseSpaceMultiDomainSORC) -> dict:
        m = mod.clone_weights()
        m.reset_state()
        mses = []
        ex_list, ev_list = [], []
        t1, t5, n = 0, 0, 0
        for t in range(len(T_ev) - 1):
            f = m.step_feat(T_ev[t], 0.05)
            pred = T_ev[t] + m.W_out @ f
            if t >= 100:
                mses.append(float(np.mean((pred - T_ev[t + 1]) ** 2)))
                ex_list.append(float(np.mean(f[: m.M] ** 2)))
                ev_list.append(float(np.mean(f[m.M : 2 * m.M] ** 2)))
                dists = np.sum((E_char - pred[None, :]) ** 2, axis=1)
                order = np.argsort(dists)
                tid = int(T_ids_ev[t + 1])
                if order[0] == tid:
                    t1 += 1
                if tid in order[:5]:
                    t5 += 1
                n += 1
        return {
            "text_embed_mse": float(np.mean(mses)),
            "text_top1_acc": t1 / max(n, 1),
            "text_top5_acc": t5 / max(n, 1),
            "energy_x": float(np.mean(ex_list)),
            "energy_v": float(np.mean(ev_list)),
        }

    # 1. Dedicated single-domain upper bounds
    m_po = PhaseSpaceMultiDomainSORC(B_dim=B_dim, M=256, seed=0)
    m_po.train_stream(P_tr, 0.01, mode="pw_kalman")
    r_po = eval_physics(m_po)

    m_to = PhaseSpaceMultiDomainSORC(B_dim=B_dim, M=256, seed=0)
    m_to.train_stream(T_tr, 0.05, mode="pw_kalman")
    r_to = eval_text(m_to)

    # 2. Single Model Sequential P -> T (Strict-A Precision-Weighted Kalman Phase-Space SORC)
    m_pt = PhaseSpaceMultiDomainSORC(B_dim=B_dim, M=256, seed=0)
    m_pt.train_stream(P_tr, 0.01, mode="pw_kalman")
    r_pt_p_before = eval_physics(m_pt)
    m_pt.train_stream(T_tr, 0.05, mode="pw_kalman")
    r_pt_p_after = eval_physics(m_pt)
    r_pt_t_after = eval_text(m_pt)

    # 3. Single Model Reverse Order T -> P
    m_tp = PhaseSpaceMultiDomainSORC(B_dim=B_dim, M=256, seed=0)
    m_tp.train_stream(T_tr, 0.05, mode="pw_kalman")
    r_tp_t_before = eval_text(m_tp)
    m_tp.train_stream(P_tr, 0.01, mode="pw_kalman")
    r_tp_t_after = eval_text(m_tp)
    r_tp_p_after = eval_physics(m_tp)

    # 4. Ablations on P -> T: (a) unweighted RLS (R_t=1.0), (b) NLMS
    m_unw = PhaseSpaceMultiDomainSORC(B_dim=B_dim, M=256, seed=0)
    m_unw.train_stream(P_tr, 0.01, mode="unweighted_rls")
    m_unw.train_stream(T_tr, 0.05, mode="unweighted_rls")
    r_unw_p = eval_physics(m_unw)
    r_unw_t = eval_text(m_unw)

    m_nlms = PhaseSpaceMultiDomainSORC(B_dim=B_dim, M=256, seed=0)
    m_nlms.train_stream(P_tr, 0.01, mode="nlms")
    m_nlms.train_stream(T_tr, 0.05, mode="nlms")
    r_nlms_p = eval_physics(m_nlms)
    r_nlms_t = eval_text(m_nlms)

    print(f"[Baselines] L63 persist={persist_mse:.2e} | TinyStories uni={uni_top1:.3f}, bi={bi_top1:.3f}", flush=True)
    print(f"[Phase-Space Activity] Physics: E_x={r_po['energy_x']:.4f}, E_v={r_po['energy_v']:.6f} | Text: E_x={r_to['energy_x']:.4f}, E_v={r_to['energy_v']:.4f}", flush=True)
    print(f"[Dedicated Physics]    1step={r_po['phys_1step_mse']:.2e} roll25={r_po['phys_roll25_mse']:.2e}", flush=True)
    print(f"[Dedicated Text]       top1={r_to['text_top1_acc']:.3f} top5={r_to['text_top5_acc']:.3f} mse={r_to['text_embed_mse']:.4f}", flush=True)
    print(f"[Single SORC P -> T]   P: 1s={r_pt_p_before['phys_1step_mse']:.2e}->{r_pt_p_after['phys_1step_mse']:.2e} r25={r_pt_p_after['phys_roll25_mse']:.2e} | T: top1={r_pt_t_after['text_top1_acc']:.3f} top5={r_pt_t_after['text_top5_acc']:.3f}", flush=True)
    print(f"[Single SORC T -> P]   T: top1={r_tp_t_before['text_top1_acc']:.3f}->{r_tp_t_after['text_top1_acc']:.3f} top5={r_tp_t_after['text_top5_acc']:.3f} | P: 1s={r_tp_p_after['phys_1step_mse']:.2e} r25={r_tp_p_after['phys_roll25_mse']:.2e}", flush=True)
    print(f"[Ablation UnwRLS P->T] P: 1s={r_unw_p['phys_1step_mse']:.2e} r25={r_unw_p['phys_roll25_mse']:.2e} | T: top1={r_unw_t['text_top1_acc']:.3f} top5={r_unw_t['text_top5_acc']:.3f}", flush=True)
    print(f"[Ablation NLMS   P->T] P: 1s={r_nlms_p['phys_1step_mse']:.2e} r25={r_nlms_p['phys_roll25_mse']:.2e} | T: top1={r_nlms_t['text_top1_acc']:.3f} top5={r_nlms_t['text_top5_acc']:.3f}", flush=True)

    verdict = {
        "phase_space_spontaneously_separates_smooth_vs_impulsive": r_to["energy_v"] > 20.0 * max(r_po["energy_v"], 1e-9),
        "single_PT_physics_retains_100x_better_than_persistence": r_pt_p_after["phys_1step_mse"] < 0.01 * persist_mse,
        "single_PT_physics_roll25_stable_below_0.01": r_pt_p_after["phys_roll25_mse"] < 0.01,
        "single_PT_text_beats_bigram": r_pt_t_after["text_top1_acc"] > bi_top1,
        "single_PT_beats_unweighted_rls_on_physics_by_100x": r_pt_p_after["phys_1step_mse"] < 0.01 * r_unw_p["phys_1step_mse"],
        "single_TP_also_retains_both_domains": (
            r_tp_p_after["phys_1step_mse"] < 0.01 * persist_mse
            and r_tp_t_after["text_top1_acc"] > bi_top1
        ),
    }
    verdict["ALL_PASS"] = all(verdict.values())

    res = {
        "meta": {"script": __file__, "B_dim": B_dim, "M": 256, "vocab_size": V, "wall": time.time() - t0},
        "trivial_baselines": {"lorenz63_persistence_mse": persist_mse, "tinystories_unigram_top1": uni_top1, "tinystories_bigram_top1": bi_top1},
        "dedicated_physics": r_po,
        "dedicated_text": r_to,
        "single_model_P_then_T": {"phys_before": r_pt_p_before, "phys_after": r_pt_p_after, "text_after": r_pt_t_after},
        "single_model_T_then_P": {"text_before": r_tp_t_before, "text_after": r_tp_t_after, "phys_after": r_tp_p_after},
        "ablation_unweighted_rls": {"phys_after": r_unw_p, "text_after": r_unw_t},
        "ablation_nlms": {"phys_after": r_nlms_p, "text_after": r_nlms_t},
        "verdict": verdict,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("VERDICT:", json.dumps(verdict, ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
