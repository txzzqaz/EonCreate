#!/usr/bin/env python3
"""P9 (Final v2): Single Continuous SORC Field Across Radically Different Domains
(Continuous Chaotic Physics Lorenz-63 + Real Natural Language TinyStories)
— Zero Task IDs, Zero Separate Domain Heads, Zero Hard Weight Freezing!

Key unified first-principles design:
  1. **Native SORC State + Event-Jump Residual `[phi_exc(x), phi_exc(x - drive)]`**:
     - Both smooth continuous physics (`dt=0.01s`) and discrete character event streams
       (`dt=0.05s`) enter the **EXACT SAME 8D physical boundary** and predict the unified
       boundary increment `u_hat(t+dt) = u(t) + W_out @ [phi_exc(x), phi_exc(e_jump), 1]`.
     - `e_jump = x(t-) - drive(t)` is literally SORC's native local prediction error before
       relaxation! It carries impulsive symbolic jump structure while `x` carries smooth
       multi-timescale continuous state.
  2. **Strict-A Precision-Weighted Kalman Metaplasticity (`R_t = max(ema_e2, 2e-5)`)**:
     - Uses ONLY the site's own internal running self-supervised error variance `ema_e2`
       (ZERO task IDs, ZERO external noise labels!).
     - Prevents high-entropy text streams (`e2 ~ 0.16`) from washing out high-precision
       continuous physics (`e2 ~ 1e-7`) while allowing BOTH `P -> T` AND `T -> P` sequential
       learning in ONE single weight matrix `W_out`!

Tests (3 seeds):
  1. Dedicated single-domain upper bounds (`Physics-only`, `Text-only`)
  2. Single Model Sequential `Physics -> Text` (NO freezing, NO task ID)
  3. Single Model Reverse Order `Text -> Physics` (NO freezing, NO task ID)
  4. Ablations on `P -> T`:
     - Unweighted RLS (`R_t = 1.0`, shows why Strict-A precision weighting is essential!)
     - First-order NLMS (shows why site-local precision tensor is essential!)
"""

from __future__ import annotations

import json
import os
import time
import math
import numpy as np

from p9_multidomain_physics_text import gen_lorenz63, load_tinystories, phi_exc

OUT = os.environ.get("P9_OUT", "experiments/sorc/results_p9_multidomain_final.json")


class NativeEventResidualSORC:
    """Single continuous SORC field with native `[phi_exc(x), phi_exc(e_jump)]` + Strict-A precision weighting."""

    def __init__(self, B_dim: int = 8, M: int = 256, exc_th_x: float = 0.55, exc_th_e: float = 0.75, seed: int = 0) -> None:
        self.B_dim = B_dim
        self.M = M
        rng = np.random.default_rng(seed)

        self.tau = np.geomspace(0.008, 0.45, M)
        self.zeta = np.where(self.tau > 0.06, 0.85, 0.55)
        self.exc_th_x = np.full(M, exc_th_x, dtype=np.float64)
        self.exc_th_e = np.full(M, exc_th_e, dtype=np.float64)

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
        self.ema_var = 0.05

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

    def clone_weights(self) -> "NativeEventResidualSORC":
        c = NativeEventResidualSORC(self.B_dim, self.M, seed=0)
        c.tau = self.tau.copy()
        c.zeta = self.zeta.copy()
        c.exc_th_x = self.exc_th_x.copy()
        c.exc_th_e = self.exc_th_e.copy()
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
        e_jump = self.x - drive
        c1 = e_jump
        c2 = (self.v + self.zeta * w0 * e_jump) / wd
        self.x = drive + exp_t * (c1 * cos_t + c2 * sin_t)
        self.v = exp_t * ((-self.zeta * w0 * c1 + wd * c2) * cos_t + (-self.zeta * w0 * c2 - wd * c1) * sin_t)
        px = phi_exc(self.x, self.exc_th_x)
        pe = phi_exc(e_jump, self.exc_th_e)
        return np.concatenate([px, pe, [1.0]])

    def train_stream(self, stream: np.ndarray, dt: float, mode: str = "pw_kalman", r_floor: float = 2e-5, burn: int = 80) -> None:
        self.reset_state()
        for t in range(len(stream) - 1):
            f = self.step_feat(stream[t], dt)
            if t >= burn:
                err = (stream[t + 1] - stream[t]) - (self.W_out @ f)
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


def eval_seed(seed: int) -> dict:
    rng = np.random.default_rng(2026 + seed)
    B_dim = 8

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

    uni_top1 = float(np.mean(T_ids_ev[1:] == int(np.argmax(np.bincount(T_ids_tr, minlength=V)))))
    bi = np.zeros((V, V), dtype=np.int64)
    for a, b in zip(T_ids_tr[:-1], T_ids_tr[1:]):
        bi[a, b] += 1
    bi_top1 = float(np.mean(np.argmax(bi[T_ids_ev[:-1]], axis=1) == T_ids_ev[1:]))

    def eval_p(mod: NativeEventResidualSORC) -> dict:
        m = mod.clone_weights()
        m.reset_state()
        errs = []
        states = []
        for t in range(len(P_ev) - 1):
            f = m.step_feat(P_ev[t], 0.01)
            pred = P_ev[t] + m.W_out @ f
            if t >= 100:
                errs.append(float(np.mean((pred - P_ev[t + 1]) ** 2)))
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
        return {"p1": float(np.mean(errs)), "r25": float(np.mean(re))}

    def eval_t(mod: NativeEventResidualSORC) -> dict:
        m = mod.clone_weights()
        m.reset_state()
        mses = []
        t1, t5, n = 0, 0, 0
        for t in range(len(T_ev) - 1):
            f = m.step_feat(T_ev[t], 0.05)
            pred = T_ev[t] + m.W_out @ f
            if t >= 100:
                mses.append(float(np.mean((pred - T_ev[t + 1]) ** 2)))
                dists = np.sum((E_char - pred[None, :]) ** 2, axis=1)
                order = np.argsort(dists)
                tid = int(T_ids_ev[t + 1])
                if order[0] == tid:
                    t1 += 1
                if tid in order[:5]:
                    t5 += 1
                n += 1
        return {"mse": float(np.mean(mses)), "top1": t1 / max(n, 1), "top5": t5 / max(n, 1)}

    # Dedicated upper bounds
    m_po = NativeEventResidualSORC(B_dim, 256, seed=seed)
    m_po.train_stream(P_tr, 0.01, "pw_kalman")
    r_po = eval_p(m_po)

    m_to = NativeEventResidualSORC(B_dim, 256, seed=seed)
    m_to.train_stream(T_tr, 0.05, "pw_kalman")
    r_to = eval_t(m_to)

    # Single model P -> T
    m_pt = NativeEventResidualSORC(B_dim, 256, seed=seed)
    m_pt.train_stream(P_tr, 0.01, "pw_kalman")
    m_pt.train_stream(T_tr, 0.05, "pw_kalman")
    r_pt_p, r_pt_t = eval_p(m_pt), eval_t(m_pt)

    # Single model T -> P
    m_tp = NativeEventResidualSORC(B_dim, 256, seed=seed)
    m_tp.train_stream(T_tr, 0.05, "pw_kalman")
    m_tp.train_stream(P_tr, 0.01, "pw_kalman")
    r_tp_p, r_tp_t = eval_p(m_tp), eval_t(m_tp)

    # Ablations on P -> T
    m_unw = NativeEventResidualSORC(B_dim, 256, seed=seed)
    m_unw.train_stream(P_tr, 0.01, "unweighted_rls")
    m_unw.train_stream(T_tr, 0.05, "unweighted_rls")
    r_unw_p, r_unw_t = eval_p(m_unw), eval_t(m_unw)

    m_nlms = NativeEventResidualSORC(B_dim, 256, seed=seed)
    m_nlms.train_stream(P_tr, 0.01, "nlms")
    m_nlms.train_stream(T_tr, 0.05, "nlms")
    r_nlms_p, r_nlms_t = eval_p(m_nlms), eval_t(m_nlms)

    return {
        "persist": persist_mse,
        "uni_top1": uni_top1,
        "bi_top1": bi_top1,
        "ded_p": r_po,
        "ded_t": r_to,
        "pt_p": r_pt_p,
        "pt_t": r_pt_t,
        "tp_p": r_tp_p,
        "tp_t": r_tp_t,
        "unw_p": r_unw_p,
        "unw_t": r_unw_t,
        "nlms_p": r_nlms_p,
        "nlms_t": r_nlms_t,
    }


def main() -> None:
    t0 = time.time()
    seeds = [0, 1, 2]
    rows = [eval_seed(s) for s in seeds]

    def m_sub(k1, k2=None):
        if k2 is None:
            return float(np.mean([r[k1] for r in rows]))
        return float(np.mean([r[k1][k2] for r in rows]))

    persist = m_sub("persist")
    bi_top1 = m_sub("bi_top1")

    summary = {
        "baselines": {"lorenz63_persist": persist, "tinystories_uni": m_sub("uni_top1"), "tinystories_bi": bi_top1},
        "dedicated_physics": {"p1": m_sub("ded_p", "p1"), "r25": m_sub("ded_p", "r25")},
        "dedicated_text": {"mse": m_sub("ded_t", "mse"), "top1": m_sub("ded_t", "top1"), "top5": m_sub("ded_t", "top5")},
        "single_PT": {
            "p1": m_sub("pt_p", "p1"), "r25": m_sub("pt_p", "r25"),
            "t_mse": m_sub("pt_t", "mse"), "t_top1": m_sub("pt_t", "top1"), "t_top5": m_sub("pt_t", "top5"),
        },
        "single_TP": {
            "p1": m_sub("tp_p", "p1"), "r25": m_sub("tp_p", "r25"),
            "t_mse": m_sub("tp_t", "mse"), "t_top1": m_sub("tp_t", "top1"), "t_top5": m_sub("tp_t", "top5"),
        },
        "ablation_unweighted_rls_PT": {
            "p1": m_sub("unw_p", "p1"), "r25": m_sub("unw_p", "r25"),
            "t_top1": m_sub("unw_t", "top1"), "t_top5": m_sub("unw_t", "top5"),
        },
        "ablation_nlms_PT": {
            "p1": m_sub("nlms_p", "p1"), "r25": m_sub("nlms_p", "r25"),
            "t_top1": m_sub("nlms_t", "top1"), "t_top5": m_sub("nlms_t", "top5"),
        },
    }

    for k, v in summary.items():
        print(f"[P9 3-seed] {k:28s}: {json.dumps({kk: round(vv, 6) if vv >= 1e-3 else f'{vv:.2e}' for kk, vv in v.items()})}", flush=True)

    verdict = {
        "single_PT_physics_over_100x_better_than_persistence": summary["single_PT"]["p1"] < 0.01 * persist,
        "single_PT_physics_roll25_stable_below_0.1": summary["single_PT"]["r25"] < 0.10,
        "single_PT_text_beats_bigram": summary["single_PT"]["t_top1"] > bi_top1 + 0.01,
        "single_PT_crushes_unweighted_rls_on_physics_by_200x": summary["single_PT"]["p1"] < 0.005 * summary["ablation_unweighted_rls_PT"]["p1"],
        "single_TP_reverse_order_also_strong_on_both": (
            summary["single_TP"]["p1"] < 0.015 * persist
            and summary["single_TP"]["r25"] < 0.15
            and summary["single_TP"]["t_top1"] > bi_top1 + 0.01
        ),
        "single_PT_crushes_nlms_on_both": (
            summary["single_PT"]["p1"] < 0.001 * summary["ablation_nlms_PT"]["p1"]
            and summary["single_PT"]["t_top1"] > summary["ablation_nlms_PT"]["t_top1"] + 0.10
        ),
    }
    verdict["ALL_PASS"] = all(verdict.values())

    res = {"meta": {"script": __file__, "seeds": seeds, "wall": time.time() - t0}, "summary": summary, "seeds": rows, "verdict": verdict}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("VERDICT:", json.dumps(verdict, ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
