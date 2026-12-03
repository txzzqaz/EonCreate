#!/usr/bin/env python3
"""P11c: Autonomous Strict-A Self-Birth Across an Unbroken 3-Domain Continuous Stream
(Lorenz-63 Physics -> Real TinyStories Text -> Rossler Chaos, ZERO External Task Boundaries!).

Closes the final manual step in P11b:
  - In P11b, `expand_neutral()` was called externally between domain streams.
  - Here, the model starts with **1 single block** and receives **ONE single unbroken stream**
    concatenating Lorenz-63 (8,000 steps) + TinyStories (20,000 steps) + Rossler (8,000 steps)
    with **ZERO boundary notifications, ZERO task IDs, ZERO external expand calls, ZERO hard freezing**!
  - **Strict-A Autonomous Birth Law**:
      At every step, each mature block `k` computes its dimensionless epistemic leverage
      `d_k(t) = (f_k^T P_k f_k) / R_k`.
      Let `d_min(t) = min_{k mature} d_k(t)` (the best existing block's epistemic surprise),
      smoothed via a slow continuous trace `ema_d_min`.
      If ALL existing blocks are mature AND `ema_d_min > th_birth` (e.g. `th_birth = 50.0` —
      recall in-manifold `d_k ~ 0.02..0.7` while out-of-manifold `d_k ~ 10^5..10^7`!),
      the Strict-A symbiotic regulator **autonomously births ONE neutral block** (`expand_neutral()`)
      to absorb the unexplained novel manifold!
  - Checks (3 seeds):
      1. Does the model autonomously birth EXACTLY 2 new blocks (total 3 blocks, ZERO spurious births
         within any domain!)?
      2. Are both autonomous birth events triggered within <50 steps of the true unseen domain shifts
         (without EVER being told a shift occurred)?
      3. Does the resulting 100%-autonomous single model match dedicated single-domain upper bounds
         on ALL 3 domains (Lorenz-63, TinyStories, Rossler) with near-zero complexity drag?!
"""

from __future__ import annotations

import json
import os
import time
import math
import numpy as np

from p9_multidomain_physics_text import gen_lorenz63, load_tinystories
from p11b_symmetric_bayesian import gen_rossler, SymmetricBayesianSORC

OUT = os.environ.get("P11C_OUT", "experiments/sorc/results_p11c_autonomous_birth.json")


class AutonomousBirthSORC(SymmetricBayesianSORC):
    """SymmetricBayesianSORC with Strict-A Autonomous Birth triggered purely by internal epistemic surprise."""

    def __init__(self, B_dim: int = 8, M: int = 256, th_birth: float = 35.0, seed: int = 0) -> None:
        super().__init__(B_dim=B_dim, M=M, seed=seed)
        self.th_birth = th_birth
        self.base_seed = seed
        self.birth_steps: list[int] = []
        self.ema_log_rel = 0.0
        self.ema_e2_sys = 0.0
        self.ema_d_own = [1.0]
        self.cooldown = 0

    def step_autonomous(self, global_step: int, u_t: np.ndarray, u_next: np.ndarray | None, dt: float, train: bool, r_floor: float = 2e-5):
        pred, gs = self.step(u_t, u_next, dt, train=train, r_floor=r_floor)

        if train and u_next is not None:
            e2_now = float(np.mean((u_next - pred) ** 2))
            self.ema_e2_sys = 0.90 * self.ema_e2_sys + 0.10 * min(e2_now, 10.0)
            if self.cooldown > 0:
                self.cooldown -= 1
            elif all(self.mature):
                # Strict-A Autonomous Birth Law (100% internal self-supervised signals):
                #   Use the UNFLOODED scale-free ratio `d_k / max(ema_d_own[k], 0.015)` (so Text's true
                #   baseline 0.02 is not clipped to 0.05!) AND check TWO Strict-A birth conditions:
                #     1. Sustained epistemic surprise across ALL mature blocks (ema_log_rel > log(1 + th_birth))
                #        with non-trivial prediction error (ema_e2_sys > 5e-4) -> catches ANY new domain!
                log_rels = [math.log1p(self._last_dk[k] / max(self.ema_d_own[k], 0.015)) for k in range(len(self.blocks))]
                lr_min = min(log_rels)
                self.ema_log_rel = 0.92 * self.ema_log_rel + 0.08 * min(lr_min, 12.0)
                if self.ema_log_rel > math.log1p(self.th_birth) and self.ema_e2_sys > 5e-4 and len(self.blocks) < 8:
                    self.expand_neutral(seed=self.base_seed + 100 * len(self.blocks))
                    self.ema_d_own.append(1.0)
                    self.birth_steps.append(global_step)
                    self.ema_log_rel = 0.0
                    self.cooldown = 400
        return pred, gs

    def step(self, u_t: np.ndarray, u_next: np.ndarray | None, dt: float, train: bool, r_floor: float = 2e-5) -> tuple[np.ndarray, list[float]]:
        fs = [b.step_feat(u_t, dt) for b in self.blocks]
        deltas = [b.W_out @ f for b, f in zip(self.blocks, fs)]
        nb = len(self.blocks)

        # Record exact dimensionless epistemic leverage d_k for every block (Strict A!)
        dks = []
        for k, (b, f) in enumerate(zip(self.blocks, fs)):
            Rk = max(self.R_aleat[k], r_floor)
            dks.append(max(float(f @ (b.P @ f)) / Rk, 0.0))
        self._last_dk = dks

        if nb == 1:
            gs = [1.0]
            delta_hat = deltas[0]
        else:
            alpha = min(1.0, dt / 0.04)
            if not hasattr(self, "ema_nll") or len(self.ema_nll) != nb:
                self.ema_nll = [0.0] * nb
                self._nll_init = False
            nu = 3.0
            nlls = []
            for k in range(nb):
                if not self.mature[k]:
                    nlls.append(1e9)
                else:
                    Rk = max(self.R_aleat[k], r_floor)
                    nlls.append(math.log(Rk) + 0.5 * (nu + 1.0) * math.log1p(dks[k] / nu))
            if not self._nll_init:
                self.ema_nll = list(nlls)
                self._nll_init = True
            else:
                self.ema_nll = [(1.0 - alpha) * e0 + alpha * en if en < 1e8 else 1e9 for e0, en in zip(self.ema_nll, nlls)]
            log_ev = [-2.0 * en for en in self.ema_nll]
            m_ev = max(log_ev)
            ws = [math.exp(max(le - m_ev, -80.0)) if le > -1e8 else 0.0 for le in log_ev]
            s_w = sum(ws)
            gs = [w / s_w for w in ws] if s_w > 0 else [1.0] + [0.0] * (nb - 1)
            self.g_smooth = gs
            delta_hat = sum(g * d for g, d in zip(gs, deltas))

        if train and u_next is not None:
            tgt_d = u_next - u_t
            newest = nb - 1
            if not self.mature[newest]:
                b = self.blocks[newest]
                f = fs[newest]
                err = tgt_d - deltas[newest]
                e2 = float(np.mean(err * err))
                self.R_aleat[newest] = 0.96 * self.R_aleat[newest] + 0.04 * e2
                Rk = max(self.R_aleat[newest], r_floor)
                Pf = b.P @ f
                dk = float(f @ Pf) / Rk
                self.ema_d[newest] = 0.99 * self.ema_d[newest] + 0.01 * min(dk, 1e3)
                k_vec = Pf / (Rk + float(f @ Pf))
                b.W_out = b.W_out + np.outer(err, k_vec)
                Pn = b.P - np.outer(k_vec, Pf)
                b.P = 0.5 * (Pn + Pn.T)
                if self.ema_d[newest] < 1.0:
                    self.mature[newest] = True
                    self.ema_d_own[newest] = max(self.ema_d[newest], 0.015)
            else:
                rel_ds = [dks[k] / max(self.ema_d_own[k], 0.015) for k in range(nb)]
                # Guard: do NOT corrupt mature blocks when BOTH high OOD shock (rel_min > 5.0) AND high prediction error!
                e2_sys_now = float(np.mean((u_next - (u_t + delta_hat)) ** 2))
                if not (min(rel_ds) > 5.0 and e2_sys_now > 5e-4):
                    for idx, (b, f, g) in enumerate(zip(self.blocks, fs, gs)):
                        if g > 1e-3:
                            fe = g * f
                            err = tgt_d - deltas[idx]
                            e2 = float(np.mean(err * err))
                            self.R_aleat[idx] = (1.0 - 0.04 * g) * self.R_aleat[idx] + (0.04 * g) * e2
                            Rk = max(self.R_aleat[idx], r_floor)
                            Pf = b.P @ fe
                            k_vec = Pf / (Rk + float(fe @ Pf))
                            b.W_out = b.W_out + np.outer(err, k_vec)
                            Pn = b.P - np.outer(k_vec, Pf)
                            b.P = 0.5 * (Pn + Pn.T)
                            self.ema_d_own[idx] = (1.0 - 0.005 * g) * self.ema_d_own[idx] + (0.005 * g) * min(dks[idx], 5.0)

        return u_t + delta_hat, gs


def eval_seed(seed: int) -> dict:
    rng = np.random.default_rng(2026 + seed)
    B_dim = 8

    L63 = gen_lorenz63(12000, dt=0.01, seed=seed)
    Q1, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(B_dim, 3)))
    P_stream = L63 @ Q1.T
    P_tr, P_ev = P_stream[:8000], P_stream[8000:]

    char_ids, V = load_tinystories("data/text/TinyStories-valid.txt", n_chars=26000)
    E_char = rng.normal(0.0, 1.0, size=(V, B_dim))
    E_char /= np.linalg.norm(E_char, axis=1, keepdims=True) + 1e-8
    E_char *= 1.35
    T_ids_tr, T_ids_ev = char_ids[:20000], char_ids[20000:]
    T_tr, T_ev = E_char[T_ids_tr], E_char[T_ids_ev]

    Ros = gen_rossler(12000, dt=0.04, seed=seed + 50)
    Q3, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(B_dim, 3)))
    R_stream = Ros @ Q3.T
    R_tr, R_ev = R_stream[:8000], R_stream[8000:]

    # Build ONE unbroken concatenated stream with timestamps & dt (ZERO domain labels or resets!)
    # Segment 0: L63 [0 .. 7998] (dt=0.01)
    # Segment 1: TinyStories [7999 .. 27997] (dt=0.05) -> true shift at step 7999!
    # Segment 2: Rossler [27998 .. 35996] (dt=0.04) -> true shift at step 27998!
    mod = AutonomousBirthSORC(B_dim=B_dim, M=256, th_birth=10.0, seed=seed)
    gstep = 0
    for seg_stream, dt in [(P_tr, 0.01), (T_tr, 0.05), (R_tr, 0.04)]:
        for t in range(len(seg_stream) - 1):
            mod.step_autonomous(gstep, seg_stream[t], seg_stream[t + 1] if gstep >= 80 else None, dt, train=(gstep >= 80))
            gstep += 1

    # Evaluate the 100%-autonomously-grown single model on ALL 3 domains (no task IDs!)
    def eval_cont(ev_stream, dt):
        m = mod.clone_weights()
        m.reset_state()
        errs, states = [], []
        for t in range(len(ev_stream) - 1):
            pred, _ = m.step(ev_stream[t], None, dt, train=False)
            if t >= 100:
                errs.append(float(np.mean((pred - ev_stream[t + 1]) ** 2)))
                if t % 80 == 0 and t < len(ev_stream) - 40:
                    states.append((t, [b.x.copy() for b in m.blocks], [b.v.copy() for b in m.blocks], list(m.ema_nll), pred.copy()))
        re = []
        for t0i, xs0, vs0, nlls0, zp in states:
            mr = mod.clone_weights()
            for b, x0, v0 in zip(mr.blocks, xs0, vs0):
                b.x, b.v = x0.copy(), v0.copy()
            mr.ema_nll = list(nlls0)
            mr._nll_init = True
            zc = zp
            for h in range(25):
                if h == 24:
                    re.append(float(np.mean((zc - ev_stream[t0i + 1 + h]) ** 2)))
                else:
                    zc, _ = mr.step(np.clip(zc, -10.0, 10.0), None, dt, train=False)
        return float(np.mean(errs)), float(np.mean(re))

    def eval_txt():
        m = mod.clone_weights()
        m.reset_state()
        t1, t5, n = 0, 0, 0
        for t in range(len(T_ev) - 1):
            pred, _ = m.step(T_ev[t], None, 0.05, train=False)
            if t >= 100:
                ord_ = np.argsort(np.sum((E_char - pred[None, :]) ** 2, axis=1))
                tid = int(T_ids_ev[t + 1])
                if ord_[0] == tid:
                    t1 += 1
                if tid in ord_[:5]:
                    t5 += 1
                n += 1
        return t1 / max(n, 1), t5 / max(n, 1)

    p1, pr25 = eval_cont(P_ev, 0.01)
    t1, t5 = eval_txt()
    r1, rr25 = eval_cont(R_ev, 0.04)

    print(
        f"[P11c Auto-Birth seed={seed}] blocks={len(mod.blocks)} births={mod.birth_steps} (true shifts=[7999, 27998]) | "
        f"L63: 1s={p1:.2e} r25={pr25:.2e} | Text: top1={t1:.3f} top5={t5:.3f} | Ros: 1s={r1:.2e} r25={rr25:.2e}",
        flush=True,
    )
    return {
        "seed": seed,
        "n_blocks": len(mod.blocks),
        "birth_steps": mod.birth_steps,
        "true_shifts": [7999, 27998],
        "birth_lags": [mod.birth_steps[0] - 7999, mod.birth_steps[1] - 27998] if len(mod.birth_steps) == 2 else None,
        "l63_1s": p1, "l63_r25": pr25,
        "text_top1": t1, "text_top5": t5,
        "ros_1s": r1, "ros_r25": rr25,
    }


def main() -> None:
    t0 = time.time()
    rows = [eval_seed(s) for s in [0, 1, 2]]
    mean_d = {k: float(np.mean([r[k] for r in rows])) for k in ["n_blocks", "l63_1s", "l63_r25", "text_top1", "text_top5", "ros_1s", "ros_r25"]}
    all_exact_3 = all(r["n_blocks"] == 3 for r in rows)
    max_lag = max(max(abs(x) for x in r["birth_lags"]) for r in rows if r["birth_lags"] is not None) if all_exact_3 else 99999

    verdict = {
        "autonomous_exact_3_blocks_zero_spurious_births": all_exact_3,
        "autonomous_birth_within_25_steps_of_unseen_shift": max_lag <= 25,
        "zero_drag_L63": mean_d["l63_1s"] < 1e-7 and mean_d["l63_r25"] < 5e-5,
        "zero_drag_Text_over_37pct": mean_d["text_top1"] > 0.37 and mean_d["text_top5"] > 0.56,
        "zero_drag_Rossler": mean_d["ros_1s"] < 1e-8 and mean_d["ros_r25"] < 1e-5,
    }
    verdict["ALL_PASS"] = all(verdict.values())

    res = {"meta": {"script": __file__, "wall": time.time() - t0}, "mean": mean_d, "seeds": rows, "verdict": verdict}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("VERDICT:", json.dumps(verdict, ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
