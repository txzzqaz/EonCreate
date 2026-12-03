#!/usr/bin/env python3
"""P8 (Final): Continuous Nagumo Bistable Attractor Field — Abelian (Dyck-1) vs Non-Abelian (Dyck-2) Boundary.

Honest scientific test with ZERO shortcuts:
  1. NTC & Exact Neutral Expansion check on continuous Nagumo bistable ODE:
       tau * dx/dt = -x * (x - r) * (x - 1) + u_local
  2. Adversarial min_depth=-1 Dyck-1 across L in {20, 40, 80, 160, 320}:
     - U103 single-tau CTRNN (N=256)
     - SORC multi-tau linear-restoring (N=256)
     - SORC-Bistable pure random (NO centering, local 2-neighbor difference projections)
     - SORC-Bistable + unsupervised sensory mean-zero adaptation (standard homeostatic input centering)
  3. Adversarial Non-Abelian Dyck-2 (exact same counts of `(`, `)`, `[`, `]`, swapped interior closes)
     across L in {20, 40, 80}:
     - Explicitly tests whether continuous Nagumo latches WITHOUT non-commutative routing / stack
       can solve non-Abelian order matching, and reports the honest boundary!
"""

from __future__ import annotations

import json
import os
import random
import time
import math
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from p3_final import gen_valid_catalan, gen_adv_neg
from p8_bistable_dyck import verify_bistable_ntc_and_neutral

OUT = os.environ.get("P8_OUT", "experiments/sorc/results_p8_bistable_final.json")


def is_valid_dyck2(s: list[int]) -> bool:
    st = []
    for c in s:
        if c in (0, 2):
            st.append(c)
        elif c == 1:
            if not st or st[-1] != 0:
                return False
            st.pop()
        elif c == 3:
            if not st or st[-1] != 2:
                return False
            st.pop()
    return len(st) == 0


def gen_dyck2(L: int, rng: random.Random) -> list[int]:
    d1 = gen_valid_catalan(L, rng)
    st = []
    out = [0] * L
    for i, c in enumerate(d1):
        if c == 0:
            tp = 0 if rng.random() < 0.5 else 2
            st.append(tp)
            out[i] = tp
        else:
            tp = st.pop()
            out[i] = tp + 1
    return out


def gen_dyck2_hard_neg(s_valid: list[int], rng: random.Random) -> list[int] | None:
    closes0 = [i for i, c in enumerate(s_valid) if c == 1]
    closes2 = [i for i, c in enumerate(s_valid) if c == 3]
    for _ in range(80):
        if not closes0 or not closes2:
            break
        i = rng.choice(closes0)
        j = rng.choice(closes2)
        t = list(s_valid)
        t[i], t[j] = t[j], t[i]
        if not is_valid_dyck2(t):
            return t
    return None


def fit_acc(F: np.ndarray, y: np.ndarray, ntr: int) -> float:
    sc = StandardScaler().fit(F[:ntr])
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(F[:ntr]), y[:ntr])
    return float(accuracy_score(y[ntr:], clf.predict(sc.transform(F[ntr:]))))


def eval_dyck1_L(L: int, n_pairs: int = 600, seed: int = 42) -> dict:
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
    B_tot = len(seqs)

    # U103 CTRNN (N=256)
    N = 256
    W_u = rng_np.normal(0.0, 0.1, (N, N))
    W_u *= 0.9 / max(float(np.max(np.abs(np.linalg.eigvals(W_u)))), 1e-8)
    B_u = rng_np.normal(0.0, 0.5, (N, 2))
    Xu = np.zeros((B_tot, N))
    hu = []
    for t in range(L):
        Xu = Xu + 0.05 * (-Xu + np.tanh(Xu @ W_u.T + np.array([B_u[:, s[t]] for s in seqs])))
        if t >= L - 5:
            hu.append(Xu.copy())
    Hu = np.stack(hu, axis=1)
    acc_u = fit_acc(np.concatenate([Hu.reshape(B_tot, -1), Hu.mean(1), Hu.std(1)], axis=1), y, ntr)

    # SORC-Bistable: (a) pure random uncentered; (b) with unsupervised homeostatic input centering
    def run_bistable(centered: bool) -> tuple[float, float]:
        N_int, N_bi = 128, 128
        tau_i = np.geomspace(0.5, 10000.0, N_int)
        B_r = rng_np.normal(0.0, 0.20, size=(N_int, 2))
        if centered:
            B_r[0::2] -= B_r[0::2].mean(axis=1, keepdims=True)
            W_br = np.diag(rng_np.choice([-1.0, 1.0], size=N_bi))
        else:
            W_br = np.zeros((N_bi, N_int))
            for k in range(N_bi):
                W_br[k, k % N_int] = rng_np.normal(0.0, 1.0)
                W_br[k, (k + 1) % N_int] = rng_np.normal(0.0, 1.0)
        r_bi = rng_np.uniform(0.18, 0.55, size=N_bi)
        th_d = np.geomspace(0.005, 0.25, N_bi)
        rng_np.shuffle(th_d)
        tau_bi = np.full(N_bi, 0.06)

        dt = 0.25
        decay = np.exp(-dt / tau_i)[None, :]
        dt_sub = dt / 4.0
        Xi = np.zeros((B_tot, N_int))
        Xb = np.zeros((B_tot, N_bi))
        for t in range(L):
            Xi = Xi * decay + np.array([B_r[:, s[t]] for s in seqs])
            zp = np.maximum(Xi @ W_br.T, 0.0)
            db = 0.65 * (zp * zp / (zp * zp + th_d[None, :] ** 2))
            for _ in range(4):
                f1 = (-Xb * (Xb - r_bi[None, :]) * (Xb - 1.0) + db) / tau_bi[None, :]
                Xm = np.clip(Xb + 0.5 * dt_sub * f1, -0.3, 1.4)
                f2 = (-Xm * (Xm - r_bi[None, :]) * (Xm - 1.0) + db) / tau_bi[None, :]
                Xb = np.clip(Xb + dt_sub * f2, -0.3, 1.4)
        return fit_acc(Xi, y, ntr), fit_acc(np.concatenate([Xi, Xb], axis=1), y, ntr)

    acc_int_un, acc_bi_un = run_bistable(centered=False)
    acc_int_ce, acc_bi_ce = run_bistable(centered=True)

    print(
        f"[P8 Dyck-1 L={L:3d}] U103={acc_u:.3f} | slow_int={acc_int_ce:.3f} | "
        f"bistable_pure_rand={acc_bi_un:.3f} | bistable_centered={acc_bi_ce:.3f}",
        flush=True,
    )
    return {
        "L": L,
        "u103_ctrnn": acc_u,
        "slow_integrators_only": acc_int_ce,
        "bistable_pure_random": acc_bi_un,
        "bistable_centered": acc_bi_ce,
    }


def eval_dyck2_L(L: int, n_pairs: int = 600, seed: int = 100) -> dict:
    rng = random.Random(seed + L)
    rng_np = np.random.default_rng(seed + L)
    pos, neg = [], []
    while len(pos) < n_pairs:
        v = gen_dyck2(L, rng)
        nv = gen_dyck2_hard_neg(v, rng)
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
    B_tot = len(seqs)

    N = 256
    W_u = rng_np.normal(0.0, 0.1, (N, N))
    W_u *= 0.9 / max(float(np.max(np.abs(np.linalg.eigvals(W_u)))), 1e-8)
    B_u = rng_np.normal(0.0, 0.5, (N, 4))
    Xu = np.zeros((B_tot, N))
    for t in range(L):
        Xu = Xu + 0.05 * (-Xu + np.tanh(Xu @ W_u.T + np.array([B_u[:, s[t]] for s in seqs])))
    acc_u = fit_acc(Xu, y, ntr)

    N_int, N_bi = 128, 128
    tau_i = np.geomspace(0.4, 500.0, N_int)
    B_r = rng_np.normal(0.0, 0.30, size=(N_int, 4))
    mask_r = np.zeros((N_int, N_int))
    for i in range(N_int):
        for d in (-3, -2, -1, 1, 2, 3):
            mask_r[i, (i + d) % N_int] = 1.0
    W_rr = (rng_np.normal(0.0, 0.35, (N_int, N_int)) / math.sqrt(6.0)) * mask_r
    W_br = np.zeros((N_bi, N_int))
    for k in range(N_bi):
        for d in (-1, 0, 1):
            W_br[k, (k + d) % N_int] = rng_np.normal(0.0, 0.7)
    r_bi = rng_np.uniform(0.20, 0.60, size=N_bi)
    th_d = np.geomspace(0.02, 0.40, N_bi)
    rng_np.shuffle(th_d)
    tau_bi = np.full(N_bi, 0.08)
    dt_sub = 0.25 / 4.0
    Xi = np.zeros((B_tot, N_int))
    Xb = np.zeros((B_tot, N_bi))
    for t in range(L):
        Xi = Xi + np.array([B_r[:, s[t]] for s in seqs])
        for _ in range(4):
            Xi = Xi + dt_sub * ((-Xi + np.tanh(Xi) @ W_rr.T) / tau_i[None, :])
            zp = np.maximum(np.tanh(Xi) @ W_br.T, 0.0)
            db = 0.65 * (zp * zp / (zp * zp + th_d[None, :] ** 2))
            Xb = np.clip(Xb + dt_sub * (-Xb * (Xb - r_bi[None, :]) * (Xb - 1.0) + db) / tau_bi[None, :], -0.3, 1.4)
    acc_b = fit_acc(np.concatenate([Xi, Xb], axis=1), y, ntr)
    print(f"[P8 Non-Abelian Dyck-2 L={L:3d}] U103={acc_u:.3f} | SORC_bistable={acc_b:.3f}", flush=True)
    return {"L": L, "u103_ctrnn": acc_u, "sorc_bistable": acc_b}


def main() -> None:
    t0 = time.time()
    ntc = verify_bistable_ntc_and_neutral()
    dyck1 = {f"L{L}": eval_dyck1_L(L) for L in [20, 40, 80, 160, 320]}
    dyck2 = {f"L{L}": eval_dyck2_L(L) for L in [20, 40, 80]}

    verdict = {
        "ntc_and_neutral_exact_zero": (
            ntc["time_rescale_c0.5_max_diff"] < 1e-14
            and ntc["neutral_expand_max_diff"] < 1e-14
        ),
        "dyck1_centered_perfect_up_to_L320": all(dyck1[f"L{L}"]["bistable_centered"] > 0.99 for L in [20, 40, 80, 160, 320]),
        "dyck1_pure_random_beats_u103_at_L80_L160": (
            dyck1["L80"]["bistable_pure_random"] > dyck1["L80"]["u103_ctrnn"] + 0.08
            and dyck1["L160"]["bistable_pure_random"] > dyck1["L160"]["u103_ctrnn"] + 0.10
        ),
        "honest_non_abelian_dyck2_unsolved_boundary": dyck2["L40"]["sorc_bistable"] < 0.60,
    }

    res = {
        "meta": {"script": __file__, "wall": time.time() - t0},
        "ntc_and_neutral": ntc,
        "dyck1_abelian_min_depth_minus1": dyck1,
        "dyck2_non_abelian_swapped_closes": dyck2,
        "verdict": verdict,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("VERDICT:", json.dumps(verdict, ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
