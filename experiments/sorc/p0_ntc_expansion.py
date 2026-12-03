#!/usr/bin/env python3
"""P0: Near-Time Continuity (NTC), Exact Neutral Capacity Expansion, Projection,
and Local Predictive-Energy Self-Sustainment Verification for SORC.

Kill criteria:
  1. Time rescaling invariance (c in {0.5, 1.0, 2.0}): trajectory diff < 1e-3
  2. Non-grid arbitrary-t query consistency (dt=0.01 vs dt=0.0025 + irregular jumps): < 1e-3
  3. Exact neutral expansion (N=32 -> N=64): max diff on original 32 sites < 1e-14
  4. Projection consistency back to N=32: max diff < 1e-14
  5. Self-sustainment & local energy descent over 10,000 steps: finite, bounded, energy drops
"""

from __future__ import annotations

import json
import os
import time
import numpy as np

from sorc_core import SORCMedium, SORCParams

OUT = os.environ.get("P0_OUT", "experiments/sorc/results_p0_ntc_expansion.json")


def test_time_rescaling() -> dict:
    """Test N3: scaling time by c (t' = c*t, tau' = c*tau, u'(t') = u(t'/c)) yields identical state."""
    T_phys = 4.0
    dt_base = 0.005
    n_steps = int(round(T_phys / dt_base))

    def drive(t: float, n: int) -> np.ndarray:
        idx = np.arange(n, dtype=np.float64)
        return 0.5 * np.sin(1.3 * t + 0.4 * idx) + 0.3 * np.cos(0.7 * t - 0.2 * idx)

    ref_params = SORCParams()
    m_ref = SORCMedium(32, radius=3, params=ref_params, seed=7)
    for _ in range(n_steps):
        m_ref.step(dt_base, u_fn=lambda t: drive(t, 32), plastic_w=True, plastic_l=True, plastic_omega=True)

    diffs = {}
    for c in [0.5, 2.0]:
        p_c = SORCParams(
            tau_x_min=ref_params.tau_x_min * c,
            tau_x_max=ref_params.tau_x_max * c,
            tau_e=ref_params.tau_e * c,
            tau_a=ref_params.tau_a * c,
            tau_omega=ref_params.tau_omega * c,
            eta_w=ref_params.eta_w / c,
            alpha_w=ref_params.alpha_w / c,
            eta_l=ref_params.eta_l / c,
            alpha_l=ref_params.alpha_l / c,
        )
        m_c = SORCMedium(32, radius=3, params=p_c, seed=7)
        # Integrate for physical time c * T_phys with scaled step c * dt_base
        for _ in range(n_steps):
            m_c.step(
                dt_base * c,
                u_fn=lambda t_scaled, cc=c: drive(t_scaled / cc, 32),
                plastic_w=True,
                plastic_l=True,
                plastic_omega=True,
            )
        diffs[f"c={c}"] = {
            "max_x_diff": float(np.max(np.abs(m_c.x - m_ref.x))),
            "max_W_diff": float(np.max(np.abs(m_c.W - m_ref.W))),
            "max_L_diff": float(np.max(np.abs(m_c.L - m_ref.L))),
        }
    return diffs


def test_irregular_and_refinement() -> dict:
    """Test N1/N2/N4: step-size convergence & irregular-grid querying with finite event jumps."""
    T_phys = 5.0
    events = [(1.13, 0), (2.47, 1), (3.81, 2)]
    rng = np.random.default_rng(42)
    event_vecs = [rng.normal(0.0, 0.8, size=32) for _ in events]

    def drive(t: float) -> np.ndarray:
        return 0.4 * np.sin(0.9 * t + np.linspace(0, 2 * np.pi, 32, endpoint=False))

    def run_grid(dts_spec: str) -> Tuple[np.ndarray, float]:
        m = SORCMedium(32, radius=3, seed=11)
        ev_idx = 0
        # Build time breakpoints
        if dts_spec == "fine":
            grid = np.linspace(0.0, T_phys, 4001)
        elif dts_spec == "coarse":
            grid = np.linspace(0.0, T_phys, 1001)
        else:
            r = np.random.default_rng(99)
            pts = np.sort(r.uniform(0.0, T_phys, size=1000))
            grid = np.unique(np.concatenate([[0.0, T_phys], pts]))

        # Include exact event times in grid so jumps occur at identical physical times
        all_pts = np.unique(np.concatenate([grid, [et for et, _ in events]]))
        max_dt = 0.01  # numerical integrator stability sub-step (independent of query grid)
        for k in range(len(all_pts) - 1):
            t0, t1 = float(all_pts[k]), float(all_pts[k + 1])
            while ev_idx < len(events) and abs(events[ev_idx][0] - t0) < 1e-12:
                m.apply_event(event_vecs[ev_idx])
                ev_idx += 1
            dt_seg = t1 - t0
            if dt_seg > 0:
                n_sub = max(1, int(np.ceil(dt_seg / max_dt)))
                dt_sub = dt_seg / n_sub
                for _ in range(n_sub):
                    m.step(dt_sub, u_fn=drive, plastic_w=False)
        return m.x.copy(), float(np.max(np.abs(m.x)))

    x_fine, max_fine = run_grid("fine")
    x_coarse, _ = run_grid("coarse")
    x_irreg, _ = run_grid("irregular")

    return {
        "coarse_vs_fine_max_diff": float(np.max(np.abs(x_coarse - x_fine))),
        "irregular_vs_fine_max_diff": float(np.max(np.abs(x_irreg - x_fine))),
        "max_abs_x": max_fine,
    }


def test_neutral_expansion_and_projection() -> dict:
    """Test EXT: N=32 -> N=64 neutral expansion preserves old subspace to machine precision."""
    dt = 0.02
    rng = np.random.default_rng(5)
    u32 = rng.normal(0.0, 0.5, size=32)

    m_orig = SORCMedium(32, radius=3, seed=19)
    for _ in range(150):
        m_orig.step(dt, u_cont=u32, plastic_w=True, plastic_l=True, plastic_omega=True)

    m_exp = m_orig.clone()
    m_exp.expand_neutral(32)

    u64 = np.concatenate([u32, np.zeros(32, dtype=np.float64)])
    # Advance both without plasticity (pure neutral expansion check)
    for _ in range(200):
        m_orig.step(dt, u_cont=u32, plastic_w=False)
        m_exp.step(dt, u_cont=u64, plastic_w=False)

    max_diff_expand = float(np.max(np.abs(m_exp.x[:32] - m_orig.x)))
    max_e_diff_expand = float(np.max(np.abs(m_exp.e[:32] - m_orig.e)))

    # Project back to 32 and continue
    m_proj = m_exp.project(32)
    for _ in range(100):
        m_orig.step(dt, u_cont=u32, plastic_w=False)
        m_proj.step(dt, u_cont=u32, plastic_w=False)
    max_diff_proj = float(np.max(np.abs(m_proj.x - m_orig.x)))

    # Now drive new block with plasticity ON: verify non-neutral learning IS possible
    u64_active = np.concatenate([u32, rng.normal(0.0, 0.8, size=32)])
    for _ in range(200):
        m_exp.step(dt, u_cont=u64_active, plastic_w=True, plastic_l=True, plastic_omega=True)
    cross_w_norm = float(np.linalg.norm(m_exp.W[:32, 32:]) + np.linalg.norm(m_exp.W[32:, :32]))

    return {
        "expand_x_max_diff": max_diff_expand,
        "expand_e_max_diff": max_e_diff_expand,
        "project_x_max_diff": max_diff_proj,
        "post_plasticity_cross_W_norm": cross_w_norm,
    }


def test_self_sustainment_and_energy() -> dict:
    """Run 10,000 continuous steps (no reset) under structured periodic drive; check boundedness & error drop."""
    dt = 0.02
    n = 64
    p = SORCParams(zeta=0.60, eta_w=0.12, alpha_w=0.002, eta_l=0.10, gamma_l=0.35, kappa_omega=10.0)
    m = SORCMedium(n, radius=4, params=p, seed=23)
    rng = np.random.default_rng(23)
    pattern = rng.normal(0.0, 0.7, size=n)

    err_early = []
    err_late = []
    max_x = 0.0
    max_w = 0.0
    for step in range(10000):
        u = pattern * np.sin(0.5 * m.t)
        m.step(dt, u_cont=u, plastic_w=True, plastic_l=True, plastic_omega=True)
        mse = float(np.mean((m.x - m.predict(m.x, u)) ** 2))
        if 200 <= step < 500:
            err_early.append(mse)
        elif step >= 9500:
            err_late.append(mse)
        max_x = max(max_x, float(np.max(np.abs(m.x))))
        max_w = max(max_w, float(np.max(np.abs(m.W))))

    return {
        "steps": 10000,
        "finite": bool(np.all(np.isfinite(m.x)) and np.all(np.isfinite(m.W)) and np.all(np.isfinite(m.L))),
        "max_abs_x": max_x,
        "max_abs_W": max_w,
        "pred_mse_early": float(np.mean(err_early)),
        "pred_mse_late": float(np.mean(err_late)),
        "error_drop_ratio": float(np.mean(err_late) / max(np.mean(err_early), 1e-12)),
    }


def main() -> None:
    t0 = time.time()
    res = {
        "meta": {"script": __file__, "wall": 0.0},
        "time_rescaling": test_time_rescaling(),
        "irregular_and_refinement": test_irregular_and_refinement(),
        "neutral_expansion": test_neutral_expansion_and_projection(),
        "self_sustainment": test_self_sustainment_and_energy(),
    }

    p_rescale = all(v["max_x_diff"] < 1e-3 for v in res["time_rescaling"].values())
    p_irreg = (
        res["irregular_and_refinement"]["coarse_vs_fine_max_diff"] < 1e-3
        and res["irregular_and_refinement"]["irregular_vs_fine_max_diff"] < 1e-3
    )
    p_neutral = (
        res["neutral_expansion"]["expand_x_max_diff"] < 1e-14
        and res["neutral_expansion"]["project_x_max_diff"] < 1e-14
        and res["neutral_expansion"]["post_plasticity_cross_W_norm"] > 1e-3
    )
    p_sustain = (
        res["self_sustainment"]["finite"]
        and res["self_sustainment"]["max_abs_x"] < 20.0
        and res["self_sustainment"]["error_drop_ratio"] < 0.5
    )

    res["verdict"] = {
        "pass_time_rescaling": p_rescale,
        "pass_irregular_query": p_irreg,
        "pass_neutral_expansion": p_neutral,
        "pass_self_sustainment": p_sustain,
        "ALL_PASS": bool(p_rescale and p_irreg and p_neutral and p_sustain),
    }
    res["meta"]["wall"] = time.time() - t0

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
