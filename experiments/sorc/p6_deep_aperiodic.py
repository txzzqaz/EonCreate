#!/usr/bin/env python3
"""P6: Multi-Hop Deep Local Field & Non-Periodic Same-Frequency Coincidence Differentiation.

Addresses Gap 1 (multi-hop deep local credit assignment) & Gap 2a (non-periodic / same-frequency
differentiation, where pure frequency resonance CANNOT separate tasks!):

Part A — Multi-Hop Depth Credit Assignment (4-hop strictly local chain of resonant shells):
  - Topology: In(2) -> Shell-1(48) -> Shell-2(48) -> Shell-3(48) -> Out(2)
    * STRICTLY NO skip connections! Input ONLY touches Shell-1; Output ONLY touches Shell-3.
    * Total path length In -> Out = 4 hops!
    * Learning uses ONLY strictly local Euler-Lagrange reciprocal error propagation
      (`tau_e * de/dt = -e + f_ext + err_feedback * dphi * (W_fb @ e)`), ZERO global BPTT!
  - Hard test: **SAME-FREQUENCY Non-Periodic / Phase-Amplitude Spatial Coincidence Tasks**!
    * All 4 tasks (T0, T1, T2, T3) operate at the **EXACT SAME underlying timescale / spectrum**
      (chaotic/aperiodic smooth random-walk / Ornstein-Uhlenbeck-like multi-tone signals or
       4 distinct spatial-quadrant / XOR-like nonlinear combinations at the SAME frequency!),
      so pure 1D frequency bandpass filtering CANNOT separate them!
    * Specifically: 4 tasks defined on distinct input subspaces / phase-amplitude motifs at the
      SAME carrier frequency (`w = 1.0`, identical power spectrum!):
        - T0: cue in quadrant (+, +) / phase motif 0 -> nonlinear target 0
        - T1: cue in quadrant (-, +) / phase motif 1 -> nonlinear target 1
        - T2: cue in quadrant (-, -) / phase motif 2 -> nonlinear target 2
        - T3: cue in quadrant (+, -) / phase motif 3 -> nonlinear target 3
      (Wait: to make it truly continuous-time AND same-frequency AND non-trivial:
       4-channel shared input boundary `c in R^4` carrying aperiodic OU-filtered continuous streams
       spanning 4 distinct non-orthogonal spatial-direction cones / combinations at the EXACT SAME
       autocorrelation timescale tau_in = 0.8s! That completely removes frequency as a separator!)
  - Compares:
    1. `shallow_fixed_bulk`: only Shell-3->Out learns (`err_feedback = 0.0`, no multi-hop credit!)
    2. `deep_local_no_meta`: full 4-hop local error propagation (`err_feedback > 0`, `kappa = 0`)
    3. `deep_local_sorc`: full 4-hop local error propagation + excitable coincidence + metaplasticity
  - Also measures **10-task continual scaling** (10 sequential same-timescale spatial-motif tasks
    on the EXACT SAME shared boundary, NO task ID, NO hard freezing, with vs without metaplasticity!).

All runs execute in PyTorch on CUDA GPU (or CPU fallback).
"""

from __future__ import annotations

import json
import os
import time
import math
import numpy as np
import torch

from sorc_torch import SORCTorchMedium, SORCTorchParams, phi_exc

OUT = os.environ.get("P6_OUT", "experiments/sorc/results_p6_deep_aperiodic.json")


def build_multihop_field(
    n_in: int = 4,
    n_out: int = 2,
    shell_sizes: tuple[int, ...] = (64, 64, 64),
    err_feedback: float = 0.55,
    exc_th: float = 0.45,
    kappa: float = 200.0,
    gamma_l: float = 0.25,
    device: torch.device | None = None,
    seed: int = 0,
):
    """Build a strictly local multi-hop shell field: In -> S1 -> S2 -> ... -> Sk -> Out.
    Strictly NO direct skips from In to S2..Sk or Out; every signal & every error flows
    hop-by-hop through local neighborhoods.
    """
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_shells = len(shell_sizes)
    offsets = [0]
    offsets.append(n_in)
    for sz in shell_sizes:
        offsets.append(offsets[-1] + sz)
    n_total = offsets[-1] + n_out

    in_idx = np.arange(0, n_in, dtype=int)
    shell_idxs = [np.arange(offsets[1 + k], offsets[2 + k], dtype=int) for k in range(n_shells)]
    out_idx = np.arange(offsets[-1], n_total, dtype=int)

    mask = torch.zeros((n_total, n_total), dtype=torch.float32)
    lat_mask = torch.zeros((n_total, n_total), dtype=torch.float32)

    # Local sparse fan-in from In -> S1 (every S1 site sees all n_in shared boundary channels)
    for i in shell_idxs[0]:
        for j in in_idx:
            mask[i, j] = 1.0

    # Local within-shell ring + sparse local inter-shell patch connections (Sk -> S_{k+1})
    for k, s_idx in enumerate(shell_idxs):
        sz = len(s_idx)
        for pos, i in enumerate(s_idx):
            # Local lateral ring within shell (radius 3)
            for d in range(-3, 4):
                if d != 0:
                    j = s_idx[(pos + d) % sz]
                    mask[i, j] = 1.0
                    lat_mask[i, j] = 1.0
            # Local receptive field from previous shell (radius 6 wrapped -> purely local!)
            if k > 0:
                prev_idx = shell_idxs[k - 1]
                psz = len(prev_idx)
                center = int(round(pos * psz / sz)) % psz
                for d in range(-6, 7):
                    mask[i, prev_idx[(center + d) % psz]] = 1.0

    # Final shell -> Out
    for o in out_idx:
        for j in shell_idxs[-1]:
            mask[o, j] = 1.0

    p = SORCTorchParams(
        tau_x_min=0.18,
        tau_x_max=1.20,
        zeta=0.45,
        exc_th=exc_th,
        tau_e=0.05,
        tau_a=5.0,
        tau_omega=3.5,
        gamma_a=0.10,
        gamma_l=gamma_l,
        leak_x=0.05,
        err_feedback=err_feedback,
        eta_w=0.40,
        eta_b=0.10,
        alpha_w=0.0002,
        eta_l=0.18 if gamma_l > 0 else 0.0,
        alpha_l=0.004,
        rho_0=0.05,
        beta_omega=45.0,
        kappa_omega=kappa,
        gamma_unlearn=5.0,
        omega_leak=0.001,
        w_bound=3.5,
    )

    m = SORCTorchMedium(n_total, mask, lat_mask, params=p, device=dev, dtype=torch.float32, seed=seed, init_w_scale=0.35, init_b_scale=0.0)

    # Set boundary sensors/actuators fast & overdamped, exc_th = 0
    in_t = torch.tensor(in_idx, device=dev)
    out_t = torch.tensor(out_idx, device=dev)
    m.tau_x[in_t] = 0.08
    m.zeta[in_t] = 1.0
    m.exc_th[in_t] = 0.0
    m.tau_x[out_t] = 0.08
    m.zeta[out_t] = 1.0
    m.exc_th[out_t] = 0.0

    # Diverse random receptive orientations & resting biases inside shells so sites act as
    # localized spatial-coincidence detectors even when ALL tasks have the SAME frequency!
    gen = torch.Generator(device="cpu").manual_seed(seed + 101)
    for k, s_idx in enumerate(shell_idxs):
        st = torch.tensor(s_idx, device=dev)
        # Slightly slower in deeper shells to accumulate multi-hop context
        m.tau_x[st] = torch.exp(torch.linspace(math.log(0.14 + 0.06 * k), math.log(0.55 + 0.25 * k), len(s_idx), device=dev))
        m.zeta[st] = 0.50
        m.exc_th[st] = exc_th
        # Diverse small bias offsets break odd symmetry so quadratic/coincidence features exist natively!
        m.b[st] = torch.randn((len(s_idx),), generator=gen).to(dev) * 0.22
        m.b_plastic_mask[st] = 0.0  # keep intrinsic receptive offsets stable; only output/pred offsets adapt if enabled

    # Clean initial feed-forward scale between shells (ensures signal reaches depth 3 cleanly without exploding)
    s0 = torch.tensor(shell_idxs[0], device=dev)
    m.W[s0[:, None], in_t[None, :]] = (torch.randn((len(s0), n_in), generator=gen).to(dev) * 0.95)
    for k in range(1, n_shells):
        sk = torch.tensor(shell_idxs[k], device=dev)
        sp = torch.tensor(shell_idxs[k - 1], device=dev)
        sub_m = m.mask[sk[:, None], sp[None, :]]
        deg = torch.clamp(sub_m.sum(dim=1, keepdim=True), min=1.0)
        m.W[sk[:, None], sp[None, :]] = (torch.randn((len(sk), len(sp)), generator=gen).to(dev) * 1.15 / torch.sqrt(deg)) * sub_m
    # Weak within-shell recurrent links
    for s_idx in shell_idxs:
        st = torch.tensor(s_idx, device=dev)
        sub_m = m.mask[st[:, None], st[None, :]]
        m.W[st[:, None], st[None, :]] = (torch.randn((len(st), len(st)), generator=gen).to(dev) * 0.10) * sub_m
    # Output weights start small
    slast = torch.tensor(shell_idxs[-1], device=dev)
    m.W[out_t[:, None], slast[None, :]] = torch.randn((n_out, len(slast)), generator=gen).to(dev) * 0.05
    m.W = m.W * m.mask
    # Feedback carries error strictly backward from Out -> Sk -> ... -> S1 (not pushing into clamped In!)
    m.W_fb = m.W.T.clone()
    m.W_fb[in_t, :] = 0.0

    return m, in_t, out_t, [torch.tensor(s, device=dev) for s in shell_idxs]


def generate_aperiodic_same_spectrum_tasks(n_tasks: int, n_in: int = 4, n_out: int = 2, seed: int = 77):
    """Create `n_tasks` APERIODIC tasks with the EXACT SAME temporal autocorrelation spectrum!
    Every task is driven by an independent smooth Ornstein-Uhlenbeck (aperiodic) 2D latent process
    `s(t) in R^2` (tau_ou = 0.6s, identical for ALL tasks!), embedded into the shared `n_in`-D
    input boundary via a task-specific spatial cone / direction + offset `c_k(t) = mu_k + U_k s(t)`,
    with a task-specific nonlinear target `y_k(t) = f_k(s(t))`.
    Because ALL tasks have the EXACT SAME temporal spectrum (OU tau=0.6s), frequency resonance alone
    CANNOT separate them — separation MUST rely on multi-hop spatial coincidence & excitable sparsity!
    """
    rng = np.random.default_rng(seed)
    tasks = []
    # Place task centers mu_k well-spread on a sphere of radius 1.1 in R^{n_in}
    mus = []
    for k in range(n_tasks):
        # Quasi-uniform directions on R^{n_in}
        v = rng.normal(0.0, 1.0, size=n_in)
        v = v / (np.linalg.norm(v) + 1e-8)
        mus.append(1.15 * v)
    for k in range(n_tasks):
        # Local 2D tangent variation around mu_k
        U = rng.normal(0.0, 1.0, size=(n_in, 2))
        U, _ = np.linalg.qr(U)
        # Task-specific nonlinear target map R^2 -> R^2 (linear + quadratic + cross term)
        A_lin = rng.normal(0.0, 0.55, size=(n_out, 2))
        A_quad = rng.normal(0.0, 0.35, size=(n_out, 3))  # [s0^2 - 0.5, s1^2 - 0.5, s0*s1]
        b_out = rng.normal(0.0, 0.20, size=(n_out,))
        tasks.append({"mu": mus[k], "U": U, "A_lin": A_lin, "A_quad": A_quad, "b_out": b_out, "seed": seed + 1000 * k})
    return tasks


def sample_ou_trajectory(task_cfg: dict, steps: int, dt: float, traj_seed: int, device: torch.device):
    """Generate a continuous aperiodic Ornstein-Uhlenbeck trajectory (tau_ou = 0.6s, SAME for all tasks)."""
    rng = np.random.default_rng(traj_seed)
    tau_ou = 0.60
    s = np.zeros(2, dtype=np.float64)
    cs = np.zeros((steps, len(task_cfg["mu"])), dtype=np.float32)
    ys = np.zeros((steps, len(task_cfg["b_out"])), dtype=np.float32)
    sq_dt = math.sqrt(2.0 * dt / tau_ou)
    for t in range(steps):
        s = s + (-s / tau_ou) * dt + sq_dt * rng.normal(0.0, 0.70, size=2)
        s = np.clip(s, -1.8, 1.8)
        c = task_cfg["mu"] + 0.55 * (task_cfg["U"] @ s)
        q = np.array([s[0] * s[0] - 0.45, s[1] * s[1] - 0.45, s[0] * s[1]])
        y = task_cfg["A_lin"] @ s + task_cfg["A_quad"] @ q + task_cfg["b_out"]
        cs[t] = c.astype(np.float32)
        ys[t] = np.clip(y, -1.5, 1.5).astype(np.float32)
    return torch.tensor(cs, device=device), torch.tensor(ys, device=device)


@torch.no_grad()
def run_traj(m: SORCTorchMedium, cs: torch.Tensor, ys: torch.Tensor, in_t: torch.Tensor, out_t: torch.Tensor,
             dt: float, train: bool, plastic_w: bool, plastic_l: bool, plastic_omega: bool,
             plastic_w_mask: torch.Tensor | None = None, burn: int = 120) -> dict:
    cm = torch.zeros(m.n, device=m.device, dtype=torch.bool)
    cm[in_t] = True
    if train:
        cm[out_t] = True
    nlm = torch.zeros(m.n, device=m.device, dtype=torch.bool)
    nlm[in_t] = True
    nlm[out_t] = True

    steps = cs.shape[0]
    err_sum = 0.0
    n_eval = 0
    cv = torch.zeros(m.n, device=m.device, dtype=m.dtype)
    for s in range(steps):
        cv.zero_()
        cv[in_t] = cs[s]
        if train:
            cv[out_t] = ys[s]
        m.step(
            dt,
            plastic_w=(train and plastic_w),
            plastic_b=False,
            plastic_l=(train and plastic_l),
            plastic_omega=(train and plastic_omega),
            clamp_mask=cm,
            clamp_val=cv,
            no_lat_mask=nlm,
            use_euler_lagrange_error=True,
            plastic_w_mask=plastic_w_mask,
        )
        if not train and s >= burn:
            pred = m.predict()[out_t]
            err_sum += float(((pred - ys[s]) ** 2).mean().item())
            n_eval += 1
    return {"mse": err_sum / max(n_eval, 1)}


def run_part_a_multihop_depth(dev: torch.device, seeds=(0, 1, 2)) -> dict:
    """Verify multi-hop (4-hop) local credit assignment on aperiodic same-spectrum nonlinear tasks."""
    dt = 0.025
    tasks = generate_aperiodic_same_spectrum_tasks(n_tasks=4, n_in=4, n_out=2, seed=77)
    modes = ["no_learning", "last_hop_only", "deep_4hop_no_meta", "deep_4hop_sorc"]
    out = {}

    for mode in modes:
        seed_rows = []
        for s in seeds:
            if mode == "no_learning":
                m, in_t, out_t, shells = build_multihop_field(4, 2, (64, 64, 64), err_feedback=0.0, exc_th=0.45, kappa=0.0, gamma_l=0.0, device=dev, seed=s)
                pw, pl, po = False, False, False
                pw_mask = None
            elif mode == "last_hop_only":
                # Only Shell-3 -> Out weights are plastic (no deep local credit propagation!)
                m, in_t, out_t, shells = build_multihop_field(4, 2, (64, 64, 64), err_feedback=0.0, exc_th=0.45, kappa=180.0, gamma_l=0.20, device=dev, seed=s)
                pw, pl, po = True, True, True
                pw_mask = torch.zeros_like(m.mask)
                pw_mask[out_t, :] = 1.0
            elif mode == "deep_4hop_no_meta":
                m, in_t, out_t, shells = build_multihop_field(4, 2, (64, 64, 64), err_feedback=0.65, exc_th=0.45, kappa=0.0, gamma_l=0.20, device=dev, seed=s)
                pw, pl, po = True, True, False
                pw_mask = None
            else:  # deep_4hop_sorc
                m, in_t, out_t, shells = build_multihop_field(4, 2, (64, 64, 64), err_feedback=0.65, exc_th=0.45, kappa=220.0, gamma_l=0.25, device=dev, seed=s)
                pw, pl, po = True, True, True
                pw_mask = None

            W_init = m.W.clone()
            # Sequential continual training on 4 same-spectrum aperiodic tasks (T0 -> T1 -> T2 -> T3)
            train_trajs = [sample_ou_trajectory(tasks[k], 1400, dt, traj_seed=500 + 10 * s + k, device=dev) for k in range(4)]
            eval_trajs = [sample_ou_trajectory(tasks[k], 500, dt, traj_seed=900 + 10 * s + k, device=dev) for k in range(4)]

            t0_before = None
            for k in range(4):
                run_traj(m, train_trajs[k][0], train_trajs[k][1], in_t, out_t, dt, True, pw, pl, po, pw_mask)
                if k == 0:
                    t0_before = run_traj(m.clone(), eval_trajs[0][0], eval_trajs[0][1], in_t, out_t, dt, False, False, False, False)["mse"]

            # Measure deep weight change at hop 1 (In->S1), hop 2 (S1->S2), hop 3 (S2->S3), hop 4 (S3->Out)
            dW_h1 = float((m.W[shells[0][:, None], in_t[None, :]] - W_init[shells[0][:, None], in_t[None, :]]).norm().item())
            dW_h2 = float((m.W[shells[1][:, None], shells[0][None, :]] - W_init[shells[1][:, None], shells[0][None, :]]).norm().item())
            dW_h3 = float((m.W[shells[2][:, None], shells[1][None, :]] - W_init[shells[2][:, None], shells[1][None, :]]).norm().item())
            dW_h4 = float((m.W[out_t[:, None], shells[2][None, :]] - W_init[out_t[:, None], shells[2][None, :]]).norm().item())

            # Evaluate all 4 tasks after full sequence (unseen test OU trajectories!)
            mses = [run_traj(m.clone(), eval_trajs[k][0], eval_trajs[k][1], in_t, out_t, dt, False, False, False, False)["mse"] for k in range(4)]
            seed_rows.append({
                "T0_before": t0_before,
                "T_after": mses,
                "mean_4task": float(np.mean(mses)),
                "T0_after": mses[0],
                "forgetting_T0": mses[0] - t0_before,
                "dW_hops": [dW_h1, dW_h2, dW_h3, dW_h4],
            })
        mean_d = {
            "T0_before": float(np.mean([r["T0_before"] for r in seed_rows])),
            "T0_after": float(np.mean([r["T0_after"] for r in seed_rows])),
            "forgetting_T0": float(np.mean([r["forgetting_T0"] for r in seed_rows])),
            "mean_4task": float(np.mean([r["mean_4task"] for r in seed_rows])),
            "dW_hops": [float(np.mean([r["dW_hops"][h] for r in seed_rows])) for h in range(4)],
        }
        out[mode] = {"mean": mean_d, "seeds": seed_rows}
        print(
            f"[P6-A 4-Hop Aperiodic] {mode:18s} | T0: {mean_d['T0_before']:.4f}->{mean_d['T0_after']:.4f} | "
            f"mean4={mean_d['mean_4task']:.4f} | dW_hops={[round(x,3) for x in mean_d['dW_hops']]}",
            flush=True,
        )
    return out


def run_part_b_10task_scaling(dev: torch.device, seeds=(0, 1, 2)) -> dict:
    """10-Task continual learning on SAME-SPECTRUM aperiodic tasks (shared 6D input, 2D output)."""
    dt = 0.025
    n_tasks = 10
    tasks = generate_aperiodic_same_spectrum_tasks(n_tasks=n_tasks, n_in=6, n_out=2, seed=202)
    out = {}
    for mode, kappa, exc_th in [
        ("no_learning", 0.0, 0.45),
        ("no_meta_tanh", 0.0, 0.0),
        ("deep_sorc_10task", 300.0, 0.55),
    ]:
        rows = []
        for s in seeds:
            m, in_t, out_t, shells = build_multihop_field(
                n_in=6, n_out=2, shell_sizes=(96, 96), err_feedback=0.55, exc_th=exc_th, kappa=kappa, gamma_l=0.25 if kappa > 0 else 0.0, device=dev, seed=s
            )
            pw = (mode != "no_learning")
            pl = (mode == "deep_sorc_10task")
            po = (mode == "deep_sorc_10task")
            train_trajs = [sample_ou_trajectory(tasks[k], 1100, dt, traj_seed=1500 + 20 * s + k, device=dev) for k in range(n_tasks)]
            eval_trajs = [sample_ou_trajectory(tasks[k], 420, dt, traj_seed=2500 + 20 * s + k, device=dev) for k in range(n_tasks)]

            # Measure immediate post-train score for each task k, then final score after all 10 tasks!
            imm = []
            for k in range(n_tasks):
                run_traj(m, train_trajs[k][0], train_trajs[k][1], in_t, out_t, dt, True, pw, pl, po)
                imm.append(run_traj(m.clone(), eval_trajs[k][0], eval_trajs[k][1], in_t, out_t, dt, False, False, False, False)["mse"])
            fin = [run_traj(m.clone(), eval_trajs[k][0], eval_trajs[k][1], in_t, out_t, dt, False, False, False, False)["mse"] for k in range(n_tasks)]
            rows.append({
                "mean_immediate": float(np.mean(imm)),
                "mean_final_10task": float(np.mean(fin)),
                "first5_final": float(np.mean(fin[:5])),
                "last5_final": float(np.mean(fin[5:])),
                "mean_forgetting": float(np.mean(np.array(fin) - np.array(imm))),
            })
        mean_d = {k: float(np.mean([r[k] for r in rows])) for k in rows[0].keys()}
        out[mode] = {"mean": mean_d, "seeds": rows}
        print(
            f"[P6-B 10-Task Aperiodic] {mode:18s} | imm={mean_d['mean_immediate']:.4f} | "
            f"final10={mean_d['mean_final_10task']:.4f} (first5={mean_d['first5_final']:.4f}, last5={mean_d['last5_final']:.4f}) | "
            f"avg_fgt={mean_d['mean_forgetting']:+.4f}",
            flush=True,
        )
    return out


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", dev, flush=True)
    part_a = run_part_a_multihop_depth(dev)
    part_b = run_part_b_10task_scaling(dev)

    a_sorc = part_a["deep_4hop_sorc"]["mean"]
    a_nom = part_a["deep_4hop_no_meta"]["mean"]
    a_last = part_a["last_hop_only"]["mean"]
    a_nl = part_a["no_learning"]["mean"]

    b_sorc = part_b["deep_sorc_10task"]["mean"]
    b_nom = part_b["no_meta_tanh"]["mean"]
    b_nl = part_b["no_learning"]["mean"]

    verdict = {
        "part_a_credit_reaches_all_4_hops": all(x > 0.01 for x in a_sorc["dW_hops"]),
        "part_a_4hop_sorc_beats_no_meta": a_sorc["mean_4task"] < a_nom["mean_4task"],
        "part_a_4hop_sorc_beats_last_hop_only": a_sorc["mean_4task"] < a_last["mean_4task"],
        "part_a_4hop_sorc_learns_over_baseline": a_sorc["mean_4task"] < 0.55 * a_nl["mean_4task"],
        "part_b_10task_sorc_beats_no_meta_and_baseline": (
            b_sorc["mean_final_10task"] < b_nom["mean_final_10task"]
            and b_sorc["mean_final_10task"] < 0.65 * b_nl["mean_final_10task"]
        ),
        "part_b_10task_cuts_forgetting": b_sorc["mean_forgetting"] < 0.5 * b_nom["mean_forgetting"],
    }

    res = {
        "meta": {"script": __file__, "device": str(dev), "wall": time.time() - t0},
        "part_a_4hop_aperiodic": part_a,
        "part_b_10task_aperiodic": part_b,
        "verdict": verdict,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("VERDICT:", json.dumps(verdict, ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
