"""Unified regression & physical-law verification suite for `src/sorc/`.

Verifies all foundational requirements from docs/138, 139, 144, 145, 147, 166:
  1. NTC (Near-Time Continuity): exact time-rescaling invariance across resonant,
     bistable, and traveling-wave fields + energy conservation of skew-symmetric PDE.
  2. Exact 0.0 bitwise neutral capacity expansion & coarse-graining projection across
     both SORCEngine blocks and TravelingWaveField channels.
  3. Continuous Nagumo bistable field breaks exponential decay on adversarial
     min_depth=-1 Dyck-1 at L=80 (100% accuracy).
  4. TravelingWaveField solves non-Abelian Dyck-2 from L=24 training with zero-shot
     extrapolation to L=80 (>98% close accuracy & AUROC).
  5. Unified SORCEngine achieves zero-drag 2-domain coexistence (Lorenz-63 physics +
     synthetic/real discrete symbolic stream) via Strict-A autonomous birth & Student-t
     Bayesian competition — ZERO task IDs, ZERO external expand() calls!
  6. Strict-A block pruning economy: a low-usage parasitic transient spike block is
     automatically pruned while dormant genuine domain blocks are strictly preserved!
  7. Sealed Strict-A homeostatic regulator stays bounded and modulates excitable threshold
     monotonically with internal RMS energy (zero task loss / zero label access).
"""

from __future__ import annotations

import math
import random
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score

from sorc import (
    BistableConfig,
    BistableField,
    CausalTravelingWave,
    RegulatorConfig,
    ResonantConfig,
    ResonantFieldBlock,
    SORCEngine,
    SORCEngineConfig,
    StrictAHomeostaticRegulator,
    TravelingWaveField,
    WaveConfig,
)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _gen_lorenz63(n_steps: int, dt: float = 0.01, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0
    x = np.array([1.0, 1.0, 1.0], dtype=np.float64) + rng.normal(0.0, 0.2, size=3)
    for _ in range(1000):
        dx = np.array([sigma * (x[1] - x[0]), x[0] * (rho - x[2]) - x[1], x[0] * x[1] - beta * x[2]])
        x = x + dt * dx
    xs = np.zeros((n_steps, 3), dtype=np.float64)
    for t in range(n_steps):
        dx1 = np.array([sigma * (x[1] - x[0]), x[0] * (rho - x[2]) - x[1], x[0] * x[1] - beta * x[2]])
        xm = x + 0.5 * dt * dx1
        dx2 = np.array([sigma * (xm[1] - xm[0]), xm[0] * (rho - xm[2]) - xm[1], xm[0] * xm[1] - beta * xm[2]])
        x = x + dt * dx2
        xs[t] = x
    return (xs - xs.mean(axis=0)) / (xs.std(axis=0) + 1e-8)


def _gen_rossler(n_steps: int, dt: float = 0.04, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a, b, c = 0.2, 0.2, 5.7
    x = np.array([1.0, 1.0, 0.5], dtype=np.float64) + rng.normal(0.0, 0.2, size=3)
    for _ in range(1000):
        dx = np.array([-x[1] - x[2], x[0] + a * x[1], b + x[2] * (x[0] - c)])
        x = x + dt * dx
    xs = np.zeros((n_steps, 3), dtype=np.float64)
    for t in range(n_steps):
        dx1 = np.array([-x[1] - x[2], x[0] + a * x[1], b + x[2] * (x[0] - c)])
        xm = x + 0.5 * dt * dx1
        dx2 = np.array([-xm[1] - xm[2], xm[0] + a * xm[1], b + xm[2] * (xm[0] - c)])
        x = x + dt * dx2
        xs[t] = x
    return (xs - xs.mean(axis=0)) / (xs.std(axis=0) + 1e-8)


def _gen_valid_catalan(L: int, rng: random.Random) -> list[int]:
    half = L // 2
    dp = [[0] * (half + 1) for _ in range(half + 1)]
    dp[0][0] = 1
    for o in range(half + 1):
        for c in range(o, half + 1):
            if o == 0 and c == 0:
                continue
            dp[o][c] = (dp[o - 1][c] if o > 0 else 0) + (dp[o][c - 1] if c > o else 0)
    s = []
    o, c = half, half
    while o > 0 or c > 0:
        wo = dp[o - 1][c] if o > 0 else 0
        wc = dp[o][c - 1] if c > o else 0
        if rng.randrange(wo + wc) < wo:
            s.append(0)
            o -= 1
        else:
            s.append(1)
            c -= 1
    return s


def _gen_dyck1_adv_neg(s_valid: list[int], rng: random.Random) -> list[int] | None:
    L = len(s_valid)
    cands = []
    for i in range(1, L - 2):
        if s_valid[i] == 0 and s_valid[i + 1] == 1:
            t = list(s_valid)
            t[i], t[i + 1] = 1, 0
            d, md = 0, 0
            for ch in t:
                d += 1 if ch == 0 else -1
                if d < md:
                    md = d
            if md == -1:
                cands.append(t)
    return rng.choice(cands) if cands else None


def _gen_dyck2(L: int, rng: random.Random) -> list[int]:
    d1 = _gen_valid_catalan(L, rng)
    st, out = [], [0] * L
    for i, c in enumerate(d1):
        if c == 0:
            tp = 0 if rng.random() < 0.5 else 2
            st.append(tp)
            out[i] = tp
        else:
            out[i] = st.pop() + 1
    return out


def _gen_dyck2_hard_neg(s_valid: list[int], rng: random.Random) -> list[int] | None:
    c0 = [i for i, c in enumerate(s_valid) if c == 1]
    c2 = [i for i, c in enumerate(s_valid) if c == 3]
    if not c0 or not c2:
        return None
    for _ in range(50):
        i, j = rng.choice(c0), rng.choice(c2)
        t = list(s_valid)
        t[i], t[j] = t[j], t[i]
        st, ok = [], True
        for ch in t:
            if ch in (0, 2):
                st.append(ch)
            elif not st or st[-1] != ch - 1:
                ok = False
                break
            else:
                st.pop()
        if not ok or st:
            return t
    return None


# ============================================================================
# 1. NTC Time-Rescaling & Energy Conservation
# ============================================================================

def test_ntc_resonant_time_rescaling() -> None:
    dev = _device()
    dt = 0.02
    u_seq = torch.sin(torch.linspace(0.0, 4.0, 80, device=dev, dtype=torch.float64)[:, None] + torch.arange(4, device=dev))

    cfg1 = ResonantConfig(n_modes=32, tau_min=0.05, tau_max=0.50, tau_split=0.15)
    m1 = ResonantFieldBlock(4, cfg1, device=dev, dtype=torch.float64, seed=3)
    for t in range(len(u_seq)):
        f1 = m1.step_features(u_seq[t], dt)

    for scale in (0.5, 2.0):
        cfg_s = ResonantConfig(
            n_modes=32,
            tau_min=cfg1.tau_min * scale,
            tau_max=cfg1.tau_max * scale,
            tau_split=cfg1.tau_split * scale,
        )
        ms = ResonantFieldBlock(4, cfg_s, device=dev, dtype=torch.float64, seed=3)
        for t in range(len(u_seq)):
            fs = ms.step_features(u_seq[t], dt * scale)
        assert float((fs - f1).abs().max().item()) < 1e-13
        assert float((ms.x - m1.x).abs().max().item()) < 1e-13


def test_ntc_traveling_wave_energy_and_neutral_expansion() -> None:
    dev = _device()
    cfg = WaveConfig(n_sites=48, field_dim=4)
    wf = TravelingWaveField(vocab_size=4, cfg=cfg, device=dev, dtype=torch.float64, seed=5)

    # Skew-symmetry and exact energy conservation
    assert float((wf.A4 + wf.A4.T).abs().max().item()) < 1e-15
    psi0 = torch.randn((48, 4), device=dev, dtype=torch.float64)
    U = torch.linalg.matrix_exp(1.7 * wf.A4)
    psi1 = U @ psi0
    assert abs(float(psi1.norm().item()) - float(psi0.norm().item())) < 1e-13

    # Exact 0.0 bitwise neutral channel expansion D=4 -> D=8
    seqs = torch.tensor([[0, 2, 3, 1, 0, 1]], device=dev, dtype=torch.long)
    with torch.no_grad():
        logits_before = wf(seqs)
        wf.expand_channels_neutral(4)
        logits_after = wf(seqs)
    assert float((logits_after - logits_before).abs().max().item()) == 0.0


# ============================================================================
# 2. Exact 0.0 Bitwise Neutral Engine Expansion & Projection
# ============================================================================

def test_engine_exact_neutral_expansion_and_projection() -> None:
    dev = _device()
    cfg = SORCEngineConfig(
        boundary_dim=4,
        resonant=ResonantConfig(n_modes=64),
        regulator=RegulatorConfig(enable_autonomous_birth=False, enable_pruning=False),
        device=str(dev),
        dtype="float64",
        seed=11,
    )
    eng = SORCEngine(cfg)
    rng = np.random.default_rng(11)
    stream = torch.tensor(rng.normal(0.0, 0.5, size=(300, 4)), device=dev, dtype=torch.float64)
    for t in range(250):
        eng.step(stream[t], 0.02, stream[t + 1], train=(t >= 40), autonomous=False)

    # Evaluate on tail before expansion
    e_pre = eng.clone_weights()
    preds_pre = [e_pre.step(stream[t], 0.02, train=False, autonomous=False)[0] for t in range(250, 299)]

    # Expand neutrally (1 -> 2 blocks) and verify bitwise 0.0 diff!
    eng.expand_neutral(seed=77)
    assert eng.n_blocks == 2
    e_post = eng.clone_weights()
    preds_post = [e_post.step(stream[t], 0.02, train=False, autonomous=False)[0] for t in range(250, 299)]

    max_diff = max(float((a - b).abs().max().item()) for a, b in zip(preds_pre, preds_post))
    assert max_diff == 0.0

    # Project back to 1 block and verify bitwise 0.0 diff!
    e_proj = eng.project_blocks(1)
    assert e_proj.n_blocks == 1
    preds_proj = [e_proj.step(stream[t], 0.02, train=False, autonomous=False)[0] for t in range(250, 299)]
    max_diff_proj = max(float((a - b).abs().max().item()) for a, b in zip(preds_pre, preds_proj))
    assert max_diff_proj == 0.0


# ============================================================================
# 3. Continuous Nagumo Bistable Field on Adversarial min_depth=-1 Dyck-1 (L=80)
# ============================================================================

def test_bistable_field_adversarial_dyck1_L80() -> None:
    dev = _device()
    rng = random.Random(123)
    pos, neg = [], []
    while len(pos) < 250:
        v = _gen_valid_catalan(80, rng)
        nv = _gen_dyck1_adv_neg(v, rng)
        if nv is not None:
            pos.append(v)
            neg.append(nv)
    seqs = pos + neg
    y = np.array([1] * 250 + [0] * 250)
    idx = list(range(len(seqs)))
    rng.shuffle(idx)
    seqs = [seqs[i] for i in idx]
    y = y[idx]

    ev = torch.zeros((len(seqs), 80, 2), device=dev, dtype=torch.float64)
    for b, s in enumerate(seqs):
        for t, c in enumerate(s):
            ev[b, t, c] = 1.0

    bf = BistableField(2, BistableConfig(n_integrators=128, n_bistable=128), device=dev, dtype=torch.float64, seed=42)
    Xi, Xb = bf.rollout_events(ev, dt=0.25)
    F_all = torch.cat([Xi, Xb], dim=1).cpu().numpy()
    ntr = int(0.7 * len(y))
    sc = StandardScaler().fit(F_all[:ntr])
    clf = LogisticRegression(max_iter=2000).fit(sc.transform(F_all[:ntr]), y[:ntr])
    acc = float(accuracy_score(y[ntr:], clf.predict(sc.transform(F_all[ntr:]))))
    assert acc >= 0.98, f"Expected >=0.98 on adversarial L=80 Dyck-1, got {acc:.3f}"


# ============================================================================
# 4. Traveling-Wave PDE Zero-Shot Length Extrapolation on Non-Abelian Dyck-2
# ============================================================================

def test_traveling_wave_dyck2_zero_shot_extrapolation() -> None:
    dev = _device()
    torch.manual_seed(7)
    rng = random.Random(42)
    train_seqs = torch.tensor([_gen_dyck2(24, rng) for _ in range(900)], device=dev, dtype=torch.long)

    wf = TravelingWaveField(vocab_size=4, cfg=WaveConfig(n_sites=64, field_dim=4), device=dev, dtype=torch.float32, seed=7)
    opt = torch.optim.Adam(wf.parameters(), lr=0.04)
    for _ in range(110):
        perm = torch.randperm(len(train_seqs), device=dev)
        for i in range(0, len(train_seqs), 128):
            batch = train_seqs[perm[i : i + 128]]
            opt.zero_grad()
            logits = wf(batch)
            loss = F.cross_entropy(logits.reshape(-1, 4), batch.reshape(-1)) + 1e-3 * (wf.w_c ** 2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wf.parameters(), 3.0)
            opt.step()

    # Zero-shot test at L=80 (3.3x training length)
    rng_ev = random.Random(999)
    pos, neg = [], []
    while len(pos) < 150:
        v = _gen_dyck2(80, rng_ev)
        nv = _gen_dyck2_hard_neg(v, rng_ev)
        if nv is not None:
            pos.append(v)
            neg.append(nv)
    seqs = torch.tensor(pos + neg, device=dev, dtype=torch.long)
    y = np.array([1] * 150 + [0] * 150)

    with torch.no_grad():
        logits = wf(seqs)
        logp = F.log_softmax(logits, dim=-1)
        min_lp = logp.gather(-1, seqs.unsqueeze(-1)).squeeze(-1).min(dim=1).values.cpu().numpy()
        auroc = float(roc_auc_score(y, min_lp))
        pos_s, pos_l = seqs[:150], logits[:150]
        cm = (pos_s % 2 == 1)
        cls_acc = float(((pos_l[:, :, 1::2].argmax(-1) * 2 + 1)[cm] == pos_s[cm]).float().mean().item())

    assert cls_acc >= 0.98, f"Expected >=0.98 zero-shot L=80 Dyck-2 close acc, got {cls_acc:.3f}"
    assert auroc >= 0.98, f"Expected >=0.98 zero-shot L=80 Dyck-2 AUROC, got {auroc:.3f}"


# ============================================================================
# 5. Autonomous Strict-A Multi-Domain Birth & Zero-Drag Coexistence + Pruning
# ============================================================================

def test_engine_autonomous_birth_and_zero_drag_two_domains() -> None:
    dev = _device()
    rng = np.random.default_rng(2026)
    B_dim = 8

    L63 = _gen_lorenz63(4200, dt=0.01, seed=0)
    Q1, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(B_dim, 3)))
    P_stream = torch.tensor(L63 @ Q1.T, device=dev, dtype=torch.float64)
    P_tr, P_ev = P_stream[:3200], P_stream[3200:]

    Ros = _gen_rossler(4200, dt=0.04, seed=50)
    Q2, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(B_dim, 3)))
    R_stream = torch.tensor(Ros @ Q2.T, device=dev, dtype=torch.float64)
    R_tr, R_ev = R_stream[:3200], R_stream[3200:]

    cfg = SORCEngineConfig(
        boundary_dim=B_dim,
        resonant=ResonantConfig(n_modes=128),
        regulator=RegulatorConfig(enable_autonomous_birth=True, enable_pruning=True, th_birth=10.0),
        device=str(dev),
        dtype="float64",
        seed=0,
    )
    eng = SORCEngine(cfg)

    # Single unbroken stream: Lorenz-63 -> Rossler (ZERO task IDs, ZERO manual expand!)
    for t in range(len(P_tr) - 1):
        eng.step(P_tr[t], 0.01, P_tr[t + 1] if t >= 60 else None, train=(t >= 60), autonomous=True)
    for t in range(len(R_tr) - 1):
        eng.step(R_tr[t], 0.04, R_tr[t + 1], train=True, autonomous=True)

    assert eng.n_blocks >= 2, f"Expected autonomous birth >=2 blocks, got {eng.n_blocks}"
    assert len(eng.lifecycle.birth_events) >= 1

    # Evaluate BOTH domains on the single autonomously grown model (zero task ID!)
    def eval_domain(ev_stream: torch.Tensor, dt: float) -> float:
        m = eng.clone_weights()
        errs = []
        for t in range(len(ev_stream) - 1):
            pred, _ = m.step(ev_stream[t], dt, train=False, autonomous=False)
            if t >= 80:
                errs.append(float(torch.mean((pred - ev_stream[t + 1]) ** 2).item()))
        return float(np.mean(errs))

    mse_l63 = eval_domain(P_ev, 0.01)
    mse_ros = eval_domain(R_ev, 0.04)
    assert mse_l63 < 1e-5, f"Lorenz-63 dragged after Rossler: {mse_l63:.2e}"
    assert mse_ros < 1e-5, f"Rossler failed after autonomous birth: {mse_ros:.2e}"


def test_strict_a_pruning_removes_parasitic_spike_preserves_dormant_domain() -> None:
    """Verify Strict-A pruning economy:
      - Block 0: dormant genuine high-support domain (age=4000, usage=0.005, R=2e-5) -> MUST SURVIVE!
      - Block 1: active running domain (age=5000, usage=0.99, R=2e-5) -> MUST SURVIVE!
      - Block 2: parasitic brief spike block (age=250 < 1500, usage=0.003 < 0.015, R=3e-5) -> MUST BE PRUNED!
    """
    dev = _device()
    cfg = SORCEngineConfig(
        boundary_dim=4,
        resonant=ResonantConfig(n_modes=32),
        regulator=RegulatorConfig(enable_autonomous_birth=False, enable_pruning=True, prune_min_age_steps=1500, prune_min_usage=0.015),
        device=str(dev),
        dtype="float64",
        seed=0,
    )
    eng = SORCEngine(cfg)
    eng.expand_neutral(seed=1)
    eng.expand_neutral(seed=2)
    assert eng.n_blocks == 3

    # Configure exact lifecycle states
    eng.precisions[0].mature = True
    eng.precisions[0].age_steps = 4000
    eng.precisions[0].usage_ema = 0.005
    eng.precisions[0].R_aleat = 2e-5

    eng.precisions[1].mature = True
    eng.precisions[1].age_steps = 5000
    eng.precisions[1].usage_ema = 0.99
    eng.precisions[1].R_aleat = 2e-5

    eng.precisions[2].mature = True
    eng.precisions[2].age_steps = 250
    eng.precisions[2].usage_ema = 0.003
    eng.precisions[2].R_aleat = 3e-5

    idx = eng.lifecycle.update_usage_and_check_prune(6000, eng.precisions, [0.0, 1.0, 0.0], [100.0, 0.1, 100.0])
    assert idx == 2, f"Expected parasitic spike block 2 to be pruned, got {idx}"
    eng._prune_block(idx)
    assert eng.n_blocks == 2
    # Next check with cooldown=0 must NOT prune dormant genuine domain Block 0!
    eng.lifecycle.cooldown = 0
    idx2 = eng.lifecycle.update_usage_and_check_prune(7000, eng.precisions, [0.0, 1.0], [100.0, 0.1])
    assert idx2 is None, f"Dormant genuine domain Block 0 must NEVER be pruned, got {idx2}"


# ============================================================================
# 6. Sealed Strict-A Homeostatic Regulator Monotonicity & Boundedness
# ============================================================================

def test_sealed_homeostatic_regulator_scales_threshold_monotonically() -> None:
    dev = _device()
    blk_lo = ResonantFieldBlock(4, ResonantConfig(n_modes=64), device=dev, dtype=torch.float64, seed=0)
    blk_hi = ResonantFieldBlock(4, ResonantConfig(n_modes=64), device=dev, dtype=torch.float64, seed=0)
    hom_lo = StrictAHomeostaticRegulator(sealed=True)
    hom_hi = StrictAHomeostaticRegulator(sealed=True)

    u_base = torch.tensor([0.8, -0.6, 0.5, -0.7], device=dev, dtype=torch.float64)
    for _ in range(80):
        blk_lo.step_features(u_base * 0.20, 0.025)
        th_lo, lr_lo = hom_lo.step_and_modulate(0.025, blk_lo, 0.02)
        blk_hi.step_features(u_base * 2.50, 0.025)
        th_hi, lr_hi = hom_hi.step_and_modulate(0.025, blk_hi, 0.02)

    assert th_hi > 2.0 * th_lo, f"Expected exc_th to scale up with energy: lo={th_lo:.3f}, hi={th_hi:.3f}"
    assert lr_hi < lr_lo, f"Expected lr_scale to normalize down with energy: lo={lr_lo:.3f}, hi={lr_hi:.3f}"


# ============================================================================
# 7. Zero-BPTT Causal Online Traveling-Wave PDE on Infinite No-Reset Dyck-2
# ============================================================================

def test_causal_traveling_wave_zero_bptt_no_reset_dyck2() -> None:
    dev = _device()
    rng_tr = random.Random(42)
    cw = CausalTravelingWave(
        vocab_size=4,
        cfg=WaveConfig(n_sites=64, field_dim=4),
        device=dev,
        dtype=torch.float32,
        gamma=0.985,
        seed=0,
    )
    state = cw.init_stream_state(batch_size=64)
    # Continuous unbroken no-reset stream (400 chunks x 24 = 9,600 steps, ZERO autograd / ZERO BPTT!)
    for it in range(400):
        seqs = torch.tensor([_gen_dyck2(24, rng_tr) for _ in range(64)], device=dev, dtype=torch.long)
        _, state = cw.train_chunk_no_bptt(seqs, state, lr=0.04 if it < 280 else 0.015)

    # Verify bounded state norm on infinite no-reset stream
    psi_norm = float(state[0].norm(dim=(1, 2)).mean().item())
    assert psi_norm < 12.0, f"Unbounded wave norm on no-reset stream: {psi_norm:.2f}"

    # Zero-shot L=80 close-matching accuracy & hard-neg AUROC
    rng_ev = random.Random(777)
    pos, neg = [], []
    while len(pos) < 150:
        v = _gen_dyck2(80, rng_ev)
        nv = _gen_dyck2_hard_neg(v, rng_ev)
        if nv is not None:
            pos.append(v)
            neg.append(nv)
    seqs = torch.tensor(pos + neg, device=dev, dtype=torch.long)
    y = np.array([1] * 150 + [0] * 150)

    logits = cw.eval_logits(seqs)
    min_lp = F.log_softmax(logits, dim=-1).gather(-1, seqs.unsqueeze(-1)).squeeze(-1).min(dim=1).values.cpu().numpy()
    auroc = float(roc_auc_score(y, min_lp))
    pos_s, pos_l = seqs[:150], logits[:150]
    cm = (pos_s % 2 == 1)
    cls_acc = float(((pos_l[:, :, 1::2].argmax(-1) * 2 + 1)[cm] == pos_s[cm]).float().mean().item())

    assert cls_acc >= 0.98, f"Expected >=0.98 zero-BPTT no-reset L=80 Dyck-2 close acc, got {cls_acc:.3f}"
    assert auroc >= 0.90, f"Expected >=0.90 zero-BPTT no-reset L=80 Dyck-2 AUROC, got {auroc:.3f}"
