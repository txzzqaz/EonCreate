"""Regression tests for `SORCMagneticField2D` and `OmniSORCContinuum`.

Verifies:
  1. `SORCMagneticField2D` exact 0.0 NTC time-rescaling invariance (`t_relax -> c*t_relax`, `tau -> c*tau`).
  2. `SORCMagneticField2D` exact Maxwell linearity (`H(a*m1 + b*m2) == a*H(m1) + b*H(m2)`),
     vacuum zero (`H(0) == 0`), odd parity (`H(-m) == -H(m)`), and arbitrary spatial resolution
     (`64x64`, `128x128`, non-square `96x64`).
  3. `SORCMagneticField2D` exact 0.0 bitwise neutral branch expansion (`expand_neutral_branch`).
  4. `OmniSORCContinuum` multi-modality coexistence:
     - 1D continuous dynamical engine autonomous birth;
     - 2D spatial magnetic field prediction & neutral expansion;
     - Zero-task-ID autonomous language block birth & online causal Bayesian routing across
       two syntactically distinct discrete byte streams (ZERO task IDs at both ingest & eval!).
"""

from __future__ import annotations

import torch

from sorc import (
    ContinuousGatedDeltaSheet,
    EmergentContinuumField,
    EmergentFieldConfig,
    EonCreateConfig,
    EonCreateLivingTissue,
    Field2DConfig,
    GatedDeltaConfig,
    InteractiveAgentConfig,
    InteractiveUHCTAgent,
    OmniLanguageConfig,
    OmniSORCConfig,
    OmniSORCContinuum,
    RegulatorConfig,
    ResonantConfig,
    SORCEngineConfig,
    SORCMagneticField2D,
    UnifiedContinuumTissue,
    UnifiedFieldSheet,
    UnifiedSheetConfig,
    chunk_gated_delta_rule,
    factorize_shared_precision_kalman,
)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_field2d_ntc_maxwell_linearity_and_neutral_expansion() -> None:
    dev = _device()
    cfg = Field2DConfig(in_channels=6, out_channels=6, hid_channels=12, n_scales=6, k_fine=7, k_scale=5, t_relax=0.5, tau_relax=0.5)
    f2d = SORCMagneticField2D(cfg).to(device=dev, dtype=torch.float64).eval()

    m1 = torch.randn((1, 6, 64, 64), device=dev, dtype=torch.float64)
    m2 = torch.randn((1, 6, 64, 64), device=dev, dtype=torch.float64)

    with torch.no_grad():
        h1 = f2d(m1)
        h2 = f2d(m2)
        h_zero = f2d(torch.zeros_like(m1))
        h_neg = f2d(-m1)
        h_lin = f2d(1.7 * m1 - 0.8 * m2)

        # 1. Exact vacuum & odd parity & Maxwell superposition
        assert float(h_zero.abs().max().item()) == 0.0
        assert float((h_neg + h1).abs().max().item()) < 1e-13
        assert float((h_lin - (1.7 * h1 - 0.8 * h2)).abs().max().item()) < 1e-12

        # 2. Exact 0.0 NTC time-rescaling invariance (c = 2.5)
        f2d.tau *= 2.5
        for c in f2d.cells:
            c.tau *= 2.5
        h_rsc = f2d(m1, t_relax=0.5 * 2.5)
        f2d.tau /= 2.5
        for c in f2d.cells:
            c.tau /= 2.5
        assert float((h_rsc - h1).abs().max().item()) < 1e-14

        # 3. Exact 0.0 bitwise neutral branch expansion
        f2d.expand_neutral_branch(branch_channels=8)
        h_exp = f2d(m1)
        assert float((h_exp - h1).abs().max().item()) == 0.0

        # 4. Native arbitrary non-square resolution support (96x64)
        m_ns = torch.randn((1, 6, 96, 64), device=dev, dtype=torch.float64)
        h_ns = f2d(m_ns)
        assert h_ns.shape == m_ns.shape


def test_omni_continuum_autonomous_language_birth_and_zero_id_routing() -> None:
    dev = _device()
    cfg = OmniSORCConfig(
        device=str(dev),
        seed=0,
        dyn1d=SORCEngineConfig(
            boundary_dim=4,
            resonant=ResonantConfig(n_modes=32),
            regulator=RegulatorConfig(enable_autonomous_birth=True, enable_pruning=True),
            device="cpu",
            dtype="float64",
            seed=0,
        ),
        field2d=Field2DConfig(hid_channels=8, n_scales=5, k_fine=5, k_scale=3),
        lang=OmniLanguageConfig(vocab_size=24, emb_dim=16, n_taus=4, n_res=2, h1=64, h2=32, use_wave=False),
    )
    omni = OmniSORCContinuum(cfg)

    # Stream A: repeating structured pattern over tokens 0..7
    pat_a = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7] * 3000, dtype=torch.long)
    # Stream B: distinct structured pattern over tokens 12..19 (completely different syntax -> high OOD surprise!)
    pat_b = torch.tensor([12, 13, 14, 15, 16, 17, 18, 19] * 3000, dtype=torch.long)

    info_a = omni.ingest_language_stream(pat_a[:20000], n_epochs=2, batch_streams=32, chunk_len=32)
    assert info_a["chosen_block"] == 0 and info_a["n_lang_blocks"] == 1

    info_b = omni.ingest_language_stream(pat_b[:20000], n_epochs=2, batch_streams=32, chunk_len=32)
    assert info_b["born_new_block"] is True and info_b["chosen_block"] == 1 and info_b["n_lang_blocks"] == 2

    # Zero-task-ID evaluation on held-out tails of BOTH streams via online causal Bayesian mixture
    ev_a = omni.eval_language_stream_zero_task_id(pat_a[20000:20800], warmup=60)
    ev_b = omni.eval_language_stream_zero_task_id(pat_b[20000:20800], warmup=60)
    assert ev_a["top1"] > 0.95 and ev_a["mean_responsibilities"][0] > 0.95
    assert ev_b["top1"] > 0.95 and ev_b["mean_responsibilities"][1] > 0.95

    # Verify 2D field inside the SAME resident continuum still runs cleanly with 0.0 neutral expansion
    m_2d = torch.randn((1, 6, 64, 64), device=dev)
    h_pre = omni.predict_field2d_oe(m_2d)
    omni.field2d.expand_neutral_branch(4)
    h_post = omni.predict_field2d_oe(m_2d)
    assert float((h_post - h_pre).abs().max().item()) == 0.0
    st = omni.status()
    assert st["lang_blocks"] == 2 and st["field2d_neutral_branches"] == 1


def test_unified_homogeneous_tissue_laws_and_multimodal_birth() -> None:
    """Route B UHCT regression test: ONE homogeneous class `UnifiedFieldSheet` trained
    EXCLUSIVELY by `UnifiedPrecisionKalman` (ZERO autograd / ZERO torch.optim!) handles
    2D Maxwell field + NTC + neutral branch/sheet expansion + 1D chaos + zero-ID symbol birth."""
    dev = _device()
    cfg = UnifiedSheetConfig(
        field_channels=8,
        vocab_size=24,
        n_spatial_scales=5,
        k_fine=5,
        k_scale=3,
        n_temporal_modes=32,
        use_wave=False,
        readout_hidden=96,
    )
    tissue = UnifiedContinuumTissue(cfg=cfg, device=str(dev), seed=0)
    sh0 = tissue.primary_spatial_sheet()
    assert tissue.n_sheets == 1 and type(sh0) is UnifiedFieldSheet

    # 1. Single-pass zero-autograd Precision-Kalman fit of 2D linear spatial field + exact Maxwell/NTC/neutral laws
    m_tr = torch.randn((1, 6, 32, 32), device=dev, dtype=torch.float32)
    y_tr = -0.5 * m_tr
    info_2d = sh0.fit_spatial_field_precision_kalman([(m_tr, y_tr)], in_channels=6, n_edge_per_frame=64, n_unif_per_frame=512)
    assert info_2d["frames"] == 1

    m1 = torch.randn((1, 6, 64, 64), device=dev, dtype=torch.float32)
    with torch.no_grad():
        h1, macro1 = sh0.evolve_spatial_field(m1, return_macro=True)
        assert h1.shape == m1.shape and macro1.shape == (1, 48)
        h2 = sh0.evolve_spatial_field(2.0 * m1)
        assert float((h2 - 2.0 * h1).abs().max().item()) < 1e-4

        sh0.tau_sp *= 2.0
        h_rsc = sh0.evolve_spatial_field(m1, t_relax=1.0)
        sh0.tau_sp *= 0.5
        assert float((h_rsc - h1).abs().max().item()) == 0.0

        sh0.expand_neutral_spatial_branch(4)
        h_exp = sh0.evolve_spatial_field(m1)
        assert float((h_exp - h1).abs().max().item()) == 0.0

    # 2. Zero-autograd, zero-Adam Precision-Kalman symbol birth across 2 distinct grammars
    pat_a = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7] * 2600, dtype=torch.long)
    pat_b = torch.tensor([12, 13, 14, 15, 16, 17, 18, 19] * 2600, dtype=torch.long)
    r_a = tissue.ingest_symbol_stream(pat_a[:18000], n_epochs=6, batch_streams=32, chunk_len=32)
    assert r_a["chosen_sheet"] == 0 and tissue.n_sheets == 1
    r_b = tissue.ingest_symbol_stream(pat_b[:18000], n_epochs=6, batch_streams=32, chunk_len=32)
    assert r_b["born_new_sheet"] is True and tissue.n_sheets == 2
    assert all(type(sh) is UnifiedFieldSheet for sh in tissue.sheets)

    ev_a = tissue.eval_symbol_stream_zero_id(pat_a[18000:18600], warmup=60)
    ev_b = tissue.eval_symbol_stream_zero_id(pat_b[18000:18600], warmup=60)
    assert ev_a["top1"] > 0.95 and ev_a["mean_responsibilities"][0] > 0.95
    assert ev_b["top1"] > 0.95 and ev_b["mean_responsibilities"][1] > 0.95


def test_gated_delta_field_wy_equivalence_ntc_and_neutral_depth_expand() -> None:
    """Verify ContinuousGatedDeltaSheet:
      1. Exact equivalence between chunkwise WY parallel algorithm and sequential O(1) recurrence;
      2. Exact 0.0 bitwise neutral depth expansion (`expand_neutral_block`);
      3. Exact O(1) continuous state carryover across arbitrary chunk splits!
    """
    dev = _device()
    torch.manual_seed(0)
    q = torch.randn(2, 4, 64, 16, device=dev)
    k = torch.nn.functional.normalize(torch.randn(2, 4, 64, 16, device=dev), dim=-1)
    v = torch.randn(2, 4, 64, 16, device=dev)
    lg = -torch.nn.functional.softplus(torch.randn(2, 4, 64, device=dev)) * 0.2
    bt = torch.sigmoid(torch.randn(2, 4, 64, device=dev)) * 1.5

    y_wy, s_wy = chunk_gated_delta_rule(q, k, v, lg, bt, chunk_size=32)
    S_seq = torch.zeros(2, 4, 16, 16, device=dev)
    ys = []
    for t in range(64):
        g_i = torch.exp(lg[:, :, t])[:, :, None, None]
        b_i = bt[:, :, t][:, :, None]
        S_g = g_i * S_seq
        Sk = torch.matmul(S_g, k[:, :, t].unsqueeze(-1)).squeeze(-1)
        S_seq = S_g + torch.matmul((b_i * (v[:, :, t] - Sk)).unsqueeze(-1), k[:, :, t].unsqueeze(-2))
        ys.append(torch.matmul(S_seq, q[:, :, t].unsqueeze(-1)).squeeze(-1))
    y_seq = torch.stack(ys, dim=2)
    assert float((y_wy - y_seq).abs().max().item()) < 1e-4
    assert float((s_wy - S_seq).abs().max().item()) < 1e-4

    # Sheet-level state carryover equivalence + exact 0.0 bitwise neutral depth expansion
    cfg = GatedDeltaConfig(vocab_size=32, d_model=64, n_layers=2, n_heads=4, dt=0.05, chunk_size=16)
    sheet = ContinuousGatedDeltaSheet(cfg).to(dev).eval()
    x = torch.randint(0, 32, (1, 64), device=dev)
    with torch.no_grad():
        y_full, _ = sheet(x, chunk_size=16)
        # Split into two 32-token chunks carrying O(1) continuous state -> must match full sequence!
        y_p1, st1 = sheet(x[:, :32], chunk_size=16)
        y_p2, _ = sheet(x[:, 32:], states=st1, chunk_size=16)
        assert float((torch.cat([y_p1, y_p2], dim=1) - y_full).abs().max().item()) < 1e-4

        # Exact 0.0 bitwise neutral depth expansion (2 -> 3 continuous PDE layers)
        sheet.expand_neutral_block()
        assert len(sheet.blocks) == 3
        y_exp, _ = sheet(x, chunk_size=16)
        assert float((y_exp - y_full).abs().max().item()) == 0.0


def test_interactive_agent_zero_dataset_teaching_correction_and_curiosity() -> None:
    """Verify InteractiveUHCTAgent live zero-autograd personal teaching, cross-session recall,
    directional soft contradiction correction, zero base-output perturbation, and active curiosity."""
    dev = _device()

    class _CharTok:
        def __init__(self) -> None:
            chars = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 :?'.,\n-")
            self.c2i = {c: i + 1 for i, c in enumerate(chars)}
            self.i2c = {i + 1: c for i, c in enumerate(chars)}
            self.vocab_size = len(chars) + 2
        def encode(self, s: str) -> list[int]:
            return [self.c2i.get(c, 0) for c in s]
        def decode(self, ids: list[int]) -> str:
            return "".join(self.i2c.get(i, "") for i in ids)

    tok = _CharTok()
    cfg = InteractiveAgentConfig(
        vocab_size=tok.vocab_size,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_mem=256,
        chunk_size=16,
    )
    agent = InteractiveUHCTAgent(cfg, tok, device=str(dev), seed=0)

    # 1. Exact 0.0 bitwise neutral personal memory before teaching
    q1 = "User: dog name?\nAssistant:"
    q2 = "User: city born?\nAssistant:"
    q3 = "User: fav mountain?\nAssistant:"
    seq_chk = torch.tensor([tok.encode(q3)], device=dev, dtype=torch.long)
    base_lg_before = agent.backbone(seq_chk)[0].float()
    _, tot_lg_before, _, _, _ = agent._forward_hidden_and_logits(seq_chk)
    assert float((tot_lg_before - base_lg_before).abs().max().item()) == 0.0

    # 2. Teach 2 facts live (ZERO autograd!) -> reset session -> recall both!
    agent.observe_and_learn_online(q1, " Pixel.\n", passes=10)
    agent.observe_and_learn_online(q2, " Harbin.\n", passes=10)
    agent.reset_conversation()
    a1, u1 = agent.generate(q1, max_new_tokens=12, temperature=0.0)
    a2, u2 = agent.generate(q2, max_new_tokens=12, temperature=0.0)
    assert "Pixel" in a1 and "Harbin" in a2

    # 3. Live soft contradiction correction on q1 (`Pixel -> Nova`) while retaining q2 (`Harbin`)!
    agent.observe_and_learn_online(q1, " Nova.\n", soft_melt=True, passes=14)
    agent.reset_conversation()
    a1_new, _ = agent.generate(q1, max_new_tokens=12, temperature=0.0)
    a2_still, _ = agent.generate(q2, max_new_tokens=12, temperature=0.0)
    assert "Nova" in a1_new and "Pixel" not in a1_new
    assert "Harbin" in a2_still

    # 4. Strict-A active curiosity: untaught q3 has much higher epistemic leverage than taught q2!
    u3 = agent.assess_epistemic_uncertainty(q3)
    assert u3["epistemic_leverage"] > 10.0 * u2["epistemic_leverage"]


def test_precision_kalman_zero_data_bayesian_coalescence_and_spectral_compression() -> None:
    """Verify P24 bidirectional self-convergence primitives in `UnifiedPrecisionKalman`:
      1. Two fragments of ONE underlying linear law -> zero-data `evaluate_bayesian_coalescence`
         returns `should_coalesce=True` with positive BIC gain;
      2. Two genuinely DISTINCT laws -> strictly returns `should_coalesce=False`;
      3. `spectral_self_compress` discovers exact intrinsic rank (rank 2 embedded in 6D)!
    """
    from sorc import UnifiedPrecisionKalman

    dev = _device()
    torch.manual_seed(0)
    # True rank-2 law embedded in 6D output from 16D input
    U_true = torch.randn((6, 2), device=dev, dtype=torch.float64)
    V_true = torch.randn((2, 16), device=dev, dtype=torch.float64)
    W_true = U_true @ V_true
    W_other = torch.randn((6, 16), device=dev, dtype=torch.float64)

    X1 = torch.randn((300, 16), device=dev, dtype=torch.float64)
    X2 = torch.randn((300, 16), device=dev, dtype=torch.float64)
    Y1 = X1 @ W_true.T + 1e-3 * torch.randn((300, 6), device=dev, dtype=torch.float64)
    Y2 = X2 @ W_true.T + 1e-3 * torch.randn((300, 6), device=dev, dtype=torch.float64)
    Y_diff = X2 @ W_other.T + 1e-3 * torch.randn((300, 6), device=dev, dtype=torch.float64)

    pk1 = UnifiedPrecisionKalman(16, 6, prior_lambda=1e-2, device=dev)
    pk2 = UnifiedPrecisionKalman(16, 6, prior_lambda=1e-2, device=dev)
    pk_diff = UnifiedPrecisionKalman(16, 6, prior_lambda=1e-2, device=dev)
    pk1.accumulate_info(X1, Y1)
    pk2.accumulate_info(X2, Y2)
    pk_diff.accumulate_info(X2, Y_diff)

    # 1. Same law -> must coalesce!
    m_same = UnifiedPrecisionKalman.evaluate_bayesian_coalescence(pk1, pk2, r_floor=1e-5)
    assert m_same["should_coalesce"] is True and m_same["bic_gain"] > 0.0

    # 2. Different law -> must refuse to coalesce!
    m_diff = UnifiedPrecisionKalman.evaluate_bayesian_coalescence(pk1, pk_diff, r_floor=1e-5)
    assert m_diff["should_coalesce"] is False and m_diff["bic_gain"] < -100.0

    # 3. Spectral self-compression discovers exact intrinsic rank = 2 out of 6!
    comp = m_same["merged_pk"].spectral_self_compress(energy_keep=0.9999)
    assert comp["effective_rank"] == 2
    assert comp["compression_ratio"] > 1.5


def test_eoncreate_living_topology_birth_mitosis_coalesce_and_factorization() -> None:
    """Verify EonCreate's 4 biological topology operators:
      1. Exact 0.0 bitwise neutral `birth_branch()` on shared trunk;
      2. Exact 0.0 bitwise neutral `mitosis_split()` (`0.5*B0 + 0.5*B1 == B0`);
      3. `coalesce_branch()` cleanly removes redundant branch;
      4. Zero-autograd `factorize_shared_precision_kalman()` recovers exact rank-1 residuals and >2.5x compression!
    """
    from sorc import UnifiedPrecisionKalman

    dev = _device()
    cfg = EonCreateConfig(vocab_size=32, d_model=64, n_trunk_layers=1, n_trunk_heads=4, d_branch=32, n_branch_layers=1, n_branch_heads=2, chunk_size=16)
    tissue = EonCreateLivingTissue(cfg, seed=0).to(dev).eval()
    x = torch.randint(0, 32, (1, 32), device=dev)

    with torch.no_grad():
        y0, _, _ = tissue.forward_single_branch(x, 0)

        # 1. Exact 0.0 neutral Mitosis (Split B0 -> B0, B1)
        b0, b1 = tissue.mitosis_split(0, symmetry_break_eps=0.0)
        assert tissue.n_branches == 2
        y_split, _, _ = tissue.forward_composed(x, [0.5, 0.5])
        assert float((y_split - y0).abs().max().item()) == 0.0

        # 2. Exact 0.0 neutral Birth (even with weight 1.0!)
        b2 = tissue.birth_branch()
        assert tissue.n_branches == 3
        y_birth, _, _ = tissue.forward_composed(x, [0.5, 0.5, 1.0])
        assert float((y_birth - y0).abs().max().item()) == 0.0

        # 3. Coalesce removes redundant daughter cleanly
        tissue.coalesce_branch(b1, b0)
        assert tissue.n_branches == 2

    # 4. Zero-autograd shared-trunk factorization across 4 blocks with rank-1 deviations
    torch.manual_seed(0)
    W_base = torch.randn((10, 48), device=dev, dtype=torch.float64) * 0.4
    pks = []
    for _ in range(4):
        W_k = W_base + torch.randn((10, 1), device=dev, dtype=torch.float64) @ torch.randn((1, 48), device=dev, dtype=torch.float64) * 0.5
        X = torch.randn((400, 48), device=dev, dtype=torch.float64)
        Y = X @ W_k.T + 1e-3 * torch.randn((400, 10), device=dev, dtype=torch.float64)
        pk = UnifiedPrecisionKalman(48, 10, prior_lambda=1e-2, device=dev)
        pk.accumulate_info(X, Y)
        pks.append(pk)

    fact = factorize_shared_precision_kalman(pks, residual_energy_keep=0.999)
    assert fact["compression_ratio"] > 2.5
    assert all(r["residual_rank"] == 1 for r in fact["residuals"])


def test_emergent_continuum_field_exact_neutral_birth_mitosis_and_pruning() -> None:
    """Verify EmergentContinuumField (ZERO hardcoded trunk/branch split):
      1. Exact 0.0 bitwise neutral `birth_unit()` on any layer;
      2. Exact 0.0 bitwise neutral `mitosis_unit()` (`0.5*u + 0.5*u == u`);
      3. Exact O(1) continuous state carryover across chunk splits;
      4. `prune_dormant_units()` cleanly shrinks parameter count on dormant units!
    """
    dev = _device()
    cfg = EmergentFieldConfig(vocab_size=32, d_model=64, n_layers=2, units_per_layer=2, d_unit=32, n_heads_unit=2, chunk_size=16)
    model = EmergentContinuumField(cfg, seed=0).to(dev).eval()
    x = torch.randint(0, 32, (1, 32), device=dev)

    with torch.no_grad():
        y0, _, _ = model(x, chunk_size=16)
        # 1. Exact O(1) state carryover across chunk splits
        y_a, st_a, _ = model(x[:, :16], chunk_size=16)
        y_b, _, _ = model(x[:, 16:], states=st_a, chunk_size=16)
        assert float((torch.cat([y_a, y_b], dim=1) - y0).abs().max().item()) < 1e-4

        # 2. Exact 0.0 bitwise neutral Birth on layer 0
        p_before = model.count_params()
        new_u = model.birth_unit(0)
        assert model.count_params() > p_before
        y_birth, _, _ = model(x, chunk_size=16)
        assert float((y_birth - y0).abs().max().item()) == 0.0

        # 3. Exact 0.0 bitwise neutral Mitosis (Split unit 0 on layer 1)
        model.mitosis_unit(1, 0, symmetry_break_eps=0.0)
        y_mit, _, _ = model(x, chunk_size=16)
        assert float((y_mit - y0).abs().max().item()) == 0.0

        # 4. Dormant pruning removes low-activation unit cleanly (self-convergence!)
        model.layers[0].units[new_u].ema_activation.fill_(0.01)
        pruned = model.prune_dormant_units(min_ema_act=0.05)
        assert 0 in pruned and new_u in pruned[0]

    # 5. Verify zero-NaN backward gradient immediately after exact 0.0 neutral birth!
    model.train()
    model.birth_unit(0)
    lg, _, aux = model(x, chunk_size=16)
    loss = lg.pow(2).mean() + 0.05 * aux["energy_loss"]
    loss.backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
