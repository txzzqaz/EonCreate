"""Unified Homogeneous Continuum Tissue (UHCT) — Single Dynamics & Single Precision-Kalman Law!

ZERO autograd (`.backward()`), ZERO `torch.optim` (Adam/AdamW/SGD), ZERO modality-specific classes,
ZERO task IDs, ZERO hard weight freezing!

Every `UnifiedFieldSheet` in `UnifiedContinuumTissue` runs under:
  1. **ONE Unified Continuous Spatiotemporal PDE** (multiscale spatial multipole relaxation +
     continuous 2nd-order temporal resonant/exponential traces + energy-preserving skew-symmetric
     advection wave + smooth excitable nonlinearity);
  2. **ONE Unified Site-Local Precision-Kalman Learning Law (`SiteLocalPrecision` / `UnifiedPrecisionKalman`)**:
     - 1D Continuous Chaos (Lorenz-63 / Rossler): online Sherman-Morrison Precision-Kalman (`@torch.no_grad()`);
     - 2D Spatial Maxwell Fields (NeuralMAG `m -> H_demag`): single-pass Information-Form Precision-Kalman
       (`accumulate_info` + `solve_closed_form`, 10,116 folded params, `@torch.no_grad()`);
     - Real Byte/Code Streams (TinyStories / Python Code) & 2D-Field -> English Narration:
       2nd-order inertial Site-Local Precision-Kalman (`step_inertial`, `@torch.no_grad()`) +
       forward-only causal wave eligibility traces (`@torch.no_grad()`).
  3. **Strict-A Autonomous Sheet Birth, Zero-Task-ID Bayesian Routing & Exact 0.0 Neutral Expansion**.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .fields import phi_exc, geomspace_tensor
from .precision import SiteLocalPrecision, UnifiedPrecisionKalman


def _dgelu(x: torch.Tensor) -> torch.Tensor:
    """Exact analytical derivative of GELU (erf form, zero autograd)."""
    s2 = math.sqrt(2.0)
    c = 1.0 / math.sqrt(2.0 * math.pi)
    return 0.5 * (1.0 + torch.erf(x / s2)) + x * c * torch.exp(-0.5 * x * x)


@dataclass
class UnifiedSheetConfig:
    """Single unified configuration for every homogeneous `UnifiedFieldSheet`."""

    field_channels: int = 8         # unified continuous field boundary C (handles 6ch mag OR <=8D 1D chaos!)
    vocab_size: int = 96            # shared discrete event/byte alphabet
    n_spatial_scales: int = 9       # 9 renormalization-group spatial scales (spans 1..512+ grids!)
    k_fine: int = 9                 # near-field local spatial dipole kernel
    k_scale: int = 5                # per-scale spatial multipole kernel
    # Temporal continuous-time multi-scale resonant field (for 1D chaos)
    n_temporal_modes: int = 256
    tau_min: float = 0.008
    tau_max: float = 0.45
    # Continuous symbol trace bank + skew-symmetric advection wave (ZERO BPTT, ZERO autograd!)
    use_wave: bool = True
    wave_sites: int = 48
    wave_dim: int = 12
    # Local 2-layer Precision-Kalman spatial coincidence width (ZERO autograd, ZERO Adam!)
    readout_hidden: int = 1024
    # Continuous physical relaxation constants (exact 0.0 NTC time rescaling)
    t_relax: float = 0.5
    tau_relax: float = 0.5
    # Site-local precision tensor prior
    p0_init: float = 30.0
    r_floor: float = 2e-5


class _NeutralBranch2D(nn.Module):
    """Exact 0.0 bitwise neutral parallel spatial branch inside a `UnifiedFieldSheet`."""

    def __init__(self, in_ch: int, hid_ch: int, out_ch: int, tau: float = 0.5) -> None:
        super().__init__()
        self.tau = float(tau)
        self.proj = nn.Conv2d(in_ch, hid_ch, kernel_size=5, padding=2, bias=False)
        self.out = nn.Conv2d(hid_ch, out_ch, kernel_size=3, padding=1, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, u: torch.Tensor, t_relax: float = 0.5) -> torch.Tensor:
        return self.out((float(t_relax) / self.tau) * self.proj(u))


class UnifiedFieldSheet(nn.Module):
    """ONE SINGLE homogeneous spatiotemporal continuous PDE sheet trained EXCLUSIVELY by
    Site-Local Precision-Kalman & Forward Eligibility Traces (ZERO autograd, ZERO torch.optim!).
    """

    def __init__(self, cfg: UnifiedSheetConfig, device: torch.device, seed: int = 0) -> None:
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.C = int(cfg.field_channels)
        self.V = int(cfg.vocab_size)
        self.S = int(cfg.n_spatial_scales)
        self.k_fine = int(cfg.k_fine)
        self.k_scale = int(cfg.k_scale)
        self.tau_sp = float(cfg.tau_relax)
        self.M = int(cfg.n_temporal_modes)

        torch.manual_seed(seed)
        gen = torch.Generator(device="cpu").manual_seed(seed)

        # =====================================================================
        # 1. SPATIAL 9-SCALE PROGRESSIVE MULTIPOLE PDE KERNELS (Trained by 1-Pass Precision-Kalman!)
        #    Direct folded progressive prolongation:
        #      u_{S-1} = (t/tau) * K_{S-1}(m_{S-1})
        #      u_s     = BilinearUp(u_{s+1}) + (t/tau) * K_s(m_s)
        #    100% Maxwell-linear, 10,116 effective 6ch params (0.66 ms @ 512x512 fp16+CL!),
        #    exact 0.0 NTC time-rescaling, exact 0.0 neutral spatial branch expansion!
        # =====================================================================
        self.scale_convs = nn.ModuleList()
        for s in range(self.S):
            k = self.k_fine if s == 0 else self.k_scale
            conv = nn.Conv2d(self.C, self.C, kernel_size=k, padding=k // 2, bias=False)
            nn.init.zeros_(conv.weight)
            self.scale_convs.append(conv)
        self.neutral_branches = nn.ModuleList()

        # =====================================================================
        # 2. 1D CONTINUOUS TEMPORAL 2ND-ORDER RESONANT FIELD + SITE-LOCAL PRECISION TENSOR
        # =====================================================================
        tau_t = geomspace_tensor(cfg.tau_min, cfg.tau_max, self.M, device, torch.float64)
        zeta_t = torch.where(tau_t > 0.06, torch.full_like(tau_t, 0.85), torch.full_like(tau_t, 0.55))
        self.register_buffer("tau_t", tau_t)
        self.register_buffer("zeta_t", zeta_t)
        self.register_buffer("exc_th_x", torch.full((self.M,), 0.55, device=device, dtype=torch.float64))
        self.register_buffer("exc_th_e", torch.full((self.M,), 0.75, device=device, dtype=torch.float64))

        W_in = (torch.randn((self.M, self.C), generator=gen, dtype=torch.float64) * 0.55).to(device)
        b_in = (torch.randn((self.M,), generator=gen, dtype=torch.float64) * 0.65).to(device)
        rec_mask = torch.zeros((self.M, self.M), dtype=torch.float64)
        for i in range(self.M):
            for d in range(-4, 5):
                if d != 0:
                    rec_mask[i, (i + d) % self.M] = 1.0
        W_rec = (torch.randn((self.M, self.M), generator=gen, dtype=torch.float64) * (0.35 / math.sqrt(8.0)) * rec_mask).to(device)
        self.register_buffer("W_in_t", W_in)
        self.register_buffer("b_in_t", b_in)
        self.register_buffer("W_rec_t", W_rec)

        self.res_feat_dim = 2 * self.M + 1
        self.register_buffer("W_res_out", torch.zeros((self.C, self.res_feat_dim), device=device, dtype=torch.float64))
        self.precision = SiteLocalPrecision(
            feat_dim=self.res_feat_dim, p0=cfg.p0_init, r_floor=cfg.r_floor, device=device, dtype=torch.float64
        )
        self.register_buffer("x_res", torch.zeros(self.M, device=device, dtype=torch.float64))
        self.register_buffer("v_res", torch.zeros(self.M, device=device, dtype=torch.float64))
        self._prop_cache: Dict[float, Tuple[torch.Tensor, ...]] = {}

        # =====================================================================
        # 3. CONTINUOUS SYMBOL TRACES + SKEW-SYMMETRIC WAVE + ZERO-AUTOGRAD PRECISION-KALMAN READOUT
        #    Direct one-hot event traces (8 exponential + 4 2nd-order resonant timescales) +
        #    optional zero-BPTT causal traveling wave + 48D spatial field macro-state ->
        #    2-layer spatial coincidence (W_sym1, W_sym2) trained EXCLUSIVELY via `UnifiedPrecisionKalman`!
        # =====================================================================
        self.n_ev_taus = 8
        self.n_ev_res = 4
        self.dt_ev = 0.05
        taus_ev = geomspace_tensor(0.020, 1.80, self.n_ev_taus, device, torch.float32)
        self.register_buffer("ev_decays", torch.exp(-self.dt_ev / taus_ev))

        tau_er = geomspace_tensor(0.04, 0.45, self.n_ev_res, device, torch.float32)
        zeta_er = torch.full((self.n_ev_res,), 0.45, device=device, dtype=torch.float32)
        w0_er = 1.0 / tau_er
        wd_er = w0_er * torch.sqrt(1.0 - zeta_er * zeta_er)
        self.register_buffer("w0_er", w0_er)
        self.register_buffer("wd_er", wd_er)
        self.register_buffer("zeta_er", zeta_er)
        self.register_buffer("exp_er", torch.exp(-zeta_er * w0_er * self.dt_ev))
        self.register_buffer("cos_er", torch.cos(wd_er * self.dt_ev))
        self.register_buffer("sin_er", torch.sin(wd_er * self.dt_ev))

        if cfg.use_wave:
            K, Dw = cfg.wave_sites, cfg.wave_dim
            A4 = torch.zeros((K, K), device=device, dtype=torch.float32)
            for k in range(K):
                A4[(k + 1) % K, k] = 2.0 / 3.0
                A4[(k - 1) % K, k] = -2.0 / 3.0
                A4[(k + 2) % K, k] = -1.0 / 12.0
                A4[(k - 2) % K, k] = 1.0 / 12.0
            idx_k = torch.arange(K, device=device, dtype=torch.float32)
            dist = torch.minimum(idx_k, K - idx_k)
            g0 = torch.exp(-0.5 * (dist / 1.4) ** 2)
            g0 = g0 / g0.norm()
            sponge = torch.exp(-0.25 * torch.clamp((dist - (K // 2 - 10)) / 8.0, min=0.0) ** 2) * 0.996
            self.register_buffer("A4", A4)
            self.register_buffer("g0", g0)
            self.register_buffer("sponge", sponge)
            self.register_buffer("tap_g", torch.stack([torch.roll(g0, shifts=sh, dims=0) for sh in (0, 2, -2, 4, -4)], dim=0))

            self.register_buffer("w_c", (torch.randn(self.V, generator=gen, dtype=torch.float32) * 0.15).to(device))
            self.register_buffer("a_logit", torch.zeros(self.V, device=device, dtype=torch.float32))
            self.register_buffer("B_pre", (torch.randn((self.V, Dw), generator=gen, dtype=torch.float32) * 0.25).to(device))
            self.register_buffer("B_post", (torch.randn((self.V, Dw), generator=gen, dtype=torch.float32) * 0.25).to(device))
            wave_feat_dim = 5 * Dw
        else:
            wave_feat_dim = 0

        self.macro_dim = 48
        self.H_sym = int(cfg.readout_hidden)
        self.D_sym_in = (1 + self.n_ev_taus + self.n_ev_res) * self.V + wave_feat_dim + self.macro_dim + 1
        self.D_sym_hid = self.H_sym + 1

        # Pure non-autograd weight buffers updated EXCLUSIVELY by `UnifiedPrecisionKalman`!
        self.register_buffer("W_sym1", (torch.randn((self.H_sym, self.D_sym_in), generator=gen, dtype=torch.float32) / math.sqrt(self.D_sym_in)).to(device))
        self.register_buffer("W_sym2", torch.zeros((self.V, self.D_sym_hid), device=device, dtype=torch.float32))
        # Optional normalization stats for 48D spatial macro-state
        self.register_buffer("macro_mean", torch.zeros((1, self.macro_dim), device=device, dtype=torch.float32))
        self.register_buffer("macro_std", torch.ones((1, self.macro_dim), device=device, dtype=torch.float32))

        # Strict-A self-supervised baseline stats
        self.ema_sym_bpb: float = 6.0
        self.trained_sym_tokens: int = 0
        self.trained_field_frames: int = 0

        self.to(device)

    # -------------------------------------------------------------------------
    # A. SPATIAL 9-SCALE CONTINUOUS MULTIPOLE PDE + SINGLE-PASS PRECISION-KALMAN LEARNING!
    # -------------------------------------------------------------------------
    def _extract_multipole_basis_pixels(self, m_in: torch.Tensor, sample_idx: torch.Tensor) -> torch.Tensor:
        """Compute exact 9-scale progressive-prolongation linear dipole basis at `sample_idx` pixels.
        `m_in`: `(1, C_in, H, W)` -> returns `(len(sample_idx), C_in * (k_fine^2 + (S-1)*k_scale^2))`."""
        _, C_in, H, W = m_in.shape
        pyr = [m_in]
        cur = m_in
        for _ in range(1, self.S):
            if cur.shape[-2] < 2 or cur.shape[-1] < 2:
                break
            cur = F.avg_pool2d(cur, kernel_size=2, stride=2)
            pyr.append(cur)

        parts = []
        for s in range(self.S):
            k = self.k_fine if s == 0 else self.k_scale
            if s < len(pyr):
                ms = pyr[s]
                unf = F.unfold(ms, kernel_size=k, padding=k // 2).view(1, C_in * k * k, ms.shape[-2], ms.shape[-1])
                u = unf
                for step_s in range(s - 1, -1, -1):
                    u = F.interpolate(u, size=pyr[step_s].shape[-2:], mode="bilinear", align_corners=False)
                parts.append(u[0].reshape(C_in * k * k, H * W)[:, sample_idx].T)
            else:
                parts.append(torch.zeros((len(sample_idx), C_in * k * k), device=m_in.device, dtype=m_in.dtype))
        return torch.cat(parts, dim=1)

    @torch.no_grad()
    def fit_spatial_field_precision_kalman(
        self,
        frame_iter,
        in_channels: int = 6,
        n_edge_per_frame: int = 2500,
        n_unif_per_frame: int = 4000,
        edge_precision_mult: float = 2.0,
        prior_lambda: float = 1e-4,
    ) -> dict:
        """SINGLE-PASS ZERO-AUTOGRAD, ZERO-ADAM Site-Local Precision-Kalman learning of all
        9-scale spatial multipole PDE kernels!

        Args:
            frame_iter: iterable yielding `(m_frame, y_koe_frame)` tensors of shape `(1, in_channels, H, W)`.
        """
        C_in = int(in_channels)
        D_basis = C_in * (self.k_fine ** 2 + (self.S - 1) * (self.k_scale ** 2))
        pk = UnifiedPrecisionKalman(in_dim=D_basis, out_dim=C_in, prior_lambda=prior_lambda, device=self.device, info_dtype=torch.float64)

        n_frames = 0
        for m_frame, y_koe in frame_iter:
            m = m_frame.to(self.device, dtype=torch.float32)
            y = y_koe.to(self.device, dtype=torch.float32)
            _, _, H, W = m.shape

            # Edge-aware pixel sampling (focus precision on geometric boundaries + full interior!)
            sup = (m.abs().sum(dim=1, keepdim=True) > 1e-6).float()
            er = -F.max_pool2d(-sup, 3, 1, 1)
            er = -F.max_pool2d(-er, 3, 1, 1)
            edge_idx = torch.nonzero((sup - er).view(-1) > 0.5, as_tuple=False).view(-1)
            n_e = min(n_edge_per_frame, len(edge_idx))
            sel_e = edge_idx[torch.randperm(len(edge_idx), device=self.device)[:n_e]] if n_e > 0 else torch.empty(0, device=self.device, dtype=torch.long)
            sel_u = torch.randint(0, H * W, (n_unif_per_frame,), device=self.device)
            sidx = torch.cat([sel_e, sel_u], dim=0)

            Phi = self._extract_multipole_basis_pixels(m, sidx)
            Y_s = y[0].reshape(C_in, H * W)[:, sidx].T
            w = torch.ones((len(sidx),), device=self.device, dtype=torch.float64)
            if n_e > 0:
                w[:n_e] = edge_precision_mult
            pk.accumulate_info(Phi, Y_s, sample_weights=w)
            n_frames += 1

        # Exact single-pass information-form Kalman solution -> fold directly into 9 scale Conv2d kernels!
        W_flat = pk.solve_closed_form()  # (C_in, D_basis)
        off = 0
        for s in range(self.S):
            k = self.k_fine if s == 0 else self.k_scale
            cnt = C_in * k * k
            w_s = W_flat[:, off : off + cnt].view(C_in, C_in, k, k)
            self.scale_convs[s].weight.zero_()
            self.scale_convs[s].weight[:C_in, :C_in].copy_(w_s)
            off += cnt

        self.trained_field_frames += n_frames
        return {"frames": n_frames, "basis_dim": D_basis, "effective_params": C_in * D_basis}

    @torch.no_grad()
    def evolve_spatial_field(
        self,
        U_field: torch.Tensor,
        t_relax: Optional[float] = None,
        return_macro: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """Advance the 9-scale progressive continuous multipole PDE on `U_field: (B, C_in <= C, H, W)`."""
        tr = self.cfg.t_relax if t_relax is None else float(t_relax)
        c_t = tr / self.tau_sp
        B, C_in, H, W = U_field.shape
        U_pad = F.pad(U_field, (0, 0, 0, 0, 0, self.C - C_in)) if C_in < self.C else U_field[:, : self.C]

        pyr: List[torch.Tensor] = [U_pad]
        cur = U_pad
        for _ in range(1, self.S):
            if cur.shape[-2] < 2 or cur.shape[-1] < 2:
                break
            cur = F.avg_pool2d(cur, kernel_size=2, stride=2)
            pyr.append(cur)

        S_eff = len(pyr)
        u = c_t * self.scale_convs[S_eff - 1](pyr[-1])
        u_top = u
        for s in range(S_eff - 2, -1, -1):
            u = F.interpolate(u, size=pyr[s].shape[-2:], mode="bilinear", align_corners=False) + c_t * self.scale_convs[s](pyr[s])

        for br in self.neutral_branches:
            u = u + br(U_pad, t_relax=tr)

        H_out = u[:, :C_in]
        if not return_macro:
            return H_out
        macro = self._extract_spatial_macro(U_pad.float(), u.float(), u_top.float())
        return H_out, macro

    @staticmethod
    def _extract_spatial_macro(U_pad: torch.Tensor, H_full: torch.Tensor, u_top: torch.Tensor) -> torch.Tensor:
        """48D strictly resolution-invariant physical macro-state extracted from the SAME PDE evolution."""
        B, _, H, W = U_pad.shape
        m = U_pad[:, :6]
        hf = H_full[:, :6]

        sup = (m.abs().sum(dim=1, keepdim=True) > 1e-4).float()
        fill = sup.mean(dim=(2, 3))
        dx_s = (sup[:, :, :, 1:] - sup[:, :, :, :-1]).abs().mean(dim=(2, 3)) * math.sqrt(W)
        dy_s = (sup[:, :, 1:, :] - sup[:, :, :-1, :]).abs().mean(dim=(2, 3)) * math.sqrt(H)
        h1, h2 = H // 3, 2 * H // 3
        w1, w2 = W // 3, 2 * W // 3
        center_fill = sup[:, :, h1:h2, w1:w2].mean(dim=(2, 3))
        q_tl = sup[:, :, : H // 4, : W // 4].mean(dim=(2, 3))
        q_tr = sup[:, :, : H // 4, 3 * W // 4 :].mean(dim=(2, 3))
        q_bl = sup[:, :, 3 * H // 4 :, : W // 4].mean(dim=(2, 3))
        q_br = sup[:, :, 3 * H // 4 :, 3 * W // 4 :].mean(dim=(2, 3))
        mid_top = sup[:, :, : H // 4, W // 3 : 2 * W // 3].mean(dim=(2, 3))
        mid_bot = sup[:, :, 3 * H // 4 :, W // 3 : 2 * W // 3].mean(dim=(2, 3))
        mid_lft = sup[:, :, H // 3 : 2 * H // 3, : W // 4].mean(dim=(2, 3))
        mid_rgt = sup[:, :, H // 3 : 2 * H // 3, 3 * W // 4 :].mean(dim=(2, 3))
        asym_lr = (sup - torch.flip(sup, dims=[-1])).abs().mean(dim=(2, 3))
        asym_tb = (sup - torch.flip(sup, dims=[-2])).abs().mean(dim=(2, 3))
        hole_l = sup[:, :, 3 * H // 8 : 5 * H // 8, W // 5 : 2 * W // 5].mean(dim=(2, 3))
        hole_r = sup[:, :, 3 * H // 8 : 5 * H // 8, 3 * W // 5 : 4 * W // 5].mean(dim=(2, 3))
        geom16 = torch.cat([fill, dx_s, dy_s, center_fill, q_tl, q_tr, q_bl, q_br, mid_top, mid_bot, mid_lft, mid_rgt, asym_lr, asym_tb, hole_l, hole_r], dim=1)

        denom = sup.sum(dim=(2, 3)).clamp_min(1.0)
        m_mean = (m * sup).sum(dim=(2, 3)) / denom
        m_var = (((m - m_mean[:, :, None, None]) ** 2) * sup).sum(dim=(2, 3)) / denom
        dm_x = ((m[:, :, :, 1:] - m[:, :, :, :-1]) ** 2 * sup[:, :, :, 1:] * sup[:, :, :, :-1]).mean(dim=(1, 2, 3)).unsqueeze(1)
        dm_y = ((m[:, :, 1:, :] - m[:, :, :-1, :]) ** 2 * sup[:, :, 1:, :] * sup[:, :, :-1, :]).mean(dim=(1, 2, 3)).unsqueeze(1)
        curl0 = (m[:, 1:2, :, 1:] - m[:, 1:2, :, :-1])[:, :, :-1, :] - (m[:, 0:1, 1:, :] - m[:, 0:1, :-1, :])[:, :, :, :-1]
        curl_mean = curl0.mean(dim=(2, 3)) * math.sqrt(H)
        curl_abs = curl0.abs().mean(dim=(2, 3)) * math.sqrt(H)
        tex16 = torch.cat([m_mean, m_var, dm_x * 100.0, dm_y * 100.0, curl_mean, curl_abs], dim=1)

        h_rms = torch.sqrt((hf ** 2).mean(dim=(2, 3)) + 1e-8)
        h_max = hf.abs().amax(dim=(2, 3)) / 10.0
        e_demag = (-(m * hf).sum(dim=1, keepdim=True) * sup).sum(dim=(2, 3)) / denom
        top_rms = torch.sqrt((u_top ** 2).mean(dim=(1, 2, 3)) + 1e-8).unsqueeze(1)
        top_c = u_top.mean(dim=(2, 3))[:, :2]
        field16 = torch.cat([h_rms, h_max, e_demag, top_rms, top_c], dim=1)
        return torch.cat([geom16, tex16, field16], dim=1)

    @torch.no_grad()
    def expand_neutral_spatial_branch(self, branch_channels: int = 8) -> int:
        dev = self.scale_convs[0].weight.device
        dt = self.scale_convs[0].weight.dtype
        br = _NeutralBranch2D(self.C, branch_channels, self.C, tau=self.tau_sp).to(device=dev, dtype=dt)
        self.neutral_branches.append(br)
        return len(self.neutral_branches) - 1

    # -------------------------------------------------------------------------
    # B. 1D CONTINUOUS TEMPORAL RESONANT STEP + SITE-LOCAL PRECISION (ZERO AUTOGRAD!)
    # -------------------------------------------------------------------------
    def _get_prop(self, dt: float) -> Tuple[torch.Tensor, ...]:
        key = float(dt)
        if key not in self._prop_cache:
            w0 = 1.0 / self.tau_t
            wd = w0 * torch.sqrt(torch.clamp(1.0 - self.zeta_t * self.zeta_t, min=1e-8))
            exp_t = torch.exp(-self.zeta_t * w0 * key)
            cos_t = torch.cos(wd * key)
            sin_t = torch.sin(wd * key)
            self._prop_cache[key] = (w0, wd, exp_t, cos_t, sin_t)
        return self._prop_cache[key]

    @torch.no_grad()
    def reset_temporal_state(self) -> None:
        self.x_res.zero_()
        self.v_res.zero_()

    @torch.no_grad()
    def step_temporal_1d(self, u_b: torch.Tensor, dt: float) -> Tuple[torch.Tensor, torch.Tensor, float]:
        u_b = u_b.to(device=self.x_res.device, dtype=torch.float64)
        w0, wd, exp_t, cos_t, sin_t = self._get_prop(dt)
        px_prev = phi_exc(self.x_res, self.exc_th_x)
        drive = self.W_in_t @ u_b + self.b_in_t + self.W_rec_t @ px_prev
        e_jump = self.x_res - drive
        c2 = (self.v_res + self.zeta_t * w0 * e_jump) / wd
        self.x_res = drive + exp_t * (e_jump * cos_t + c2 * sin_t)
        self.v_res = exp_t * ((-self.zeta_t * w0 * e_jump + wd * c2) * cos_t + (-self.zeta_t * w0 * c2 - wd * e_jump) * sin_t)
        feat = torch.cat([
            phi_exc(self.x_res, self.exc_th_x),
            phi_exc(e_jump, self.exc_th_e),
            torch.ones((1,), device=self.x_res.device, dtype=torch.float64),
        ], dim=0)
        delta = self.W_res_out @ feat
        dk = self.precision.epistemic_leverage(feat)
        return feat, delta, dk

    # -------------------------------------------------------------------------
    # C. ZERO-AUTOGRAD, ZERO-ADAM PRECISION-KALMAN SYMBOL & CROSS-MODAL LEARNING!
    # -------------------------------------------------------------------------
    def init_symbol_state(self, B: int) -> dict:
        st = {
            "h_exp": torch.zeros((B, self.n_ev_taus, self.V), device=self.device),
            "x_er": torch.zeros((B, self.n_ev_res, self.V), device=self.device),
            "v_er": torch.zeros((B, self.n_ev_res, self.V), device=self.device),
        }
        if self.cfg.use_wave:
            st["psi"] = torch.zeros((B, self.cfg.wave_sites, self.cfg.wave_dim), device=self.device)
        return st

    @torch.no_grad()
    def _advance_symbol_step(self, st: dict, u_t: torch.Tensor, macro_norm: torch.Tensor, wave_ops=None) -> torch.Tensor:
        """Strictly causal @torch.no_grad() step of continuous symbol traces + wave -> feature vector `(B, D_sym_in)`."""
        B = u_t.shape[0]
        oh = F.one_hot(u_t, self.V).float()
        st["h_exp"] = self.ev_decays[None, :, None] * st["h_exp"] + (1.0 - self.ev_decays[None, :, None]) * oh[:, None, :]
        dx0 = st["x_er"] - oh[:, None, :]
        c2 = (st["v_er"] + self.zeta_er[None, :, None] * self.w0_er[None, :, None] * dx0) / self.wd_er[None, :, None]
        st["x_er"] = oh[:, None, :] + self.exp_er[None, :, None] * (dx0 * self.cos_er[None, :, None] + c2 * self.sin_er[None, :, None])
        st["v_er"] = self.exp_er[None, :, None] * (
            (-self.zeta_er[None, :, None] * self.w0_er[None, :, None] * dx0 + self.wd_er[None, :, None] * c2) * self.cos_er[None, :, None]
            + (-self.zeta_er[None, :, None] * self.w0_er[None, :, None] * c2 - self.wd_er[None, :, None] * dx0) * self.sin_er[None, :, None]
        )
        parts = [oh, st["h_exp"].reshape(B, -1), st["x_er"].reshape(B, -1)]
        if self.cfg.use_wave:
            M_op, a_b = wave_ops
            psi = st["psi"]
            hp = torch.einsum("k,bkd->bd", self.g0, psi)
            psi_pre = psi - torch.einsum("b,k,bd->bkd", a_b[u_t], self.g0, hp) + torch.einsum("k,bd->bkd", self.g0, self.B_pre[u_t])
            psi = torch.bmm(M_op[u_t], psi_pre) + torch.einsum("k,bd->bkd", self.g0, self.B_post[u_t])
            st["psi"] = psi
            parts.append(torch.einsum("tk,bkd->btd", self.tap_g, psi).reshape(B, -1))
        parts.append(macro_norm)
        parts.append(torch.ones((B, 1), device=self.device))
        return torch.cat(parts, dim=1)

    @torch.no_grad()
    def _precompute_wave_ops(self):
        if not self.cfg.use_wave:
            return None
        U = torch.stack([torch.linalg.matrix_exp(self.w_c[vi] * self.A4) for vi in range(self.V)], dim=0)
        return self.sponge[None, :, None] * U, torch.sigmoid(self.a_logit)

    @torch.no_grad()
    def _forward_sym_logits(self, Z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        A1 = Z @ self.W_sym1.T
        S1 = F.gelu(A1)
        S_aug = torch.cat([S1, torch.ones((len(Z), 1), device=Z.device, dtype=Z.dtype)], dim=1)
        logits = S_aug @ self.W_sym2.T
        return logits, A1, S_aug

    @torch.no_grad()
    def train_symbol_stream_precision_kalman(
        self,
        ids: torch.Tensor,
        n_epochs: int = 24,
        batch_streams: int = 64,
        chunk_len: int = 64,
    ) -> float:
        """100% ZERO-AUTOGRAD, ZERO-ADAM Site-Local Precision-Kalman training on a continuous byte/code stream!"""
        ids_np = ids.detach().cpu().numpy()
        N = len(ids_np)
        seg_len = (N - 1) // batch_streams
        streams = torch.tensor(
            np.stack([ids_np[b * seg_len : b * seg_len + seg_len + 1] for b in range(batch_streams)]),
            device=self.device,
            dtype=torch.long,
        )
        B = batch_streams
        w_ops = self._precompute_wave_ops()
        zero_m = torch.zeros((B, self.macro_dim), device=self.device)

        pk1 = UnifiedPrecisionKalman(self.D_sym_in, self.H_sym, prior_lambda=80.0, device=self.device, info_dtype=torch.float64)
        pk2 = UnifiedPrecisionKalman(self.D_sym_hid, self.V, prior_lambda=120.0, device=self.device, info_dtype=torch.float64)

        # Pass 1: Extract causal continuous multiscale features & accumulate exact input precision J1
        Z_chunks, Y_chunks = [], []
        st = self.init_symbol_state(B)
        for start in range(0, seg_len - 1, chunk_len):
            end = min(start + chunk_len, seg_len - 1)
            zs = [self._advance_symbol_step(st, streams[:, t], zero_m, w_ops) for t in range(start, end)]
            Z_blk = torch.stack(zs, dim=1).reshape(-1, self.D_sym_in)
            Y_blk = streams[:, start + 1 : end + 1].reshape(-1)
            pk1.accumulate_info(Z_blk)
            Z_chunks.append(Z_blk.half())
            Y_chunks.append(Y_blk)

        pk1.refresh_precision()
        n_chunks = len(Z_chunks)
        last_bpb = 6.0

        for ep in range(n_epochs):
            cos_f = 0.5 * (1.0 + math.cos(math.pi * ep / n_epochs))
            lr1 = 18.0 * (0.15 + 0.85 * cos_f)
            lr2 = 6.0 * (0.15 + 0.85 * cos_f)

            if ep % 2 == 0:
                pk2.reset_info(prior_lambda=120.0)
                for ci in range(0, n_chunks, 2):
                    Zb = Z_chunks[ci].float()
                    Sb = torch.cat([F.gelu(Zb @ self.W_sym1.T), torch.ones((len(Zb), 1), device=self.device)], dim=1)
                    pk2.accumulate_info(Sb, alpha=2.0)
                pk2.refresh_precision()

            ep_loss = 0.0
            ep_tok = 0
            for ci in torch.randperm(n_chunks).tolist():
                Zb = Z_chunks[ci].float()
                Yb = Y_chunks[ci]
                logits, A1, S_aug = self._forward_sym_logits(Zb)
                probs = F.softmax(logits, dim=-1)
                ep_loss += float(F.cross_entropy(logits, Yb, reduction="sum").item())
                ep_tok += len(Yb)

                E2 = F.one_hot(Yb, self.V).float() - probs
                E1 = (E2 @ self.W_sym2[:, : self.H_sym]) * _dgelu(A1)
                pk2.step_inertial(self.W_sym2, E2, S_aug, lr=lr2, momentum=0.75, weight_decay=5e-5, max_norm=3.0)
                pk1.step_inertial(self.W_sym1, E1, Zb, lr=lr1, momentum=0.75, weight_decay=5e-5, max_norm=3.0)

            last_bpb = (ep_loss / max(ep_tok, 1)) / math.log(2.0)
            self.ema_sym_bpb = 0.7 * self.ema_sym_bpb + 0.3 * last_bpb
            self.trained_sym_tokens += ep_tok

        return last_bpb

    @torch.no_grad()
    def train_spatial_narration_precision_kalman(
        self,
        macros_raw: torch.Tensor,
        char_in: torch.Tensor,
        char_tgt: torch.Tensor,
        n_epochs: int = 35,
        batch_size: int = 32,
    ) -> float:
        """100% ZERO-AUTOGRAD, ZERO-ADAM Site-Local Precision-Kalman training of `2D Spatial Field -> English Narration`
        directly from this sheet's OWN evolved 48D macro-states!"""
        m_mean = macros_raw.mean(dim=0, keepdim=True)
        m_std = macros_raw.std(dim=0, keepdim=True).clamp_min(1e-4)
        self.macro_mean.copy_(m_mean)
        self.macro_std.copy_(m_std)
        M_norm = ((macros_raw - m_mean) / m_std).clamp(-6.0, 6.0)

        N, L = char_in.shape
        w_ops = self._precompute_wave_ops()

        # Precompute exact causal features for all supervised character positions
        st = self.init_symbol_state(N)
        Z_all_steps = [self._advance_symbol_step(st, char_in[:, t], M_norm, w_ops) for t in range(L)]
        Z_full = torch.stack(Z_all_steps, dim=1)  # (N, L, D_sym_in)
        valid = char_tgt >= 0
        Z_sup = Z_full[valid]       # (N_sup, D_sym_in)
        Y_sup = char_tgt[valid]     # (N_sup,)

        pk1 = UnifiedPrecisionKalman(self.D_sym_in, self.H_sym, prior_lambda=25.0, device=self.device, info_dtype=torch.float64)
        pk2 = UnifiedPrecisionKalman(self.D_sym_hid, self.V, prior_lambda=40.0, device=self.device, info_dtype=torch.float64)
        pk1.accumulate_info(Z_sup)
        pk1.refresh_precision()

        n_sup = len(Z_sup)
        bs = min(n_sup, batch_size * 16)
        last_loss = 5.0
        for ep in range(n_epochs):
            cos_f = 0.5 * (1.0 + math.cos(math.pi * ep / n_epochs))
            lr1 = 10.0 * (0.2 + 0.8 * cos_f)
            lr2 = 4.0 * (0.2 + 0.8 * cos_f)

            if ep % 3 == 0:
                pk2.reset_info(prior_lambda=40.0)
                Sb = torch.cat([F.gelu(Z_sup @ self.W_sym1.T), torch.ones((n_sup, 1), device=self.device)], dim=1)
                pk2.accumulate_info(Sb)
                pk2.refresh_precision()

            perm = torch.randperm(n_sup, device=self.device)
            ep_l = 0.0
            for i in range(0, n_sup, bs):
                idx = perm[i : i + bs]
                Zb, Yb = Z_sup[idx], Y_sup[idx]
                logits, A1, S_aug = self._forward_sym_logits(Zb)
                probs = F.softmax(logits, dim=-1)
                ep_l += float(F.cross_entropy(logits, Yb, reduction="sum").item())
                E2 = F.one_hot(Yb, self.V).float() - probs
                E1 = (E2 @ self.W_sym2[:, : self.H_sym]) * _dgelu(A1)
                pk2.step_inertial(self.W_sym2, E2, S_aug, lr=lr2, momentum=0.70, weight_decay=1e-4, max_norm=3.0)
                pk1.step_inertial(self.W_sym1, E1, Zb, lr=lr1, momentum=0.70, weight_decay=1e-4, max_norm=3.0)
            last_loss = ep_l / max(n_sup, 1)

        self.trained_sym_tokens += n_sup
        self.ema_sym_bpb = last_loss / math.log(2.0)
        return last_loss

    @torch.no_grad()
    def eval_symbol_stream(self, ev_ids: torch.Tensor, macro_raw: Optional[torch.Tensor] = None) -> torch.Tensor:
        ev = ev_ids.to(self.device, dtype=torch.long)
        st = self.init_symbol_state(1)
        w_ops = self._precompute_wave_ops()
        if macro_raw is None:
            m_norm = torch.zeros((1, self.macro_dim), device=self.device)
        else:
            m_norm = ((macro_raw.to(self.device).reshape(1, self.macro_dim) - self.macro_mean) / self.macro_std).clamp(-6.0, 6.0)
        outs = []
        for t in range(len(ev) - 1):
            z = self._advance_symbol_step(st, ev[t : t + 1], m_norm, w_ops)
            lg, _, _ = self._forward_sym_logits(z)
            outs.append(lg[0])
        return torch.stack(outs, dim=0)

    @torch.no_grad()
    def narrate_spatial_field(
        self,
        U_field: torch.Tensor,
        prompt_ids: List[int],
        stop_id: int,
        max_len: int = 80,
    ) -> Tuple[torch.Tensor, List[int]]:
        """ONE forward PDE evolution -> returns BOTH 2D field prediction AND autoregressive English report!"""
        H_out, macro = self.evolve_spatial_field(U_field, return_macro=True)
        m_norm = ((macro.float() - self.macro_mean) / self.macro_std).clamp(-6.0, 6.0)
        st = self.init_symbol_state(1)
        w_ops = self._precompute_wave_ops()

        lg = None
        for pid in prompt_ids:
            z = self._advance_symbol_step(st, torch.tensor([pid], device=self.device, dtype=torch.long), m_norm, w_ops)
            lg, _, _ = self._forward_sym_logits(z)
        gen: List[int] = []
        for _ in range(max_len):
            nxt = int(lg[0].argmax().item())
            gen.append(nxt)
            if nxt == stop_id:
                break
            z = self._advance_symbol_step(st, torch.tensor([nxt], device=self.device, dtype=torch.long), m_norm, w_ops)
            lg, _, _ = self._forward_sym_logits(z)
        return H_out, gen


class UnifiedContinuumTissue:
    """Homogeneous Resident Pool of `UnifiedFieldSheet`s — Single Class, Single Precision-Kalman Law!"""

    def __init__(self, cfg: Optional[UnifiedSheetConfig] = None, device: str = "auto", seed: int = 0) -> None:
        self.cfg = cfg if cfg is not None else UnifiedSheetConfig()
        self.device = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
        self.seed = int(seed)
        self.sheets: List[UnifiedFieldSheet] = [UnifiedFieldSheet(self.cfg, self.device, seed=self.seed)]
        self.t: float = 0.0
        self.global_1d_step: int = 0

        self._ema_nll_1d: List[float] = [0.0]
        self._nll_1d_init: bool = False
        self._ema_log_rel_1d: float = 0.0
        self._ema_e2_1d: float = 0.0
        self._cooldown_1d: int = 0
        self.birth_log: List[Tuple[str, int]] = []

    @property
    def n_sheets(self) -> int:
        return len(self.sheets)

    @torch.no_grad()
    def expand_neutral_sheet(self, reason: str = "manual") -> int:
        idx = self.n_sheets
        sh = UnifiedFieldSheet(self.cfg, self.device, seed=self.seed + 100 * idx)
        self.sheets.append(sh)
        self._ema_nll_1d.append(1e9)
        self.birth_log.append((reason, idx))
        return idx

    @torch.no_grad()
    def step_1d_stream(
        self,
        u_t: torch.Tensor,
        dt: float,
        u_next: Optional[torch.Tensor] = None,
        train: bool = False,
        autonomous: bool = True,
    ) -> Tuple[torch.Tensor, List[float]]:
        u_t = u_t.to(device=self.device, dtype=torch.float64)
        fs, deltas, dks = [], [], []
        for sh in self.sheets:
            f, d, dk = sh.step_temporal_1d(u_t, dt)
            fs.append(f); deltas.append(d); dks.append(dk)

        nu = 3.0
        nlls = []
        for k, sh in enumerate(self.sheets):
            if not sh.precision.mature:
                nlls.append(1e9)
            else:
                Rk = sh.precision.effective_R()
                nlls.append(math.log(Rk) + 0.5 * (nu + 1.0) * math.log1p(dks[k] / nu))

        if len(self._ema_nll_1d) != self.n_sheets or not self._nll_1d_init:
            self._ema_nll_1d = list(nlls)
            self._nll_1d_init = True
        else:
            alpha = min(1.0, dt / 0.04)
            self._ema_nll_1d = [
                (1.0 - alpha) * e0 + alpha * en if (en < 1e8 and e0 < 1e8) else en
                for e0, en in zip(self._ema_nll_1d, nlls)
            ]

        if not any(sh.precision.mature for sh in self.sheets):
            gs = [1.0] + [0.0] * (self.n_sheets - 1)
        else:
            log_ev = [-2.0 * en for en in self._ema_nll_1d]
            m_ev = max(log_ev)
            ws = [math.exp(max(le - m_ev, -80.0)) if le > -1e8 else 0.0 for le in log_ev]
            sw = sum(ws)
            gs = [w / sw for w in ws] if sw > 0.0 else [1.0] + [0.0] * (self.n_sheets - 1)

        delta_hat = torch.zeros_like(u_t)
        for g, d in zip(gs, deltas):
            if g > 0.0:
                delta_hat = delta_hat + g * d
        u_hat = u_t + delta_hat

        if train and u_next is not None:
            u_next = u_next.to(device=self.device, dtype=torch.float64)
            tgt_d = u_next - u_t
            e2_now = float(torch.mean((u_next - u_hat) ** 2).item())
            self._ema_e2_1d = 0.90 * self._ema_e2_1d + 0.10 * min(e2_now, 10.0)

            unmatured = [k for k, sh in enumerate(self.sheets) if not sh.precision.mature]
            newest = unmatured[-1] if unmatured else None
            if newest is not None and (newest == 0 or (self.sheets[newest].trained_sym_tokens == 0 and self.sheets[newest].trained_field_frames == 0)):
                err = tgt_d - deltas[newest]
                self.sheets[newest].precision.update_kalman(self.sheets[newest].W_res_out, fs[newest], err, weight=1.0)
            else:
                mature_ids = [k for k, sh in enumerate(self.sheets) if sh.precision.mature]
                rel_ds = [dks[k] / max(self.sheets[k].precision.ema_d_own, 0.015) for k in mature_ids]
                guarded = autonomous and (min(rel_ds) > 5.0) and (e2_now > 5e-4)
                if not guarded:
                    for k in mature_ids:
                        if gs[k] > 1e-3:
                            err = tgt_d - deltas[k]
                            self.sheets[k].precision.update_kalman(self.sheets[k].W_res_out, fs[k], err, weight=gs[k])
                if autonomous:
                    if self._cooldown_1d > 0:
                        self._cooldown_1d -= 1
                    else:
                        lr_min = min(math.log1p(r) for r in rel_ds)
                        self._ema_log_rel_1d = 0.92 * self._ema_log_rel_1d + 0.08 * min(lr_min, 12.0)
                        if self._ema_log_rel_1d > math.log1p(10.0) and self._ema_e2_1d > 5e-4 and self.n_sheets < 8:
                            self.expand_neutral_sheet(reason=f"1d_ood_step_{self.global_1d_step}")
                            self._ema_log_rel_1d = 0.0
                            self._cooldown_1d = 400

        self.global_1d_step += 1
        self.t += float(dt)
        return u_hat, gs

    @torch.no_grad()
    def ingest_symbol_stream(self, ids: torch.Tensor, n_epochs: int = 24, batch_streams: int = 64, chunk_len: int = 64) -> dict:
        """Zero-autograd, zero-Adam, zero-task-ID symbol stream ingestion with autonomous Strict-A sheet birth!"""
        ids = ids.to(self.device, dtype=torch.long)
        sym_sheets = [k for k, sh in enumerate(self.sheets) if sh.trained_sym_tokens > 0]
        born_new = False
        if not sym_sheets:
            chosen = 0
        else:
            probe = ids[: min(700, len(ids))]
            surprises = []
            for k in sym_sheets:
                lg = self.sheets[k].eval_symbol_stream(probe)[80:]
                pb = float(F.cross_entropy(lg, probe[81:]).item()) / math.log(2.0)
                surprises.append((pb - self.sheets[k].ema_sym_bpb, k))
            best_surp, best_k = min(surprises, key=lambda x: x[0])
            if best_surp > 1.0:
                chosen = self.expand_neutral_sheet(reason=f"sym_ood_surp_{best_surp:.2f}")
                born_new = True
            else:
                chosen = best_k

        bpb = self.sheets[chosen].train_symbol_stream_precision_kalman(ids, n_epochs=n_epochs, batch_streams=batch_streams, chunk_len=chunk_len)
        return {"chosen_sheet": chosen, "born_new_sheet": born_new, "n_sheets": self.n_sheets, "final_train_bpb": bpb}

    @torch.no_grad()
    def eval_symbol_stream_zero_id(self, ev_ids: torch.Tensor, warmup: int = 100, brk_ids: Optional[List[int]] = None) -> dict:
        ev = ev_ids.to(self.device, dtype=torch.long)
        active_k = [k for k, sh in enumerate(self.sheets) if sh.trained_sym_tokens > 0]
        assert active_k, "No symbol-trained sheets yet."
        probs = [F.softmax(self.sheets[k].eval_symbol_stream(ev), dim=-1) for k in active_k]
        nb = len(active_k)
        ema_nll = [4.0] * nb
        nll_s, t1, t5, ne, bh, bt = 0.0, 0, 0, 0, 0, 0
        bset = set(brk_ids) if brk_ids else set()
        g_acc = [0.0] * nb

        for t in range(len(ev) - 1):
            mn = min(ema_nll)
            ws = [math.exp(max(-4.0 * (e - mn), -60.0)) for e in ema_nll]
            sw = sum(ws)
            gs = [w / sw for w in ws]
            mix = torch.zeros_like(probs[0][t])
            for g, pr in zip(gs, probs):
                if g > 1e-6:
                    mix = mix + g * pr[t]
            yi = int(ev[t + 1].item())
            if t >= warmup:
                nll_s += -math.log2(max(float(mix[yi].item()), 1e-12))
                top5 = torch.topk(mix, 5).indices.tolist()
                if top5[0] == yi:
                    t1 += 1
                if yi in top5:
                    t5 += 1
                ne += 1
                for i in range(nb):
                    g_acc[i] += gs[i]
                if yi in bset:
                    bt += 1
                    if brk_ids[int(mix[brk_ids].argmax().item())] == yi:
                        bh += 1
            for i in range(nb):
                ema_nll[i] = 0.92 * ema_nll[i] + 0.08 * (-math.log2(max(float(probs[i][t, yi].item()), 1e-12)))

        res = {
            "bpb": nll_s / max(ne, 1),
            "top1": t1 / max(ne, 1),
            "top5": t5 / max(ne, 1),
            "active_sheets": active_k,
            "mean_responsibilities": [g / max(ne, 1) for g in g_acc],
        }
        if bt > 0:
            res["bracket_close_acc"] = bh / bt
        return res

    def primary_spatial_sheet(self) -> UnifiedFieldSheet:
        return self.sheets[0]

    def status(self) -> dict:
        return {
            "t": round(self.t, 3),
            "device": str(self.device),
            "learning_law": "UnifiedPrecisionKalman (ZERO autograd, ZERO torch.optim)",
            "n_homogeneous_sheets": self.n_sheets,
            "sheet_class": type(self.sheets[0]).__name__,
            "births": list(self.birth_log),
            "per_sheet": [
                {
                    "idx": k,
                    "1d_mature": sh.precision.mature,
                    "1d_R": round(sh.precision.R_aleat, 10),
                    "field_frames": sh.trained_field_frames,
                    "sym_tokens": sh.trained_sym_tokens,
                    "sym_ema_bpb": round(sh.ema_sym_bpb, 3),
                    "neutral_spatial_branches": len(sh.neutral_branches),
                }
                for k, sh in enumerate(self.sheets)
            ],
        }
