"""SORC-Torch: GPU-Accelerated Continuous-Time Self-Organizing Resonant Continuum.

Faithful PyTorch/CUDA implementation of the SORC v5 first-principles differential equations,
supporting:
  - Both `float64` (machine-precision NTC & neutral expansion proofs) and `float32` on CUDA GPU.
  - Arbitrary strictly local topologies (1D rings, 2D multi-hop depth shells, local spatial fields).
  - Smooth C^infty excitable threshold activation `phi_exc(x, th) = tanh(x) * (x^2 / (x^2 + th^2))^2`
    + optional local resting offsets `b` (enables both odd and even / quadratic coincidence detection
    while strictly preserving `0.0` bitwise neutral expansion!).
  - Euler-Lagrange unified local force residual for multi-hop deep local credit assignment
    (`tau_e * de/dt = -e + f_ext + recip`) — zero global BPTT!
  - Activity-gated continuous metaplasticity (`Omega`, `Omega_L`) — soft consolidation +
    contradiction melting (zero hard weight freezing!).
  - Exact block-triangular neutral capacity expansion & coarse-graining projection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple
import math
import torch


@dataclass
class SORCTorchParams:
    tau_x_min: float = 0.22
    tau_x_max: float = 2.80
    zeta: float = 0.14
    exc_th: float = 0.45
    tau_e: float = 0.06
    tau_a: float = 5.0
    tau_omega: float = 4.0

    gamma_a: float = 0.12
    gamma_l: float = 0.20
    leak_x: float = 0.04
    err_feedback: float = 0.55
    jump_bound: float = 2.0

    eta_w: float = 0.45
    eta_b: float = 0.15
    alpha_w: float = 0.0002
    eta_l: float = 0.15
    alpha_l: float = 0.004
    rho_0: float = 0.06

    beta_omega: float = 45.0
    kappa_omega: float = 180.0
    gamma_unlearn: float = 5.0
    omega_leak: float = 0.001
    w_bound: float = 4.0
    l_bound: float = 3.0


def phi_exc(x: torch.Tensor, th: torch.Tensor) -> torch.Tensor:
    t = torch.tanh(x)
    th2 = th * th
    x2 = x * x
    g = torch.where(th2 > 0.0, x2 / (x2 + th2 + 1e-12), torch.ones_like(x))
    return t * (g * g)


def dphi_exc(x: torch.Tensor, th: torch.Tensor) -> torch.Tensor:
    t = torch.tanh(x)
    dt = 1.0 - t * t
    th2 = th * th
    x2 = x * x
    denom = x2 + th2 + 1e-12
    g = torch.where(th2 > 0.0, x2 / denom, torch.ones_like(x))
    dg = torch.where(th2 > 0.0, 2.0 * x * th2 / (denom * denom), torch.zeros_like(x))
    return dt * (g * g) + t * (2.0 * g * dg)


def sigma_pos(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(x * x + 1e-4) - 1e-2


def geomspace_tensor(a: float, b: float, n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if n <= 1:
        return torch.tensor([math.sqrt(a * b)], device=device, dtype=dtype)
    return torch.exp(torch.linspace(math.log(a), math.log(b), n, device=device, dtype=dtype))


class SORCTorchMedium:
    """GPU/CPU continuous-time local SORC field supporting batched or single-instance execution."""

    def __init__(
        self,
        n_nodes: int,
        mask: torch.Tensor,
        lat_mask: Optional[torch.Tensor] = None,
        params: Optional[SORCTorchParams] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
        seed: int = 0,
        init_w_scale: float = 0.20,
        init_b_scale: float = 0.0,
        init_l_scale: float = 0.03,
    ) -> None:
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype
        self.n = int(n_nodes)
        self.params = params if params is not None else SORCTorchParams()

        gen = torch.Generator(device="cpu").manual_seed(seed)

        self.mask = mask.to(device=self.device, dtype=self.dtype)
        if lat_mask is None:
            lm = self.mask.clone()
            lm.fill_diagonal_(0.0)
            self.lat_mask = lm
        else:
            self.lat_mask = lat_mask.to(device=self.device, dtype=self.dtype)

        self.tau_x = geomspace_tensor(self.params.tau_x_min, self.params.tau_x_max, self.n, self.device, self.dtype)
        self.zeta = torch.full((self.n,), self.params.zeta, device=self.device, dtype=self.dtype)
        self.exc_th = torch.full((self.n,), self.params.exc_th, device=self.device, dtype=self.dtype)

        # Continuous state (N,)
        self.x = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.v = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.e = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.a = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.t = 0.0

        # Plastic weights, local resting offsets b, lateral inhibition L, metaplastic stiffness Omega
        deg = torch.clamp(self.mask.sum(dim=1, keepdim=True), min=1.0)
        raw_w = torch.randn((self.n, self.n), generator=gen, dtype=self.dtype).to(self.device) * init_w_scale
        self.W = (raw_w / torch.sqrt(deg)) * self.mask
        self.W_fb = self.W.T.clone()

        raw_b = torch.randn((self.n,), generator=gen, dtype=self.dtype).to(self.device) * init_b_scale
        self.b = raw_b
        self.b_plastic_mask = torch.ones(self.n, device=self.device, dtype=self.dtype)

        raw_l = torch.abs(torch.randn((self.n, self.n), generator=gen, dtype=self.dtype).to(self.device)) * init_l_scale
        self.L = raw_l * self.lat_mask

        self.Omega = torch.zeros((self.n, self.n), device=self.device, dtype=self.dtype)
        self.Omega_b = torch.zeros((self.n,), device=self.device, dtype=self.dtype)
        self.Omega_L = torch.zeros((self.n, self.n), device=self.device, dtype=self.dtype)

    def clone(self) -> "SORCTorchMedium":
        m = SORCTorchMedium(self.n, self.mask.clone(), self.lat_mask.clone(), self.params, self.device, self.dtype, seed=0)
        m.tau_x = self.tau_x.clone()
        m.zeta = self.zeta.clone()
        m.exc_th = self.exc_th.clone()
        m.x = self.x.clone()
        m.v = self.v.clone()
        m.e = self.e.clone()
        m.a = self.a.clone()
        m.t = self.t
        m.W = self.W.clone()
        m.W_fb = self.W_fb.clone()
        m.b = self.b.clone()
        m.b_plastic_mask = self.b_plastic_mask.clone()
        m.L = self.L.clone()
        m.Omega = self.Omega.clone()
        m.Omega_b = self.Omega_b.clone()
        m.Omega_L = self.Omega_L.clone()
        return m

    def apply_event(self, u: torch.Tensor, sites: Optional[torch.Tensor] = None) -> None:
        J = self.params.jump_bound
        jump = torch.tanh(u / J) * J
        if sites is None:
            self.x = self.x + jump
        else:
            self.x[sites] = self.x[sites] + jump

    def predict(self, x: Optional[torch.Tensor] = None, u_cont: Optional[torch.Tensor] = None) -> torch.Tensor:
        xv = self.x if x is None else x
        pred = self.W @ phi_exc(xv, self.exc_th) + self.b
        if u_cont is not None:
            pred = pred + u_cont
        return pred

    @torch.no_grad()
    def rhs_state(
        self,
        x: torch.Tensor,
        v: torch.Tensor,
        e: torch.Tensor,
        a: torch.Tensor,
        u_cont: Optional[torch.Tensor] = None,
        clamp_mask: Optional[torch.Tensor] = None,
        clamp_val: Optional[torch.Tensor] = None,
        no_lat_mask: Optional[torch.Tensor] = None,
        use_euler_lagrange_error: bool = True,
        tau_b: float = 0.08,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        p = self.params
        px = phi_exc(x, self.exc_th)
        dpx = dphi_exc(x, self.exc_th)
        sx = sigma_pos(x)

        pred = self.W @ px + self.b
        if u_cont is not None:
            pred = pred + u_cont

        recip = p.err_feedback * dpx * (self.W_fb @ e)
        lat_raw = p.gamma_l * (self.L @ sx) * (x / torch.sqrt(x * x + 1e-4))
        if no_lat_mask is not None:
            lat_raw = torch.where(no_lat_mask, torch.zeros_like(lat_raw), lat_raw)

        dx = v / self.tau_x
        dv = (-2.0 * self.zeta * v - (x - pred) + recip - lat_raw - p.gamma_a * a * x - p.leak_x * x) / self.tau_x

        if clamp_mask is not None and clamp_val is not None:
            dx = torch.where(clamp_mask, (clamp_val - x) / tau_b, dx)
            dv = torch.where(clamp_mask, -v / tau_b, dv)

        if use_euler_lagrange_error and clamp_mask is not None:
            f_ext = torch.where(clamp_mask, (x - pred), torch.zeros_like(x))
            de = (-e + f_ext + recip) / p.tau_e
        else:
            de = (-e + (x - pred)) / p.tau_e

        da = (-a + x * x) / p.tau_a
        return dx, dv, de, da

    @torch.no_grad()
    def step(
        self,
        dt: float,
        u_cont: Optional[torch.Tensor] = None,
        u_fn: Optional[Callable[[float], torch.Tensor]] = None,
        plastic_w: bool = False,
        plastic_b: bool = False,
        plastic_l: bool = False,
        plastic_omega: bool = False,
        mod: Optional[dict] = None,
        clamp_mask: Optional[torch.Tensor] = None,
        clamp_val: Optional[torch.Tensor] = None,
        no_lat_mask: Optional[torch.Tensor] = None,
        use_euler_lagrange_error: bool = True,
        plastic_w_mask: Optional[torch.Tensor] = None,
        tau_b: float = 0.08,
    ) -> None:
        u0 = u_fn(self.t) if u_fn is not None else u_cont
        dx1, dv1, de1, da1 = self.rhs_state(
            self.x, self.v, self.e, self.a, u0, clamp_mask, clamp_val, no_lat_mask, use_euler_lagrange_error, tau_b
        )
        xm = self.x + 0.5 * dt * dx1
        vm = self.v + 0.5 * dt * dv1
        em = self.e + 0.5 * dt * de1
        am = torch.clamp(self.a + 0.5 * dt * da1, min=0.0)

        u_mid = u_fn(self.t + 0.5 * dt) if u_fn is not None else u_cont
        dx2, dv2, de2, da2 = self.rhs_state(
            xm, vm, em, am, u_mid, clamp_mask, clamp_val, no_lat_mask, use_euler_lagrange_error, tau_b
        )

        self.x = self.x + dt * dx2
        self.v = self.v + dt * dv2
        self.e = self.e + dt * de2
        self.a = torch.clamp(self.a + dt * da2, min=0.0)

        if plastic_w or plastic_b or plastic_l or plastic_omega:
            p = self.params
            eta_w = p.eta_w if (mod is None or "eta_w" not in mod) else mod["eta_w"]
            eta_b = p.eta_b if (mod is None or "eta_b" not in mod) else mod["eta_b"]
            alpha_w = p.alpha_w if (mod is None or "alpha_w" not in mod) else mod["alpha_w"]
            eta_l = p.eta_l if (mod is None or "eta_l" not in mod) else mod["eta_l"]
            rho_0 = p.rho_0 if (mod is None or "rho_0" not in mod) else mod["rho_0"]
            kappa = p.kappa_omega if (mod is None or "kappa_omega" not in mod) else mod["kappa_omega"]
            gamma_unlearn = p.gamma_unlearn if (mod is None or "gamma_unlearn" not in mod) else mod["gamma_unlearn"]

            px = phi_exc(xm, self.exc_th)
            px2 = px * px
            be2 = p.beta_omega * (em * em)
            good = 1.0 / (1.0 + be2)
            bad = be2 / (1.0 + be2)
            active_w_mask = self.mask if plastic_w_mask is None else (self.mask * plastic_w_mask)

            if plastic_w:
                dw_den = 1.0 + kappa * self.Omega
                dW = ((eta_w / dw_den) * torch.outer(em, px) - (alpha_w / dw_den) * self.W) * active_w_mask
                self.W = torch.clamp(self.W + dt * dW, -p.w_bound, p.w_bound) * self.mask
                self.W_fb = torch.clamp(self.W_fb + dt * dW.T, -p.w_bound, p.w_bound) * self.mask.T

            if plastic_b:
                db_den = 1.0 + kappa * self.Omega_b
                db = ((eta_b / db_den) * em - (alpha_w / db_den) * self.b) * self.b_plastic_mask
                self.b = torch.clamp(self.b + dt * db, -p.w_bound, p.w_bound)

            if plastic_l:
                sx = sigma_pos(xm)
                dl_den = 1.0 + 0.5 * kappa * self.Omega_L
                dL = ((eta_l / dl_den) * torch.clamp(torch.outer(sx, sx) - rho_0, min=0.0) - (p.alpha_l / dl_den) * self.L) * self.lat_mask
                if no_lat_mask is not None:
                    dL = torch.where(no_lat_mask[:, None], torch.zeros_like(dL), dL)
                self.L = torch.clamp(self.L + dt * dL, 0.0, p.l_bound) * self.lat_mask
                if plastic_omega:
                    dOL = ((torch.outer(good, sx * sx) * (1.0 - self.Omega_L) - p.omega_leak * self.Omega_L) / p.tau_omega) * self.lat_mask
                    self.Omega_L = torch.clamp(self.Omega_L + dt * dOL, 0.0, 1.0) * self.lat_mask

            if plastic_omega:
                dOm = ((torch.outer(good, px2) * (1.0 - self.Omega) - gamma_unlearn * torch.outer(bad, px2) * self.Omega - p.omega_leak * self.Omega) / p.tau_omega) * active_w_mask
                self.Omega = torch.clamp(self.Omega + dt * dOm, 0.0, 1.0) * self.mask
                if plastic_b:
                    dOb = ((good * (1.0 - self.Omega_b) - gamma_unlearn * bad * self.Omega_b - p.omega_leak * self.Omega_b) / p.tau_omega) * self.b_plastic_mask
                    self.Omega_b = torch.clamp(self.Omega_b + dt * dOb, 0.0, 1.0)

        self.t += dt

    @torch.no_grad()
    def expand_neutral(self, n_add: int, new_mask_bb: torch.Tensor, bridge_ba: torch.Tensor, bridge_ab: torch.Tensor, init_in_scale: float = 0.25, seed: int = 123) -> None:
        """Exact block-triangular neutral capacity expansion:
          - Old->New (`bridge_ba`) active so new sites resonate immediately.
          - New->Old (`W[old, new] = 0`, `W_fb[old, new] = 0`, `L[old, new] = 0`) strictly ZERO ->
            bitwise 0.0 diff on original subspace before plasticity!
        """
        n_old = self.n
        n_new = n_old + int(n_add)
        gen = torch.Generator(device="cpu").manual_seed(seed)

        new_tau = geomspace_tensor(self.params.tau_x_min, self.params.tau_x_max, n_add, self.device, self.dtype)
        self.tau_x = torch.cat([self.tau_x, new_tau])
        self.zeta = torch.cat([self.zeta, torch.full((n_add,), self.params.zeta, device=self.device, dtype=self.dtype)])
        self.exc_th = torch.cat([self.exc_th, torch.full((n_add,), self.params.exc_th, device=self.device, dtype=self.dtype)])

        nm = torch.zeros((n_new, n_new), device=self.device, dtype=self.dtype)
        nm[:n_old, :n_old] = self.mask
        nm[n_old:, n_old:] = new_mask_bb.to(device=self.device, dtype=self.dtype)
        nm[n_old:, :n_old] = bridge_ba.to(device=self.device, dtype=self.dtype)
        nm[:n_old, n_old:] = bridge_ab.to(device=self.device, dtype=self.dtype)

        nl = nm.clone()
        nl.fill_diagonal_(0.0)

        nW = torch.zeros((n_new, n_new), device=self.device, dtype=self.dtype)
        nW[:n_old, :n_old] = self.W
        deg_ba = torch.clamp(nm[n_old:, :n_old].sum(dim=1, keepdim=True), min=1.0)
        nW[n_old:, :n_old] = (torch.randn((n_add, n_old), generator=gen, dtype=self.dtype).to(self.device) * init_in_scale / torch.sqrt(deg_ba)) * nm[n_old:, :n_old]
        deg_bb = torch.clamp(nm[n_old:, n_old:].sum(dim=1, keepdim=True), min=1.0)
        nW[n_old:, n_old:] = (torch.randn((n_add, n_add), generator=gen, dtype=self.dtype).to(self.device) * 0.15 / torch.sqrt(deg_bb)) * nm[n_old:, n_old:]
        # Strictly zero nW[:n_old, n_old:]!

        nW_fb = torch.zeros((n_new, n_new), device=self.device, dtype=self.dtype)
        nW_fb[:n_old, :n_old] = self.W_fb
        nW_fb[n_old:, n_old:] = nW[n_old:, n_old:].T

        nL = torch.zeros((n_new, n_new), device=self.device, dtype=self.dtype)
        nL[:n_old, :n_old] = self.L
        nL[n_old:, n_old:] = torch.abs(torch.randn((n_add, n_add), generator=gen, dtype=self.dtype).to(self.device)) * 0.03 * nl[n_old:, n_old:]

        nOm = torch.zeros((n_new, n_new), device=self.device, dtype=self.dtype)
        nOm[:n_old, :n_old] = self.Omega
        nOmL = torch.zeros((n_new, n_new), device=self.device, dtype=self.dtype)
        nOmL[:n_old, :n_old] = self.Omega_L

        self.b = torch.cat([self.b, torch.zeros(n_add, device=self.device, dtype=self.dtype)])
        self.b_plastic_mask = torch.cat([self.b_plastic_mask, torch.ones(n_add, device=self.device, dtype=self.dtype)])
        self.Omega_b = torch.cat([self.Omega_b, torch.zeros(n_add, device=self.device, dtype=self.dtype)])

        self.x = torch.cat([self.x, torch.zeros(n_add, device=self.device, dtype=self.dtype)])
        self.v = torch.cat([self.v, torch.zeros(n_add, device=self.device, dtype=self.dtype)])
        self.e = torch.cat([self.e, torch.zeros(n_add, device=self.device, dtype=self.dtype)])
        self.a = torch.cat([self.a, torch.zeros(n_add, device=self.device, dtype=self.dtype)])

        self.mask = nm
        self.lat_mask = nl
        self.W = nW
        self.W_fb = nW_fb
        self.L = nL
        self.Omega = nOm
        self.Omega_L = nOmL
        self.n = n_new
