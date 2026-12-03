"""SORC v5: Self-Organizing Resonant Continuum (with Smooth Excitable Threshold).

Built strictly from the owner's two foundational requirements:
  1. Near-Time Continuity (NTC):
     - Local Lipschitz 2nd-order damped resonant ODE between events:
         tau_i * dx_i/dt = v_i
         tau_i * dv_i/dt = -2*zeta_i*v_i - (x_i - pred_i) + recip_i - lat_i - gamma_a*a_i*x_i - leak_x*x_i
     - Unified Euler-Lagrange local force residual:
         tau_e * de_i/dt = -e_i + f_ext_i + recip_i
     - Smooth C^infty excitable threshold activation (strictly 0 at x=0 -> preserves 0.0 neutral expansion):
         phi_exc(x, th) = tanh(x) * (x^2 / (x^2 + th^2))^2
       Off-resonance subthreshold modes (|x| << th) emit O(|x|^5) ≈ 0 without hand-crafted k-WTA!
     - Exact time-rescaling invariance (t -> c*t, tau -> c*tau, rates -> rates/c).
     - Finite event jumps x(t+) = x(t-) + G(x(t-), u), ||G||_inf <= jump_bound.

  2. Unconditional Generalization (UG) primitives:
     - Zero task IDs, zero task heads, zero hard freezing, zero hand-crafted k-WTA/ART/merge.
     - Strict local neighborhoods -> parallelizable & exact neutral capacity expansion
       (block-triangular insertion => 0.0 bitwise diff on old subspace).
     - Activity-gated continuous metaplasticity on BOTH W and L (Omega, Omega_L):
         * Active & low error -> consolidates;
         * Quiet synapse -> stays preserved;
         * Active & high error -> melts (enables soft rewriting of contradicted knowledge).
     - Continuous modulation interface `mod` for Symbiotic Regulator (Strict A).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple
import numpy as np


@dataclass
class SORCParams:
    """Continuous-time physical parameters (in physical time units)."""

    tau_x_min: float = 0.22
    tau_x_max: float = 2.80
    zeta: float = 0.10             # sharp underdamped physical resonance
    exc_th: float = 0.0            # smooth excitable threshold (0 => pure tanh)
    tau_e: float = 0.06
    tau_a: float = 6.0
    tau_omega: float = 3.5

    # Local dynamics & lateral competition
    gamma_a: float = 0.14
    gamma_l: float = 0.20
    leak_x: float = 0.04
    err_feedback: float = 0.55
    jump_bound: float = 2.0

    # Local plasticity rates (per unit physical time)
    eta_w: float = 0.55
    alpha_w: float = 0.0002
    eta_l: float = 0.15
    alpha_l: float = 0.004
    rho_0: float = 0.08

    # Activity-gated metaplasticity
    beta_omega: float = 50.0
    kappa_omega: float = 200.0
    gamma_unlearn: float = 5.0
    omega_leak: float = 0.001
    w_bound: float = 3.0
    l_bound: float = 3.0


def phi(x: np.ndarray, th: Optional[np.ndarray] = None) -> np.ndarray:
    """Smooth bounded excitable activation; strictly 0 at x=0."""
    t = np.tanh(x)
    if th is None:
        return t
    th2 = th * th
    # Vectorized: where th == 0, gate is identically 1.0
    x2 = x * x
    g = np.where(th2 > 0.0, x2 / (x2 + th2 + 1e-12), 1.0)
    return t * (g * g)


def dphi(x: np.ndarray, th: Optional[np.ndarray] = None) -> np.ndarray:
    """Analytic derivative of phi(x, th)."""
    t = np.tanh(x)
    dt = 1.0 - t * t
    if th is None:
        return dt
    th2 = th * th
    x2 = x * x
    denom = x2 + th2 + 1e-12
    g = np.where(th2 > 0.0, x2 / denom, 1.0)
    dg = np.where(th2 > 0.0, 2.0 * x * th2 / (denom * denom), 0.0)
    return dt * (g * g) + t * (2.0 * g * dg)


def sigma_pos(x: np.ndarray) -> np.ndarray:
    """Smooth non-negative activity magnitude for lateral competition."""
    return np.sqrt(x * x + 1e-4) - 1e-2


def interleaved_taus(n: int, tau_min: float, tau_max: float, n_bands: int = 8) -> np.ndarray:
    bands = np.geomspace(tau_min, tau_max, n_bands)
    idx = np.arange(n)
    base = bands[idx % n_bands]
    fine = np.exp(0.05 * np.sin(1.61803398875 * idx))
    return np.clip(base * fine, tau_min, tau_max).astype(np.float64)


class SORCMedium:
    """Local continuous-time resonant predictive-competitive-metaplastic field."""

    def __init__(
        self,
        n_nodes: int,
        radius: int = 5,
        params: Optional[SORCParams] = None,
        seed: int = 0,
        init_w_scale: float = 0.16,
        init_l_scale: float = 0.03,
        topology: str = "ring",
    ) -> None:
        self.n = int(n_nodes)
        self.radius = int(radius)
        self.params = params if params is not None else SORCParams()
        self.rng = np.random.default_rng(seed)

        self.tau_x = interleaved_taus(self.n, self.params.tau_x_min, self.params.tau_x_max)
        self.zeta = np.full(self.n, self.params.zeta, dtype=np.float64)
        self.exc_th = np.full(self.n, self.params.exc_th, dtype=np.float64)

        self.mask = self._build_local_mask(self.n, self.radius, topology)
        self.lat_mask = self.mask.copy()
        np.fill_diagonal(self.lat_mask, 0.0)

        self.x = np.zeros(self.n, dtype=np.float64)
        self.v = np.zeros(self.n, dtype=np.float64)
        self.e = np.zeros(self.n, dtype=np.float64)
        self.a = np.zeros(self.n, dtype=np.float64)
        self.t = 0.0

        deg = np.maximum(self.mask.sum(axis=1, keepdims=True), 1.0)
        raw_w = self.rng.normal(0.0, init_w_scale, size=(self.n, self.n)) / np.sqrt(deg)
        self.W = (raw_w * self.mask).astype(np.float64)
        self.W_fb = self.W.T.copy()
        self.L = (np.abs(self.rng.normal(0.0, init_l_scale, size=(self.n, self.n))) * self.lat_mask).astype(np.float64)
        self.Omega = np.zeros((self.n, self.n), dtype=np.float64)
        self.Omega_L = np.zeros((self.n, self.n), dtype=np.float64)

    @staticmethod
    def _build_local_mask(n: int, radius: int, topology: str) -> np.ndarray:
        mask = np.zeros((n, n), dtype=np.float64)
        if topology == "ring":
            for i in range(n):
                for d in range(-radius, radius + 1):
                    if d != 0:
                        mask[i, (i + d) % n] = 1.0
        elif topology == "chain":
            for i in range(n):
                for d in range(-radius, radius + 1):
                    j = i + d
                    if d != 0 and 0 <= j < n:
                        mask[i, j] = 1.0
        else:
            raise ValueError(f"Unknown topology: {topology}")
        return mask

    def clone(self) -> "SORCMedium":
        m = SORCMedium(self.n, self.radius, self.params, seed=0)
        m.tau_x = self.tau_x.copy()
        m.zeta = self.zeta.copy()
        m.exc_th = self.exc_th.copy()
        m.mask = self.mask.copy()
        m.lat_mask = self.lat_mask.copy()
        m.x = self.x.copy()
        m.v = self.v.copy()
        m.e = self.e.copy()
        m.a = self.a.copy()
        m.t = self.t
        m.W = self.W.copy()
        m.W_fb = self.W_fb.copy()
        m.L = self.L.copy()
        m.Omega = self.Omega.copy()
        m.Omega_L = self.Omega_L.copy()
        return m

    def apply_event(self, u: np.ndarray, sites: Optional[np.ndarray] = None) -> None:
        """Finite event jump: ||G(x, u)||_inf <= jump_bound."""
        J = self.params.jump_bound
        jump = np.tanh(u / J) * J
        if sites is None:
            self.x = self.x + jump
        else:
            self.x[sites] = self.x[sites] + jump

    def predict(self, x: Optional[np.ndarray] = None, u_cont: Optional[np.ndarray] = None) -> np.ndarray:
        xv = self.x if x is None else x
        pred = self.W @ phi(xv, self.exc_th)
        if u_cont is not None:
            pred = pred + u_cont
        return pred

    def rhs_state(
        self,
        x: np.ndarray,
        v: np.ndarray,
        e: np.ndarray,
        a: np.ndarray,
        u_cont: Optional[np.ndarray] = None,
        clamp_mask: Optional[np.ndarray] = None,
        clamp_val: Optional[np.ndarray] = None,
        no_lat_mask: Optional[np.ndarray] = None,
        use_euler_lagrange_error: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p = self.params
        px = phi(x, self.exc_th)
        dpx = dphi(x, self.exc_th)
        sx = sigma_pos(x)

        pred = self.W @ px
        if u_cont is not None:
            pred = pred + u_cont

        recip = p.err_feedback * dpx * (self.W_fb @ e)
        lat_raw = p.gamma_l * (self.L @ sx) * (x / np.sqrt(x * x + 1e-4))
        if no_lat_mask is not None:
            lat_raw = np.where(no_lat_mask, 0.0, lat_raw)

        dx = v / self.tau_x
        dv = (-2.0 * self.zeta * v - (x - pred) + recip - lat_raw - p.gamma_a * a * x - p.leak_x * x) / self.tau_x

        if clamp_mask is not None and clamp_val is not None:
            tau_b = 0.10
            dx = np.where(clamp_mask, (clamp_val - x) / tau_b, dx)
            dv = np.where(clamp_mask, -v / tau_b, dv)

        if use_euler_lagrange_error and clamp_mask is not None:
            f_ext = np.where(clamp_mask, (x - pred), 0.0)
            de = (-e + f_ext + recip) / p.tau_e
        else:
            de = (-e + (x - pred)) / p.tau_e

        da = (-a + x * x) / p.tau_a
        return dx, dv, de, da

    def rhs_plasticity(
        self,
        x: np.ndarray,
        e: np.ndarray,
        plastic_w: bool = True,
        plastic_l: bool = True,
        plastic_omega: bool = True,
        mod: Optional[dict] = None,
        no_lat_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p = self.params
        eta_w = p.eta_w if (mod is None or "eta_w" not in mod) else mod["eta_w"]
        alpha_w = p.alpha_w if (mod is None or "alpha_w" not in mod) else mod["alpha_w"]
        eta_l = p.eta_l if (mod is None or "eta_l" not in mod) else mod["eta_l"]
        rho_0 = p.rho_0 if (mod is None or "rho_0" not in mod) else mod["rho_0"]
        kappa = p.kappa_omega if (mod is None or "kappa_omega" not in mod) else mod["kappa_omega"]
        gamma_unlearn = p.gamma_unlearn if (mod is None or "gamma_unlearn" not in mod) else mod["gamma_unlearn"]

        px = phi(x, self.exc_th)
        px2 = px * px
        be2 = p.beta_omega * (e * e)
        good = 1.0 / (1.0 + be2)
        bad = be2 / (1.0 + be2)

        if plastic_w:
            denom_w = 1.0 + kappa * self.Omega
            eff_eta = eta_w / denom_w
            dW = (eff_eta * np.outer(e, px) - (alpha_w / denom_w) * self.W) * self.mask
            dW_fb = dW.T
        else:
            dW = np.zeros_like(self.W)
            dW_fb = np.zeros_like(self.W_fb)

        if plastic_l:
            sx = sigma_pos(x)
            denom_l = 1.0 + 0.5 * kappa * self.Omega_L
            eff_eta_l = eta_l / denom_l
            coact = np.outer(sx, sx) - rho_0
            dL = (eff_eta_l * np.maximum(coact, 0.0) - (p.alpha_l / denom_l) * self.L) * self.lat_mask
            if no_lat_mask is not None:
                dL = np.where(no_lat_mask[:, None], 0.0, dL)
            if plastic_omega:
                dOmega_L = (
                    (np.outer(good, sx * sx) * (1.0 - self.Omega_L) - p.omega_leak * self.Omega_L)
                    / p.tau_omega
                ) * self.lat_mask
            else:
                dOmega_L = np.zeros_like(self.Omega_L)
        else:
            dL = np.zeros_like(self.L)
            dOmega_L = np.zeros_like(self.Omega_L)

        if plastic_omega:
            consolidate = np.outer(good, px2) * (1.0 - self.Omega)
            melt = gamma_unlearn * np.outer(bad, px2) * self.Omega
            dOmega = ((consolidate - melt - p.omega_leak * self.Omega) / p.tau_omega) * self.mask
        else:
            dOmega = np.zeros_like(self.Omega)

        return dW, dW_fb, dL, dOmega, dOmega_L

    def step(
        self,
        dt: float,
        u_cont: Optional[np.ndarray] = None,
        u_fn: Optional[Callable[[float], np.ndarray]] = None,
        plastic_w: bool = False,
        plastic_l: bool = False,
        plastic_omega: bool = False,
        mod: Optional[dict] = None,
        clamp_mask: Optional[np.ndarray] = None,
        clamp_val: Optional[np.ndarray] = None,
        no_lat_mask: Optional[np.ndarray] = None,
        use_euler_lagrange_error: bool = True,
    ) -> None:
        u0 = u_fn(self.t) if u_fn is not None else u_cont
        dx1, dv1, de1, da1 = self.rhs_state(
            self.x, self.v, self.e, self.a, u0, clamp_mask, clamp_val, no_lat_mask, use_euler_lagrange_error
        )

        x_mid = self.x + 0.5 * dt * dx1
        v_mid = self.v + 0.5 * dt * dv1
        e_mid = self.e + 0.5 * dt * de1
        a_mid = np.maximum(self.a + 0.5 * dt * da1, 0.0)

        u_mid = u_fn(self.t + 0.5 * dt) if u_fn is not None else u_cont
        dx2, dv2, de2, da2 = self.rhs_state(
            x_mid, v_mid, e_mid, a_mid, u_mid, clamp_mask, clamp_val, no_lat_mask, use_euler_lagrange_error
        )

        self.x = self.x + dt * dx2
        self.v = self.v + dt * dv2
        self.e = self.e + dt * de2
        self.a = np.maximum(self.a + dt * da2, 0.0)

        if plastic_w or plastic_l or plastic_omega:
            dW, dW_fb, dL, dOmega, dOmega_L = self.rhs_plasticity(
                x_mid,
                e_mid,
                plastic_w=plastic_w,
                plastic_l=plastic_l,
                plastic_omega=plastic_omega,
                mod=mod,
                no_lat_mask=no_lat_mask,
            )
            if plastic_w:
                self.W = np.clip(self.W + dt * dW, -self.params.w_bound, self.params.w_bound) * self.mask
                self.W_fb = np.clip(self.W_fb + dt * dW_fb, -self.params.w_bound, self.params.w_bound) * self.mask.T
            if plastic_l:
                self.L = np.clip(self.L + dt * dL, 0.0, self.params.l_bound) * self.lat_mask
            if plastic_omega:
                self.Omega = np.clip(self.Omega + dt * dOmega, 0.0, 1.0) * self.mask
                self.Omega_L = np.clip(self.Omega_L + dt * dOmega_L, 0.0, 1.0) * self.lat_mask

        self.t += dt

    def expand_neutral(
        self,
        n_add: int,
        cross_radius: Optional[int] = None,
        init_in_scale: float = 0.25,
        seed: int = 123,
    ) -> None:
        """Exact neutral capacity expansion via block-triangular insertion (0.0 old-subspace diff)."""
        n_old = self.n
        n_new = n_old + int(n_add)
        r = self.radius if cross_radius is None else int(cross_radius)
        rng = np.random.default_rng(seed)

        new_tau = interleaved_taus(int(n_add), self.params.tau_x_min, self.params.tau_x_max)
        self.tau_x = np.concatenate([self.tau_x, new_tau])
        self.zeta = np.concatenate([self.zeta, np.full(int(n_add), self.params.zeta, dtype=np.float64)])
        self.exc_th = np.concatenate([self.exc_th, np.full(int(n_add), self.params.exc_th, dtype=np.float64)])

        new_mask = np.zeros((n_new, n_new), dtype=np.float64)
        new_mask[:n_old, :n_old] = self.mask
        for i in range(n_add):
            for d in range(-r, r + 1):
                if d != 0:
                    new_mask[n_old + i, n_old + ((i + d) % n_add)] = 1.0
        for i in range(n_add):
            anchor = int(round(i * n_old / max(n_add, 1))) % n_old
            for d in range(-2, 3):
                j = (anchor + d) % n_old
                new_mask[n_old + i, j] = 1.0
                new_mask[j, n_old + i] = 1.0

        new_lat = new_mask.copy()
        np.fill_diagonal(new_lat, 0.0)

        new_W = np.zeros((n_new, n_new), dtype=np.float64)
        new_W[:n_old, :n_old] = self.W
        deg_ba = np.maximum(new_mask[n_old:, :n_old].sum(axis=1, keepdims=True), 1.0)
        new_W[n_old:, :n_old] = (
            rng.normal(0.0, init_in_scale, size=(n_add, n_old)) / np.sqrt(deg_ba)
        ) * new_mask[n_old:, :n_old]
        deg_bb = np.maximum(new_mask[n_old:, n_old:].sum(axis=1, keepdims=True), 1.0)
        new_W[n_old:, n_old:] = (
            rng.normal(0.0, 0.15, size=(n_add, n_add)) / np.sqrt(deg_bb)
        ) * new_mask[n_old:, n_old:]

        new_W_fb = np.zeros((n_new, n_new), dtype=np.float64)
        new_W_fb[:n_old, :n_old] = self.W_fb
        new_W_fb[n_old:, n_old:] = new_W[n_old:, n_old:].T

        new_L = np.zeros((n_new, n_new), dtype=np.float64)
        new_L[:n_old, :n_old] = self.L
        new_L[n_old:, n_old:] = (
            np.abs(rng.normal(0.0, 0.03, size=(n_add, n_add))) * new_lat[n_old:, n_old:]
        )

        new_Omega = np.zeros((n_new, n_new), dtype=np.float64)
        new_Omega[:n_old, :n_old] = self.Omega
        new_Omega_L = np.zeros((n_new, n_new), dtype=np.float64)
        new_Omega_L[:n_old, :n_old] = self.Omega_L

        self.x = np.concatenate([self.x, np.zeros(n_add, dtype=np.float64)])
        self.v = np.concatenate([self.v, np.zeros(n_add, dtype=np.float64)])
        self.e = np.concatenate([self.e, np.zeros(n_add, dtype=np.float64)])
        self.a = np.concatenate([self.a, np.zeros(n_add, dtype=np.float64)])

        self.mask = new_mask
        self.lat_mask = new_lat
        self.W = new_W
        self.W_fb = new_W_fb
        self.L = new_L
        self.Omega = new_Omega
        self.Omega_L = new_Omega_L
        self.n = n_new

    def project(self, n_keep: int) -> "SORCMedium":
        k = int(n_keep)
        sub = SORCMedium(k, self.radius, self.params, seed=0)
        sub.tau_x = self.tau_x[:k].copy()
        sub.zeta = self.zeta[:k].copy()
        sub.exc_th = self.exc_th[:k].copy()
        sub.mask = self.mask[:k, :k].copy()
        sub.lat_mask = self.lat_mask[:k, :k].copy()
        sub.x = self.x[:k].copy()
        sub.v = self.v[:k].copy()
        sub.e = self.e[:k].copy()
        sub.a = self.a[:k].copy()
        sub.t = self.t
        sub.W = self.W[:k, :k].copy()
        sub.W_fb = self.W_fb[:k, :k].copy()
        sub.L = self.L[:k, :k].copy()
        sub.Omega = self.Omega[:k, :k].copy()
        sub.Omega_L = self.Omega_L[:k, :k].copy()
        return sub
