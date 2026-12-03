"""Site-local metaplastic precision tensor P_i(t) with Strict-A inverse-variance weighting."""

from __future__ import annotations

import math
import torch


class SiteLocalPrecision:
    """Maintains a strictly site-local inverse-covariance (precision) tensor `P` over a
    block's local fan-in features `f`, plus the block's self-supervised residual variance `R_aleat`.

    Unifies:
      - Online second-order local optimization (converges in 1 pass on autocorrelated streams);
      - Exact local nullspace protection against catastrophic forgetting;
      - Scale-free epistemic leverage `d(f) = (f^T P f) / R` for Strict-A Bayesian competition
        and autonomous block birth;
      - Optional directional contradiction melting along high-error stiff directions (no hard freezing).
    """

    def __init__(
        self,
        feat_dim: int,
        p0: float = 30.0,
        r_floor: float = 2e-5,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float64,
    ) -> None:
        self.feat_dim = int(feat_dim)
        self.p0 = float(p0)
        self.r_floor = float(r_floor)
        self.device = device
        self.dtype = dtype

        self.P = torch.eye(self.feat_dim, device=device, dtype=dtype) * self.p0
        self.R_aleat = 0.05
        self.ema_d = 1e3
        self.ema_d_own = 1.0
        self.mature = False
        self.age_steps = 0
        self.usage_ema = 1.0  # long-run average responsibility for Strict-A pruning economy

    def clone(self) -> "SiteLocalPrecision":
        c = SiteLocalPrecision(self.feat_dim, self.p0, self.r_floor, self.device, self.dtype)
        c.P.copy_(self.P)
        c.R_aleat = self.R_aleat
        c.ema_d = self.ema_d
        c.ema_d_own = self.ema_d_own
        c.mature = self.mature
        c.age_steps = self.age_steps
        c.usage_ema = self.usage_ema
        return c

    @torch.no_grad()
    def effective_R(self) -> float:
        return max(self.R_aleat, self.r_floor)

    @torch.no_grad()
    def epistemic_leverage(self, feat: torch.Tensor) -> float:
        """Dimensionless scale-free Mahalanobis leverage d(f) = (f^T P f) / R."""
        Pf = self.P @ feat
        val = float(torch.dot(feat, Pf).item())
        return max(val / self.effective_R(), 0.0)

    @torch.no_grad()
    def update_kalman(
        self,
        W_out: torch.Tensor,
        feat: torch.Tensor,
        err: torch.Tensor,
        weight: float = 1.0,
        maturation_d_thresh: float = 1.0,
        soft_melt: bool = False,
        lr_scale: float = 1.0,
    ) -> float:
        """Strictly local precision-weighted Kalman update of `W_out` and `P`.

        Returns the current dimensionless epistemic leverage `d_k`.
        """
        e2 = float(torch.mean(err * err).item())
        w_eff = float(weight)
        f_eff = feat if w_eff == 1.0 else (w_eff * feat)

        self.R_aleat = (1.0 - 0.04 * w_eff) * self.R_aleat + (0.04 * w_eff) * e2
        Rk = self.effective_R()

        if soft_melt and e2 > max(5.0 * Rk, 0.05):
            fn2 = float(torch.dot(f_eff, f_eff).item()) + 1e-8
            fPf = float(torch.dot(f_eff, self.P @ f_eff).item())
            if (fPf / fn2) < 0.25 * Rk:
                melt = (0.35 * min(e2, 4.0) / (fn2 * fn2)) * Rk
                self.P.add_(melt * torch.outer(f_eff, f_eff))

        Pf = self.P @ f_eff
        fPf = float(torch.dot(f_eff, Pf).item())
        dk = max(fPf / Rk, 0.0)
        denom = Rk + fPf
        k_vec = Pf / denom

        W_out.add_(lr_scale * torch.outer(err, k_vec))
        self.P.sub_(torch.outer(k_vec, Pf))
        self.P = 0.5 * (self.P + self.P.T)

        self.age_steps += 1
        if not self.mature:
            self.ema_d = 0.99 * self.ema_d + 0.01 * min(dk, 1e3)
            if self.ema_d < maturation_d_thresh:
                self.mature = True
                self.ema_d_own = max(self.ema_d, 0.015)
        else:
            self.ema_d_own = (1.0 - 0.005 * w_eff) * self.ema_d_own + (0.005 * w_eff) * min(dk, 5.0)
        return dk


class UnifiedPrecisionKalman:
    """Single Unified Site-Local Precision-Kalman Learning Law for ALL SORC Modalities.

    Eliminates autograd `.backward()` and `torch.optim` (Adam/AdamW) across the entire
    continuum tissue by expressing 1D online chaos, 2D Maxwell multipole fields, and
    real byte/code/narration streams through ONE identical mathematical object:

        Information tensor:   J = prior * I + sum (1 / R_t) * f_t f_t^T
        Precision tensor:     P = J^{-1}
        Natural Kalman step:  Delta W = eta * (E^T @ F) @ P

    Modes (all strictly `@torch.no_grad()`, ZERO autograd, ZERO Adam!):
      1. `accumulate_info(F, Y, weight)` + `solve_weights(W)` — exact single-pass
         information-form Kalman filter (for 2D Maxwell multipole fields & linear heads).
      2. `refresh_precision()` — invert accumulated `J` into `P = J^{-1}` in float64.
      3. `step_inertial(W, E, F, lr, momentum, weight_decay, max_norm)` — 2nd-order
         damped inertial Precision-Kalman natural update (for multi-layer non-Gaussian
         cross-entropy byte/code/narration readouts).
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        prior_lambda: float = 50.0,
        device: torch.device = torch.device("cpu"),
        info_dtype: torch.dtype = torch.float64,
    ) -> None:
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.prior_lambda = float(prior_lambda)
        self.device = device
        self.info_dtype = info_dtype

        self.J = torch.eye(self.in_dim, device=device, dtype=info_dtype) * self.prior_lambda
        self.B = torch.zeros((self.out_dim, self.in_dim), device=device, dtype=info_dtype)
        self.Q = 0.0        # exact sum of weighted ||y_t||^2 (enables zero-data exact SSR & BIC coalescence!)
        self.N_eff = 0.0    # exact sum of sample weights
        self.P = torch.eye(self.in_dim, device=device, dtype=torch.float32) / max(self.prior_lambda, 1e-6)
        self.V_mom = torch.zeros((self.out_dim, self.in_dim), device=device, dtype=torch.float32)

    @torch.no_grad()
    def reset_info(self, prior_lambda: float | None = None) -> None:
        lam = self.prior_lambda if prior_lambda is None else float(prior_lambda)
        self.prior_lambda = lam
        self.J.zero_()
        self.J.diagonal().fill_(lam)
        self.B.zero_()
        self.Q = 0.0
        self.N_eff = 0.0

    @torch.no_grad()
    def accumulate_info(
        self,
        F_batch: torch.Tensor,
        Y_batch: torch.Tensor | None = None,
        sample_weights: torch.Tensor | None = None,
        alpha: float = 1.0,
    ) -> None:
        """Accumulate local Fisher/information `J += alpha * F^T diag(w) F`, `B += alpha * Y^T diag(w) F`,
        and exact target energy `Q += alpha * sum w_i ||y_i||^2` (for zero-data Bayesian coalescence!)."""
        Fd = F_batch.to(device=self.device, dtype=self.info_dtype)
        if sample_weights is None:
            Fw = Fd
            w_sum = float(len(Fd))
        else:
            wd = sample_weights.to(device=self.device, dtype=self.info_dtype).view(-1, 1)
            Fw = Fd * wd
            w_sum = float(wd.sum().item())
        self.J.addmm_(Fw.T, Fd, alpha=alpha)
        self.N_eff += alpha * w_sum
        if Y_batch is not None:
            Yd = Y_batch.to(device=self.device, dtype=self.info_dtype)
            self.B.addmm_(Yd.T, Fw, alpha=alpha)
            if sample_weights is None:
                self.Q += alpha * float((Yd * Yd).sum().item())
            else:
                self.Q += alpha * float(((Yd * Yd) * wd).sum().item())

    @torch.no_grad()
    def exact_data_J(self) -> torch.Tensor:
        """Return pure data information matrix `J_data = J - prior_lambda * I`."""
        J_d = self.J.double().clone()
        J_d.diagonal().sub_(self.prior_lambda)
        return J_d

    @torch.no_grad()
    def effective_df(self) -> float:
        """Exact Bayesian effective degrees of freedom `df_eff = tr(J_data @ (J_data + lam I)^{-1})`."""
        J_tot = self.J.double()
        J_d = self.exact_data_J()
        P64 = torch.linalg.inv(J_tot)
        return float((J_d * P64.T).sum().item())

    @torch.no_grad()
    def exact_ssr_and_weights(self) -> tuple[float, torch.Tensor]:
        """Compute exact historical sum-of-squared-residuals `SSR` and optimal `W` with ZERO stored raw data!"""
        J_tot = self.J.double()
        J_d = self.exact_data_J()
        B64 = self.B.double()
        W64 = torch.linalg.solve(J_tot, B64.T).T  # (out_dim, in_dim)
        # SSR = Q - 2 tr(W B^T) + tr(W J_data W^T)
        t1 = float((W64 * B64).sum().item())
        t2 = float(((W64 @ J_d) * W64).sum().item())
        ssr = max(self.Q - 2.0 * t1 + t2, 0.0)
        return ssr, W64

    @staticmethod
    @torch.no_grad()
    def evaluate_bayesian_coalescence(
        a: "UnifiedPrecisionKalman",
        b: "UnifiedPrecisionKalman",
        r_floor: float = 1e-6,
    ) -> dict:
        """Exact Zero-Data Strict-A Bayesian Coalescence (BIC / Occam's Razor) test between two blocks!

        Determines strictly from internal sufficient statistics `(J, B, Q, N_eff)` whether blocks `a`
        and `b` are fragments of ONE underlying law (SHOULD COALESCE) or genuinely distinct laws
        (MUST REMAIN SEPARATE), without storing or replaying ANY raw historical data!
        """
        assert a.in_dim == b.in_dim and a.out_dim == b.out_dim
        lam = 0.5 * (a.prior_lambda + b.prior_lambda)
        D_out = a.out_dim
        N_ab = max(a.N_eff + b.N_eff, 1.0)

        ssr_a, _ = a.exact_ssr_and_weights()
        ssr_b, _ = b.exact_ssr_and_weights()
        df_a = a.effective_df()
        df_b = b.effective_df()

        # Construct candidate merged Precision-Kalman sufficient statistics (ZERO raw data!)
        merged = UnifiedPrecisionKalman(a.in_dim, a.out_dim, prior_lambda=lam, device=a.device, info_dtype=torch.float64)
        J_data_ab = a.exact_data_J() + b.exact_data_J()
        merged.J.copy_(J_data_ab)
        merged.J.diagonal().add_(lam)
        merged.B.copy_(a.B.double() + b.B.double())
        merged.Q = a.Q + b.Q
        merged.N_eff = N_ab

        ssr_ab, W_ab = merged.exact_ssr_and_weights()
        df_ab = merged.effective_df()

        # Exact Gaussian BIC comparison (with variance floor `r_floor` for numerical stability)
        sig2_sep = max((ssr_a + ssr_b) / (N_ab * D_out), r_floor)
        sig2_mrg = max(ssr_ab / (N_ab * D_out), r_floor)

        # Excess NLL incurred by forcing one unified law instead of two separate blocks:
        delta_nll = 0.5 * N_ab * D_out * math.log(max(sig2_mrg / sig2_sep, 1.0))
        # Bayesian Occam complexity saving from eliminating redundant degrees of freedom:
        saved_df = max(df_a + df_b - df_ab, 0.0)
        delta_occam = 0.5 * D_out * saved_df * math.log(max(N_ab, 2.0))
        # Net BIC improvement (> 0 means merging STRICTLY improves Bayesian evidence!)
        bic_gain = delta_occam - delta_nll

        return {
            "should_coalesce": bool(bic_gain > 0.0),
            "bic_gain": float(bic_gain),
            "delta_nll": float(delta_nll),
            "delta_occam": float(delta_occam),
            "mse_separate": float((ssr_a + ssr_b) / (N_ab * D_out)),
            "mse_merged": float(ssr_ab / (N_ab * D_out)),
            "df_separate": float(df_a + df_b),
            "df_merged": float(df_ab),
            "merged_pk": merged,
            "merged_W": W_ab.float(),
        }

    @torch.no_grad()
    def spectral_self_compress(self, energy_keep: float = 0.9999) -> dict:
        """Precision-weighted spectral rank self-compression of optimal `W = B J^{-1}`.

        Computes the exact information-weighted SVD of `W @ J_data^{1/2}` so truncating to rank `r`
        minimizes exact historical prediction error increase! Returns compact low-rank factors `(U_r, V_r)`.
        """
        ssr_full, W64 = self.exact_ssr_and_weights()
        # Precision-weighted operator: M = W @ L where J_data = L L^T (or eigendecomposition)
        J_d = self.exact_data_J()
        evals, evecs = torch.linalg.eigh(J_d)
        evals = evals.clamp_min(0.0)
        sqrt_J = (evecs * torch.sqrt(evals)[None, :]) @ evecs.T
        inv_sqrt_J = (evecs * torch.where(evals > 1e-10, 1.0 / torch.sqrt(evals.clamp_min(1e-10)), torch.zeros_like(evals))[None, :]) @ evecs.T

        M = W64 @ sqrt_J  # (D_out, D_in) — singular values measure EXACT prediction energy!
        U, S, Vh = torch.linalg.svd(M, full_matrices=False)
        s2 = S * S
        tot = float(s2.sum().item()) + 1e-15
        cum = torch.cumsum(s2, dim=0) / tot
        r = int(torch.searchsorted(cum, torch.tensor(energy_keep, device=S.device, dtype=S.dtype)).item()) + 1
        r = min(max(r, 1), len(S))

        W_comp = (U[:, :r] * S[:r][None, :]) @ (Vh[:r, :] @ inv_sqrt_J)
        full_params = self.out_dim * self.in_dim
        comp_params = r * (self.out_dim + self.in_dim)
        return {
            "full_rank": len(S),
            "effective_rank": r,
            "full_params": full_params,
            "compressed_params": min(comp_params, full_params),
            "compression_ratio": float(full_params / max(min(comp_params, full_params), 1)),
            "W_compressed": W_comp.float(),
            "singular_values_top10": [round(float(x), 4) for x in S[:10].cpu()],
        }

    @torch.no_grad()
    def refresh_precision(self) -> torch.Tensor:
        """Compute exact precision tensor `P = J^{-1}` in float64 (returned as float32 for fast GPU matmul)."""
        P64 = torch.linalg.inv(self.J.double())
        self.P = P64.float()
        return self.P

    @torch.no_grad()
    def solve_closed_form(self) -> torch.Tensor:
        """Exact single-pass information-form Kalman solution `W = B @ J^{-1}` (float32)."""
        W64 = torch.linalg.solve(self.J.double(), self.B.double().T).T
        self.P = torch.linalg.inv(self.J.double()).float()
        return W64.float()

    @torch.no_grad()
    def step_inertial(
        self,
        W: torch.Tensor,
        E_batch: torch.Tensor,
        F_batch: torch.Tensor,
        lr: float = 1.0,
        momentum: float = 0.75,
        weight_decay: float = 5e-5,
        max_norm: float = 3.0,
    ) -> None:
        """Pure @torch.no_grad() 2nd-order damped inertial Precision-Kalman update (ZERO Adam, ZERO autograd!)."""
        G = E_batch.T @ F_batch
        dW = G @ self.P
        self.V_mom.mul_(momentum).add_(dW, alpha=lr)
        vn = self.V_mom.norm()
        if vn > max_norm:
            self.V_mom.mul_(max_norm / vn)
        W.add_(self.V_mom)
        if weight_decay > 0.0:
            W.mul_(1.0 - weight_decay)
