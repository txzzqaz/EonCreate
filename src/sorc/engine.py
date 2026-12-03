"""SORCEngine: Unified GPU/CPU Self-Organizing Resonant Continuum Engine.

Combines:
  - Continuous-time 2nd-order local resonant blocks (`ResonantFieldBlock`, optional Nagumo latches)
  - Site-local metaplastic precision tensors (`SiteLocalPrecision`)
  - Strict-A Student-t Bayesian competition + autonomous neutral birth + spike-block pruning economy
    (`StrictALifecycleRegulator`)
  - Optional sealed Strict-A homeostatic regulator (`StrictAHomeostaticRegulator`)
  - Exact 0.0 bitwise neutral capacity expansion & coarse-graining projection (`project_blocks`)
  - Single unified physical boundary: ZERO task IDs, ZERO domain heads, ZERO hard weight freezing!
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import torch

from .config import SORCEngineConfig
from .fields import ResonantFieldBlock
from .precision import SiteLocalPrecision
from .regulator import StrictAHomeostaticRegulator, StrictALifecycleRegulator


def resolve_device(device_spec: str) -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


def resolve_dtype(dtype_spec: str) -> torch.dtype:
    if dtype_spec == "float64":
        return torch.float64
    if dtype_spec == "float32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype_spec}")


class SORCEngine:
    """Unified continuous-time SORC engine supporting online multi-domain learning,
    exact neutral expansion, autonomous Strict-A block birth, and economic pruning."""

    def __init__(self, cfg: Optional[SORCEngineConfig] = None) -> None:
        self.cfg = cfg if cfg is not None else SORCEngineConfig()
        self.device = resolve_device(self.cfg.device)
        self.dtype = resolve_dtype(self.cfg.dtype)
        self.boundary_dim = int(self.cfg.boundary_dim)
        self.global_step = 0
        self.t = 0.0

        self.blocks: List[ResonantFieldBlock] = []
        self.precisions: List[SiteLocalPrecision] = []
        self.homeostats: List[Optional[StrictAHomeostaticRegulator]] = []
        self.lifecycle = StrictALifecycleRegulator(self.cfg.regulator)
        self._next_block_id = 0

        # Initialize with ONE single resonant block
        self._append_block(seed=self.cfg.seed)

    def _append_block(self, seed: int) -> None:
        blk = ResonantFieldBlock(
            boundary_dim=self.boundary_dim,
            cfg=self.cfg.resonant,
            device=self.device,
            dtype=self.dtype,
            seed=seed,
        )
        pr = SiteLocalPrecision(
            feat_dim=blk.feat_dim,
            p0=self.cfg.p0_init,
            r_floor=self.cfg.regulator.r_floor,
            device=self.device,
            dtype=self.dtype,
        )
        hom = (
            StrictAHomeostaticRegulator(
                tau_m=self.cfg.regulator.tau_m,
                base_exc_th=self.cfg.resonant.exc_th_x,
                sealed=True,
            )
            if self.cfg.regulator.enable_homeostasis
            else None
        )
        self.blocks.append(blk)
        self.precisions.append(pr)
        self.homeostats.append(hom)
        self._next_block_id += 1

    @property
    def n_blocks(self) -> int:
        return len(self.blocks)

    @torch.no_grad()
    def reset_state(self) -> None:
        for blk in self.blocks:
            blk.reset_state()
        for hom in self.homeostats:
            if hom is not None:
                hom.reset_state()
        self.lifecycle.ema_nll = [0.0] * self.n_blocks
        self.lifecycle._nll_init = False

    @torch.no_grad()
    def clone_weights(self) -> "SORCEngine":
        """Clone learned weights & precision tensors with clean fresh runtime state (for evaluation)."""
        c = SORCEngine(self.cfg)
        c.blocks = [b.clone_weights() for b in self.blocks]
        c.precisions = [p.clone() for p in self.precisions]
        c.homeostats = [
            StrictAHomeostaticRegulator(
                W=h.W, b=h.b, tau_m=h.tau_m, base_exc_th=h.base_exc_th, sealed=h.sealed
            )
            if h is not None
            else None
            for h in self.homeostats
        ]
        c.lifecycle = StrictALifecycleRegulator(self.cfg.regulator)
        c.lifecycle.birth_events = list(self.lifecycle.birth_events)
        c.lifecycle.prune_events = list(self.lifecycle.prune_events)
        c.global_step = self.global_step
        c.t = self.t
        c._next_block_id = self._next_block_id
        c.reset_state()
        return c

    @torch.no_grad()
    def state_snapshot(self) -> dict:
        return {
            "blocks": [b.state_snapshot() for b in self.blocks],
            "lifecycle": self.lifecycle.clone_runtime_state(),
            "t": self.t,
        }

    @torch.no_grad()
    def restore_state(self, snap: dict) -> None:
        for b, s in zip(self.blocks, snap["blocks"]):
            b.restore_state(s)
        self.lifecycle.restore_runtime_state(snap["lifecycle"])
        self.t = float(snap["t"])

    @torch.no_grad()
    def expand_neutral(self, seed: Optional[int] = None) -> int:
        """Exact 0.0 bitwise neutral capacity expansion: append a fresh block with `W_out == 0`
        and `mature == False` (responsibility strictly 0.0 until matured)."""
        s = (self.cfg.seed + 100 * self._next_block_id) if seed is None else int(seed)
        self._append_block(seed=s)
        return self.n_blocks - 1

    @torch.no_grad()
    def project_blocks(self, n_keep: int) -> "SORCEngine":
        """Coarse-grain / project back to the first `n_keep` blocks."""
        k = max(1, min(int(n_keep), self.n_blocks))
        sub = self.clone_weights()
        sub.blocks = sub.blocks[:k]
        sub.precisions = sub.precisions[:k]
        sub.homeostats = sub.homeostats[:k]
        sub.reset_state()
        return sub

    @torch.no_grad()
    def _prune_block(self, idx: int) -> None:
        if 0 <= idx < self.n_blocks and self.n_blocks > 1:
            self.blocks.pop(idx)
            self.precisions.pop(idx)
            self.homeostats.pop(idx)
            if len(self.lifecycle.ema_nll) > idx:
                self.lifecycle.ema_nll.pop(idx)

    @torch.no_grad()
    def step(
        self,
        u_t: torch.Tensor,
        dt: float,
        u_next: Optional[torch.Tensor] = None,
        train: bool = False,
        autonomous: bool = True,
        soft_melt: bool = False,
    ) -> Tuple[torch.Tensor, List[float]]:
        """Advance the unified continuous-time SORC engine by physical interval `dt`.

        Args:
            u_t: Current boundary state `(boundary_dim,)`.
            dt: Physical time step (>0, arbitrary).
            u_next: Next observed boundary state `(boundary_dim,)` if `train=True`.
            train: Enable strictly local online precision-weighted learning.
            autonomous: Allow Strict-A autonomous birth & economic pruning during `train=True`.
            soft_melt: Enable directional contradiction melting on stiff high-error directions.

        Returns:
            `(u_hat_next, responsibilities)` where `u_hat_next` is the unified boundary prediction.
        """
        u_t = u_t.to(device=self.device, dtype=self.dtype)
        fs = [blk.step_features(u_t, dt) for blk in self.blocks]
        deltas = [blk.predict_delta(f) for blk, f in zip(self.blocks, fs)]
        dks = [pr.epistemic_leverage(f) for pr, f in zip(self.precisions, fs)]

        gs = self.lifecycle.compute_responsibilities(self.precisions, dks, dt)
        delta_hat = torch.zeros_like(u_t)
        for g, d in zip(gs, deltas):
            if g > 0.0:
                delta_hat = delta_hat + g * d
        u_hat_next = u_t + delta_hat

        if train and u_next is not None:
            u_next = u_next.to(device=self.device, dtype=self.dtype)
            tgt_d = u_next - u_t
            e2_sys_now = float(torch.mean((u_next - u_hat_next) ** 2).item())

            newest = self.n_blocks - 1
            if not self.precisions[newest].mature:
                # Developmental maturation of newborn block
                lr_scale = 1.0
                if self.homeostats[newest] is not None:
                    _, lr_scale = self.homeostats[newest].step_and_modulate(dt, self.blocks[newest], e2_sys_now)
                err = tgt_d - deltas[newest]
                self.precisions[newest].update_kalman(
                    self.blocks[newest].W_out,
                    fs[newest],
                    err,
                    weight=1.0,
                    maturation_d_thresh=self.cfg.regulator.maturation_d_thresh,
                    soft_melt=False,
                    lr_scale=lr_scale,
                )
            else:
                # All blocks mature -> protect mature blocks from abrupt OOD shock before birth
                guarded = autonomous and self.lifecycle.should_guard_mature_update(self.precisions, dks, e2_sys_now)
                if not guarded:
                    for idx, (blk, pr, f, g) in enumerate(zip(self.blocks, self.precisions, fs, gs)):
                        if g > 1e-3:
                            lr_scale = 1.0
                            if self.homeostats[idx] is not None:
                                _, lr_scale = self.homeostats[idx].step_and_modulate(dt, blk, e2_sys_now)
                            err = tgt_d - deltas[idx]
                            pr.update_kalman(
                                blk.W_out,
                                f,
                                err,
                                weight=g,
                                maturation_d_thresh=self.cfg.regulator.maturation_d_thresh,
                                soft_melt=soft_melt,
                                lr_scale=lr_scale,
                            )

                # Strict-A autonomous birth & economic pruning checks
                if autonomous:
                    if self.lifecycle.check_birth(self.global_step, self.precisions, dks, e2_sys_now):
                        self.expand_neutral()
                    else:
                        prune_idx = self.lifecycle.update_usage_and_check_prune(
                            self.global_step, self.precisions, gs, dks
                        )
                        if prune_idx is not None:
                            self._prune_block(prune_idx)

        self.global_step += 1
        self.t += float(dt)
        return u_hat_next, gs

    @torch.no_grad()
    def rollout_autonomous(self, z_start: torch.Tensor, dt: float, steps: int, clip_val: float = 10.0) -> torch.Tensor:
        """Closed-loop autonomous rollout from `z_start` without changing caller weights."""
        zc = z_start.to(device=self.device, dtype=self.dtype)
        traj = []
        for _ in range(steps):
            zc_c = torch.clamp(zc, -clip_val, clip_val)
            zc, _ = self.step(zc_c, dt, train=False, autonomous=False)
            traj.append(zc.clone())
        return torch.stack(traj, dim=0)
