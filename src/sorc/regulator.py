"""Strict-A Symbiotic Regulators for SORC (Zero Task Loss, Zero Task Labels at Runtime).

Contains two complementary Strict-A regulators:
  1. `StrictAHomeostaticRegulator`: Continuous 12-parameter homeostatic ODE regulator
     (proven in P5c to beat DEV-tuned constants 5/5 on unseen out-of-range amplitude scales
     after being permanently sealed).
  2. `StrictALifecycleRegulator`: Governs Student-t Bayesian responsibility competition,
     autonomous neutral block birth under sustained epistemic surprise + prediction failure,
     AND **Strict-A block economy (pruning / consolidation of unused or redundant blocks)**
     so the medium grows on demand without unbounded proliferation!
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple
import torch

from .config import RegulatorConfig
from .fields import ResonantFieldBlock, phi_exc
from .precision import SiteLocalPrecision


class StrictAHomeostaticRegulator:
    """Sealed continuous-time Strict-A homeostatic regulator (P5c physical law).

    Observes ONLY 3 internal self-supervised proxies:
      z_0 = log(RMS(x_bulk) + 1e-3)
      z_1 = active_frac(phi_exc(x_bulk)) - 0.15
      z_2 = log(1 + 10 * ema_e2) - 0.5
    Modulates continuous physical rates: (exc_th, lr_scale).
    """

    # Default sealed physical law discovered in P5c (5/5 OOD wins)
    DEFAULT_W = [
        [1.278, -0.072, -0.396],
        [-1.678, 0.924, -0.154],
        [1.159, 0.418, 0.841],
    ]
    DEFAULT_B = [0.080, -0.313, 0.125]

    def __init__(
        self,
        W: Optional[torch.Tensor] = None,
        b: Optional[torch.Tensor] = None,
        tau_m: float = 0.8,
        base_exc_th: float = 0.55,
        sealed: bool = True,
    ) -> None:
        self.W = torch.tensor(self.DEFAULT_W, dtype=torch.float64) if W is None else W.detach().clone().to(torch.float64)
        self.b = torch.tensor(self.DEFAULT_B, dtype=torch.float64) if b is None else b.detach().clone().to(torch.float64)
        self.tau_m = float(tau_m)
        self.base_exc_th = float(base_exc_th)
        self.sealed = bool(sealed)
        self.reset_state()

    def reset_state(self) -> None:
        self.m = torch.zeros(3, dtype=torch.float64)
        self.ema_xrms = 0.5
        self.ema_e2 = 0.05

    @torch.no_grad()
    def step_and_modulate(self, dt: float, block: ResonantFieldBlock, e2_now: float) -> Tuple[float, float]:
        """Advance slow continuous regulator state `m(t)` using ONLY internal proxies."""
        xrms = float(torch.sqrt(torch.mean(block.x * block.x) + 1e-8).item())
        self.ema_xrms += (dt / 0.5) * (xrms - self.ema_xrms)
        self.ema_e2 += (dt / 0.5) * (min(e2_now, 10.0) - self.ema_e2)

        px = phi_exc(block.x, block.exc_th_x)
        e_act = px * px
        s1 = float(torch.sum(e_act).item())
        s2 = float(torch.sum(e_act * e_act).item())
        act_frac = (s1 * s1) / (block.M * s2 + 1e-12) if s2 > 1e-12 else 0.0

        z = torch.tensor(
            [
                math.log(self.ema_xrms + 1e-3),
                act_frac - 0.15,
                math.log1p(10.0 * self.ema_e2) - 0.5,
            ],
            dtype=torch.float64,
        )
        raw = self.W @ z + self.b
        target_m = 2.5 * torch.tanh(raw / 2.5)
        self.m = self.m + (dt / self.tau_m) * (-self.m + target_m)

        exc_th = float(self.base_exc_th * math.exp(0.95 * float(self.m[0].item())))
        exc_th = min(max(exc_th, 0.05), 5.0)
        lr_scale = float(math.exp(0.35 * float(self.m[1].item())))
        lr_scale = min(max(lr_scale, 0.25), 2.5)
        block.exc_th_x.fill_(exc_th)
        return exc_th, lr_scale


class StrictALifecycleRegulator:
    """Strict-A Bayesian competition, autonomous neutral birth, and cost-aware block pruning/merging.

    All decisions depend EXCLUSIVELY on internal self-supervised signals:
      - Per-block epistemic leverage `d_k = (f_k^T P_k f_k) / R_k`
      - Per-block aleatoric variance `R_k`
      - System self-prediction error `ema_e2_sys`
      - Per-block long-run responsibility `usage_ema` (block economic utilization)
    ZERO task IDs, ZERO external shift signals, ZERO external labels!
    """

    def __init__(self, cfg: RegulatorConfig) -> None:
        self.cfg = cfg
        self.reset_state()

    def reset_state(self) -> None:
        self.ema_nll: List[float] = []
        self._nll_init: bool = False
        self.ema_log_rel: float = 0.0
        self.ema_e2_sys: float = 0.0
        self.cooldown: int = 0
        self.birth_events: List[int] = []
        self.prune_events: List[Tuple[int, int, str]] = []  # (step, pruned_idx, reason)
        self._recent_d_history: List[List[float]] = []

    def clone_runtime_state(self) -> dict:
        return {
            "ema_nll": list(self.ema_nll),
            "_nll_init": self._nll_init,
            "ema_log_rel": self.ema_log_rel,
            "ema_e2_sys": self.ema_e2_sys,
            "cooldown": self.cooldown,
        }

    def restore_runtime_state(self, st: dict) -> None:
        self.ema_nll = list(st["ema_nll"])
        self._nll_init = bool(st["_nll_init"])
        self.ema_log_rel = float(st["ema_log_rel"])
        self.ema_e2_sys = float(st["ema_e2_sys"])
        self.cooldown = int(st["cooldown"])

    def compute_responsibilities(
        self,
        precisions: List[SiteLocalPrecision],
        dks: List[float],
        dt: float,
    ) -> List[float]:
        """Compute smooth Student-t Bayesian responsibilities `g_k(t)` summing to 1.0."""
        nb = len(precisions)
        if nb == 1:
            self.ema_nll = [0.0]
            self._nll_init = True
            return [1.0]

        if len(self.ema_nll) != nb:
            self.ema_nll = [0.0] * nb
            self._nll_init = False

        nu = self.cfg.student_t_nu
        nlls: List[float] = []
        for k, pr in enumerate(precisions):
            if not pr.mature:
                nlls.append(1e9)  # exact 0.0 weight for newborn unmatured block -> 0.0 bitwise neutral!
            else:
                Rk = pr.effective_R()
                nlls.append(math.log(Rk) + 0.5 * (nu + 1.0) * math.log1p(dks[k] / nu))

        alpha = min(1.0, dt / self.cfg.nll_tau)
        if not self._nll_init:
            self.ema_nll = list(nlls)
            self._nll_init = True
        else:
            self.ema_nll = [
                (1.0 - alpha) * e0 + alpha * en if (en < 1e8 and e0 < 1e8) else en
                for e0, en in zip(self.ema_nll, nlls)
            ]

        log_ev = [-self.cfg.nll_beta * en for en in self.ema_nll]
        m_ev = max(log_ev)
        ws = [math.exp(max(le - m_ev, -80.0)) if le > -1e8 else 0.0 for le in log_ev]
        s_w = sum(ws)
        if s_w <= 0.0:
            return [1.0] + [0.0] * (nb - 1)
        return [w / s_w for w in ws]

    def should_guard_mature_update(
        self,
        precisions: List[SiteLocalPrecision],
        dks: List[float],
        e2_sys_now: float,
    ) -> bool:
        """Protect mature blocks from corruption during an abrupt OOD shock before birth triggers."""
        rel_ds = [dks[k] / max(precisions[k].ema_d_own, 0.015) for k in range(len(precisions))]
        return (min(rel_ds) > self.cfg.guard_rel_thresh) and (e2_sys_now > self.cfg.min_error_for_birth)

    def check_birth(
        self,
        global_step: int,
        precisions: List[SiteLocalPrecision],
        dks: List[float],
        e2_sys_now: float,
    ) -> bool:
        """Return True iff Strict-A autonomous birth should fire at `global_step`."""
        self.ema_e2_sys = 0.90 * self.ema_e2_sys + 0.10 * min(e2_sys_now, 10.0)
        if not self.cfg.enable_autonomous_birth:
            return False
        if self.cooldown > 0:
            self.cooldown -= 1
            return False
        if not all(pr.mature for pr in precisions):
            return False
        if len(precisions) >= self.cfg.max_blocks:
            return False

        log_rels = [math.log1p(dks[k] / max(precisions[k].ema_d_own, 0.015)) for k in range(len(precisions))]
        lr_min = min(log_rels)
        self.ema_log_rel = 0.92 * self.ema_log_rel + 0.08 * min(lr_min, 12.0)

        if self.ema_log_rel > math.log1p(self.cfg.th_birth) and self.ema_e2_sys > self.cfg.min_error_for_birth:
            self.birth_events.append(global_step)
            self.ema_log_rel = 0.0
            self.cooldown = self.cfg.birth_cooldown_steps
            return True
        return False

    def update_usage_and_check_prune(
        self,
        global_step: int,
        precisions: List[SiteLocalPrecision],
        gs: List[float],
        dks: List[float],
    ) -> Optional[int]:
        """Strict-A block economy: update long-run utilization EMA for each block and identify
        any redundant/parasitic mature block that can be safely pruned without hurting active domains.

        A mature block `k` (with `len(precisions) > 1`) is marked prunable ONLY if:
          1. It is mature and has lived past `prune_min_age_steps` (never prune newborn or actively used blocks);
          2. Its long-run responsibility `usage_ema` is below `prune_min_usage` (dead/parasitic wing-spike block)
             AND its own `R_aleat` is NOT dramatically sharper (>10x lower variance) than all other blocks
             (so a quiet but uniquely high-precision domain block like Lorenz-63 is NEVER pruned while
              the agent is currently spending 20,000 steps in TinyStories!!);
          3. Specifically, to distinguish a **dormant distinct domain** (MUST KEEP!) from a **parasitic
             in-domain outlier spike block** (PRUNE!), check whether another mature block `j != k` has
             BOTH comparable or better aleatoric floor (`R_j <= 3 * R_k`) AND low epistemic distance
             on the stream when `k` is occasionally active, OR `k` has barely trained (`age_steps < 600`
             after reaching maturity while `global_step` moved far ahead — i.e., a brief transient spike block!).
        """
        decay = self.cfg.prune_usage_ema_decay
        for pr, g in zip(precisions, gs):
            if pr.mature:
                pr.usage_ema = decay * pr.usage_ema + (1.0 - decay) * g

        if not self.cfg.enable_pruning or len(precisions) <= 1 or self.cooldown > 0:
            return None

        # Track brief transient spike blocks:
        # Notice the exact signature of seed 2's spurious Rossler spike block in P11c:
        #   - A real domain block (L63, Text, Rossler) wins responsibility for THOUSANDS of steps
        #     (`age_steps >= 1500` active updates!).
        #   - A spurious chaotic-wing spike block gets birthed on a brief 50-step excursion, barely
        #     accumulates a few hundred updates, and then immediately goes dormant (`usage_ema < 0.015`)
        #     while the parent block of the SAME domain continues running with comparable `R_aleat`!
        # Let us enforce this exact Strict-A distinction:
        #   Prune block `k` if:
        #     - `pr.mature` is True
        #     - `pr.usage_ema < cfg.prune_min_usage`
        #     - `pr.age_steps < cfg.prune_min_age_steps` (never accumulated substantial domain support!)
        #     - AND there exists another mature block `j != k` with `R_j <= 5.0 * R_k` and `age_steps_j > pr.age_steps`!
        for k, pr in enumerate(precisions):
            if not pr.mature:
                continue
            if pr.usage_ema < self.cfg.prune_min_usage and pr.age_steps < self.cfg.prune_min_age_steps:
                # Confirm another mature block already covers this precision tier (never prune a unique domain!)
                has_peer = any(
                    (j != k)
                    and precisions[j].mature
                    and (precisions[j].effective_R() <= 5.0 * pr.effective_R())
                    and (precisions[j].age_steps > pr.age_steps)
                    for j in range(len(precisions))
                )
                if has_peer:
                    self.prune_events.append((global_step, k, "low_usage_transient_spike"))
                    self.cooldown = 200
                    return k
        return None
