"""Configuration dataclasses for the unified SORC engine."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ResonantConfig:
    """2nd-order continuous-time local damped resonant field."""

    n_modes: int = 256
    tau_min: float = 0.008
    tau_max: float = 0.45
    zeta_fast: float = 0.55
    zeta_slow: float = 0.85
    tau_split: float = 0.06
    exc_th_x: float = 0.55
    exc_th_e: float = 0.75
    rec_radius: int = 4
    w_in_scale: float = 0.55
    b_in_scale: float = 0.65
    w_rec_scale: float = 0.35
    include_event_residual: bool = True
    use_bistable_latches: bool = False
    n_bistable: int = 0


@dataclass
class BistableConfig:
    """Continuous Nagumo bistable attractor field: tau * db/dt = -b*(b-r)*(b-1) + u."""

    n_integrators: int = 128
    n_bistable: int = 128
    tau_int_min: float = 0.5
    tau_int_max: float = 10000.0
    tau_bi: float = 0.06
    r_min: float = 0.18
    r_max: float = 0.55
    th_drive_min: float = 0.005
    th_drive_max: float = 0.25
    drive_gain: float = 0.65
    unsupervised_centering: bool = True


@dataclass
class WaveConfig:
    """Radius-2 4th-order strictly local skew-symmetric traveling-wave PDE."""

    n_sites: int = 96
    field_dim: int = 4
    kernel_sigma: float = 1.4
    init_vel_scale: float = 0.15
    init_coupling_scale: float = 0.20


@dataclass
class RegulatorConfig:
    """Strict-A symbiotic lifecycle & homeostatic regulator parameters."""

    # Student-t Bayesian competition
    student_t_nu: float = 3.0
    nll_tau: float = 0.04
    nll_beta: float = 2.0
    r_floor: float = 2e-5

    # Autonomous neutral birth (Strict A: internal relative log-surprise + self-prediction failure)
    enable_autonomous_birth: bool = True
    th_birth: float = 10.0
    min_error_for_birth: float = 5e-4
    guard_rel_thresh: float = 5.0
    birth_cooldown_steps: int = 400
    max_blocks: int = 8
    maturation_d_thresh: float = 1.0

    # Strict-A block economy: pruning & consolidation of redundant / unused blocks
    enable_pruning: bool = True
    prune_min_age_steps: int = 1500
    prune_usage_ema_decay: float = 0.998
    prune_min_usage: float = 0.015       # prune mature block if long-run usage drops below 1.5%
    prune_redundancy_d_ratio: float = 2.0  # merge/prune if another mature block explains its recent stream well

    # Homeostatic continuous modulation (optional sealed 12-param Strict-A regulator)
    enable_homeostasis: bool = False
    tau_m: float = 0.8


@dataclass
class SORCEngineConfig:
    """Top-level configuration for a unified SORCEngine."""

    boundary_dim: int = 8
    p0_init: float = 30.0
    resonant: ResonantConfig = field(default_factory=ResonantConfig)
    regulator: RegulatorConfig = field(default_factory=RegulatorConfig)
    device: str = "auto"
    dtype: str = "float64"
    seed: int = 0
