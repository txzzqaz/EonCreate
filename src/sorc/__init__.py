"""SORC: Self-Organizing Resonant Continuum.

Unified continuous-time PyTorch/CUDA architecture built from first principles for:
  1. Near-Time Continuity (NTC): Lipschitz ODE/PDE flows, exact analytical propagators,
     finite event jumps, time-rescaling invariance, arbitrary-t queryability.
  2. Unconditional Generalization (UG): zero task IDs, zero domain heads, zero hard
     weight freezing, exact 0.0 bitwise neutral expansion, site-local precision tensor,
     Strict-A Student-t Bayesian competition, autonomous birth & consolidation/pruning,
     and sealed homeostatic symbiotic regulation.
"""

from .config import (
    ResonantConfig,
    BistableConfig,
    WaveConfig,
    RegulatorConfig,
    SORCEngineConfig,
)
from .fields import (
    phi_exc,
    dphi_exc,
    ResonantFieldBlock,
    BistableField,
    TravelingWaveField,
    CausalTravelingWave,
)
from .precision import SiteLocalPrecision, UnifiedPrecisionKalman
from .regulator import StrictAHomeostaticRegulator, StrictALifecycleRegulator
from .engine import SORCEngine
from .field2d import Field2DConfig, ContinuousRelaxationCell2D, SORCMagneticField2D, sla, isla, compute_edge_band
from .omni import OmniLanguageConfig, OmniSORCConfig, ContinuousLanguageBlock, OmniSORCContinuum
from .tissue import UnifiedSheetConfig, UnifiedFieldSheet, UnifiedContinuumTissue
from .delta_field import GatedDeltaConfig, ContinuousGatedDeltaBlock, ContinuousGatedDeltaSheet, chunk_gated_delta_rule
from .interactive import InteractiveAgentConfig, InteractiveUHCTAgent
from .eoncreate import EonCreateConfig, ComposableResidualBranch, EonCreateLivingTissue, factorize_shared_precision_kalman
from .emergent import EmergentFieldConfig, HomogeneousDeltaUnit, EmergentFieldLayer, EmergentContinuumField

__all__ = [
    "ResonantConfig",
    "BistableConfig",
    "WaveConfig",
    "RegulatorConfig",
    "SORCEngineConfig",
    "Field2DConfig",
    "OmniLanguageConfig",
    "OmniSORCConfig",
    "UnifiedSheetConfig",
    "GatedDeltaConfig",
    "InteractiveAgentConfig",
    "EonCreateConfig",
    "EmergentFieldConfig",
    "phi_exc",
    "dphi_exc",
    "ResonantFieldBlock",
    "BistableField",
    "TravelingWaveField",
    "CausalTravelingWave",
    "ContinuousRelaxationCell2D",
    "SORCMagneticField2D",
    "ContinuousGatedDeltaBlock",
    "ContinuousGatedDeltaSheet",
    "chunk_gated_delta_rule",
    "InteractiveUHCTAgent",
    "ComposableResidualBranch",
    "EonCreateLivingTissue",
    "HomogeneousDeltaUnit",
    "EmergentFieldLayer",
    "EmergentContinuumField",
    "factorize_shared_precision_kalman",
    "sla",
    "isla",
    "compute_edge_band",
    "SiteLocalPrecision",
    "UnifiedPrecisionKalman",
    "StrictAHomeostaticRegulator",
    "StrictALifecycleRegulator",
    "SORCEngine",
    "ContinuousLanguageBlock",
    "OmniSORCContinuum",
    "UnifiedFieldSheet",
    "UnifiedContinuumTissue",
]
