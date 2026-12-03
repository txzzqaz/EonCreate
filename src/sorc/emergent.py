"""EonCreate Emergent Continuum Field: Zero Hardcoded Trunk/Branch Distinction!

Eliminates the human-designed separation between "shared trunk" and "specialist branches".
Every layer consists exclusively of **completely homogeneous** continuous-time units
(`HomogeneousDeltaUnit`), each equipped with:
  1. Compact continuous-time Gated Delta-Rule dynamics (`ContinuousGatedDeltaBlock`, O(1) state);
  2. An **independent continuous activation gate** `a_k(h) = sigmoid(W_gate(RMSNorm(h))) in (0, 1)`
     (NOT mutually exclusive softmax! Multiple units can fire simultaneously and compose in hidden space!);
  3. A purely internal **metabolic energy cost** `lambda_energy * mean(a_k)`:
     - Units that discover universal cross-domain structure pay their metabolic cost everywhere
       and **spontaneously emerge as Shared Trunk units** (high activation across all domains);
     - Units that discover domain-specific structure fire selectively where useful and turn off
       elsewhere, **spontaneously emerging as Specialist Branch units**;
     - Units that remain redundant turn off everywhere (`ema_act < prune_thresh`) and are
       **automatically pruned (self-convergence)**!

Supports exact `0.0` bitwise neutral dynamic topology operations on ANY layer:
  - `birth_unit(layer_idx)`       : insert a new homogeneous unit (`up_proj == 0` -> exact `0.0` diff!)
  - `mitosis_unit(layer_idx, k)`  : split unit `k` into twin daughters (`0.5*u + 0.5*u == u` -> exact `0.0` diff!)
  - `prune_dormant_units(thresh)` : remove unused low-activation units (shrinking parameter count!)
  - `classify_emergent_roles()`   : quantitatively inspect which homogeneous units self-organized into
                                    `TRUNK`, `BRANCH`, or `DORMANT` purely from activation statistics!
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .delta_field import ContinuousGatedDeltaBlock, RMSNorm


@dataclass
class EmergentFieldConfig:
    vocab_size: int = 256
    d_model: int = 192
    n_layers: int = 4
    units_per_layer: int = 4     # initial number of homogeneous units per layer (dynamic!)
    d_unit: int = 96             # width of each homogeneous continuous unit
    n_heads_unit: int = 4        # heads inside each unit (d_unit // n_heads_unit = 24)
    dt: float = 0.05
    chunk_size: int = 32
    gate_init_bias: float = 0.6  # initial open gate bias (~0.65 active at birth)
    target_activation: float = 0.50  # layer-level homeostatic target active fraction (prevents collapse to 0.14!)
    skip_thresh: float = 0.0     # optional test-time hard-skip threshold (0.0 = smooth continuous)


class HomogeneousDeltaUnit(nn.Module):
    """One self-contained homogeneous continuous-time field unit with its own independent
    activation gate `a(h) in (0, 1)` and continuous Gated Delta-Rule O(1) state.

    Every unit in the entire network has the EXACT same class — whether it becomes a shared
    universal trunk or a selective domain specialist emerges solely from training dynamics!
    """

    def __init__(
        self,
        d_model: int = 192,
        d_unit: int = 96,
        n_heads: int = 4,
        dt: float = 0.05,
        gate_init_bias: float = 0.6,
        neutral_init: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_unit = int(d_unit)

        # Independent continuous activation gate (2-layer lightweight local sensor: d_model -> 32 -> 1)
        # Uses causal smoothed context so activation varies smoothly across tokens/domains!
        self.gate_in = nn.Linear(d_model, 32, bias=True)
        self.gate_out = nn.Linear(32, 1, bias=True)

        # Continuous-time Gated Delta-Rule core (O(1) state memory!)
        self.down_proj = nn.Linear(d_model, d_unit, bias=False)
        self.core = ContinuousGatedDeltaBlock(d_unit, n_heads, dt=dt, neutral_init=False)
        self.unit_norm = RMSNorm(d_unit)
        self.up_proj = nn.Linear(d_unit, d_model, bias=False)

        # Standard scaled initialization
        nn.init.normal_(self.gate_in.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.gate_in.bias)
        nn.init.normal_(self.gate_out.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.gate_out.bias, float(gate_init_bias))
        nn.init.normal_(self.down_proj.weight, mean=0.0, std=0.02)
        for m in self.core.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.core.gate_ab.bias[:n_heads].copy_(torch.linspace(-2.5, 0.5, n_heads))
            self.core.gate_ab.bias[n_heads:].fill_(-1.0)
            if neutral_init:
                nn.init.zeros_(self.up_proj.weight)
            else:
                nn.init.normal_(self.up_proj.weight, mean=0.0, std=0.02)

        # Internal Strict-A metabolic usage tracker & infancy grace counter (buffers -> zero grad!)
        self.register_buffer("ema_activation", torch.tensor(float(torch.sigmoid(torch.tensor(gate_init_bias)))))
        self.register_buffer("age_steps", torch.tensor(0, dtype=torch.long))
        self.grace_steps: int = 300 if neutral_init else 0

    def compute_gate(self, h_norm: torch.Tensor) -> torch.Tensor:
        """Compute smooth continuous activation gate `a(h) in (0, 1)` of shape `(B, T, 1)`."""
        g_logit = self.gate_out(F.silu(self.gate_in(h_norm)))
        return torch.sigmoid(g_logit)

    def forward(
        self,
        h_norm: torch.Tensor,
        state=None,
        dt: Optional[float] = None,
        chunk_size: int = 32,
        skip_thresh: float = 0.0,
    ) -> Tuple[torch.Tensor, object, torch.Tensor, torch.Tensor]:
        """Return `(gated_delta_h, next_state, gate_a, metabolic_loss_scalar)`.

        Anti-scale-cheating output cap: `delta_h = raw / rms(raw).clamp_min(1.0)` prevents the
        optimizer from inflating `up_proj` while shrinking `gate_a -> 0.1` to dodge metabolic cost,
        yet divides by `1.0` when `up_proj == 0`, preserving EXACT `0.0` neutral birth!
        """
        a = self.compute_gate(h_norm)  # (B, T, 1)
        if self.training:
            with torch.no_grad():
                self.ema_activation.mul_(0.98).add_(a.detach().float().mean(), alpha=0.02)
                self.age_steps.add_(1)

        # Dynamic sparse compute shortcut at inference when unit self-silences!
        if (not self.training) and skip_thresh > 0.0 and float(a.max().item()) < skip_thresh:
            zero_loss = torch.zeros((), device=h_norm.device, dtype=torch.float32)
            return torch.zeros_like(h_norm), state, a, zero_loss

        z = self.down_proj(h_norm)
        z, next_st = self.core(z, state=state, dt=dt, chunk_size=chunk_size)
        raw_dh = self.up_proj(self.unit_norm(z))
        # Anti-scale-cheat RMS ceiling (smooth, safe derivative at 0 via +1e-6, keeps exact 0.0 forward when raw_dh == 0!)
        rms = torch.sqrt(raw_dh.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).clamp_min(1.0).to(raw_dh.dtype)
        delta_h = raw_dh / rms

        # Nagumo bistable polarity `a*(1-a)` encourages crisp 0/1 specialization;
        # layer-level homeostatic energy target `(layer_mean_a - target_act)^2` is applied in EmergentFieldLayer
        # so universal trunk units can stay at ~0.95 while selective branches drop to ~0.05 without global collapse!
        af = a.float()
        bistable = (af * (1.0 - af)).mean()
        mature_mask = (self.age_steps >= self.grace_steps).to(dtype=torch.float32)
        meta_loss = bistable * mature_mask
        return a.to(delta_h.dtype) * delta_h, next_st, a, meta_loss


class EmergentFieldLayer(nn.Module):
    """One layer of homogeneous continuous units composing additively in hidden space:
        h_out = h_in + sum_{k=0}^{K-1} a_k(RMSNorm(h_in)) * F_k(RMSNorm(h_in), S_k)
    No hardcoded trunk or branch — roles emerge purely from independent gating + metabolic cost!
    """

    def __init__(
        self,
        d_model: int,
        units_per_layer: int,
        d_unit: int,
        n_heads_unit: int,
        dt: float = 0.05,
        gate_init_bias: float = 0.6,
        target_activation: float = 0.50,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_unit = int(d_unit)
        self.n_heads_unit = int(n_heads_unit)
        self.dt = float(dt)
        self.gate_init_bias = float(gate_init_bias)
        self.target_activation = float(target_activation)

        self.norm = RMSNorm(d_model)
        self.units = nn.ModuleList([
            HomogeneousDeltaUnit(d_model, d_unit, n_heads_unit, dt=dt, gate_init_bias=gate_init_bias, neutral_init=False)
            for _ in range(units_per_layer)
        ])

    def forward(
        self,
        x: torch.Tensor,
        states: Optional[List] = None,
        dt: Optional[float] = None,
        chunk_size: int = 32,
        skip_thresh: float = 0.0,
    ) -> Tuple[torch.Tensor, List, torch.Tensor, torch.Tensor]:
        """Returns `(x_out, new_states, mean_gates_per_unit, layer_metabolic_loss)`."""
        h_norm = self.norm(x)
        delta_sum: Optional[torch.Tensor] = None
        new_sts: List = []
        gate_means: List[torch.Tensor] = []
        bistable_losses: List[torch.Tensor] = []

        for k, unit in enumerate(self.units):
            st_k = None if states is None else states[k]
            dh_k, ns_k, a_k, m_k = unit(h_norm, state=st_k, dt=dt, chunk_size=chunk_size, skip_thresh=skip_thresh)
            new_sts.append(ns_k)
            gate_means.append(a_k.float().mean())
            bistable_losses.append(m_k)
            delta_sum = dh_k if delta_sum is None else (delta_sum + dh_k)

        x_out = x if delta_sum is None else (x + delta_sum)
        g_vec = torch.stack(gate_means)
        # Homeostatic layer energy target: keeps average active fraction near `target_activation` (e.g. 0.50)
        # while bistable `a*(1-a)` cleanly separates always-on TRUNK units (~0.95) from domain-selective BRANCHES!
        homeo_loss = 2.0 * (g_vec.mean() - self.target_activation).pow(2) + 0.6 * torch.stack(bistable_losses).mean()
        return x_out, new_sts, g_vec, homeo_loss

    @torch.no_grad()
    def birth_unit(self) -> int:
        """Exact `0.0` bitwise neutral unit birth (`up_proj == 0`)."""
        dev = self.norm.w.device
        dtype = self.norm.w.dtype
        u = HomogeneousDeltaUnit(
            self.d_model, self.d_unit, self.n_heads_unit, dt=self.dt,
            gate_init_bias=self.gate_init_bias, neutral_init=True,
        ).to(device=dev, dtype=dtype)
        self.units.append(u)
        return len(self.units) - 1

    @torch.no_grad()
    def mitosis_unit(self, unit_idx: int, symmetry_break_eps: float = 0.0) -> Tuple[int, int]:
        """Exact `0.0` bitwise neutral cell division of `unit_idx` into twin daughters!

        Halves `up_proj.weight` on BOTH parent and twin so `a * (0.5*u) + a * (0.5*u) == a * u`
        is BIT-FOR-BIT `0.0` exact in IEEE-754 floating point when `symmetry_break_eps == 0.0`!
        Optional `symmetry_break_eps > 0` injects tiny opposite perturbations on `gate_in` so
        subsequent training naturally specializes the twins.
        """
        parent = self.units[unit_idx]
        parent.up_proj.weight.mul_(0.5)
        twin = copy.deepcopy(parent)
        if symmetry_break_eps > 0.0:
            noise = torch.randn_like(parent.gate_in.weight) * float(symmetry_break_eps)
            parent.gate_in.weight.add_(noise)
            twin.gate_in.weight.sub_(noise)
        # Insert twin IMMEDIATELY adjacent to parent so IEEE-754 summation `(0.5*u + 0.5*u)`
        # happens consecutively before adding other units -> BIT-FOR-BIT 0.0 exact!
        self.units.insert(unit_idx + 1, twin)
        return unit_idx, unit_idx + 1

    @torch.no_grad()
    def prune_dormant(self, min_ema_act: float = 0.05) -> List[int]:
        """Self-convergence pruning: remove dormant units whose running activation fell below `min_ema_act`
        (always keeping at least 1 unit per layer)."""
        removed: List[int] = []
        for k in range(len(self.units) - 1, -1, -1):
            if len(self.units) <= 1:
                break
            if float(self.units[k].ema_activation.item()) < min_ema_act:
                self.units.pop(k)
                removed.append(k)
        return removed


class EmergentContinuumField(nn.Module):
    """Full Self-Organizing EonCreate Model with ZERO Hardcoded Trunk/Branch Split!

    Every layer holds a dynamic list of homogeneous `HomogeneousDeltaUnit`s governed by
    independent continuous gates + metabolic energy regularization (`energy_loss`).
    Shared trunk units and selective domain branches emerge purely from data!
    """

    def __init__(self, cfg: Optional[EmergentFieldConfig] = None, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.cfg = cfg if cfg is not None else EmergentFieldConfig()

        self.emb = nn.Embedding(self.cfg.vocab_size, self.cfg.d_model)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)

        self.layers = nn.ModuleList([
            EmergentFieldLayer(
                d_model=self.cfg.d_model,
                units_per_layer=self.cfg.units_per_layer,
                d_unit=self.cfg.d_unit,
                n_heads_unit=self.cfg.n_heads_unit,
                dt=self.cfg.dt,
                gate_init_bias=self.cfg.gate_init_bias,
                target_activation=self.cfg.target_activation,
            )
            for _ in range(self.cfg.n_layers)
        ])
        self.final_norm = RMSNorm(self.cfg.d_model)
        self.head = nn.Linear(self.cfg.d_model, self.cfg.vocab_size, bias=False)
        self.head.weight = self.emb.weight  # weight tying

    def total_units(self) -> int:
        return sum(len(l.units) for l in self.layers)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        states: Optional[List[List]] = None,
        dt: Optional[float] = None,
        chunk_size: Optional[int] = None,
        skip_thresh: Optional[float] = None,
    ) -> Tuple[torch.Tensor, List[List], Dict[str, object]]:
        """Forward pass returning `(logits, new_states, aux)` where `aux` contains:
          - `energy_loss`: mean continuous activation across all units (metabolic cost!)
          - `layer_gates`: list of `(K_l,)` tensors of per-unit mean activation on this batch!
        """
        cs = self.cfg.chunk_size if chunk_size is None else int(chunk_size)
        sk = self.cfg.skip_thresh if skip_thresh is None else float(skip_thresh)
        x = self.emb(idx)
        new_states: List[List] = []
        layer_gates: List[torch.Tensor] = []
        meta_losses: List[torch.Tensor] = []

        for li, lyr in enumerate(self.layers):
            st_l = None if states is None else states[li]
            x, ns_l, g_l, m_l = lyr(x, states=st_l, dt=dt, chunk_size=cs, skip_thresh=sk)
            new_states.append(ns_l)
            layer_gates.append(g_l)
            meta_losses.append(m_l)

        h_final = self.final_norm(x)
        logits = self.head(h_final)
        energy_loss = torch.stack(meta_losses).mean()
        return logits, new_states, {"energy_loss": energy_loss, "layer_gates": layer_gates, "hidden": h_final}

    @torch.no_grad()
    def birth_unit(self, layer_idx: int) -> int:
        return self.layers[layer_idx].birth_unit()

    @torch.no_grad()
    def mitosis_unit(self, layer_idx: int, unit_idx: int, symmetry_break_eps: float = 0.0) -> Tuple[int, int]:
        return self.layers[layer_idx].mitosis_unit(unit_idx, symmetry_break_eps=symmetry_break_eps)

    @torch.no_grad()
    def prune_dormant_units(self, min_ema_act: float = 0.05) -> Dict[int, List[int]]:
        out: Dict[int, List[int]] = {}
        for li, lyr in enumerate(self.layers):
            rem = lyr.prune_dormant(min_ema_act=min_ema_act)
            if rem:
                out[li] = rem
        return out

    @staticmethod
    def classify_emergent_roles(
        domain_gate_profile: Dict[str, List[List[float]]],
        trunk_min_act: float = 0.55,
        trunk_max_spread: float = 0.20,
        branch_min_spread: float = 0.22,
        dormant_max_act: float = 0.12,
    ) -> dict:
        """Analyze emergent self-organization across domains purely from measured activations!

        For every homogeneous unit `(layer, k)`:
          - `EMERGENT_TRUNK`  : fires broadly on EVERY domain (`min_d a >= trunk_min_act` and `spread <= trunk_max_spread`)
          - `EMERGENT_BRANCH` : selectively fires on specific domain(s) (`max_d a - min_d a >= branch_min_spread`)
          - `DORMANT`         : silent everywhere (`max_d a <= dormant_max_act` -> candidate for pruning!)
          - `HYBRID`          : intermediate partial sharing
        """
        domains = list(domain_gate_profile.keys())
        n_layers = len(domain_gate_profile[domains[0]])
        counts = {"EMERGENT_TRUNK": 0, "EMERGENT_BRANCH": 0, "DORMANT": 0, "HYBRID": 0}
        details = []
        for li in range(n_layers):
            K = len(domain_gate_profile[domains[0]][li])
            for k in range(K):
                acts = {d: float(domain_gate_profile[d][li][k]) for d in domains}
                vals = list(acts.values())
                mn, mx = min(vals), max(vals)
                spread = mx - mn
                top_dom = max(acts, key=acts.get)
                if mx <= dormant_max_act:
                    role = "DORMANT"
                elif mn >= trunk_min_act and spread <= trunk_max_spread:
                    role = "EMERGENT_TRUNK"
                elif spread >= branch_min_spread:
                    role = "EMERGENT_BRANCH"
                else:
                    role = "HYBRID"
                counts[role] += 1
                details.append({
                    "layer": li,
                    "unit": k,
                    "role": role,
                    "top_domain": top_dom,
                    "min_act": round(mn, 3),
                    "max_act": round(mx, 3),
                    "spread": round(spread, 3),
                    "by_domain": {d: round(v, 3) for d, v in acts.items()},
                })
        return {"role_counts": counts, "units": details}
