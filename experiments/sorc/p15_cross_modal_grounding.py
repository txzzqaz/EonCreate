#!/usr/bin/env python3
"""P15: Cross-Modal Compositional Grounding & Closed-Loop Language <-> Physics Coupling
in ONE Single Continuous-Time SORC Continuum (ZERO BPTT, Zero-Shot Unseen Combinations!).

Tests the highest-level requirement of Unconditional Generalization (docs/139, docs/166):
  "Acquiring complex cross-domain internal structural mappings across modalities in ONE model."

Unified Continuous World:
  - 2D continuous-time physical body:
        dp_x/dt = v_x,   dv_x/dt = -0.8 * v_x + u_x
        dp_y/dt = v_y,   dv_y/dt = -0.8 * v_y + u_y
  - 16 compositional English instructions = 4 Directions x 4 Dynamical Behaviors:
        Directions: "north" (0,+1), "south" (0,-1), "east" (+1,0), "west" (-1,0)
        Behaviors:  "hold" (stabilize at target), "fast" (1.4x target, high gain),
                    "slow" (0.6x target, gentle gain), "orbit" (circular orbit around 0.7*target)
    Example stream: "go north and orbit;" (arrives character-by-character at dt=0.05s!)
  - STRICT LATIN-SQUARE COMPOSITIONAL HOLDOUT (anti-memorization!):
        * Training sees ONLY 12 of the 16 (direction, behavior) pairs!
        * 4 combinations are STRICTLY HELD OUT from ALL training (both control & narration):
            1. ("north", "orbit")
            2. ("south", "fast")
            3. ("east",  "slow")
            4. ("west",  "hold")
        * Every direction appears 3x in training and every behavior appears 3x in training,
          but those 4 exact pairs NEVER occur together during training!

Three Coupled Capabilities Evaluated on ONE Single Continuous SORC Continuum (ZERO BPTT):
  1. **Language -> Physics Closed-Loop Control (Seen 12 vs Zero-Shot Unseen 4)**:
     Feed character-by-character English instruction -> run 80 steps (4.0s) of closed-loop
     2D physics rollout driven purely by SORC's predicted control forces `(u_x, u_y)`!
     Measure steady-state tracking MSE and exact trajectory-goal success rate!
  2. **Physics -> Language Bidirectional Narration (Seen 12 vs Zero-Shot Unseen 4)**:
     Feed ONLY a 2D continuous physical trajectory (NO language command!) -> cue `"state:"` ->
     SORC autoregressively generates character-by-character English description (e.g. `"north orbit;"`)!
     Measure exact-string accuracy on BOTH the 12 seen and the 4 NEVER-NARRATED held-out pairs!
  3. **Mid-Flight Unbroken Real-Time Re-Tasking (Zero Reset!)**:
     Start body obeying `"go north and hold;"` -> mid-flight inject `"go south and orbit;"`
     character-by-character WITHOUT resetting physical or internal state -> verify smooth real-time
     transition from holding north to orbiting south!

Fair Baseline:
  - **BPTT GRU-128** trained on the EXACT SAME 12 seen combinations (both Language->Physics &
    Physics->Language) and evaluated on the EXACT SAME 4 held-out zero-shot combinations!
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath("src"))
sys.path.insert(0, os.path.abspath("experiments/sorc"))

from sorc.fields import geomspace_tensor
from p10_traveling_wave_dyck import build_local_skew_operator

OUT = os.environ.get("P15_OUT", "experiments/sorc/results_p15_cross_modal_grounding.json")


DIRECTIONS = {
    "north": np.array([0.0, 1.0], dtype=np.float64),
    "south": np.array([0.0, -1.0], dtype=np.float64),
    "east": np.array([1.0, 0.0], dtype=np.float64),
    "west": np.array([-1.0, 0.0], dtype=np.float64),
}
BEHAVIORS = ["hold", "fast", "slow", "orbit"]

# Strict Latin-square 4 held-out unseen combinations (1 per direction, 1 per behavior!)
HELD_OUT_PAIRS = {
    ("north", "orbit"),
    ("south", "fast"),
    ("east", "slow"),
    ("west", "hold"),
}
ALL_PAIRS = [(d, b) for d in DIRECTIONS.keys() for b in BEHAVIORS]
SEEN_PAIRS = [p for p in ALL_PAIRS if p not in HELD_OUT_PAIRS]
UNSEEN_PAIRS = [p for p in ALL_PAIRS if p in HELD_OUT_PAIRS]

# Clean compact character alphabet (shared across instructions & narrations; 0 = silent/no-char event)
VOCAB_CHARS = ["<sil>"] + list("abcdefghijklmnopqrstuvwxyz :;")
C2I = {c: i for i, c in enumerate(VOCAB_CHARS)}
I2C = {i: c for i, c in enumerate(VOCAB_CHARS)}
V_SIZE = len(VOCAB_CHARS)


def encode_text(s: str) -> list[int]:
    return [C2I[c] for c in s]


def decode_text(ids: list[int]) -> str:
    return "".join(I2C[i] for i in ids if i > 0)


def reference_target_and_force(direction: str, behavior: str, p: np.ndarray, v: np.ndarray, t_phase: float) -> tuple[np.ndarray, np.ndarray]:
    """Continuous-time target position `p_ref(t)` and expert PD control force `u_ref(t)`."""
    dvec = DIRECTIONS[direction]
    if behavior == "hold":
        p_ref = 1.0 * dvec
        v_ref = np.zeros(2)
        kp, kd = 4.0, 2.2
    elif behavior == "fast":
        p_ref = 1.45 * dvec
        v_ref = np.zeros(2)
        kp, kd = 6.5, 2.8
    elif behavior == "slow":
        p_ref = 0.55 * dvec
        v_ref = np.zeros(2)
        kp, kd = 2.8, 2.0
    elif behavior == "orbit":
        # Continuous circular orbit of radius 0.45 around 0.75 * dvec (omega = 2.2 rad/s)
        w = 2.2
        center = 0.75 * dvec
        p_ref = center + 0.45 * np.array([math.cos(w * t_phase), math.sin(w * t_phase)])
        v_ref = 0.45 * w * np.array([-math.sin(w * t_phase), math.cos(w * t_phase)])
        kp, kd = 5.5, 2.4
    else:
        raise ValueError(behavior)

    u_ref = kp * (p_ref - p) + kd * (v_ref - v) + 0.8 * v_ref
    u_ref = np.clip(u_ref, -4.0, 4.0)
    return p_ref, u_ref


def step_physics_2d(p: np.ndarray, v: np.ndarray, u: np.ndarray, dt: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Exact RK2 continuous-time integration of 2D damped body: dp=v, dv=-0.8*v + u."""
    u_c = np.clip(u, -4.0, 4.0)
    dp1 = v
    dv1 = -0.8 * v + u_c
    pm = p + 0.5 * dt * dp1
    vm = v + 0.5 * dt * dv1
    dp2 = vm
    dv2 = -0.8 * vm + u_c
    p_next = np.clip(p + dt * dp2, -3.5, 3.5)
    v_next = np.clip(v + dt * dv2, -5.0, 5.0)
    return p_next, v_next


def generate_control_episode(direction: str, behavior: str, rng: np.random.Generator, n_phys: int = 80, dt: float = 0.05):
    """Build ONE unified continuous episode:
      Phase 1 (Language command): "go <dir> and <beh>;" arrives char-by-char while body starts near origin.
      Phase 2 (Closed-loop physics): silent char (0) while body tracks target for `n_phys` continuous steps.
    Returns `(char_seq, phys_seq, u_ref_seq, p_ref_seq, cmd_len)`.
    """
    cmd = f"go {direction} and {behavior};"
    cmd_ids = encode_text(cmd)
    L_cmd = len(cmd_ids)
    L_tot = L_cmd + n_phys

    p = rng.normal(0.0, 0.25, size=2)
    v = rng.normal(0.0, 0.15, size=2)

    chars = np.zeros(L_tot, dtype=np.int64)
    phys = np.zeros((L_tot, 4), dtype=np.float32)
    u_refs = np.zeros((L_tot, 2), dtype=np.float32)
    p_refs = np.zeros((L_tot, 2), dtype=np.float32)

    for t in range(L_tot):
        phys[t, :2] = p
        phys[t, 2:] = v
        if t < L_cmd:
            chars[t] = cmd_ids[t]
            # During instruction speaking, gentle zero-hold force
            p_ref, u_ref = p.copy(), -0.5 * v
        else:
            chars[t] = 0  # silent while executing continuous physical behavior!
            t_ph = (t - L_cmd) * dt
            p_ref, u_ref = reference_target_and_force(direction, behavior, p, v, t_ph)
        p_refs[t] = p_ref
        u_refs[t] = u_ref
        p, v = step_physics_2d(p, v, u_ref, dt=dt)

    return chars, phys, u_refs, p_refs, L_cmd


def generate_narration_episode(direction: str, behavior: str, rng: np.random.Generator, n_obs: int = 65, dt: float = 0.05):
    """Build ONE Physics -> Language episode:
      Phase 1 (Pure Physics observation): body executes `(direction, behavior)` for `n_obs` steps (char = 0).
      Phase 2 (Query & Narration): prompt `"state:"` -> target narration `"<dir> <beh>;"` char-by-char!
    Returns `(char_in_seq, phys_seq, char_tgt_seq, nar_start, nar_str)`.
    """
    prompt = "state:"
    nar = f"{direction} {behavior};"
    full_txt = encode_text(prompt + nar)
    L_prompt = len(prompt)
    L_nar = len(nar)
    L_tot = n_obs + L_prompt + L_nar

    p = rng.normal(0.0, 0.30, size=2)
    v = rng.normal(0.0, 0.15, size=2)
    # Random initial phase for orbit so narration must read true physical trajectory, not clock!
    phase0 = float(rng.uniform(0.0, 2.0 * math.pi))

    chars_in = np.zeros(L_tot, dtype=np.int64)
    chars_tgt = np.full(L_tot, -100, dtype=np.int64)  # cross_entropy ignore_index outside narration!
    phys = np.zeros((L_tot, 4), dtype=np.float32)

    for t in range(L_tot):
        phys[t, :2] = p
        phys[t, 2:] = v
        p_ref, u_ref = reference_target_and_force(direction, behavior, p, v, phase0 + t * dt)
        p, v = step_physics_2d(p, v, u_ref, dt=dt)
        if t >= n_obs:
            k = t - n_obs
            chars_in[t] = full_txt[k]
            if k >= L_prompt - 1 and (k + 1) < len(full_txt):
                chars_tgt[t] = full_txt[k + 1]

    return chars_in, phys, chars_tgt, n_obs + L_prompt - 1, nar


class CrossModalSORC:
    """Unified Continuous-Time Cross-Modal SORC Continuum (ZERO BPTT!).

    Architecture (100% strictly continuous-time, 100% causal, ZERO temporal BPTT):
      1. **Continuous Multi-Scale Resonant + Exponential Trace Bank** over BOTH modalities on ONE timeline:
         - Physics traces: 5 continuous timescales (`tau in [0.05s, 2.5s]`) + 2nd-order resonant motion
           detector (naturally detects circular orbit oscillation vs static hold vs fast/slow amplitude!).
         - Language event traces:
             * **Event-Gated Persistent Semantic Integrators** (advance ONLY on non-silent character events
               — exact event-driven NTC jump semantics! Hold the parsed English command across 100+ silent
               physical rollout steps with ZERO decay during silent intervals!).
             * **Zero-BPTT Causal Traveling-Wave PDE** (`K=32, D=12`, radius-2 skew-symmetric `A4`)
               advancing on character events via forward-only spatial eligibility traces!
      2. **ONE Single Shared Instantaneous Plastic Coincidence Core** (NO temporal unrolling / NO BPTT):
         - Takes concatenated continuous physical + persistent linguistic + wave states `[phys, h_phys, h_lang_ev, w_taps]`;
         - Outputs BOTH continuous physical control forces `u_hat in R^2` AND next-character logits `logits in R^V`
           through ONE shared internal latent manifold (enforcing true cross-modal structural sharing!).
    """

    def __init__(self, device: torch.device = torch.device("cpu"), seed: int = 0) -> None:
        self.device = device
        self.dt = 0.05
        torch.manual_seed(seed)

        # ---- 1. Continuous Physics Multi-Scale & Resonant Motion Bank ----
        # Tracks continuous position/velocity AND quadratic speed/radius stats smoothly in continuous time
        # Input phys_feat = [px, py, vx, vy, px^2+py^2, vx^2+vy^2, px*vy - py*vx] (7D local kinematic invariants:
        # position, velocity, radius^2, speed^2, angular momentum!)
        self.D_phys = 7
        self.n_tau_p = 5
        taus_p = geomspace_tensor(0.05, 2.50, self.n_tau_p, device, torch.float32)
        self.dec_p = torch.exp(-self.dt / taus_p)

        # ---- 2. Event-Driven Persistent Language Traces + Zero-BPTT Causal Traveling-Wave PDE ----
        # Character embeddings advance ONLY on character events (event-driven NTC jumps -> infinite persistence
        # across silent physical execution intervals, zero exponential forgetting while body moves!).
        self.D_emb = 32
        self.E_char = nn.Parameter(torch.randn((V_SIZE, self.D_emb), device=device) * 0.30)
        # 5 event-timescale decays (applied per character event, 1.0 during silent physics!)
        self.ev_decays = torch.tensor([0.0, 0.45, 0.72, 0.88, 0.96], device=device, dtype=torch.float32)

        # Causal Zero-BPTT Traveling-Wave PDE on character events (K=32, D=12)
        self.K_w = 32
        self.D_w = 12
        self.A4, self.g0 = build_local_skew_operator(self.K_w, device, dtype=torch.float32)
        idx = torch.arange(self.K_w, device=device, dtype=torch.float32)
        dist = torch.minimum(idx, self.K_w - idx)
        self.sponge = torch.exp(-0.25 * torch.clamp((dist - 10.0) / 6.0, min=0.0) ** 2) * 0.996
        self.w_c = torch.randn(V_SIZE, device=device) * 0.15
        self.a_logit = torch.zeros(V_SIZE, device=device)
        self.B_pre = torch.randn((V_SIZE, self.D_w), device=device) * 0.25
        self.B_post = torch.randn((V_SIZE, self.D_w), device=device) * 0.25
        self.tap_g = torch.stack([torch.roll(self.g0, shifts=sh, dims=0) for sh in (0, 2, -2)], dim=0)
        self.wave_params = [self.w_c, self.a_logit, self.B_pre, self.B_post]
        self.wm = [torch.zeros_like(p) for p in self.wave_params]
        self.wv = [torch.zeros_like(p) for p in self.wave_params]
        self.w_step = 0

        # ---- 3. Shared Cross-Modal Plastic Coincidence Core (ZERO BPTT!) ----
        # Total input dim: phys_feat(7) + h_phys(5*7=35) + h_lang(5*32=160) + wave_taps(3*12=36) + clock_osc(2)
        # Note: clock_osc = (cos(2.2*t), sin(2.2*t)) is the continuous autonomous pacemaker of the medium
        # (needed for coherent circular orbit phase reference; purely internal continuous oscillator!)
        in_dim = self.D_phys + self.n_tau_p * self.D_phys + len(self.ev_decays) * self.D_emb + 3 * self.D_w + 2
        self.fc1 = nn.Linear(in_dim, 384).to(device)
        self.ln1 = nn.LayerNorm(384).to(device)
        self.fc2 = nn.Linear(384, 256).to(device)
        self.ln2 = nn.LayerNorm(256).to(device)
        # Unified cross-modal output layer: continuous 2D force + character logits from the SAME latent state h2!
        self.head_force = nn.Linear(256, 2).to(device)
        self.head_char = nn.Linear(256, V_SIZE).to(device)

        self.spatial_params = (
            [self.E_char]
            + list(self.fc1.parameters())
            + list(self.ln1.parameters())
            + list(self.fc2.parameters())
            + list(self.ln2.parameters())
            + list(self.head_force.parameters())
            + list(self.head_char.parameters())
        )

    @staticmethod
    def phys_invariants(p4: torch.Tensor) -> torch.Tensor:
        """Compute 7D local kinematic state [px, py, vx, vy, r^2, speed^2, angular_momentum]."""
        px, py, vx, vy = p4[..., 0:1], p4[..., 1:2], p4[..., 2:3], p4[..., 3:4]
        r2 = px * px + py * py
        sp2 = vx * vx + vy * vy
        ang = px * vy - py * vx
        return torch.cat([px, py, vx, vy, r2, sp2, ang], dim=-1)

    def _adam_wave(self, grads: list[torch.Tensor], lr: float = 0.015) -> None:
        self.w_step += 1
        bc1, bc2 = 1.0 - 0.9 ** self.w_step, 1.0 - 0.999 ** self.w_step
        for p, g, m, v in zip(self.wave_params, grads, self.wm, self.wv):
            gn = g.norm()
            if gn > 3.0:
                g = g * (3.0 / gn)
            m.mul_(0.9).add_(g, alpha=0.1)
            v.mul_(0.999).addcmul_(g, g, value=0.001)
            p.sub_(lr * (m / bc1) / (torch.sqrt(v / bc2) + 1e-8))

    def init_state(self, B: int) -> dict:
        return {
            "h_phys": torch.zeros((B, self.n_tau_p, self.D_phys), device=self.device),
            "h_lang": torch.zeros((B, len(self.ev_decays), self.D_emb), device=self.device),
            "psi": torch.zeros((B, self.K_w, self.D_w), device=self.device),
            "S_wc": torch.zeros((B, V_SIZE, self.K_w, self.D_w), device=self.device),
            "S_ab": torch.zeros((B, V_SIZE, self.K_w, self.D_w), device=self.device),
            "q_pre": torch.zeros((B, V_SIZE, self.K_w), device=self.device),
            "q_post": torch.zeros((B, V_SIZE, self.K_w), device=self.device),
            "t_osc": torch.zeros((B,), device=self.device),
        }

    @torch.no_grad()
    def _precompute_wave_ops(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        U = torch.stack([torch.linalg.matrix_exp(self.w_c[vi] * self.A4) for vi in range(V_SIZE)], dim=0)
        M_op = self.sponge[None, :, None] * U
        dM_op = self.sponge[None, :, None] * torch.einsum("ij,vjk->vik", self.A4, U)
        a_b = torch.sigmoid(self.a_logit)
        da_b = a_b * (1.0 - a_b)
        return M_op, dM_op, a_b, da_b

    @torch.no_grad()
    def advance_continuous_state(
        self,
        st: dict,
        char_id: torch.Tensor,
        phys4: torch.Tensor,
        track_elig: bool = False,
        wave_ops: tuple | None = None,
    ):
        """Strictly causal continuous-time state step (ZERO BPTT!).
        When `char_id == 0` (silent), language & wave states HOLD persistently (event-driven NTC!).
        When `char_id == C2I[';']` (sentence end), continuous pacemaker `t_osc` syncs smoothly to 0.
        """
        B = char_id.shape[0]
        pf = self.phys_invariants(phys4)  # (B, 7)
        st["h_phys"] = self.dec_p[None, :, None] * st["h_phys"] + (1.0 - self.dec_p[None, :, None]) * pf[:, None, :]

        active = (char_id > 0).float()
        e_ch = self.E_char.detach()[char_id]
        h_new = self.ev_decays[None, :, None] * st["h_lang"] + (1.0 - self.ev_decays[None, :, None]) * e_ch[:, None, :]
        st["h_lang"] = torch.where(active[:, None, None] > 0.5, h_new, st["h_lang"])

        M_op, dM_op, a_b, da_b = self._precompute_wave_ops() if wave_ops is None else wave_ops
        Mt = M_op[char_id]
        at = a_b[char_id]
        h_prev = torch.einsum("k,bkd->bd", self.g0, st["psi"])
        psi_pre = st["psi"] - torch.einsum("b,k,bd->bkd", at, self.g0, h_prev) + torch.einsum("k,bd->bkd", self.g0, self.B_pre[char_id])
        psi_next = torch.bmm(Mt, psi_pre) + torch.einsum("k,bd->bkd", self.g0, self.B_post[char_id])
        st["psi"] = torch.where(active[:, None, None] > 0.5, psi_next, st["psi"])

        elig = None
        if track_elig:
            dMt = dM_op[char_id]
            oh = F.one_hot(char_id, V_SIZE).float()
            gamma_w = 0.95

            hS = torch.einsum("k,bvkd->bvd", self.g0, st["S_wc"])
            Sw_n = gamma_w * torch.einsum("bij,bvjd->bvid", Mt, st["S_wc"] - torch.einsum("b,k,bvd->bvkd", at, self.g0, hS))
            Sw_n.add_(torch.einsum("bv,bkd->bvkd", oh, torch.bmm(dMt, psi_pre)))
            st["S_wc"] = torch.where(active[:, None, None, None] > 0.5, Sw_n, st["S_wc"])

            hA = torch.einsum("k,bvkd->bvd", self.g0, st["S_ab"])
            Mg0 = torch.einsum("bij,j->bi", Mt, self.g0)
            Sa_n = gamma_w * torch.einsum("bij,bvjd->bvid", Mt, st["S_ab"] - torch.einsum("b,k,bvd->bvkd", at, self.g0, hA))
            Sa_n.sub_(torch.einsum("bv,b,bk,bd->bvkd", oh, da_b[char_id], Mg0, h_prev))
            st["S_ab"] = torch.where(active[:, None, None, None] > 0.5, Sa_n, st["S_ab"])

            hQp = torch.einsum("k,bvk->bv", self.g0, st["q_pre"])
            Qp_n = gamma_w * torch.einsum("bij,bvj->bvi", Mt, st["q_pre"] - torch.einsum("b,k,bv->bvk", at, self.g0, hQp))
            Qp_n.add_(torch.einsum("bv,bk->bvk", oh, Mg0))
            st["q_pre"] = torch.where(active[:, None, None] > 0.5, Qp_n, st["q_pre"])

            hQo = torch.einsum("k,bvk->bv", self.g0, st["q_post"])
            Qo_n = gamma_w * torch.einsum("bij,bvj->bvi", Mt, st["q_post"] - torch.einsum("b,k,bv->bvk", at, self.g0, hQo))
            Qo_n.add_(torch.einsum("bv,k->bvk", oh, self.g0))
            st["q_post"] = torch.where(active[:, None, None] > 0.5, Qo_n, st["q_post"])

            elig = (
                torch.einsum("tk,bvkd->bvtd", self.tap_g, st["S_wc"]),
                torch.einsum("tk,bvkd->bvtd", self.tap_g, st["S_ab"]),
                torch.einsum("tk,bvk->bvt", self.tap_g, st["q_pre"]),
                torch.einsum("tk,bvk->bvt", self.tap_g, st["q_post"]),
            )

        is_semi = (char_id == C2I[";"])
        st["t_osc"] = torch.where(is_semi, torch.zeros_like(st["t_osc"]), st["t_osc"] + (1.0 - active) * self.dt)
        osc = torch.stack([torch.cos(2.2 * st["t_osc"]), torch.sin(2.2 * st["t_osc"])], dim=-1)

        w_taps = torch.einsum("tk,bkd->btd", self.tap_g, st["psi"]).reshape(B, -1)
        return pf, st["h_phys"].reshape(B, -1).clone(), st["h_lang"].reshape(B, -1).clone(), w_taps, osc, elig

    def forward_spatial(self, pf: torch.Tensor, hp: torch.Tensor, hl: torch.Tensor, wt: torch.Tensor, osc: torch.Tensor):
        z = torch.cat([pf, hp, hl, wt, osc], dim=-1)
        h1 = F.gelu(self.ln1(self.fc1(z)))
        h2 = F.gelu(self.ln2(self.fc2(h1)))
        return self.head_force(h2), self.head_char(h2)

    def train_joint(self, n_iters: int = 380, batch_size: int = 48, seed: int = 0) -> float:
        """Jointly train ONE unified continuous SORC continuum on BOTH Language->Physics &
        Physics->Language across ONLY the 12 SEEN combinations (ZERO BPTT!)."""
        t0 = time.time()
        rng = np.random.default_rng(seed)
        opt = torch.optim.Adam(self.spatial_params, lr=0.004, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters)

        for it in range(n_iters):
            # Sample half batch Language->Physics control episodes, half batch Physics->Language narration episodes
            # STRICTLY from SEEN_PAIRS (4 combinations held out completely!)
            B_c = batch_size // 2
            B_n = batch_size - B_c

            # --- 1. Control batch ---
            c_eps = [generate_control_episode(*SEEN_PAIRS[rng.integers(len(SEEN_PAIRS))], rng, n_phys=70) for _ in range(B_c)]
            Lc_max = max(len(ep[0]) for ep in c_eps)
            ch_c = torch.zeros((B_c, Lc_max), device=self.device, dtype=torch.long)
            ph_c = torch.zeros((B_c, Lc_max, 4), device=self.device)
            ur_c = torch.zeros((B_c, Lc_max, 2), device=self.device)
            mk_c = torch.zeros((B_c, Lc_max), device=self.device)
            for b, (cc, pp, uu, _, lcmd) in enumerate(c_eps):
                L = len(cc)
                ch_c[b, :L] = torch.tensor(cc, device=self.device)
                ph_c[b, :L] = torch.tensor(pp, device=self.device)
                ur_c[b, :L] = torch.tensor(uu, device=self.device)
                mk_c[b, lcmd:L] = 1.0  # supervise continuous force during physical execution phase!

            # --- 2. Narration batch ---
            n_eps = [generate_narration_episode(*SEEN_PAIRS[rng.integers(len(SEEN_PAIRS))], rng, n_obs=60) for _ in range(B_n)]
            Ln_max = max(len(ep[0]) for ep in n_eps)
            ch_n = torch.zeros((B_n, Ln_max), device=self.device, dtype=torch.long)
            ph_n = torch.zeros((B_n, Ln_max, 4), device=self.device)
            tg_n = torch.full((B_n, Ln_max), -100, device=self.device, dtype=torch.long)
            for b, (ci, pp, ct, _, _) in enumerate(n_eps):
                L = len(ci)
                ch_n[b, :L] = torch.tensor(ci, device=self.device)
                ph_n[b, :L] = torch.tensor(pp, device=self.device)
                tg_n[b, :L] = torch.tensor(ct, device=self.device)

            # Rollout strictly detached continuous states (ZERO temporal BPTT!)
            w_ops = self._precompute_wave_ops()
            st_c = self.init_state(B_c)
            pfs_c, hps_c, hls_c, wts_c, oscs_c, eligs_c = [], [], [], [], [], []
            track_w = (it % 2 == 0)
            for t in range(Lc_max):
                pf, hp, hl, wt, osc, el = self.advance_continuous_state(st_c, ch_c[:, t], ph_c[:, t], track_elig=track_w, wave_ops=w_ops)
                pfs_c.append(pf); hps_c.append(hp); hls_c.append(hl); wts_c.append(wt); oscs_c.append(osc)
                if track_w:
                    eligs_c.append(el)

            st_n = self.init_state(B_n)
            pfs_n, hps_n, hls_n, wts_n, oscs_n = [], [], [], [], []
            for t in range(Ln_max):
                pf, hp, hl, wt, osc, _ = self.advance_continuous_state(st_n, ch_n[:, t], ph_n[:, t], track_elig=False, wave_ops=w_ops)
                pfs_n.append(pf); hps_n.append(hp); hls_n.append(hl); wts_n.append(wt); oscs_n.append(osc)

            # Instantaneous spatial update (ZERO temporal BPTT!)
            opt.zero_grad()
            wt_c_t = torch.stack(wts_c, dim=1).detach().requires_grad_(track_w)
            # Note: also let E_char learn from instantaneous current char on narration & command!
            # Add current char embedding into hl[:, :, :D_emb] cleanly so E_char receives direct instantaneous grad!
            hl_c_t = torch.stack(hls_c, dim=1).detach()
            hl_n_t = torch.stack(hls_n, dim=1).detach()
            # Replace slot 0 (decay=0.0 instantaneous char embedding) with differentiable E_char[char] when active!
            e_c_now = self.E_char[ch_c] * (ch_c > 0).float().unsqueeze(-1)
            hl_c_diff = torch.cat([torch.where((ch_c > 0).unsqueeze(-1), e_c_now, hl_c_t[:, :, : self.D_emb]), hl_c_t[:, :, self.D_emb :]], dim=-1)
            e_n_now = self.E_char[ch_n] * (ch_n > 0).float().unsqueeze(-1)
            hl_n_diff = torch.cat([torch.where((ch_n > 0).unsqueeze(-1), e_n_now, hl_n_t[:, :, : self.D_emb]), hl_n_t[:, :, self.D_emb :]], dim=-1)

            u_pred_c, _ = self.forward_spatial(torch.stack(pfs_c, 1), torch.stack(hps_c, 1), hl_c_diff, wt_c_t, torch.stack(oscs_c, 1))
            _, log_n = self.forward_spatial(torch.stack(pfs_n, 1), torch.stack(hps_n, 1), hl_n_diff, torch.stack(wts_n, 1), torch.stack(oscs_n, 1))

            loss_ctrl = (((u_pred_c - ur_c) ** 2).mean(dim=-1) * mk_c).sum() / torch.clamp(mk_c.sum(), min=1.0)
            loss_nar = F.cross_entropy(log_n.reshape(-1, V_SIZE), tg_n.reshape(-1), ignore_index=-100)
            loss = loss_ctrl + 1.2 * loss_nar
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.spatial_params, 3.0)
            opt.step()
            sched.step()

            # Forward-only causal Traveling-Wave update from instantaneous gradient dL/d(wt_c_t)
            if track_w and wt_c_t.grad is not None:
                with torch.no_grad():
                    dw_all = wt_c_t.grad.reshape(B_c, Lc_max, 3, self.D_w)
                    g_wc = torch.zeros_like(self.w_c)
                    g_ab = torch.zeros_like(self.a_logit)
                    g_bp = torch.zeros_like(self.B_pre)
                    g_bo = torch.zeros_like(self.B_post)
                    for t in range(Lc_max):
                        dw = dw_all[:, t]
                        Sw, Sa, Qp, Qo = eligs_c[t]
                        g_wc.add_(torch.einsum("btd,bvtd->v", dw, Sw))
                        g_ab.add_(torch.einsum("btd,bvtd->v", dw, Sa))
                        g_bp.add_(torch.einsum("bvt,btd->vd", Qp, dw))
                        g_bo.add_(torch.einsum("bvt,btd->vd", Qo, dw))
                    g_wc.add_(2e-3 * self.w_c)
                    self._adam_wave([g_wc, g_ab, g_bp, g_bo], lr=0.015 if it < 260 else 0.005)

        return time.time() - t0

    @torch.no_grad()
    def eval_closed_loop_control(self, pairs: list[tuple[str, str]], trials_per_pair: int = 8, seed: int = 999) -> dict:
        """True closed-loop autonomous 2D physics control driven ONLY by character-by-character English!"""
        rng = np.random.default_rng(seed)
        w_ops = self._precompute_wave_ops()
        pos_mses = []
        successes = 0
        total = 0
        for direction, behavior in pairs:
            cmd_ids = encode_text(f"go {direction} and {behavior};")
            for _ in range(trials_per_pair):
                st = self.init_state(1)
                p = rng.normal(0.0, 0.25, size=2)
                v = rng.normal(0.0, 0.15, size=2)
                # Phase 1: feed English command char-by-char
                for cid in cmd_ids:
                    ph4 = torch.tensor([[p[0], p[1], v[0], v[1]]], device=self.device, dtype=torch.float32)
                    self.advance_continuous_state(st, torch.tensor([cid], device=self.device, dtype=torch.long), ph4, wave_ops=w_ops)
                    p, v = step_physics_2d(p, v, -0.5 * v, dt=self.dt)
                # Phase 2: 80 steps (4.0s) CLOSED-LOOP autonomous physics control (char = 0)
                errs = []
                for step_i in range(80):
                    ph4 = torch.tensor([[p[0], p[1], v[0], v[1]]], device=self.device, dtype=torch.float32)
                    pf, hp, hl, wt, osc, _ = self.advance_continuous_state(st, torch.zeros(1, device=self.device, dtype=torch.long), ph4, wave_ops=w_ops)
                    u_pred, _ = self.forward_spatial(pf, hp, hl, wt, osc)
                    u_np = u_pred[0].cpu().numpy().astype(np.float64)
                    p_ref, _ = reference_target_and_force(direction, behavior, p, v, step_i * self.dt)
                    if step_i >= 35:
                        errs.append(float(np.mean((p - p_ref) ** 2)))
                    p, v = step_physics_2d(p, v, u_np, dt=self.dt)
                ep_mse = float(np.mean(errs))
                pos_mses.append(ep_mse)
                if ep_mse < 0.04:
                    successes += 1
                total += 1
        return {"pos_mse": float(np.mean(pos_mses)), "success_rate": successes / max(total, 1)}

    @torch.no_grad()
    def eval_physics_to_language(self, pairs: list[tuple[str, str]], trials_per_pair: int = 8, seed: int = 1234) -> dict:
        """Autoregressive character-by-character English narration from pure 2D physics trajectory!"""
        rng = np.random.default_rng(seed)
        w_ops = self._precompute_wave_ops()
        exact_hits, dir_hits, beh_hits, total = 0, 0, 0, 0
        samples = []
        prompt_ids = encode_text("state:")

        for direction, behavior in pairs:
            tgt_str = f"{direction} {behavior};"
            for tr_i in range(trials_per_pair):
                st = self.init_state(1)
                p = rng.normal(0.0, 0.30, size=2)
                v = rng.normal(0.0, 0.15, size=2)
                phase0 = float(rng.uniform(0.0, 2.0 * math.pi))
                # Phase 1: observe 65 steps of pure continuous physics (char = 0)
                for step_i in range(65):
                    ph4 = torch.tensor([[p[0], p[1], v[0], v[1]]], device=self.device, dtype=torch.float32)
                    self.advance_continuous_state(st, torch.zeros(1, device=self.device, dtype=torch.long), ph4, wave_ops=w_ops)
                    _, u_ref = reference_target_and_force(direction, behavior, p, v, phase0 + step_i * self.dt)
                    p, v = step_physics_2d(p, v, u_ref, dt=self.dt)
                # Phase 2: feed prompt "state:" char-by-char
                t_cur = 65
                logits = None
                for cid in prompt_ids:
                    ph4 = torch.tensor([[p[0], p[1], v[0], v[1]]], device=self.device, dtype=torch.float32)
                    pf, hp, hl, wt, osc, _ = self.advance_continuous_state(st, torch.tensor([cid], device=self.device, dtype=torch.long), ph4, wave_ops=w_ops)
                    _, logits = self.forward_spatial(pf, hp, hl, wt, osc)
                    _, u_ref = reference_target_and_force(direction, behavior, p, v, phase0 + t_cur * self.dt)
                    p, v = step_physics_2d(p, v, u_ref, dt=self.dt)
                    t_cur += 1
                # Phase 3: autoregressive greedy character generation up to ';'
                gen_ids = []
                for _ in range(20):
                    next_c = int(logits[0, 1:].argmax().item()) + 1  # exclude <sil>
                    gen_ids.append(next_c)
                    if next_c == C2I[";"]:
                        break
                    ph4 = torch.tensor([[p[0], p[1], v[0], v[1]]], device=self.device, dtype=torch.float32)
                    pf, hp, hl, wt, osc, _ = self.advance_continuous_state(st, torch.tensor([next_c], device=self.device, dtype=torch.long), ph4, wave_ops=w_ops)
                    _, logits = self.forward_spatial(pf, hp, hl, wt, osc)
                    _, u_ref = reference_target_and_force(direction, behavior, p, v, phase0 + t_cur * self.dt)
                    p, v = step_physics_2d(p, v, u_ref, dt=self.dt)
                    t_cur += 1
                gen_str = decode_text(gen_ids)
                if gen_str == tgt_str:
                    exact_hits += 1
                if direction in gen_str:
                    dir_hits += 1
                if behavior in gen_str:
                    beh_hits += 1
                if tr_i == 0:
                    samples.append({"true": tgt_str, "gen": gen_str})
                total += 1
        return {
            "exact_acc": exact_hits / max(total, 1),
            "dir_acc": dir_hits / max(total, 1),
            "beh_acc": beh_hits / max(total, 1),
            "samples": samples,
        }

    @torch.no_grad()
    def eval_midflight_switch(self, seed: int = 2026) -> dict:
        """Unbroken single trajectory (ZERO reset!):
          1. 'go north and hold;' -> hold north for 65 steps
          2. Mid-flight inject 'go south and orbit;' (unbroken physical + internal state!) -> orbit south 80 steps
          3. Mid-flight inject UNSEEN 'go north and orbit;' -> orbit north 80 steps!
        """
        w_ops = self._precompute_wave_ops()
        st = self.init_state(1)
        p = np.array([0.0, 0.0], dtype=np.float64)
        v = np.array([0.0, 0.0], dtype=np.float64)

        stages = [("north", "hold", 65), ("south", "orbit", 80), ("north", "orbit", 80)]
        stage_mses = {}
        for idx_s, (d, b, n_exec) in enumerate(stages):
            for cid in encode_text(f"go {d} and {b};"):
                ph4 = torch.tensor([[p[0], p[1], v[0], v[1]]], device=self.device, dtype=torch.float32)
                self.advance_continuous_state(st, torch.tensor([cid], device=self.device, dtype=torch.long), ph4, wave_ops=w_ops)
                p, v = step_physics_2d(p, v, -0.5 * v, dt=self.dt)
            errs = []
            for step_i in range(n_exec):
                ph4 = torch.tensor([[p[0], p[1], v[0], v[1]]], device=self.device, dtype=torch.float32)
                pf, hp, hl, wt, osc, _ = self.advance_continuous_state(st, torch.zeros(1, device=self.device, dtype=torch.long), ph4, wave_ops=w_ops)
                u_pred, _ = self.forward_spatial(pf, hp, hl, wt, osc)
                p_ref, _ = reference_target_and_force(d, b, p, v, step_i * self.dt)
                if step_i >= 35:
                    errs.append(float(np.mean((p - p_ref) ** 2)))
                p, v = step_physics_2d(p, v, u_pred[0].cpu().numpy().astype(np.float64), dt=self.dt)
            stage_mses[f"stage{idx_s + 1}_{d}_{b}"] = float(np.mean(errs))
        return stage_mses


# ============================================================================
# Fair BPTT GRU-128 Baseline on the Exact Same 12 Seen / 4 Held-Out Split
# ============================================================================

class CrossModalGRU(nn.Module):
    def __init__(self, device: torch.device, hidden: int = 128, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.device = device
        self.emb = nn.Embedding(V_SIZE, 32).to(device)
        # Same 7D kinematic invariants + 32D char emb + 2D oscillator = 41D
        self.gru = nn.GRU(7 + 32 + 2, hidden, batch_first=True).to(device)
        self.head_force = nn.Linear(hidden, 2).to(device)
        self.head_char = nn.Linear(hidden, V_SIZE).to(device)

    def forward(self, ch: torch.Tensor, ph4: torch.Tensor, osc: torch.Tensor, h0=None):
        pf = CrossModalSORC.phys_invariants(ph4)
        x = torch.cat([pf, self.emb(ch), osc], dim=-1)
        out, hn = self.gru(x, h0)
        return self.head_force(out), self.head_char(out), hn


def train_and_eval_gru(device: torch.device, seed: int = 0) -> dict:
    gru = CrossModalGRU(device, hidden=128, seed=seed)
    opt = torch.optim.Adam(gru.parameters(), lr=0.004)
    rng = np.random.default_rng(seed)
    dt = 0.05

    t0 = time.time()
    for _ in range(380):
        B_c, B_n = 24, 24
        c_eps = [generate_control_episode(*SEEN_PAIRS[rng.integers(len(SEEN_PAIRS))], rng, n_phys=70) for _ in range(B_c)]
        Lc = max(len(ep[0]) for ep in c_eps)
        ch_c = torch.zeros((B_c, Lc), device=device, dtype=torch.long)
        ph_c = torch.zeros((B_c, Lc, 4), device=device)
        ur_c = torch.zeros((B_c, Lc, 2), device=device)
        mk_c = torch.zeros((B_c, Lc), device=device)
        os_c = torch.zeros((B_c, Lc, 2), device=device)
        for b, (cc, pp, uu, _, lcmd) in enumerate(c_eps):
            L = len(cc)
            ch_c[b, :L] = torch.tensor(cc, device=device)
            ph_c[b, :L] = torch.tensor(pp, device=device)
            ur_c[b, :L] = torch.tensor(uu, device=device)
            mk_c[b, lcmd:L] = 1.0
            ts = torch.arange(L - lcmd, device=device, dtype=torch.float32) * dt
            os_c[b, lcmd:L, 0] = torch.cos(2.2 * ts)
            os_c[b, lcmd:L, 1] = torch.sin(2.2 * ts)

        n_eps = [generate_narration_episode(*SEEN_PAIRS[rng.integers(len(SEEN_PAIRS))], rng, n_obs=60) for _ in range(B_n)]
        Ln = max(len(ep[0]) for ep in n_eps)
        ch_n = torch.zeros((B_n, Ln), device=device, dtype=torch.long)
        ph_n = torch.zeros((B_n, Ln, 4), device=device)
        tg_n = torch.full((B_n, Ln), -100, device=device, dtype=torch.long)
        os_n = torch.zeros((B_n, Ln, 2), device=device)
        for b, (ci, pp, ct, _, _) in enumerate(n_eps):
            L = len(ci)
            ch_n[b, :L] = torch.tensor(ci, device=device)
            ph_n[b, :L] = torch.tensor(pp, device=device)
            tg_n[b, :L] = torch.tensor(ct, device=device)

        opt.zero_grad()
        up, _, _ = gru(ch_c, ph_c, os_c)
        _, ln, _ = gru(ch_n, ph_n, os_n)
        l_ctrl = (((up - ur_c) ** 2).mean(-1) * mk_c).sum() / torch.clamp(mk_c.sum(), min=1.0)
        l_nar = F.cross_entropy(ln.reshape(-1, V_SIZE), tg_n.reshape(-1), ignore_index=-100)
        (l_ctrl + 1.2 * l_nar).backward()
        torch.nn.utils.clip_grad_norm_(gru.parameters(), 3.0)
        opt.step()
    wall = time.time() - t0

    @torch.no_grad()
    def ev_ctrl(pairs, seed_e):
        r = np.random.default_rng(seed_e)
        mses, succ, tot = [], 0, 0
        for d, b in pairs:
            cids = encode_text(f"go {d} and {b};")
            for _ in range(8):
                h = None
                p, v = r.normal(0, 0.25, 2), r.normal(0, 0.15, 2)
                for cid in cids:
                    _, _, h = gru(
                        torch.tensor([[cid]], device=device),
                        torch.tensor([[[p[0], p[1], v[0], v[1]]]], device=device, dtype=torch.float32),
                        torch.zeros((1, 1, 2), device=device),
                        h,
                    )
                    p, v = step_physics_2d(p, v, -0.5 * v, dt)
                errs = []
                for s_i in range(80):
                    osc = torch.tensor([[[math.cos(2.2 * s_i * dt), math.sin(2.2 * s_i * dt)]]], device=device, dtype=torch.float32)
                    up, _, h = gru(
                        torch.zeros((1, 1), device=device, dtype=torch.long),
                        torch.tensor([[[p[0], p[1], v[0], v[1]]]], device=device, dtype=torch.float32),
                        osc,
                        h,
                    )
                    p_ref, _ = reference_target_and_force(d, b, p, v, s_i * dt)
                    if s_i >= 35:
                        errs.append(float(np.mean((p - p_ref) ** 2)))
                    p, v = step_physics_2d(p, v, up[0, 0].cpu().numpy().astype(np.float64), dt)
                em = float(np.mean(errs))
                mses.append(em)
                if em < 0.04:
                    succ += 1
                tot += 1
        return {"pos_mse": float(np.mean(mses)), "success_rate": succ / max(tot, 1)}

    @torch.no_grad()
    def ev_nar(pairs, seed_e):
        r = np.random.default_rng(seed_e)
        ex, tot = 0, 0
        pids = encode_text("state:")
        for d, b in pairs:
            tgt = f"{d} {b};"
            for _ in range(8):
                h = None
                p, v = r.normal(0, 0.30, 2), r.normal(0, 0.15, 2)
                ph0 = float(r.uniform(0, 2 * math.pi))
                for s_i in range(65):
                    _, _, h = gru(torch.zeros((1, 1), device=device, dtype=torch.long), torch.tensor([[[p[0], p[1], v[0], v[1]]]], device=device, dtype=torch.float32), torch.zeros((1, 1, 2), device=device), h)
                    _, ur = reference_target_and_force(d, b, p, v, ph0 + s_i * dt)
                    p, v = step_physics_2d(p, v, ur, dt)
                t_c = 65
                for cid in pids:
                    _, lg, h = gru(torch.tensor([[cid]], device=device), torch.tensor([[[p[0], p[1], v[0], v[1]]]], device=device, dtype=torch.float32), torch.zeros((1, 1, 2), device=device), h)
                    _, ur = reference_target_and_force(d, b, p, v, ph0 + t_c * dt)
                    p, v = step_physics_2d(p, v, ur, dt)
                    t_c += 1
                gids = []
                for _ in range(20):
                    nc = int(lg[0, 0, 1:].argmax().item()) + 1
                    gids.append(nc)
                    if nc == C2I[";"]:
                        break
                    _, lg, h = gru(torch.tensor([[nc]], device=device), torch.tensor([[[p[0], p[1], v[0], v[1]]]], device=device, dtype=torch.float32), torch.zeros((1, 1, 2), device=device), h)
                    _, ur = reference_target_and_force(d, b, p, v, ph0 + t_c * dt)
                    p, v = step_physics_2d(p, v, ur, dt)
                    t_c += 1
                if decode_text(gids) == tgt:
                    ex += 1
                tot += 1
        return {"exact_acc": ex / max(tot, 1)}

    return {
        "wall_s": wall,
        "ctrl_seen": ev_ctrl(SEEN_PAIRS, 999),
        "ctrl_unseen": ev_ctrl(UNSEEN_PAIRS, 1001),
        "nar_seen": ev_nar(SEEN_PAIRS, 1234),
        "nar_unseen": ev_nar(UNSEEN_PAIRS, 1235),
    }


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", dev, flush=True)
    print(f"Seen combinations: {len(SEEN_PAIRS)} | Strictly Held-Out Unseen combinations: {UNSEEN_PAIRS}", flush=True)

    seeds = [0, 1, 2]
    sorc_runs = []
    gru_runs = []

    for s in seeds:
        mod = CrossModalSORC(device=dev, seed=s)
        w = mod.train_joint(n_iters=380, batch_size=48, seed=s)
        cs = mod.eval_closed_loop_control(SEEN_PAIRS, trials_per_pair=8, seed=999 + s)
        cu = mod.eval_closed_loop_control(UNSEEN_PAIRS, trials_per_pair=12, seed=1099 + s)
        ns = mod.eval_physics_to_language(SEEN_PAIRS, trials_per_pair=8, seed=1234 + s)
        nu = mod.eval_physics_to_language(UNSEEN_PAIRS, trials_per_pair=12, seed=1334 + s)
        sw = mod.eval_midflight_switch(seed=2026 + s)
        sorc_runs.append({"seed": s, "wall_s": w, "ctrl_seen": cs, "ctrl_unseen": cu, "nar_seen": ns, "nar_unseen": nu, "midflight_switch": sw})
        print(
            f"[P15 SORC 0-BPTT seed={s}] ({w:.1f}s) | Ctrl Seen: {cs['pos_mse']:.4f} ({cs['success_rate']:.2f}) | "
            f"Ctrl UNSEEN: {cu['pos_mse']:.4f} ({cu['success_rate']:.2f}) | "
            f"Nar Seen: {ns['exact_acc']:.3f} | Nar UNSEEN: {nu['exact_acc']:.3f} | Switch: {[round(v,4) for v in sw.values()]}",
            flush=True,
        )
        if s == 0:
            print("   Unseen narration samples (seed 0):", nu["samples"], flush=True)

        gr = train_and_eval_gru(dev, seed=s)
        gru_runs.append(gr)
        print(
            f"[P15 GRU-128 BPTT seed={s}] ({gr['wall_s']:.1f}s) | Ctrl Seen: {gr['ctrl_seen']['pos_mse']:.4f} ({gr['ctrl_seen']['success_rate']:.2f}) | "
            f"Ctrl UNSEEN: {gr['ctrl_unseen']['pos_mse']:.4f} ({gr['ctrl_unseen']['success_rate']:.2f}) | "
            f"Nar Seen: {gr['nar_seen']['exact_acc']:.3f} | Nar UNSEEN: {gr['nar_unseen']['exact_acc']:.3f}",
            flush=True,
        )

    def agg(runs, k1, k2):
        return float(np.mean([r[k1][k2] for r in runs]))

    sorc_sum = {
        "ctrl_seen_mse": agg(sorc_runs, "ctrl_seen", "pos_mse"),
        "ctrl_seen_succ": agg(sorc_runs, "ctrl_seen", "success_rate"),
        "ctrl_unseen_mse": agg(sorc_runs, "ctrl_unseen", "pos_mse"),
        "ctrl_unseen_succ": agg(sorc_runs, "ctrl_unseen", "success_rate"),
        "nar_seen_exact": agg(sorc_runs, "nar_seen", "exact_acc"),
        "nar_unseen_exact": agg(sorc_runs, "nar_unseen", "exact_acc"),
        "midflight_unseen_stage3_mse": float(np.mean([r["midflight_switch"]["stage3_north_orbit"] for r in sorc_runs])),
    }
    gru_sum = {
        "ctrl_seen_mse": agg(gru_runs, "ctrl_seen", "pos_mse"),
        "ctrl_seen_succ": agg(gru_runs, "ctrl_seen", "success_rate"),
        "ctrl_unseen_mse": agg(gru_runs, "ctrl_unseen", "pos_mse"),
        "ctrl_unseen_succ": agg(gru_runs, "ctrl_unseen", "success_rate"),
        "nar_seen_exact": agg(gru_runs, "nar_seen", "exact_acc"),
        "nar_unseen_exact": agg(gru_runs, "nar_unseen", "exact_acc"),
    }

    print("[P15 3-SEED SUMMARY SORC (0-BPTT)]:", json.dumps({k: round(v, 4) for k, v in sorc_sum.items()}), flush=True)
    print("[P15 3-SEED SUMMARY GRU  (BPTT)  ]:", json.dumps({k: round(v, 4) for k, v in gru_sum.items()}), flush=True)

    verdict = {
        "sorc_seen_control_over_95pct": sorc_sum["ctrl_seen_succ"] >= 0.95,
        "sorc_unseen_zeroshot_compositional_control_over_85pct": sorc_sum["ctrl_unseen_succ"] >= 0.85,
        "sorc_seen_narration_over_95pct": sorc_sum["nar_seen_exact"] >= 0.95,
        "sorc_unseen_zeroshot_compositional_narration_over_85pct": sorc_sum["nar_unseen_exact"] >= 0.85,
        "sorc_unbroken_midflight_switch_to_unseen_command": sorc_sum["midflight_unseen_stage3_mse"] < 0.05,
        "sorc_zeroshot_beats_or_matches_bptt_gru": (
            sorc_sum["ctrl_unseen_succ"] >= gru_sum["ctrl_unseen_succ"] - 0.05
            and sorc_sum["nar_unseen_exact"] >= gru_sum["nar_unseen_exact"] - 0.05
        ),
    }
    verdict["ALL_PASS"] = all(verdict.values())

    res = {
        "meta": {"script": __file__, "device": str(dev), "wall": time.time() - t0, "seen_pairs": SEEN_PAIRS, "unseen_pairs": UNSEEN_PAIRS},
        "sorc_summary": sorc_sum,
        "gru_summary": gru_sum,
        "sorc_runs": sorc_runs,
        "gru_runs": gru_runs,
        "verdict": verdict,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("VERDICT:", json.dumps(verdict, ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
