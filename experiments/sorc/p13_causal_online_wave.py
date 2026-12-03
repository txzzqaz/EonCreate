#!/usr/bin/env python3
"""P13: 100% Causal Forward-Only Online Learning of Traveling-Wave PDE (ZERO BPTT / ZERO Autograd!).

Replaces P10's BPTT with **Exact Forward-Mode Local Spatial Eligibility Traces** derived directly
from the unitary continuous advection PDE `d psi / dt = c(u) * A4 @ psi`:
  - Because the advection PDE is linear in `psi`, exact forward sensitivities propagate along
    the SAME local PDE operator `U_t = exp(w_c[u_t] * A4)` in O(1) memory (ZERO stored history!):
      * Velocity trace:      S_wc[v] <- gamma * U_t @ S_wc[v] + I(v == u_t) * (A4 @ U_t @ psi_pre)
      * Pre-jump rank-1:     q_pre[v] <- gamma * U_t @ q_pre[v] + I(v == u_t) * (U_t @ g0)
      * Post-jump rank-1:    q_post[v] <- gamma * U_t @ q_post[v] + I(v == u_t) * g0
  - Every single weight update uses ONLY the instantaneous boundary error `err_t` and current
    forward traces (`S_wc, q_pre, q_post`) — ZERO backward pass, ZERO autograd graph!

Tests (3 seeds each, CUDA GPU):
  1. Non-Abelian Dyck-2 (V=4) trained on L=24 with ZERO BPTT -> zero-shot extrapolation to L=20..320!
  2. Non-Abelian Dyck-3 (V=6) trained on L=24 with ZERO BPTT -> zero-shot extrapolation to L=20..320!
  3. **Unbroken Infinite-Stream Test**: concatenate valid Dyck-2 words into ONE continuous unbroken
     stream (ZERO resets between words!) with strictly online causal updates!
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.abspath("src"))
sys.path.insert(0, os.path.abspath("experiments/sorc"))

from p10_traveling_wave_dyck import gen_dyck_k, gen_dyck_k_hard_neg, build_local_skew_operator

OUT = os.environ.get("P13_OUT", "experiments/sorc/results_p13_causal_online_wave.json")


class CausalOnlineTravelingWave:
    """100% forward-only causal online Traveling-Wave PDE learner (ZERO BPTT / ZERO autograd)."""

    def __init__(self, V: int, K: int = 96, D: int = 4, gamma: float = 0.99, device: torch.device = torch.device("cpu"), seed: int = 0) -> None:
        self.V = V
        self.K = K
        self.D = D
        self.gamma = gamma
        self.device = device
        self.A4, self.g0 = build_local_skew_operator(K, device, dtype=torch.float32)

        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.w_c = (torch.randn(V, generator=gen) * 0.15).to(device)
        self.B_pre = (torch.randn((V, D), generator=gen) * 0.20).to(device)
        self.B_post = (torch.randn((V, D), generator=gen) * 0.20).to(device)
        self.W_read = (torch.randn((V, D), generator=gen) * 0.20).to(device)
        self.b_read = torch.zeros(V, device=device)

        self.params = [self.w_c, self.B_pre, self.B_post, self.W_read, self.b_read]
        self.m_adam = [torch.zeros_like(p) for p in self.params]
        self.v_adam = [torch.zeros_like(p) for p in self.params]
        self.step_count = 0

    def _adam_update(self, grads: list[torch.Tensor], lr: float = 0.03) -> None:
        self.step_count += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - b1 ** self.step_count
        bc2 = 1.0 - b2 ** self.step_count
        for p, g, m, v in zip(self.params, grads, self.m_adam, self.v_adam):
            gn = g.norm()
            if gn > 3.0:
                g = g * (3.0 / gn)
            m.mul_(b1).add_(g, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
            p.sub_(lr * (m / bc1) / (torch.sqrt(v / bc2) + eps))

    @torch.no_grad()
    def train_chunk_causal(
        self,
        seqs: torch.Tensor,
        lr: float = 0.03,
        carry_state: tuple | None = None,
    ) -> tuple[float, tuple]:
        """Strictly forward-only causal training on chunk `seqs: (B, L)` with ZERO autograd!"""
        B, L = seqs.shape
        V, K, D = self.V, self.K, self.D

        U = torch.stack([torch.linalg.matrix_exp(self.w_c[v] * self.A4) for v in range(V)], dim=0)
        dU = torch.einsum("ij,vjk->vik", self.A4, U)

        if carry_state is None:
            psi = torch.zeros((B, K, D), device=self.device)
            S_wc = torch.zeros((B, V, K, D), device=self.device)
            q_pre = torch.zeros((B, V, K), device=self.device)
            q_post = torch.zeros((B, V, K), device=self.device)
        else:
            psi, S_wc, q_pre, q_post = carry_state

        g_wc = torch.zeros_like(self.w_c)
        g_bpre = torch.zeros_like(self.B_pre)
        g_bpost = torch.zeros_like(self.B_post)
        g_wread = torch.zeros_like(self.W_read)
        g_bread = torch.zeros_like(self.b_read)
        loss_sum = 0.0

        for t in range(L):
            u_t = seqs[:, t]
            h_t = torch.einsum("k,bkd->bd", self.g0, psi)
            logits = h_t @ self.W_read.T + self.b_read
            probs = F.softmax(logits, dim=-1)
            loss_sum += float(F.cross_entropy(logits, u_t).item())
            err = (probs - F.one_hot(u_t, V).float()) / (B * L)

            # Instant local gradients
            g_wread.add_(err.T @ h_t)
            g_bread.add_(err.sum(dim=0))
            delta_h = err @ self.W_read

            # Forward-mode causal gradients via current eligibility traces ONLY
            d_h_wc = torch.einsum("k,bvkd->bvd", self.g0, S_wc)
            g_wc.add_(torch.einsum("bd,bvd->v", delta_h, d_h_wc))
            c_pre = torch.einsum("k,bvk->bv", self.g0, q_pre)
            c_post = torch.einsum("k,bvk->bv", self.g0, q_post)
            g_bpre.add_(torch.einsum("bv,bd->vd", c_pre, delta_h))
            g_bpost.add_(torch.einsum("bv,bd->vd", c_post, delta_h))

            # Advance continuous PDE state + forward eligibility traces
            U_t = U[u_t]
            dU_t = dU[u_t]
            psi_pre = psi + torch.einsum("k,bd->bkd", self.g0, self.B_pre[u_t])
            psi = torch.bmm(U_t, psi_pre) + torch.einsum("k,bd->bkd", self.g0, self.B_post[u_t])

            one_hot_u = F.one_hot(u_t, V).float()
            S_wc = self.gamma * torch.einsum("bij,bvjd->bvid", U_t, S_wc)
            S_wc.add_(torch.einsum("bv,bkd->bvkd", one_hot_u, torch.bmm(dU_t, psi_pre)))

            q_pre = self.gamma * torch.einsum("bij,bvj->bvi", U_t, q_pre)
            q_pre.add_(torch.einsum("bv,bk->bvk", one_hot_u, torch.einsum("bij,j->bi", U_t, self.g0)))

            q_post = self.gamma * torch.einsum("bij,bvj->bvi", U_t, q_post)
            q_post.add_(torch.einsum("bv,k->bvk", one_hot_u, self.g0))

        g_wc.add_(1.5e-3 * self.w_c)
        self._adam_update([g_wc, g_bpre, g_bpost, g_wread, g_bread], lr=lr)
        return loss_sum / L, (psi, S_wc, q_pre, q_post)

    @torch.no_grad()
    def eval_logits(self, seqs: torch.Tensor) -> torch.Tensor:
        B, L = seqs.shape
        U = torch.stack([torch.linalg.matrix_exp(self.w_c[v] * self.A4) for v in range(self.V)], dim=0)
        psi = torch.zeros((B, self.K, self.D), device=self.device)
        outs = []
        for t in range(L):
            u_t = seqs[:, t]
            h_t = torch.einsum("k,bkd->bd", self.g0, psi)
            outs.append(h_t @ self.W_read.T + self.b_read)
            psi = torch.bmm(U[u_t], psi + torch.einsum("k,bd->bkd", self.g0, self.B_pre[u_t])) + torch.einsum("k,bd->bkd", self.g0, self.B_post[u_t])
        return torch.stack(outs, dim=1)


def eval_zero_shot(model: CausalOnlineTravelingWave, n_types: int, test_sets: dict) -> dict:
    per_L = {}
    for L, (seqs, y) in test_sets.items():
        logits = model.eval_logits(seqs)
        logp = F.log_softmax(logits, dim=-1)
        min_lp = logp.gather(-1, seqs.unsqueeze(-1)).squeeze(-1).min(dim=1).values.cpu().numpy()
        auroc = float(roc_auc_score(y, min_lp))
        pos_s, pos_l = seqs[:300], logits[:300]
        cm = (pos_s % 2 == 1)
        cls = float(((pos_l[:, :, 1::2].argmax(-1) * 2 + 1)[cm] == pos_s[cm]).float().mean().item())
        per_L[f"L{L}"] = {"close_acc": cls, "auroc": auroc}
    return per_L


def run_benchmark(n_types: int, continuous_no_reset: bool = False, seeds=(0, 1, 2), device: torch.device = torch.device("cpu")) -> dict:
    V = 2 * n_types
    D = 4 if n_types == 2 else 6
    K = 96
    test_Ls = [20, 40, 80, 160, 320]
    test_sets = {}
    for L in test_Ls:
        rng_ev = random.Random(9000 + 100 * n_types + L)
        pos, neg = [], []
        while len(pos) < 300:
            v = gen_dyck_k(L, n_types, rng_ev)
            nv = gen_dyck_k_hard_neg(v, n_types, rng_ev)
            if nv is not None:
                pos.append(v)
                neg.append(nv)
        test_sets[L] = (torch.tensor(pos + neg, device=device, dtype=torch.long), np.array([1] * 300 + [0] * 300))

    runs = []
    n_iters = 420 if n_types == 2 else 650
    B = 64
    for s in seeds:
        t0 = time.time()
        rng_tr = random.Random(42 + s + 100 * n_types)
        model = CausalOnlineTravelingWave(V=V, K=K, D=D, gamma=0.985 if continuous_no_reset else 0.995, device=device, seed=s + 10 * n_types)
        carry = None
        for it in range(n_iters):
            seqs = torch.tensor([gen_dyck_k(24, n_types, rng_tr) for _ in range(B)], device=device, dtype=torch.long)
            lr = 0.035 if it < n_iters * 0.7 else 0.012
            loss, next_carry = model.train_chunk_causal(seqs, lr=lr, carry_state=carry if continuous_no_reset else None)
            if continuous_no_reset:
                carry = next_carry
        per_L = eval_zero_shot(model, n_types, test_sets)
        runs.append({
            "seed": s,
            "wall_s": time.time() - t0,
            "learned_w_c": [round(float(x), 4) for x in model.w_c.cpu()],
            "per_L": per_L,
        })

    agg = {
        f"L{L}": {m: float(np.mean([r["per_L"][f"L{L}"][m] for r in runs])) for m in ["close_acc", "auroc"]}
        for L in test_Ls
    }
    label = f"Dyck-{n_types} ({'no-reset-stream' if continuous_no_reset else 'episodic'})"
    row = " | ".join(f"L{L}: {agg[f'L{L}']['close_acc']:.3f}/{agg[f'L{L}']['auroc']:.3f}" for L in test_Ls)
    print(f"[P13 ZERO-BPTT {label:25s}] {row}", flush=True)
    print(f"   seed0 w_c={runs[0]['learned_w_c']} (wall={runs[0]['wall_s']:.1f}s)", flush=True)
    return {"summary": agg, "runs": runs}


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", dev, flush=True)

    d2 = run_benchmark(2, continuous_no_reset=False, seeds=(0, 1, 2), device=dev)
    d2_cont = run_benchmark(2, continuous_no_reset=True, seeds=(0, 1, 2), device=dev)
    d3 = run_benchmark(3, continuous_no_reset=False, seeds=(0, 1, 2), device=dev)

    verdict = {
        "zero_bptt_dyck2_L160_over_99pct": d2["summary"]["L160"]["close_acc"] > 0.99 and d2["summary"]["L160"]["auroc"] > 0.99,
        "zero_bptt_dyck2_unbroken_stream_L160_over_98pct": d2_cont["summary"]["L160"]["close_acc"] > 0.98 and d2_cont["summary"]["L160"]["auroc"] > 0.98,
        "zero_bptt_dyck3_L160_over_98pct": d3["summary"]["L160"]["close_acc"] > 0.98 and d3["summary"]["L160"]["auroc"] > 0.98,
        "zero_bptt_dyck3_L320_over_94pct": d3["summary"]["L320"]["close_acc"] > 0.94 and d3["summary"]["L320"]["auroc"] > 0.94,
    }
    verdict["ALL_PASS"] = all(verdict.values())

    res = {"meta": {"script": __file__, "device": str(dev), "wall": time.time() - t0}, "dyck2": d2, "dyck2_unbroken_stream": d2_cont, "dyck3": d3, "verdict": verdict}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("VERDICT:", json.dumps(verdict, ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
