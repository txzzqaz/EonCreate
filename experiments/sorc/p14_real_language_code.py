#!/usr/bin/env python3
"""P14: Real Language & Real Python Code Modeling — Resonant + Traveling-Wave Synergy
on Full Probability Cross-Entropy (Bits-Per-Byte / BPB) & Top-1/Top-5 Accuracy!

Upgrades SORC's language modeling from P9/P12's 8D codebook MSE (`38%` top-1) to **true probabilistic
next-byte language modeling (exact bits-per-byte / cross-entropy)** on TWO real corpora:
  1. **Real English Narrative**: `data/text/TinyStories-valid.txt` (120,000 chars train / 15,000 chars test)
  2. **Real Python Source Code**: `data/sft/codealpaca-20k.json` Python functions (120,000 chars train / 15,000 chars test,
     rich in nested `()`, `[]`, `{}`, indentation & block structure!)

Compares on BOTH corpora (exact apples-to-apples BPB & Top-1/Top-5, PLUS structural bracket-closing
accuracy on Python code!):
  1. Statistical n-gram baselines: Unigram, Bigram, 4-gram (Kneser-Ney/add-alpha smoothed)
  2. **SORC Resonant-Only** (continuous multi-timescale resonant + event-jump residual field + online
     cross-entropy readout, NO traveling wave)
  3. **SORC Resonant + Traveling-Wave Synergy** (continuous resonant field + radius-2 dissipative-advective
     traveling-wave PDE with **ZERO-BPTT causal forward-only online velocity & absorption learning**!)
  4. **Fair Small GRU Baseline** (hidden=128, trained on the exact same training stream)

Tests whether:
  - Probabilistic SORC decisively breaks the 38% ceiling (pushing TinyStories & Python code well above 50–60% top-1 and beating 4-gram BPB!);
  - Adding the continuous Traveling-Wave PDE yields a real, measurable gain over Resonant-Only on BOTH
    overall BPB AND specifically on **real Python bracket-closing accuracy (`)`, `]`, `}`)**!
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath("src"))
sys.path.insert(0, os.path.abspath("experiments/sorc"))

from sorc.fields import phi_exc, geomspace_tensor
from p10_traveling_wave_dyck import build_local_skew_operator

OUT = os.environ.get("P14_OUT", "experiments/sorc/results_p14_real_language_code.json")


def load_corpus(kind: str, n_train: int = 120000, n_test: int = 15000, vocab_cap: int = 80):
    if kind == "tinystories":
        with open("data/text/TinyStories-valid.txt", "r", encoding="utf-8", errors="ignore") as f:
            raw = f.read(n_train + n_test + 5000)
    elif kind == "python_code":
        d = json.load(open("data/sft/codealpaca-20k.json", "r", encoding="utf-8"))
        chunks = [x["output"] for x in d if ("def " in x.get("output", "") or "return " in x.get("output", ""))]
        raw = "\n\n".join(chunks)[: n_train + n_test + 5000]
    else:
        raise ValueError(kind)

    cnt = Counter(raw[:n_train])
    vocab = [ch for ch, _ in cnt.most_common(vocab_cap - 1)]
    c2i = {ch: i for i, ch in enumerate(vocab)}
    unk = len(vocab)
    ids = np.array([c2i.get(ch, unk) for ch in raw[: n_train + n_test]], dtype=np.int64)
    return ids[:n_train], ids[n_train : n_train + n_test], len(vocab) + 1, c2i


def eval_ngram_baselines(tr: np.ndarray, ev: np.ndarray, V: int) -> dict:
    """Exact smoothed Unigram, Bigram, and 4-gram bits-per-byte & top-1 accuracy."""
    # Unigram
    u_cnt = np.bincount(tr, minlength=V).astype(np.float64) + 0.5
    u_p = u_cnt / u_cnt.sum()
    u_bpb = float(-np.mean(np.log2(u_p[ev[1:]])))
    u_t1 = float(np.mean(ev[1:] == int(np.argmax(u_p))))

    # Bigram
    b_cnt = np.full((V, V), 0.1, dtype=np.float64)
    for a, b in zip(tr[:-1], tr[1:]):
        b_cnt[a, b] += 1.0
    b_p = b_cnt / b_cnt.sum(axis=1, keepdims=True)
    b_bpb = float(-np.mean(np.log2(b_p[ev[:-1], ev[1:]])))
    b_t1 = float(np.mean(np.argmax(b_p[ev[:-1]], axis=1) == ev[1:]))

    # 4-gram with backoff interpolation (4-gram -> 3-gram -> 2-gram -> 1-gram)
    c4 = defaultdict(lambda: defaultdict(int))
    c3 = defaultdict(lambda: defaultdict(int))
    for i in range(3, len(tr)):
        c4[(int(tr[i - 3]), int(tr[i - 2]), int(tr[i - 1]))][int(tr[i])] += 1
        c3[(int(tr[i - 2]), int(tr[i - 1]))][int(tr[i])] += 1

    log2_sum = 0.0
    hits = 0
    for i in range(3, len(ev)):
        ctx4 = (int(ev[i - 3]), int(ev[i - 2]), int(ev[i - 1]))
        ctx3 = (int(ev[i - 2]), int(ev[i - 1]))
        prev1 = int(ev[i - 1])
        tgt = int(ev[i])

        d4 = c4.get(ctx4)
        d3 = c3.get(ctx3)
        p = 0.15 * b_p[prev1].copy()
        if d3:
            tot3 = sum(d3.values())
            p3 = np.zeros(V, dtype=np.float64)
            for k, v in d3.items():
                p3[k] = v / tot3
            p = 0.30 * p3 + 0.70 * p
        if d4:
            tot4 = sum(d4.values())
            p4 = np.zeros(V, dtype=np.float64)
            for k, v in d4.items():
                p4[k] = v / tot4
            w4 = tot4 / (tot4 + 2.0)
            p = w4 * p4 + (1.0 - w4) * p
        p = np.maximum(p, 1e-12)
        p /= p.sum()
        log2_sum += -math.log2(p[tgt])
        if int(np.argmax(p)) == tgt:
            hits += 1
    n_ev = len(ev) - 3
    return {
        "unigram": {"bpb": u_bpb, "top1": u_t1},
        "bigram": {"bpb": b_bpb, "top1": b_t1},
        "4gram_interp": {"bpb": log2_sum / n_ev, "top1": hits / n_ev},
    }


class ResonantWaveLanguageSORC:
    """Continuous-time SORC language engine combining:
      1. Multi-timescale Resonant + Event-Jump Residual Field (M=512 continuous modes, exact analytical flow);
      2. Optional Dissipative-Advective Traveling-Wave PDE (K=64, D=16, radius-2 skew-symmetric A4)
         trained with **100% causal forward-only online eligibility traces (ZERO BPTT)**;
      3. Online probabilistic softmax boundary readout (exact cross-entropy / BPB, zero BPTT!).
    """

    def __init__(
        self,
        V: int,
        M_res: int = 512,
        use_wave: bool = True,
        K_wave: int = 48,
        D_wave: int = 16,
        device: torch.device = torch.device("cpu"),
        seed: int = 0,
    ) -> None:
        self.V = V
        self.M_res = M_res
        self.use_wave = use_wave
        self.K_wave = K_wave
        self.D_wave = D_wave
        self.device = device

        gen = torch.Generator(device="cpu").manual_seed(seed)
        # 1. Resonant field (continuous multi-timescale, dt_char = 0.05s)
        self.dt = 0.05
        self.tau = geomspace_tensor(0.015, 1.80, M_res, device, torch.float32)
        self.zeta = torch.where(self.tau > 0.12, torch.full_like(self.tau, 0.90), torch.full_like(self.tau, 0.65))
        self.exc_th_x = torch.full((M_res,), 0.45, device=device, dtype=torch.float32)
        self.exc_th_e = torch.full((M_res,), 0.60, device=device, dtype=torch.float32)

        w0 = 1.0 / self.tau
        wd = w0 * torch.sqrt(torch.clamp(1.0 - self.zeta * self.zeta, min=1e-6))
        self.w0 = w0
        self.wd = wd
        self.exp_t = torch.exp(-self.zeta * w0 * self.dt)
        self.cos_t = torch.cos(wd * self.dt)
        self.sin_t = torch.sin(wd * self.dt)

        # Random sparse local symbol embedding -> resonant drive
        self.E_in = (torch.randn((V, M_res), generator=gen, dtype=torch.float32) * 0.85).to(device)
        self.b_in = (torch.randn((M_res,), generator=gen, dtype=torch.float32) * 0.45).to(device)
        mask = torch.zeros((M_res, M_res), dtype=torch.float32)
        for i in range(M_res):
            for d in range(-6, 7):
                if d != 0:
                    mask[i, (i + d) % M_res] = 1.0
        self.W_rec = (torch.randn((M_res, M_res), generator=gen, dtype=torch.float32) * (0.45 / math.sqrt(12.0)) * mask).to(device)

        # 2. Optional Dissipative-Advective Traveling-Wave PDE (radius-2 skew-symmetric A4 + PML sponge)
        if use_wave:
            self.A4, self.g0 = build_local_skew_operator(K_wave, device, dtype=torch.float32)
            idx = torch.arange(K_wave, device=device, dtype=torch.float32)
            dist = torch.minimum(idx, K_wave - idx)
            self.sponge = torch.exp(-0.25 * torch.clamp((dist - (K_wave // 2 - 10)) / 8.0, min=0.0) ** 2) * 0.996
            # Learnable wave velocity & boundary absorption per byte/character (causal forward-only!)
            self.w_c = (torch.randn(V, generator=gen, dtype=torch.float32) * 0.15).to(device)
            self.a_logit = torch.zeros(V, device=device, dtype=torch.float32)
            self.B_pre = (torch.randn((V, D_wave), generator=gen, dtype=torch.float32) * 0.25).to(device)
            self.B_post = (torch.randn((V, D_wave), generator=gen, dtype=torch.float32) * 0.25).to(device)
            # Multi-tap local boundary readout around k=0 (offsets 0, ±2, ±4 -> sees top-of-stack + nearby wave!)
            self.tap_g = torch.stack([
                torch.roll(self.g0, shifts=sh, dims=0) for sh in (0, 2, -2, 4, -4)
            ], dim=0)  # (5, K_wave)
            wave_feat_dim = 5 * D_wave
        else:
            wave_feat_dim = 0

        # 3. Unified probabilistic boundary readout (current char one-hot + resonant [x, e_jump] + wave boundary taps)
        self.feat_dim = V + 2 * M_res + wave_feat_dim
        self.W_read = torch.zeros((V, self.feat_dim), device=device, dtype=torch.float32)
        self.b_read = torch.zeros(V, device=device, dtype=torch.float32)

        # Online Adam state (100% forward-only, ZERO autograd!)
        self.read_params = [self.W_read, self.b_read]
        self.rm = [torch.zeros_like(p) for p in self.read_params]
        self.rv = [torch.zeros_like(p) for p in self.read_params]
        self.r_step = 0

        if use_wave:
            self.wave_params = [self.w_c, self.a_logit, self.B_pre, self.B_post]
            self.wm = [torch.zeros_like(p) for p in self.wave_params]
            self.wv = [torch.zeros_like(p) for p in self.wave_params]
            self.w_step = 0

    def _adam(self, params, grads, ms, vs, step: int, lr: float, clip: float = 3.0) -> None:
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - b1 ** step
        bc2 = 1.0 - b2 ** step
        for p, g, m, v in zip(params, grads, ms, vs):
            gn = g.norm()
            if gn > clip:
                g = g * (clip / gn)
            m.mul_(b1).add_(g, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
            p.sub_(lr * (m / bc1) / (torch.sqrt(v / bc2) + eps))

    @torch.no_grad()
    def train_unbroken_stream(self, ids: np.ndarray, n_epochs: int = 3, batch_streams: int = 64, chunk_len: int = 64) -> float:
        """Train on `batch_streams` parallel contiguous segments (unbroken state across chunks, ZERO BPTT!)."""
        t0 = time.time()
        N = len(ids)
        seg_len = (N - 1) // batch_streams
        # Slice corpus into B contiguous streams of length seg_len + 1
        streams = torch.tensor(
            np.stack([ids[b * seg_len : b * seg_len + seg_len + 1] for b in range(batch_streams)]),
            device=self.device,
            dtype=torch.long,
        )  # (B, seg_len + 1)

        B = batch_streams
        V, M = self.V, self.M_res
        gamma_w = 0.96

        for ep in range(n_epochs):
            # Continuous state across the entire epoch (ZERO resets between chunks!)
            x = torch.zeros((B, M), device=self.device)
            v = torch.zeros((B, M), device=self.device)
            if self.use_wave:
                psi = torch.zeros((B, self.K_wave, self.D_wave), device=self.device)
                S_wc = torch.zeros((B, V, self.K_wave, self.D_wave), device=self.device)
                S_ab = torch.zeros((B, V, self.K_wave, self.D_wave), device=self.device)
                q_pre = torch.zeros((B, V, self.K_wave), device=self.device)
                q_post = torch.zeros((B, V, self.K_wave), device=self.device)

            lr_read = 0.015 if ep < n_epochs - 1 else 0.005
            lr_wave = 0.025 if ep < n_epochs - 1 else 0.008

            for start in range(0, seg_len - chunk_len, chunk_len):
                g_Wr = torch.zeros_like(self.W_read)
                g_br = torch.zeros_like(self.b_read)
                if self.use_wave:
                    U = torch.stack([torch.linalg.matrix_exp(self.w_c[vi] * self.A4) for vi in range(V)], dim=0)
                    M_op = self.sponge[None, :, None] * U
                    dM_op = self.sponge[None, :, None] * torch.einsum("ij,vjk->vik", self.A4, U)
                    a_b = torch.sigmoid(self.a_logit)
                    da_b = a_b * (1.0 - a_b)
                    g_wc = torch.zeros_like(self.w_c)
                    g_ab = torch.zeros_like(self.a_logit)
                    g_bp = torch.zeros_like(self.B_pre)
                    g_bo = torch.zeros_like(self.B_post)
                    W_read_wave = self.W_read[:, V + 2 * M :]  # (V, 5*D_wave)

                for t_off in range(chunk_len):
                    u_t = streams[:, start + t_off]
                    y_t = streams[:, start + t_off + 1]

                    # 1. Advance Resonant field (exact analytical propagator)
                    px_prev = phi_exc(x, self.exc_th_x)
                    drive = self.E_in[u_t] + self.b_in[None, :] + px_prev @ self.W_rec.T
                    e_jump = x - drive
                    c1 = e_jump
                    c2 = (v + self.zeta[None, :] * self.w0[None, :] * e_jump) / self.wd[None, :]
                    x = drive + self.exp_t[None, :] * (c1 * self.cos_t[None, :] + c2 * self.sin_t[None, :])
                    v = self.exp_t[None, :] * (
                        (-self.zeta[None, :] * self.w0[None, :] * c1 + self.wd[None, :] * c2) * self.cos_t[None, :]
                        + (-self.zeta[None, :] * self.w0[None, :] * c2 - self.wd[None, :] * c1) * self.sin_t[None, :]
                    )
                    px = phi_exc(x, self.exc_th_x)
                    pe = phi_exc(e_jump, self.exc_th_e)
                    oh_u = F.one_hot(u_t, V).float()

                    # 2. Advance Traveling-Wave PDE + forward causal eligibility traces (if enabled)
                    if self.use_wave:
                        Mt = M_op[u_t]
                        dMt = dM_op[u_t]
                        at = a_b[u_t]
                        h_prev = torch.einsum("k,bkd->bd", self.g0, psi)
                        psi_pre = psi - torch.einsum("b,k,bd->bkd", at, self.g0, h_prev) + torch.einsum("k,bd->bkd", self.g0, self.B_pre[u_t])
                        psi = torch.bmm(Mt, psi_pre) + torch.einsum("k,bd->bkd", self.g0, self.B_post[u_t])

                        # Propagate causal eligibility traces forward
                        hS = torch.einsum("k,bvkd->bvd", self.g0, S_wc)
                        S_wc = gamma_w * torch.einsum("bij,bvjd->bvid", Mt, S_wc - torch.einsum("b,k,bvd->bvkd", at, self.g0, hS))
                        S_wc.add_(torch.einsum("bv,bkd->bvkd", oh_u, torch.bmm(dMt, psi_pre)))

                        hA = torch.einsum("k,bvkd->bvd", self.g0, S_ab)
                        Mg0 = torch.einsum("bij,j->bi", Mt, self.g0)
                        S_ab = gamma_w * torch.einsum("bij,bvjd->bvid", Mt, S_ab - torch.einsum("b,k,bvd->bvkd", at, self.g0, hA))
                        S_ab.sub_(torch.einsum("bv,b,bk,bd->bvkd", oh_u, da_b[u_t], Mg0, h_prev))

                        hQp = torch.einsum("k,bvk->bv", self.g0, q_pre)
                        q_pre = gamma_w * torch.einsum("bij,bvj->bvi", Mt, q_pre - torch.einsum("b,k,bv->bvk", at, self.g0, hQp))
                        q_pre.add_(torch.einsum("bv,bk->bvk", oh_u, Mg0))

                        hQo = torch.einsum("k,bvk->bv", self.g0, q_post)
                        q_post = gamma_w * torch.einsum("bij,bvj->bvi", Mt, q_post - torch.einsum("b,k,bv->bvk", at, self.g0, hQo))
                        q_post.add_(torch.einsum("bv,k->bvk", oh_u, self.g0))

                        # Local 5-tap wave readout around boundary k=0
                        w_taps = torch.einsum("tk,bkd->btd", self.tap_g, psi).reshape(B, -1)  # (B, 5*D_wave)
                        feat = torch.cat([oh_u, px, pe, w_taps], dim=1)
                    else:
                        feat = torch.cat([oh_u, px, pe], dim=1)

                    # 3. Unified probabilistic readout & exact cross-entropy error
                    logits = feat @ self.W_read.T + self.b_read
                    err = (F.softmax(logits, dim=-1) - F.one_hot(y_t, V).float()) / (B * chunk_len)
                    g_Wr.add_(err.T @ feat)
                    g_br.add_(err.sum(dim=0))

                    # 4. Forward-only causal gradient for Traveling-Wave parameters (ZERO BPTT!)
                    if self.use_wave:
                        delta_w = (err @ W_read_wave).reshape(B, 5, self.D_wave)  # (B, 5, D_wave)
                        # Contract over the 5 local spatial taps: (5, K) x (B, 5, D) -> (B, K, D)
                        # Even faster: contract tap_g with traces first!
                        d_tap_wc = torch.einsum("tk,bvkd->bvtd", self.tap_g, S_wc)
                        g_wc.add_(torch.einsum("btd,bvtd->v", delta_w, d_tap_wc))
                        d_tap_ab = torch.einsum("tk,bvkd->bvtd", self.tap_g, S_ab)
                        g_ab.add_(torch.einsum("btd,bvtd->v", delta_w, d_tap_ab))
                        c_pre = torch.einsum("tk,bvk->bvt", self.tap_g, q_pre)
                        c_post = torch.einsum("tk,bvk->bvt", self.tap_g, q_post)
                        g_bp.add_(torch.einsum("bvt,btd->vd", c_pre, delta_w))
                        g_bo.add_(torch.einsum("bvt,btd->vd", c_post, delta_w))

                # Apply online updates
                self.r_step += 1
                g_Wr.add_(1e-4 * self.W_read)
                self._adam(self.read_params, [g_Wr, g_br], self.rm, self.rv, self.r_step, lr=lr_read)
                if self.use_wave:
                    self.w_step += 1
                    g_wc.add_(2e-3 * self.w_c)
                    self._adam(self.wave_params, [g_wc, g_ab, g_bp, g_bo], self.wm, self.wv, self.w_step, lr=lr_wave)

        return time.time() - t0

    @torch.no_grad()
    def evaluate(self, ev_ids: np.ndarray, bracket_close_ids: list[int] | None = None) -> dict:
        ev = torch.tensor(ev_ids, device=self.device, dtype=torch.long)
        V, M = self.V, self.M_res
        x = torch.zeros((1, M), device=self.device)
        v = torch.zeros((1, M), device=self.device)
        if self.use_wave:
            psi = torch.zeros((1, self.K_wave, self.D_wave), device=self.device)
            U = torch.stack([torch.linalg.matrix_exp(self.w_c[vi] * self.A4) for vi in range(V)], dim=0)
            M_op = self.sponge[None, :, None] * U
            a_b = torch.sigmoid(self.a_logit)

        nll_sum = 0.0
        t1_hits = 0
        t5_hits = 0
        n_eval = 0
        brk_hits = 0
        brk_tot = 0
        brk_set = set(bracket_close_ids) if bracket_close_ids else set()

        for t in range(len(ev) - 1):
            u_t = ev[t : t + 1]
            y_t = ev[t + 1 : t + 2]

            px_prev = phi_exc(x, self.exc_th_x)
            drive = self.E_in[u_t] + self.b_in[None, :] + px_prev @ self.W_rec.T
            e_jump = x - drive
            c1 = e_jump
            c2 = (v + self.zeta[None, :] * self.w0[None, :] * e_jump) / self.wd[None, :]
            x = drive + self.exp_t[None, :] * (c1 * self.cos_t[None, :] + c2 * self.sin_t[None, :])
            v = self.exp_t[None, :] * (
                (-self.zeta[None, :] * self.w0[None, :] * c1 + self.wd[None, :] * c2) * self.cos_t[None, :]
                + (-self.zeta[None, :] * self.w0[None, :] * c2 - self.wd[None, :] * c1) * self.sin_t[None, :]
            )
            px = phi_exc(x, self.exc_th_x)
            pe = phi_exc(e_jump, self.exc_th_e)
            oh_u = F.one_hot(u_t, V).float()

            if self.use_wave:
                h_prev = torch.einsum("k,bkd->bd", self.g0, psi)
                psi_pre = psi - torch.einsum("b,k,bd->bkd", a_b[u_t], self.g0, h_prev) + torch.einsum("k,bd->bkd", self.g0, self.B_pre[u_t])
                psi = torch.bmm(M_op[u_t], psi_pre) + torch.einsum("k,bd->bkd", self.g0, self.B_post[u_t])
                w_taps = torch.einsum("tk,bkd->btd", self.tap_g, psi).reshape(1, -1)
                feat = torch.cat([oh_u, px, pe, w_taps], dim=1)
            else:
                feat = torch.cat([oh_u, px, pe], dim=1)

            if t >= 100:
                logits = feat @ self.W_read.T + self.b_read
                nll_sum += float(F.cross_entropy(logits, y_t).item()) / math.log(2.0)
                top5 = torch.topk(logits[0], k=5).indices.tolist()
                yi = int(y_t.item())
                if top5[0] == yi:
                    t1_hits += 1
                if yi in top5:
                    t5_hits += 1
                n_eval += 1
                if yi in brk_set:
                    brk_tot += 1
                    # Compare predicted probability among the 3 closing brackets ) ] }
                    brk_logits = logits[0, bracket_close_ids]
                    if bracket_close_ids[int(brk_logits.argmax().item())] == yi:
                        brk_hits += 1

        res = {"bpb": nll_sum / max(n_eval, 1), "top1": t1_hits / max(n_eval, 1), "top5": t5_hits / max(n_eval, 1)}
        if brk_tot > 0:
            res["bracket_close_acc"] = brk_hits / brk_tot
            res["bracket_close_n"] = brk_tot
        return res


def eval_gru_baseline(tr: np.ndarray, ev: np.ndarray, V: int, device: torch.device, bracket_close_ids: list[int] | None = None) -> dict:
    """Fair BPTT GRU(hidden=128) baseline trained on identical 120k corpus (3 epochs, chunk=64)."""
    torch.manual_seed(0)
    emb = nn.Embedding(V, 32).to(device)
    gru = nn.GRU(32, 128, batch_first=True).to(device)
    head = nn.Linear(128, V).to(device)
    params = list(emb.parameters()) + list(gru.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=0.008)

    B = 64
    seg_len = (len(tr) - 1) // B
    streams = torch.tensor(np.stack([tr[b * seg_len : b * seg_len + seg_len + 1] for b in range(B)]), device=device, dtype=torch.long)

    t0 = time.time()
    for ep in range(3):
        h = None
        for start in range(0, seg_len - 64, 64):
            inp = streams[:, start : start + 64]
            tgt = streams[:, start + 1 : start + 65]
            opt.zero_grad()
            out, h = gru(emb(inp), h.detach() if h is not None else None)
            logits = head(out)
            loss = F.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 3.0)
            opt.step()
    wall = time.time() - t0

    with torch.no_grad():
        ev_t = torch.tensor(ev, device=device, dtype=torch.long).unsqueeze(0)
        out, _ = gru(emb(ev_t[:, :-1]))
        logits = head(out)[0, 100:]
        tgts = ev_t[0, 101:]
        bpb = float(F.cross_entropy(logits, tgts).item()) / math.log(2.0)
        top1 = float((logits.argmax(dim=-1) == tgts).float().mean().item())
        top5 = float((torch.topk(logits, 5, dim=-1).indices == tgts[:, None]).any(dim=-1).float().mean().item())
        res = {"bpb": bpb, "top1": top1, "top5": top5, "wall_s": wall}
        if bracket_close_ids:
            brk_set = set(bracket_close_ids)
            mask = torch.tensor([int(y.item()) in brk_set for y in tgts], device=device)
            if mask.any():
                bl = logits[mask][:, bracket_close_ids]
                bt = tgts[mask]
                preds = torch.tensor(bracket_close_ids, device=device)[bl.argmax(dim=-1)]
                res["bracket_close_acc"] = float((preds == bt).float().mean().item())
    return res


def run_corpus_suite(kind: str, device: torch.device) -> dict:
    tr, ev, V, c2i = load_corpus(kind, n_train=120000, n_test=15000, vocab_cap=80)
    brk_ids = [c2i[c] for c in (")", "]", "}") if c in c2i] if kind == "python_code" else None

    ng = eval_ngram_baselines(tr, ev, V)
    print(f"[P14 {kind:11s}] n-gram | uni={ng['unigram']['bpb']:.3f} ({ng['unigram']['top1']:.3f}) | bi={ng['bigram']['bpb']:.3f} ({ng['bigram']['top1']:.3f}) | 4gram={ng['4gram_interp']['bpb']:.3f} ({ng['4gram_interp']['top1']:.3f})", flush=True)

    # 1. SORC Resonant-Only (zero BPTT!)
    m_res = ResonantWaveLanguageSORC(V=V, M_res=512, use_wave=False, device=device, seed=0)
    w_res = m_res.train_unbroken_stream(tr, n_epochs=4, batch_streams=64, chunk_len=64)
    r_res = m_res.evaluate(ev, bracket_close_ids=brk_ids)
    r_res["wall_s"] = w_res
    print(f"[P14 {kind:11s}] SORC-Resonant-Only (0-BPTT, {w_res:.1f}s) | bpb={r_res['bpb']:.3f} top1={r_res['top1']:.3f} top5={r_res['top5']:.3f}" + (f" brk={r_res['bracket_close_acc']:.3f}" if brk_ids else ""), flush=True)

    # 2. SORC Resonant + Causal Traveling-Wave Synergy (zero BPTT!)
    m_syn = ResonantWaveLanguageSORC(V=V, M_res=512, use_wave=True, K_wave=48, D_wave=16, device=device, seed=0)
    w_syn = m_syn.train_unbroken_stream(tr, n_epochs=4, batch_streams=64, chunk_len=64)
    r_syn = m_syn.evaluate(ev, bracket_close_ids=brk_ids)
    r_syn["wall_s"] = w_syn
    # Inspect learned wave velocities for bracket characters on Python code!
    if brk_ids:
        brk_vel = {ch: round(float(m_syn.w_c[c2i[ch]].item()), 3) for ch in ("(", ")", "[", "]", "{", "}") if ch in c2i}
        r_syn["bracket_velocities"] = brk_vel
        print(f"   Python learned wave velocities for brackets: {brk_vel}", flush=True)
    print(f"[P14 {kind:11s}] SORC-Res+Wave      (0-BPTT, {w_syn:.1f}s) | bpb={r_syn['bpb']:.3f} top1={r_syn['top1']:.3f} top5={r_syn['top5']:.3f}" + (f" brk={r_syn['bracket_close_acc']:.3f}" if brk_ids else ""), flush=True)

    # 3. Fair GRU-128 BPTT baseline
    r_gru = eval_gru_baseline(tr, ev, V, device, bracket_close_ids=brk_ids)
    print(f"[P14 {kind:11s}] GRU-128 Baseline   (BPTT,   {r_gru['wall_s']:.1f}s) | bpb={r_gru['bpb']:.3f} top1={r_gru['top1']:.3f} top5={r_gru['top5']:.3f}" + (f" brk={r_gru.get('bracket_close_acc', 0):.3f}" if brk_ids else ""), flush=True)

    return {"vocab_size": V, "ngrams": ng, "sorc_resonant_only": r_res, "sorc_res_plus_wave": r_syn, "gru128_bptt": r_gru}


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", dev, flush=True)

    ts = run_corpus_suite("tinystories", dev)
    py = run_corpus_suite("python_code", dev)

    verdict = {
        "tinystories_breaks_50pct_top1_and_beats_4gram": (
            ts["sorc_res_plus_wave"]["top1"] > 0.50
            and ts["sorc_res_plus_wave"]["bpb"] < ts["ngrams"]["4gram_interp"]["bpb"]
        ),
        "python_breaks_55pct_top1_and_beats_4gram": (
            py["sorc_res_plus_wave"]["top1"] > 0.55
            and py["sorc_res_plus_wave"]["bpb"] < py["ngrams"]["4gram_interp"]["bpb"]
        ),
        "wave_improves_bpb_over_resonant_only_on_tinystories": ts["sorc_res_plus_wave"]["bpb"] < ts["sorc_resonant_only"]["bpb"],
        "wave_improves_bpb_over_resonant_only_on_python": py["sorc_res_plus_wave"]["bpb"] < py["sorc_resonant_only"]["bpb"],
        "wave_improves_python_bracket_closing": (
            py["sorc_res_plus_wave"].get("bracket_close_acc", 0.0) > py["sorc_resonant_only"].get("bracket_close_acc", 0.0)
        ),
    }

    res = {"meta": {"script": __file__, "device": str(dev), "wall": time.time() - t0}, "tinystories": ts, "python_code": py, "verdict": verdict}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("VERDICT:", json.dumps(verdict, ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
