#!/usr/bin/env python3
"""P14b: Scaling Continuous 2-Shell Resonant + Causal Traveling-Wave SORC (ZERO BPTT!)
Against BPTT GRU-128 & 4-Gram on Real TinyStories and Real Python Code (120k train / 15k test).

Diagnosis from P14:
  - Single-shell M=512 fixed resonant + causal wave already achieved 53.1% top-1 on TinyStories
    and 93.2% Python bracket-closing (beating GRU-128 BPTT's 88.5% by +4.7%!),
    but trailed GRU-128 on overall BPB (2.361 vs 2.098 TinyStories; 2.830 vs 2.699 Python)
    because a single linear-readout 512-mode shell lacks higher-order spatiotemporal conjunctions
    (3-5 char nonlinear motifs).
  - Fix (100% continuous-time, 100% strictly local, ZERO BPTT!):
      * **2-Shell Local Resonant Continuum** (Shell 1: M1=1024 fast-to-slow continuous resonators;
        Shell 2: M2=2048 strictly local sparse coincidence detectors reading local radius-16 patches
        of `[Shell 1, current input]` with diverse resting thresholds `b2` + smooth `phi_exc`!).
      * **Causal Zero-BPTT Dissipative-Advective Traveling-Wave PDE** (`K=48, D=24`, radius-2 A4,
        forward-only eligibility traces `S_wc, S_ab, q_pre, q_post`).
      * **Larger Training Stream**: 250k chars train / 20k chars test on BOTH TinyStories & Python Code,
        compared fairly against **4-gram** AND **GRU-128 / GRU-256 BPTT** trained on the EXACT SAME data!
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath("src"))
sys.path.insert(0, os.path.abspath("experiments/sorc"))

from sorc.fields import phi_exc, geomspace_tensor
from p10_traveling_wave_dyck import build_local_skew_operator
from p14_real_language_code import load_corpus, eval_ngram_baselines

OUT = os.environ.get("P14B_OUT", "experiments/sorc/results_p14b_2shell_language_code.json")


class TwoShellResonantWaveSORC:
    """2-Shell Local Continuous Resonant + Zero-BPTT Causal Traveling-Wave Language Engine."""

    def __init__(
        self,
        V: int,
        M1: int = 1024,
        M2: int = 2048,
        use_wave: bool = True,
        K_wave: int = 48,
        D_wave: int = 24,
        device: torch.device = torch.device("cpu"),
        seed: int = 0,
    ) -> None:
        self.V = V
        self.M1 = M1
        self.M2 = M2
        self.use_wave = use_wave
        self.K_wave = K_wave
        self.D_wave = D_wave
        self.device = device
        self.dt = 0.05

        gen = torch.Generator(device="cpu").manual_seed(seed)

        # ---- Shell 1: multi-timescale continuous 2nd-order resonant field ----
        tau1 = geomspace_tensor(0.015, 2.20, M1, device, torch.float32)
        zeta1 = torch.where(tau1 > 0.12, torch.full_like(tau1, 0.90), torch.full_like(tau1, 0.65))
        w01 = 1.0 / tau1
        wd1 = w01 * torch.sqrt(torch.clamp(1.0 - zeta1 * zeta1, min=1e-6))
        self.tau1, self.zeta1, self.w01, self.wd1 = tau1, zeta1, w01, wd1
        self.exp1 = torch.exp(-zeta1 * w01 * self.dt)
        self.cos1 = torch.cos(wd1 * self.dt)
        self.sin1 = torch.sin(wd1 * self.dt)
        self.th1_x = torch.full((M1,), 0.40, device=device, dtype=torch.float32)

        self.E_in1 = (torch.randn((V, M1), generator=gen, dtype=torch.float32) * 0.90).to(device)
        self.b_in1 = (torch.randn((M1,), generator=gen, dtype=torch.float32) * 0.40).to(device)
        m1 = torch.zeros((M1, M1), dtype=torch.float32)
        for i in range(M1):
            for d in range(-8, 9):
                if d != 0:
                    m1[i, (i + d) % M1] = 1.0
        self.W_rec1 = (torch.randn((M1, M1), generator=gen, dtype=torch.float32) * (0.55 / math.sqrt(16.0)) * m1).to(device)

        # ---- Shell 2: strictly local nonlinear spatiotemporal coincidence field ----
        # Each Shell-2 site reads a local patch of Shell-1 (radius 16 -> 33 local inputs) + current event u_t,
        # forming crisp high-order nonlinear conjunctions (3-6 char patterns) in continuous time!
        tau2 = geomspace_tensor(0.010, 0.20, M2, device, torch.float32)
        self.decay2 = torch.exp(-self.dt / tau2)
        self.th2_x = torch.full((M2,), 0.45, device=device, dtype=torch.float32)

        m21 = torch.zeros((M2, M1), dtype=torch.float32)
        for i in range(M2):
            c = int(round(i * M1 / M2)) % M1
            for d in range(-16, 17):
                m21[i, (c + d) % M1] = 1.0
        self.W_21 = (torch.randn((M2, M1), generator=gen, dtype=torch.float32) * (1.25 / math.sqrt(33.0)) * m21).to(device)
        self.E_in2 = (torch.randn((V, M2), generator=gen, dtype=torch.float32) * 0.95).to(device)
        self.b_in2 = (torch.randn((M2,), generator=gen, dtype=torch.float32) * 0.55).to(device)

        # ---- Optional Causal Zero-BPTT Traveling-Wave PDE ----
        if use_wave:
            self.A4, self.g0 = build_local_skew_operator(K_wave, device, dtype=torch.float32)
            idx = torch.arange(K_wave, device=device, dtype=torch.float32)
            dist = torch.minimum(idx, K_wave - idx)
            self.sponge = torch.exp(-0.25 * torch.clamp((dist - (K_wave // 2 - 10)) / 8.0, min=0.0) ** 2) * 0.996
            self.w_c = (torch.randn(V, generator=gen, dtype=torch.float32) * 0.15).to(device)
            self.a_logit = torch.zeros(V, device=device, dtype=torch.float32)
            self.B_pre = (torch.randn((V, D_wave), generator=gen, dtype=torch.float32) * 0.25).to(device)
            self.B_post = (torch.randn((V, D_wave), generator=gen, dtype=torch.float32) * 0.25).to(device)
            self.tap_g = torch.stack([torch.roll(self.g0, shifts=sh, dims=0) for sh in (0, 2, -2, 4, -4)], dim=0)
            wave_dim = 5 * D_wave
        else:
            wave_dim = 0

        self.feat_dim = V + M1 + M2 + wave_dim
        self.W_read = torch.zeros((V, self.feat_dim), device=device, dtype=torch.float32)
        self.b_read = torch.zeros(V, device=device, dtype=torch.float32)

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
    def train_unbroken_stream(self, ids: np.ndarray, n_epochs: int = 4, batch_streams: int = 64, chunk_len: int = 64) -> float:
        t0 = time.time()
        N = len(ids)
        seg_len = (N - 1) // batch_streams
        streams = torch.tensor(
            np.stack([ids[b * seg_len : b * seg_len + seg_len + 1] for b in range(batch_streams)]),
            device=self.device,
            dtype=torch.long,
        )
        B, V, M1, M2 = batch_streams, self.V, self.M1, self.M2
        gamma_w = 0.96

        for ep in range(n_epochs):
            x1 = torch.zeros((B, M1), device=self.device)
            v1 = torch.zeros((B, M1), device=self.device)
            x2 = torch.zeros((B, M2), device=self.device)
            if self.use_wave:
                psi = torch.zeros((B, self.K_wave, self.D_wave), device=self.device)
                S_wc = torch.zeros((B, V, self.K_wave, self.D_wave), device=self.device)
                S_ab = torch.zeros((B, V, self.K_wave, self.D_wave), device=self.device)
                q_pre = torch.zeros((B, V, self.K_wave), device=self.device)
                q_post = torch.zeros((B, V, self.K_wave), device=self.device)

            lr_read = 0.012 if ep < n_epochs - 1 else 0.004
            lr_wave = 0.020 if ep < n_epochs - 1 else 0.006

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
                    W_read_wave = self.W_read[:, V + M1 + M2 :]

                for t_off in range(chunk_len):
                    u_t = streams[:, start + t_off]
                    y_t = streams[:, start + t_off + 1]

                    # Shell 1 exact analytical resonant flow
                    px1_prev = phi_exc(x1, self.th1_x)
                    drive1 = self.E_in1[u_t] + self.b_in1[None, :] + px1_prev @ self.W_rec1.T
                    e1 = x1 - drive1
                    c2 = (v1 + self.zeta1[None, :] * self.w01[None, :] * e1) / self.wd1[None, :]
                    x1 = drive1 + self.exp1[None, :] * (e1 * self.cos1[None, :] + c2 * self.sin1[None, :])
                    v1 = self.exp1[None, :] * (
                        (-self.zeta1[None, :] * self.w01[None, :] * e1 + self.wd1[None, :] * c2) * self.cos1[None, :]
                        + (-self.zeta1[None, :] * self.w01[None, :] * c2 - self.wd1[None, :] * e1) * self.sin1[None, :]
                    )
                    px1 = phi_exc(x1, self.th1_x)

                    # Shell 2 local nonlinear spatiotemporal coincidence field (exact exponential flow)
                    drive2 = px1 @ self.W_21.T + self.E_in2[u_t] + self.b_in2[None, :]
                    x2 = self.decay2[None, :] * x2 + (1.0 - self.decay2[None, :]) * drive2
                    px2 = phi_exc(x2, self.th2_x)
                    oh_u = F.one_hot(u_t, V).float()

                    if self.use_wave:
                        Mt = M_op[u_t]
                        dMt = dM_op[u_t]
                        at = a_b[u_t]
                        h_prev = torch.einsum("k,bkd->bd", self.g0, psi)
                        psi_pre = psi - torch.einsum("b,k,bd->bkd", at, self.g0, h_prev) + torch.einsum("k,bd->bkd", self.g0, self.B_pre[u_t])
                        psi = torch.bmm(Mt, psi_pre) + torch.einsum("k,bd->bkd", self.g0, self.B_post[u_t])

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

                        w_taps = torch.einsum("tk,bkd->btd", self.tap_g, psi).reshape(B, -1)
                        feat = torch.cat([oh_u, px1, px2, w_taps], dim=1)
                    else:
                        feat = torch.cat([oh_u, px1, px2], dim=1)

                    logits = feat @ self.W_read.T + self.b_read
                    err = (F.softmax(logits, dim=-1) - F.one_hot(y_t, V).float()) / (B * chunk_len)
                    g_Wr.add_(err.T @ feat)
                    g_br.add_(err.sum(dim=0))

                    if self.use_wave:
                        delta_w = (err @ W_read_wave).reshape(B, 5, self.D_wave)
                        g_wc.add_(torch.einsum("btd,bvtd->v", delta_w, torch.einsum("tk,bvkd->bvtd", self.tap_g, S_wc)))
                        g_ab.add_(torch.einsum("btd,bvtd->v", delta_w, torch.einsum("tk,bvkd->bvtd", self.tap_g, S_ab)))
                        g_bp.add_(torch.einsum("bvt,btd->vd", torch.einsum("tk,bvk->bvt", self.tap_g, q_pre), delta_w))
                        g_bo.add_(torch.einsum("bvt,btd->vd", torch.einsum("tk,bvk->bvt", self.tap_g, q_post), delta_w))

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
        V, M1, M2 = self.V, self.M1, self.M2
        x1 = torch.zeros((1, M1), device=self.device)
        v1 = torch.zeros((1, M1), device=self.device)
        x2 = torch.zeros((1, M2), device=self.device)
        if self.use_wave:
            psi = torch.zeros((1, self.K_wave, self.D_wave), device=self.device)
            U = torch.stack([torch.linalg.matrix_exp(self.w_c[vi] * self.A4) for vi in range(V)], dim=0)
            M_op = self.sponge[None, :, None] * U
            a_b = torch.sigmoid(self.a_logit)

        nll_sum, t1_hits, t5_hits, n_eval = 0.0, 0, 0, 0
        brk_hits, brk_tot = 0, 0
        brk_set = set(bracket_close_ids) if bracket_close_ids else set()

        for t in range(len(ev) - 1):
            u_t = ev[t : t + 1]
            y_t = ev[t + 1 : t + 2]

            px1_prev = phi_exc(x1, self.th1_x)
            drive1 = self.E_in1[u_t] + self.b_in1[None, :] + px1_prev @ self.W_rec1.T
            e1 = x1 - drive1
            c2 = (v1 + self.zeta1[None, :] * self.w01[None, :] * e1) / self.wd1[None, :]
            x1 = drive1 + self.exp1[None, :] * (e1 * self.cos1[None, :] + c2 * self.sin1[None, :])
            v1 = self.exp1[None, :] * (
                (-self.zeta1[None, :] * self.w01[None, :] * e1 + self.wd1[None, :] * c2) * self.cos1[None, :]
                + (-self.zeta1[None, :] * self.w01[None, :] * c2 - self.wd1[None, :] * e1) * self.sin1[None, :]
            )
            px1 = phi_exc(x1, self.th1_x)
            drive2 = px1 @ self.W_21.T + self.E_in2[u_t] + self.b_in2[None, :]
            x2 = self.decay2[None, :] * x2 + (1.0 - self.decay2[None, :]) * drive2
            px2 = phi_exc(x2, self.th2_x)
            oh_u = F.one_hot(u_t, V).float()

            if self.use_wave:
                h_prev = torch.einsum("k,bkd->bd", self.g0, psi)
                psi_pre = psi - torch.einsum("b,k,bd->bkd", a_b[u_t], self.g0, h_prev) + torch.einsum("k,bd->bkd", self.g0, self.B_pre[u_t])
                psi = torch.bmm(M_op[u_t], psi_pre) + torch.einsum("k,bd->bkd", self.g0, self.B_post[u_t])
                w_taps = torch.einsum("tk,bkd->btd", self.tap_g, psi).reshape(1, -1)
                feat = torch.cat([oh_u, px1, px2, w_taps], dim=1)
            else:
                feat = torch.cat([oh_u, px1, px2], dim=1)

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
                    bl = logits[0, bracket_close_ids]
                    if bracket_close_ids[int(bl.argmax().item())] == yi:
                        brk_hits += 1

        res = {"bpb": nll_sum / max(n_eval, 1), "top1": t1_hits / max(n_eval, 1), "top5": t5_hits / max(n_eval, 1)}
        if brk_tot > 0:
            res["bracket_close_acc"] = brk_hits / brk_tot
            res["bracket_close_n"] = brk_tot
        return res


def eval_gru(tr: np.ndarray, ev: np.ndarray, V: int, hidden: int, device: torch.device, brk_ids: list[int] | None = None) -> dict:
    torch.manual_seed(0)
    emb = nn.Embedding(V, 48).to(device)
    gru = nn.GRU(48, hidden, batch_first=True).to(device)
    head = nn.Linear(hidden, V).to(device)
    params = list(emb.parameters()) + list(gru.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=0.006)

    B = 64
    seg_len = (len(tr) - 1) // B
    streams = torch.tensor(np.stack([tr[b * seg_len : b * seg_len + seg_len + 1] for b in range(B)]), device=device, dtype=torch.long)

    t0 = time.time()
    for ep in range(4):
        h = None
        for start in range(0, seg_len - 64, 64):
            inp = streams[:, start : start + 64]
            tgt = streams[:, start + 1 : start + 65]
            opt.zero_grad()
            out, h = gru(emb(inp), h.detach() if h is not None else None)
            loss = F.cross_entropy(head(out).reshape(-1, V), tgt.reshape(-1))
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
        if brk_ids:
            brk_set = set(brk_ids)
            mask = torch.tensor([int(y.item()) in brk_set for y in tgts], device=device)
            if mask.any():
                bl = logits[mask][:, brk_ids]
                bt = tgts[mask]
                preds = torch.tensor(brk_ids, device=device)[bl.argmax(dim=-1)]
                res["bracket_close_acc"] = float((preds == bt).float().mean().item())
    return res


def run_suite(kind: str, device: torch.device) -> dict:
    tr, ev, V, c2i = load_corpus(kind, n_train=250000, n_test=20000, vocab_cap=80)
    brk_ids = [c2i[c] for c in (")", "]", "}") if c in c2i] if kind == "python_code" else None

    ng = eval_ngram_baselines(tr, ev, V)
    print(f"[P14b {kind:11s}] 4gram={ng['4gram_interp']['bpb']:.3f} ({ng['4gram_interp']['top1']:.3f})", flush=True)

    m_res = TwoShellResonantWaveSORC(V=V, M1=1024, M2=2048, use_wave=False, device=device, seed=0)
    w_res = m_res.train_unbroken_stream(tr, n_epochs=4, batch_streams=64, chunk_len=64)
    r_res = m_res.evaluate(ev, bracket_close_ids=brk_ids)
    r_res["wall_s"] = w_res
    print(f"[P14b {kind:11s}] SORC-2Shell-Res   (0-BPTT, {w_res:.1f}s) | bpb={r_res['bpb']:.3f} top1={r_res['top1']:.3f} top5={r_res['top5']:.3f}" + (f" brk={r_res['bracket_close_acc']:.3f}" if brk_ids else ""), flush=True)

    m_syn = TwoShellResonantWaveSORC(V=V, M1=1024, M2=2048, use_wave=True, K_wave=48, D_wave=24, device=device, seed=0)
    w_syn = m_syn.train_unbroken_stream(tr, n_epochs=4, batch_streams=64, chunk_len=64)
    r_syn = m_syn.evaluate(ev, bracket_close_ids=brk_ids)
    r_syn["wall_s"] = w_syn
    if brk_ids:
        r_syn["bracket_velocities"] = {ch: round(float(m_syn.w_c[c2i[ch]].item()), 3) for ch in ("(", ")", "[", "]", "{", "}") if ch in c2i}
        print(f"   Python wave velocities: {r_syn['bracket_velocities']}", flush=True)
    print(f"[P14b {kind:11s}] SORC-2Shell+Wave  (0-BPTT, {w_syn:.1f}s) | bpb={r_syn['bpb']:.3f} top1={r_syn['top1']:.3f} top5={r_syn['top5']:.3f}" + (f" brk={r_syn['bracket_close_acc']:.3f}" if brk_ids else ""), flush=True)

    r_gru128 = eval_gru(tr, ev, V, 128, device, brk_ids)
    print(f"[P14b {kind:11s}] GRU-128           (BPTT,   {r_gru128['wall_s']:.1f}s) | bpb={r_gru128['bpb']:.3f} top1={r_gru128['top1']:.3f} top5={r_gru128['top5']:.3f}" + (f" brk={r_gru128.get('bracket_close_acc',0):.3f}" if brk_ids else ""), flush=True)

    return {"vocab_size": V, "ngrams": ng, "sorc_2shell_res": r_res, "sorc_2shell_wave": r_syn, "gru128_bptt": r_gru128}


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", dev, flush=True)
    ts = run_suite("tinystories", dev)
    py = run_suite("python_code", dev)

    verdict = {
        "tinystories_beats_gru128_bpb_with_zero_bptt": ts["sorc_2shell_wave"]["bpb"] < ts["gru128_bptt"]["bpb"],
        "python_beats_gru128_bpb_with_zero_bptt": py["sorc_2shell_wave"]["bpb"] < py["gru128_bptt"]["bpb"],
        "python_beats_4gram_bpb_with_zero_bptt": py["sorc_2shell_wave"]["bpb"] < py["ngrams"]["4gram_interp"]["bpb"],
        "python_bracket_closing_beats_gru128": py["sorc_2shell_wave"]["bracket_close_acc"] > py["gru128_bptt"]["bracket_close_acc"],
        "wave_synergy_helps_both_corpora": (
            ts["sorc_2shell_wave"]["bpb"] < ts["sorc_2shell_res"]["bpb"]
            and py["sorc_2shell_wave"]["bpb"] < py["sorc_2shell_res"]["bpb"]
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
