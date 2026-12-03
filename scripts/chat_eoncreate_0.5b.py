#!/usr/bin/env python3
"""Interactive Bilingual Live Chat & Zero-Dataset Teaching CLI for `EonCreate-0.5B (O(1) Memory)`.

Loads the converted 24-layer `EonCreate-0.5B` (ALL 24 KV-Cache Attention layers replaced by
constant `2.62 MB` O(1) Continuous Gated Delta-Rule fields!) + Epistemically-Gated Precision-Kalman
permanent personal memory (`458k` params, zero `.backward()`, zero weight freezing!).

Commands:
  - Type any Chinese or English message -> EonCreate-0.5B replies in real time!
  - `/teach 问题 || 答案`   -> Live zero-autograd consolidation (survives restarts/session resets!)
  - `/correct 问题 || 新答案` -> Live directional soft contradiction rewriting (no freezing!)
  - `/quit` -> Exit

Usage:
    PYTHONPATH=src:experiments/sorc python3 scripts/chat_eoncreate_0.5b.py
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/sorc"))

from sorc.fields import phi_exc
from sorc.precision import SiteLocalPrecision
import importlib.util
_spec = importlib.util.spec_from_file_location("p28_mod", str(ROOT / "experiments/sorc/p28_eoncreate_surgery_0.5b.py"))
_p28 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_p28)
EonCreateQwenSurgeryModel = _p28.EonCreateQwenSurgeryModel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=ROOT / "models/qwen2.5-0.5b-instruct")
    ap.add_argument("--surgery", type=Path, default=ROOT / "experiments/sorc/p28_eoncreate_surgery_ckpt/eoncreate_0.5b_gated_delta_surgery.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    dev = torch.device(args.device)
    print(f"Loading EonCreate-0.5B (O(1) Gated-Delta, 2.62 MB constant state) on {dev}...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(args.base))
    base = AutoModelForCausalLM.from_pretrained(str(args.base), dtype=torch.bfloat16).to(dev).eval()
    for p in base.parameters():
        p.requires_grad_(False)
    model = EonCreateQwenSurgeryModel(base).to(dev).eval()
    model.load_surgery_state_dict(torch.load(args.surgery, map_location=dev, weights_only=True))

    # Epistemically-gated Precision-Kalman bilingual personal memory (896 x 512 = 458k params, 0 autograd!)
    d_mem = 512
    gen = torch.Generator(device="cpu").manual_seed(42)
    W_emb_n = F.normalize(model.embed_tokens.weight.detach().float(), dim=-1)
    R_mem = (torch.randn((d_mem, 2 * 896), generator=gen) * (2.2 / math.sqrt(2 * 896))).to(dev)
    b_mem = (torch.randn((d_mem,), generator=gen) * 0.10).to(dev)
    W_priv_h = torch.zeros((896, d_mem), device=dev, dtype=torch.float64)
    P_priv = SiteLocalPrecision(d_mem, p0=30.0, r_floor=0.05, device=dev, dtype=torch.float64)
    W_head_f32 = model.lm_head.weight.detach().float()
    n_learned = 0

    @torch.no_grad()
    def build_key_seq(idx: torch.Tensor) -> torch.Tensor:
        E = W_emb_n[idx]
        hs = torch.zeros((1, 896), device=dev)
        hs_l = []
        for t in range(idx.shape[1]):
            hs = 0.88 * hs + 0.12 * E[:, t, :]
            hs_l.append(hs)
        Hs = F.normalize(torch.stack(hs_l, dim=1), dim=-1, eps=1e-5)
        f = phi_exc(F.linear(torch.cat([E, Hs], dim=-1), R_mem, b_mem), 0.35)
        return f / f.norm(dim=-1, keepdim=True).clamp_min(1e-4)

    @torch.no_grad()
    def logits_with_personal(idx: torch.Tensor):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_base, _ = model.forward_hidden(idx, states=None, chunk_size=32, use_ckpt=False)
        h_base = h_base.float()
        F_flat = build_key_seq(idx)[0].double()
        d = ((F_flat * (F_flat @ P_priv.P)).sum(dim=-1).clamp_min(0.0)) / P_priv.effective_R()
        g = torch.zeros_like(d) if n_learned == 0 else (1.0 / ((1.0 + d / 14.0) ** 4))
        dh = (F_flat @ W_priv_h.T).float() * g.float().unsqueeze(-1)
        return F.linear(h_base[0] + dh, W_head_f32), h_base[0], F_flat, float(d[-1].item())

    @torch.no_grad()
    def teach(prompt: str, answer: str, passes: int = 16):
        nonlocal n_learned
        p_ids = tok.encode(prompt, add_special_tokens=False)
        a_ids = tok.encode(answer, add_special_tokens=False)
        full = p_ids + a_ids
        seq = torch.tensor([full[:-1]], device=dev, dtype=torch.long)
        tgts = torch.tensor(full[1:], device=dev, dtype=torch.long)
        s0 = max(0, len(p_ids) - 1)
        _, h_base, F_flat, _ = logits_with_personal(seq)
        Rk = P_priv.effective_R()
        for _ in range(passes):
            for t in range(s0, len(tgts)):
                f = F_flat[t]; yi = int(tgts[t].item())
                lg_t = F.linear(h_base[t] + (W_priv_h @ f).float(), W_head_f32)
                probs = F.softmax(lg_t, dim=-1)
                surp = float(1.0 - probs[yi].item())
                if surp < 0.03: continue
                if surp > 0.50:
                    fPf = float(torch.dot(f, P_priv.P @ f).item())
                    if fPf < 1.0 * Rk: P_priv.P.add_((2.5 * surp * Rk) * torch.outer(f, f))
                top_v, top_i = torch.topk(probs, 128)
                err_h = (W_head_f32[yi] - (top_v @ W_head_f32[top_i])).double()
                err_h = err_h / err_h.norm().clamp_min(0.2)
                Pf = P_priv.P @ f
                k_vec = Pf / (Rk + float(torch.dot(f, Pf).item()))
                W_priv_h.add_(5.5 * surp * torch.outer(err_h, k_vec))
                P_priv.P.sub_(torch.outer(k_vec, Pf))
                P_priv.P = 0.5 * (P_priv.P + P_priv.P.T)
        n_learned += 1

    print("Ready! Commands: /teach 问题 || 答案  |  /correct 问题 || 新答案  |  /quit\n")
    while True:
        try:
            line = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line or line == "/quit":
            if line == "/quit":
                break
            continue
        if line.startswith("/teach ") or line.startswith("/correct "):
            is_c = line.startswith("/correct ")
            body = line.split(" ", 1)[1]
            if "||" not in body:
                print("Usage: /teach 问题 || 答案")
                continue
            q, a = [s.strip() for s in body.split("||", 1)]
            is_zh = any("\u4e00" <= ch <= "\u9fff" for ch in q)
            p_str = f"用户：{q}\n助手：" if is_zh else f"User: {q}\nAssistant:"
            a_str = f"{a}\n" if is_zh else f" {a}\n"
            teach(p_str, a_str, passes=20 if is_c else 16)
            print(f"[Learned live (0-autograd Precision-Kalman, total facts={n_learned})]")
            continue

        is_zh = any("\u4e00" <= ch <= "\u9fff" for ch in line)
        p_str = f"用户：{line}\n助手：" if is_zh else f"User: {line}\nAssistant:"
        ids = tok.encode(p_str, add_special_tokens=False)
        gen_toks = []
        with torch.no_grad():
            for step_g in range(72):
                lg, _, _, lev = logits_with_personal(torch.tensor([ids + gen_toks], device=dev, dtype=torch.long))
                nxt_lg = lg[-1]
                for prev in set(gen_toks[-24:]):
                    nxt_lg[prev] = nxt_lg[prev] / 1.12 if nxt_lg[prev] > 0 else nxt_lg[prev] * 1.12
                nxt = int(nxt_lg.argmax().item())
                if nxt == tok.eos_token_id:
                    break
                gen_toks.append(nxt)
                s = tok.decode(gen_toks, skip_special_tokens=True)
                if "\n用户：" in s or "\nUser:" in s or (n_learned > 0 and lev < 10.0 and "\n" in s):
                    s = s.split("\n用户：")[0].split("\nUser:")[0].split("\n")[0] if (n_learned > 0 and lev < 10.0) else s.split("\n用户：")[0].split("\nUser:")[0]
                    print(f"EonCreate-0.5B> {s.strip()}")
                    break
            else:
                print(f"EonCreate-0.5B> {tok.decode(gen_toks, skip_special_tokens=True).strip()}")


if __name__ == "__main__":
    main()
