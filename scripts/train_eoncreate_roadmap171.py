#!/usr/bin/env python3
"""Roadmap 171 Trainer for `EonCreate-139M` (`EmergentContinuumField`) on Cluster (`node09` Blackwell 32GB)!

Executes the exact 2-phase strategic curriculum from `docs/171-EonCreate科学直觉先验与多学科演化部署路线-20261203.md`
starting directly from our trained `139.4M` (`64` homogeneous units) checkpoint:

  Phase 1 — **7-Discipline Numerical & Scientific Intuition (`data/science_intuition/`)**:
      Feeds exact 5-decimal numerical simulators (`sim_7disciplines`: Physics, Geometry 3D SDF/Ray,
      Algebra eigenvalues/poly, Biology ODEs, Chemistry kinetics, Astronomy Kepler, Meteorology Lorenz-96)
      + real public scientific databases (`QM9` quantum chemistry, `SwissProt` proteins, `MATH` 7-subfield,
      `CAMEL` physics/chem/bio/math, `SDSS` real astronomical spectra) mixed with 25% bilingual textbook anchor.
  Phase 2 — **Scientific Papers Symbolic Alignment & Consolidation (`data/science_papers/`)**:
      Dynamically loads ALL available full-text paper shards (`arXiv`, `PubMed`, `peS2o` — picking up any
      shards that finished downloading during Phase 1!) alongside scientific intuition & textbooks, anchoring
      formal equations and scientific prose directly onto Phase 1's numerical intuition, then cosine-annealing
      cleanly to `lr=2e-5`!

Uses our empirically validated **gentle permanent multi-paradigm loss** (learned from the A/B experiment!):
  - `NTP (1.0) + MTP(t+2, t+4) (0.15) + Continuous Text-JEPA 16-step (0.20)` during Phase 1 & early Phase 2;
  - Pure clean NTP consolidation during the final 20% of Phase 2 so both numerical precision AND prose PPL peak!
  - Homeostatic gate regulation (`target_activation=0.45`) so dormant units wake up into active scientific specialists!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sorc import EmergentContinuumField, EmergentFieldConfig


def _atomic_save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def scan_dir_shards(d: Path) -> tuple[list[tuple[str, np.ndarray]], dict[str, np.ndarray]]:
    tr, ev = [], {}
    if not d.exists():
        return tr, ev
    for p in sorted(d.glob("*_tokens.npy")):
        if p.name.endswith("_eval_tokens.npy"):
            arr = np.load(p, mmap_mode="r")
            if len(arr) >= 2048:
                ev[p.name.replace("_eval_tokens.npy", "")] = arr
        else:
            arr = np.load(p, mmap_mode="r")
            if len(arr) >= 4096:
                tr.append((p.name.replace("_tokens.npy", ""), arr))
    return tr, ev


class GentleMultiHorizonHeads(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.mtp2 = nn.Sequential(nn.Linear(d_model, d_model, bias=False), nn.SiLU(), nn.Linear(d_model, d_model, bias=False))
        self.mtp4 = nn.Sequential(nn.Linear(d_model, d_model, bias=False), nn.SiLU(), nn.Linear(d_model, d_model, bias=False))
        self.jepa = nn.Sequential(nn.Linear(d_model, d_model, bias=False), nn.SiLU(), nn.Linear(d_model, d_model, bias=False))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)


@torch.no_grad()
def eval_science_and_general(model: EmergentContinuumField, tok: Tokenizer, ev_map: dict[str, np.ndarray], dev: torch.device, ctx: int, amp_dtype, label: str) -> dict:
    model.eval()
    metrics, gate_prof = {}, {}
    for name, arr in ev_map.items():
        ev_t = torch.from_numpy(np.array(arr[: min(len(arr), 8192)], dtype=np.int64)).to(dev, dtype=torch.long)
        nll, t1, nt = 0.0, 0, 0
        stride = ctx // 2
        g_acc, g_cnt = None, 0
        for st in range(0, len(ev_t) - ctx - 1, stride):
            ch = ev_t[st : st + ctx + 1].unsqueeze(0)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                lg, _, aux = model(ch[:, :-1], chunk_size=32)
            lg_f = lg[0, stride:].float()
            tg = ch[0, stride + 1 :]
            nll += float(F.cross_entropy(lg_f, tg, reduction="sum").item())
            t1 += int((lg_f.argmax(-1) == tg).sum().item())
            nt += len(tg)
            gl = [g.detach().cpu().numpy() for g in aux["layer_gates"]]
            g_acc = [x.copy() for x in gl] if g_acc is None else [a + b for a, b in zip(g_acc, gl)]
            g_cnt += 1
        if nt > 0:
            metrics[name] = {"ppl": round(math.exp(min(nll / nt, 20.0)), 2), "top1": round(t1 / nt, 4)}
            gate_prof[name] = [[round(float(v / g_cnt), 4) for v in a] for a in g_acc]

    roles = EmergentContinuumField.classify_emergent_roles(gate_prof, trunk_min_act=0.50, trunk_max_spread=0.22, branch_min_spread=0.20, dormant_max_act=0.12)
    mean_gate = float(np.mean([v for d in gate_prof.values() for l in d for v in l])) if gate_prof else 0.0

    # Diagnostic scientific intuition + paper prompts!
    eos_id = tok.token_to_id("<|endoftext|>")
    prompts = [
        ("Sim-Poly",    "[SIM:Algebra:PolyFactor] x^2 + (-5)*x + (6) = 0 =>"),
        ("Sim-Kepler",  "[SIM:Astronomy:KeplerOrbit] a=4.0000AU e=0.5000 =>"),
        ("Sim-SDF3D",   "[SIM:Geometry:SDF3D] p=(1.0000,0.0000,0.0000) sph(c=(0.000,0.000,0.000),r=0.500)"),
        ("arXiv-Phys",  "arXiv Paper\nabstract: In this work, we study the continuous-time evolution of magnetostatic fields"),
        ("Chinese-Sci", "量子力学是现代物理学的重要支柱之一，它主要研究"),
    ]
    samples = {}
    for lb, pt in prompts:
        ids = tok.encode(pt).ids
        seq = torch.tensor([ids], device=dev, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            lg, st_m, _ = model(seq, states=None, chunk_size=32)
        nlg = lg[0, -1].float(); gen = []
        for _ in range(56):
            for prev in set(gen[-20:]):
                nlg[prev] = nlg[prev] / 1.12 if nlg[prev] > 0 else nlg[prev] * 1.12
            vals, idxs = torch.topk(nlg / 0.35, 20)
            nxt = int(idxs[torch.multinomial(F.softmax(vals, dim=-1), 1).item()].item())
            if nxt == eos_id: break
            gen.append(nxt)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                lg, st_m, _ = model(torch.tensor([[nxt]], device=dev), states=st_m, chunk_size=1)
            nlg = lg[0, -1].float()
        samples[lb] = tok.decode(gen).strip()

    print(f"\n=== [{label}] mean_gate={mean_gate:.3f} | roles={roles['role_counts']} ===", flush=True)
    print("  PPLs:", {k: v["ppl"] for k, v in metrics.items()}, flush=True)
    for lb, s in samples.items():
        print(f"  [{lb:11s}] {s[:160]}", flush=True)
    model.train()
    return {"label": label, "mean_gate": round(mean_gate, 4), "roles": roles["role_counts"], "eval": metrics, "samples": samples}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tok-path", type=Path, default=Path("experiments/sorc/p30_eoncreate_50m_scratch/bpe_16384.json"))
    ap.add_argument("--phase1-steps", type=int, default=5000, help="7-discipline numerical + scientific database intuition steps")
    ap.add_argument("--phase2-steps", type=int, default=6000, help="arXiv/PubMed/peS2o scientific paper alignment + clean consolidation steps")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--max-seconds", type=float, default=41400.0)
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(str(args.tok_path))
    V = tok.get_vocab_size()

    sd = torch.load(args.init_ckpt, map_location=dev, weights_only=True)
    cfg_d = dict(sd["cfg"])
    cfg_d["target_activation"] = 0.45
    cfg = EmergentFieldConfig(**cfg_d)
    model = EmergentContinuumField(cfg, seed=0).to(dev)
    model.load_state_dict(sd["model"])
    aux_heads = GentleMultiHorizonHeads(cfg.d_model).to(dev)

    # Scan initial datasets
    intu_tr, intu_ev = scan_dir_shards(Path("data/science_intuition"))
    gen_tr, gen_ev = scan_dir_shards(Path("data/hf_textbooks"))
    assert len(intu_tr) > 0, "No shards in data/science_intuition!"

    print(f"=== Roadmap 171 Trainer | model={model.count_params()/1e6:.1f}M ({model.total_units()} units) ===", flush=True)
    print(f"  Phase 1 Intuition shards ({len(intu_tr)}): {[n for n, _ in intu_tr]} ({sum(len(a) for _,a in intu_tr)/1e6:.1f}M tok)", flush=True)
    print(f"  General Anchor shards    ({len(gen_tr)}): {[n for n, _ in gen_tr]} ({sum(len(a) for _,a in gen_tr)/1e6:.1f}M tok)", flush=True)

    all_params = list(model.parameters()) + list(aux_heads.parameters())
    opt = torch.optim.AdamW(all_params, lr=args.lr, weight_decay=0.03, betas=(0.9, 0.95), fused=True)
    run_mod = torch.compile(model) if args.compile else model
    rng = np.random.default_rng(1712026)

    tot_steps = args.phase1_steps + args.phase2_steps
    warmup = 200
    ckpt_p = args.out_dir / "latest.pt"
    history = []

    # Pick balanced eval subset (all science eval + key general eval)
    def build_eval_map():
        _, p_ev = scan_dir_shards(Path("data/science_papers"))
        ev = {}
        for k, v in intu_ev.items(): ev[k] = v
        for k, v in p_ev.items(): ev[k] = v
        for k in ("cosmo_math", "cosmo_stanford", "zh_fineweb_edu"):
            if k in gen_ev: ev[k] = gen_ev[k]
        return ev

    history.append(eval_science_and_general(model, tok, build_eval_map(), dev, args.ctx, amp_dtype, "0_Before_Roadmap171"))

    def run_phase(phase_name: str, pool: list[tuple[str, np.ndarray]], weights: np.ndarray, n_steps: int, step_offset: int, use_aux_until: int):
        model.train(); aux_heads.train()
        t_ph = time.time()
        for si in range(n_steps):
            if args.max_seconds > 0 and (time.time() - t0) >= args.max_seconds:
                return step_offset + si, True
            g_st = step_offset + si
            if g_st < warmup:
                lr_now = args.lr * float(g_st + 1) / float(warmup)
            else:
                prog = (g_st - warmup) / max(1, tot_steps - warmup)
                lr_now = args.lr * (0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups: pg["lr"] = lr_now

            use_aux = (si < use_aux_until)
            opt.zero_grad(set_to_none=True)
            ntp_acc, aux_acc, g_acc = 0.0, 0.0, 0.0

            for _ in range(args.grad_accum):
                chosen = rng.choice(len(pool), size=args.batch_size, p=weights)
                seqs = []
                for ci in chosen:
                    arr = pool[ci][1]
                    pos = int(rng.integers(0, len(arr) - args.ctx - 5))
                    seqs.append(arr[pos : pos + args.ctx + 1])
                ch = torch.from_numpy(np.stack(seqs).astype(np.int64)).to(dev, dtype=torch.long, non_blocking=True)
                inp, tgt = ch[:, :-1], ch[:, 1:]

                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    lg, _, aux = run_mod(inp, chunk_size=32)
                    h = aux["hidden"]
                    l_ntp = F.cross_entropy(lg.reshape(-1, V), tgt.reshape(-1))
                    l_aux = torch.zeros((), device=dev, dtype=torch.float32)
                    if use_aux:
                        # Gentle MTP (t+2, t+4) + Continuous Text-JEPA (future 16 tokens) — zero destructive noise!
                        lg2 = model.head(h[:, :-1] + aux_heads.mtp2(h[:, :-1]))
                        lg4 = model.head(h[:, :-3] + aux_heads.mtp4(h[:, :-3]))
                        l_mtp = 0.10 * F.cross_entropy(lg2.reshape(-1, V), tgt[:, 1:].reshape(-1)) + 0.05 * F.cross_entropy(lg4.reshape(-1, V), tgt[:, 3:].reshape(-1))
                        with torch.no_grad():
                            hf = F.avg_pool1d(h.detach().float().transpose(1, 2), kernel_size=16, stride=1).transpose(1, 2)
                            tj = F.normalize(hf[:, 1:], dim=-1)
                        pj = F.normalize(aux_heads.jepa(h[:, :-16]).float(), dim=-1)
                        l_jepa = 0.20 * (1.0 - (pj * tj).sum(dim=-1)).mean()
                        l_aux = l_mtp + l_jepa
                    loss = (l_ntp + l_aux + 0.015 * aux["energy_loss"]) / float(args.grad_accum)
                loss.backward()
                ntp_acc += float(l_ntp.item()) / float(args.grad_accum)
                aux_acc += float(l_aux.item()) / float(args.grad_accum)
                g_acc += float(torch.cat(aux["layer_gates"]).mean().item()) / float(args.grad_accum)

            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()

            if si in (0, 500, 1000, 2000, 3000, 4000, 5000, n_steps - 1) or (si > 0 and si % 1000 == 0):
                print(
                    f"  [{phase_name} {si+1:4d}/{n_steps} ({time.time()-t_ph:6.1f}s) lr={lr_now:.2e}] "
                    f"NTP={ntp_acc:.3f} (PPL={math.exp(min(ntp_acc,15)):5.1f}) AUX={aux_acc:.3f} gate={g_acc:.3f}",
                    flush=True,
                )
            if si > 0 and si % 1000 == 0:
                _atomic_save({"step": int(sd.get("step", 0)) + g_st + 1, "phase": phase_name, "model": model.state_dict(), "cfg": cfg.__dict__}, ckpt_p)

        _atomic_save({"step": int(sd.get("step", 0)) + step_offset + n_steps, "phase": phase_name, "model": model.state_dict(), "cfg": cfg.__dict__}, ckpt_p)
        return step_offset + n_steps, False

    # ---- PHASE 1: 75% Scientific Intuition (10 shards, upweight sim_7disciplines 2x!) + 25% General Anchor ----
    p1_pool = intu_tr + gen_tr
    p1_w = []
    for n, _ in intu_tr:
        p1_w.append(2.0 if "sim_7" in n else 1.0)
    w_intu = np.array(p1_w, dtype=np.float64); w_intu = 0.75 * w_intu / w_intu.sum()
    w_gen = np.full(len(gen_tr), 0.25 / max(len(gen_tr), 1), dtype=np.float64)
    p1_weights = np.concatenate([w_intu, w_gen]) if gen_tr else (w_intu / w_intu.sum())
    print(f"\n>>> Starting Phase 1: 7-Discipline Numerical & Scientific Intuition ({args.phase1_steps} steps) <<<", flush=True)
    cur_st, stopped = run_phase("P1_SciIntuition", p1_pool, p1_weights, args.phase1_steps, 0, use_aux_until=args.phase1_steps)
    history.append(eval_science_and_general(model, tok, build_eval_map(), dev, args.ctx, amp_dtype, "1_After_SciIntuition"))
    (args.out_dir / "roadmap171_history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    if not stopped:
        # ---- PHASE 2: Dynamically rescan `data/science_papers/` (arXiv + PubMed + peS2o!) ----
        pap_tr, _ = scan_dir_shards(Path("data/science_papers"))
        print(f"\n>>> Starting Phase 2: Full-Text Scientific Papers Alignment ({len(pap_tr)} paper shards: {[n for n,_ in pap_tr]}, {sum(len(a) for _,a in pap_tr)/1e6:.1f}M tok) <<<", flush=True)
        # 55% Scientific Papers + 25% 7-Discipline Numerical Intuition + 20% Bilingual Textbook Anchor
        p2_pool = pap_tr + intu_tr + gen_tr
        wp = np.full(len(pap_tr), 0.55 / max(len(pap_tr), 1)) if pap_tr else np.array([])
        wi = np.full(len(intu_tr), 0.25 / max(len(intu_tr), 1))
        wg = np.full(len(gen_tr), 0.20 / max(len(gen_tr), 1)) if gen_tr else np.array([])
        p2_weights = np.concatenate([wp, wi, wg]); p2_weights /= p2_weights.sum()
        # Final 20% of Phase 2 turns off aux heads for pure clean cosine consolidation!
        cur_st, _ = run_phase("P2_SciPapers", p2_pool, p2_weights, args.phase2_steps, cur_st, use_aux_until=int(args.phase2_steps * 0.80))
        history.append(eval_science_and_general(model, tok, build_eval_map(), dev, args.ctx, amp_dtype, "2_After_SciPapers_Consolidated"))
        (args.out_dir / "roadmap171_history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== ROADMAP 171 TRAINING COMPLETE in {(time.time()-t0)/60:.1f} min -> {ckpt_p} ===", flush=True)


if __name__ == "__main__":
    main()
