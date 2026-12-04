#!/usr/bin/env python3
"""Strict A/B Clean Consolidation Experiment:
Compares identical 2,500-step clean NTP cosine-annealing consolidation (`lr: 2e-4 -> 1.5e-5`,
identical RNG data stream, identical homeostatic `target_activation=0.50`, `lam_homeo=0.01`)
starting from:
  - Group A: Post-All-5-Paradigm (`MTP + JEPA + FIM + Denoise + Contrastive`) `50M` checkpoint
  - Group B: Pure-NTP baseline `50M` checkpoint (never saw the 5-paradigm curriculum)

Logs full 10-domain held-out PPL, Top-1, mean active gate, emergent roles, and 6 live
generation samples BEFORE and AFTER consolidation into `<out-dir>/ab_result.json`!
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
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from sorc import EmergentContinuumField, EmergentFieldConfig
from train_eoncreate_multiparadigm import _atomic_save, eval_and_sample, load_shards


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--init-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, nargs="+", default=[Path("data/hf_textbooks"), Path("experiments/sorc/p30_eoncreate_50m_scratch")])
    ap.add_argument("--tok-path", type=Path, default=Path("experiments/sorc/p30_eoncreate_50m_scratch/bpe_16384.json"))
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--lam-homeo", type=float, default=0.01)
    ap.add_argument("--target-act", type=float, default=0.50)
    ap.add_argument("--seed", type=int, default=20261203)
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
    _, tr_arrs, ev_map = load_shards(args.data_dir)

    sd = torch.load(args.init_ckpt, map_location=dev, weights_only=True)
    cfg_d = dict(sd["cfg"])
    cfg_d["target_activation"] = args.target_act
    cfg = EmergentFieldConfig(**cfg_d)
    model = EmergentContinuumField(cfg, seed=0).to(dev)
    if "units_per_layer" in sd:
        for li, tk in enumerate(sd["units_per_layer"]):
            while len(model.layers[li].units) < tk: model.birth_unit(li)
            while len(model.layers[li].units) > tk: model.layers[li].units.pop()
    model.load_state_dict(sd["model"])
    print(f"=== A/B Clean Consolidation [{args.tag}] | init={args.init_ckpt} | steps={args.steps} ({args.steps*args.batch_size*args.grad_accum*args.ctx/1e6:.1f}M tok) ===", flush=True)

    pre_eval = eval_and_sample(model, tok, ev_map, dev, args.ctx, amp_dtype, f"{args.tag}_PRE")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.03, betas=(0.9, 0.95), fused=True)
    run_mod = torch.compile(model) if args.compile else model
    rng = np.random.default_rng(seed=args.seed)  # IDENTICAL data stream for Group A and Group B!
    warmup = 100
    t_tr = time.time()
    model.train()

    for st in range(args.steps):
        if st < warmup:
            lr_now = args.lr * float(st + 1) / float(warmup)
        else:
            prog = (st - warmup) / max(1, args.steps - warmup)
            lr_now = args.lr * (0.075 + 0.925 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        opt.zero_grad(set_to_none=True)
        ce_acc, g_acc = 0.0, 0.0
        for _ in range(args.grad_accum):
            sh_ids = rng.integers(0, len(tr_arrs), size=args.batch_size)
            seqs = [tr_arrs[si][int(rng.integers(0, len(tr_arrs[si]) - args.ctx - 2)) :][: args.ctx + 1] for si in sh_ids]
            ch = torch.from_numpy(np.stack(seqs).astype(np.int64)).to(dev, dtype=torch.long, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                lg, _, aux = run_mod(ch[:, :-1], chunk_size=32)
                loss_ce = F.cross_entropy(lg.reshape(-1, V), ch[:, 1:].reshape(-1))
                loss = (loss_ce + args.lam_homeo * aux["energy_loss"]) / float(args.grad_accum)
            loss.backward()
            ce_acc += float(loss_ce.item()) / float(args.grad_accum)
            g_acc += float(torch.cat(aux["layer_gates"]).mean().item()) / float(args.grad_accum)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if st in (0, 500, 1000, 1500, 2000, args.steps - 1):
            print(f"  [{args.tag} step={st+1:4d}/{args.steps} ({time.time()-t_tr:5.1f}s) lr={lr_now:.2e}] CE={ce_acc:.4f} (PPL={math.exp(min(ce_acc,15)):5.2f}) gate={g_acc:.3f}", flush=True)

    post_eval = eval_and_sample(model, tok, ev_map, dev, args.ctx, amp_dtype, f"{args.tag}_POST")
    ckpt_p = args.out_dir / "latest.pt"
    _atomic_save({"step": int(sd.get("step", 0)) + args.steps, "tag": args.tag, "model": model.state_dict(), "cfg": cfg.__dict__, "units_per_layer": [len(l.units) for l in model.layers]}, ckpt_p)

    pre_mean = float(np.mean([v["ppl"] for v in pre_eval["eval"].values()]))
    post_mean = float(np.mean([v["ppl"] for v in post_eval["eval"].values()]))
    out = {
        "tag": args.tag,
        "init_ckpt": str(args.init_ckpt),
        "steps": args.steps,
        "wall_s": round(time.time() - t0, 1),
        "pre_mean10_ppl": round(pre_mean, 3),
        "post_mean10_ppl": round(post_mean, 3),
        "pre": pre_eval,
        "post": post_eval,
    }
    (args.out_dir / "ab_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== DONE [{args.tag}] mean10 PPL: {pre_mean:.2f} -> {post_mean:.2f} ({time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
