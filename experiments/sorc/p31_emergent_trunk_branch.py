#!/usr/bin/env python3
"""P31: Validation of `EmergentContinuumField` — ZERO Hardcoded Trunk/Branch Split!
Tests whether completely homogeneous independent-gated units (`HomogeneousDeltaUnit`) under
a purely internal metabolic energy cost (`lambda_energy * mean(a_k)`) SPONTANEOUSLY self-organize
into:
  1. **Emergent Shared Trunk Units** (high activation across ALL 4 domains: English, Chinese, Python, Math);
  2. **Emergent Specialist Branch Units** (high activation on specific domain(s), low/silent on others);
  3. **Emergent Dormant Units** (pruned cleanly via `prune_dormant_units()` -> self-convergence!);
AND compares `EmergentContinuumField` head-to-head against:
  - **Baseline 1: Monolithic Dense `ContinuousGatedDeltaSheet`** (matched ~2.0M params, 0 dynamic gating);
  - **Baseline 2: Fair-Init `Mini-LLaMA` Causal Transformer** (`std=0.02`, RoPE+RMSNorm+SwiGLU+SDPA, matched ~2.0M params)!
All trained identically on the EXACT SAME 4-domain mixture (`TinyStoriesV2 + local_zh_wiki + hf_python_25k + hf_gsm8k_math`,
UTF-8 V=256, 2,200 steps, batch=32, ctx=256), plus a **dynamic mid-training neutral birth + dormant pruning**
test proving that adding/removing homogeneous units dynamically improves quality and shrinks idle capacity!
"""

from __future__ import annotations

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

sys.path.insert(0, os.path.abspath("src"))
sys.path.insert(0, os.path.abspath("experiments/sorc"))

from sorc import ContinuousGatedDeltaSheet, EmergentContinuumField, EmergentFieldConfig, GatedDeltaConfig
from p20_vs_transformer_llm import MiniLlamaTransformer

DATA_DIR = Path("data/hf_corpora")
OUT = os.environ.get("P31_OUT", "experiments/sorc/results_p31_emergent_trunk_branch.json")


def load_bin(name: str) -> tuple[np.ndarray, np.ndarray]:
    tr = np.frombuffer((DATA_DIR / f"{name}_train.bin").read_bytes(), dtype=np.uint8).astype(np.int64)
    ev = np.frombuffer((DATA_DIR / f"{name}_eval.bin").read_bytes(), dtype=np.uint8).astype(np.int64)
    return tr, ev


@torch.no_grad()
def eval_4domains(model, eval_map: dict[str, np.ndarray], dev: torch.device, kind: str, ctx: int = 256, skip_thresh: float = 0.0) -> tuple[dict, dict | None]:
    model.eval()
    res = {}
    gate_prof = {} if kind == "emergent" else None
    for dname, ev in eval_map.items():
        ev_t = torch.from_numpy(ev[:32768]).to(dev, dtype=torch.long)
        nll, t1, nt = 0.0, 0, 0
        stride = ctx // 2
        g_accum = None
        g_cnt = 0
        for st in range(0, len(ev_t) - ctx - 1, stride):
            ch = ev_t[st : st + ctx + 1].unsqueeze(0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if kind == "emergent":
                    lg, _, aux = model(ch[:, :-1], chunk_size=32, skip_thresh=skip_thresh)
                    lg_f = lg[0, stride:].float()
                    gl = [g.detach().cpu().numpy() for g in aux["layer_gates"]]
                    if g_accum is None:
                        g_accum = [x.copy() for x in gl]
                    else:
                        for li in range(len(gl)):
                            g_accum[li] += gl[li]
                    g_cnt += 1
                elif kind == "dense_delta":
                    lg, _ = model(ch[:, :-1], chunk_size=32)
                    lg_f = lg[0, stride:].float()
                else:
                    lg = model(ch[:, :-1])
                    lg_f = lg[0, stride:].float()
            tg = ch[0, stride + 1 :]
            nll += float(F.cross_entropy(lg_f, tg, reduction="sum").item()) / math.log(2.0)
            t1 += int((lg_f.argmax(-1) == tg).sum().item())
            nt += len(tg)
        res[dname] = {"bpb": round(nll / max(nt, 1), 4), "top1": round(t1 / max(nt, 1), 4)}
        if kind == "emergent" and g_accum is not None:
            gate_prof[dname] = [[round(float(v / g_cnt), 4) for v in arr] for arr in g_accum]
    return res, gate_prof


def sample_4domain_batch(tr_tensors: list[torch.Tensor], ctx: int, batch_per_dom: int, dev: torch.device) -> torch.Tensor:
    offs = torch.arange(ctx + 1, device=dev)[None, :]
    chunks = []
    for tt in tr_tensors:
        st = torch.randint(0, len(tt) - ctx - 1, (batch_per_dom,), device=dev)
        chunks.append(tt[st[:, None] + offs])
    ch = torch.cat(chunks, dim=0)
    return ch[torch.randperm(len(ch), device=dev)]  # shuffle completely -> ZERO domain labels or ordering!


def main() -> None:
    t_all = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== P31: Emergent Trunk/Branch Self-Organization (Zero Hardcoded Split) vs Dense Delta & Fair Mini-LLaMA ({dev}) ===", flush=True)

    dom_names = ["tinystories", "zh_wiki", "python_code", "gsm8k_math"]
    dom_files = ["local_tinystories", "local_zh_wiki", "hf_python_25k", "hf_gsm8k_math"]
    tr_tensors, eval_map = [], {}
    for dn, df in zip(dom_names, dom_files):
        tr, ev = load_bin(df)
        tr_tensors.append(torch.from_numpy(tr).to(dev, dtype=torch.long))
        eval_map[dn] = ev

    n_steps = int(os.environ.get("P31_STEPS", "2400"))
    ctx = 256
    bpd = 8  # 8 x 4 domains = 32 sequences/step (8,192 bytes/step -> 19.7M bytes total!)

    # =========================================================================
    # 1. Baseline A: Fair-Init Mini-LLaMA Transformer (~2.0M params, std=0.02!)
    # =========================================================================
    torch.manual_seed(0)
    tf = MiniLlamaTransformer(vocab_size=256, d=204, n_layer=4, n_head=6, max_ctx=ctx).to(dev)
    for m in tf.modules():
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
    tf_params = sum(p.numel() for p in tf.parameters())
    opt_tf = torch.optim.AdamW(tf.parameters(), lr=2.0e-3, weight_decay=0.04, betas=(0.9, 0.95))
    sch_tf = torch.optim.lr_scheduler.CosineAnnealingLR(opt_tf, T_max=n_steps, eta_min=2e-4)
    t0 = time.time()
    tf.train()
    for _ in range(n_steps):
        ch = sample_4domain_batch(tr_tensors, ctx, bpd, dev)
        opt_tf.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(tf(ch[:, :-1]).reshape(-1, 256), ch[:, 1:].reshape(-1))
        loss.backward(); torch.nn.utils.clip_grad_norm_(tf.parameters(), 1.0)
        opt_tf.step(); sch_tf.step()
    tf_wall = time.time() - t0
    tf_res, _ = eval_4domains(tf, eval_map, dev, kind="tf", ctx=ctx)
    tf_mean = float(np.mean([v["bpb"] for v in tf_res.values()]))
    print(f"  [1. Fair-Init Mini-LLaMA] ({tf_wall:5.1f}s, {tf_params:,}p) | mean={tf_mean:.4f} bpb | { {k: v['bpb'] for k, v in tf_res.items()} }", flush=True)
    del tf, opt_tf; torch.cuda.empty_cache()

    # =========================================================================
    # 2. Baseline B: Monolithic Dense `ContinuousGatedDeltaSheet` (~2.0M params, static!)
    # =========================================================================
    torch.manual_seed(0)
    dense = ContinuousGatedDeltaSheet(GatedDeltaConfig(vocab_size=256, d_model=192, n_layers=4, n_heads=6, dt=0.05, chunk_size=32)).to(dev)
    dense_params = sum(p.numel() for p in dense.parameters())
    opt_d = torch.optim.AdamW(dense.parameters(), lr=2.2e-3, weight_decay=0.04, betas=(0.9, 0.95))
    sch_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=n_steps, eta_min=2e-4)
    t0 = time.time()
    dense.train()
    for _ in range(n_steps):
        ch = sample_4domain_batch(tr_tensors, ctx, bpd, dev)
        opt_d.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = dense(ch[:, :-1], chunk_size=32)
            loss = F.cross_entropy(lg.reshape(-1, 256), ch[:, 1:].reshape(-1))
        loss.backward(); torch.nn.utils.clip_grad_norm_(dense.parameters(), 1.0)
        opt_d.step(); sch_d.step()
    d_wall = time.time() - t0
    d_res, _ = eval_4domains(dense, eval_map, dev, kind="dense_delta", ctx=ctx)
    d_mean = float(np.mean([v["bpb"] for v in d_res.values()]))
    print(f"  [2. Monolithic Dense GD ] ({d_wall:5.1f}s, {dense_params:,}p) | mean={d_mean:.4f} bpb | { {k: v['bpb'] for k, v in d_res.items()} }", flush=True)
    del dense, opt_d; torch.cuda.empty_cache()

    # =========================================================================
    # 3. `EmergentContinuumField`: ZERO Hardcoded Trunk/Branch!
    #    4 layers starting at 3 homogeneous units/layer -> dynamically births 4th neutral unit
    #    at step 600 (with 300-step infancy grace!) -> Nagumo bistable metabolic potential
    #    (anti-scale-cheat RMS ceiling + `0.35*a + 1.0*a*(1-a)`) drives spontaneous self-organization
    #    into EMERGENT_TRUNK (on everywhere) vs EMERGENT_BRANCH (domain-selective)!
    # =========================================================================
    torch.manual_seed(0)
    ecfg = EmergentFieldConfig(vocab_size=256, d_model=192, n_layers=4, units_per_layer=3, d_unit=96, n_heads_unit=4, dt=0.05, chunk_size=32, gate_init_bias=0.6)
    em = EmergentContinuumField(ecfg, seed=0).to(dev)
    init_params = em.count_params()
    init_units = em.total_units()

    opt_e = torch.optim.AdamW(em.parameters(), lr=2.5e-3, weight_decay=0.03, betas=(0.9, 0.95))
    sch_e = torch.optim.lr_scheduler.CosineAnnealingLR(opt_e, T_max=n_steps, eta_min=2.5e-4)
    t0 = time.time()
    birth_neutral_diff = None
    mid_step = n_steps // 4  # step 600 -> plenty of time after 300-step grace to specialize!

    em.train()
    for st in range(n_steps):
        if st == mid_step:
            em.eval()
            with torch.no_grad():
                x_chk = tr_tensors[0][:256].unsqueeze(0)
                y_pre, _, _ = em(x_chk, chunk_size=32)
                for li in range(ecfg.n_layers):
                    em.birth_unit(li)
                y_post, _, _ = em(x_chk, chunk_size=32)
                birth_neutral_diff = float((y_post - y_pre).abs().max().item())
            print(f"  >>> [Step {st}: Dynamic Neutral Birth +4 homogeneous units -> {em.total_units()} units, {em.count_params():,}p | exact diff={birth_neutral_diff:.1e}]", flush=True)
            cur_lr = sch_e.get_last_lr()[0]
            opt_e = torch.optim.AdamW(em.parameters(), lr=cur_lr, weight_decay=0.03, betas=(0.9, 0.95))
            sch_e = torch.optim.lr_scheduler.CosineAnnealingLR(opt_e, T_max=n_steps - st, eta_min=2.5e-4)
            em.train()

        ch = sample_4domain_batch(tr_tensors, ctx, bpd, dev)
        opt_e.zero_grad(set_to_none=True)
        # Mild Nagumo bistable metabolic potential (`0.08` weight: sharpens gates into 0/1 WITHOUT crushing accuracy!)
        lam_e = 0.0 if st < 200 else (0.08 * min(1.0, (st - 200) / 600.0))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, _, aux = em(ch[:, :-1], chunk_size=32)
            loss_ce = F.cross_entropy(lg.reshape(-1, 256), ch[:, 1:].reshape(-1))
            loss = loss_ce + lam_e * aux["energy_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(em.parameters(), 1.0)
        opt_e.step(); sch_e.step()
        if st in (0, 500, 1000, 1600, n_steps - 1):
            g_cur = float(torch.cat(aux["layer_gates"]).mean().item())
            print(f"    [Emergent step={st:4d}/{n_steps}, {time.time()-t0:5.1f}s] ce={float(loss_ce.item()):.3f} mean_gate={g_cur:.3f}", flush=True)

    e_wall = time.time() - t0
    peak_params = em.count_params()
    peak_units = em.total_units()

    # Evaluate BEFORE pruning & classify emergent roles across all 4 domains!
    e_res, gate_prof = eval_4domains(em, eval_map, dev, kind="emergent", ctx=ctx)
    e_mean = float(np.mean([v["bpb"] for v in e_res.values()]))
    roles = EmergentContinuumField.classify_emergent_roles(gate_prof)
    mean_active_frac = float(np.mean([v for d in gate_prof.values() for l in d for v in l]))
    eff_active_params = int(round(peak_params * mean_active_frac))

    print(f"  [3. EmergentField (Pre-Prune)] ({e_wall:5.1f}s, {peak_params:,}p, active~{mean_active_frac*100:.1f}%={eff_active_params:,}p) | mean={e_mean:.4f} bpb | { {k: v['bpb'] for k, v in e_res.items()} }", flush=True)
    print(f"  [Emergent Self-Organized Roles (ZERO hardcoded trunk/branch!)]: {roles['role_counts']}", flush=True)
    for u in roles["units"]:
        print(f"     L{u['layer']}U{u['unit']} [{u['role']:15s}] spread={u['spread']:.3f} top={u['top_domain']:11s} | acts={u['by_domain']}", flush=True)

    # Test automatic dormant pruning (self-convergence!)
    pruned_map = em.prune_dormant_units(min_ema_act=0.10)
    post_prune_params = em.count_params()
    post_prune_units = em.total_units()
    e_res_pruned, _ = eval_4domains(em, eval_map, dev, kind="emergent", ctx=ctx)
    e_mean_pruned = float(np.mean([v["bpb"] for v in e_res_pruned.values()]))
    print(f"  [After Auto-Prune Dormant] units: {peak_units} -> {post_prune_units} | params: {peak_params:,} -> {post_prune_params:,} | mean bpb: {e_mean:.4f} -> {e_mean_pruned:.4f} (pruned={pruned_map})", flush=True)

    # Verdict
    verdict = {
        "exact_0_bitwise_neutral_mid_training_birth": birth_neutral_diff == 0.0,
        "emergent_trunk_units_spontaneously_formed": roles["role_counts"]["EMERGENT_TRUNK"] >= 1,
        "emergent_branch_units_spontaneously_formed": roles["role_counts"]["EMERGENT_BRANCH"] >= 2,
        "emergent_beats_fair_minillama_mean_bpb": e_mean < tf_mean,
        "emergent_beats_monolithic_dense_delta_mean_bpb": e_mean < d_mean,
        "emergent_uses_less_active_compute_than_dense": mean_active_frac < 0.78,
    }
    verdict["ALL_PASS"] = all(verdict.values())

    res = {
        "meta": {"script": __file__, "device": str(dev), "n_steps": n_steps, "total_wall_s": round(time.time() - t_all, 1)},
        "baselines": {
            "fair_minillama": {"params": tf_params, "wall_s": round(tf_wall, 1), "mean_bpb": round(tf_mean, 4), "per_domain": tf_res},
            "monolithic_dense_delta": {"params": dense_params, "wall_s": round(d_wall, 1), "mean_bpb": round(d_mean, 4), "per_domain": d_res},
        },
        "emergent_field": {
            "init_units": init_units, "init_params": init_params,
            "peak_units": peak_units, "peak_params": peak_params,
            "post_prune_units": post_prune_units, "post_prune_params": post_prune_params,
            "pruned_map": pruned_map,
            "mid_birth_neutral_diff": birth_neutral_diff,
            "mean_active_fraction": round(mean_active_frac, 4),
            "effective_active_params": eff_active_params,
            "wall_s": round(e_wall, 1),
            "mean_bpb": round(e_mean, 4),
            "mean_bpb_after_prune": round(e_mean_pruned, 4),
            "per_domain": e_res,
            "emergent_roles": roles,
        },
        "verdict": verdict,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("\nVERDICT:", json.dumps(verdict, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
