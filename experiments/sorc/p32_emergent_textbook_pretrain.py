#!/usr/bin/env python3
"""P32: Full-Throttle 4060 From-Scratch ZERO-Distillation Training of `EmergentContinuumField-50M+`
(ZERO Hardcoded Trunk/Branch Split!) on ~350M+ High-Density Bilingual Textbook / Code / Math Tokens!

Architecture (`EmergentContinuumField`, `src/sorc/emergent.py`):
  - **8 Layers × 4 Completely Homogeneous Continuous Units/Layer** (`32` total homogeneous units,
    `d_model=640, d_unit=256, 4` heads/unit, `V=16,384` ByteLevel BPE, `ctx=512`, **~49.5M params**,
    constant **`1.0 MB` O(1) state memory** for ANY context length!)
  - **ZERO hardcoded trunk or branch**: every unit has an independent continuous activation gate
    `a_k(h) in (0, 1)` + anti-scale-cheat RMS cap + gentle Nagumo bistable metabolic potential
    (`lam_e = 0.025`, preserving peak language accuracy while still driving emergent trunk vs branch
    differentiation!).
  - **Compiled with `torch.compile`** (zero graph breaks after fixing tensor mask in `emergent.py`!)
    + fused AdamW + bf16 autocast to saturate the RTX 4060 Laptop GPU!
  - **Balanced Multi-Shard Sampling** across ALL downloaded high-density textbook corpora + local corpora:
      1. `cosmo_stanford` (College textbooks, ~56M tok)
      2. `cosmo_math` (Math textbooks, ~55M tok)
      3. `cosmo_wikihow` (Practical guides, ~50M tok)
      4. `smollm_python_edu` (Educational Python code, ~55M tok)
      5. `zh_fineweb_edu` (Chinese educational web text, ~100M tok)
      6. `p30_base_mix` (TinyStoriesV2 + PG-19 + zh-Wiki + Dolly/Alpaca/GSM8K/SciQ, ~46M tok)
    Total pool: **~350M+ unique high-density tokens** (zero epoch overfitting!).
  - **Resumable Checkpointing (`--resume`)** every 1,000 steps so you can keep scaling overnight!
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

sys.path.insert(0, os.path.abspath("src"))
from sorc import EmergentContinuumField, EmergentFieldConfig

TB_DIR = Path("data/hf_textbooks")
P30_DIR = Path("experiments/sorc/p30_eoncreate_50m_scratch")
CKPT_DIR = Path("experiments/sorc/p32_emergent_50m_textbooks")
OUT_JSON = Path("experiments/sorc/results_p32_emergent_50m_textbooks.json")


def load_all_textbook_shards():
    tok = Tokenizer.from_file(str(P30_DIR / "bpe_16384.json"))
    train_shards: dict[str, np.ndarray] = {}
    eval_shards: dict[str, np.ndarray] = {}

    # 1. Load all high-density HF textbook/edu shards from `data/hf_textbooks/`
    for npy in sorted(TB_DIR.glob("*_tokens.npy")):
        if npy.name.endswith("_eval_tokens.npy"):
            continue
        name = npy.name.replace("_tokens.npy", "")
        arr = np.load(npy, mmap_mode="r")
        if len(arr) > 10000:
            train_shards[name] = arr
        ev_p = TB_DIR / f"{name}_eval_tokens.npy"
        if ev_p.exists():
            eval_shards[name] = np.load(ev_p, mmap_mode="r")

    # 2. Add P30 local multi-domain mix (stories, books, zh-wiki, dialogue, QA)
    p30_tr = P30_DIR / "train_tokens.npy"
    if p30_tr.exists():
        train_shards["local_dialogue_mix"] = np.load(p30_tr, mmap_mode="r")
    p30_ev = P30_DIR / "eval_tokens.npz"
    if p30_ev.exists():
        z = np.load(p30_ev)
        for k in ("tinystories", "pg19_long", "zh_wiki_long", "dialogue_qa"):
            if k in z.files:
                eval_shards[k] = z[k]

    tot = sum(len(a) for a in train_shards.values())
    print(f"[Loaded P32 Shards] {len(train_shards)} train shards totaling {tot:,} tokens ({tot/1e6:.1f}M)!", flush=True)
    for k, a in train_shards.items():
        print(f"    {k:22s}: {len(a):10,} tokens", flush=True)
    return tok, train_shards, eval_shards


def init_long_timescales_emergent(model: EmergentContinuumField) -> None:
    with torch.no_grad():
        for li, lyr in enumerate(model.layers):
            for u in lyr.units:
                H = u.core.n_head
                u.core.gate_ab.bias[:H].copy_(torch.linspace(-4.2 - 0.15 * li, 0.8, H, device=u.core.gate_ab.bias.device))
                u.core.gate_ab.bias[H:].fill_(-0.5)


@torch.no_grad()
def eval_emergent_domains(model: EmergentContinuumField, eval_shards: dict[str, np.ndarray], dev: torch.device, ctx: int = 512) -> tuple[dict, dict]:
    model.eval()
    metrics = {}
    gate_prof = {}
    for name, arr in eval_shards.items():
        ev_t = torch.from_numpy(np.array(arr[: min(len(arr), 16384)], dtype=np.int64)).to(dev, dtype=torch.long)
        nll, t1, nt = 0.0, 0, 0
        stride = ctx // 2
        g_acc = None
        g_cnt = 0
        for st in range(0, len(ev_t) - ctx - 1, stride):
            ch = ev_t[st : st + ctx + 1].unsqueeze(0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _, aux = model(ch[:, :-1], chunk_size=32)
            lg_f = lg[0, stride:].float()
            tg = ch[0, stride + 1 :]
            nll += float(F.cross_entropy(lg_f, tg, reduction="sum").item())
            t1 += int((lg_f.argmax(-1) == tg).sum().item())
            nt += len(tg)
            gl = [g.detach().cpu().numpy() for g in aux["layer_gates"]]
            if g_acc is None:
                g_acc = [x.copy() for x in gl]
            else:
                for li in range(len(gl)):
                    g_acc[li] += gl[li]
            g_cnt += 1
        metrics[name] = {"ppl": round(math.exp(min(nll / max(nt, 1), 20.0)), 2), "top1": round(t1 / max(nt, 1), 4)}
        if g_acc is not None:
            gate_prof[name] = [[round(float(v / g_cnt), 4) for v in a] for a in g_acc]
    return metrics, gate_prof


@torch.no_grad()
def generate_text(model: EmergentContinuumField, tok: Tokenizer, prompt: str, dev: torch.device, max_new: int = 96, temp: float = 0.45, top_k: int = 24) -> str:
    model.eval()
    ids = tok.encode(prompt).ids
    seq = torch.tensor([ids], device=dev, dtype=torch.long)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        lg, st, _ = model(seq, states=None, chunk_size=32)
    next_lg = lg[0, -1].float()
    gen = []
    eos_id = tok.token_to_id("<|endoftext|>")
    for _ in range(max_new):
        for prev in set(gen[-24:]):
            next_lg[prev] = next_lg[prev] / 1.12 if next_lg[prev] > 0 else next_lg[prev] * 1.12
        vals, idxs = torch.topk(next_lg / max(temp, 1e-4), top_k)
        nxt = int(idxs[torch.multinomial(F.softmax(vals, dim=-1), 1).item()].item())
        if nxt == eos_id:
            break
        gen.append(nxt)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, st, _ = model(torch.tensor([[nxt]], device=dev), states=st, chunk_size=1)
        next_lg = lg[0, -1].float()
    return tok.decode(gen).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=int(os.environ.get("P32_STEPS", "6000")), help="Optimizer steps (batch=6 x accum=3 x ctx=512 = 9,216 tok/step -> 6000 steps = 55.3M tokens!)")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== P32: Full-Throttle 4060 From-Scratch EmergentContinuumField-50M on High-Density Textbooks ({dev}) ===", flush=True)

    tok, train_shards, eval_shards = load_all_textbook_shards()
    shard_names = list(train_shards.keys())
    shard_arrays = [train_shards[k] for k in shard_names]
    # Balanced sampling weights across textbooks, math, code, Chinese, and dialogue!
    weights = np.array([1.0 for _ in shard_names], dtype=np.float64)
    weights /= weights.sum()

    V = tok.get_vocab_size()
    ctx = 512
    batch_size = 6
    grad_accum = 3  # effective batch = 18 seqs = 9,216 tokens/step!

    cfg = EmergentFieldConfig(
        vocab_size=V,
        d_model=640,
        n_layers=8,
        units_per_layer=4,
        d_unit=256,
        n_heads_unit=4,
        dt=0.05,
        chunk_size=32,
        gate_init_bias=0.6,
    )
    model = EmergentContinuumField(cfg, seed=0).to(dev)
    init_long_timescales_emergent(model)
    n_params = model.count_params()
    ckpt_p = CKPT_DIR / "emergent_50m_textbooks.pt"
    start_st = 0
    if args.resume and ckpt_p.exists():
        sd = torch.load(ckpt_p, map_location=dev, weights_only=True)
        model.load_state_dict(sd["model"])
        start_st = int(sd.get("step", 0))
        print(f"[Resumed EmergentContinuumField-50M from step {start_st}]", flush=True)

    print(f"[Model] EmergentContinuumField: {n_params:,} params ({n_params/1e6:.1f}M, {model.total_units()} homogeneous units) | O(1) state={8*4*4*64*64*2/1024:.0f} KB", flush=True)
    print(f"[Plan ] {args.steps} steps x {batch_size*grad_accum*ctx:,} tok/step = {args.steps*batch_size*grad_accum*ctx/1e6:.1f}M tokens (ZERO distillation!)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=0.04, betas=(0.9, 0.95), fused=True)
    total_steps = start_st + args.steps
    warmup = 250

    def lr_fn(st: int) -> float:
        g_st = start_st + st
        if g_st < warmup:
            return float(g_st + 1) / float(warmup)
        prog = (g_st - warmup) / max(1, total_steps - warmup)
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    print("  [Compiling Triton/Inductor graph with zero graph breaks...]", flush=True)
    run_mod = torch.compile(model)

    torch.cuda.reset_peak_memory_stats(dev)
    t_tr0 = time.time()
    curve = []
    model.train()

    for st in range(args.steps):
        opt.zero_grad(set_to_none=True)
        ce_acc = 0.0
        g_acc = 0.0
        g_step = start_st + st
        # Gentle Nagumo bistable metabolic potential (0.025 -> preserves peak language accuracy while driving trunk/branch emergence!)
        lam_e = 0.0 if g_step < 300 else (0.025 * min(1.0, (g_step - 300) / 1000.0))

        for _ in range(grad_accum):
            # Sample each sequence uniformly across our high-density domains!
            chosen_sh = np.random.choice(len(shard_arrays), size=batch_size, p=weights)
            seqs = []
            for si in chosen_sh:
                arr = shard_arrays[si]
                pos = np.random.randint(0, len(arr) - ctx - 2)
                seqs.append(arr[pos : pos + ctx + 1])
            ch = torch.from_numpy(np.stack(seqs).astype(np.int64)).to(dev, dtype=torch.long, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _, aux = run_mod(ch[:, :-1], chunk_size=32)
                loss_ce = F.cross_entropy(lg.reshape(-1, V), ch[:, 1:].reshape(-1))
                loss = (loss_ce + lam_e * aux["energy_loss"]) / float(grad_accum)
            loss.backward()
            ce_acc += float(loss_ce.item()) / float(grad_accum)
            g_acc += float(torch.cat(aux["layer_gates"]).mean().item()) / float(grad_accum)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if st in (0, 200, 500, 1000, 2000, 3000, 4000, 5000, args.steps - 1) or (st > 0 and st % 1000 == 0):
            toks_m = (g_step + 1) * batch_size * grad_accum * ctx / 1e6
            wall = time.time() - t_tr0
            rec = {"step": g_step, "tokens_m": round(toks_m, 2), "ce": round(ce_acc, 4), "ppl": round(math.exp(min(ce_acc, 15.0)), 2), "mean_gate": round(g_acc, 3), "wall_s": round(wall, 1)}
            curve.append(rec)
            print(f"  [P32 step={g_step:5d}/{total_steps}, {toks_m:5.1f}M tok, {wall:6.1f}s] CE={rec['ce']:.4f} (PPL={rec['ppl']:6.2f}) mean_gate={rec['mean_gate']:.3f}", flush=True)
            if st > 0 and st % 1000 == 0:
                torch.save({"step": g_step + 1, "model": model.state_dict(), "cfg": cfg.__dict__}, ckpt_p)

    train_wall = time.time() - t_tr0
    peak_vram_mb = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)
    torch.save({"step": total_steps, "model": model.state_dict(), "cfg": cfg.__dict__}, ckpt_p)
    print(f"[Saved P32 Checkpoint] {ckpt_p} | train={train_wall:.1f}s | peak_vram={peak_vram_mb:.0f} MB", flush=True)

    # Full Multi-Domain Held-Out Eval + Emergent Trunk/Branch Analysis!
    eval_metrics, gate_prof = eval_emergent_domains(model, eval_shards, dev, ctx=ctx)
    roles = EmergentContinuumField.classify_emergent_roles(
        gate_prof, trunk_min_act=0.50, trunk_max_spread=0.20, branch_min_spread=0.20, dormant_max_act=0.12
    )
    print("\n=== P32 Held-Out Multi-Domain Evaluation ===", flush=True)
    for k, v in eval_metrics.items():
        print(f"  {k:20s}: PPL={v['ppl']:6.2f} | Top-1={v['top1']*100:5.2f}%", flush=True)
    print(f"\n=== Emergent Trunk / Branch Self-Organization ({model.total_units()} Homogeneous Units) ===", flush=True)
    print("  Role Counts:", roles["role_counts"], flush=True)

    # Open-Ended Generation Samples Across Textbooks, Math, Code & Chinese!
    prompts = [
        ("College Physics", "In classical mechanics, Newton's second law states that "),
        ("Math Textbook", "To solve the quadratic equation x^2 - 5x + 6 = 0, we factor it as "),
        ("Python Code", "def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    mid = "),
        ("Chinese Edu", "量子力学是现代物理学的重要支柱之一，它主要研究"),
        ("English Story", "Once upon a time, a curious little fox named Milo "),
    ]
    samples = []
    print("\n=== P32 EmergentContinuumField-50M Live Generation Samples ===", flush=True)
    for lb, pt in prompts:
        g = generate_text(model, tok, pt, dev, max_new=88, temp=0.42)
        samples.append({"domain": lb, "prompt": pt, "completion": g})
        print(f"  [{lb:15s}] {pt.strip()}  -->  {g[:170]}\n", flush=True)

    res = {
        "meta": {
            "model_name": "EonCreate-Emergent-50M-Textbooks",
            "zero_distillation": True,
            "params": n_params,
            "n_units": model.total_units(),
            "steps_total": total_steps,
            "tokens_seen_m": round(total_steps * batch_size * grad_accum * ctx / 1e6, 2),
            "train_wall_s": round(train_wall, 1),
            "peak_vram_mb": round(peak_vram_mb, 1),
            "total_wall_s": round(time.time() - t_all, 1),
        },
        "curve": curve,
        "eval_metrics": eval_metrics,
        "emergent_roles": roles,
        "generation_samples": samples,
    }
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT_JSON)


if __name__ == "__main__":
    main()
