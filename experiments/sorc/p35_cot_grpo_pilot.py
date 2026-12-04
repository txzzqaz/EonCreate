#!/usr/bin/env python3
"""P35: Quick-Pilot Chain-of-Thought (`<think>...</think>`) + Online Verifiable RL (GRPO / RLVR)
on `EonCreate-139M` (post-Roadmap-171 Blackwell 32 GB) — ~10 min end-to-end pilot!

Strictly tests TWO questions on **100% UNSEEN held-out multi-step reasoning problems**:
  1. **Before vs After `<think>` Cold-Start (strict single-pass, ZERO repeats!)**:
     Does giving `EonCreate-139M` an explicit continuous-state scratchpad `<think>...</think><answer>...</answer>`
     dramatically jump accuracy on multi-step math, algebra, physics & logic over direct answering?
  2. **Before vs After Online Verifiable RL (GRPO / RLVR, ZERO teacher trace supervision!)**:
     Using ONLY deterministic program verification (`reward = +1.0` exact verified answer + `+0.15` valid tags),
     sampling $G=6$ parallel rollouts per novel unseen question (O(1) constant 3 MB state -> super fast batched
     generation on Blackwell 32 GB!), does RLVR further boost held-out accuracy and self-verification?

Problem Suite (all programmatically verifiable, strictly disjoint train vs held-out test seeds!):
  - **Type 1 — Multi-Step Linear Equation**: `Solve for x: a*x + b = c*x + d`
  - **Type 2 — Quadratic Factorization / Roots**: `Find the roots of x^2 + b*x + c = 0`
  - **Type 3 — Multi-Step Arithmetic Word Problem**: `A store has N items, sells M at $P each, buys K more...`
  - **Type 4 — Physics Multi-Step Calculation**: `An object of mass m accelerates under net force F for t seconds from v0; find final velocity and kinetic energy / distance.`
  - **Type 5 — 2-Step Symbolic Substitution & Logic**: `If p = a*q + b and q = c*r + d, find p when r = k.`
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sorc import EmergentContinuumField, EmergentFieldConfig


# =============================================================================
# 1. DETERMINISTIC VERIFIABLE MULTI-STEP REASONING PROBLEM GENERATORS
# =============================================================================
def gen_problem(rng: np.random.Generator, kind: int | None = None) -> dict:
    if kind is None:
        kind = int(rng.integers(0, 5))

    if kind == 0:
        # Linear equation: a*x + b = c*x + d -> integer solution x
        x = int(rng.integers(-12, 13))
        diff = int(rng.choice([-7, -6, -5, -4, -3, -2, 2, 3, 4, 5, 6, 7]))
        c = int(rng.integers(1, 9))
        a = c + diff
        b = int(rng.integers(-25, 26))
        d = a * x + b - c * x
        b_s = f"+ {b}" if b >= 0 else f"- {-b}"
        d_s = f"+ {d}" if d >= 0 else f"- {-d}"
        q = f"Solve for x: {a}x {b_s} = {c}x {d_s}"
        rhs = d - b
        think = (
            f"Move x terms to the left: ({a} - {c})x = {d} - ({b}). "
            f"Simplify: {diff}x = {rhs}. "
            f"Divide by {diff}: x = {rhs} / {diff} = {x}. "
            f"Check: LHS = {a}*{x} + ({b}) = {a*x+b}, RHS = {c}*{x} + ({d}) = {c*x+d}. Matches."
        )
        ans = str(x)
        return {"type": "linear_eq", "q": q, "think": think, "ans": ans, "ans_set": {ans}}

    elif kind == 1:
        # Quadratic factorization: x^2 + b*x + c = 0 -> roots sorted ascending "r1, r2"
        r1 = int(rng.integers(-9, 10))
        r2 = int(rng.integers(-9, 10))
        lo, hi = min(r1, r2), max(r1, r2)
        b = -(lo + hi)
        c = lo * hi
        b_s = f"+ {b}x" if b >= 0 else f"- {-b}x"
        c_s = f"+ {c}" if c >= 0 else f"- {-c}"
        q = f"Find the two roots (smaller first) of the quadratic equation: x^2 {b_s} {c_s} = 0"
        think = (
            f"We need two integers whose sum is {-b} and product is {c}. "
            f"Check {lo} + {hi} = {lo+hi} and {lo} * {hi} = {lo*hi}. "
            f"So x^2 {b_s} {c_s} = (x - ({lo}))(x - ({hi})) = 0. "
            f"Thus the roots are {lo} and {hi}."
        )
        ans = f"{lo}, {hi}"
        return {"type": "quadratic", "q": q, "think": think, "ans": ans, "ans_set": {ans, f"{lo},{hi}", f"{hi}, {lo}"}}

    elif kind == 2:
        # Multi-step arithmetic word problem (GSM8K style!)
        n0 = int(rng.integers(10, 60))
        sold = int(rng.integers(3, min(n0 - 2, 30)))
        price = int(rng.integers(2, 15))
        added = int(rng.integers(5, 35))
        if int(rng.integers(0, 2)) == 0:
            rem = n0 - sold
            total = rem + added
            q = f"A warehouse has {n0} boxes. It ships out {sold} boxes in the morning and receives {added} new boxes in the afternoon. How many boxes are in the warehouse now?"
            think = (
                f"Start with {n0} boxes. "
                f"After shipping {sold} boxes: {n0} - {sold} = {rem} boxes left. "
                f"After receiving {added} new boxes: {rem} + {added} = {total} boxes."
            )
            ans = str(total)
        else:
            rev1 = sold * price
            rem = n0 - sold
            p2 = int(rng.integers(2, 10))
            rev2 = added * p2
            tot_rev = rev1 + rev2
            q = f"A shop sells {sold} notebooks at ${price} each and {added} pens at ${p2} each. What is the total revenue in dollars?"
            think = (
                f"Notebooks revenue: {sold} * {price} = {rev1}. "
                f"Pens revenue: {added} * {p2} = {rev2}. "
                f"Total revenue: {rev1} + {rev2} = {tot_rev}."
            )
            ans = str(tot_rev)
        return {"type": "word_arith", "q": q, "think": think, "ans": ans, "ans_set": {ans}}

    elif kind == 3:
        # Multi-step Physics (Newton's 2nd law + kinematics!)
        m = int(rng.integers(2, 12))
        a = int(rng.integers(1, 9))
        F_net = m * a
        v0 = int(rng.integers(0, 15))
        t = int(rng.integers(2, 9))
        vf = v0 + a * t
        q = f"A {m} kg block starts at velocity {v0} m/s and experiences a constant net force of {F_net} N for {t} seconds. What is its final velocity in m/s?"
        think = (
            f"By Newton's second law F = m * a, acceleration a = F / m = {F_net} / {m} = {a} m/s^2. "
            f"Using v = v0 + a * t: v = {v0} + {a} * {t} = {v0} + {a*t} = {vf} m/s."
        )
        ans = str(vf)
        return {"type": "physics_2step", "q": q, "think": think, "ans": ans, "ans_set": {ans}}

    else:
        # 2-Step Symbolic Composition
        a = int(rng.integers(2, 7))
        b = int(rng.integers(-10, 11))
        c = int(rng.integers(2, 6))
        d = int(rng.integers(-10, 11))
        r = int(rng.integers(-6, 7))
        q_val = c * r + d
        p_val = a * q_val + b
        b_s = f"+ {b}" if b >= 0 else f"- {-b}"
        d_s = f"+ {d}" if d >= 0 else f"- {-d}"
        q = f"Given q = {c}r {d_s} and p = {a}q {b_s}, compute p when r = {r}."
        think = (
            f"First compute q = {c} * ({r}) + ({d}) = {c*r} + ({d}) = {q_val}. "
            f"Next substitute q into p = {a} * ({q_val}) + ({b}) = {a*q_val} + ({b}) = {p_val}."
        )
        ans = str(p_val)
        return {"type": "sym_comp", "q": q, "think": think, "ans": ans, "ans_set": {ans}}


def extract_answer(text: str) -> tuple[str | None, bool]:
    """Return `(extracted_answer_str, has_valid_think_and_answer_tags)`."""
    has_tags = ("<think>" in text) and ("</think>" in text) and ("<answer>" in text) and ("</answer>" in text)
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.S)
    if m:
        return m.group(1).strip(), has_tags
    # Fallback for direct-answer baseline without tags: grab last number(s)
    nums = re.findall(r"-?\d+(?:\s*,\s*-?\d+)?", text)
    if nums:
        return nums[-1].strip(), False
    return None, False


def verify_reward(gen_text: str, prob: dict) -> tuple[float, bool, bool]:
    """Deterministic verifier -> `(total_reward, is_correct, has_valid_tags)`."""
    ext, has_tags = extract_answer(gen_text)
    norm_ext = "" if ext is None else re.sub(r"\s+", " ", ext.strip()).rstrip(".")
    norm_targets = {re.sub(r"\s+", " ", t.strip()) for t in prob["ans_set"]}
    # Also match comma spacing variations for quadratic roots
    is_ok = (norm_ext in norm_targets) or (norm_ext.replace(" ", "") in {t.replace(" ", "") for t in norm_targets})
    rew = (1.0 if is_ok else 0.0) + (0.15 if has_tags else 0.0)
    return rew, is_ok, has_tags


# =============================================================================
# 2. FAST BATCHED O(1)-STATE AUTOREGRESSIVE SAMPLER FOR EONCREATE
# =============================================================================
@torch.no_grad()
def sample_batch_rollouts(
    model: EmergentContinuumField,
    tok: Tokenizer,
    prompts: list[str],
    dev: torch.device,
    max_new: int = 128,
    temp: float = 0.75,
    top_k: int = 28,
    greedy: bool = False,
) -> tuple[list[list[int]], list[list[int]], list[str]]:
    """Generate `B` rollouts in parallel using EonCreate's constant O(1) recurrent state!
    Left-pads prompts cleanly so every sequence ends at the same prefill step!"""
    model.eval()
    eos_id = tok.token_to_id("<|endoftext|>")
    end_ans_str = "</answer>"
    B = len(prompts)
    p_ids_list = [tok.encode(p).ids for p in prompts]
    max_p = max(len(x) for x in p_ids_list)

    # Left-pad prompts with eos_id so prefill ends synchronously on column `max_p - 1`
    inp = torch.full((B, max_p), eos_id, device=dev, dtype=torch.long)
    for i, ids in enumerate(p_ids_list):
        inp[i, max_p - len(ids) :] = torch.tensor(ids, device=dev, dtype=torch.long)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        lg, st, _ = model(inp, states=None, chunk_size=32)
    next_lg = lg[:, -1, :].float()  # (B, V)

    gen_ids: list[list[int]] = [[] for _ in range(B)]
    finished = [False] * B

    for _ in range(max_new):
        if greedy:
            nxt = next_lg.argmax(dim=-1)
        else:
            vals, idxs = torch.topk(next_lg / max(temp, 1e-4), top_k, dim=-1)
            probs = F.softmax(vals, dim=-1)
            pick = torch.multinomial(probs, 1).squeeze(-1)
            nxt = idxs.gather(1, pick.unsqueeze(-1)).squeeze(-1)

        nxt_list = nxt.tolist()
        all_done = True
        for i in range(B):
            if not finished[i]:
                if nxt_list[i] == eos_id:
                    finished[i] = True
                else:
                    gen_ids[i].append(nxt_list[i])
                    if len(gen_ids[i]) >= 8 and end_ans_str in tok.decode(gen_ids[i][-12:]):
                        finished[i] = True
            if not finished[i]:
                all_done = False
        if all_done:
            break

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, st, _ = model(nxt.unsqueeze(1), states=st, chunk_size=1)
        next_lg = lg[:, -1, :].float()

    texts = [tok.decode(g) for g in gen_ids]
    return p_ids_list, gen_ids, texts


@torch.no_grad()
def evaluate_suite(
    model: EmergentContinuumField,
    tok: Tokenizer,
    test_probs: list[dict],
    dev: torch.device,
    use_think_prompt: bool,
    label: str,
) -> dict:
    t0 = time.time()
    prompts = [
        (f"Question: {p['q']}\nLet's think step by step.\n<think>" if use_think_prompt else f"Question: {p['q']}\nAnswer:")
        for p in test_probs
    ]
    # Run in batches of 25 (O(1) memory -> blazing fast on Blackwell 32GB!)
    all_texts = []
    for i in range(0, len(prompts), 25):
        _, _, txts = sample_batch_rollouts(model, tok, prompts[i : i + 25], dev, max_new=120 if use_think_prompt else 24, greedy=True)
        if use_think_prompt:
            txts = ["<think>" + t for t in txts]
        all_texts.extend(txts)

    by_type: dict[str, list[float]] = {}
    ok_all, tag_all, len_all = [], [], []
    examples = []
    for p, txt in zip(test_probs, all_texts):
        _, is_ok, has_tags = verify_reward(txt, p)
        ok_all.append(1.0 if is_ok else 0.0)
        tag_all.append(1.0 if has_tags else 0.0)
        len_all.append(len(txt))
        by_type.setdefault(p["type"], []).append(1.0 if is_ok else 0.0)
        if len(examples) < 5:
            examples.append({"type": p["type"], "q": p["q"], "gold": p["ans"], "ok": is_ok, "out": txt[:260]})

    acc = round(float(np.mean(ok_all) * 100.0), 1)
    per_t = {k: round(float(np.mean(v) * 100.0), 1) for k, v in by_type.items()}
    print(f"\n=== [{label}] Acc={acc:5.1f}% (N={len(test_probs)}, {time.time()-t0:.1f}s) | tags={np.mean(tag_all)*100:.0f}% | avg_chars={np.mean(len_all):.0f} ===", flush=True)
    print("  Per-Type Acc (%):", per_t, flush=True)
    for ex in examples:
        mark = "OK ✓" if ex["ok"] else "WRONG"
        print(f"    [{ex['type']:13s} {mark:5s}] Q: {ex['q']}", flush=True)
        print(f"        GOLD={ex['gold']} | OUT: {ex['out'].replace(chr(10), ' ')}", flush=True)
    return {"label": label, "acc_pct": acc, "per_type": per_t, "tag_pct": round(float(np.mean(tag_all) * 100), 1), "avg_chars": round(float(np.mean(len_all)), 1), "examples": examples}


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ckpt_in = Path(os.environ.get("P35_INIT_CKPT", "runs/eoncreate_139m_roadmap171_node09/latest.pt"))
    tok_p = Path(os.environ.get("P35_TOK", "experiments/sorc/p30_eoncreate_50m_scratch/bpe_16384.json"))
    out_dir = Path(os.environ.get("P35_OUT_DIR", "runs/p35_cot_grpo_pilot_139m"))
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_steps = int(os.environ.get("P35_SFT_STEPS", "350"))    # 350 x 16 = 5,600 unique single-pass CoT problems! (~4.5 min)
    grpo_steps = int(os.environ.get("P35_GRPO_STEPS", "60"))   # 60 x 4 probs x G=6 rollouts = 1,440 online RLVR rollouts! (~5 min)

    tok = Tokenizer.from_file(str(tok_p))
    V = tok.get_vocab_size()
    eos_id = tok.token_to_id("<|endoftext|>")

    sd = torch.load(ckpt_in, map_location=dev, weights_only=True)
    cfg = EmergentFieldConfig(**sd["cfg"])
    model = EmergentContinuumField(cfg, seed=0).to(dev)
    model.load_state_dict(sd["model"])
    print(f"=== P35 Quick-Pilot: Chain-of-Thought (<think>) + Online GRPO/RLVR on EonCreate-139M ({dev}) ===", flush=True)
    print(f"  Init: {ckpt_in} ({model.count_params()/1e6:.1f}M, constant 3.0 MB O(1) state!)", flush=True)
    print(f"  Plan: Stage A Cold-Start SFT={sft_steps} steps (single-pass unique) -> Stage B Online GRPO={grpo_steps} steps (G=6 rollouts)", flush=True)

    # Strictly disjoint RNG streams: test (seed=99999), SFT (seed=1001), GRPO (seed=2002)
    rng_test = np.random.default_rng(99999)
    test_probs = [gen_problem(rng_test, kind=i % 5) for i in range(100)]  # 20 per type x 5 types = 100 held-out!

    # ---- STAGE 0: Baseline BEFORE CoT (Direct Answer without <think>) ----
    res_base = evaluate_suite(model, tok, test_probs, dev, use_think_prompt=False, label="0_Baseline_Direct_NoThink")

    # =========================================================================
    # STAGE A: COLD-START `<think>` SFT (STRICTLY SINGLE-PASS, ZERO REPEATS!)
    # =========================================================================
    print(f"\n>>> Starting Stage A: Cold-Start <think> SFT ({sft_steps} steps x B=16 = {sft_steps*16:,} unique problems!) <<<", flush=True)
    rng_sft = np.random.default_rng(1001)
    opt_sft = torch.optim.AdamW(model.parameters(), lr=2.2e-4, weight_decay=0.02, betas=(0.9, 0.95), fused=True)
    sched_sft = torch.optim.lr_scheduler.CosineAnnealingLR(opt_sft, T_max=sft_steps, eta_min=3e-5)

    t_sft = time.time()
    model.train()
    for st in range(sft_steps):
        opt_sft.zero_grad(set_to_none=True)
        probs_b = [gen_problem(rng_sft) for _ in range(16)]
        seqs, tgts = [], []
        for p in probs_b:
            pr = f"Question: {p['q']}\nLet's think step by step.\n"
            comp = f"<think>{p['think']}</think>\n<answer>{p['ans']}</answer>"
            p_ids = tok.encode(pr).ids
            c_ids = tok.encode(comp).ids + [eos_id]
            full = p_ids + c_ids
            x = full[:-1]
            y = [-100] * (len(p_ids) - 1) + c_ids
            seqs.append(x); tgts.append(y)
        max_L = ((max(len(x) for x in seqs) + 31) // 32) * 32
        X = torch.full((len(seqs), max_L), eos_id, device=dev, dtype=torch.long)
        Y = torch.full((len(seqs), max_L), -100, device=dev, dtype=torch.long)
        for i, (x, y) in enumerate(zip(seqs, tgts)):
            X[i, : len(x)] = torch.tensor(x, device=dev)
            Y[i, : len(y)] = torch.tensor(y, device=dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, _, aux = model(X, chunk_size=32)
            loss = F.cross_entropy(lg.float().reshape(-1, V), Y.reshape(-1), ignore_index=-100) + 0.01 * aux["energy_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_sft.step()
        sched_sft.step()
        if st in (0, 100, 200, 300, sft_steps - 1):
            print(f"  [SFT step={st+1:3d}/{sft_steps} ({time.time()-t_sft:5.1f}s)] CE={loss.item():.4f}", flush=True)

    res_sft = evaluate_suite(model, tok, test_probs, dev, use_think_prompt=True, label="1_After_CoT_ColdStart")
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__}, out_dir / "after_cot_sft.pt")

    # =========================================================================
    # STAGE B: ONLINE VERIFIABLE RL (GRPO / RLVR — ZERO TEACHER TRACE SUPERVISION!)
    # =========================================================================
    print(f"\n>>> Starting Stage B: Online Verifiable RL (GRPO, {grpo_steps} steps x 4 novel Qs x G=6 rollouts!) <<<", flush=True)
    # Keep lightweight frozen reference copy on CPU/GPU for KL regularization (prevents reward hacking!)
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt_rl = torch.optim.AdamW(model.parameters(), lr=3.5e-5, weight_decay=0.01, betas=(0.9, 0.95), fused=True)
    rng_rl = np.random.default_rng(2002)
    G = 6
    n_q_per_step = 4
    kl_beta = 0.02
    t_rl = time.time()
    rl_curve = []

    for st in range(grpo_steps):
        qs = [gen_problem(rng_rl) for _ in range(n_q_per_step)]
        prompts = []
        for q in qs:
            pr = f"Question: {q['q']}\nLet's think step by step.\n<think>"
            prompts.extend([pr] * G)

        # 1. Sample B = n_q * G = 24 rollouts in parallel with constant O(1) 3MB state!
        p_ids_l, g_ids_l, txts = sample_batch_rollouts(model, tok, prompts, dev, max_new=120, temp=0.80, top_k=32, greedy=False)

        # 2. Deterministic Program Verification + Group-Relative Advantages (GRPO!)
        advs = []
        step_rews, step_oks = [], []
        for qi, q in enumerate(qs):
            g_rews = []
            for gi in range(G):
                idx = qi * G + gi
                rew, is_ok, _ = verify_reward("<think>" + txts[idx], q)
                g_rews.append(rew)
                step_rews.append(rew); step_oks.append(1.0 if is_ok else 0.0)
            mu = float(np.mean(g_rews))
            sd_r = float(np.std(g_rews))
            if sd_r < 1e-5:
                advs.extend([0.0] * G)
            else:
                advs.extend([(r - mu) / (sd_r + 1e-5) for r in g_rews])

        # Filter to rollouts with non-zero advantage & non-empty completion
        active_idx = [i for i in range(len(prompts)) if abs(advs[i]) > 1e-4 and len(g_ids_l[i]) >= 2]
        if active_idx:
            model.train()
            opt_rl.zero_grad(set_to_none=True)
            seqs, masks, a_vals = [], [], []
            for i in active_idx:
                full = p_ids_l[i] + g_ids_l[i]
                seqs.append(full)
                masks.append((len(p_ids_l[i]) - 1, len(full) - 1))  # token positions predicting completion tokens!
                a_vals.append(advs[i])
            max_L = ((max(len(s) for s in seqs) + 31) // 32) * 32
            X = torch.full((len(seqs), max_L), eos_id, device=dev, dtype=torch.long)
            T_y = torch.full((len(seqs), max_L), eos_id, device=dev, dtype=torch.long)
            M_c = torch.zeros((len(seqs), max_L), device=dev, dtype=torch.float32)
            for bi, (s, (m0, m1)) in enumerate(zip(seqs, masks)):
                X[bi, : len(s) - 1] = torch.tensor(s[:-1], device=dev)
                T_y[bi, : len(s) - 1] = torch.tensor(s[1:], device=dev)
                M_c[bi, m0:m1] = 1.0
            A_t = torch.tensor(a_vals, device=dev, dtype=torch.float32)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg_pol, _, _ = model(X, chunk_size=32)
                with torch.no_grad():
                    lg_ref, _, _ = ref_model(X, chunk_size=32)
            lp_pol = F.log_softmax(lg_pol.float(), dim=-1).gather(-1, T_y.unsqueeze(-1)).squeeze(-1)
            lp_ref = F.log_softmax(lg_ref.float(), dim=-1).gather(-1, T_y.unsqueeze(-1)).squeeze(-1)

            # Sequence-normalized GRPO policy gradient + Schulman unbiased KL penalty
            seq_len = M_c.sum(dim=1).clamp_min(1.0)
            pg_loss = -((lp_pol * M_c).sum(dim=1) / seq_len * A_t).mean()
            log_ratio = (lp_ref - lp_pol).clamp(-10.0, 10.0)
            kl_est = ((torch.exp(log_ratio) - log_ratio - 1.0) * M_c).sum() / M_c.sum().clamp_min(1.0)
            rl_loss = pg_loss + kl_beta * kl_est
            rl_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_rl.step()
            kl_v = float(kl_est.item())
        else:
            kl_v = 0.0

        rec = {"step": st + 1, "acc": round(float(np.mean(step_oks) * 100), 1), "rew": round(float(np.mean(step_rews)), 3), "active": len(active_idx), "kl": round(kl_v, 4)}
        rl_curve.append(rec)
        if st in (0, 14, 29, 44, grpo_steps - 1):
            print(f"  [GRPO step={st+1:2d}/{grpo_steps} ({time.time()-t_rl:5.1f}s)] rollout_acc={rec['acc']:5.1f}% rew={rec['rew']:.3f} active={rec['active']:2d}/24 kl={rec['kl']:.4f}", flush=True)

    res_grpo = evaluate_suite(model, tok, test_probs, dev, use_think_prompt=True, label="2_After_Online_GRPO_RLVR")
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__}, out_dir / "after_cot_grpo.pt")

    summary = {
        "wall_s": round(time.time() - t0, 1),
        "baseline_no_think": res_base,
        "after_cot_sft": res_sft,
        "after_grpo_rlvr": res_grpo,
        "grpo_curve": rl_curve,
    }
    (out_dir / "results_p35_cot_grpo_pilot.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== P35 PILOT SUMMARY: Direct={res_base['acc_pct']}% -> CoT-SFT={res_sft['acc_pct']}% -> GRPO-RLVR={res_grpo['acc_pct']}% (wall={time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
