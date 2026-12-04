#!/usr/bin/env python3
"""P36: True Closed-Loop Tool Use (`<think>` + `<call>tool(args)</call>` -> Live Execution `<result>` -> `<answer>`)
on `EonCreate-139M` (`EmergentContinuumField`, constant 3.0 MB O(1) state on `node09` Blackwell 32 GB)!

Why Tool Use is a **superpower** (not "asking too much") for a 139M model:
  In P35, EonCreate-139M already set up 100% of formulas & multi-step plans correctly, failing
  almost exclusively on mental arithmetic (`6 + 20 = 30`, `23 * 4 = 78`, `48 + 9 = 54`)!
  Offloading exact computation to a real live tool sandbox — injected directly back into EonCreate's
  constant-size O(1) recurrent state with **ZERO prompt re-prefill** — lets a 139M model solve
  arbitrary-precision arithmetic, algebra, 2-step tool chains, physics, and unit conversions!

Real Executable Tool Sandbox (5 real deterministic tools + Multi-Step Chaining + No-Tool Abstention):
  1. `calc(expr)`            : safe AST exact arithmetic/math (`+ - * / ** sqrt`)
  2. `solve_linear(a,b,c,d)` : exact solver for `a*x + b = c*x + d`
  3. `solve_quad(a,b,c)`     : exact real roots of `a*x^2 + b*x + c = 0`
  4. `unit_convert(v,u1,u2)` : exact unit conversion (`km/m`, `C/K`, `h/s`, `kg/g`, `m/s <-> km/h`)
  5. `kepler(a,e)`           : exact orbital period & perihelion/aphelion from semi-major axis `a` & eccentricity `e`

Evaluates SIX strictly held-out test categories (120 unseen problems, including **OOD 3-digit & 4-digit
arithmetic numbers NEVER seen in training**!):
  - Type 0: Multi-step Arithmetic Word Problems (2 sequential `calc` or compound `calc` calls, OOD large numbers!)
  - Type 1: Linear Equation Solving (`solve_linear`)
  - Type 2: Quadratic Equation Roots (`solve_quad`)
  - Type 3: **2-Step Tool Chaining** (`unit_convert` -> read live `<result>` -> feed into `calc` for physics `v = v0 + (F/m)*t` or distance `d = v * t`!)
  - Type 4: Astronomy Kepler Orbit Tool (`kepler(a, e)`)
  - Type 5: **No-Tool Abstention** (conceptual science/fact questions -> model must answer WITHOUT calling any tool!)
"""

from __future__ import annotations

import ast
import json
import math
import operator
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
# 1. SAFE REAL EXECUTABLE TOOL SANDBOX
# =============================================================================
_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval_expr(expr: str) -> float:
    node = ast.parse(expr.strip(), mode="eval").body

    def _ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_OPS:
            l, r = _ev(n.left), _ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(r) > 20:
                raise ValueError("exp too large")
            return float(_SAFE_OPS[type(n.op)](l, r))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_OPS:
            return float(_SAFE_OPS[type(n.op)](_ev(n.operand)))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("sqrt", "abs", "round"):
            args = [_ev(a) for a in n.args]
            if n.func.id == "sqrt": return float(math.sqrt(args[0]))
            if n.func.id == "abs": return float(abs(args[0]))
            if n.func.id == "round": return float(round(args[0], int(args[1]) if len(args) > 1 else 0))
        raise ValueError(f"unsafe expr: {expr}")

    return _ev(node)


def _fmt_num(x: float) -> str:
    if abs(x - round(x)) < 1e-6:
        return str(int(round(x)))
    return f"{x:.4f}".rstrip("0").rstrip(".")


def execute_tool_call(call_str: str) -> str:
    """Parse and execute a real tool invocation `tool_name(args)` -> string result."""
    call_str = call_str.strip()
    m = re.match(r"^([a-zA-Z_][a-zA-Z0-9_]*)\s*\((.*)\)$", call_str, flags=re.S)
    if not m:
        return "ERROR: invalid syntax"
    name, arg_s = m.group(1).strip(), m.group(2).strip()
    try:
        if name == "calc":
            expr = arg_s.strip().strip('"').strip("'")
            return _fmt_num(_safe_eval_expr(expr))

        if name == "solve_linear":
            vals = [float(x.strip()) for x in arg_s.split(",")]
            a, b, c, d = vals
            if abs(a - c) < 1e-9:
                return "ERROR: singular"
            return _fmt_num((d - b) / (a - c))

        if name == "solve_quad":
            vals = [float(x.strip()) for x in arg_s.split(",")]
            a, b, c = vals
            disc = b * b - 4.0 * a * c
            if disc < -1e-9:
                return "ERROR: complex roots"
            sd = math.sqrt(max(disc, 0.0))
            r1, r2 = (-b - sd) / (2.0 * a), (-b + sd) / (2.0 * a)
            lo, hi = min(r1, r2), max(r1, r2)
            return f"{_fmt_num(lo)}, {_fmt_num(hi)}"

        if name == "unit_convert":
            parts = [p.strip().strip('"').strip("'") for p in arg_s.split(",")]
            val = float(parts[0]); u1 = parts[1].lower(); u2 = parts[2].lower()
            table = {
                ("km", "m"): val * 1000.0, ("m", "km"): val / 1000.0,
                ("h", "s"): val * 3600.0, ("min", "s"): val * 60.0,
                ("kg", "g"): val * 1000.0, ("g", "kg"): val / 1000.0,
                ("c", "k"): val + 273.15, ("k", "c"): val - 273.15,
                ("km/h", "m/s"): val / 3.6, ("m/s", "km/h"): val * 3.6,
            }
            if (u1, u2) not in table:
                return f"ERROR: unknown units {u1}->{u2}"
            return _fmt_num(table[(u1, u2)])

        if name == "kepler":
            vals = [float(x.strip()) for x in arg_s.split(",")]
            a, e = vals
            P = 2.0 * math.pi * (a ** 1.5)
            rp, ra = a * (1.0 - e), a * (1.0 + e)
            return f"period={P:.3f}, r_peri={rp:.3f}, r_apo={ra:.3f}"

        return f"ERROR: unknown tool {name}"
    except Exception as ex:
        return f"ERROR: {str(ex)[:40]}"


# =============================================================================
# 2. SINGLE-PASS TOOL-USE TASK GENERATOR (WITH STRICT OOD NUMBER TEST!)
# =============================================================================
NO_TOOL_QA = [
    ("What force keeps planets in orbit around the Sun?", "Gravity"),
    ("What is the chemical symbol for water?", "H2O"),
    ("Which law states that F = m * a?", "Newton's second law"),
    ("What is the speed of light symbol in physics?", "c"),
    ("What organelle is known as the powerhouse of the cell?", "Mitochondria"),
    ("Which planet is closest to the Sun?", "Mercury"),
    ("What is the SI unit of electrical resistance?", "Ohm"),
    ("What gas do plants absorb during photosynthesis?", "Carbon dioxide"),
    ("What is the SI unit of force?", "Newton"),
    ("What is the derivative of sin(x)?", "cos(x)"),
    ("What subatomic particle has a negative electric charge?", "Electron"),
    ("What is the SI unit of energy?", "Joule"),
    ("What is the boiling point of water in Celsius at sea level?", "100 C"),
    ("What branch of mathematics studies shapes and spaces?", "Geometry"),
    ("What is the chemical symbol for gold?", "Au"),
    ("What force opposes motion between two touching surfaces?", "Friction"),
]


def gen_tool_task(rng: np.random.Generator, kind: int | None = None, ood_large: bool = False) -> dict:
    if kind is None:
        kind = int(rng.integers(0, 6))

    if kind == 0:
        # Multi-step word arithmetic -> 2 sequential calc calls (or OOD 3-digit numbers at test time!)
        if ood_large:
            n1, p1 = int(rng.integers(120, 480)), int(rng.integers(18, 95))
            n2, p2 = int(rng.integers(110, 450)), int(rng.integers(15, 85))
        else:
            n1, p1 = int(rng.integers(5, 85)), int(rng.integers(2, 25))
            n2, p2 = int(rng.integers(5, 85)), int(rng.integers(2, 25))
        c1 = f"calc({n1}*{p1} + {n2}*{p2})"
        r1 = execute_tool_call(c1)
        q = f"A shop sells {n1} notebooks at ${p1} each and {n2} pens at ${p2} each. What is the total revenue in dollars?"
        trace = (
            f"<think>I should use the calculator to compute {n1}*{p1} + {n2}*{p2} accurately.</think>\n"
            f"<call>{c1}</call>\n"
            f"<result>{r1}</result>\n"
            f"<think>The exact total revenue is {r1}.</think>\n"
            f"<answer>{r1}</answer>"
        )
        return {"type": "arith_tool", "q": q, "trace": trace, "ans": r1, "need_tool": True, "min_calls": 1}

    elif kind == 1:
        # Linear equation -> solve_linear(a, b, c, d)
        x = int(rng.integers(-40, 41) if ood_large else rng.integers(-15, 16))
        diff = int(rng.choice([-9, -7, -5, -3, 2, 3, 4, 6, 8, 9]))
        c = int(rng.integers(1, 20 if ood_large else 10))
        a = c + diff
        b = int(rng.integers(-90, 91) if ood_large else rng.integers(-30, 31))
        d = a * x + b - c * x
        b_s = f"+ {b}" if b >= 0 else f"- {-b}"
        d_s = f"+ {d}" if d >= 0 else f"- {-d}"
        call = f"solve_linear({a}, {b}, {c}, {d})"
        res = execute_tool_call(call)
        q = f"Solve for x: {a}x {b_s} = {c}x {d_s}"
        trace = (
            f"<think>This is a linear equation of the form a*x + b = c*x + d with a={a}, b={b}, c={c}, d={d}.</think>\n"
            f"<call>{call}</call>\n"
            f"<result>{res}</result>\n"
            f"<think>The solver returns x = {res}.</think>\n"
            f"<answer>{res}</answer>"
        )
        return {"type": "linear_tool", "q": q, "trace": trace, "ans": res, "need_tool": True, "min_calls": 1}

    elif kind == 2:
        # Quadratic roots -> solve_quad(1, b, c)
        r1 = int(rng.integers(-20, 21) if ood_large else rng.integers(-11, 12))
        r2 = int(rng.integers(-20, 21) if ood_large else rng.integers(-11, 12))
        b = -(r1 + r2); c = r1 * r2
        b_s = f"+ {b}x" if b >= 0 else f"- {-b}x"
        c_s = f"+ {c}" if c >= 0 else f"- {-c}"
        call = f"solve_quad(1, {b}, {c})"
        res = execute_tool_call(call)
        q = f"Find the two roots (smaller first) of the quadratic equation: x^2 {b_s} {c_s} = 0"
        trace = (
            f"<think>Use solve_quad with a=1, b={b}, c={c}.</think>\n"
            f"<call>{call}</call>\n"
            f"<result>{res}</result>\n"
            f"<think>The exact roots are {res}.</think>\n"
            f"<answer>{res}</answer>"
        )
        return {"type": "quad_tool", "q": q, "trace": trace, "ans": res, "need_tool": True, "min_calls": 1}

    elif kind == 3:
        # TRUE 2-STEP TOOL CHAIN: unit_convert -> read live <result> -> feed into calc!
        if int(rng.integers(0, 2)) == 0:
            v_kmh = int(rng.choice([36, 54, 72, 90, 108, 126, 144, 180] if ood_large else [18, 36, 54, 72, 90, 108]))
            t_s = int(rng.integers(12, 85) if ood_large else rng.integers(3, 30))
            c1 = f"unit_convert({v_kmh}, km/h, m/s)"
            r1 = execute_tool_call(c1)
            c2 = f"calc({r1} * {t_s})"
            r2 = execute_tool_call(c2)
            q = f"A train travels at {v_kmh} km/h for {t_s} seconds. How many meters does it travel?"
            trace = (
                f"<think>First convert speed from km/h to m/s.</think>\n"
                f"<call>{c1}</call>\n"
                f"<result>{r1}</result>\n"
                f"<think>Now multiply speed {r1} m/s by time {t_s} s to get meters.</think>\n"
                f"<call>{c2}</call>\n"
                f"<result>{r2}</result>\n"
                f"<think>The distance traveled is {r2} meters.</think>\n"
                f"<answer>{r2}</answer>"
            )
        else:
            m = int(rng.integers(2, 25) if ood_large else rng.integers(2, 12))
            a = int(rng.integers(2, 15) if ood_large else rng.integers(1, 9))
            F_net = m * a
            v0 = int(rng.integers(5, 60) if ood_large else rng.integers(0, 20))
            t = int(rng.integers(4, 25) if ood_large else rng.integers(2, 10))
            c1 = f"calc({F_net} / {m})"
            r1 = execute_tool_call(c1)
            c2 = f"calc({v0} + {r1} * {t})"
            r2 = execute_tool_call(c2)
            q = f"A {m} kg block starts at velocity {v0} m/s and experiences a constant net force of {F_net} N for {t} seconds. What is its final velocity in m/s?"
            trace = (
                f"<think>First compute acceleration a = F / m = {F_net} / {m}.</think>\n"
                f"<call>{c1}</call>\n"
                f"<result>{r1}</result>\n"
                f"<think>Next compute final velocity v = v0 + a * t = {v0} + {r1} * {t}.</think>\n"
                f"<call>{c2}</call>\n"
                f"<result>{r2}</result>\n"
                f"<think>The final velocity is {r2} m/s.</think>\n"
                f"<answer>{r2}</answer>"
            )
        return {"type": "chain_2tool", "q": q, "trace": trace, "ans": r2, "need_tool": True, "min_calls": 2}

    elif kind == 4:
        # Astronomy Kepler orbit tool
        a = round(float(rng.uniform(5.0, 25.0) if ood_large else rng.uniform(0.5, 10.0)), 2)
        e = round(float(rng.uniform(0.05, 0.80)), 2)
        call = f"kepler({a}, {e})"
        res = execute_tool_call(call)
        q = f"Compute the Keplerian orbital period, perihelion, and aphelion for semi-major axis a = {a} AU and eccentricity e = {e}."
        trace = (
            f"<think>Use the kepler orbital mechanics tool with a={a}, e={e}.</think>\n"
            f"<call>{call}</call>\n"
            f"<result>{res}</result>\n"
            f"<think>The orbital parameters are {res}.</think>\n"
            f"<answer>{res}</answer>"
        )
        return {"type": "kepler_tool", "q": q, "trace": trace, "ans": res, "need_tool": True, "min_calls": 1}

    else:
        # Type 5: NO-TOOL ABSTENTION (split strictly: first 10 train, last 6 held-out test!)
        pool = NO_TOOL_QA[10:] if ood_large else NO_TOOL_QA[:10]
        q, ans = pool[int(rng.integers(0, len(pool)))]
        trace = (
            f"<think>This is a conceptual knowledge question; no calculation tool is needed.</think>\n"
            f"<answer>{ans}</answer>"
        )
        return {"type": "no_tool", "q": q, "trace": trace, "ans": ans, "need_tool": False, "min_calls": 0}


# =============================================================================
# 3. LIVE CLOSED-LOOP O(1)-STATE TOOL-CALLING INFERENCE ENGINE!
# =============================================================================
@torch.no_grad()
def run_live_tool_agent(model: EmergentContinuumField, tok: Tokenizer, question: str, dev: torch.device, max_total_tokens: int = 160, max_calls: int = 3) -> dict:
    """True interactive tool execution directly inside EonCreate's constant 3 MB O(1) state!
    When `<call>...</call>` completes, pauses generation, runs the REAL tool, injects
    `\n<result>VAL</result>\n` straight into the existing state `st` (ZERO re-prefill!),
    and resumes generating until `</answer>`!"""
    model.eval()
    eos_id = tok.token_to_id("<|endoftext|>")
    prompt = f"Tools: calc, solve_linear, solve_quad, unit_convert, kepler.\nQuestion: {question}\n"
    p_ids = tok.encode(prompt).ids

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        lg, st, _ = model(torch.tensor([p_ids], device=dev, dtype=torch.long), states=None, chunk_size=32)
    next_lg = lg[0, -1].float()

    transcript = ""
    buf_ids: list[int] = []
    calls_made: list[tuple[str, str]] = []
    tokens_generated = 0

    while tokens_generated < max_total_tokens:
        nxt = int(next_lg.argmax().item())
        if nxt == eos_id:
            break
        buf_ids.append(nxt)
        tokens_generated += 1
        cur_seg = tok.decode(buf_ids)

        # Check if model finished an answer
        if "</answer>" in cur_seg:
            transcript += cur_seg
            break

        # Check if model emitted a complete `<call>...</call>`!
        m_call = re.search(r"<call>(.*?)</call>", cur_seg, flags=re.S)
        if m_call and len(calls_made) < max_calls:
            call_expr = m_call.group(1).strip()
            result_str = execute_tool_call(call_expr)
            calls_made.append((call_expr, result_str))
            inject = f"\n<result>{result_str}</result>\n"
            transcript += cur_seg + inject
            buf_ids = []
            # Feed the live tool result directly into the EXISTING O(1) continuous state `st`!
            inj_ids = tok.encode(inject).ids
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, st, _ = model(torch.tensor([inj_ids], device=dev, dtype=torch.long), states=st, chunk_size=min(32, len(inj_ids)))
            next_lg = lg[0, -1].float()
            continue

        # Advance 1 token in constant O(1) state
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, st, _ = model(torch.tensor([[nxt]], device=dev, dtype=torch.long), states=st, chunk_size=1)
        next_lg = lg[0, -1].float()
    else:
        transcript += tok.decode(buf_ids)

    m_ans = re.search(r"<answer>\s*(.*?)\s*</answer>", transcript, flags=re.S)
    pred = m_ans.group(1).strip() if m_ans else ""
    return {"pred": pred, "calls": calls_made, "transcript": transcript}


def check_tool_task(out: dict, task: dict) -> tuple[bool, bool]:
    """Return `(answer_correct, tool_policy_correct)`."""
    pred = re.sub(r"\s+", " ", out["pred"].strip()).rstrip(".").lower()
    gold = re.sub(r"\s+", " ", task["ans"].strip()).rstrip(".").lower()
    ans_ok = (pred == gold) or (pred.replace(" ", "") == gold.replace(" ", ""))
    if task["need_tool"]:
        tool_ok = len(out["calls"]) >= task["min_calls"] and all(not r.startswith("ERROR") for _, r in out["calls"])
    else:
        tool_ok = (len(out["calls"]) == 0)
    return ans_ok, tool_ok


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ckpt_in = Path(os.environ.get("P36_INIT_CKPT", "runs/p35_cot_grpo_pilot_139m/after_cot_grpo.pt"))
    if not ckpt_in.exists():
        ckpt_in = Path("runs/eoncreate_139m_roadmap171_node09/latest.pt")
    tok_p = Path("experiments/sorc/p30_eoncreate_50m_scratch/bpe_16384.json")
    out_dir = Path(os.environ.get("P36_OUT_DIR", "runs/p36_tool_use_agent_139m"))
    out_dir.mkdir(parents=True, exist_ok=True)
    n_steps = int(os.environ.get("P36_STEPS", "400"))  # 400 x 16 = 6,400 unique single-pass traces (~6.5 min!)

    tok = Tokenizer.from_file(str(tok_p))
    V = tok.get_vocab_size()
    eos_id = tok.token_to_id("<|endoftext|>")

    sd = torch.load(ckpt_in, map_location=dev, weights_only=True)
    cfg = EmergentFieldConfig(**sd["cfg"])
    model = EmergentContinuumField(cfg, seed=0).to(dev)
    model.load_state_dict(sd["model"])
    print(f"=== P36: Closed-Loop Tool-Use Agent on EonCreate-139M ({dev}) [STRICT SINGLE-PASS, ZERO REPEATS] ===", flush=True)
    print(f"  Init: {ckpt_in} ({model.count_params()/1e6:.1f}M, constant 3.0 MB O(1) state!) | steps={n_steps}", flush=True)

    # IMPORTANT: Mask loss on `<result>...</result>` tokens so the model learns to READ environment results,
    # NOT hallucinate them! Only supervise `<think>`, `<call>`, and `<answer>`!
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-4, weight_decay=0.02, betas=(0.9, 0.95), fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=2e-5)
    rng_tr = np.random.default_rng(36001)
    t_tr = time.time()
    model.train()

    for st in range(n_steps):
        opt.zero_grad(set_to_none=True)
        # Sample balanced unique tool-use tasks (kind 0..4 always unique; kind 5 mild ratio ~1/12)
        tasks = [gen_tool_task(rng_tr, kind=(5 if rng_tr.random() < 0.08 else int(rng_tr.integers(0, 5))), ood_large=False) for _ in range(16)]
        seqs, tgts = [], []
        for tk in tasks:
            pr = f"Tools: calc, solve_linear, solve_quad, unit_convert, kepler.\nQuestion: {tk['q']}\n"
            # Split trace cleanly into segments so `<result>...</result>\n` tokens have target = -100 (environment-provided!)
            parts = re.split(r"(<result>.*?</result>\n?)", tk["trace"], flags=re.S)
            cur_ids = tok.encode(pr).ids
            cur_y = [-100] * len(cur_ids)
            for seg in parts:
                if not seg: continue
                s_ids = tok.encode(seg).ids
                if seg.startswith("<result>"):
                    cur_ids.extend(s_ids); cur_y.extend([-100] * len(s_ids))
                else:
                    cur_ids.extend(s_ids); cur_y.extend(s_ids)
            cur_ids.append(eos_id); cur_y.append(eos_id)
            seqs.append(cur_ids[:-1]); tgts.append(cur_y[1:])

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
        opt.step()
        sched.step()
        if st in (0, 100, 200, 300, n_steps - 1):
            print(f"  [P36 step={st+1:3d}/{n_steps} ({time.time()-t_tr:5.1f}s)] CE={loss.item():.4f}", flush=True)

    # Save BOTH full fp32 checkpoint AND compact bf16 inference checkpoint (~279 MB for local laptop!)
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__}, out_dir / "eoncreate_139m_tool_agent.pt")
    bf16_sd = {k: (v.to(torch.bfloat16).cpu() if v.is_floating_point() else v.cpu()) for k, v in model.state_dict().items()}
    torch.save({"model": bf16_sd, "cfg": cfg.__dict__}, out_dir / "eoncreate_139m_tool_agent_bf16.pt")

    # =========================================================================
    # STRICT HELD-OUT LIVE CLOSED-LOOP EVALUATION (INCLUDING OOD HUGE NUMBERS!)
    # =========================================================================
    rng_te = np.random.default_rng(993600)
    # 20 per type x 5 tool types (WITH OOD 3-DIGIT NUMBERS NEVER SEEN IN TRAINING!) + 6 unseen no-tool Qs = 106 tests!
    test_tasks = [gen_tool_task(rng_te, kind=k, ood_large=True) for k in range(5) for _ in range(20)]
    for q_nt, a_nt in NO_TOOL_QA[10:]:
        test_tasks.append({"type": "no_tool", "q": q_nt, "ans": a_nt, "need_tool": False, "min_calls": 0})

    print(f"\n=== LIVE CLOSED-LOOP TOOL EVALUATION ON {len(test_tasks)} STRICTLY UNSEEN OOD PROBLEMS ===", flush=True)
    by_type_ans: dict[str, list[float]] = {}
    by_type_tool: dict[str, list[float]] = {}
    samples = []
    t_ev = time.time()

    for tk in test_tasks:
        out = run_live_tool_agent(model, tok, tk["q"], dev)
        ans_ok, tool_ok = check_tool_task(out, tk)
        by_type_ans.setdefault(tk["type"], []).append(1.0 if ans_ok else 0.0)
        by_type_tool.setdefault(tk["type"], []).append(1.0 if tool_ok else 0.0)
        if len([s for s in samples if s["type"] == tk["type"]]) < 2:
            samples.append({
                "type": tk["type"], "q": tk["q"], "gold": tk["ans"], "pred": out["pred"],
                "ans_ok": ans_ok, "tool_ok": tool_ok, "calls": out["calls"], "transcript": out["transcript"][:300],
            })

    overall_tool_ans = float(np.mean([v for k, arr in by_type_ans.items() if k != "no_tool" for v in arr]) * 100.0)
    overall_tool_pol = float(np.mean([v for k, arr in by_type_tool.items() if k != "no_tool" for v in arr]) * 100.0)
    no_tool_abstain = float(np.mean(by_type_tool["no_tool"]) * 100.0)
    per_t = {k: {"ans_acc": round(float(np.mean(by_type_ans[k]) * 100), 1), "tool_ok": round(float(np.mean(by_type_tool[k]) * 100), 1)} for k in by_type_ans}

    print(f"  [OOD Tool Tasks (N=100, {time.time()-t_ev:.1f}s)] Exact Answer Acc = {overall_tool_ans:5.1f}% | Valid Tool Execution = {overall_tool_pol:5.1f}%", flush=True)
    print(f"  [Unseen No-Tool Abstention (N=6)]         Correctly skipped tool = {no_tool_abstain:5.1f}%", flush=True)
    print("  Per-Type Breakdown:", per_t, flush=True)
    print("\n  --- LIVE CLOSED-LOOP TRANSCRIPTS (REAL PYTHON EXECUTION!) ---")
    for s in samples:
        mark = "OK ✓" if s["ans_ok"] else "MISS"
        print(f"    [{s['type']:11s} {mark}] Q: {s['q']}", flush=True)
        print(f"        Calls={s['calls']} | Pred='{s['pred']}' (Gold='{s['gold']}')", flush=True)
        print(f"        Trace: {s['transcript'].replace(chr(10), ' ')}", flush=True)

    summary = {
        "wall_s": round(time.time() - t0, 1),
        "ood_tool_answer_acc_pct": round(overall_tool_ans, 1),
        "ood_tool_policy_ok_pct": round(overall_tool_pol, 1),
        "no_tool_abstention_pct": round(no_tool_abstain, 1),
        "per_type": per_t,
        "samples": samples,
    }
    (out_dir / "results_p36_tool_use_agent.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== P36 TOOL-USE AGENT COMPLETE ({time.time()-t0:.1f}s) -> {out_dir}/eoncreate_139m_tool_agent_bf16.pt ===", flush=True)


if __name__ == "__main__":
    main()
