#!/usr/bin/env python3
"""Interactive Live Chat CLI for Resident UHCT-12M (`InteractiveUHCTAgent`).

Talk directly with the trained 13.1M-parameter UHCT agent on GPU/CPU and teach it new facts
or correct its mistakes LIVE in conversation (ZERO dataset, ZERO `.backward()`, ZERO freezing!).

Commands during chat:
  - Type any question normally -> agent answers (or asks you to teach it if uncertain!)
  - `/teach <question> || <answer>` -> live Precision-Kalman consolidation (~0.2s, zero autograd!)
  - `/correct <question> || <new_answer>` -> live directional soft contradiction rewriting!
  - `/reset` -> start a brand-new conversation session (proves permanent cross-session memory!)
  - `/status` -> show personal Precision-Kalman memory stats
  - `/quit` -> exit

Usage:
    PYTHONPATH=src python3 scripts/chat_uhct.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sorc import InteractiveAgentConfig, InteractiveUHCTAgent


class _WrapTok:
    def __init__(self, tok: Tokenizer) -> None:
        self.t = tok
        self.vocab_size = tok.get_vocab_size()

    def encode(self, s: str) -> list[int]:
        return self.t.encode(s).ids

    def decode(self, ids: list[int]) -> str:
        return self.t.decode(ids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "experiments/sorc/p23_ckpt/uhct_12m_dialogue.pt")
    ap.add_argument("--tok", type=Path, default=ROOT / "experiments/sorc/p23_ckpt/bpe_4096.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--curiosity", action="store_true", help="Enable Strict-A active curiosity questioning")
    args = ap.parse_args()

    tok = _WrapTok(Tokenizer.from_file(str(args.tok)))
    cfg = InteractiveAgentConfig(vocab_size=tok.vocab_size, d_model=384, n_layers=6, n_heads=8, dt=0.05, chunk_size=32)
    agent = InteractiveUHCTAgent(cfg, tok, device=args.device, seed=0)
    agent.backbone.load_state_dict(torch.load(args.ckpt, map_location=agent.device, weights_only=True))
    print(f"Loaded UHCT-12M ({sum(p.numel() for p in agent.backbone.parameters()):,} params) on {agent.device}.")
    print("Commands: /teach Q || A  |  /correct Q || NewA  |  /reset  |  /status  |  /quit\n")

    while True:
        try:
            line = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line == "/quit":
            break
        if line == "/reset":
            agent.reset_conversation()
            print("[Session reset — short-term O(1) state cleared; permanent personal Precision-Kalman memory retained.]")
            continue
        if line == "/status":
            print(f"[Status] learned_interactions={agent.learned_interactions}, P_priv age={agent.P_priv.age_steps}")
            continue
        if line.startswith("/teach ") or line.startswith("/correct "):
            is_corr = line.startswith("/correct ")
            body = line.split(" ", 1)[1]
            if "||" not in body:
                print("Usage: /teach Question || Answer")
                continue
            q, a = [s.strip() for s in body.split("||", 1)]
            info = agent.observe_and_learn_online(
                f"User: {q}\nAssistant:",
                f" {a}\n",
                consolidate=True,
                soft_melt=True,
                passes=16 if is_corr else 12,
            )
            print(f"[Learned live (0-autograd): loss {info['loss_before']} -> {info['loss_after']}, {info['tokens_learned']} tokens]")
            continue

        prompt = f"User: {line}\nAssistant:"
        reply, unc = agent.generate(
            prompt,
            max_new_tokens=48,
            temperature=0.0,
            use_session_state=False,
            active_curiosity=args.curiosity,
        )
        print(f"UHCT> {reply.strip()}   [H={unc['entropy_nats']}, lev={unc['epistemic_leverage']}]")


if __name__ == "__main__":
    main()
