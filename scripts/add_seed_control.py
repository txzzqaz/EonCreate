#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Make the P2x experiment scripts seed-controllable via $SORC_SEED.

The headline results (P21-P26) currently hard-code `torch.manual_seed(0)`, so they
are single-run. A reviewer's first question is "how many seeds?". This script does
the minimal mechanical change: replace the hard-coded `torch.manual_seed(0)` with
`torch.manual_seed(SEED)`, where `SEED = int(os.environ.get("SORC_SEED", "0"))`, so
`SORC_SEED=0,1,2` reproduces the old behaviour and gives you three runs.

Deliberately NOT changed: data generators with their own explicit `seed=` literals.
Holding the data fixed while varying initialization isolates init sensitivity, which
is the stronger claim; if you also want data-seed variation, edit those literals by
hand per script.

Usage:
    python scripts/add_seed_control.py --dry-run     # default, prints the plan
    python scripts/add_seed_control.py --apply
"""

from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = [
    "experiments/sorc/p21_gated_delta_vs_transformer.py",
    "experiments/sorc/p22_organic_distributed_uhct.py",
    "experiments/sorc/p23_real_language_interactive.py",
    "experiments/sorc/p24_self_expansion_and_convergence.py",
    "experiments/sorc/p26_eoncreate_living_topology.py",
]
MARKER = 'SEED = int(os.environ.get("SORC_SEED", "0"))'


def last_import_index(lines: list[str]) -> int:
    """Index of the last line that ENDS a top-level import statement.

    Handles parenthesized imports (`from sorc import (` ... `)`) by tracking
    bracket depth, so the seed line is never inserted inside an import block.
    """
    idx = -1
    depth = 0
    for i, ln in enumerate(lines):
        stripped = ln.split("#", 1)[0]
        starts_import = depth == 0 and (ln.startswith("import ") or ln.startswith("from "))
        if starts_import:
            depth = stripped.count("(") - stripped.count(")")
            if depth <= 0:
                idx = i
                depth = 0
            continue
        if depth > 0:
            depth += stripped.count("(") - stripped.count(")")
            if depth <= 0:
                idx = i
                depth = 0
    return idx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="write the change (default: dry run)")
    ap.add_argument("--dry-run", action="store_true", help="explicit no-op flag (default)")
    a = ap.parse_args()

    for rel in SCRIPTS:
        p = ROOT / rel
        if not p.exists():
            print(f"MISSING {rel}")
            continue
        s = p.read_text(encoding="utf-8")
        if MARKER in s:
            print(f"already patched: {rel}")
            continue
        if "import os" not in s:
            print(f"SKIP (no `import os`): {rel}")
            continue
        n = s.count("torch.manual_seed(0)")
        if n == 0:
            print(f"SKIP (no manual_seed(0)): {rel}")
            continue
        lines = s.splitlines()
        i = last_import_index(lines)
        lines.insert(i + 1, "")
        lines.insert(i + 2, "# Seed control for replication: SORC_SEED=0,1,2 (default 0 = original run)")
        lines.insert(i + 3, MARKER)
        out = "\n".join(lines) + ("\n" if s.endswith("\n") else "")
        out = out.replace("torch.manual_seed(0)", "torch.manual_seed(SEED)")
        print(f"{'would patch' if not a.apply else 'patched'}: {rel} ({n} site(s))")
        if a.apply:
            p.write_text(out, encoding="utf-8")
    print("\nRun:  for s in 0 1 2; do SORC_SEED=$s PYTHONPATH=src python <script>; done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
