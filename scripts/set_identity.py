#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fill the release placeholders in one shot.

Placeholders live in: NOTICE, TRADEMARK.md, CONTRIBUTING.md, pyproject.toml,
CITATION.cff, .zenodo.json.

Usage:
    python scripts/set_identity.py \
        --name "San Zhang" --email "you@example.com" --github "zhangsan" \
        --affiliation "Tsinghua University" --orcid "0000-0002-1825-0097"

    python scripts/set_identity.py ... --dry-run   # show the diff, write nothing
"""

from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
TARGETS = ["NOTICE", "TRADEMARK.md", "CONTRIBUTING.md", "pyproject.toml", "CITATION.cff", ".zenodo.json"]


def split_name(name: str) -> tuple[str, str]:
    parts = name.strip().split()
    if len(parts) < 2:
        return name.strip(), name.strip()
    return parts[-1], " ".join(parts[:-1])  # family, given (Western order in CFF)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help='e.g. "San Zhang" (family name last)')
    ap.add_argument("--email", required=True)
    ap.add_argument("--github", required=True, help="GitHub username (no @, no URL)")
    ap.add_argument("--affiliation", default="")
    ap.add_argument("--orcid", default="")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    family, given = split_name(a.name)
    subs = {
        "COPYRIGHT_HOLDER": a.name,
        "CONTACT_EMAIL": a.email,
        "LASTNAME": family,
        "FIRSTNAME": given,
        "github.com/OWNER": f"github.com/{a.github}",
        "AFFILIATION": a.affiliation or "Independent Researcher",
        "0000-0000-0000-0000": a.orcid or "0000-0000-0000-0000",
    }

    changed = 0
    for rel in TARGETS:
        p = ROOT / rel
        if not p.exists():
            print(f"skip (missing): {rel}")
            continue
        s = p.read_text(encoding="utf-8")
        out = s
        for k, v in subs.items():
            out = out.replace(k, v)
        if out != s:
            changed += 1
            n = sum(s.count(k) for k in subs if s.count(k))
            print(f"{'would update' if a.dry_run else 'updated'}: {rel} ({n} placeholders)")
            if not a.dry_run:
                p.write_text(out, encoding="utf-8")
        else:
            print(f"unchanged: {rel}")

    if not a.dry_run:
        left = []
        for rel in TARGETS:
            p = ROOT / rel
            if p.exists():
                s = p.read_text(encoding="utf-8")
                left += [f"{rel}:{k}" for k in subs if k in s]
        if left:
            print("\nSTILL PRESENT (check manually):", "\n  " + "\n  ".join(left))
    print(f"\n{changed} file(s) {'to change' if a.dry_run else 'changed'}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
