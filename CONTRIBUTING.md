# Contributing to EonCreate

## Licensing of contributions (read this first)

By submitting a pull request you agree that your contribution is licensed under
the **Apache License 2.0** (inbound = outbound, LICENSE §5), and you certify the
**Developer Certificate of Origin 1.1** by adding a sign-off to every commit:

```bash
git commit -s -m "feat(tissue): ..."
# Signed-off-by: Your Name <you@example.com>
```

> **Decide the CLA question before the first external PR.**
> This matters for the project's future, not for style:
>
> * **DCO only (recommended if the project stays Apache-2.0 forever).** Contributors
>   keep copyright; the project can never be relicensed or dual-licensed without
>   asking every contributor.
> * **CLA (recommended if you may want a commercial/open-core product later).**
>   Contributors grant the maintainer the right to relicense. Without a CLA, a
>   later move to "Apache-2.0 + commercial license" requires permission from every
>   past contributor — practically impossible to retrofit.
>
> Choose now, write it here, and put the CLA text in `CLA.md` if you pick the CLA.

## The three invariants a PR must not break

Every change to `src/sorc/` is validated against the architecture's own claims.
A PR that weakens any of these is rejected regardless of benchmark numbers:

1. **Exact `0.0` neutrality.** Inserting capacity (a sheet, a residual branch, a
   gated-delta block, a spatial branch) must leave existing outputs bitwise
   unchanged: `max |f_after - f_before| == 0.0`.
2. **NTC time-rescaling.** For any `c > 0`, `(t, τ) → (ct, cτ)` must leave the
   trajectory unchanged (`0.0` on the analytic propagator; `< 1e-12` where fp
   reduction order differs).
3. **No task IDs, no hard freezing.** No `if task == ...`, no label-dependent
   routing, no `requires_grad = False` used as a forgetting fix. Lifecycle
   decisions may only read internal self-supervised quantities (`d_k = fᵀPf/R`,
   `R_aleat`, `usage_ema`).

Run the suite before opening a PR:

```bash
PYTHONPATH=src python -m pytest -q tests/test_sorc_engine.py tests/test_omni_sorc.py
# expected: 16 passed
```

## Reproducibility bar for experiments

`experiments/sorc/pNN_*.py` must (a) fix all seeds, (b) write a `results_pNN.json`
containing every number quoted in the report, and (c) never depend on files outside
`data/`/`models/` without a documented fetch step. Reports live in
`docs/reviews/E-nnn-*.md` and quote only numbers present in the JSON.

## Style

* Python 3.11, `ruff` with the repo config, 4-space indent, `from __future__ import annotations`.
* No new runtime dependencies without a license check against `THIRD_PARTY_NOTICES.md`
  (no GPL/AGPL/SSPL/BSL — they would break the outbound Apache-2.0 grant).
* New files get an SPDX header:
  ```python
  # SPDX-License-Identifier: Apache-2.0
  # Copyright 2026 txzzqaz
  ```
  Bulk-add with:
  ```bash
  python - <<'PY'
  import pathlib
  hdr = "# SPDX-License-Identifier: Apache-2.0\n# Copyright 2026 txzzqaz\n"
  for p in pathlib.Path("src/sorc").glob("*.py"):
      s = p.read_text(encoding="utf-8")
      if "SPDX-License-Identifier" not in s:
          p.write_text(hdr + s, encoding="utf-8")
  PY
  ```
* Chinese is fine in `docs/`; keep code comments and docstrings in English so the
  architecture specs stay reviewable internationally.

## Commit messages

`type(scope): summary` — `feat`, `fix`, `exp`, `docs`, `test`, `refactor`.
Scope examples: `sorc`, `eoncreate`, `p26`, `tissue`.
