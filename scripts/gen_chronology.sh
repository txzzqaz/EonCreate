#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Regenerate CHRONOLOGY.md from git history (public timeline evidence).
set -euo pipefail
cd "$(dirname "$0")/.."
{
  echo "# Development chronology"
  echo
  echo "Generated: $(date -u +%Y-%m-%dT%H:%MZ)"
  echo
  echo "| date | commit | change |"
  echo "|---|---|---|"
  git log --reverse --date=short --pretty='| %ad | `%h` | %s |'
} > CHRONOLOGY.md
echo "wrote CHRONOLOGY.md ($(grep -c '^| 20' CHRONOLOGY.md) commits)"
