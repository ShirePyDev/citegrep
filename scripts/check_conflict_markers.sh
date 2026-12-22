#!/usr/bin/env bash
# Guard: fail if a tracked file contains Git merge-conflict markers.
# Merge 1e66b88 put three unresolved blocks into README.md on main, and CI
# stayed green because nothing looked for them.
set -euo pipefail
if git grep -nE '^(<{7}|>{7}|[|]{7}) '; then
  echo "ERROR: unresolved merge-conflict markers (listed above)."
  exit 1
fi
