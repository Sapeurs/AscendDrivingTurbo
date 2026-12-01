#!/usr/bin/env bash
# Full acceptance: local baseline vs on-demand fetch, equality, faults, prefetch.
# Run from the target project root (outputs land in ./reports); EDGE_VERIFY
# overrides the bundled verifier script path.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
python "$SCRIPT_DIR/acceptance.py" \
  --artifacts reports/artifacts.json \
  --verify-script "${EDGE_VERIFY:-$SCRIPT_DIR/../../scripts/verify_edge_fetch.py}"
