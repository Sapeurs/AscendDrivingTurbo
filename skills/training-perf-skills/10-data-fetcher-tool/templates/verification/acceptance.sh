#!/usr/bin/env bash
# Full acceptance: local baseline vs on-demand fetch, equality, faults, prefetch.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m drive_demo.tools.acceptance \
  --artifacts reports/artifacts.json \
  --verify-script "${EDGE_VERIFY:-/mnt/sfs_turbo/edge_fetch/skill/edge-fetch/scripts/verify_edge_fetch.py}"
