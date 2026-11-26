#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m drive_demo.train --dataset edge --force-refresh-index --out reports/metrics_edge.json
