#!/usr/bin/env bash
# One edge-mode training run.  Run from the target project root; the train
# entry is the bundled ../adapters/train_edge.py (keep it next to
# edge_dataset.py / index_store.py, as shipped).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
python "$SCRIPT_DIR/../adapters/train_edge.py" --dataset edge --force-refresh-index --out reports/metrics_edge.json
