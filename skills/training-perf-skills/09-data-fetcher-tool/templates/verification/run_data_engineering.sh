#!/usr/bin/env bash
# Convert local raw frames into columnar packs and publish them to the object store.
# Run from the target project root (raw data and data/packs are resolved relative
# to the current directory).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
python "$SCRIPT_DIR/../data_engineering/build_packs.py" --raw data/local --out data/packs
python "$SCRIPT_DIR/../data_engineering/upload_packs.py"
