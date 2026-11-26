#!/usr/bin/env bash
# Convert local raw frames into columnar packs and publish them to the object store.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m drive_demo.tools.build_packs --raw data/local --out data/packs
python -m drive_demo.tools.upload_packs
