#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
PKG_ROOT="$(cd "$HERE/.." && pwd)"
WORK="${1:-$HERE/_work}"
NUM_SAMPLES="${NUM_SAMPLES:-5000}"

export PYTHONPATH="$PKG_ROOT${PYTHONPATH:+:$PYTHONPATH}"

rm -rf "$WORK"
mkdir -p "$WORK/data"

echo "[1/6] generating offline synthetic dataset (N=$NUM_SAMPLES)"
python3 -m token_balance.synthetic \
  --out "$WORK/data" \
  --num-samples "$NUM_SAMPLES" \
  --seed 0

cp "$HERE/config.yaml" "$WORK/config.yaml"

echo "[2/6] diagnose"
python3 -m token_balance --config "$WORK/config.yaml" --mode diagnose --out "$WORK"

echo "[3/6] estimate"
python3 -m token_balance --config "$WORK/config.yaml" --mode estimate --out "$WORK"

echo "[4/6] calibrate"
python3 -m token_balance --config "$WORK/config.yaml" --mode calibrate --out "$WORK"

echo "[5/6] plan"
python3 -m token_balance --config "$WORK/config.yaml" --mode plan --out "$WORK"

echo "[6/6] verify"
python3 -m token_balance --config "$WORK/config.yaml" --mode verify --out "$WORK"

echo "done: $WORK/report.md"