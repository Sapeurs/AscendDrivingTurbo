#!/usr/bin/env bash
set -eo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TOOLS="$(cd "$ROOT/.." && pwd)"
export PYTHONPATH="$TOOLS:${PYTHONPATH:-}"
cd "$ROOT"

WORK="$ROOT/examples/_work"
rm -rf "$WORK"
mkdir -p "$WORK"

run_expect() {
    local expected="$1"
    shift
    local output
    if output="$("$@" 2>&1)"; then
        local code=0
    else
        local code=$?
    fi
    echo "$output"
    if [ "$code" -ne "$expected" ]; then
        echo "FAIL: expected exit $expected but got $code: $*" >&2
        exit 1
    fi
}

echo "== 1. create baseline checkpoint (mini backend) =="
python3 examples/make_checkpoint.py examples/mini.yaml 8

echo "== 2. diagnose =="
run_expect 0 python3 -m resume_guard --config examples/mini.yaml --mode diagnose
if ! grep -Eq "\| optimizer \| OK \|" diagnose_report.md; then
    echo "FAIL: diagnose report does not show optimizer OK" >&2
    exit 1
fi

echo "== 3. manifest =="
run_expect 0 python3 -m resume_guard --config examples/mini.yaml --mode manifest
test -f examples/_work/ckpt/manifest.json
test -f examples/_work/ckpt/manifest.sha256

echo "== 4. verify (expect L0) =="
run_expect 0 python3 -m resume_guard --config examples/mini.yaml --mode verify --steps 8 --out-dir "$WORK/verify"
grep -q "L0" "$WORK/verify/resume_report.md"
grep -q "CPU fallback" "$WORK/verify/resume_report.md"
test -f "$WORK/verify/baseline.json"
test -f "$WORK/verify/replay.json"
test -f "$WORK/verify/hash_table.json"
test -f "$WORK/verify/manifest.sha256"

echo "== 5. fault injection: optimizer state missing must be refused =="
FAULT_ROOT="$(python3 examples/inject_fault.py examples/mini.yaml optimizer)"
run_expect 3 python3 -m resume_guard --config examples/mini.yaml --mode diagnose --ckpt-dir "$FAULT_ROOT"

echo "== 6. cpu fallback must be explicit in the report =="
python3 examples/make_checkpoint.py examples/mini_gpu_fallback.yaml 4
python3 -m resume_guard --config examples/mini_gpu_fallback.yaml --mode verify --steps 4 --out-dir "$WORK/verify_fallback" || true
grep -Eq "CPU fallback \| yes" "$WORK/verify_fallback/resume_report_fallback.md"
echo "fallback marker present"

echo "ALL EXAMPLES PASSED"