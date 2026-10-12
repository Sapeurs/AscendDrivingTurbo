#!/usr/bin/env bash
# PowerShell-compatible script for Linux (bash)
# Pipeline: inspect → gate → convert (both formats) → verify → smoke
# Usage: ./run_all.ps1 [tiny_models_dir] [output_dir]

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_DIR="$(dirname "$SCRIPT_DIR")"

TINY_MODELS_DIR="${1:-$SCRIPT_DIR/tiny_models}"
OUTPUT_DIR="${2:-$SCRIPT_DIR/output}"
MAPPING_YAML="$SCRIPT_DIR/mapping.yaml"

echo "=========================================="
echo "mg_hf_convert Verification Pipeline"
echo "=========================================="
echo "Tiny models: $TINY_MODELS_DIR"
echo "Output:      $OUTPUT_DIR"
echo "Mapping:     $MAPPING_YAML"
echo "=========================================="
echo

mkdir -p "$OUTPUT_DIR"

# Initialize statistics
declare -A STATS
STATS[total]=0
STATS[passed]=0
STATS[failed]=0

run_test() {
    local name="$1"
    local cmd="$2"
    STATS[total]=$((STATS[total] + 1))
    
    echo "[$STATS[total]] $name"
    if eval "$cmd"; then
        echo "    ✓ PASSED"
        STATS[passed]=$((STATS[passed] + 1))
    else
        echo "    ✗ FAILED (exit code: $?)"
        STATS[failed]=$((STATS[failed] + 1))
    fi
    echo
}

# Step 1: Inspect
echo "Step 1: Inspect tiny models"
echo "----------------------------------------"
for model in tiny-gqa-untied tiny-mha-tied; do
    run_test "Inspect $model" \
        "python -m mg_hf_convert inspect '$TINY_MODELS_DIR/$model' --mapping '$MAPPING_YAML'"
done

# Step 2: Gate
echo "Step 2: Resource gate check"
echo "----------------------------------------"
run_test "Gate check (tiny models)" \
    "python -m mg_hf_convert gate --mapping '$MAPPING_YAML' --tp 2 --pp 2"

# Step 3: Convert (both formats, both models)
echo "Step 3: Convert models"
echo "----------------------------------------"
for model in tiny-gqa-untied tiny-mha-tied; do
    for fmt in legacy sharded; do
        for tp in 1 2; do
            for pp in 1 2; do
                run_test "Convert $model ($fmt TP${tp}PP${pp})" \
                    "python -m mg_hf_convert convert '$TINY_MODELS_DIR/$model' '$OUTPUT_DIR/${model}_${fmt}_tp${tp}_pp${pp}' --format $fmt --tp $tp --pp $pp --mapping '$MAPPING_YAML' --direction hf2mg"
            done
        done
    done
done

# Step 4: Verify roundtrip
echo "Step 4: Verify roundtrip conversions"
echo "----------------------------------------"
for model in tiny-gqa-untied tiny-mha-tied; do
    for fmt in legacy sharded; do
        for tp in 1 2; do
            for pp in 1 2; do
                mg_dir="$OUTPUT_DIR/${model}_${fmt}_tp${tp}_pp${pp}"
                hf_dir="$OUTPUT_DIR/${model}_${fmt}_tp${tp}_pp${pp}_roundtrip"
                
                run_test "Verify $model ($fmt TP${tp}PP${pp})" \
                    "python -m mg_hf_convert verify '$mg_dir' '$TINY_MODELS_DIR/$model' --mapping '$MAPPING_YAML'"
            done
        done
    done
done

# Step 5: Smoke test (4 mandatory cases)
echo "Step 5: Smoke tests (4 mandatory cases)"
echo "----------------------------------------"
run_test "Smoke: tiny-gqa-untied + legacy + TP1PP1" \
    "python -m mg_hf_convert smoke '$OUTPUT_DIR/tiny-gqa-untied_legacy_tp1_pp1_roundtrip'"

run_test "Smoke: tiny-gqa-untied + sharded + TP2PP2" \
    "python -m mg_hf_convert smoke '$OUTPUT_DIR/tiny-gqa-untied_sharded_tp2_pp2_roundtrip'"

run_test "Smoke: tiny-mha-tied + legacy + TP1PP2" \
    "python -m mg_hf_convert smoke '$OUTPUT_DIR/tiny-mha-tied_legacy_tp1_pp2_roundtrip'"

run_test "Smoke: tiny-mha-tied + sharded + TP2PP1" \
    "python -m mg_hf_convert smoke '$OUTPUT_DIR/tiny-mha-tied_sharded_tp2_pp1_roundtrip'"

# Print statistics
echo "=========================================="
echo "Verification Statistics"
echo "=========================================="
echo "Total tests:  ${STATS[total]}"
echo "Passed:       ${STATS[passed]}"
echo "Failed:       ${STATS[failed]}"
echo "=========================================="

if [ ${STATS[failed]} -gt 0 ]; then
    echo "✗ VERIFICATION FAILED"
    exit 1
else
    echo "✓ ALL TESTS PASSED"
    exit 0
fi
