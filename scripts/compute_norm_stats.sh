#!/usr/bin/env bash
# Compute normalization statistics for both models
# Must run after data download, before training
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OPENPI_DIR="${PROJECT_DIR}/openpi"

cd "${OPENPI_DIR}"

echo "=== Step 5: Computing Normalization Stats ==="
echo ""

for config in pi0_libero_low_mem_finetune pi0_fast_libero_low_mem_finetune; do
    echo "--- ${config} ---"
    uv run scripts/compute_norm_stats.py --config-name "${config}" 2>&1
    echo ""
done

echo "=== Norm stats complete ==="
