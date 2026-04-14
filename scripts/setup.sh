#!/usr/bin/env bash
# Setup script for cmpe188-vla-project
# Clones openpi, installs dependencies, downloads LIBERO data
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OPENPI_DIR="${PROJECT_DIR}/openpi"
# Pin to last known-good commit for pi0_fast_libero (issue #849)
OPENPI_COMMIT="e4580662"

echo "=== cmpe188-vla-project setup ==="
echo "Project dir: ${PROJECT_DIR}"
echo ""

# ── Prerequisites ──────────────────────────────────────────────
check_prereq() {
    if ! command -v "$1" &>/dev/null; then
        echo "ERROR: $1 not found. $2"
        exit 1
    fi
}

check_prereq git "Install git"
check_prereq uv "Install uv: curl -LsSf https://astral.sh/uv/install.sh | sh"

echo "Checking NVIDIA driver..."
if command -v nvidia-smi &>/dev/null; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader,nounits | head -1)
    GPU_VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    echo "  GPU: ${GPU_NAME} (${GPU_VRAM} MiB)"

    if [ "${GPU_VRAM}" -lt 20000 ]; then
        echo ""
        echo "  WARNING: ${GPU_VRAM} MiB VRAM detected."
        echo "  LoRA fine-tuning requires >22,500 MiB (RTX 4090 / A100)."
        echo "  This machine can run: environment setup, data loading, LIBERO sim, inference (tight)."
        echo "  Training must happen on a machine with >=24GB VRAM."
        echo ""
    fi
else
    echo "  WARNING: nvidia-smi not found. GPU may not be available."
fi

# ── Clone openpi ───────────────────────────────────────────────
if [ -d "${OPENPI_DIR}" ]; then
    echo "openpi directory exists. Checking commit..."
    cd "${OPENPI_DIR}"
    CURRENT=$(git rev-parse --short HEAD)
    if [[ "${CURRENT}" != "${OPENPI_COMMIT}"* ]]; then
        echo "  Current commit: ${CURRENT}, expected: ${OPENPI_COMMIT}"
        echo "  Run: cd ${OPENPI_DIR} && git checkout ${OPENPI_COMMIT}"
    else
        echo "  Commit OK: ${CURRENT}"
    fi
    cd "${PROJECT_DIR}"
else
    echo "Cloning openpi (pinned to ${OPENPI_COMMIT})..."
    GIT_LFS_SKIP_SMUDGE=1 git clone --recurse-submodules \
        https://github.com/Physical-Intelligence/openpi.git "${OPENPI_DIR}"
    cd "${OPENPI_DIR}"
    git checkout "${OPENPI_COMMIT}"
    cd "${PROJECT_DIR}"
fi

# ── Install dependencies ──────────────────────────────────────
echo ""
echo "Installing openpi dependencies via uv..."
cd "${OPENPI_DIR}"
GIT_LFS_SKIP_SMUDGE=1 uv sync
cd "${PROJECT_DIR}"

# ── Apply patches for known bugs ──────────────────────────────
echo ""
echo "Checking for known bug patches..."
CONFIG_FILE="${OPENPI_DIR}/src/openpi/training/config.py"
if [ -f "${CONFIG_FILE}" ]; then
    # Check if quantile norm fix is needed for pi0_fast_libero (issue #618)
    if grep -q 'pi0_fast_libero' "${CONFIG_FILE}"; then
        if ! grep -A5 'pi0_fast_libero' "${CONFIG_FILE}" | grep -q 'use_quantile_norm'; then
            echo "  NOTE: pi0_fast_libero may be missing use_quantile_norm=True (issue #618)"
            echo "  Check PR #656 for the fix. You may need to apply it manually."
        else
            echo "  quantile_norm: OK"
        fi
    fi
fi

# ── Download LIBERO data ──────────────────────────────────────
echo ""
echo "LIBERO data download options:"
echo "  Option A (recommended): Pre-converted LeRobot format from HuggingFace"
echo "    The dataset will auto-download when you first run training."
echo "    HF repo: physical-intelligence/libero"
echo ""
echo "  Option B: Manual download for exploration"
echo "    cd ${OPENPI_DIR} && uv run python -c \\"
echo "      \"from lerobot.common.datasets.lerobot_dataset import LeRobotDataset; \\"
echo "      ds = LeRobotDataset('physical-intelligence/libero')\""
echo ""

# ── Compute norm stats ────────────────────────────────────────
echo "To compute normalization stats (required before training):"
echo "  cd ${OPENPI_DIR}"
echo "  uv run scripts/compute_norm_stats.py --config-name pi0_libero_low_mem_finetune"
echo "  uv run scripts/compute_norm_stats.py --config-name pi0_fast_libero_low_mem_finetune"
echo ""

echo "=== Setup complete ==="
echo ""
echo "Next steps:"
echo "  1. Run smoke test:  ./scripts/smoke_test.sh"
echo "  2. Compute norm stats (see commands above)"
echo "  3. Train on 4090:   ./scripts/train.sh pi0"
echo "  4. Evaluate:        ./scripts/eval.sh pi0"
