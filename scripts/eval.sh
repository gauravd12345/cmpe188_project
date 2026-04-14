#!/usr/bin/env bash
# LIBERO evaluation launcher
# Usage: ./scripts/eval.sh <pi0|pi0_fast> [--checkpoint STEP] [--suite SUITE]
#
# Runs the openpi policy server + LIBERO eval client via Docker
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OPENPI_DIR="${PROJECT_DIR}/openpi"
RESULTS_DIR="${PROJECT_DIR}/results"

# ── Parse args ─────────────────────────────────────────────────
MODEL="${1:-}"
shift || true

CHECKPOINT=""
SUITE="all"

while [[ $# -gt 0 ]]; do
    case $1 in
        --checkpoint) CHECKPOINT="$2"; shift 2 ;;
        --suite) SUITE="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

case "${MODEL}" in
    pi0)
        CONFIG="pi0_libero_low_mem_finetune"
        EXP_NAME="pi0_lora_libero"
        ;;
    pi0_fast)
        CONFIG="pi0_fast_libero_low_mem_finetune"
        EXP_NAME="pi0fast_lora_libero"
        ;;
    *)
        echo "Usage: $0 <pi0|pi0_fast> [--checkpoint STEP] [--suite SUITE]"
        echo ""
        echo "Suites: libero_spatial, libero_object, libero_goal, libero_10, all"
        exit 1
        ;;
esac

# ── Find checkpoint ────────────────────────────────────────────
CKPT_BASE="${OPENPI_DIR}/checkpoints/${CONFIG}/${EXP_NAME}"

if [ -n "${CHECKPOINT}" ]; then
    CKPT_DIR="${CKPT_BASE}/${CHECKPOINT}"
else
    # Find latest checkpoint
    if [ -d "${CKPT_BASE}" ]; then
        CKPT_DIR=$(ls -d "${CKPT_BASE}"/[0-9]* 2>/dev/null | sort -n | tail -1)
    fi
fi

if [ -z "${CKPT_DIR:-}" ] || [ ! -d "${CKPT_DIR:-}" ]; then
    echo "No checkpoint found at ${CKPT_BASE}"
    echo "Train first: ./scripts/train.sh ${MODEL}"
    exit 1
fi

echo "=== Evaluation: ${MODEL} ==="
echo "Config:     ${CONFIG}"
echo "Checkpoint: ${CKPT_DIR}"
echo "Suite:      ${SUITE}"
echo ""

cd "${OPENPI_DIR}"

# ── Determine suites ──────────────────────────────────────────
if [ "${SUITE}" = "all" ]; then
    SUITES=("libero_spatial" "libero_object" "libero_goal" "libero_10")
else
    SUITES=("${SUITE}")
fi

# ── Results output ─────────────────────────────────────────────
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULT_FILE="${RESULTS_DIR}/${MODEL}_${TIMESTAMP}.json"
mkdir -p "${RESULTS_DIR}"

echo "Results will be saved to: ${RESULT_FILE}"
echo ""

# ── Option 1: Docker-based eval (recommended) ─────────────────
echo "Starting evaluation via Docker..."
echo ""
echo "In terminal 1 — start the policy server:"
echo "  cd ${OPENPI_DIR}"
echo "  uv run scripts/serve_policy.py policy:checkpoint \\"
echo "    --policy.config=${CONFIG} \\"
echo "    --policy.dir=${CKPT_DIR}"
echo ""
echo "In terminal 2 — run LIBERO eval:"
echo "  cd ${OPENPI_DIR}"

for suite in "${SUITES[@]}"; do
    echo "  TASK_SUITE=${suite} docker compose -f examples/libero/compose.yml up --build"
done

echo ""
echo "Results will be printed by the eval client."
echo "Copy them to: ${RESULT_FILE}"
