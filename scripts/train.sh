#!/usr/bin/env bash
# Unified training launcher for Pi0 and Pi0-FAST LoRA fine-tuning on LIBERO
# Usage: ./scripts/train.sh <pi0|pi0_fast> [--steps N] [--batch-size N] [--exp-name NAME]
#
# Requires: RTX 4090 (24GB) or better
# Time estimate: ~4-8 hours per model on RTX 4090 (LoRA, 30k steps)
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OPENPI_DIR="${PROJECT_DIR}/openpi"

# ── Parse args ─────────────────────────────────────────────────
MODEL="${1:-}"
shift || true

STEPS=""
BATCH=""
EXP_NAME=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --steps) STEPS="$2"; shift 2 ;;
        --batch-size) BATCH="$2"; shift 2 ;;
        --exp-name) EXP_NAME="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

case "${MODEL}" in
    pi0)
        CONFIG="pi0_libero_low_mem_finetune"
        EXP_NAME="${EXP_NAME:-pi0_lora_libero}"
        ;;
    pi0_fast)
        CONFIG="pi0_fast_libero_low_mem_finetune"
        EXP_NAME="${EXP_NAME:-pi0fast_lora_libero}"
        ;;
    *)
        echo "Usage: $0 <pi0|pi0_fast> [--steps N] [--batch-size N] [--exp-name NAME]"
        echo ""
        echo "Models:"
        echo "  pi0       Pi0 (flow matching) LoRA fine-tuning"
        echo "  pi0_fast  Pi0-FAST (autoregressive) LoRA fine-tuning"
        exit 1
        ;;
esac

# ── VRAM check ─────────────────────────────────────────────────
if command -v nvidia-smi &>/dev/null; then
    GPU_VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    if [ "${GPU_VRAM}" -lt 22500 ]; then
        echo "ERROR: ${GPU_VRAM} MiB VRAM detected. LoRA training requires >=22,500 MiB."
        echo "Run this script on the 4090 machine."
        exit 1
    fi
fi

# ── Build command ──────────────────────────────────────────────
cd "${OPENPI_DIR}"

CMD="uv run scripts/train.py ${CONFIG} --exp-name=${EXP_NAME} --overwrite"

if [ -n "${STEPS}" ]; then
    CMD="${CMD} --num-train-steps=${STEPS}"
fi
if [ -n "${BATCH}" ]; then
    CMD="${CMD} --batch-size=${BATCH}"
fi

echo "=== Training: ${MODEL} ==="
echo "Config:   ${CONFIG}"
echo "Exp name: ${EXP_NAME}"
echo "Command:  ${CMD}"
echo ""

# JAX memory allocation — use 90% of VRAM (required for 24GB GPUs)
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9

# ── Norm stats check ───────────────────────────────────────────
echo "Checking normalization stats..."
if ! uv run python -c "
from openpi.training.config import get_config
c = get_config('${CONFIG}')
# This will fail if norm stats haven't been computed
" 2>/dev/null; then
    echo "Computing normalization stats first..."
    uv run scripts/compute_norm_stats.py --config-name "${CONFIG}"
fi

# ── Train ──────────────────────────────────────────────────────
echo ""
echo "Starting training..."
echo "Monitor with: tail -f ${OPENPI_DIR}/checkpoints/${CONFIG}/${EXP_NAME}/log.txt"
echo "WandB dashboard will open in browser (if configured)"
echo ""
exec ${CMD}
