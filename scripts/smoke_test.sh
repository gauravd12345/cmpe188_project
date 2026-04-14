#!/usr/bin/env bash
# Smoke test: verify openpi installation, data loading, and GPU capabilities
# Safe to run on any GPU (including 3070 — no training attempted)
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OPENPI_DIR="${PROJECT_DIR}/openpi"

PASS=0
FAIL=0
WARN=0

result() {
    if [ "$1" = "PASS" ]; then
        echo "  ✓ $2"
        PASS=$((PASS + 1))
    elif [ "$1" = "FAIL" ]; then
        echo "  ✗ $2"
        FAIL=$((FAIL + 1))
    elif [ "$1" = "WARN" ]; then
        echo "  ⚠ $2"
        WARN=$((WARN + 1))
    fi
}

echo "=== Smoke Test ==="
echo ""

# ── 1. Check openpi exists ────────────────────────────────────
echo "1. openpi installation"
if [ ! -d "${OPENPI_DIR}" ]; then
    result FAIL "openpi not found at ${OPENPI_DIR}. Run ./scripts/setup.sh first."
    exit 1
fi
result PASS "openpi directory exists"

# ── 2. Check uv and venv ──────────────────────────────────────
echo "2. uv environment"
if [ ! -d "${OPENPI_DIR}/.venv" ]; then
    result FAIL "No .venv in openpi. Run: cd ${OPENPI_DIR} && GIT_LFS_SKIP_SMUDGE=1 uv sync"
else
    result PASS ".venv exists"
fi

# ── 3. Import checks ──────────────────────────────────────────
echo "3. Python imports"
cd "${OPENPI_DIR}"

uv run python -c "import jax; print(f'    JAX {jax.__version__}')" 2>/dev/null \
    && result PASS "JAX imports" \
    || result FAIL "JAX import failed"

uv run python -c "
import jax
devs = jax.devices()
for d in devs:
    print(f'    {d.platform}: {d.device_kind}')
" 2>/dev/null \
    && result PASS "JAX devices detected" \
    || result WARN "JAX device detection failed (CPU-only?)"

uv run python -c "from openpi.models import pi0, pi0_fast" 2>/dev/null \
    && result PASS "openpi model imports" \
    || result FAIL "openpi model import failed"

uv run python -c "from openpi.training.config import get_config" 2>/dev/null \
    && result PASS "openpi config imports" \
    || result FAIL "openpi config import failed"

# ── 4. Config loading ─────────────────────────────────────────
echo "4. Training configs"

for cfg in pi0_libero_low_mem_finetune pi0_fast_libero_low_mem_finetune; do
    uv run python -c "
from openpi.training.config import get_config
c = get_config('${cfg}')
print(f'    ${cfg}:')
print(f'      model: {type(c.model).__name__}')
print(f'      batch_size: {c.batch_size}')
print(f'      num_train_steps: {c.num_train_steps}')
" 2>/dev/null \
        && result PASS "Config: ${cfg}" \
        || result FAIL "Config load failed: ${cfg}"
done

# ── 5. GPU capability assessment ──────────────────────────────
echo "5. GPU capability"
if command -v nvidia-smi &>/dev/null; then
    GPU_VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader,nounits | head -1)
    echo "    GPU: ${GPU_NAME} (${GPU_VRAM} MiB)"

    if [ "${GPU_VRAM}" -ge 70000 ]; then
        result PASS "Full fine-tuning supported (${GPU_VRAM} MiB)"
    elif [ "${GPU_VRAM}" -ge 22500 ]; then
        result PASS "LoRA fine-tuning supported (${GPU_VRAM} MiB)"
        result WARN "Full fine-tuning NOT supported — use LoRA configs (*_low_mem_finetune)"
    elif [ "${GPU_VRAM}" -ge 8000 ]; then
        result WARN "Inference only (${GPU_VRAM} MiB). Training requires >=24GB GPU."
    else
        result WARN "Limited GPU (${GPU_VRAM} MiB). Inference may not fit."
    fi
else
    result WARN "No NVIDIA GPU detected"
fi

# ── 6. Data availability ──────────────────────────────────────
echo "6. Data"
uv run python -c "
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import os
cache = os.path.expanduser('~/.cache/huggingface/hub')
repo = 'physical-intelligence/libero'
# Just check if the dataset info is downloadable (doesn't download episodes)
ds = LeRobotDataset(repo)
print(f'    Episodes: {ds.num_episodes}')
print(f'    Frames: {ds.num_frames}')
" 2>/dev/null \
    && result PASS "LIBERO dataset accessible" \
    || result WARN "LIBERO dataset not cached. Will download on first training run."

cd "${PROJECT_DIR}"

# ── Summary ───────────────────────────────────────────────────
echo ""
echo "=== Results: ${PASS} passed, ${FAIL} failed, ${WARN} warnings ==="

if [ "${FAIL}" -gt 0 ]; then
    echo "Fix failures before proceeding."
    exit 1
elif [ "${WARN}" -gt 0 ]; then
    echo "Warnings are informational — check if they affect your workflow."
fi
