#!/usr/bin/env bash
# Run LIBERO simulation test inside Docker
# Builds the LIBERO Docker container and runs sim_test.py
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OPENPI_DIR="${PROJECT_DIR}/openpi"
OUTPUT_DIR="${PROJECT_DIR}/results/sim_test"

mkdir -p "${OUTPUT_DIR}"

echo "=== Step 6: LIBERO Simulation Test (Docker) ==="
echo ""

# Build the LIBERO Docker image (uses openpi's Dockerfile)
echo "Building LIBERO Docker image..."
docker build \
    -t libero-sim-test \
    -f "${OPENPI_DIR}/examples/libero/Dockerfile" \
    "${OPENPI_DIR}" 2>&1 | tail -3

echo ""
echo "Running simulation test..."
echo ""

# Run sim_test.py inside the container
# The Dockerfile's LIBERO config can be empty, so we fix it at runtime
docker run --rm \
    --gpus all \
    -v "${OPENPI_DIR}:/app" \
    -v "${PROJECT_DIR}/scripts/sim_test.py:/app/sim_test.py:ro" \
    -v "${OUTPUT_DIR}:/output" \
    -e MUJOCO_GL=egl \
    libero-sim-test \
    /bin/bash -c '
source /.venv/bin/activate

# Fix LIBERO config (Dockerfile heredoc may produce empty YAML)
mkdir -p /tmp/libero
python -c "
import yaml
config = {
    \"benchmark_root\": \"/app/third_party/libero/libero/libero\",
    \"bddl_files\": \"/app/third_party/libero/libero/libero/bddl_files\",
    \"init_states\": \"/app/third_party/libero/libero/libero/init_files\",
    \"datasets\": \"/app/third_party/libero/libero/datasets\",
    \"assets\": \"/app/third_party/libero/libero/libero/assets\",
}
with open(\"/tmp/libero/config.yaml\", \"w\") as f:
    yaml.dump(config, f)
"

python /app/sim_test.py
'

echo ""
echo "Evidence frames saved to: ${OUTPUT_DIR}/"
ls -la "${OUTPUT_DIR}/"
