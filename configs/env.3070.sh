# Source this file on the 3070 dev machine
# Usage: source configs/env.3070.sh
#
# This machine is for: development, data exploration, LIBERO sim, inference (tight)
# Training is NOT supported on 8GB VRAM.

# JAX: conservative memory allocation for 8GB
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.7
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# MuJoCo: headless GPU rendering
export MUJOCO_GL=egl

# WandB: offline only (dev machine)
export WANDB_MODE=offline
