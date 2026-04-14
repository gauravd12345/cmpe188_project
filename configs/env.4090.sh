# Source this file on the 4090 machine before training
# Usage: source configs/env.4090.sh

# JAX: allocate 90% of VRAM (mandatory for 24GB GPUs)
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9

# MuJoCo: headless GPU rendering
export MUJOCO_GL=egl

# WandB project name
export WANDB_PROJECT="cmpe188-vla-compare"

# Optional: disable WandB for local-only runs
# export WANDB_MODE=offline
