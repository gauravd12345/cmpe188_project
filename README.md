# Comparative Analysis of Vision-Language-Action Architectures

**Pi0 (Flow Matching) vs. Pi0-FAST (Autoregressive Tokenization) for Language-Conditioned Robotic Manipulation**

CMPE 188 — Machine Learning, San José State University

## Team Members

| Name | SJSU ID | Email |
|------|---------|-------|
| Kartik Reddy Katam | 015765542 | kartikreddy.katam@gmail.com |
| Gaurav Dharmadhikari | 017038177 | gaurav.dharrmadhikari@sjsu.edu |

## Problem Statement

Vision-Language-Action (VLA) models are the emerging architecture for general-purpose robotic manipulation. Two leading approaches share the same vision-language backbone (PaliGemma: SigLIP + Gemma 2B) but diverge fundamentally in how they generate robot actions:

- **Pi0**: Uses **flow matching** — iteratively denoises continuous action trajectories via a learned velocity field and a separate 300M-parameter action expert.
- **Pi0-FAST**: Uses **autoregressive tokenization** — discretizes continuous actions into token sequences via a learned FAST tokenizer, then predicts them autoregressively with the same LLM backbone (no separate expert).

**Research question**: How do these architectural differences in action generation affect manipulation performance, trajectory quality, inference speed, and generalization to out-of-distribution tasks?

## Dataset

**LIBERO** (Lynch et al., NeurIPS 2023) — a standardized evaluation suite for language-conditioned manipulation on a simulated Franka Emika Panda 7-DOF arm.

| Suite | Tasks | Tests |
|-------|-------|-------|
| LIBERO-Spatial | 10 | Spatial reasoning (same objects, varied arrangements) |
| LIBERO-Object | 10 | Object generalization (different objects, similar arrangements) |
| LIBERO-Goal | 10 | Goal understanding (same scene, different language instructions) |
| LIBERO-Long | 10 | Multi-step long-horizon composition |

- **~6,500 demonstrations** total (50 per task, teleoperated at 20 Hz)
- **Per-sample features**: 2 RGB cameras (256×256), 8-dim proprioception, 7-dim continuous actions, natural language task instructions

**Stretch goal**: Fine-tune on DROID (real-world data, ~76k demos) for out-of-distribution generalization analysis.

## Planned Model/System Approach

1. **Framework**: Physical Intelligence's [openpi](https://github.com/Physical-Intelligence/openpi) (JAX) — canonical implementation with official pretrained weights
2. **Training**: LoRA fine-tuning of both Pi0 and Pi0-FAST base checkpoints on all 4 LIBERO suites
3. **Evaluation**: Side-by-side comparison on task success rate, trajectory quality, inference latency, and failure mode classification
4. **Hardware**: NVIDIA RTX 4090 (24GB) for LoRA training, RTX 3070 for development/evaluation
5. **Stretch**: DROID fine-tuning (cloud A100) + OOD generalization testing

## Current Implementation Progress

- [x] Project proposal finalized
- [x] Repository created with project structure
- [x] Environment setup scripts (openpi + LIBERO)
- [x] Training and evaluation launcher scripts
- [x] Smoke test for pipeline validation
- [ ] LIBERO data downloaded and norm stats computed
- [ ] Pi0 LoRA fine-tuning on LIBERO
- [ ] Pi0-FAST LoRA fine-tuning on LIBERO
- [ ] Evaluation and comparison analysis
- [ ] DROID fine-tuning (stretch)
- [ ] Final report/blog post

## Repository Structure

```
├── configs/           # Hardware-specific environment configs
├── scripts/           # Setup, training, evaluation, validation
├── src/vla_compare/   # Project-specific code (patches, analysis utils)
├── analysis/          # Notebooks and visualization scripts
├── results/           # Experiment outputs (metrics, logs)
├── report/            # Blog/write-up drafts
└── project-proposal.txt
```

## Quick Start

```bash
# 1. Setup environment (clones openpi, installs deps, downloads data)
./scripts/setup.sh

# 2. Verify installation
./scripts/smoke_test.sh

# 3. Train (on 4090 only — requires 24GB VRAM)
./scripts/train.sh pi0       # Pi0 LoRA on LIBERO
./scripts/train.sh pi0_fast  # Pi0-FAST LoRA on LIBERO

# 4. Evaluate
./scripts/eval.sh pi0        # Evaluate Pi0 checkpoint
./scripts/eval.sh pi0_fast   # Evaluate Pi0-FAST checkpoint
```

## References

1. Physical Intelligence, "π0: A Vision-Language-Action Flow Model for General Robot Control," arXiv:2410.24164, 2024.
2. Pertsch et al., "FAST: Efficient Action Tokenization for Vision-Language-Action Models," arXiv:2501.09747, 2025.
3. Physical Intelligence, "π0.5: A Vision-Language-Action Model with Open-World Generalization," arXiv:2504.16054, 2025.
4. Liu et al., "LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning," NeurIPS 2023.
5. Kim et al., "OpenVLA: An Open-Source Vision-Language-Action Model," arXiv:2406.09246, 2024.
6. HuggingFace LeRobot, PyTorch port of Pi0/Pi0-FAST: huggingface.co/blog/pi0
