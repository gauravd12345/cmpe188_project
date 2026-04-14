# Comparative Analysis of Vision-Language-Action Architectures
## Pi0 (Flow Matching) vs. Pi0-FAST (Autoregressive Tokenization) for Language-Conditioned Robotic Manipulation

## Team Information
- **Team Members:** Kartik Reddy Katam, Gaurav Dharmadhikari
- **Emails:** kartikreddy.katam@gmail.com, gaurav.dharrmadhikari@sjsu.edu
- **SJSU IDs:** 015765542, 017038177
- **Project Option:** Option 2 - ML Model Training

## Problem Statement
This project compares two state-of-the-art Vision-Language-Action (VLA) architectures on the exact same robotic manipulation tasks:
- **Pi0:** flow matching action trajectory generation
- **Pi0-FAST:** autoregressive discrete tokenization for action chunks

Both models share similar vision and language backbones but differ in action generation strategy.  
Our core research question is:

How do these architectural differences affect:
- manipulation success rate
- trajectory quality
- inference speed
- generalization to out-of-distribution tasks

## Dataset / Data Source
We will use the **LIBERO benchmark** (Liu et al., NeurIPS 2023), a standardized suite for language-conditioned manipulation with a Franka Emika Panda 7-DOF robot arm.

LIBERO includes approximately **130 tasks** across 4 suites:
1. **LIBERO-Spatial** - same objects, varied arrangements
2. **LIBERO-Object** - different objects, similar arrangements
3. **LIBERO-Goal** - same setup, different language goals
4. **LIBERO-Long** - multi-step long-horizon tasks

Each task provides 50 human tele-operated demonstrations.  
Total data is approximately **6.5k demonstrations** with:
- 2 RGB camera views
- 7D proprioceptive robot state
- 7D continuous action labels
- natural-language task instructions

## Planned Model / System Approach
1. Train/evaluate Pi0 and Pi0-FAST under matched conditions using LIBERO.
2. Keep training/evaluation setup consistent to isolate architecture effects.
3. Measure performance by task completion, action smoothness, trajectory quality, and runtime.
4. Analyze failure modes by task suite and scenario complexity.
5. (Stretch) Fine-tune/evaluate on DROID-style real-world data for transfer and robustness.

## Current Implementation Progress
- Repository initialized with project scaffolding and baseline code
- Initial simulation and control pipeline prepared in `src/` and `scripts/`
- Proposal finalized with dataset and evaluation scope
- Next active milestone: integrate LIBERO data pipeline and baseline training/evaluation scripts for Pi0 vs Pi0-FAST

## Final Demo Plan
The final demo will provide a side-by-side interface where both models execute identical language instructions on the simulated robot arm (parallel execution if compute permits, otherwise sequential).  
The interface will display:
- live camera observations
- generated action trajectories
- task completion outcome and timing metrics

We will also report quantitative results across all LIBERO suites and include failure-mode analysis. If resources allow, we will additionally test generalization after fine-tuning with DROID-style data.

## Project Structure
- `src/` - core model, simulation, and evaluation code
- `scripts/` - runnable training/evaluation/demo entry points
- `data/` - dataset metadata, configs, and processed outputs
- `docs/` - experiment notes, reports, and references

## References / Open Source Code
- Physical Intelligence, "pi0: A Vision-Language-Action Flow Model for General Robot Control," arXiv:2410.24164, 2024. Code: [https://github.com/Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi)
- Pertsch et al., "FAST: Efficient Action Tokenization for Vision-Language-Action Models," arXiv:2501.09747, 2025.
- Physical Intelligence, "pi0.5: A Vision-Language-Action Model with Open-World Generalization," arXiv:2504.16054, 2025.
- Liu et al., "LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning," NeurIPS 2023. Code: [https://github.com/Lifelong-Robot-Learning/LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)
- Kim et al., "OpenVLA: An Open-Source Vision-Language-Action Model," arXiv:2406.09246, 2024.
- Hugging Face LeRobot, PyTorch port of Pi0/Pi0-FAST: [https://huggingface.co/blog/pi0](https://huggingface.co/blog/pi0)
