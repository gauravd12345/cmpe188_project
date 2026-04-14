# Robot Hand Manipulation with Vision-Language-Action (VLA)

## Team Members
- Gaurav Dharmadhikari
- Kartik Reddy Katam

## Problem Statement
Robotic hands struggle with dexterous manipulation in unstructured environments when commands are high-level (for example, "pick up the red cup and place it on the shelf"). This project explores whether a Vision-Language-Action (VLA) pipeline can map visual observations and natural-language instructions to coordinated robot-hand actions.

## Dataset / Data Source
- Public robotics demonstration datasets (candidate sources):
  - RLDS / Open X-Embodiment style trajectories
  - RoboNet manipulation trajectories
- Project-collected synthetic trajectories from a simple simulator in this repository

## Planned Model / System Approach
1. Ingest camera observation + instruction text
2. Encode image and language into a shared representation
3. Predict a low-level action command for robot-hand control
4. Execute command in simulation and log reward/success metrics

Current implementation starts with a lightweight baseline policy and simulation loop so the team can iterate quickly before integrating larger VLA backbones.

## Current Implementation Progress
- Repository initialized with a clean project structure
- Baseline VLA-style controller implemented in `src/vla_controller.py`
- Simple robot-hand simulation environment implemented in `src/simulator.py`
- End-to-end demo script added in `scripts/run_demo.py`
- Ready for team members to split work into modules (dataset prep, model upgrades, evaluation)

## Project Structure
- `src/` - core source code for controller and simulation
- `scripts/` - runnable entry points for experiments and demos
- `data/` - dataset files and generated trajectory logs
- `docs/` - notes, architecture diagrams, and experiment reports

## How to Run
```bash
python3 scripts/run_demo.py
```

## Near-Term Next Steps
- Replace heuristic baseline with a learned policy
- Add trajectory recording and evaluation metrics
- Connect real robot-hand interface (if hardware available)
