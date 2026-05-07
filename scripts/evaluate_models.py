"""Evaluation harness for controller comparisons.

This runs multiple simulated episodes for Pi0 vs Pi0-FAST and reports:
- success rate
- average steps to termination
- action smoothness proxy
- average final object position (trajectory quality proxy)
"""

from __future__ import annotations

from pathlib import Path
import argparse
import json
import sys
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pi_controllers import Pi0FastVLAController, Pi0VLAController
from src.simulator import RobotHandSimulator, SimResult


DEFAULT_INSTRUCTIONS = [
    "pick the object and place it at the target",
    "grab the object and place it at the target",
    "pick the object and drop it at the target",
    "grab the object and drop it at the target",
]


def compute_action_smoothness(actions: Optional[List[Dict[str, float]]]) -> float:
    """Mean abs change in delta_hand between consecutive actions."""
    if not actions or len(actions) < 2:
        return 0.0
    deltas = [float(a["delta_hand"]) for a in actions]
    diffs = [abs(deltas[i + 1] - deltas[i]) for i in range(len(deltas) - 1)]
    return sum(diffs) / len(diffs)


def eval_instruction(
    controller,
    instruction: str,
    *,
    episodes: int,
    steps: int,
    base_seed: int,
) -> Dict[str, float]:
    sim = RobotHandSimulator(controller=controller)

    successes = 0
    steps_sum = 0.0
    smooth_sum = 0.0
    final_obj_sum = 0.0

    for ep in range(episodes):
        seed = base_seed + ep
        result: SimResult = sim.run_episode(
            instruction,
            steps=steps,
            seed=seed,
            return_actions=True,
        )
        successes += int(result.success)
        steps_sum += float(result.steps_taken)
        smooth_sum += compute_action_smoothness(result.actions)
        final_obj_sum += float(result.final_state.object_position)

    return {
        "success_rate": successes / episodes,
        "avg_steps_taken": steps_sum / episodes,
        "avg_action_smoothness": smooth_sum / episodes,
        "avg_final_object_position": final_obj_sum / episodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=20, help="Number of episodes per instruction.")
    parser.add_argument("--steps", type=int, default=20, help="Max steps per episode.")
    parser.add_argument("--seed", type=int, default=123, help="Base seed for deterministic evaluation.")
    parser.add_argument(
        "--instruction",
        type=str,
        default="",
        help="If provided, evaluate only this single instruction.",
    )
    parser.add_argument("--json", action="store_true", help="Print results as JSON.")
    args = parser.parse_args()

    instructions = [args.instruction] if args.instruction.strip() else DEFAULT_INSTRUCTIONS

    models = [
        ("Pi0 (Flow Matching)", Pi0VLAController()),
        ("Pi0-FAST (Autoregressive Tokenization)", Pi0FastVLAController()),
    ]

    all_results: Dict[str, Dict[str, Dict[str, float]]] = {}

    for instruction in instructions:
        per_model: Dict[str, Dict[str, float]] = {}
        for model_name, controller in models:
            per_model[model_name] = eval_instruction(
                controller,
                instruction,
                episodes=args.episodes,
                steps=args.steps,
                base_seed=args.seed,
            )
        all_results[instruction] = per_model

    if args.json:
        print(json.dumps(all_results, indent=2))
        return

    for instruction in instructions:
        print(f"Instruction: {instruction}")
        for model_name, _ in models:
            r = all_results[instruction][model_name]
            print(f"  {model_name}")
            print(f"    Success rate: {r['success_rate']:.3f}")
            print(f"    Avg steps: {r['avg_steps_taken']:.2f}")
            print(f"    Avg smoothness: {r['avg_action_smoothness']:.6f}")
            print(f"    Avg final object pos: {r['avg_final_object_position']:.3f}")
        print("")


if __name__ == "__main__":
    main()

