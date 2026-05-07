"""Side-by-side comparison of Pi0 vs Pi0-FAST controllers.

At the moment these controllers are stubs wrapping the baseline rules,
but the evaluation harness is ready for swapping in real models later.
"""

from __future__ import annotations

from pathlib import Path
import argparse
import sys
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pi_controllers import Pi0FastVLAController, Pi0VLAController
from src.simulator import RobotHandSimulator, SimResult


def compute_action_smoothness(actions: Optional[List[Dict[str, float]]]) -> float:
    """Mean abs change in delta_hand between consecutive actions."""
    if not actions or len(actions) < 2:
        return 0.0
    deltas = [float(a["delta_hand"]) for a in actions]
    diffs = [abs(deltas[i + 1] - deltas[i]) for i in range(len(deltas) - 1)]
    return sum(diffs) / len(diffs)


def run_one(
    controller,
    instruction: str,
    *,
    steps: int,
    seed: int,
) -> tuple[SimResult, float]:
    sim = RobotHandSimulator(controller=controller)
    result = sim.run_episode(instruction, steps=steps, seed=seed, return_actions=True)
    smoothness = compute_action_smoothness(result.actions)
    return result, smoothness


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--instruction",
        type=str,
        default="pick the object and place it at the target",
        help="Language instruction to run in the simulation.",
    )
    parser.add_argument("--steps", type=int, default=20, help="Max steps per episode.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for deterministic initial state.")
    args = parser.parse_args()

    models = [
        ("Pi0 (Flow Matching)", Pi0VLAController()),
        ("Pi0-FAST (Autoregressive Tokenization)", Pi0FastVLAController()),
    ]

    print(f"Instruction: {args.instruction}")
    print(f"Steps limit: {args.steps}")
    print(f"Seed: {args.seed}")
    print("")

    for name, controller in models:
        result, smoothness = run_one(controller, args.instruction, steps=args.steps, seed=args.seed)
        print(name)
        print(f"  Success: {result.success}")
        print(f"  Steps taken: {result.steps_taken}")
        print(
            f"  Final state: hand={result.final_state.hand_position:.3f}, "
            f"object={result.final_state.object_position:.3f}, gripper_open={result.final_state.gripper_open}"
        )
        print(f"  Action smoothness: {smoothness:.6f}")
        print("")


if __name__ == "__main__":
    main()

