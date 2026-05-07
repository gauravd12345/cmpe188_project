"""Simple 1D robot-hand simulation for baseline testing."""

from dataclasses import dataclass
import random
from typing import Dict, List, Optional, Protocol, Tuple

from src.vla_controller import BaselineVLAController, RobotState


class VLAController(Protocol):
    """Minimal interface required by the simulator."""

    def predict_action(self, instruction: str, state: RobotState) -> Dict[str, float]:
        raise NotImplementedError


@dataclass
class SimResult:
    success: bool
    final_state: RobotState
    steps_taken: int
    actions: Optional[List[Dict[str, float]]] = None


class RobotHandSimulator:
    """Minimal simulation loop for grasp/place style instructions."""

    def __init__(self, controller: Optional[VLAController] = None) -> None:
        # Default to the existing baseline rules if no controller is provided.
        self.controller = controller or BaselineVLAController()

    def step(self, state: RobotState, action: Dict[str, float]) -> RobotState:
        next_hand = state.hand_position + action["delta_hand"]
        gripper_open = bool(action["gripper_open"])
        object_position = state.object_position

        # If the gripper is already holding the object, move it with the hand.
        was_holding_object = (not state.gripper_open) and abs(state.hand_position - state.object_position) < 0.07
        if not gripper_open and was_holding_object:
            object_position = next_hand
        # If gripper closes near the object this step, grasp it.
        elif not gripper_open and abs(next_hand - object_position) < 0.07:
            object_position = next_hand

        return RobotState(
            hand_position=next_hand,
            object_position=object_position,
            gripper_open=gripper_open,
        )

    def run_episode(
        self,
        instruction: str,
        steps: int = 20,
        initial_state: Optional[RobotState] = None,
        seed: Optional[int] = None,
        return_actions: bool = False,
    ) -> SimResult:
        rng = random.Random(seed) if seed is not None else None
        if initial_state is None:
            # Small variability makes evaluation less trivial (and deterministic via `seed`).
            if rng is not None:
                hand0 = rng.uniform(-0.05, 0.05)
                obj0 = rng.uniform(0.55, 0.65)
            else:
                hand0 = 0.0
                obj0 = 0.6
            state = RobotState(hand_position=hand0, object_position=obj0, gripper_open=True)
        else:
            state = initial_state

        actions: List[Dict[str, float]] = []

        for i in range(steps):
            action = self.controller.predict_action(instruction, state)
            if return_actions:
                actions.append(action)
            state = self.step(state, action)

            # Simple success condition: object moved near target region.
            if state.object_position > 0.85:
                return SimResult(
                    success=True,
                    final_state=state,
                    steps_taken=i + 1,
                    actions=(actions if return_actions else None),
                )

        return SimResult(
            success=False,
            final_state=state,
            steps_taken=steps,
            actions=(actions if return_actions else None),
        )


def run_demo_instruction(instruction: str, seed: Optional[int] = None) -> Tuple[bool, int]:
    sim = RobotHandSimulator()
    result = sim.run_episode(instruction, seed=seed)
    return result.success, result.steps_taken
