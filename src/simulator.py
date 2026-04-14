"""Simple 1D robot-hand simulation for baseline testing."""

from dataclasses import dataclass
from typing import Dict, Tuple

from src.vla_controller import BaselineVLAController, RobotState


@dataclass
class SimResult:
    success: bool
    final_state: RobotState
    steps_taken: int


class RobotHandSimulator:
    """Minimal simulation loop for grasp/place style instructions."""

    def __init__(self) -> None:
        self.controller = BaselineVLAController()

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

    def run_episode(self, instruction: str, steps: int = 20) -> SimResult:
        state = RobotState(hand_position=0.0, object_position=0.6, gripper_open=True)

        for i in range(steps):
            action = self.controller.predict_action(instruction, state)
            state = self.step(state, action)

            # Simple success condition: object moved near target region.
            if state.object_position > 0.85:
                return SimResult(success=True, final_state=state, steps_taken=i + 1)

        return SimResult(success=False, final_state=state, steps_taken=steps)


def run_demo_instruction(instruction: str) -> Tuple[bool, int]:
    sim = RobotHandSimulator()
    result = sim.run_episode(instruction)
    return result.success, result.steps_taken
