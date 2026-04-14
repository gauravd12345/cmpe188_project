"""Baseline VLA-style policy for robot-hand control.

This file provides a simple, explicit baseline that maps language + state
into actions. It is intentionally lightweight so the team can later swap in
learned models while preserving interfaces.
"""

from dataclasses import dataclass
from typing import Dict, List


@dataclass
class RobotState:
    """Minimal state representation for the hand/object setup."""

    hand_position: float
    object_position: float
    gripper_open: bool


class BaselineVLAController:
    """Rule-based controller that mimics VLA action selection."""

    def predict_action(self, instruction: str, state: RobotState) -> Dict[str, float]:
        instruction_lower = instruction.lower()
        has_pick = "pick" in instruction_lower or "grab" in instruction_lower
        has_place = "place" in instruction_lower or "drop" in instruction_lower

        if "open" in instruction_lower:
            return {"delta_hand": 0.0, "gripper_open": 1.0}
        if "close" in instruction_lower:
            return {"delta_hand": 0.0, "gripper_open": 0.0}

        if has_pick and has_place:
            # Two-stage behavior: approach + grasp, then carry object to target.
            carrying_object = (not state.gripper_open) and abs(state.hand_position - state.object_position) < 0.08

            if carrying_object:
                if state.hand_position > 0.9:
                    return {"delta_hand": 0.0, "gripper_open": 1.0}
                return {"delta_hand": 0.12, "gripper_open": 0.0}

            delta = state.object_position - state.hand_position
            if abs(delta) < 0.05:
                return {"delta_hand": 0.0, "gripper_open": 0.0}
            return {"delta_hand": 0.15 if delta > 0 else -0.15, "gripper_open": 1.0}

        if has_pick:
            delta = state.object_position - state.hand_position
            # Move toward object, then close when close enough.
            if abs(delta) < 0.05:
                return {"delta_hand": 0.0, "gripper_open": 0.0}
            return {"delta_hand": 0.15 if delta > 0 else -0.15, "gripper_open": 1.0}

        if has_place:
            return {"delta_hand": 0.10, "gripper_open": 1.0}

        # Safe default: hold current position and keep gripper open.
        return {"delta_hand": 0.0, "gripper_open": 1.0}

    def rollout(self, instruction: str, initial_state: RobotState, steps: int = 10) -> List[Dict[str, float]]:
        """Generate a short action sequence for quick testing."""

        current = RobotState(
            hand_position=initial_state.hand_position,
            object_position=initial_state.object_position,
            gripper_open=initial_state.gripper_open,
        )
        actions: List[Dict[str, float]] = []

        for _ in range(steps):
            action = self.predict_action(instruction, current)
            actions.append(action)
            current.hand_position += action["delta_hand"]
            current.gripper_open = bool(action["gripper_open"])

        return actions
