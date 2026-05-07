"""Pi0 / Pi0-FAST controller stubs.

These are temporary wrappers around the existing rule-based baseline so that:
1) you can already run side-by-side comparisons and evaluation loops, and
2) later you can replace the delegate with real Pi0 / Pi0-FAST inference.
"""

from typing import Dict

from src.vla_controller import BaselineVLAController, RobotState


class Pi0VLAController:
    """Controller interface wrapper for Pi0 (flow matching)."""

    def __init__(self) -> None:
        self._delegate = BaselineVLAController()

    def predict_action(self, instruction: str, state: RobotState) -> Dict[str, float]:
        return self._delegate.predict_action(instruction, state)


class Pi0FastVLAController:
    """Controller interface wrapper for Pi0-FAST (autoregressive tokenization)."""

    def __init__(self) -> None:
        self._delegate = BaselineVLAController()

    def predict_action(self, instruction: str, state: RobotState) -> Dict[str, float]:
        return self._delegate.predict_action(instruction, state)

