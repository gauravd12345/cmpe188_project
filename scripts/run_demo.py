"""Run a quick baseline demo for the project."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.simulator import run_demo_instruction


def main() -> None:
    instruction = "pick the object and place it at the target"
    success, steps = run_demo_instruction(instruction)
    print(f"Instruction: {instruction}")
    print(f"Success: {success}")
    print(f"Steps taken: {steps}")


if __name__ == "__main__":
    main()
