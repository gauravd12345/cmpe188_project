"""Sanity check for the (mock) LIBERO dataset pipeline.

This verifies that:
- dataset loading works via `load_libero_dataset(...)`
- episodes expose instruction + observation/action sequences
"""

from __future__ import annotations

from pathlib import Path
import argparse
import sys
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.libero_loader import LiberoLoaderConfig, load_libero_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--instructions",
        nargs="*",
        default=[],
        help="Optional list of instruction strings to sample from.",
    )
    parser.add_argument("--print-first-n", type=int, default=2)
    args = parser.parse_args()

    cfg = LiberoLoaderConfig(
        use_mock=True,
        mock_num_episodes=args.num_episodes,
        seed=args.seed,
    )

    instructions: Sequence[str] | None = args.instructions if args.instructions else None

    dataset = load_libero_dataset(config=cfg, instructions=instructions)

    print(f"Loaded dataset: {len(dataset)} episodes")
    for i in range(min(args.print_first_n, len(dataset))):
        ep = dataset[i]
        print("")
        print(f"Episode: {ep.episode_id}")
        print(f"Instruction: {ep.instruction}")
        print(f"Num observations: {len(ep.observations)}")
        print(f"Num actions: {len(ep.actions)}")
        if ep.metadata is not None:
            print(f"Metadata keys: {list(ep.metadata.keys())}")


if __name__ == "__main__":
    main()

