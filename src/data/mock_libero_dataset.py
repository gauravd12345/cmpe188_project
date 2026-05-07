"""Mock LIBERO dataset for pipeline sanity checks.

This does NOT represent real LIBERO observations/actions.
It only provides a LIBERO-like interface (episodes with instruction,
observations, and actions) so we can validate wiring end-to-end.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any, Dict, List, Mapping, Sequence

from src.data.libero_types import LiberoDataset, LiberoEpisode


DEFAULT_INSTRUCTIONS = [
    "pick the object and place it at the target",
    "grab the object and place it at the target",
    "pick the object and drop it at the target",
    "grab the object and drop it at the target",
]


@dataclass(frozen=True)
class MockLiberoConfig:
    num_episodes: int = 50
    seed: int = 0


class MockLiberoDataset(LiberoDataset):
    def __init__(
        self,
        *,
        instructions: Sequence[str] = DEFAULT_INSTRUCTIONS,
        config: MockLiberoConfig = MockLiberoConfig(),
    ) -> None:
        self._instructions = list(instructions)
        self._config = config

        rng = random.Random(config.seed)
        self._episodes: List[LiberoEpisode] = []
        for i in range(config.num_episodes):
            instruction = self._instructions[rng.randrange(0, len(self._instructions))]
            episode_id = f"mock_{i:05d}"

            # Observations/actions are placeholders. Downstream code should not
            # assume any particular tensor shape until real LIBERO integration.
            num_steps = rng.randrange(6, 15)
            observations: List[Dict[str, Any]] = []
            actions: List[Dict[str, Any]] = []
            for t in range(num_steps):
                observations.append(
                    {
                        "t": t,
                        "proprio_state": [rng.random() for _ in range(7)],
                        "rgb_views": [[[rng.random()]]],  # placeholder nested structure
                    }
                )
                actions.append(
                    {
                        "t": t,
                        "continuous_action": [rng.uniform(-1, 1) for _ in range(7)],
                    }
                )

            metadata: Mapping[str, Any] = {"source": "mock", "instruction": instruction}
            self._episodes.append(
                LiberoEpisode(
                    episode_id=episode_id,
                    instruction=instruction,
                    observations=observations,
                    actions=actions,
                    metadata=metadata,
                )
            )

    def __len__(self) -> int:
        return len(self._episodes)

    def __getitem__(self, idx: int) -> LiberoEpisode:
        return self._episodes[idx]

