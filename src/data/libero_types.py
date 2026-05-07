"""Core LIBERO-style dataset types.

We keep these intentionally lightweight because the repo currently does not
include the full LIBERO + OpenVLA/Pi0 dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence


@dataclass(frozen=True)
class LiberoEpisode:
    """One language-conditioned manipulation episode."""

    episode_id: str
    instruction: str
    observations: Sequence[Any]
    actions: Sequence[Any]
    # Optional metadata (suite/task names, success labels, etc.)
    metadata: Mapping[str, Any] | None = None


class LiberoDataset:
    """Minimal dataset interface expected by our evaluation pipeline."""

    def __len__(self) -> int:  # pragma: no cover
        raise NotImplementedError

    def __getitem__(self, idx: int) -> LiberoEpisode:  # pragma: no cover
        raise NotImplementedError


def episode_collate(batch: List[LiberoEpisode]) -> Dict[str, Any]:
    """Simple collate function for small experiments."""
    return {
        "episode_ids": [e.episode_id for e in batch],
        "instructions": [e.instruction for e in batch],
        "observations": [e.observations for e in batch],
        "actions": [e.actions for e in batch],
        "metadata": [e.metadata for e in batch],
    }

