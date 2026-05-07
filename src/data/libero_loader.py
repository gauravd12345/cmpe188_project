"""LIBERO loader interface.

Right now this repo does not ship with the full LIBERO / OpenVLA Pi0
dependency stack, so we provide:
- `MockLiberoDataset` for local wiring tests
- `load_libero_dataset(...)` as a placeholder entry point for real integration
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from src.data.libero_types import LiberoDataset
from src.data.mock_libero_dataset import MockLiberoConfig, MockLiberoDataset


@dataclass(frozen=True)
class LiberoLoaderConfig:
    dataset_root: str = ""
    suite: str = "LIBERO-Spatial"
    split: str = "train"
    # If true, we load a mock dataset so the pipeline can run offline.
    use_mock: bool = True

    # Mock controls
    mock_num_episodes: int = 50
    seed: int = 0


def load_libero_dataset(
    *,
    config: LiberoLoaderConfig,
    instructions: Optional[Sequence[str]] = None,
) -> LiberoDataset:
    """Load a LIBERO-style dataset.

    When `config.use_mock=True`, returns `MockLiberoDataset`.
    When false, this raises a clear error so you know exactly what to implement.
    """

    if config.use_mock:
        kwargs = {}
        if instructions is not None:
            kwargs["instructions"] = instructions
        return MockLiberoDataset(
            **kwargs,
            config=MockLiberoConfig(num_episodes=config.mock_num_episodes, seed=config.seed),
        )

    raise NotImplementedError(
        "Real LIBERO integration is not implemented in this repo yet. "
        "Set config.use_mock=True to use MockLiberoDataset, or add a real "
        "LIBERO dataset wrapper here (observations, actions, instruction extraction)."
    )

