"""Generator interface and factory. Every arm calls the same generate() with greedy decoding."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from ftstudy.config import StudyConfig
    from ftstudy.data.dataset import Dataset


class Generator(Protocol):
    name: str

    def generate(self, batch: list[list[dict[str, str]]]) -> list[str]: ...

    def count_tokens(self, messages: list[dict[str, str]]) -> int: ...


def estimate_tokens(messages: list[dict[str, str]]) -> int:
    return sum(len(m["content"]) for m in messages) // 4 + 4 * len(messages)


def make_generator(cfg: StudyConfig, dataset: Dataset, adapter_dir: Path | None = None) -> Generator:
    if cfg.model.backend == "mock":
        from ftstudy.models.mock import MockGenerator

        return MockGenerator(dataset, adapter_dir)
    from ftstudy.models.hf import HFGenerator

    return HFGenerator(cfg.model, adapter_dir)


def free_gpu_memory() -> None:
    """Give the GPU back the memory of models nothing refers to any more, reference cycles included. Call it after
    dropping the last reference to a model, before loading or training the next one."""
    import gc
    import sys

    gc.collect()
    torch = sys.modules.get("torch")  # never import torch here: mock runs may not have it
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
