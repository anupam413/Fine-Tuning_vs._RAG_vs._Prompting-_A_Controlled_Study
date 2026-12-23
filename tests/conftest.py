from __future__ import annotations

from pathlib import Path

import pytest

from ftstudy.config import StudyConfig, load_config

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def cfg(tmp_path: Path) -> StudyConfig:
    """Mock config with every output in a temporary folder and a smaller dataset."""
    c = load_config(ROOT / "configs" / "mock.yaml")
    c.output_dir = str(tmp_path / "results")
    c.adapters_dir = str(tmp_path / "adapters")
    c.data.dir = str(tmp_path / "data")
    c.data.n_entities = 40
    c.bootstrap_samples = 300
    c.serve.drift.reference_size = 120
    return c
