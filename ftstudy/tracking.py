"""MLflow experiment tracking (pip install -e ".[tracking]"). Without MLflow, or with tracking disabled, every
call is a no-op, so the study runs the same either way. Browse runs with:  mlflow ui --backend-store-uri <uri>"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ftstudy.config import StudyConfig

log = logging.getLogger(__name__)


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = ",".join(map(str, v)) if isinstance(v, list) else v
    return out


class Tracker:
    def __init__(self, cfg: StudyConfig):
        self.mlflow = None
        if not cfg.tracking.enabled:
            return
        try:
            import mlflow
        except ImportError:
            log.info("mlflow not installed: tracking disabled")
            return
        uri = cfg.tracking.uri
        if uri.startswith("sqlite:///") and not Path(uri[len("sqlite:///"):]).is_absolute():
            uri = "sqlite:///" + str(cfg.path(uri[len("sqlite:///"):])).replace("\\", "/")
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(cfg.tracking.experiment)
        self.mlflow = mlflow
        self.uri = uri

    @property
    def active(self) -> bool:
        return self.mlflow is not None

    @contextlib.contextmanager
    def run(self, name: str, nested: bool = False, tags: dict[str, str] | None = None) -> Iterator[None]:
        if not self.mlflow:
            yield
            return
        with self.mlflow.start_run(run_name=name, nested=nested, tags=tags or {}):
            yield

    def params(self, params: dict[str, Any]) -> None:
        if self.mlflow:
            flat = {k: str(v)[:500] for k, v in flatten(params).items()}
            items = list(flat.items())
            for i in range(0, len(items), 100):  # MLflow accepts at most 100 params per call
                self.mlflow.log_params(dict(items[i: i + 100]))

    def metrics(self, metrics: dict[str, Any], step: int | None = None) -> None:
        if self.mlflow:
            clean = {k: float(v) for k, v in flatten(metrics).items() if isinstance(v, (int, float)) and v is not None}
            self.mlflow.log_metrics(clean, step=step)

    def artifact(self, path: Path) -> None:
        if self.mlflow and path.exists():
            (self.mlflow.log_artifacts if path.is_dir() else self.mlflow.log_artifact)(str(path))
