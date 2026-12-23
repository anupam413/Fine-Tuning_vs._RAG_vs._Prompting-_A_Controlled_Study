"""LoRA hyperparameter sweep (grid or random search). Each trial trains an adapter and is scored on the
validation split only; the test splits are never used for selection. Pass the sweep directory to
`ftstudy study --lora-from <dir>` to run the study with the best trial's settings."""

from __future__ import annotations

import itertools
import json
import random
import time
from pathlib import Path
from typing import Any

from rich.console import Console

from ftstudy.config import StudyConfig, SweepConfig, with_overrides
from ftstudy.data.dataset import load_or_build
from ftstudy.tracking import Tracker
from ftstudy.train_lora import train


def trials(sweep: SweepConfig) -> list[dict[str, Any]]:
    keys = list(sweep.space)
    grid = [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*(sweep.space[k] for k in keys))]
    if sweep.method == "grid" or sweep.n_trials >= len(grid):
        return grid
    return random.Random(sweep.seed).sample(grid, sweep.n_trials)


def run_sweep(cfg: StudyConfig, run_id: str | None = None, console: Console | None = None) -> Path:
    console = console or Console()
    run_id = run_id or "sweep-" + time.strftime("%Y%m%d-%H%M%S")
    run_dir = cfg.path(cfg.output_dir, run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    ds = load_or_build(cfg)
    tracker = Tracker(cfg)
    rows = []
    plan = trials(cfg.sweep)
    with tracker.run(run_id, tags={"stage": "sweep", "simulation": str(cfg.simulation)}):
        tracker.params({"method": cfg.sweep.method, "space": cfg.sweep.space, "trials": len(plan)})
        for i, params in enumerate(plan):
            console.print(f"[bold]trial {i + 1}/{len(plan)}[/] {params}")
            trial_cfg = with_overrides(cfg, {"lora": params})
            adapter, info = train(trial_cfg, ds, tracker, log=lambda m: console.print("  " + m))
            rows.append({"trial": i, **params, "val_accuracy": info["best_val_accuracy"],
                         "epochs_run": info["epochs_run"], "train_seconds": info["train_seconds"],
                         "adapter": adapter.name})
        best = max(rows, key=lambda r: r["val_accuracy"])
        tracker.metrics({"best_val_accuracy": best["val_accuracy"]})
    result = {"run_id": run_id, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "simulation": cfg.simulation,
              "method": cfg.sweep.method, "space": cfg.sweep.space, "trials": rows, "best": best,
              "best_lora": {k: best[k] for k in cfg.sweep.space}}
    (run_dir / "sweep.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    from ftstudy.report import write_sweep_report

    write_sweep_report(run_dir)
    console.print(f"best: {result['best_lora']} with validation accuracy {best['val_accuracy']:.1%}")
    return run_dir


def best_lora(sweep_dir: Path) -> dict[str, Any]:
    return json.loads((sweep_dir / "sweep.json").read_text(encoding="utf-8"))["best_lora"]
