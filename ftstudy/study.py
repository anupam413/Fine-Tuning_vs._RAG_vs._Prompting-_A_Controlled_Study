"""The controlled study: every arm, same base model, same questions, same decoding, then statistics, error
analysis, charts and a report.

Layout of a run (results/<run_id>/):
    summary.json            per-arm metrics by split, pairwise tests, error taxonomy, training info
    <arm>/records.jsonl     every question with prediction, scores, retrieved passages, tokens and latency
    *.png, report.md
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

from ftstudy.config import StudyConfig
from ftstudy.data.dataset import load_or_build
from ftstudy.error_analysis import taxonomy
from ftstudy.evaluate import run_arm, summarize
from ftstudy.models.base import make_generator
from ftstudy.retrieval import Retriever
from ftstudy.stats import pairwise
from ftstudy.tracking import Tracker
from ftstudy.train_lora import train


def save_records(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def load_records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def run_study(cfg: StudyConfig, arms: list[str] | None = None, run_id: str | None = None,
              console: Console | None = None, rebuild_data: bool = False, retrain: bool = False) -> Path:
    console = console or Console()
    run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
    run_dir = cfg.path(cfg.output_dir, run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    ds = load_or_build(cfg, rebuild=rebuild_data)
    console.print(f"dataset [bold]{ds.name}[/]: {ds.summary()}")
    if cfg.simulation:
        console.print("[yellow]Mock model: every number in this run is a simulation, not a measurement.[/]")
    retriever = Retriever(ds.docs, cfg.retrieval)
    chosen = [cfg.arm(a) for a in arms] if arms else list(cfg.arms)
    tracker = Tracker(cfg)
    records_by_arm: dict[str, list[dict[str, Any]]] = {}
    summaries: dict[str, Any] = {}
    train_info = None

    with tracker.run(f"study-{run_id}", tags={"stage": "study", "simulation": str(cfg.simulation)}):
        tracker.params({"model": cfg.model.model_dump(), "data": cfg.data.model_dump(),
                        "retrieval": cfg.retrieval.model_dump(), "arms": [a.name for a in chosen]})
        adapter = None
        if any(a.kind in ("ft", "ft_rag") for a in chosen):
            adapter, train_info = train(cfg, ds, tracker, force=retrain, log=console.print)
        generators: dict[Path | None, Any] = {}
        for arm in chosen:
            key = adapter if arm.kind in ("ft", "ft_rag") else None
            if key not in generators:
                generators[key] = make_generator(cfg, ds, key)
            total = sum(len(ds.split(s, cfg.eval_limit)) for s in cfg.eval_splits)
            with Progress(TextColumn(f"{arm.name:<12}"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(),
                          console=console, transient=True) as prog:
                task = prog.add_task(arm.name, total=total)
                records = run_arm(arm, cfg, ds, retriever, generators[key],
                                  progress=lambda n, t=task, p=prog: p.advance(t, n))
            save_records(run_dir / arm.name / "records.jsonl", records)
            summaries[arm.name] = summarize(records, cfg.bootstrap_samples)
            records_by_arm[arm.name] = records
            with tracker.run(f"arm-{arm.name}", nested=True, tags={"stage": "eval", "arm": arm.name}):
                tracker.params({"arm": arm.model_dump()})
                tracker.metrics({split: {k: v for k, v in m.items() if k != "ci95"}
                                 for split, m in summaries[arm.name].items()})
            line = "  ".join(f"{s} {m['accuracy']:.1%}" for s, m in summaries[arm.name].items())
            console.print(f"  [bold]{arm.name:<12}[/] {line}")

        all_records = [r for rs in records_by_arm.values() for r in rs]
        summary = {
            "run_id": run_id, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "simulation": cfg.simulation,
            "model": cfg.model.name if not cfg.simulation else "mock", "dataset": {"name": ds.name, **ds.summary(),
                                                                                    **ds.meta},
            "retrieval": cfg.retrieval.model_dump(), "lora": cfg.lora.model_dump(), "train": train_info,
            "arms": {a.name: {"kind": a.kind, "shots": a.shots, "retrieval": a.retrieval} for a in chosen},
            "splits": cfg.eval_splits, "results": summaries,
            "pairwise": {s: pairwise(records_by_arm, s, cfg.bootstrap_samples) for s in cfg.eval_splits},
            "errors": taxonomy(all_records, ds.vocab),
            "tracking_uri": getattr(tracker, "uri", None),
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (cfg.path(cfg.output_dir) / "LATEST").write_text(run_id, encoding="utf-8")
        from ftstudy.report import write_report

        write_report(run_dir)
        tracker.artifact(run_dir / "report.md")
        for png in run_dir.glob("*.png"):
            tracker.artifact(png)
    return run_dir
