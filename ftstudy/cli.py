"""ftstudy command line: data, train, study, sweep, ablate, report, serve, drift."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from ftstudy.config import StudyConfig, load_config, with_overrides

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="Fine-tuning vs RAG vs prompting: a controlled study.")
console = Console()
ConfigOpt = typer.Option("configs/study.yaml", "--config", "-c", help="study config")


def _cfg(config: str, lora_from: Path | None = None) -> StudyConfig:
    cfg = load_config(config)
    if lora_from is not None:
        from ftstudy.sweep import best_lora

        sweep_dir = lora_from if lora_from.is_absolute() or lora_from.exists() \
            else cfg.path(cfg.output_dir, str(lora_from))
        cfg = with_overrides(cfg, {"lora": best_lora(sweep_dir)})
        console.print(f"LoRA settings from sweep {sweep_dir.name}: {best_lora(sweep_dir)}")
    return cfg


@app.command()
def data(config: str = ConfigOpt, rebuild: bool = False, show: int = 3) -> None:
    """Generate (or load) the dataset and print its splits with examples."""
    from ftstudy.data.dataset import load_or_build

    ds = load_or_build(_cfg(config), rebuild=rebuild)
    t = Table(title=f"{ds.name} {ds.meta}")
    t.add_column("split")
    t.add_column("items", justify="right")
    t.add_column("example")
    for name, items in ds.splits.items():
        t.add_row(name, str(len(items)), "\n".join(f"{it.question} -> {it.answer[:60]}" for it in items[:show]))
    console.print(t)


@app.command("train")
def train_cmd(config: str = ConfigOpt, force: bool = False, lora_from: Path | None = None) -> None:
    """Fine-tune a LoRA adapter on the training split (cached; --force retrains)."""
    from ftstudy.data.dataset import load_or_build
    from ftstudy.tracking import Tracker
    from ftstudy.train_lora import train

    cfg = _cfg(config, lora_from)
    tracker = Tracker(cfg)
    with tracker.run("train", tags={"stage": "train"}):
        out, info = train(cfg, load_or_build(cfg), tracker, force=force, log=console.print)
    console.print(f"adapter: {out}\nbest validation accuracy: {info['best_val_accuracy']:.1%}")


@app.command()
def study(config: str = ConfigOpt, arm: list[str] = typer.Option(None, "--arm", "-a", help="only these arms"),
          lora_from: Path | None = typer.Option(None, help="sweep run whose best LoRA settings to use"),
          run_id: str | None = None, retrain: bool = False, limit: int | None = None) -> None:
    """Run every arm on the evaluation splits; writes results/<run_id>/report.md."""
    from ftstudy.study import run_study

    cfg = _cfg(config, lora_from)
    if limit:
        cfg.eval_limit = limit
    run_dir = run_study(cfg, arms=arm or None, run_id=run_id, console=console, retrain=retrain)
    console.print(f"\nReport: {run_dir / 'report.md'}")


@app.command()
def sweep(config: str = ConfigOpt, run_id: str | None = None) -> None:
    """LoRA hyperparameter sweep scored on the validation split."""
    from ftstudy.sweep import run_sweep

    run_dir = run_sweep(_cfg(config), run_id=run_id, console=console)
    console.print(f"\nReport: {run_dir / 'report.md'}")


@app.command()
def ablate(config: str = ConfigOpt, name: list[str] = typer.Option(None, "--name", "-n"),
           lora_from: Path | None = typer.Option(None, help="sweep run whose best LoRA settings to start from"),
           run_id: str | None = None) -> None:
    """One-factor-at-a-time ablations listed under `ablations:` in the config."""
    from ftstudy.ablations import run_ablations

    run_dir = run_ablations(_cfg(config, lora_from), run_id=run_id, only=name or None, console=console)
    console.print(f"\nReport: {run_dir / 'report.md'}")


@app.command()
def report(run_dir: Path) -> None:
    """Re-render the report of a study, sweep or ablation run."""
    from ftstudy import report as rep

    if (run_dir / "summary.json").exists():
        out = rep.write_report(run_dir)
    elif (run_dir / "sweep.json").exists():
        out = rep.write_sweep_report(run_dir)
    elif (run_dir / "ablations.json").exists():
        out = rep.write_ablation_report(run_dir)
    else:
        raise typer.BadParameter(f"no summary.json, sweep.json or ablations.json in {run_dir}")
    console.print(f"Report: {out}")


@app.command()
def serve(config: str = ConfigOpt, arm: str | None = None, host: str | None = None, port: int | None = None,
          lora_from: Path | None = typer.Option(None, help="sweep run whose best LoRA settings to use")) -> None:
    """Serve one arm with drift monitoring (POST /v1/answer, GET /v1/drift, GET /metrics)."""
    import uvicorn

    from ftstudy.serve.app import create_app

    cfg = _cfg(config, lora_from)
    if arm:
        cfg.serve.arm = arm
    uvicorn.run(create_app(cfg), host=host or cfg.serve.host, port=port or cfg.serve.port)


@app.command()
def drift(config: str = ConfigOpt, url: str | None = typer.Option(None, help="running server; default in-process"),
          n_in: int = 200, n_shift: int = 200, step: int = 25, run_id: str | None = None,
          lora_from: Path | None = typer.Option(None, help="sweep run whose best LoRA settings to use")) -> None:
    """Simulate normal then shifted traffic and measure drift detection."""
    from ftstudy.serve.simulate import run_drift_simulation

    run_dir = run_drift_simulation(_cfg(config, lora_from), run_id=run_id, url=url, n_in=n_in, n_shift=n_shift,
                                   step=step)
    res = json.loads((run_dir / "drift.json").read_text(encoding="utf-8"))
    console.print(f"false alerts before shift: {res['false_alerts_before_shift']}; "
                  f"detected {res['detection_delay']} requests after the shift" if res["detected_at"]
                  else "shift not detected")
    console.print(f"Report: {run_dir / 'report.md'}")


if __name__ == "__main__":
    app()
