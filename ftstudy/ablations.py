"""One-factor-at-a-time ablations: re-run one arm with a single setting changed (retrieval depth or method,
number of shots, LoRA rank, training-data size, document examples...).

Each ablation names an arm and config overrides; the special key `arm` overrides the arm itself, e.g.
    - {name: few_shot_k8, arm: few_shot, overrides: {arm: {shots: 8}}}
    - {name: rag_top1,    arm: rag,      overrides: {retrieval: {top_k: 1}}}
    - {name: lora_r4,     arm: ft,       overrides: {lora: {r: 4}}}

At most one model is loaded at a time, and none while a LoRA ablation trains: on the first Nautilus run (2026-12-22,
an A10 with 22 GB) the base model the retrieval and few-shot ablations had loaded, plus training the 1.5B model,
did not fit. Reloading a model from the local cache takes seconds; ablations that share a model run back to back.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from rich.console import Console

from ftstudy.config import StudyConfig, with_overrides
from ftstudy.data.dataset import load_or_build
from ftstudy.evaluate import run_arm, summarize
from ftstudy.models.base import free_gpu_memory, make_generator
from ftstudy.retrieval import Retriever
from ftstudy.tracking import Tracker
from ftstudy.train_lora import train


def run_ablations(cfg: StudyConfig, run_id: str | None = None, only: list[str] | None = None,
                  console: Console | None = None) -> Path:
    console = console or Console()
    run_id = run_id or "ablations-" + time.strftime("%Y%m%d-%H%M%S")
    run_dir = cfg.path(cfg.output_dir, run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    tracker = Tracker(cfg)
    gen: Any = None  # the one loaded model, and what it is
    gkey: tuple[str, str | None] | None = None
    rows = []
    plan = [a for a in cfg.ablations if not only or a.name in only]
    with tracker.run(run_id, tags={"stage": "ablations", "simulation": str(cfg.simulation)}):
        for ab in plan:
            overrides = dict(ab.overrides)
            arm_over = overrides.pop("arm", {})
            acfg = with_overrides(cfg, overrides)
            arm = acfg.arm(ab.arm).model_copy(update=arm_over)
            ds = load_or_build(acfg)
            adapter = None
            if arm.kind in ("ft", "ft_rag"):
                if gen is not None:  # training needs the memory the loaded model holds
                    gen = gkey = None
                    free_gpu_memory()
                adapter = train(acfg, ds, tracker, log=lambda m: console.print("  " + m))[0]
            key = (acfg.model.name, str(adapter) if adapter else None)
            if key != gkey:
                if gen is not None:
                    gen = None
                    free_gpu_memory()
                gen, gkey = make_generator(acfg, ds, adapter), key
            records = run_arm(arm, acfg, ds, Retriever(ds.docs, acfg.retrieval), gen)
            res = summarize(records, cfg.bootstrap_samples)
            rows.append({"name": ab.name, "arm": ab.arm, "overrides": ab.overrides,
                         "results": {s: {k: m[k] for k in ("n", "accuracy", "ci95", "em", "retrieval_recall",
                                                           "prompt_tokens")} for s, m in res.items()}})
            with tracker.run(f"ablation-{ab.name}", nested=True, tags={"stage": "ablation"}):
                tracker.params({"arm": ab.arm, "overrides": ab.overrides})
                tracker.metrics({s: {"accuracy": m["accuracy"]} for s, m in res.items()})
            console.print(f"  [bold]{ab.name:<18}[/] " + "  ".join(f"{s} {m['accuracy']:.1%}" for s, m in res.items()))
    out = {"run_id": run_id, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "simulation": cfg.simulation,
           "splits": cfg.eval_splits, "ablations": rows}
    (run_dir / "ablations.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    from ftstudy.report import write_ablation_report

    write_ablation_report(run_dir)
    return run_dir
