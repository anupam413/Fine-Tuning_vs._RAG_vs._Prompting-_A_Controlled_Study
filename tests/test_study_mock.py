"""The whole study with the mock model: the pipeline runs and the simulated behaviours show up where the
design says they should (this checks the harness, not any real model)."""

from __future__ import annotations

import gc
import json
import weakref

from ftstudy.ablations import run_ablations
from ftstudy.config import Ablation
from ftstudy.study import load_records, run_study
from ftstudy.sweep import best_lora, run_sweep, trials
from ftstudy.train_lora import adapter_path, train


def test_study_end_to_end(cfg):
    run_dir = run_study(cfg, run_id="t")
    s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert s["simulation"] is True and set(s["results"]) == {"zero_shot", "few_shot", "rag", "ft", "ft_rag"}
    r = s["results"]
    assert r["zero_shot"]["test_seen"]["accuracy"] < 0.1  # fictional facts: nothing to recall
    assert r["ft"]["test_seen"]["accuracy"] > 0.5  # fine-tuning stored the facts
    assert r["rag"]["test_unseen"]["accuracy"] > 0.5 and r["ft"]["test_unseen"]["accuracy"] < 0.1
    assert r["rag"]["test_updated"]["accuracy"] > r["ft"]["test_updated"]["accuracy"]
    assert r["ft"]["test_updated"]["stale_rate"] > 0.3  # fine-tuned weights hold the old value
    assert r["rag"]["test_seen"]["retrieval_recall"] > 0.8 and r["ft"]["test_seen"]["retrieval_recall"] is None
    pairs = {p["pair"]: p for p in s["pairwise"]["test_unseen"]}
    assert pairs["rag vs ft"]["significant"] and pairs["rag vs ft"]["diff"] > 0
    assert s["errors"]["ft"]["test_updated"]["counts"].get("stale", 0) > 0
    records = load_records(run_dir / "ft_rag" / "records.jsonl")
    assert records and {"prediction", "correct", "retrieved", "prompt_tokens"} <= set(records[0])
    report = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "SIMULATION" in report and "McNemar" in report
    for png in ("accuracy_by_arm.png", "error_taxonomy.png", "accuracy_vs_cost.png"):
        assert (run_dir / png).stat().st_size > 5000


def test_adapter_is_cached_and_hyperparameters_matter(cfg, tmp_path):
    from ftstudy.data.dataset import load_or_build

    ds = load_or_build(cfg)
    out, info = train(cfg, ds, log=lambda m: None)
    assert out == adapter_path(cfg) and (out / "mock_adapter.json").exists()
    assert train(cfg, ds, log=lambda m: None)[1] == info  # cached
    bad = cfg.model_copy(update={"lora": cfg.lora.model_copy(update={"lr": 1e-6})})
    assert adapter_path(bad) != out
    assert train(bad, ds, log=lambda m: None)[1]["best_val_accuracy"] < info["best_val_accuracy"]


def test_sweep_selects_on_validation(cfg):
    cfg.sweep.space = {"lr": [1e-5, 3e-4], "r": [4, 16]}
    assert len(trials(cfg.sweep)) == 4
    run_dir = run_sweep(cfg, run_id="sw")
    s = json.loads((run_dir / "sweep.json").read_text(encoding="utf-8"))
    assert s["best"]["val_accuracy"] == max(t["val_accuracy"] for t in s["trials"])
    assert best_lora(run_dir)["lr"] == 3e-4
    assert (run_dir / "sweep.png").exists() and "Best:" in (run_dir / "report.md").read_text(encoding="utf-8")


def test_random_search_samples_the_grid(cfg):
    cfg.sweep.method, cfg.sweep.n_trials = "random", 3
    cfg.sweep.space = {"lr": [1e-4, 3e-4, 1e-3], "r": [4, 8, 16]}
    plan = trials(cfg.sweep)
    assert len(plan) == 3 and len({tuple(sorted(p.items())) for p in plan}) == 3


def test_ablations(cfg):
    cfg.ablations = [Ablation(name="rag_top1", arm="rag", overrides={"retrieval": {"top_k": 1}}),
                     Ablation(name="few_k8", arm="few_shot", overrides={"arm": {"shots": 8}}),
                     Ablation(name="ft_half", arm="ft", overrides={"lora": {"train_fraction": 0.5}})]
    cfg.eval_splits = ["test_seen", "test_unseen"]
    run_dir = run_ablations(cfg, run_id="ab")
    a = json.loads((run_dir / "ablations.json").read_text(encoding="utf-8"))
    by = {r["name"]: r for r in a["ablations"]}
    assert set(by) == {"rag_top1", "few_k8", "ft_half"}
    assert by["rag_top1"]["results"]["test_seen"]["prompt_tokens"] < 250  # one passage instead of three
    assert (run_dir / "ablations.png").exists()


def test_ablations_load_one_model_at_a_time_and_none_while_training(cfg, monkeypatch):
    """A loaded 1.5B model plus a LoRA run of it did not fit a 22 GB A10 (first Nautilus run, 2026-12-22)."""
    import ftstudy.ablations as ab

    real_make, real_train = ab.make_generator, ab.train
    live: list[weakref.ref] = []
    loads: list[str | None] = []

    def loaded() -> int:
        gc.collect()
        return sum(r() is not None for r in live)

    def make(acfg, ds, adapter=None):
        assert loaded() == 0, "a model loaded while another one is still held"
        gen = real_make(acfg, ds, adapter)
        live.append(weakref.ref(gen))
        loads.append(adapter.name if adapter else None)
        return gen

    def train_(*args, **kwargs):
        assert loaded() == 0, "a LoRA run started with a model still held"
        return real_train(*args, **kwargs)

    monkeypatch.setattr(ab, "make_generator", make)
    monkeypatch.setattr(ab, "train", train_)
    cfg.ablations = [Ablation(name="rag_top1", arm="rag", overrides={"retrieval": {"top_k": 1}}),
                     Ablation(name="few_k8", arm="few_shot", overrides={"arm": {"shots": 8}}),
                     Ablation(name="ft_r4", arm="ft", overrides={"lora": {"r": 4}}),
                     Ablation(name="ft_half", arm="ft", overrides={"lora": {"train_fraction": 0.5}})]
    cfg.eval_splits = ["test_seen"]
    run_ablations(cfg, run_id="ab-memory")
    assert loads[0] is None and len(loads) == 3  # the base model once for both prompt ablations, then each adapter
    assert len(set(loads[1:])) == 2
