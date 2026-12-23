"""Opt-in smoke test of the real training path: LoRA on a tiny random Qwen2 model (a few MB), one epoch on a
sliver of the data, then generation with the adapter. It checks the code path, not quality.

    pip install -e ".[train]"
    FTSTUDY_HF_SMOKE=1 pytest tests/test_hf_smoke.py
"""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.skipif(not os.environ.get("FTSTUDY_HF_SMOKE"),
                                reason="set FTSTUDY_HF_SMOKE=1 to run (downloads a tiny model)")
TINY = os.environ.get("FTSTUDY_TINY_MODEL", "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5")


def test_lora_training_and_generation(cfg):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from ftstudy.data.dataset import load_or_build
    from ftstudy.evaluate import run_arm
    from ftstudy.models.base import make_generator
    from ftstudy.retrieval import Retriever
    from ftstudy.train_lora import train

    cfg.model.backend, cfg.model.name = "hf", TINY
    cfg.model.max_new_tokens, cfg.model.batch_size = 4, 4
    cfg.lora = cfg.lora.model_copy(update={"epochs": 1, "val_subset": 8, "train_fraction": 0.03, "batch_size": 4,
                                           "max_len": 96})
    ds = load_or_build(cfg)
    out, info = train(cfg, ds, log=print)
    assert (out / "adapter_config.json").exists() and (out / "train_info.json").exists()
    assert info["epochs_run"] == 1 and info["trainable_params"] > 0 and info["simulation"] is False
    assert info["history"][0]["train_loss"] > 0

    cfg.eval_limit, cfg.eval_splits = 4, ["test_seen"]
    gen = make_generator(cfg, ds, out)
    for arm in ("ft", "ft_rag"):
        records = run_arm(cfg.arm(arm), cfg, ds, Retriever(ds.docs, cfg.retrieval), gen)
        assert len(records) == 4 and all(isinstance(r["prediction"], str) for r in records)
        assert all(r["prompt_tokens"] > 0 for r in records)
