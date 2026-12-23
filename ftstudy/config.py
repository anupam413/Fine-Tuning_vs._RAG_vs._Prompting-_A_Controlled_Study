"""Study configuration (configs/*.yaml). Every arm shares the same base model, data, decoding and metrics, so
differences between arms come from the method alone."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class DataConfig(BaseModel):
    source: Literal["synthetic", "squad"] = "synthetic"
    n_entities: int = 80
    seed: int = 13
    unseen_fraction: float = 0.2  # entities that appear only in the knowledge base, never in fine-tuning data
    updated_fraction: float = 0.15  # seen facts that change after training (the KB has the new value)
    train_templates_per_fact: int = 3  # paraphrases per fact in the fine-tuning set
    include_doc_examples: bool = True  # also train on "tell me about X" -> document text
    squad_n: int = 300
    dir: str = "data/generated"


class ModelConfig(BaseModel):
    backend: Literal["hf", "mock"] = "hf"
    name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    device: str = "cpu"
    dtype: Literal["float32", "bfloat16", "float16"] = "float32"
    max_new_tokens: int = 24
    batch_size: int = 8


class RetrievalConfig(BaseModel):
    method: Literal["bm25", "dense", "hybrid"] = "hybrid"
    top_k: int = 3
    embedder: Literal["hashing", "sentence-transformers"] = "hashing"
    st_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    rrf_k: int = 60


class LoRAConfig(BaseModel):
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = Field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj",
                                                               "gate_proj", "up_proj", "down_proj"])
    lr: float = 2e-4
    epochs: int = 3
    batch_size: int = 8
    grad_accum: int = 1
    warmup_ratio: float = 0.06
    weight_decay: float = 0.0
    max_len: int = 160
    train_fraction: float = 1.0  # share of the training set used (data-size ablation)
    early_stopping_patience: int = 1
    val_subset: int = 120  # validation questions generated after each epoch
    seed: int = 7


class ArmConfig(BaseModel):
    name: str
    kind: Literal["zero_shot", "few_shot", "rag", "ft", "ft_rag"]
    shots: int = 0
    retrieval: dict[str, Any] = Field(default_factory=dict)  # overrides of the global retrieval settings


class TrackingConfig(BaseModel):
    enabled: bool = True
    uri: str = "sqlite:///mlflow.db"
    experiment: str = "finetune-vs-rag"


class SweepConfig(BaseModel):
    method: Literal["grid", "random"] = "grid"
    n_trials: int = 8  # random search only
    space: dict[str, list[Any]] = Field(default_factory=lambda: {"lr": [1e-4, 3e-4], "r": [8, 16]})
    seed: int = 0


class Ablation(BaseModel):
    name: str
    arm: str  # which arm to re-run
    overrides: dict[str, Any] = Field(default_factory=dict)


class DriftConfig(BaseModel):
    reference_size: int = 200
    window: int = 100
    psi_threshold: float = 0.2
    ks_alpha: float = 0.01


class ServeConfig(BaseModel):
    arm: str = "ft_rag"
    host: str = "127.0.0.1"
    port: int = 8100
    drift: DriftConfig = Field(default_factory=DriftConfig)


class StudyConfig(BaseModel):
    project_root: str = "."
    output_dir: str = "results"
    adapters_dir: str = "adapters"
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    lora: LoRAConfig = Field(default_factory=LoRAConfig)
    arms: list[ArmConfig] = Field(default_factory=list)
    eval_splits: list[str] = Field(default_factory=lambda: ["test_seen", "test_updated", "test_unseen",
                                                            "test_compose"])
    eval_limit: int | None = None  # cap questions per split (quick runs)
    bootstrap_samples: int = 2000
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    sweep: SweepConfig = Field(default_factory=SweepConfig)
    ablations: list[Ablation] = Field(default_factory=list)
    serve: ServeConfig = Field(default_factory=ServeConfig)

    def path(self, *parts: str) -> Path:
        p = Path(*parts)
        return p if p.is_absolute() else Path(self.project_root).joinpath(*parts)

    def arm(self, name: str) -> ArmConfig:
        for a in self.arms:
            if a.name == name:
                return a
        raise KeyError(f"unknown arm '{name}'; configured: {[a.name for a in self.arms]}")

    @property
    def simulation(self) -> bool:
        return self.model.backend == "mock"


def deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> StudyConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if overrides:
        raw = deep_merge(raw, overrides)
    cfg = StudyConfig.model_validate(raw)
    if cfg.project_root == ".":
        cfg.project_root = str(path.resolve().parent.parent)
    return cfg


def with_overrides(cfg: StudyConfig, overrides: dict[str, Any]) -> StudyConfig:
    return StudyConfig.model_validate(deep_merge(cfg.model_dump(), overrides))
