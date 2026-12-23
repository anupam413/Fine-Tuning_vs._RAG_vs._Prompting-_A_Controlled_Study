"""Dataset types and storage. A dataset is a knowledge base (documents, current version), question splits and,
for the synthetic data, the fact table that generated them."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from ftstudy.config import StudyConfig


class QAItem(BaseModel):
    id: str
    split: str
    question: str
    answer: str
    qtype: str = "single"  # single | compose | doc (training-only "tell me about X") | squad
    entity: str = ""
    attribute: str = ""
    old_answer: str | None = None  # for updated facts: the value the fine-tuning data contained
    doc_id: str = ""  # document that holds the answer


class Doc(BaseModel):
    id: str
    title: str
    text: str  # current version (what RAG retrieves)
    text_old: str | None = None  # version before the update (what fine-tuning saw), if different


class Dataset(BaseModel):
    name: str
    docs: list[Doc]
    splits: dict[str, list[QAItem]]
    facts: list[dict[str, Any]] = Field(default_factory=list)  # entity, attribute, value, old_value, seen
    vocab: dict[str, list[str]] = Field(default_factory=dict)  # attribute -> every value used (mock model, errors)
    meta: dict[str, Any] = Field(default_factory=dict)

    def split(self, name: str, limit: int | None = None) -> list[QAItem]:
        items = self.splits.get(name, [])
        return items[:limit] if limit else items

    def save(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "dataset.json").write_text(self.model_dump_json(indent=1), encoding="utf-8")
        for name, items in self.splits.items():  # one JSONL per split, for inspection
            with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
                for it in items:
                    f.write(it.model_dump_json() + "\n")
        return out_dir / "dataset.json"

    @classmethod
    def load(cls, path: Path) -> Dataset:
        return cls.model_validate(json.loads(path.read_text(encoding="utf-8")))

    def summary(self) -> dict[str, int]:
        return {"docs": len(self.docs), **{k: len(v) for k, v in self.splits.items()}}


def load_or_build(cfg: StudyConfig, rebuild: bool = False) -> Dataset:
    """Synthetic data is cached per (seed, size, fractions) so every arm and every run sees identical data."""
    d = cfg.data
    key = (f"{d.source}-s{d.seed}-n{d.n_entities}-u{d.unseen_fraction}-up{d.updated_fraction}"
           f"-t{d.train_templates_per_fact}-doc{int(d.include_doc_examples)}") if d.source == "synthetic" \
        else f"squad-n{d.squad_n}-s{d.seed}"
    path = cfg.path(d.dir, key, "dataset.json")
    if path.exists() and not rebuild:
        return Dataset.load(path)
    if d.source == "synthetic":
        from ftstudy.data.synthetic import build
    else:
        from ftstudy.data.squad import build
    ds = build(d)
    ds.save(path.parent)
    return ds
