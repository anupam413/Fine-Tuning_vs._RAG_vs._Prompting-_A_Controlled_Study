from __future__ import annotations

from ftstudy.config import DataConfig
from ftstudy.data.dataset import Dataset, load_or_build
from ftstudy.data.synthetic import TEMPLATES, build


def test_build_is_deterministic():
    a, b = build(DataConfig(n_entities=30, seed=3)), build(DataConfig(n_entities=30, seed=3))
    assert a.model_dump() == b.model_dump()
    assert build(DataConfig(n_entities=30, seed=4)).model_dump() != a.model_dump()


def test_split_design_holds():
    ds = build(DataConfig(n_entities=50))
    train_q = {it.question for it in ds.split("train")}
    train_entities = {it.entity for it in ds.split("train")}
    test_templates = {t for ts in TEMPLATES.values() for t in ts[4:]}
    for split in ("test_seen", "test_updated", "test_unseen"):
        for it in ds.split(split):
            assert it.question not in train_q, "test phrasings must never appear in training"
            assert TEMPLATES[it.attribute][4:] and any(t.format(e=it.entity) == it.question for t in test_templates)
    assert not {it.entity for it in ds.split("test_unseen")} & train_entities
    assert {it.entity for it in ds.split("test_seen")} <= train_entities
    for it in ds.split("test_updated"):
        assert it.old_answer and it.old_answer != it.answer
        trained = [t.answer for t in ds.split("train") if t.entity == it.entity and t.attribute == it.attribute]
        assert trained and set(trained) == {it.old_answer}, "training data holds the pre-update value"


def test_knowledge_base_holds_current_values():
    ds = build(DataConfig(n_entities=40))
    docs = {d.id: d for d in ds.docs}
    for split in ("test_seen", "test_updated", "test_unseen", "test_compose"):
        for it in ds.split(split):
            shown = f"{int(it.answer):,}" if it.attribute == "employees" else it.answer
            assert shown in docs[it.doc_id].text, (split, it.question)
    for it in ds.split("test_updated"):
        old = docs[it.doc_id].text_old
        assert old and (f"{int(it.old_answer):,}" if it.attribute == "employees" else it.old_answer) in old


def test_cache_roundtrip(cfg):
    ds = load_or_build(cfg)
    again = load_or_build(cfg)
    assert isinstance(again, Dataset) and again.model_dump() == ds.model_dump()
