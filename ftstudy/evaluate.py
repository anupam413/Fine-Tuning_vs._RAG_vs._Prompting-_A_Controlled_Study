"""Run one arm over the evaluation splits and score every answer.

Scoring
  accuracy  the normalized gold answer appears in the normalized prediction, and the prediction is short
            (at most 12 words longer than the gold). Primary metric: robust to "The answer is X." wrappers.
  em        exact match after normalization (lowercase, no punctuation or articles, "4,200" == "4200")
  f1        token-level F1, as in SQuAD
"""

from __future__ import annotations

import re
import string
import time
from collections.abc import Callable
from typing import Any

from ftstudy.config import ArmConfig, StudyConfig
from ftstudy.data.dataset import Dataset, QAItem
from ftstudy.models.base import Generator
from ftstudy.prompts import build_messages, pick_shots
from ftstudy.retrieval import Retriever
from ftstudy.stats import bootstrap_ci

ABSTAIN_RE = re.compile(r"\b(unknown|i don'?t know|i do not know|not sure|cannot answer|no information)\b", re.I)
MAX_EXTRA_WORDS = 12


def normalize(s: str) -> str:
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", (s or "").lower())
    s = "".join(ch if ch not in string.punctuation else " " for ch in s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> bool:
    return normalize(pred) == normalize(gold)


def contains_match(pred: str, gold: str) -> bool:
    p, g = normalize(pred), normalize(gold)
    return bool(g) and re.search(rf"(?<!\S){re.escape(g)}(?!\S)", p) is not None \
        and len(p.split()) <= len(g.split()) + MAX_EXTRA_WORDS


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    common = sum(min(p.count(t), g.count(t)) for t in set(p))
    if not common:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def abstained(pred: str) -> bool:
    return bool(ABSTAIN_RE.search(pred or ""))


def score(item: QAItem, pred: str) -> dict[str, Any]:
    return {"correct": contains_match(pred, item.answer), "em": exact_match(pred, item.answer),
            "f1": round(token_f1(pred, item.answer), 4), "abstained": abstained(pred),
            "stale": bool(item.old_answer) and contains_match(pred, item.old_answer)}


def run_arm(arm: ArmConfig, cfg: StudyConfig, ds: Dataset, retriever: Retriever, gen: Generator,
            splits: list[str] | None = None, progress: Callable[[int], None] | None = None) -> list[dict[str, Any]]:
    rcfg = cfg.retrieval.model_copy(update=arm.retrieval)
    shots = pick_shots(ds.split("train"), arm.shots, seed=cfg.data.seed) if arm.kind == "few_shot" else []
    use_ctx = arm.kind in ("rag", "ft_rag")
    records: list[dict[str, Any]] = []
    for split in splits or cfg.eval_splits:
        items = ds.split(split, cfg.eval_limit)
        for start in range(0, len(items), cfg.model.batch_size):
            chunk = items[start: start + cfg.model.batch_size]
            hits = [retriever.search(it.question, rcfg.top_k, rcfg.method) if use_ctx else [] for it in chunk]
            batch = [build_messages(it.question, [h.doc for h in hs] if use_ctx else None, shots)
                     for it, hs in zip(chunk, hits, strict=True)]
            t0 = time.perf_counter()
            preds = gen.generate(batch)
            per_item = (time.perf_counter() - t0) / len(chunk)
            for it, hs, msgs, pred in zip(chunk, hits, batch, preds, strict=True):
                retrieved = [h.doc.id for h in hs]
                records.append({
                    "arm": arm.name, "kind": arm.kind, "split": split, "id": it.id, "qtype": it.qtype,
                    "entity": it.entity, "attribute": it.attribute, "question": it.question, "gold": it.answer,
                    "old_answer": it.old_answer, "prediction": pred, **score(it, pred),
                    "retrieved": retrieved, "gold_retrieved": (it.doc_id in retrieved) if use_ctx else None,
                    "prompt_tokens": gen.count_tokens(msgs), "latency_s": round(per_item, 4),
                })
            if progress:
                progress(len(chunk))
    return records


def _mean(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def summarize(records: list[dict[str, Any]], n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Per split: accuracy with a 95% bootstrap CI, EM, F1, abstention, stale answers, retrieval recall, cost."""
    out: dict[str, Any] = {}
    for split in dict.fromkeys(r["split"] for r in records):
        rs = [r for r in records if r["split"] == split]
        acc, lo, hi = bootstrap_ci([float(r["correct"]) for r in rs], n_boot, seed)
        ret = [float(r["gold_retrieved"]) for r in rs if r["gold_retrieved"] is not None]
        out[split] = {"n": len(rs), "accuracy": acc, "ci95": [lo, hi], "em": _mean([float(r["em"]) for r in rs]),
                      "f1": _mean([r["f1"] for r in rs]), "abstain_rate": _mean([float(r["abstained"]) for r in rs]),
                      "stale_rate": _mean([float(r["stale"]) for r in rs if r["old_answer"]]),
                      "retrieval_recall": _mean(ret), "prompt_tokens": _mean([r["prompt_tokens"] for r in rs]),
                      "latency_s": _mean([r["latency_s"] for r in rs])}
    return out
