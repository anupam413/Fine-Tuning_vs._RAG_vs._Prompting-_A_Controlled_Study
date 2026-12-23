"""Error taxonomy: why was an answer wrong?

  abstained       said "unknown" (safe failure)
  stale           gave the pre-update value of a fact that changed after training
  retrieval_miss  (RAG arms) the passage holding the answer was not retrieved
  confused        gave a real value from the knowledge base, but the wrong one (mixed up entities or attributes)
  hallucinated    gave a value that appears nowhere in the knowledge base
Correct answers that only pass the lenient metric are counted as `verbose` (format, not knowledge).
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from ftstudy.evaluate import normalize

CATEGORIES = ["abstained", "stale", "retrieval_miss", "confused", "hallucinated"]


def categorize(rec: dict[str, Any], vocab_norm: dict[str, set[str]]) -> str:
    if rec["correct"]:
        return "verbose" if not rec["em"] else "correct"
    if rec["abstained"]:
        return "abstained"
    if rec["stale"]:
        return "stale"
    if rec.get("gold_retrieved") is False:
        return "retrieval_miss"
    padded = f" {normalize(rec['prediction'])} "
    known = set().union(*vocab_norm.values()) if vocab_norm else set()
    if any(v and f" {v} " in padded for v in known):
        return "confused"
    return "hallucinated"


def taxonomy(records: list[dict[str, Any]], vocab: dict[str, list[str]]) -> dict[str, dict[str, Any]]:
    """Counts per arm and split, plus a few examples of each error type."""
    vocab_norm = {a: {normalize(v) for v in vs} for a, vs in vocab.items()}
    out: dict[str, dict[str, Any]] = {}
    for r in records:
        cat = categorize(r, vocab_norm)
        slot = out.setdefault(r["arm"], {}).setdefault(r["split"], {"counts": Counter(), "examples": {}})
        slot["counts"][cat] += 1
        if cat in CATEGORIES and len(slot["examples"].setdefault(cat, [])) < 3:
            slot["examples"][cat].append({"question": r["question"], "gold": r["gold"], "prediction": r["prediction"]})
    for arm in out.values():
        for split in arm.values():
            split["counts"] = dict(split["counts"])
    return out
