"""Deterministic offline stand-in for the language model, so the whole study (training, sweeps, evaluation,
statistics, error analysis, serving) runs in seconds in tests and CI.

It imitates the behaviours the study is designed to expose:
  - without fine-tuning or context it cannot know the fictional facts: it abstains or invents a plausible value
  - with retrieved passages it copies the value from the right passage (occasional misreads), and abstains
    when the passage is missing
  - a "fine-tuned" mock adapter recalls trained facts with a probability set by the simulated training run
    (lower for new phrasings), returns the stale value for facts that changed after training, and confuses
    entities when recall fails
  - with both, a conflict between memory and context is resolved toward the context most of the time
Every number it produces is a SIMULATION of these behaviours, not a measurement of a real model.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

from ftstudy.data.dataset import Dataset
from ftstudy.models.base import estimate_tokens

ATTR_KEYWORDS = {
    "founded": ["found", "establish", "existence", "started", "set up", "year"],
    "hq": ["headquarter", "city", "based", "office"],
    "ceo": ["ceo", "runs", "leads", "chief executive", "in charge", "heads", "led by"],
    "product": ["product", "make", "known for", "sell"],
    "employees": ["employ", "work at", "headcount", "workforce", "staff", "team"],
}
FAKE = {"founded": lambda r: str(r.randint(1900, 2023)), "hq": lambda r: r.choice(["London", "Austin", "Berlin"]),
        "ceo": lambda r: r.choice(["John Smith", "Maria Garcia", "David Lee"]),
        "product": lambda r: r.choice(["a software platform", "cloud services", "smartphones"]),
        "employees": lambda r: str(r.choice(range(100, 50000, 100)))}
PASSAGE_RE = re.compile(r"^\[\d+\] (.+?): (.*)$", re.MULTILINE)


def _u(*parts: object) -> float:
    """Uniform [0, 1) draw keyed by the parts. A cryptographic hash keeps draws with a shared prefix
    independent (CRC32 is linear, which correlates them)."""
    digest = hashlib.blake2b("|".join(map(str, parts)).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2**64


class MockGenerator:
    def __init__(self, dataset: Dataset, adapter_dir: Path | None = None):
        self.vocab = dataset.vocab
        self.entities = sorted({d.title for d in dataset.docs}, key=len, reverse=True)
        self.adapter = json.loads((Path(adapter_dir) / "mock_adapter.json").read_text(encoding="utf-8")) \
            if adapter_dir else None
        self.trained = set(self.adapter["trained_questions"]) if self.adapter else set()
        self.name = "mock" + ("+lora" if self.adapter else "")

    def count_tokens(self, messages: list[dict[str, str]]) -> int:
        return estimate_tokens(messages)

    def generate(self, batch: list[list[dict[str, str]]]) -> list[str]:
        return [self._answer(m) for m in batch]

    # ------------------------------------------------------------------ parsing
    def _split(self, text: str) -> tuple[list[tuple[str, str]] | None, str]:
        if text.startswith("Context:") and "\n\nQuestion: " in text:
            ctx, q = text.split("\n\nQuestion: ", 1)
            return PASSAGE_RE.findall(ctx), q
        return None, text

    def _attribute(self, question: str) -> str | None:
        q = question.lower()
        for names in self.vocab.values():
            for v in names:
                q = q.replace(v.lower(), " ")
        for e in self.entities:
            q = q.replace(e.lower(), " ")
        scores = {a: sum(k in q for k in kws) for a, kws in ATTR_KEYWORDS.items()}
        best = max(scores, key=lambda a: scores[a])
        return best if scores[best] else None

    def _entity(self, question: str) -> str | None:
        return next((e for e in self.entities if e in question), None)

    def _bridge(self, question: str) -> tuple[str, str] | None:
        for attr in ("ceo", "product"):
            for v in self.vocab.get(attr, []):
                if v in question:
                    return attr, v
        return None

    # ------------------------------------------------------------------ knowledge sources
    def _memory(self, entity: str, attr: str, key: str, phrasing_seen: bool) -> str | None:
        facts = self.adapter["facts"] if self.adapter else {}
        value = facts.get(f"{entity}|{attr}")
        if value is None:
            return None
        p = self.adapter["p_seen"] if phrasing_seen else self.adapter["p_paraphrase"]
        if _u(key, "recall") < p:
            return value
        others = [v for v in self.vocab.get(attr, []) if v != value]  # recall failed: confuse with another entity
        return random.Random(key).choice(others) if others else None

    def _context(self, passages: list[tuple[str, str]], entity: str, attr: str, key: str) -> str | None:
        body = next((text for title, text in passages if title == entity), None)
        if body is None:
            return None
        for v in self.vocab.get(attr, []):
            shown = f"{int(v):,}" if attr == "employees" else v
            if re.search(rf"(?<![\w,]){re.escape(shown)}(?![\w,])", body):
                if _u(key, "misread") < 0.04:
                    return random.Random(key).choice(self.vocab[attr])
                return v
        return None

    def _resolve_bridge(self, bridge: tuple[str, str], passages: list[tuple[str, str]] | None, key: str) -> str | None:
        attr, value = bridge
        if passages:
            for title, text in passages:
                if value in text and title in self.entities:
                    return title
        if self.adapter:
            matches = [k.split("|")[0] for k, v in self.adapter["facts"].items()
                       if k.endswith(f"|{attr}") and v == value]
            if matches and _u(key, "bridge") < self.adapter["p_paraphrase"]:
                return matches[0]
        return None

    # ------------------------------------------------------------------ answer
    def _answer(self, messages: list[dict[str, str]]) -> str:
        passages, question = self._split(messages[-1]["content"])
        shots = (len(messages) - 2) // 2
        key = f"{question}|{self.adapter.get('seed') if self.adapter else 'base'}"
        rng = random.Random(key)
        attr = self._attribute(question)
        if attr is None:
            return "unknown"
        entity = self._entity(question)
        if entity is None and (bridge := self._bridge(question)):
            entity = self._resolve_bridge(bridge, passages, key)
        ctx = self._context(passages, entity, attr, key) if passages and entity else None
        mem = self._memory(entity, attr, key, question in self.trained) if self.adapter and entity else None

        if ctx and mem and ctx != mem:
            value = ctx if _u(key, "conflict") < 0.75 else mem  # knowledge conflict: usually trusts the context
        else:
            value = ctx or mem
        if value is None:
            abstain = 0.8 if passages is not None else 0.55
            if _u(key, "abstain") < abstain:
                return "unknown"
            value = FAKE[attr](rng)
        wrap = 0.0 if self.adapter else 0.05 if shots else 0.15 if passages is not None else 0.35
        return f"The answer is {value}." if _u(key, "format") < wrap else value
