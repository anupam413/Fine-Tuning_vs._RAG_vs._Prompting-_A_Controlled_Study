"""Prompts for every arm. The same system prompt and answer format are used everywhere; arms differ only in
what they add: worked examples (few-shot), retrieved passages (RAG), or nothing (zero-shot, fine-tuned)."""

from __future__ import annotations

import random

from ftstudy.data.dataset import Doc, QAItem

SYSTEM = ("You are a precise question-answering assistant. Reply with only the answer: a name, a place, a number "
          "or a short phrase, never a full sentence. If you do not know, reply: unknown.")
CONTEXT_RULE = " Answer from the context passages; if they do not contain the answer, reply: unknown."


def user_text(question: str, context: list[Doc] | None = None) -> str:
    if context is None:
        return question
    passages = "\n".join(f"[{i + 1}] {d.title}: {d.text}" for i, d in enumerate(context))
    return f"Context:\n{passages}\n\nQuestion: {question}"


def build_messages(question: str, context: list[Doc] | None = None,
                   shots: list[QAItem] | None = None) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": SYSTEM + (CONTEXT_RULE if context is not None else "")}]
    for s in shots or []:
        msgs += [{"role": "user", "content": s.question}, {"role": "assistant", "content": s.answer}]
    msgs.append({"role": "user", "content": user_text(question, context)})
    return msgs


def training_messages(item: QAItem) -> list[dict[str, str]]:
    """Fine-tuning format = the zero-shot format plus the answer, so the ft arm is tested on its own format."""
    return [*build_messages(item.question), {"role": "assistant", "content": item.answer}]


def pick_shots(train: list[QAItem], k: int, seed: int = 0) -> list[QAItem]:
    """k worked examples covering different attributes, chosen once and reused for every question."""
    if k <= 0:
        return []
    rng = random.Random(seed)
    pool = [it for it in train if it.qtype == "single"]
    rng.shuffle(pool)
    chosen, attrs = [], set()
    for it in pool:
        if it.attribute not in attrs or len(attrs) >= 5:
            chosen.append(it)
            attrs.add(it.attribute)
        if len(chosen) == k:
            break
    return chosen
