"""Optional real-text control: a SQuAD v1.1 subset (pip install -e ".[squad]").

The knowledge base is the paragraphs of the validation subset; fine-tuning uses question/answer pairs from
the train split (different paragraphs), so here fine-tuning can only teach the answer format and domain,
not the facts. Useful as a sanity check on real text next to the synthetic study. Pretrained models may have
seen SQuAD (contamination), which is one reason the main study uses synthetic facts.
"""

from __future__ import annotations

import random

from ftstudy.config import DataConfig
from ftstudy.data.dataset import Dataset, Doc, QAItem


def build(cfg: DataConfig) -> Dataset:
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError('SQuAD needs the optional dependency: pip install -e ".[squad]"') from exc
    rng = random.Random(cfg.seed)
    val = load_dataset("squad", split="validation").shuffle(seed=cfg.seed).select(range(cfg.squad_n * 2))
    train = load_dataset("squad", split="train").shuffle(seed=cfg.seed).select(range(cfg.squad_n * 3))

    docs, doc_ids, items = [], {}, {"train": [], "val": [], "test_squad": []}
    for row in val:
        if row["context"] not in doc_ids:
            doc_ids[row["context"]] = f"doc{len(docs):04d}"
            docs.append(Doc(id=doc_ids[row["context"]], title=row["title"], text=row["context"]))
    rows = list(val)
    rng.shuffle(rows)
    for i, row in enumerate(rows):
        split = "val" if i < cfg.squad_n // 3 else "test_squad"
        items[split].append(QAItem(id=f"{split}-{len(items[split]):04d}", split=split, question=row["question"],
                                   answer=row["answers"]["text"][0], qtype="squad", doc_id=doc_ids[row["context"]]))
    for row in train:
        items["train"].append(QAItem(id=f"train-{len(items['train']):04d}", split="train", question=row["question"],
                                     answer=row["answers"]["text"][0], qtype="squad"))
    return Dataset(name="squad-subset", docs=docs, splits=items, meta={"seed": cfg.seed, "n": cfg.squad_n})
