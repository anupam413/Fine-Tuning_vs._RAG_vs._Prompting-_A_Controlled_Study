"""Synthetic, contamination-free knowledge: fictional companies with five facts each.

No pretrained model can know these facts, so any correct answer must come from the method under test
(fine-tuning or retrieval), not from pretraining. The splits separate what each method can and cannot do:

  train         seen facts x training phrasings (+ "tell me about X" -> pre-update document). Fine-tuning data.
  val           seen facts, a held-out phrasing. Used for hyperparameter selection and early stopping only.
  test_seen     seen facts, three more held-out phrasings: knowledge injection + paraphrase generalization.
  test_updated  facts that changed after training; the knowledge base has the new value, the training data
                had the old one. Gold = new value; answering the old value is a "stale" error.
  test_unseen   companies that are only in the knowledge base, never in the training data.
  test_compose  two-hop questions ("the company led by X") over seen, unchanged facts.
"""

from __future__ import annotations

import random

from ftstudy.config import DataConfig
from ftstudy.data.dataset import Dataset, Doc, QAItem

ATTRIBUTES = ["founded", "hq", "ceo", "product", "employees"]
UPDATABLE = ["hq", "ceo", "product", "employees"]

# 7 phrasings per attribute: the first 3 are for training, the 4th for validation, the last 3 for testing.
TEMPLATES: dict[str, list[str]] = {
    "founded": ["When was {e} founded?", "In what year was {e} established?", "What is the founding year of {e}?",
                "{e} was founded in which year?",
                "Which year did {e} come into existence?", "Tell me the year {e} was started.",
                "How far back does {e} go: in what year was it set up?"],
    "hq": ["Where is {e} headquartered?", "In which city is {e} based?", "What city hosts the headquarters of {e}?",
           "{e} has its main office in which city?",
           "Name the city where {e} keeps its head office.", "Which city would you visit to see the head office "
           "of {e}?", "Where are the main offices of {e} located?"],
    "ceo": ["Who is the CEO of {e}?", "Who runs {e}?", "Who leads {e} as chief executive?",
            "{e} is led by which chief executive?",
            "Name the chief executive officer of {e}.", "Who is in charge of {e}?", "Which person heads {e}?"],
    "product": ["What is the main product of {e}?", "What does {e} make?", "Which product is {e} known for?",
                "{e} is best known for which product?",
                "Name the flagship product of {e}.", "What product does {e} sell most?",
                "What is the signature product of {e}?"],
    "employees": ["How many employees does {e} have?", "How many people work at {e}?",
                  "What is the headcount of {e}?",
                  "{e} employs how many people?",
                  "What is the size of the workforce at {e}?", "How many staff are on the payroll of {e}?",
                  "How large is the team at {e}, in employees?"],
}
COMPOSE = {
    "founded": "In what year was the company led by {ceo} founded?",
    "hq": "In which city is the company that makes the {product} headquartered?",
}
DOC_SENTENCES: dict[str, list[str]] = {
    "founded": ["{e} was founded in {v}.", "Established in {v}, {e} grew steadily."],
    "hq": ["The company is headquartered in {v}.", "{e} is based in {v}."],
    "ceo": ["{v} serves as chief executive officer of {e}.", "{e} is led by CEO {v}."],
    "product": ["Its best-known product is the {v}.", "{e} makes the {v}."],
    "employees": ["{e} employs {v} people.", "The company has {v} employees."],
}

SYLLABLES = ("va lo ri ten mar quo zel bri dun sha kor pel nim tav rho cy len dra fio gus hal ix jor ke lum mo nex "
             "or pra sil tor ul ven wex yar zo bel cai dor eth fen gal hes"
             ).split()
SUFFIXES = ["Dynamics", "Labs", "Systems", "Works", "Holdings", "Robotics", "Analytics", "Foundry", "Materials"]
CITY_ENDINGS = ["", " Harbor", " Falls", " Ridge", "port", "ford", " Bay", " Crossing", "ton"]
FIRST_NAMES = ["Mira", "Tomas", "Aiko", "Kwame", "Lena", "Ravi", "Sofia", "Omar", "Ingrid", "Diego", "Amara",
               "Chen", "Nadia", "Felix", "Zara", "Yusuf", "Elena", "Kofi", "Hana", "Mateo", "Priya", "Jonas"]
PRODUCT_KINDS = ["drone", "sensor", "battery", "compiler", "turbine", "headset", "router", "scanner", "thermostat",
                 "printer", "valve", "exoskeleton"]
SECTORS = ["logistics", "biotech", "energy", "robotics", "fintech", "agritech", "aerospace", "materials"]


def _word(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(SYLLABLES) for _ in range(n)).capitalize()


def _unique(rng: random.Random, make, taken: set[str]) -> str:
    for _ in range(1000):
        v = make()
        if v not in taken:
            taken.add(v)
            return v
    raise RuntimeError("name space exhausted; lower n_entities")


def _fmt(attr: str, v: str) -> str:
    return f"{int(v):,}" if attr == "employees" else v


def build(cfg: DataConfig) -> Dataset:
    rng = random.Random(cfg.seed)
    taken: set[str] = set()
    cities = [_unique(rng, lambda: _word(rng, 2) + rng.choice(CITY_ENDINGS), taken) for _ in range(30)]
    entities = [_unique(rng, lambda: f"{_word(rng, rng.choice([2, 3]))} {rng.choice(SUFFIXES)}", taken)
                for _ in range(cfg.n_entities)]

    def person() -> str:
        return _unique(rng, lambda: f"{rng.choice(FIRST_NAMES)} {_word(rng, rng.choice([2, 3]))}", taken)

    def product() -> str:
        return _unique(rng, lambda: f"{_word(rng, 2)} {rng.choice(PRODUCT_KINDS)}", taken)

    facts: dict[str, dict[str, str]] = {}
    for e in entities:
        facts[e] = {"founded": str(rng.randint(1950, 2019)), "hq": rng.choice(cities), "ceo": person(),
                    "product": product(), "employees": str(rng.choice(range(50, 20001, 50)))}

    n_unseen = round(cfg.n_entities * cfg.unseen_fraction)
    order = entities[:]
    rng.shuffle(order)
    unseen, seen = set(order[:n_unseen]), [e for e in entities if e not in set(order[:n_unseen])]

    # Facts that change after the model was trained (only for seen companies; founding years never change).
    candidates = [(e, a) for e in seen for a in UPDATABLE]
    rng.shuffle(candidates)
    updated: dict[tuple[str, str], str] = {}  # (entity, attr) -> old value
    for e, a in candidates[: round(len(seen) * len(ATTRIBUTES) * cfg.updated_fraction)]:
        old = facts[e][a]
        new = {"hq": lambda o: rng.choice([c for c in cities if c != o]), "ceo": lambda o: person(),
               "product": lambda o: product(),
               "employees": lambda o: str(int(o) + rng.choice([-1, 1]) * rng.choice(range(100, 3001, 50)))}[a](old)
        if a == "employees" and int(new) <= 0:
            new = str(int(old) + 500)
        facts[e][a], updated[(e, a)] = new, old

    def doc_text(e: str, values: dict[str, str]) -> str:
        r = random.Random(f"{cfg.seed}-{e}")  # same sentence choices for the old and the new version
        others = [o for o in entities if o != e]
        sents = [r.choice(DOC_SENTENCES[a]).format(e=e, v=_fmt(a, values[a])) for a in ATTRIBUTES]
        sents.insert(1, f"{e} works in the {r.choice(SECTORS)} sector.")
        sents.append(f"Analysts often compare {e} with {r.choice(others)}.")  # a distractor for retrieval
        return " ".join(sents)

    docs, doc_of = [], {}
    for i, e in enumerate(entities):
        old_values = {a: updated.get((e, a), facts[e][a]) for a in ATTRIBUTES}
        new_text, old_text = doc_text(e, facts[e]), doc_text(e, old_values)
        docs.append(Doc(id=f"doc{i:03d}", title=e, text=new_text, text_old=old_text if old_text != new_text else None))
        doc_of[e] = f"doc{i:03d}"

    splits: dict[str, list[QAItem]] = {k: [] for k in ("train", "val", "test_seen", "test_updated", "test_unseen",
                                                        "test_compose")}

    def add(split: str, q: str, ans: str, e: str, a: str, qtype: str = "single", old: str | None = None) -> None:
        splits[split].append(QAItem(id=f"{split}-{len(splits[split]):04d}", split=split, question=q, answer=ans,
                                    qtype=qtype, entity=e, attribute=a, old_answer=old, doc_id=doc_of[e]))

    for e in seen:
        for a in ATTRIBUTES:
            trained_value = updated.get((e, a), facts[e][a])
            for t in rng.sample(TEMPLATES[a][:3], k=min(cfg.train_templates_per_fact, 3)):
                add("train", t.format(e=e), trained_value, e, a)
            if (e, a) in updated:
                add("test_updated", rng.choice(TEMPLATES[a][4:]).format(e=e), facts[e][a], e, a, old=updated[(e, a)])
            else:
                add("val", TEMPLATES[a][3].format(e=e), facts[e][a], e, a)
                add("test_seen", rng.choice(TEMPLATES[a][4:]).format(e=e), facts[e][a], e, a)
        if cfg.include_doc_examples:
            d = docs[entities.index(e)]
            add("train", f"Tell me about {e}.", d.text_old or d.text, e, "doc", qtype="doc")
        unchanged = [a for a in COMPOSE if (e, a) not in updated and (e, "ceo" if a == "founded" else "product")
                     not in updated]
        if unchanged:
            a = rng.choice(unchanged)
            add("test_compose", COMPOSE[a].format(**facts[e]), facts[e][a], e, a, qtype="compose")
    for e in sorted(unseen):
        for a in ATTRIBUTES:
            add("test_unseen", rng.choice(TEMPLATES[a][4:]).format(e=e), facts[e][a], e, a)
    rng.shuffle(splits["train"])

    vocab = {a: sorted({facts[e][a] for e in entities} | {old for (_, aa), old in updated.items() if aa == a})
             for a in ATTRIBUTES}
    fact_rows = [{"entity": e, "attribute": a, "value": facts[e][a], "old_value": updated.get((e, a)),
                  "seen": e not in unseen} for e in entities for a in ATTRIBUTES]
    return Dataset(name="synthetic-companies", docs=docs, splits=splits, facts=fact_rows, vocab=vocab,
                   meta={"seed": cfg.seed, "entities": len(entities), "unseen_entities": len(unseen),
                         "updated_facts": len(updated)})
