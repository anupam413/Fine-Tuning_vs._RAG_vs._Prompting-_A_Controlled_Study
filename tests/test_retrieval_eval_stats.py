from __future__ import annotations

import numpy as np
import pytest

from ftstudy.config import DataConfig, RetrievalConfig
from ftstudy.data.synthetic import build
from ftstudy.evaluate import abstained, contains_match, exact_match, normalize, token_f1
from ftstudy.retrieval import HashingEmbedder, Retriever
from ftstudy.stats import bootstrap_ci, holm, mcnemar, paired_diff_ci


@pytest.mark.parametrize("method", ["bm25", "dense", "hybrid"])
def test_retrieval_finds_the_company_document(method):
    ds = build(DataConfig(n_entities=40))
    r = Retriever(ds.docs, RetrievalConfig(method=method, top_k=3))
    items = ds.split("test_unseen") + ds.split("test_seen")[:40]
    recall = np.mean([it.doc_id in [h.doc.id for h in r.search(it.question)] for it in items])
    assert recall >= (0.9 if method != "dense" else 0.6), recall


def test_hashing_embeddings_are_unit_length():
    v = HashingEmbedder().embed(["Valtrix Dynamics makes drones.", ""])
    assert np.isclose(np.linalg.norm(v[0]), 1.0) and np.linalg.norm(v[1]) == 0


def test_answer_scoring():
    assert normalize("The answer is 4,200.") == "answer is 4200"
    assert exact_match("4,200", "4200") and not exact_match("about 4200", "4200")
    assert contains_match("The answer is Port Elara.", "Port Elara")
    assert not contains_match("Port Elarastone", "Port Elara")
    assert not contains_match("Port Elara " + "and many other cities " * 5, "Port Elara")  # too long
    assert token_f1("Mira Okafor", "Mira Okafor") == 1.0 and 0 < token_f1("Mira", "Mira Okafor") < 1
    assert abstained("Unknown.") and abstained("I don't know") and not abstained("1987")


def test_mcnemar_and_holm():
    a = [True] * 10 + [False] * 10
    b = [False] * 10 + [False] * 10  # a right and b wrong on 10 items, never the reverse
    res = mcnemar(a, b)
    assert res["b10"] == 10 and res["b01"] == 0 and res["p"] == pytest.approx(2 / 2**10)
    assert mcnemar(a, a)["p"] == 1.0
    adj = holm({"x": 0.01, "y": 0.04, "z": 0.03})
    assert adj["x"] == pytest.approx(0.03) and adj["z"] == pytest.approx(0.06) and adj["y"] == pytest.approx(0.06)


def test_bootstrap_intervals():
    vals = [1.0] * 70 + [0.0] * 30
    mean, lo, hi = bootstrap_ci(vals, 1000)
    assert mean == 0.7 and lo < 0.7 < hi and hi - lo < 0.25
    d, dlo, _ = paired_diff_ci([1.0] * 50, [0.0] * 25 + [1.0] * 25, 1000)
    assert d == 0.5 and dlo > 0


def test_prompt_tokens_count_the_rendered_prompt_not_the_dict_transformers_5_returns():
    """transformers 5's apply_chat_template(tokenize=True) returns a dict: len() of it made every prompt 2 tokens."""
    from ftstudy.models.hf import count_prompt_tokens

    class Tok:  # answers like a transformers 5 tokenizer, one token per word
        def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=True, **kwargs):
            text = " ".join(m["content"] for m in messages) + (" <assistant>" if add_generation_prompt else "")
            return self(text) if tokenize else text

        def __call__(self, text, add_special_tokens=True):
            return {"input_ids": text.split(), "attention_mask": [1] * len(text.split())}

    msgs = [{"role": "system", "content": "answer briefly"}, {"role": "user", "content": "who leads Ultav Dynamics?"}]
    assert count_prompt_tokens(Tok(), msgs) == 7
