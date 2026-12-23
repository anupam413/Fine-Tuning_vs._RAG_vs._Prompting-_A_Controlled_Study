# Fine-tuning vs. RAG vs. prompting

Run `ftstudy-20261222-090159-study` (2026-12-22 18:09:30). Base model: `Qwen/Qwen2.5-1.5B-Instruct`, greedy decoding, same prompts and scoring for every arm. Dataset: `synthetic-companies` with 80 documents, 16 companies held out of training, 48 facts changed after training.

## Accuracy

| Arm | Kind | Seen facts, new phrasing | Facts changed after training | Companies not in training | Two-hop questions |
|---|---|---|---|---|---|
| zero_shot | zero_shot | 0.0% [0%, 0%] | 0.0% [0%, 0%] | 0.0% [0%, 0%] | 0.0% [0%, 0%] |
| few_shot | few_shot | 1.1% [0%, 3%] | 0.0% [0%, 0%] | 0.0% [0%, 0%] | 0.0% [0%, 0%] |
| rag | rag | 98.9% [97%, 100%] | 97.9% [94%, 100%] | 98.8% [96%, 100%] | 35.5% [24%, 47%] |
| ft | ft | 92.7% [90%, 96%] | 0.0% [0%, 0%] | 1.2% [0%, 4%] | 4.8% [0%, 11%] |
| ft_rag | ft_rag | 99.3% [98%, 100%] | 64.6% [50%, 77%] | 81.2% [72%, 89%] | 46.8% [34%, 60%] |

Accuracy: the gold answer appears in a short answer (normalized). 95% bootstrap confidence intervals in brackets.

![Accuracy by arm](accuracy_by_arm.png)

## Best arm per question type

- **Seen facts, new phrasing:** `ft_rag` (99.3%); significantly better than 3 of 4 other arms (McNemar, Holm-adjusted p < 0.05).
- **Facts changed after training:** `rag` (97.9%); significantly better than 4 of 4 other arms (McNemar, Holm-adjusted p < 0.05).
- **Companies not in training:** `rag` (98.8%); significantly better than 4 of 4 other arms (McNemar, Holm-adjusted p < 0.05).
- **Two-hop questions:** `ft_rag` (46.8%); significantly better than 3 of 4 other arms (McNemar, Holm-adjusted p < 0.05).

## Pairwise tests

Exact McNemar test on the same questions, Holm-Bonferroni adjusted within each question type. Difference = accuracy of A minus accuracy of B with a paired bootstrap 95% CI.

**Seen facts, new phrasing**

| A vs B | Difference | A right, B wrong | A wrong, B right | p (Holm) |
|---|---:|---:|---:|---:|
| zero_shot vs few_shot | -1.1% [-3%, 0%] | 0 | 3 | 0.5 |
| zero_shot vs rag | -98.9% [-100%, -97%] | 0 | 269 | 1.9e-80 * |
| zero_shot vs ft | -92.7% [-96%, -90%] | 0 | 252 | 1.66e-75 * |
| zero_shot vs ft_rag | -99.3% [-100%, -98%] | 0 | 270 | 1.05e-80 * |
| few_shot vs rag | -97.8% [-99%, -96%] | 0 | 266 | 1.18e-79 * |
| few_shot vs ft | -91.5% [-95%, -88%] | 0 | 249 | 1.11e-74 * |
| few_shot vs ft_rag | -98.2% [-100%, -96%] | 0 | 267 | 6.75e-80 * |
| rag vs ft | +6.2% [3%, 10%] | 20 | 3 | 0.00146 * |
| rag vs ft_rag | -0.4% [-2%, 1%] | 2 | 3 | 1 |
| ft vs ft_rag | -6.6% [-10%, -4%] | 1 | 19 | 0.00016 * |

**Facts changed after training**

| A vs B | Difference | A right, B wrong | A wrong, B right | p (Holm) |
|---|---:|---:|---:|---:|
| zero_shot vs few_shot | +0.0% [0%, 0%] | 0 | 0 | 1 |
| zero_shot vs rag | -97.9% [-100%, -94%] | 0 | 47 | 1.42e-13 * |
| zero_shot vs ft | +0.0% [0%, 0%] | 0 | 0 | 1 |
| zero_shot vs ft_rag | -64.6% [-77%, -50%] | 0 | 31 | 6.52e-09 * |
| few_shot vs rag | -97.9% [-100%, -94%] | 0 | 47 | 1.42e-13 * |
| few_shot vs ft | +0.0% [0%, 0%] | 0 | 0 | 1 |
| few_shot vs ft_rag | -64.6% [-77%, -50%] | 0 | 31 | 6.52e-09 * |
| rag vs ft | +97.9% [94%, 100%] | 47 | 0 | 1.42e-13 * |
| rag vs ft_rag | +33.3% [21%, 48%] | 16 | 0 | 0.000122 * |
| ft vs ft_rag | -64.6% [-77%, -50%] | 0 | 31 | 6.52e-09 * |

**Companies not in training**

| A vs B | Difference | A right, B wrong | A wrong, B right | p (Holm) |
|---|---:|---:|---:|---:|
| zero_shot vs few_shot | +0.0% [0%, 0%] | 0 | 0 | 1 |
| zero_shot vs rag | -98.8% [-100%, -96%] | 0 | 79 | 3.31e-23 * |
| zero_shot vs ft | -1.2% [-4%, 0%] | 0 | 1 | 1 |
| zero_shot vs ft_rag | -81.2% [-89%, -72%] | 0 | 65 | 3.79e-19 * |
| few_shot vs rag | -98.8% [-100%, -96%] | 0 | 79 | 3.31e-23 * |
| few_shot vs ft | -1.2% [-4%, 0%] | 0 | 1 | 1 |
| few_shot vs ft_rag | -81.2% [-89%, -72%] | 0 | 65 | 3.79e-19 * |
| rag vs ft | +97.5% [94%, 100%] | 78 | 0 | 5.29e-23 * |
| rag vs ft_rag | +17.5% [9%, 28%] | 15 | 1 | 0.00208 * |
| ft vs ft_rag | -80.0% [-89%, -71%] | 0 | 64 | 5.42e-19 * |

**Two-hop questions**

| A vs B | Difference | A right, B wrong | A wrong, B right | p (Holm) |
|---|---:|---:|---:|---:|
| zero_shot vs few_shot | +0.0% [0%, 0%] | 0 | 0 | 1 |
| zero_shot vs rag | -35.5% [-47%, -24%] | 0 | 22 | 3.81e-06 * |
| zero_shot vs ft | -4.8% [-11%, 0%] | 0 | 3 | 0.75 |
| zero_shot vs ft_rag | -46.8% [-60%, -34%] | 0 | 29 | 3.73e-08 * |
| few_shot vs rag | -35.5% [-47%, -24%] | 0 | 22 | 3.81e-06 * |
| few_shot vs ft | -4.8% [-11%, 0%] | 0 | 3 | 0.75 |
| few_shot vs ft_rag | -46.8% [-60%, -34%] | 0 | 29 | 3.73e-08 * |
| rag vs ft | +30.6% [16%, 44%] | 22 | 3 | 0.000783 * |
| rag vs ft_rag | -11.3% [-24%, 0%] | 5 | 12 | 0.574 |
| ft vs ft_rag | -41.9% [-55%, -27%] | 2 | 28 | 5.21e-06 * |

## Error analysis

![Error taxonomy](error_taxonomy.png)

| Arm | abstained | stale | retrieval miss | confused | hallucinated | verbose but correct |
|---|---:|---:|---:|---:|---:|---:|
| zero_shot | 414 | 0 | 0 | 21 | 27 | 0 |
| few_shot | 197 | 1 | 0 | 24 | 237 | 0 |
| rag | 37 | 0 | 3 | 0 | 5 | 18 |
| ft | 0 | 43 | 0 | 148 | 15 | 0 |
| ft_rag | 0 | 11 | 28 | 21 | 7 | 0 |

Examples:

- `zero_shot` / test_seen / **abstained**: "How far back does Ultav Dynamics go: in what year was it set up?" gold `1962`, answered `unknown`
- `zero_shot` / test_updated / **abstained**: "What product does Ultav Dynamics sell most?" gold `Dorul printer`, answered `unknown`
- `zero_shot` / test_unseen / **confused**: "Which year did Dungus Labs come into existence?" gold `1993`, answered `1963`
- `zero_shot` / test_compose / **abstained**: "In what year was the company led by Yusuf Dorzelri founded?" gold `1962`, answered `unknown`
- `few_shot` / test_seen / **hallucinated**: "How far back does Ultav Dynamics go: in what year was it set up?" gold `1962`, answered `2005`
- `few_shot` / test_updated / **hallucinated**: "What product does Ultav Dynamics sell most?" gold `Dorul printer`, answered `Gnufi pen`
- `few_shot` / test_unseen / **hallucinated**: "Which year did Dungus Labs come into existence?" gold `1993`, answered `2005`
- `few_shot` / test_compose / **abstained**: "In what year was the company led by Yusuf Dorzelri founded?" gold `1962`, answered `unknown`
- `rag` / test_seen / **hallucinated**: "Name the flagship product of Galdorzo Materials." gold `Tendor router`, answered `Tendor`
- `rag` / test_updated / **hallucinated**: "What product does Beltenquo Holdings sell most?" gold `Guscai printer`, answered `Guscai`
- `rag` / test_unseen / **hallucinated**: "Name the flagship product of Ixtenfio Materials." gold `Nexcy turbine`, answered `Nexcy`
- `rag` / test_compose / **abstained**: "In what year was the company led by Yusuf Dorzelri founded?" gold `1962`, answered `unknown`
- `ft` / test_seen / **hallucinated**: "How large is the team at Ultav Dynamics, in employees?" gold `3550`, answered `17300`
- `ft` / test_updated / **stale**: "What product does Ultav Dynamics sell most?" gold `Dorul printer`, answered `Belyar router`
- `ft` / test_unseen / **confused**: "Which year did Dungus Labs come into existence?" gold `1993`, answered `1958`
- `ft` / test_compose / **confused**: "In which city is the company that makes the Ulquo exoskeleton headquartered?" gold `Lenpra Bay`, answered `Orfenford`
- `ft_rag` / test_seen / **confused**: "How far back does Yargal Systems go: in what year was it set up?" gold `2012`, answered `1963`
- `ft_rag` / test_updated / **hallucinated**: "Which person heads Caifio Analytics?" gold `Nadia Wextav`, answered `Nadia Wexfatra`
- `ft_rag` / test_unseen / **confused**: "Which city would you visit to see the head office of Dungus Labs?" gold `Wexhes Falls`, answered `Ordun`
- `ft_rag` / test_compose / **retrieval_miss**: "In what year was the company led by Yusuf Dorzelri founded?" gold `1962`, answered `1963`

## Cost and latency

![Accuracy vs cost](accuracy_vs_cost.png)

| Arm | Prompt tokens / question | Latency / question (s) | Retrieval recall@k |
|---|---:|---:|---:|
| zero_shot | 71 | 0.010 | n/a |
| few_shot | 158 | 0.026 | n/a |
| rag | 373 | 0.035 | 88.3% |
| ft | 71 | 0.022 | n/a |
| ft_rag | 373 | 0.056 | 88.3% |

Prompt tokens were recounted after the run, on 2026-12-22, with `scripts/recount_prompt_tokens.py` (Qwen/Qwen2.5-1.5B-Instruct tokenizer and chat template, transformers 5.27.1; retrieval rerun matched the run on 924 of 924 questions): the run counted len() of the dict transformers 5 returns, 2 for every prompt. Accuracy and latency are as measured.

Fine-tuning: LoRA r=32, alpha=32, lr=0.001, 3 epochs on 1024 examples, best validation accuracy 90.8%, 466 s of training.

## How to read this

- **Seen facts, new phrasing** tests whether fine-tuning stored the facts and generalizes to new wording.
- **Facts changed after training** tests freshness: retrieval sees the update, fine-tuned weights do not (answers with the old value count as *stale*).
- **Companies not in training** shows what fine-tuning cannot do: facts it never saw.
- **Two-hop questions** need two facts combined.
- Zero-shot accuracy near zero confirms there is no contamination: the facts are fictional.

Runs are tracked in MLflow at `sqlite:////data/state/ftstudy/mlflow.db`.
