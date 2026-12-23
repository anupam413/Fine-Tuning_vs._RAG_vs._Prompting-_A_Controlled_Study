# Drift simulation `ftstudy-20261222-131014-drift`

Served arm `ft_rag`. 200 in-distribution questions, then 200 shifted ones (off-topic questions and chatty rewrites). Window 100 requests, checked every 25.

![Drift over time](drift.png)

- False alerts before the shift: **0** of 5 checks
- Shift detected after: **25** requests

| Feature | Reference mean | Before shift | After shift | PSI after | KS p after |
|---|---:|---:|---:|---:|---:|
| question_words | 8.475 | 8.34 | 20.35 | 0.4353 | 0.0 |
| kb_similarity | 0.5709 | 0.5738 | 0.3699 | 6.4144 | 0.0 |
| answer_words | 1.52 | 1.49 | 2.76 | 0.0701 | 0.194877 |
| abstained | 0.0 | 0.0 | 0.0 | 0.0 | n/a |

Embedding centroid distance after the shift: 0.33702 (threshold 0.04764).
