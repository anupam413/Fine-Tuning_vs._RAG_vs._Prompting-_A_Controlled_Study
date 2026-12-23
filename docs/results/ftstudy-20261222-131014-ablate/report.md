# Ablations `ftstudy-20261222-131014-ablate`

Each row re-runs one arm with a single setting changed.

![Ablations](ablations.png)

| Ablation | Arm | Change | Seen facts, new phrasing | Facts changed after training | Companies not in training | Two-hop questions |
|---|---|---|---|---|---|---|
| rag_bm25 | rag | `{"retrieval": {"method": "bm25"}}` | 98.9% [97%, 100%] | 97.9% [94%, 100%] | 100.0% [100%, 100%] | 77.4% [68%, 87%] |
| rag_dense | rag | `{"retrieval": {"method": "dense"}}` | 98.9% [97%, 100%] | 97.9% [94%, 100%] | 98.8% [96%, 100%] | 16.1% [8%, 26%] |
| rag_top1 | rag | `{"retrieval": {"top_k": 1}}` | 99.3% [98%, 100%] | 100.0% [100%, 100%] | 100.0% [100%, 100%] | 24.2% [15%, 35%] |
| rag_top5 | rag | `{"retrieval": {"top_k": 5}}` | 99.3% [98%, 100%] | 97.9% [94%, 100%] | 98.8% [96%, 100%] | 37.1% [26%, 48%] |
| few_shot_k1 | few_shot | `{"arm": {"shots": 1}}` | 0.4% [0%, 1%] | 0.0% [0%, 0%] | 0.0% [0%, 0%] | 1.6% [0%, 5%] |
| few_shot_k8 | few_shot | `{"arm": {"shots": 8}}` | 1.8% [0%, 4%] | 0.0% [0%, 0%] | 0.0% [0%, 0%] | 0.0% [0%, 0%] |
| lora_r4 | ft | `{"lora": {"r": 4, "alpha": 8}}` | 36.4% [31%, 42%] | 0.0% [0%, 0%] | 0.0% [0%, 0%] | 4.8% [0%, 11%] |
| lora_half_data | ft | `{"lora": {"train_fraction": 0.5}}` | 14.7% [11%, 19%] | 0.0% [0%, 0%] | 5.0% [1%, 10%] | 3.2% [0%, 8%] |
| lora_no_doc_examples | ft | `{"data": {"include_doc_examples": false}}` | 74.6% [69%, 79%] | 0.0% [0%, 0%] | 0.0% [0%, 0%] | 3.2% [0%, 8%] |
