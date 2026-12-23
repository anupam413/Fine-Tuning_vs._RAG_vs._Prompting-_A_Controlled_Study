# Fine-Tuning vs. RAG vs. Prompting: A Controlled Study

When should you fine-tune, when should you retrieve, and when is a good prompt enough? This repository answers that with a controlled experiment rather than anecdotes. Every method runs on **the same base model** (Qwen2.5-0.5B-Instruct on CPU, or 1.5B on a GPU), the same questions, the same greedy decoding and the same scoring. The only thing that varies is the method.

| Arm | What it adds to the base model |
|---|---|
| `zero_shot` | nothing |
| `few_shot` | 4 worked examples in the prompt |
| `rag` | the top 3 passages from a hybrid BM25 + dense retriever (RRF) |
| `ft` | a LoRA adapter trained on question/answer pairs |
| `ft_rag` | both |

## Why synthetic data

Benchmarks such as SQuAD may be in the base model's pretraining data, and then a "fine-tuning gain" can be memorization the model already had. Instead, the study generates **fictional companies** with five facts each (founding year, headquarters, CEO, flagship product, headcount). No model can know these facts, which the near-zero zero-shot accuracy confirms. The splits are designed so that each one isolates one capability:

| Split | Question | What it tests |
|---|---|---|
| `test_seen` | facts in the training data, asked with **phrasings never used in training** | knowledge injection and paraphrase generalization |
| `test_updated` | facts that **changed after training**; the knowledge base has the new value | freshness. Answering the old value counts as a *stale* error |
| `test_unseen` | companies that exist **only in the knowledge base** | what fine-tuning cannot do |
| `test_compose` | two-hop questions ("the company led by X") | combining two facts |

Training uses 3 phrasings per fact, validation a 4th, and testing 3 more. Hyperparameters are selected on validation only. A SQuAD subset is available as a real-text control (`data.source: squad`).

## What is measured

- **Accuracy** (the normalized gold answer appears in a short answer), exact match and token F1, each with 95% bootstrap confidence intervals.
- **Pairwise significance:** exact McNemar tests on the same questions, Holm-Bonferroni corrected, and paired bootstrap CIs of the differences.
- **Error taxonomy:**

  | Category | Meaning |
  |---|---|
  | abstained | answered "unknown" |
  | stale | gave the pre-update value |
  | retrieval_miss | the right passage was not retrieved |
  | confused | a real value, but for the wrong entity |
  | hallucinated | a value that appears nowhere in the knowledge base |

  Correct answers that pass only the lenient metric are counted separately as "verbose".
- **Cost:** prompt tokens and latency per question, and retrieval recall@k.
- **Training:** loss, learning rate and validation accuracy per epoch, logged to **MLflow** along with every parameter and the report.

On top of the main comparison:

- **Sweeps:** grid or random search over LoRA settings (learning rate, rank, alpha, epochs and more), scored on validation. `--lora-from <sweep>` reuses the best trial.
- **Ablations**, one factor at a time: retrieval method and depth, number of shots, LoRA rank, training-data size, and training on documents.
- **Serving with drift monitoring:** FastAPI serves one arm. Each request's question length, similarity to the knowledge base, answer length and abstention are compared with a reference sample using KS tests and PSI, alongside an embedding-centroid test. The service exports Prometheus metrics. A traffic simulator measures detection delay and false alarms.

## Quick start

```bash
python -m venv .venv && . .venv/Scripts/activate        # Windows Git Bash; .venv/bin/activate elsewhere
pip install -e ".[dev]"
pytest -q                                                # 29 tests, offline
ftstudy study -c configs/mock.yaml                       # whole pipeline in seconds; report marked SIMULATION
```

Real run on a CPU laptop. This needs about 4 GB of RAM for two copies of the 0.5B model; set `HF_HOME` to a drive with space first.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[train,tracking]"
ftstudy data -c configs/study.yaml                       # look at the generated splits
ftstudy sweep -c configs/study.yaml                      # 6 LoRA trials, about 1 h on 4 cores
ftstudy study -c configs/study.yaml --lora-from <sweep-run-id>
ftstudy ablate -c configs/study.yaml
ftstudy drift -c configs/study.yaml                      # serve the ft_rag arm, simulate shifted traffic
mlflow ui --backend-store-uri sqlite:///mlflow.db        # browse every run
```

With an NVIDIA GPU, use `configs/gpu.yaml` (Qwen2.5-1.5B, bfloat16, a larger sweep). To serve the model for real traffic: `ftstudy serve -c configs/study.yaml`, then `POST /v1/answer`, `GET /v1/drift` and `GET /metrics`.

### On Nautilus (NRP Kubernetes)

```bash
export NRP_NAMESPACE=<your namespace>   # optional: NRP_GPU (only these GPU models, or "any"), NRP_STORAGE_CLASS
./nautilus/run.sh submit                 # sweep -> study -> ablations -> drift, one GPU Job
./nautilus/run.sh logs
./nautilus/run.sh gpus                  # what GPUs this job could get right now (Nautilus is often full)
./nautilus/run.sh fetch                  # results/, adapters/, mlflow.db into this folder
STAGES="study drift" SWEEP=<run>-sweep ./nautilus/run.sh submit    # reuse a sweep already on the volume
```

`results/`, `adapters/`, the generated data and the MLflow database live on the shared volume `cv-projects`. Later runs can therefore reuse a sweep, and one database holds every run. The Hugging Face and pip caches are there too, so only the first run downloads the model and torch. The job checks the GPU first, as the Slurm job does: if torch cannot see it, resubmit with `TORCH_INDEX_URL`. After `fetch`, the MLflow UI shows every run's parameters and metrics. The artifacts are fetched too, into `mlruns/`, but the database records their paths inside the pod, so open them from the folder.

### On a Slurm cluster (university HPC)

```bash
# once, on a login node (it has internet; compute nodes often do not)
export CV_SCRATCH=$SCRATCH/cv-projects CV_MODULES="python/3.11"   # module names vary by cluster
bash hpc/setup.sh                          # venv with ftstudy[train,tracking], base model cached on scratch
sbatch -p <gpu-partition> -A <account> hpc/study.sbatch      # sweep -> study -> ablations -> drift
```

The job stops early, with the fix in its message, if torch cannot see the GPU (the driver is older than the wheel's CUDA: rerun setup with `TORCH_INDEX_URL`), or if the GPU has no bfloat16 (V100, T4: set `model.dtype: float32`). MLflow writes to `mlflow.db` in this folder. SQLite can have trouble with locking on some network file systems, so run one study job at a time.

## Results

First real run, on Nautilus on 2026-12-22: Qwen2.5-1.5B-Instruct with `configs/gpu.yaml` on one NVIDIA A10 (bfloat16), one seed. The sweep, the study and the first ablations took 1 h 50 min; the rest of the ablations and the drift stage, 42 min. Full reports: [sweep](docs/results/ftstudy-20261222-090159-sweep/report.md), [study](docs/results/ftstudy-20261222-090159-study/report.md), [ablations](docs/results/ftstudy-20261222-131014-ablate/report.md), [drift](docs/results/ftstudy-20261222-131014-drift/report.md).

Accuracy with 95% bootstrap intervals, on 272, 48, 80 and 62 test questions:

| Arm | Seen facts, new phrasing | Facts changed after training | Companies not in training | Two-hop | Prompt tokens |
|---|---|---|---|---|---:|
| zero-shot | 0.0% | 0.0% | 0.0% | 0.0% | 71 |
| few-shot (4 examples) | 1.1% [0, 3] | 0.0% | 0.0% | 0.0% | 158 |
| RAG | 98.9% [97, 100] | **97.9%** [94, 100] | **98.8%** [96, 100] | 35.5% [24, 47] | 373 |
| LoRA fine-tune | 92.7% [90, 96] | 0.0% | 1.2% [0, 4] | 4.8% [0, 11] | 71 |
| LoRA + RAG | **99.3%** [98, 100] | 64.6% [50, 77] | 81.2% [72, 89] | **46.8%** [34, 60] | 373 |

![Accuracy by arm](docs/results/ftstudy-20261222-090159-study/accuracy_by_arm.png)

- **Fine-tuning stored the facts but could not take in changes.** It answered 92.7% of reworded questions about facts it was trained on. On the 48 facts changed after training it scored 0%, giving the old value 43 times.
- **RAG won on changed facts and on companies never trained on.** It was significantly better than every other arm on both (exact McNemar test, Holm-corrected), at about five times the prompt tokens of the fine-tuned model.
- **Retrieval on top of the fine-tuned model helped, but less than RAG alone.** On changed facts it went from 0% to 64.6%; its weights still gave the old value 11 times.
- **Two-hop questions stayed hard for every arm.** LoRA + RAG did best (46.8%), but not significantly better than RAG (35.5%, p = 0.57).
- **The learning rate mattered far more than the rank.** At lr 1e-3, validation accuracy was 82–91% for ranks 8, 16 and 32; at 5e-5 it was 3–4%. That is 12 trials of 3 epochs, about 8 minutes each.

Ablations, one change at a time ([report](docs/results/ftstudy-20261222-131014-ablate/report.md)):

- **Retrieval method decided two-hop accuracy:** BM25 77.4%, hybrid 35.5%, "dense" 16.1%. Here "dense" is the offline hashing embedder (`embedder: hashing`), not a neural model, so this does not show BM25 beating neural retrieval.
- **Passages retrieved (1, 3, 5):** two-hop accuracy was 24.2%, 35.5% and 37.1%, for 186, 373 and 563 prompt tokens. Single-fact questions stayed at 98–100%.
- **LoRA settings:** rank 4 (alpha 8) reached 36.4% on seen facts, against 92.7% at rank 32. Half the training data, with the same 3 epochs and so half the steps, reached 14.7%. Leaving out the examples generated from the documents gave 74.6%.
- **Few-shot with 1 or 8 examples:** at most 1.8% anywhere. Examples teach the answer format, not fictional facts.

**Drift monitoring:** the LoRA + RAG arm served 200 normal questions, then 200 shifted ones (off-topic questions and chatty rewrites). The monitor raised no false alarm in the 5 checks before the shift and flagged it 25 requests after it began. Similarity to the knowledge base dropped from 0.57 to 0.37 (PSI 6.4), and question length rose from 8 to 20 words.

Read with care:

- These come from one seed and one model size, on short, uniform, synthetic facts (see below).
- Prompt tokens were recounted after the run with [scripts/recount_prompt_tokens.py](scripts/recount_prompt_tokens.py). The run recorded 2 tokens for every prompt because transformers 5 changed what `apply_chat_template(tokenize=True)` returns; [ftstudy/models/hf.py](ftstudy/models/hf.py) is now fixed. The recount rebuilt every prompt, and retrieval rerun returned the documents the run had used for all 924 RAG questions. Accuracy and latency are as measured.
- Latency is per question within batches of 32, not the latency of a single request.

The mock configuration produces the same reports from a simulated model, and every page and chart says so.

## What the design does and does not show

- The facts are short and uniform. This isolates knowledge injection, but it is easier than real documents. The SQuAD control and your own corpus are the next steps.
- `ft_rag` is trained without retrieved context and tested with it. Training with context (RAFT-style) is a natural extension.
- One base model size per configuration. Effects can change with scale: compare `study.yaml` with `gpu.yaml`.
- Accuracy uses a lenient "answer contains gold" rule, so that format differences between arms do not decide the comparison. Exact match is reported alongside it.

See [description.md](description.md) for what every file does.
