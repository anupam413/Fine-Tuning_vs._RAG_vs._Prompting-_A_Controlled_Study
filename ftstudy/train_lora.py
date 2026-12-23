"""LoRA fine-tuning on the training split, with validation-based early stopping and MLflow logging.

Real path (model.backend = hf): transformers + peft, a plain PyTorch loop (AdamW, linear warmup/decay,
gradient accumulation, gradient clipping). The loss covers only the answer tokens: prompt tokens are masked
with -100. After each epoch the adapter answers `val_subset` validation questions; the best epoch is kept.

Mock path (model.backend = mock): writes a mock adapter whose recall depends on the hyperparameters through
a fixed response surface, then validates it with the mock model. This exercises sweeps, tracking and reports
offline. Its numbers are a SIMULATION.

Adapters are cached under adapters/<backend>-<hash of model, LoRA settings and data>.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

from ftstudy.config import StudyConfig
from ftstudy.data.dataset import Dataset, QAItem
from ftstudy.evaluate import score
from ftstudy.models.base import free_gpu_memory
from ftstudy.prompts import build_messages
from ftstudy.tracking import Tracker


def adapter_path(cfg: StudyConfig) -> Path:
    blob = json.dumps({"model": cfg.model.name, "backend": cfg.model.backend, "lora": cfg.lora.model_dump(),
                       "data": cfg.data.model_dump()}, sort_keys=True)
    return cfg.path(cfg.adapters_dir, f"{cfg.model.backend}-{hashlib.sha256(blob.encode()).hexdigest()[:10]}")


def training_items(cfg: StudyConfig, ds: Dataset) -> list[QAItem]:
    items = ds.split("train")
    if cfg.lora.train_fraction < 1.0:
        rng = random.Random(cfg.lora.seed)
        items = rng.sample(items, max(1, round(len(items) * cfg.lora.train_fraction)))
    return items


def validate(gen: Any, val: list[QAItem], batch_size: int) -> float:
    correct = 0
    for i in range(0, len(val), batch_size):
        chunk = val[i: i + batch_size]
        preds = gen.generate([build_messages(it.question) for it in chunk])
        correct += sum(score(it, p)["correct"] for it, p in zip(chunk, preds, strict=True))
    return round(correct / max(1, len(val)), 4)


def train(cfg: StudyConfig, ds: Dataset, tracker: Tracker | None = None, out_dir: Path | None = None,
          force: bool = False, log: Any = print) -> tuple[Path, dict[str, Any]]:
    out = out_dir or adapter_path(cfg)
    info_path = out / "train_info.json"
    if info_path.exists() and not force:
        log(f"reusing adapter {out.name} (delete it or pass force=True to retrain)")
        return out, json.loads(info_path.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    items, val = training_items(cfg, ds), ds.split("val")[: cfg.lora.val_subset]
    if tracker is None:  # no tracking unless the caller provides a tracker
        tracker = Tracker(cfg.model_copy(update={"tracking": cfg.tracking.model_copy(update={"enabled": False})}))
    with tracker.run(f"train-{out.name}", nested=True, tags={"stage": "train"}):
        tracker.params({"model": cfg.model.name, "lora": cfg.lora.model_dump(), "train_examples": len(items),
                        "data_seed": cfg.data.seed})
        trainer = _train_mock if cfg.model.backend == "mock" else _train_hf
        info = trainer(cfg, ds, items, val, out, tracker, log)
        free_gpu_memory()  # the trained model, its optimizer state and activations: the caller loads a model next
        tracker.metrics({"best_val_accuracy": info["best_val_accuracy"], "train_seconds": info["train_seconds"]})
        info.update({"adapter": out.name, "train_examples": len(items), "lora": cfg.lora.model_dump(),
                     "model": cfg.model.name})
        info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
        tracker.artifact(info_path)
    return out, info


# ---------------------------------------------------------------------- real training
def _train_hf(cfg: StudyConfig, ds: Dataset, items: list[QAItem], val: list[QAItem], out: Path, tracker: Tracker,
              log: Any) -> dict[str, Any]:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

    from ftstudy.models.hf import HFGenerator, _dtype, ensure_chat_template

    lc, mc = cfg.lora, cfg.model
    random.seed(lc.seed)
    torch.manual_seed(lc.seed)
    tok = ensure_chat_template(AutoTokenizer.from_pretrained(mc.name))
    model = AutoModelForCausalLM.from_pretrained(mc.name, dtype=_dtype(mc.dtype)).to(mc.device)
    model = get_peft_model(model, LoraConfig(r=lc.r, lora_alpha=lc.alpha, lora_dropout=lc.dropout,
                                             target_modules=lc.target_modules, task_type="CAUSAL_LM"))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    log(f"trainable parameters: {trainable:,} of {total_params:,} ({trainable / total_params:.2%})")

    def encode(it: QAItem) -> tuple[list[int], list[int]]:
        prompt = tok.apply_chat_template(build_messages(it.question), add_generation_prompt=True, tokenize=False)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(it.answer + (tok.eos_token or ""), add_special_tokens=False)["input_ids"]
        return (p_ids + a_ids)[: lc.max_len], ([-100] * len(p_ids) + a_ids)[: lc.max_len]

    data = [encode(it) for it in items]

    def collate(rows: list[tuple[list[int], list[int]]]) -> dict[str, Any]:
        width = max(len(ids) for ids, _ in rows)
        ids = [r[0] + [tok.pad_token_id] * (width - len(r[0])) for r in rows]
        labels = [r[1] + [-100] * (width - len(r[1])) for r in rows]
        mask = [[1] * len(r[0]) + [0] * (width - len(r[0])) for r in rows]
        return {k: torch.tensor(v, device=mc.device) for k, v in
                {"input_ids": ids, "labels": labels, "attention_mask": mask}.items()}

    batches_per_epoch = math.ceil(len(data) / lc.batch_size)
    total_steps = math.ceil(batches_per_epoch / lc.grad_accum) * lc.epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lc.lr,
                            weight_decay=lc.weight_decay)
    sched = get_linear_schedule_with_warmup(opt, int(total_steps * lc.warmup_ratio), total_steps)
    gen = HFGenerator.from_model(mc, model, tok)
    order = list(range(len(data)))
    best, bad, step, history = -1.0, 0, 0, []
    t0 = time.perf_counter()
    for epoch in range(1, lc.epochs + 1):
        model.train()
        random.shuffle(order)
        running = []
        for b in range(batches_per_epoch):
            batch = collate([data[i] for i in order[b * lc.batch_size: (b + 1) * lc.batch_size]])
            loss = model(**batch).loss
            (loss / lc.grad_accum).backward()
            running.append(loss.item())
            if (b + 1) % lc.grad_accum == 0 or b == batches_per_epoch - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                tracker.metrics({"train_loss": running[-1], "lr": sched.get_last_lr()[0]}, step)
        val_acc = validate(gen, val, mc.batch_size)
        history.append({"epoch": epoch, "train_loss": round(sum(running) / len(running), 4), "val_accuracy": val_acc})
        tracker.metrics({"val_accuracy": val_acc, "epoch_train_loss": history[-1]["train_loss"]}, step)
        log(f"epoch {epoch}: train loss {history[-1]['train_loss']:.3f}, val accuracy {val_acc:.1%}")
        if val_acc > best:
            best, bad = val_acc, 0
            model.save_pretrained(str(out))
            tok.save_pretrained(str(out))
        else:
            bad += 1
            if bad > lc.early_stopping_patience:
                log("early stopping")
                break
    return {"best_val_accuracy": best, "epochs_run": len(history), "steps": step, "history": history,
            "trainable_params": trainable, "train_seconds": round(time.perf_counter() - t0, 1), "simulation": False}


# ---------------------------------------------------------------------- mock training (simulation)
def mock_recall(cfg: StudyConfig, epochs: int) -> tuple[float, float]:
    """Fixed response surface: best near lr 3e-4, saturating in epochs, mild gain from rank, overfits after 4."""
    lc = cfg.lora
    f_lr = math.exp(-((math.log10(lc.lr) - math.log10(3e-4)) ** 2) / (2 * 0.45**2))
    p = 0.95 * f_lr * (1 - math.exp(-epochs / 1.3)) * (0.85 + 0.15 * min(lc.r, 16) / 16)
    p_seen = min(0.99, p + 0.08)
    p_para = max(0.02, p - 0.10 - 0.04 * max(0, epochs - 4) + (0.04 if cfg.data.include_doc_examples else 0.0))
    return round(p_seen, 4), round(p_para, 4)


def _train_mock(cfg: StudyConfig, ds: Dataset, items: list[QAItem], val: list[QAItem], out: Path, tracker: Tracker,
                log: Any) -> dict[str, Any]:
    from ftstudy.models.mock import MockGenerator

    lc = cfg.lora
    facts = {f"{it.entity}|{it.attribute}": it.answer for it in items if it.qtype == "single"}
    steps_per_epoch = math.ceil(len(items) / lc.batch_size / lc.grad_accum)
    best, bad, history, step = -1.0, 0, [], 0
    for epoch in range(1, lc.epochs + 1):
        p_seen, p_para = mock_recall(cfg, epoch)
        adapter = {"facts": facts, "trained_questions": [it.question for it in items], "p_seen": p_seen,
                   "p_paraphrase": p_para, "seed": f"{lc.seed}-{lc.lr}-{lc.r}-{epoch}", "simulation": True}
        for _ in range(steps_per_epoch):
            step += 1
            loss = 0.12 + 2.3 * math.exp(-step * max(p_seen, 0.05) / steps_per_epoch)
            tracker.metrics({"train_loss": round(loss, 4)}, step)
        tmp = out / f"epoch{epoch}"
        tmp.mkdir(parents=True, exist_ok=True)
        (tmp / "mock_adapter.json").write_text(json.dumps(adapter), encoding="utf-8")
        val_acc = validate(MockGenerator(ds, tmp), val, cfg.model.batch_size)
        history.append({"epoch": epoch, "train_loss": round(loss, 4), "val_accuracy": val_acc})
        tracker.metrics({"val_accuracy": val_acc}, step)
        log(f"epoch {epoch}: val accuracy {val_acc:.1%} (simulated)")
        if val_acc > best:
            best, bad = val_acc, 0
            (out / "mock_adapter.json").write_text(json.dumps(adapter), encoding="utf-8")
        else:
            bad += 1
            if bad > lc.early_stopping_patience:
                break
    for d in out.glob("epoch*"):
        (d / "mock_adapter.json").unlink(missing_ok=True)
        d.rmdir()
    return {"best_val_accuracy": best, "epochs_run": len(history), "steps": step, "history": history,
            "trainable_params": None, "train_seconds": 0.0, "simulation": True}
