"""Recount the prompt tokens of study and ablation runs made before `count_prompt_tokens` (fixed 2026-12-22).

transformers 5 made `apply_chat_template(..., tokenize=True)` return a dict, and the old count took len() of it, so
every prompt counted 2 tokens. Accuracy and latency were measured correctly; only `prompt_tokens`, the cost axis,
was wrong. A prompt's token count depends only on its text and the model's chat template and tokenizer, so this
script rebuilds every prompt as `evaluate.run_arm` did and counts it, without a GPU or the model's weights:

  study runs     from each record's question and retrieved documents (records.jsonl) and the arm's worked examples;
                 retrieval also runs again and must return what the run retrieved (it is deterministic)
  ablation runs  ablations.json keeps no records, so retrieval runs again for every question

It rewrites records.jsonl, summary.json and ablations.json in place, records the recount in them, and re-renders
the reports and charts. Use the config the run used and the transformers version it ran with:

    python scripts/recount_prompt_tokens.py -c configs/gpu.yaml results/<run>-study results/<run>-ablate
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from ftstudy.config import StudyConfig, load_config, with_overrides
from ftstudy.data.dataset import load_or_build
from ftstudy.models.hf import count_prompt_tokens, ensure_chat_template
from ftstudy.prompts import build_messages, pick_shots
from ftstudy.report import write_ablation_report, write_report
from ftstudy.retrieval import Retriever
from ftstudy.study import load_records, save_records


def _mean(xs: list[int]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def _arm_parts(cfg: StudyConfig, arm: Any, ds: Any) -> tuple[list[Any], bool, Any]:
    shots = pick_shots(ds.split("train"), arm.shots, seed=cfg.data.seed) if arm.kind == "few_shot" else []
    return shots, arm.kind in ("rag", "ft_rag"), cfg.retrieval.model_copy(update=arm.retrieval)


def recount_study(run_dir: Path, cfg: StudyConfig, tok: Any) -> str:
    s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    if s["model"] != cfg.model.name or s["retrieval"] != cfg.retrieval.model_dump():
        raise SystemExit(f"{run_dir.name} ran with another model or retrieval setting than this config")
    ds = load_or_build(cfg)
    docs = {d.id: d for d in ds.docs}
    retriever = Retriever(ds.docs, cfg.retrieval)
    same = total = 0
    for name in s["results"]:
        shots, use_ctx, rcfg = _arm_parts(cfg, cfg.arm(name), ds)
        path = run_dir / name / "records.jsonl"
        records = load_records(path)
        for r in records:
            if use_ctx:
                total += 1
                same += [h.doc.id for h in retriever.search(r["question"], rcfg.top_k, rcfg.method)] == r["retrieved"]
            context = [docs[i] for i in r["retrieved"]] if use_ctx else None
            r["prompt_tokens"] = count_prompt_tokens(tok, build_messages(r["question"], context, shots))
        save_records(path, records)
        for split, m in s["results"][name].items():
            m["prompt_tokens"] = _mean([r["prompt_tokens"] for r in records if r["split"] == split])
    if same != total:
        raise SystemExit(f"retrieval gave other documents than the run for {total - same} of {total} questions")
    s["prompt_tokens_recount"] = _note(tok, f"retrieval rerun matched the run on {same} of {total} questions")
    (run_dir / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    write_report(run_dir)
    return f"{run_dir.name}: " + ", ".join(f"{a} {sum(m['prompt_tokens'] for m in r.values()) / len(r):.0f}"
                                           for a, r in s["results"].items())


def recount_ablations(run_dir: Path, cfg: StudyConfig, tok: Any) -> str:
    a = json.loads((run_dir / "ablations.json").read_text(encoding="utf-8"))
    planned = {ab.name: ab for ab in cfg.ablations}
    for row in a["ablations"]:
        ab = planned.get(row["name"])
        if ab is None or ab.overrides != row["overrides"]:
            raise SystemExit(f"ablation {row['name']} is not in this config as it ran")
        overrides = dict(ab.overrides)
        arm_over = overrides.pop("arm", {})
        acfg = with_overrides(cfg, overrides)
        arm = acfg.arm(ab.arm).model_copy(update=arm_over)
        ds = load_or_build(acfg)
        retriever = Retriever(ds.docs, acfg.retrieval)
        shots, use_ctx, rcfg = _arm_parts(acfg, arm, ds)
        for split, m in row["results"].items():
            counts = [count_prompt_tokens(tok, build_messages(
                it.question, [h.doc for h in retriever.search(it.question, rcfg.top_k, rcfg.method)] if use_ctx
                else None, shots)) for it in ds.split(split, acfg.eval_limit)]
            m["prompt_tokens"] = _mean(counts)
    a["prompt_tokens_recount"] = _note(tok, "retrieval rerun for every question (no records are kept)")
    (run_dir / "ablations.json").write_text(json.dumps(a, indent=2), encoding="utf-8")
    write_ablation_report(run_dir)
    return f"{run_dir.name}: " + ", ".join(
        f"{r['name']} {sum(m['prompt_tokens'] for m in r['results'].values()) / len(r['results']):.0f}"
        for r in a["ablations"])


def _note(tok: Any, detail: str) -> dict[str, str]:
    import transformers

    return {"date": time.strftime("%Y-%m-%d"), "script": "scripts/recount_prompt_tokens.py",
            "how": f"{tok.name_or_path} tokenizer and chat template, transformers {transformers.__version__}; "
                   + detail,
            "why": "the run counted len() of the dict transformers 5 returns, 2 for every prompt"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-c", "--config", required=True, help="the config the runs used")
    ap.add_argument("runs", nargs="+", type=Path, help="study or ablation run directories")
    args = ap.parse_args()
    from transformers import AutoTokenizer

    cfg = load_config(args.config)
    tok = ensure_chat_template(AutoTokenizer.from_pretrained(cfg.model.name))
    for run_dir in args.runs:
        if (run_dir / "summary.json").exists():
            print(recount_study(run_dir, cfg, tok))
        elif (run_dir / "ablations.json").exists():
            print(recount_ablations(run_dir, cfg, tok))
        else:
            raise SystemExit(f"no summary.json or ablations.json in {run_dir}")


if __name__ == "__main__":
    main()
