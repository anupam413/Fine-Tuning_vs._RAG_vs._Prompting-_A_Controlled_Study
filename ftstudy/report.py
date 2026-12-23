"""Markdown reports for a study run, a sweep and an ablation run (charts written next to them)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ftstudy import charts
from ftstudy.error_analysis import CATEGORIES

BANNER = ("> **SIMULATION.** This run used the offline mock model. Its numbers show that the pipeline works and "
          "how the report reads; they are not results. Re-run with `configs/study.yaml` for real numbers.\n")


def _p(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.1%}"


def _ci(ci: list[float] | None) -> str:
    return "" if not ci or None in ci else f" [{ci[0]:.0%}, {ci[1]:.0%}]"


def render_report(run_dir: Path) -> str:
    s: dict[str, Any] = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    splits, arms = s["splits"], list(s["results"])
    charts.accuracy_by_arm(s, run_dir / "accuracy_by_arm.png")
    charts.error_taxonomy(s, run_dir / "error_taxonomy.png")
    charts.accuracy_vs_cost(s, run_dir / "accuracy_vs_cost.png")
    d = s["dataset"]
    L = ["# Fine-tuning vs. RAG vs. prompting", ""]
    if s.get("simulation"):
        L.append(BANNER)
    L += [f"Run `{s['run_id']}` ({s['created']}). Base model: `{s['model']}`, greedy decoding, same prompts and "
          f"scoring for every arm. Dataset: `{d['name']}` with {d['docs']} documents"
          + (f", {d.get('unseen_entities')} companies held out of training, {d.get('updated_facts')} facts changed "
             "after training." if "unseen_entities" in d else "."), "",
          "## Accuracy", "", "| Arm | Kind | " + " | ".join(charts.SPLIT_LABEL.get(x, x) for x in splits) + " |",
          "|---|---|" + "---|" * len(splits)]
    for a in arms:
        cells = [f"{_p(s['results'][a][x]['accuracy'])}{_ci(s['results'][a][x]['ci95'])}" if x in s["results"][a]
                 else "n/a" for x in splits]
        L.append(f"| {a} | {s['arms'][a]['kind']} | " + " | ".join(cells) + " |")
    L += ["", "Accuracy: the gold answer appears in a short answer (normalized). 95% bootstrap confidence "
          "intervals in brackets.", "", "![Accuracy by arm](accuracy_by_arm.png)", ""]

    L += ["## Best arm per question type", ""]
    for x in splits:
        best = max(arms, key=lambda a, x=x: s["results"][a].get(x, {}).get("accuracy") or -1)
        rows = [r for r in s["pairwise"].get(x, []) if best in (r["a"], r["b"])]
        sig = [r for r in rows if r["significant"]]
        L.append(f"- **{charts.SPLIT_LABEL.get(x, x)}:** `{best}` ({_p(s['results'][best][x]['accuracy'])}); "
                 f"significantly better than {len(sig)} of {len(rows)} other arms (McNemar, Holm-adjusted p < 0.05).")
    L.append("")

    L += ["## Pairwise tests", "", "Exact McNemar test on the same questions, Holm-Bonferroni adjusted within each "
          "question type. Difference = accuracy of A minus accuracy of B with a paired bootstrap 95% CI.", ""]
    for x in splits:
        L += [f"**{charts.SPLIT_LABEL.get(x, x)}**", "", "| A vs B | Difference | A right, B wrong | A wrong, B right "
              "| p (Holm) |", "|---|---:|---:|---:|---:|"]
        for r in s["pairwise"].get(x, []):
            L.append(f"| {r['pair']} | {r['diff']:+.1%}{_ci(r['ci95'])} | {r['b10']} | {r['b01']} | "
                     f"{r['p_holm']:.3g}{' *' if r['significant'] else ''} |")
        L.append("")

    L += ["## Error analysis", "", "![Error taxonomy](error_taxonomy.png)", "",
          "| Arm | " + " | ".join(c.replace("_", " ") for c in CATEGORIES) + " | verbose but correct |",
          "|---|" + "---:|" * (len(CATEGORIES) + 1)]
    for a in arms:
        tot = {c: sum(sp["counts"].get(c, 0) for sp in s["errors"].get(a, {}).values())
               for c in [*CATEGORIES, "verbose"]}
        L.append(f"| {a} | " + " | ".join(str(tot[c]) for c in [*CATEGORIES, "verbose"]) + " |")
    L += ["", "Examples:", ""]
    for a in arms:
        for split_name, sp in s["errors"].get(a, {}).items():
            for cat, exs in sp["examples"].items():
                ex = exs[0]
                L.append(f"- `{a}` / {split_name} / **{cat}**: \"{ex['question']}\" gold `{ex['gold']}`, "
                         f"answered `{ex['prediction'][:80]}`")
                break
    L.append("")

    L += ["## Cost and latency", "", "![Accuracy vs cost](accuracy_vs_cost.png)", "",
          "| Arm | Prompt tokens / question | Latency / question (s) | Retrieval recall@k |", "|---|---:|---:|---:|"]
    for a in arms:
        res = s["results"][a].values()
        toks = [m["prompt_tokens"] for m in res if m["prompt_tokens"] is not None]
        lat = [m["latency_s"] for m in res if m["latency_s"] is not None]
        rec = [m["retrieval_recall"] for m in res if m["retrieval_recall"] is not None]
        L.append(f"| {a} | {sum(toks) / len(toks):.0f} | {sum(lat) / len(lat):.3f} | "
                 f"{_p(sum(rec) / len(rec)) if rec else 'n/a'} |")
    if s.get("prompt_tokens_recount"):
        rc = s["prompt_tokens_recount"]
        L += ["", f"Prompt tokens were recounted after the run, on {rc['date']}, with `{rc['script']}` ({rc['how']}): "
              f"{rc['why']}. Accuracy and latency are as measured."]
    if s.get("train"):
        t = s["train"]
        L += ["", f"Fine-tuning: LoRA r={t['lora']['r']}, alpha={t['lora']['alpha']}, lr={t['lora']['lr']}, "
              f"{t['epochs_run']} epochs on {t['train_examples']} examples, best validation accuracy "
              f"{_p(t['best_val_accuracy'])}"
              + (f", {t['train_seconds']:.0f} s of training." if t["train_seconds"] else ".")]
    L += ["", "## How to read this", "",
          "- **Seen facts, new phrasing** tests whether fine-tuning stored the facts and generalizes to new wording.",
          "- **Facts changed after training** tests freshness: retrieval sees the update, fine-tuned weights do not "
          "(answers with the old value count as *stale*).",
          "- **Companies not in training** shows what fine-tuning cannot do: facts it never saw.",
          "- **Two-hop questions** need two facts combined.",
          "- Zero-shot accuracy near zero confirms there is no contamination: the facts are fictional.", ""]
    if s.get("tracking_uri"):
        L.append(f"Runs are tracked in MLflow at `{s['tracking_uri']}`.\n")
    return "\n".join(L)


def write_report(run_dir: Path) -> Path:
    out = run_dir / "report.md"
    out.write_text(render_report(run_dir), encoding="utf-8")
    return out


def write_sweep_report(run_dir: Path) -> Path:
    s = json.loads((run_dir / "sweep.json").read_text(encoding="utf-8"))
    charts.sweep_chart(s, run_dir / "sweep.png")
    keys = list(s["space"])
    L = [f"# LoRA sweep `{s['run_id']}`", ""] + ([BANNER] if s.get("simulation") else []) + [
        f"{s['method'].capitalize()} search over {', '.join(keys)}; {len(s['trials'])} trials scored on the "
        "validation split (test splits untouched).", "", "![Sweep](sweep.png)", "",
        "| Trial | " + " | ".join(keys) + " | Val accuracy | Epochs |", "|---|" + "---|" * len(keys) + "---:|---:|"]
    for r in sorted(s["trials"], key=lambda r: -r["val_accuracy"]):
        L.append(f"| {r['trial']} | " + " | ".join(str(r[k]) for k in keys) + f" | {_p(r['val_accuracy'])} | "
                 f"{r['epochs_run']} |")
    L += ["", f"Best: `{s['best_lora']}`. Use it with `ftstudy study -c <config> --lora-from {run_dir.name}`.", ""]
    out = run_dir / "report.md"
    out.write_text("\n".join(L), encoding="utf-8")
    return out


def write_ablation_report(run_dir: Path) -> Path:
    a = json.loads((run_dir / "ablations.json").read_text(encoding="utf-8"))
    charts.ablation_chart(a, run_dir / "ablations.png")
    L = [f"# Ablations `{a['run_id']}`", ""] + ([BANNER] if a.get("simulation") else []) + [
        "Each row re-runs one arm with a single setting changed.", "", "![Ablations](ablations.png)", "",
        "| Ablation | Arm | Change | " + " | ".join(charts.SPLIT_LABEL.get(x, x) for x in a["splits"]) + " |",
        "|---|---|---|" + "---|" * len(a["splits"])]
    for r in a["ablations"]:
        cells = [f"{_p(r['results'][x]['accuracy'])}{_ci(r['results'][x]['ci95'])}" if x in r["results"] else "n/a"
                 for x in a["splits"]]
        L.append(f"| {r['name']} | {r['arm']} | `{json.dumps(r['overrides'])}` | " + " | ".join(cells) + " |")
    out = run_dir / "report.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out
