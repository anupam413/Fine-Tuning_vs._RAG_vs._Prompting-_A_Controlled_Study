"""Static report charts (PNG, light mode) in a validated reference palette. Single-measure panels use one hue
with direct value labels; categorical colors follow a fixed order; simulated runs are stamped on the image."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_2 = "#191919", "#666666"
GRID, AXIS, SURFACE = "#e7e7e7", "#c2c2c2", "#ffffff"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#7fb6f2", "#257de0", "#1559ab", "#0e3d7e"])

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.dpi": 160, "savefig.bbox": "tight", "legend.frameon": False,
})


def _stamp(fig: plt.Figure, simulation: bool) -> None:
    if simulation:
        fig.text(0.99, 0.995, "SIMULATION (mock model)", ha="right", va="top", fontsize=9, color=INK_2,
                 fontweight="bold")


def _save(fig: plt.Figure, out: Path) -> Path:
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def _bar_panels(rows: list[str], panels: list[tuple[str, list[float | None], list[list[float] | None]]],
                title: str, out: Path, simulation: bool) -> Path:
    fig, axes = plt.subplots(1, len(panels), figsize=(2.7 * len(panels) + 1.4, 0.48 * len(rows) + 1.6),
                             sharey=True, squeeze=False)
    y = list(range(len(rows)))[::-1]
    for ax, (name, vals, cis) in zip(axes[0], panels, strict=True):
        ax.barh(y, [v or 0 for v in vals], height=0.56, color=SERIES[0])
        for yi, v, ci in zip(y, vals, cis, strict=True):
            if ci and None not in ci:
                ax.plot(ci, [yi, yi], color=INK, linewidth=1.2)
            ax.text(max(v or 0, (ci or [0, 0])[1] or 0) + 0.03, yi, "n/a" if v is None else f"{v:.0%}",
                    va="center", fontsize=9, color=INK)
        ax.set_xlim(0, 1.3)
        ax.set_xticks([0, 0.5, 1.0], ["0", "50%", "100%"])
        ax.set_title(name, fontsize=10)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0][0].set_yticks(y, rows)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    _stamp(fig, simulation)
    return _save(fig, out)


SPLIT_LABEL = {"test_seen": "Seen facts, new phrasing", "test_updated": "Facts changed after training",
               "test_unseen": "Companies not in training", "test_compose": "Two-hop questions",
               "test_squad": "SQuAD"}


def accuracy_by_arm(summary: dict[str, Any], out: Path) -> Path:
    arms, splits = list(summary["results"]), summary["splits"]
    panels = [(SPLIT_LABEL.get(s, s), [summary["results"][a].get(s, {}).get("accuracy") for a in arms],
               [summary["results"][a].get(s, {}).get("ci95") for a in arms]) for s in splits]
    return _bar_panels(arms, panels, "Accuracy by method and question type (95% bootstrap CI)", out,
                       summary.get("simulation", False))


ERROR_ORDER = ["abstained", "stale", "retrieval_miss", "confused", "hallucinated"]


def error_taxonomy(summary: dict[str, Any], out: Path) -> Path:
    """Stacked bars: share of all evaluated questions per error type, per arm (errors only)."""
    arms = list(summary["errors"])
    totals = {a: sum(sum(s["counts"].values()) for s in summary["errors"][a].values()) for a in arms}
    shares = {a: {c: sum(s["counts"].get(c, 0) for s in summary["errors"][a].values()) / max(1, totals[a])
                  for c in ERROR_ORDER} for a in arms}
    fig, ax = plt.subplots(figsize=(8.4, 0.5 * len(arms) + 1.8))
    y = list(range(len(arms)))[::-1]
    left = [0.0] * len(arms)
    for i, cat in enumerate(ERROR_ORDER):
        vals = [shares[a][cat] for a in arms]
        ax.barh(y, vals, left=left, height=0.56, color=SERIES[i], edgecolor=SURFACE, linewidth=2,
                label=cat.replace("_", " "))
        left = [lft + v for lft, v in zip(left, vals, strict=True)]
    for yi, total in zip(y, left, strict=True):
        ax.text(total + 0.01, yi, f"{total:.0%} wrong", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, arms)
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of all evaluated questions")
    ax.set_title("Why answers were wrong")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22 - 0.02 * len(arms)), ncol=5, fontsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _stamp(fig, summary.get("simulation", False))
    return _save(fig, out)


def accuracy_vs_cost(summary: dict[str, Any], out: Path) -> Path:
    """Mean accuracy over the splits against prompt tokens per question (the main inference-cost driver)."""
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for arm, res in summary["results"].items():
        accs = [m["accuracy"] for m in res.values() if m["accuracy"] is not None]
        toks = [m["prompt_tokens"] for m in res.values() if m["prompt_tokens"] is not None]
        if not accs or not toks:
            continue
        x, yv = sum(toks) / len(toks), sum(accs) / len(accs)
        ax.scatter([x], [yv], s=70, color=SERIES[0], edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.annotate(arm, (x, yv), xytext=(7, 4), textcoords="offset points", fontsize=9, color=INK)
    ax.set_xlabel("Prompt tokens per question")
    ax.set_ylabel("Mean accuracy across question types")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(left=0)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("Accuracy vs. inference cost")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _stamp(fig, summary.get("simulation", False))
    return _save(fig, out)


def sweep_chart(sweep: dict[str, Any], out: Path) -> Path:
    keys = [k for k, v in sweep["space"].items() if len(v) > 1]
    rows = sweep["trials"]
    if len(keys) == 2:
        xs, ys = sorted({r[keys[0]] for r in rows}), sorted({r[keys[1]] for r in rows})
        grid = [[next((r["val_accuracy"] for r in rows if r[keys[0]] == x and r[keys[1]] == yv), float("nan"))
                 for x in xs] for yv in ys]
        fig, ax = plt.subplots(figsize=(1.3 * len(xs) + 2.4, 0.8 * len(ys) + 1.8))
        im = ax.imshow(grid, cmap=BLUES, vmin=0, vmax=1, aspect="auto", origin="lower")
        for i, row in enumerate(grid):
            for j, v in enumerate(row):
                if v == v:
                    ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=10,
                            color=SURFACE if v > 0.55 else INK)
        ax.set_xticks(range(len(xs)), [f"{x:g}" for x in xs])
        ax.set_yticks(range(len(ys)), [f"{v:g}" for v in ys])
        ax.set_xlabel(keys[0])
        ax.set_ylabel(keys[1])
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03, format=PercentFormatter(1.0))
    else:
        labels = [", ".join(f"{k}={r[k]:g}" if isinstance(r[k], (int, float)) else f"{k}={r[k]}" for k in keys)
                  or f"trial {r['trial']}" for r in rows]
        fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(rows) + 1.4))
        y = list(range(len(rows)))[::-1]
        ax.barh(y, [r["val_accuracy"] for r in rows], height=0.56, color=SERIES[0])
        for yi, r in zip(y, rows, strict=True):
            ax.text(r["val_accuracy"] + 0.01, yi, f"{r['val_accuracy']:.0%}", va="center", fontsize=9)
        ax.set_yticks(y, labels)
        ax.set_xlim(0, 1.15)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    ax.set_title("LoRA sweep: validation accuracy")
    _stamp(fig, sweep.get("simulation", False))
    return _save(fig, out)


def ablation_chart(abl: dict[str, Any], out: Path) -> Path:
    names = [a["name"] for a in abl["ablations"]]
    panels = [(SPLIT_LABEL.get(s, s), [a["results"].get(s, {}).get("accuracy") for a in abl["ablations"]],
               [a["results"].get(s, {}).get("ci95") for a in abl["ablations"]]) for s in abl["splits"]]
    return _bar_panels(names, panels, "Ablations: accuracy with one setting changed", out, abl.get("simulation", False))


def drift_timeline(timeline: list[dict[str, Any]], shift_at: int, psi_threshold: float, out: Path,
                   simulation: bool) -> Path:
    """PSI of each monitored feature over time, with the alert threshold and the start of the traffic shift."""
    features = list(timeline[0]["features"]) if timeline else []
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    xs = [t["requests"] for t in timeline]
    for i, f in enumerate(features):
        ys = [t["features"][f]["psi"] for t in timeline]
        ax.plot(xs, ys, color=SERIES[i % len(SERIES)], linewidth=2, marker="o", markersize=5, label=f)
        ax.annotate(f, (xs[-1], ys[-1]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8)
    ax.axhline(psi_threshold, color=INK_2, linestyle="--", linewidth=1)
    ax.annotate(f"alert: PSI > {psi_threshold:g}", (0, psi_threshold), xycoords=("axes fraction", "data"),
                xytext=(4, 4), textcoords="offset points", fontsize=8, color=INK_2)
    ax.axvline(shift_at, color=AXIS, linewidth=1)
    ax.annotate("traffic shift starts", (shift_at, 1), xycoords=("data", "axes fraction"), xytext=(4, -12),
                textcoords="offset points", fontsize=8, color=INK_2)
    ax.set_xlabel("Requests served")
    ax.set_ylabel("Population stability index (PSI)")
    ax.set_ylim(bottom=0)
    ax.set_title("Input and output drift of the served model")
    if len(features) > 1:
        ax.legend(loc="upper left", fontsize=8)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _stamp(fig, simulation)
    return _save(fig, out)
