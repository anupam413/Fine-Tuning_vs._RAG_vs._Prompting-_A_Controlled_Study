"""Statistics for comparing arms on the same questions.

  bootstrap_ci      95% percentile bootstrap interval of a mean (accuracy)
  paired_diff_ci    bootstrap interval of the accuracy difference between two arms, resampling questions jointly
  mcnemar           exact McNemar test on paired correct/incorrect outcomes (the right test for two classifiers
                    evaluated on the same items)
  holm              Holm-Bonferroni adjustment across all the pairwise tests of a split
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any

import numpy as np


def bootstrap_ci(values: list[float], n_boot: int = 2000,
                 seed: int = 0) -> tuple[float | None, float | None, float | None]:
    if not values:
        return None, None, None
    a = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = a[rng.integers(0, len(a), size=(n_boot, len(a)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(a.mean()), 4), round(float(lo), 4), round(float(hi), 4)


def paired_diff_ci(a: list[float], b: list[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    diffs = x[idx].mean(axis=1) - y[idx].mean(axis=1)
    return round(float(x.mean() - y.mean()), 4), round(float(np.percentile(diffs, 2.5)), 4), \
        round(float(np.percentile(diffs, 97.5)), 4)


def mcnemar(a: list[bool], b: list[bool]) -> dict[str, float | int]:
    """Exact two-sided McNemar test. b01 = a wrong & b right, b10 = a right & b wrong."""
    b01 = sum(1 for x, y in zip(a, b, strict=True) if not x and y)
    b10 = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    n = b01 + b10
    if n == 0:
        return {"b01": 0, "b10": 0, "p": 1.0}
    k = min(b01, b10)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    return {"b01": b01, "b10": b10, "p": p}


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    order = sorted(pvalues, key=pvalues.get)
    m, adjusted, running = len(order), {}, 0.0
    for i, key in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvalues[key]))
        adjusted[key] = running
    return adjusted


def pairwise(records_by_arm: dict[str, list[dict[str, Any]]], split: str, n_boot: int = 2000) -> list[dict[str, Any]]:
    """All pairs of arms on one split: accuracy difference with CI, McNemar p, Holm-adjusted p."""
    outcome = {arm: {r["id"]: bool(r["correct"]) for r in rs if r["split"] == split}
               for arm, rs in records_by_arm.items()}
    rows, pvals = [], {}
    for a, b in combinations(outcome, 2):
        ids = sorted(set(outcome[a]) & set(outcome[b]))
        if not ids:
            continue
        xa, xb = [outcome[a][i] for i in ids], [outcome[b][i] for i in ids]
        diff, lo, hi = paired_diff_ci([float(v) for v in xa], [float(v) for v in xb], n_boot)
        test = mcnemar(xa, xb)
        key = f"{a} vs {b}"
        pvals[key] = float(test["p"])
        rows.append({"pair": key, "a": a, "b": b, "n": len(ids), "diff": diff, "ci95": [lo, hi], **test})
    adj = holm(pvals)
    for r in rows:
        r["p_holm"] = adj[r["pair"]]
        r["significant"] = r["p_holm"] < 0.05
    return rows
