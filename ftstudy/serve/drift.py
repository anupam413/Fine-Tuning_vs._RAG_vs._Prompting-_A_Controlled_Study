"""Drift monitoring for the served model: compare a sliding window of recent requests with a reference set.

Features per request
  question_words  input length
  kb_similarity   cosine similarity of the question to its closest knowledge-base document (in-domain signal)
  answer_words    output length
  abstained       1 if the model said "unknown"
Tests
  KS              two-sample Kolmogorov-Smirnov test on each continuous feature (alert if p < ks_alpha)
  PSI             population stability index on 5 reference-quantile bins (alert if PSI > psi_threshold;
                  rule of thumb: < 0.1 stable, 0.1-0.2 moderate, > 0.2 significant shift)
  embedding       cosine distance between the window's mean question embedding and the reference mean, against
                  the 99th percentile of the same distance under no drift (bootstrapped from the reference)
Tests run on full windows only.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from ftstudy.config import DriftConfig

FEATURES = ["question_words", "kb_similarity", "answer_words", "abstained"]
BINARY = {"abstained"}
TRAFFIC_SPLITS = ("val", "test_seen", "test_unseen", "test_compose")


def traffic_pool(ds: Any) -> list[str]:
    """Questions that represent normal traffic. The reference set and the simulated normal traffic are two
    independent samples from this pool, so before a shift both come from the same distribution."""
    return [it.question for s in TRAFFIC_SPLITS for it in ds.split(s)]


def sample(pool: list[str], n: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    return [pool[i] for i in rng.integers(0, len(pool), size=n)]


def kolmogorov_sf(x: float) -> float:
    if x <= 0:
        return 1.0
    k = np.arange(1, 101)
    return float(np.clip(2 * np.sum((-1.0) ** (k - 1) * np.exp(-2 * k**2 * x**2)), 0.0, 1.0))


def ks_2samp(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    a, b = np.sort(a), np.sort(b)
    both = np.concatenate([a, b])
    d = float(np.max(np.abs(np.searchsorted(a, both, side="right") / len(a)
                            - np.searchsorted(b, both, side="right") / len(b))))
    en = np.sqrt(len(a) * len(b) / (len(a) + len(b)))
    return d, kolmogorov_sf((en + 0.12 + 0.11 / en) * d)


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 5, binary: bool = False) -> float:
    """Five bins by default: with windows of ~100 requests, the expected PSI of pure sampling noise is
    about (bins - 1) x (1/n_ref + 1/n_cur), which at 10 bins already approaches the 0.2 alert level."""
    if binary:
        p_ref = np.array([np.mean(ref == 0), np.mean(ref == 1)])
        p_cur = np.array([np.mean(cur == 0), np.mean(cur == 1)])
    else:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        if len(edges) < 3:
            edges = np.array([-np.inf, float(np.median(ref)), np.inf])
        p_ref = np.histogram(ref, edges)[0] / len(ref)
        p_cur = np.histogram(cur, edges)[0] / len(cur)
    p_ref, p_cur = np.clip(p_ref, 1e-4, None), np.clip(p_cur, 1e-4, None)
    return float(np.sum((p_cur - p_ref) * np.log(p_cur / p_ref)))


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n else v


class DriftMonitor:
    def __init__(self, reference: list[dict[str, float]], reference_emb: np.ndarray, cfg: DriftConfig, seed: int = 0):
        self.cfg = cfg
        self.ref = {f: np.array([r[f] for r in reference], dtype=float) for f in FEATURES}
        self.ref_emb = np.asarray(reference_emb, dtype=float)
        self.centroid = _unit(self.ref_emb.mean(axis=0))
        # Null distribution of the centroid distance: an independent window of `window` requests vs. the
        # reference, both drawn from the reference population. Resampling both sides captures the sampling error
        # of the reference itself, which comparing against the fixed reference centroid would ignore.
        rng = np.random.default_rng(seed)
        n_ref = len(self.ref_emb)
        null = [1 - float(_unit(self.ref_emb[rng.integers(0, n_ref, cfg.window)].mean(axis=0))
                          @ _unit(self.ref_emb[rng.integers(0, n_ref, n_ref)].mean(axis=0))) for _ in range(500)]
        self.emb_threshold = float(np.percentile(null, 99))
        self.rows: deque[dict[str, float]] = deque(maxlen=cfg.window)
        self.embs: deque[np.ndarray] = deque(maxlen=cfg.window)
        self.total = 0

    def observe(self, row: dict[str, float], emb: np.ndarray) -> None:
        self.rows.append(row)
        self.embs.append(np.asarray(emb, dtype=float))
        self.total += 1

    def report(self) -> dict[str, Any]:
        n = len(self.rows)
        base = {"requests": self.total, "window": n, "reference": len(self.ref["abstained"])}
        if n < self.cfg.window:  # compare full windows only: partial windows are too noisy and raise false alerts
            return {**base, "ready": False, "alert": False, "features": {}, "embedding": None}
        feats = {}
        for f in FEATURES:
            cur = np.array([r[f] for r in self.rows], dtype=float)
            value_psi = psi(self.ref[f], cur, binary=f in BINARY)
            stat, p = (None, None) if f in BINARY else ks_2samp(self.ref[f], cur)
            drift = value_psi > self.cfg.psi_threshold or (p is not None and p < self.cfg.ks_alpha)
            feats[f] = {"psi": round(value_psi, 4), "ks_stat": None if stat is None else round(stat, 4),
                        "ks_p": None if p is None else round(p, 6), "ref_mean": round(float(self.ref[f].mean()), 4),
                        "cur_mean": round(float(cur.mean()), 4), "drift": bool(drift)}
        dist = 1 - float(_unit(np.mean(np.stack(self.embs), axis=0)) @ self.centroid)
        emb = {"centroid_distance": round(dist, 5), "threshold": round(self.emb_threshold, 5),
               "drift": dist > self.emb_threshold}
        return {**base, "ready": True, "features": feats, "embedding": emb,
                "alert": any(v["drift"] for v in feats.values()) or emb["drift"]}
