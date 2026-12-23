from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from ftstudy.config import DriftConfig
from ftstudy.serve.app import create_app
from ftstudy.serve.drift import DriftMonitor, ks_2samp, psi
from ftstudy.serve.simulate import run_drift_simulation


def test_ks_and_psi():
    rng = np.random.default_rng(0)
    a, same, shifted = rng.normal(0, 1, 400), rng.normal(0, 1, 200), rng.normal(1.0, 1, 200)
    assert ks_2samp(a, same)[1] > 0.05 and ks_2samp(a, shifted)[1] < 1e-6
    assert psi(a, same) < 0.1 and psi(a, shifted) > 0.2
    assert psi(np.array([0] * 90 + [1] * 10), np.array([0] * 50 + [1] * 50), binary=True) > 0.2


def test_monitor_flags_shift_but_not_noise():
    rng = np.random.default_rng(1)

    def rows(mu, n):
        return [{"question_words": float(w), "kb_similarity": float(s), "answer_words": 2.0, "abstained": 0.0}
                for w, s in zip(rng.normal(10 + mu, 2, n), rng.normal(0.5 - mu / 20, 0.05, n), strict=True)]

    center = np.ones(16)  # real text embeddings share a common direction; pure noise would have none
    mon = DriftMonitor(rows(0, 200), rng.normal(center, 1, size=(200, 16)), DriftConfig(window=100))
    for r, e in zip(rows(0, 100), rng.normal(center, 1, size=(100, 16)), strict=True):
        mon.observe(r, e)
    assert mon.report()["ready"] and not mon.report()["features"]["question_words"]["drift"]
    shifted = np.r_[np.full(8, 2.0), np.zeros(8)]  # a different topic: a different direction
    for r, e in zip(rows(6, 100), rng.normal(shifted, 1, size=(100, 16)), strict=True):
        mon.observe(r, e)
    rep = mon.report()
    assert rep["alert"] and rep["features"]["question_words"]["drift"] and rep["embedding"]["drift"]


def test_service_endpoints(cfg):
    with TestClient(create_app(cfg)) as client:
        assert client.get("/healthz").json()["simulation"] is True
        company = client.app.state.service.ds.split("test_unseen")[0]
        r = client.post("/v1/answer", json={"question": company.question})
        body = r.json()
        assert r.status_code == 200 and body["arm"] == "ft_rag" and body["sources"]
        assert client.post("/v1/answer", json={"question": ""}).status_code == 422
        assert not client.get("/v1/drift").json()["ready"]  # the window is not full yet
        assert "ftstudy_requests_total" in client.get("/metrics").text


def test_drift_simulation_detects_the_shift(cfg):
    cfg.serve.drift.window = 60
    run_dir = run_drift_simulation(cfg, run_id="d", n_in=120, n_shift=120, step=20)
    import json

    res = json.loads((run_dir / "drift.json").read_text(encoding="utf-8"))
    assert res["detected_at"] is not None and res["detection_delay"] <= 80
    assert res["false_alerts_before_shift"] <= 1
    assert (run_dir / "drift.png").exists() and "SIMULATION" in (run_dir / "report.md").read_text(encoding="utf-8")
