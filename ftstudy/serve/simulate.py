"""Traffic simulator: in-distribution questions first, then a shift (off-topic questions and chatty rewrites),
checking /v1/drift every `step` requests. Measures how fast drift is detected and whether it fires falsely
before the shift. Works in-process (default) or against a running server (--url)."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import httpx

from ftstudy.config import StudyConfig
from ftstudy.data.dataset import load_or_build
from ftstudy.serve.drift import sample, traffic_pool

OFF_TOPIC = [
    "What is the capital of Australia?", "How do I bake sourdough bread at home?", "Who painted the Mona Lisa?",
    "What is the boiling point of water in Fahrenheit?", "Can you recommend a good science fiction novel?",
    "How many players are on a football team?", "What causes the seasons on Earth?",
    "Translate 'good morning' into Spanish.", "What is the square root of 144?", "Who wrote Pride and Prejudice?",
    "How do vaccines train the immune system?", "What is a good stretching routine for runners?",
    "Explain how a bicycle gear system works.", "What is the tallest mountain in Africa?",
    "How should I prepare for a job interview?", "Why is the sky blue?", "What does a mortgage broker do?",
    "Suggest a name for a golden retriever puppy.", "How long should I boil an egg?",
    "What is the difference between weather and climate?",
]


def chatty(question: str) -> str:
    return (f"Hi there! Quick question for a report I am writing this week, sorry if it is obvious: "
            f"{question[0].lower()}{question[1:]} Thanks a lot in advance, really appreciate it!")


def traffic(cfg: StudyConfig, n_in: int, n_shift: int, seed: int = 2) -> list[str]:
    """Normal traffic is a fresh sample from the same pool as the server's reference set (seed 1); the shift
    alternates off-topic questions and chatty rewrites of normal ones."""
    pool = traffic_pool(load_or_build(cfg))
    rng = random.Random(seed)
    normal = sample(pool, n_in + n_shift, seed)
    shifted = [rng.choice(OFF_TOPIC) if i % 2 == 0 else chatty(normal[n_in + i]) for i in range(n_shift)]
    return normal[:n_in] + shifted


def simulate(cfg: StudyConfig, client: Any, n_in: int = 200, n_shift: int = 200, step: int = 25) -> dict[str, Any]:
    timeline = []
    for i, q in enumerate(traffic(cfg, n_in, n_shift), start=1):
        r = client.post("/v1/answer", json={"question": q})
        r.raise_for_status()
        if i % step == 0:
            rep = client.get("/v1/drift").json()
            if rep.get("ready"):
                timeline.append(rep)
    false_alerts = sum(1 for t in timeline if t["alert"] and t["requests"] <= n_in)
    detected = next((t["requests"] for t in timeline if t["alert"] and t["requests"] > n_in), None)
    return {"n_in": n_in, "n_shift": n_shift, "step": step, "shift_at": n_in, "timeline": timeline,
            "false_alerts_before_shift": false_alerts,
            "checks_before_shift": sum(t["requests"] <= n_in for t in timeline),
            "detected_at": detected, "detection_delay": None if detected is None else detected - n_in}


def run_drift_simulation(cfg: StudyConfig, run_id: str | None = None, url: str | None = None,
                         n_in: int = 200, n_shift: int = 200, step: int = 25) -> Path:
    run_id = run_id or "drift-" + time.strftime("%Y%m%d-%H%M%S")
    run_dir = cfg.path(cfg.output_dir, run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    if url:
        with httpx.Client(base_url=url, timeout=300) as client:
            res = simulate(cfg, client, n_in, n_shift, step)
    else:
        from fastapi.testclient import TestClient

        from ftstudy.serve.app import create_app

        with TestClient(create_app(cfg)) as client:
            res = simulate(cfg, client, n_in, n_shift, step)
    res.update({"run_id": run_id, "simulation": cfg.simulation, "psi_threshold": cfg.serve.drift.psi_threshold,
                "window": cfg.serve.drift.window, "arm": cfg.serve.arm})
    (run_dir / "drift.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    from ftstudy import charts

    if res["timeline"]:
        charts.drift_timeline(res["timeline"], n_in, cfg.serve.drift.psi_threshold, run_dir / "drift.png",
                              cfg.simulation)
    last_before = next((t for t in reversed(res["timeline"]) if t["requests"] <= n_in), None)
    last = res["timeline"][-1] if res["timeline"] else None
    lines = [f"# Drift simulation `{run_id}`", ""]
    if cfg.simulation:
        lines += ["> **SIMULATION.** Served model = offline mock; the drift statistics are real computations on "
                  "simulated traffic and answers.", ""]
    lines += [f"Served arm `{cfg.serve.arm}`. {n_in} in-distribution questions, then {n_shift} shifted ones "
              f"(off-topic questions and chatty rewrites). Window {cfg.serve.drift.window} requests, checked every "
              f"{step}.", "", "![Drift over time](drift.png)", "",
              f"- False alerts before the shift: **{res['false_alerts_before_shift']}** of "
              f"{res['checks_before_shift']} checks",
              f"- Shift detected after: **{res['detection_delay']}** requests" if res["detected_at"] else
              "- Shift not detected", ""]
    if last_before and last:
        lines += ["| Feature | Reference mean | Before shift | After shift | PSI after | KS p after |",
                  "|---|---:|---:|---:|---:|---:|"]
        for f, v in last["features"].items():
            lines.append(f"| {f} | {v['ref_mean']} | {last_before['features'][f]['cur_mean']} | {v['cur_mean']} | "
                         f"{v['psi']} | {v['ks_p'] if v['ks_p'] is not None else 'n/a'} |")
        lines += ["", f"Embedding centroid distance after the shift: {last['embedding']['centroid_distance']} "
                  f"(threshold {last['embedding']['threshold']})."]
    (run_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return run_dir
