"""Serve one arm of the study (default: the fine-tuned model with retrieval) behind FastAPI, with drift monitoring.

    POST /v1/answer  {"question": "..."} -> answer, sources, latency
    GET  /v1/drift   KS / PSI / embedding drift of the last window vs. the reference set
    GET  /metrics    Prometheus: requests, latency, abstentions, PSI per feature, alert flag
    GET  /healthz

At startup a reference sample of normal questions is answered once to record what "normal" inputs and
outputs look like; with a real model on CPU this takes a minute or two.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from ftstudy.config import StudyConfig
from ftstudy.data.dataset import load_or_build
from ftstudy.evaluate import abstained
from ftstudy.models.base import make_generator
from ftstudy.prompts import build_messages, pick_shots
from ftstudy.retrieval import HashingEmbedder, Retriever
from ftstudy.serve.drift import DriftMonitor, sample, traffic_pool
from ftstudy.train_lora import adapter_path, train


class AnswerRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class Service:
    def __init__(self, cfg: StudyConfig, adapter_dir: Path | None = None):
        self.cfg = cfg
        self.ds = load_or_build(cfg)
        self.arm = cfg.arm(cfg.serve.arm)
        self.retriever = Retriever(self.ds.docs, cfg.retrieval.model_copy(update=self.arm.retrieval))
        adapter = None
        if self.arm.kind in ("ft", "ft_rag"):
            adapter = adapter_dir or (adapter_path(cfg) if (adapter_path(cfg) / "train_info.json").exists()
                                      else train(cfg, self.ds)[0])
        self.gen = make_generator(cfg, self.ds, adapter)
        self.shots = pick_shots(self.ds.split("train"), self.arm.shots, cfg.data.seed) \
            if self.arm.kind == "few_shot" else []
        self.embedder = HashingEmbedder()
        self.lock = threading.Lock()
        self.registry = CollectorRegistry()
        self.m_requests = Counter("ftstudy_requests_total", "Answered questions", registry=self.registry)
        self.m_abstain = Counter("ftstudy_abstentions_total", "Answers that were 'unknown'", registry=self.registry)
        self.m_latency = Histogram("ftstudy_request_latency_seconds", "Answer latency", registry=self.registry)
        self.m_psi = Gauge("ftstudy_drift_psi", "PSI of a monitored feature", ["feature"], registry=self.registry)
        self.m_alert = Gauge("ftstudy_drift_alert", "1 if any drift test fires", registry=self.registry)
        ref_questions = sample(traffic_pool(self.ds), cfg.serve.drift.reference_size, seed=1)
        ref_rows = [self.answer(q, record=False)["features"] for q in ref_questions]
        self.monitor = DriftMonitor(ref_rows, self.embedder.embed(ref_questions), cfg.serve.drift)

    def answer(self, question: str, record: bool = True) -> dict[str, Any]:
        t0 = time.perf_counter()
        hits = self.retriever.search(question) if self.arm.kind in ("rag", "ft_rag") else []
        msgs = build_messages(question, [h.doc for h in hits] if self.arm.kind in ("rag", "ft_rag") else None,
                              self.shots)
        with self.lock:  # one generation at a time: the model is not thread-safe
            text = self.gen.generate([msgs])[0]
        latency = time.perf_counter() - t0
        features = {"question_words": float(len(question.split())),
                    "kb_similarity": self.retriever.max_similarity(question),
                    "answer_words": float(len(text.split())), "abstained": float(abstained(text))}
        if record:
            self.monitor.observe(features, self.embedder.embed([question])[0])
            self.m_requests.inc()
            self.m_latency.observe(latency)
            if features["abstained"]:
                self.m_abstain.inc()
            if self.monitor.total % 10 == 0:
                self.refresh_gauges()
        return {"answer": text, "arm": self.arm.name, "sources": [h.doc.title for h in hits],
                "latency_s": round(latency, 4), "features": features}

    def refresh_gauges(self) -> dict[str, Any]:
        rep = self.monitor.report()
        for f, v in rep.get("features", {}).items():
            self.m_psi.labels(feature=f).set(v["psi"])
        self.m_alert.set(1.0 if rep.get("alert") else 0.0)
        return rep


def create_app(cfg: StudyConfig, adapter_dir: Path | None = None) -> FastAPI:
    svc = Service(cfg, adapter_dir)
    app = FastAPI(title="ftstudy served model", version="0.1.0")
    app.state.service = svc

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"status": "ok", "arm": svc.arm.name, "model": svc.gen.name, "simulation": cfg.simulation}

    @app.post("/v1/answer")
    def answer(req: AnswerRequest) -> dict[str, Any]:
        out = svc.answer(req.question)
        out.pop("features")
        return out

    @app.get("/v1/drift")
    def drift() -> dict[str, Any]:
        return svc.refresh_gauges()

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        return generate_latest(svc.registry).decode()

    return app
