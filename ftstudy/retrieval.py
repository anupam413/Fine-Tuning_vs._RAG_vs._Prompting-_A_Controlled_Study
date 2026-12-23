"""Retrieval for the RAG arms: BM25, dense (hashing or sentence-transformers embeddings) and hybrid (RRF)."""

from __future__ import annotations

import math
import re
import zlib
from collections import Counter
from dataclasses import dataclass

import numpy as np

from ftstudy.config import RetrievalConfig
from ftstudy.data.dataset import Doc

STOP = frozenset("a an the of to in on for and or is are was were be by with as at from that this it its what which "
                 "who how when does do did can into than then there these those about me my i you your".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lens = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg = float(self.lens.mean()) if len(self.lens) else 0.0
        df = Counter(term for d in self.docs for term in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.docs))
        for t in set(tokenize(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            tf = np.array([d.get(t, 0) for d in self.docs], dtype=float)
            out += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lens / max(self.avg, 1e-9)))
        return out


class HashingEmbedder:
    """Deterministic, offline embeddings: hashed word unigrams and character trigrams, L2-normalized."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            low = text.lower()
            feats = tokenize(low) + [low[j: j + 3] for j in range(max(0, len(low) - 2))]
            for f in feats:
                h = zlib.crc32(f.encode("utf-8"))
                out[i, h % self.dim] += 1.0 if h & 1 else -1.0
            norm = np.linalg.norm(out[i])
            if norm:
                out[i] /= norm
        return out


class STEmbedder:
    def __init__(self, model: str):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.model = SentenceTransformer(model)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)


@dataclass
class Hit:
    doc: Doc
    score: float


class Retriever:
    def __init__(self, docs: list[Doc], cfg: RetrievalConfig):
        self.docs, self.cfg = docs, cfg
        texts = [f"{d.title}. {d.text}" for d in docs]
        self.bm25 = BM25(texts)
        self.embedder = STEmbedder(cfg.st_model) if cfg.embedder == "sentence-transformers" else HashingEmbedder()
        self.vectors = self.embedder.embed(texts) if docs else np.zeros((0, 1))

    def search(self, query: str, top_k: int | None = None, method: str | None = None) -> list[Hit]:
        k, method = top_k or self.cfg.top_k, method or self.cfg.method
        if not self.docs or k <= 0:
            return []
        bm = self.bm25.scores(query)
        dense = self.vectors @ self.embedder.embed([query])[0]
        if method == "bm25":
            order, scores = np.argsort(-bm, kind="stable"), bm
        elif method == "dense":
            order, scores = np.argsort(-dense, kind="stable"), dense
        else:  # reciprocal rank fusion of both rankings
            fused = np.zeros(len(self.docs))
            for ranking in (np.argsort(-bm, kind="stable"), np.argsort(-dense, kind="stable")):
                fused[ranking] += 1.0 / (self.cfg.rrf_k + np.arange(1, len(ranking) + 1))
            order, scores = np.argsort(-fused, kind="stable"), fused
        return [Hit(self.docs[i], float(scores[i])) for i in order[:k]]

    def max_similarity(self, query: str) -> float:
        """Cosine similarity of the query to its closest document: a cheap in-domain signal for drift checks."""
        return float((self.vectors @ self.embedder.embed([query])[0]).max()) if self.docs else 0.0
