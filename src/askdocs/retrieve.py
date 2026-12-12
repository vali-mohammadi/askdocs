"""Four retrievers behind one interface: BM25, embeddings, hybrid, hybrid with a reranker."""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from collections.abc import Sequence
from typing import Protocol

import numpy as np

TOKEN = re.compile(r"[a-z0-9]+")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEVICE = os.environ.get("ASKDOCS_DEVICE")  # for example "cpu"; unset lets torch choose


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[int]:
        """Indices of the best k passages, best first."""
        ...


class BM25:
    """Okapi BM25 with the Lucene form of idf, which never goes negative."""

    def __init__(self, texts: Sequence[str], k1: float = 1.2, b: float = 0.75) -> None:
        self.n = len(texts)
        self.k1 = k1
        docs = [Counter(tokenize(t)) for t in texts]
        lengths = np.array([sum(d.values()) for d in docs], dtype=np.float64)
        mean = lengths.mean() if self.n and lengths.sum() else 1.0
        self.norm = k1 * (1 - b + b * lengths / mean)
        postings: dict[str, tuple[list[int], list[int]]] = {}
        for i, doc in enumerate(docs):
            for term, tf in doc.items():
                ids, tfs = postings.setdefault(term, ([], []))
                ids.append(i)
                tfs.append(tf)
        self.postings = {
            term: (np.array(ids), np.array(tfs, dtype=np.float64))
            for term, (ids, tfs) in postings.items()
        }

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(self.n)
        for term in set(tokenize(query)):
            if term not in self.postings:
                continue
            ids, tf = self.postings[term]
            idf = math.log(1 + (self.n - len(ids) + 0.5) / (len(ids) + 0.5))
            out[ids] += idf * tf * (self.k1 + 1) / (tf + self.norm[ids])
        return out

    def search(self, query: str, k: int) -> list[int]:
        return top(self.scores(query), k)


def top(scores: np.ndarray, k: int) -> list[int]:
    """Best k indices. Ties go to the lower index, so results do not depend on sort internals."""
    order = np.lexsort((np.arange(len(scores)), -scores))
    return [int(i) for i in order[:k]]


class Embedder(Protocol):
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """One unit-length row per text."""
        ...


class SentenceTransformerEmbedder:
    def __init__(self, name: str = EMBED_MODEL) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(name, device=DEVICE)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return self.model.encode(
            list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False
        )


class Embedding:
    """Cosine similarity over a plain numpy matrix. A few thousand passages need no database."""

    def __init__(
        self, texts: Sequence[str], embedder: Embedder, matrix: np.ndarray | None = None
    ) -> None:
        self.embedder = embedder
        self.matrix = embedder.encode(texts) if matrix is None else matrix
        self.memo: dict[str, np.ndarray] = {}

    def warm(self, queries: Sequence[str]) -> None:
        """Encode many queries in one batch, which is much faster than one at a time."""
        new = [q for q in dict.fromkeys(queries) if q not in self.memo]
        if new:
            self.memo.update(zip(new, self.embedder.encode(new), strict=True))

    def scores(self, query: str) -> np.ndarray:
        self.warm([query])
        return self.matrix @ self.memo[query]

    def search(self, query: str, k: int) -> list[int]:
        return top(self.scores(query), k)


def warm(retriever: Retriever, queries: Sequence[str]) -> None:
    """Let a retriever prepare a batch of queries at once, if it knows how."""
    if hasattr(retriever, "warm"):
        retriever.warm(queries)


def rrf(rankings: Sequence[Sequence[int]], k: int, c: int = 60) -> list[int]:
    """Reciprocal rank fusion (Cormack et al. 2009): score = sum of 1 / (c + rank)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, index in enumerate(ranking, start=1):
            scores[index] = scores.get(index, 0.0) + 1.0 / (c + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))[:k]


class Hybrid:
    def __init__(self, parts: Sequence[Retriever], depth: int = 100, c: int = 60) -> None:
        self.parts = parts
        self.depth = depth
        self.c = c

    def warm(self, queries: Sequence[str]) -> None:
        for part in self.parts:
            warm(part, queries)

    def search(self, query: str, k: int) -> list[int]:
        return rrf([p.search(query, self.depth) for p in self.parts], k, self.c)


class Scorer(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> Sequence[float]: ...


class CrossEncoderScorer:
    def __init__(self, name: str = RERANK_MODEL) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(name, device=DEVICE)

    def score(self, query: str, texts: Sequence[str]) -> Sequence[float]:
        return self.model.predict([(query, t) for t in texts], show_progress_bar=False)


class Rerank:
    """Take the first `depth` results of another retriever and reorder them with a scorer
    that reads the question and the passage together."""

    def __init__(
        self, base: Retriever, texts: Sequence[str], scorer: Scorer, depth: int = 20
    ) -> None:
        self.base = base
        self.texts = texts
        self.scorer = scorer
        self.depth = depth

    def warm(self, queries: Sequence[str]) -> None:
        warm(self.base, queries)

    def search(self, query: str, k: int) -> list[int]:
        candidates = self.base.search(query, max(self.depth, k))
        head = candidates[: self.depth]
        scores = np.asarray(self.scorer.score(query, [self.texts[i] for i in head]), dtype=float)
        order = np.lexsort((np.arange(len(head)), -scores))
        return ([head[i] for i in order] + candidates[self.depth :])[:k]


def build(
    texts: Sequence[str],
    names: Sequence[str],
    embedder: Embedder | None = None,
    scorer: Scorer | None = None,
    k1: float = 1.2,
    b: float = 0.75,
    rerank_depth: int = 20,
    matrix: np.ndarray | None = None,
) -> dict[str, Retriever]:
    """Build the named retrievers over one list of texts, sharing the parts they have in common."""
    out: dict[str, Retriever] = {}
    wanted = set(names)
    if wanted & {"bm25", "hybrid", "hybrid+rerank"}:
        out["bm25"] = BM25(texts, k1, b)
    if wanted & {"embedding", "hybrid", "hybrid+rerank"}:
        if embedder is None:
            raise RuntimeError("this retriever needs the embedding model: uv sync --extra embed")
        out["embedding"] = Embedding(texts, embedder, matrix)
    if wanted & {"hybrid", "hybrid+rerank"}:
        out["hybrid"] = Hybrid([out["bm25"], out["embedding"]])
    if "hybrid+rerank" in wanted:
        if scorer is None:
            raise RuntimeError("the reranker needs its model: uv sync --extra embed")
        out["hybrid+rerank"] = Rerank(out["hybrid"], texts, scorer, rerank_depth)
    return {name: out[name] for name in names}
