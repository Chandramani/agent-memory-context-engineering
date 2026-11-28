"""Search an agent can call to pull the right material into its context.

- `LexicalIndex`: BM25 keyword search. Exact on names, codes and rare words.
- `SemanticIndex`: cosine similarity over embeddings from a function you supply.
  Finds paraphrases that share no words with the query.
- `fuse`: reciprocal rank fusion, which combines rankings without needing their
  scores to be comparable. Lexical + semantic fused is hybrid search.
- `where`: a metadata filter applied before ranking (structured retrieval).
- `evaluate`: precision and recall at k over labelled queries.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Callable, Sequence

from .memory import _STOPWORDS

Embed = Callable[[str], Sequence[float]]


def tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOPWORDS]


def chunk(text: str, max_words: int = 120, overlap: int = 20) -> list[str]:
    """Split text into overlapping word windows, so a fact on a boundary isn't cut in two."""
    if not 0 <= overlap < max_words:
        raise ValueError("overlap must be at least 0 and smaller than max_words")
    words = text.split()
    if len(words) <= max_words:
        return [" ".join(words)] if words else []
    step = max_words - overlap
    return [" ".join(words[start:start + max_words])
            for start in range(0, len(words) - overlap, step)]


def _matches(metadata: dict, where: dict | None) -> bool:
    return not where or all(metadata.get(key) == value for key, value in where.items())


class LexicalIndex:
    """BM25 over an in-memory collection."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self._docs: dict[str, dict] = {}

    def add(self, doc_id: str, text: str, metadata: dict | None = None) -> None:
        self._docs[doc_id] = {"id": doc_id, "text": text, "metadata": metadata or {},
                              "counts": Counter(tokens(text))}

    def search(self, query: str, limit: int = 5, where: dict | None = None) -> list[dict]:
        docs = [d for d in self._docs.values() if _matches(d["metadata"], where)]
        if not docs:
            return []
        average = sum(sum(d["counts"].values()) for d in docs) / len(docs) or 1.0
        scores: dict[str, float] = {}
        for term in set(tokens(query)):
            containing = [d for d in docs if term in d["counts"]]
            if not containing:
                continue
            idf = math.log(1 + (len(docs) - len(containing) + 0.5) / (len(containing) + 0.5))
            for d in containing:
                tf, length = d["counts"][term], sum(d["counts"].values())
                scores[d["id"]] = scores.get(d["id"], 0.0) + idf * tf * (self.k1 + 1) / (
                    tf + self.k1 * (1 - self.b + self.b * length / average))
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]
        return [_result(self._docs[doc_id], score) for doc_id, score in ranked]


class SemanticIndex:
    """Cosine similarity over embeddings. Bring your own embedding function."""

    def __init__(self, embed: Embed):
        self.embed = embed
        self._docs: dict[str, dict] = {}

    def add(self, doc_id: str, text: str, metadata: dict | None = None) -> None:
        self._docs[doc_id] = {"id": doc_id, "text": text, "metadata": metadata or {},
                              "vector": list(self.embed(text))}

    def search(self, query: str, limit: int = 5, where: dict | None = None,
               min_score: float = 0.0) -> list[dict]:
        target = list(self.embed(query))
        scored = [(_cosine(target, d["vector"]), d) for d in self._docs.values()
                  if _matches(d["metadata"], where)]
        scored = [(s, d) for s, d in scored if s > min_score]
        scored.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
        return [_result(d, s) for s, d in scored[:limit]]


def _result(doc: dict, score: float) -> dict:
    return {"id": doc["id"], "text": doc["text"], "metadata": doc["metadata"],
            "score": round(score, 4)}


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


def fuse(rankings: list[list[str]], limit: int = 5, k: int = 60) -> list[str]:
    """Reciprocal rank fusion: each list gives a document 1 / (k + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return [doc_id for doc_id, _ in sorted(scores.items(), key=lambda i: (-i[1], i[0]))[:limit]]


def hybrid_search(lexical: LexicalIndex, semantic: SemanticIndex, query: str,
                  limit: int = 5, where: dict | None = None) -> list[str]:
    """Document ids from both indexes, fused."""
    pool = limit * 3
    return fuse([[r["id"] for r in lexical.search(query, pool, where)],
                 [r["id"] for r in semantic.search(query, pool, where)]], limit)


def precision_recall(retrieved: list[str], relevant: set[str]) -> dict:
    hits = len(set(retrieved) & relevant)
    return {"precision": hits / len(retrieved) if retrieved else 0.0,
            "recall": hits / len(relevant) if relevant else 0.0}


def evaluate(search: Callable[[str], list[str]], cases: list[dict]) -> dict:
    """Average precision and recall. Each case is {"query": str, "relevant": [ids]}."""
    if not cases:
        raise ValueError("No cases to evaluate.")
    rows = [precision_recall(search(case["query"]), set(case["relevant"])) for case in cases]
    return {"cases": len(rows),
            "precision": sum(r["precision"] for r in rows) / len(rows),
            "recall": sum(r["recall"] for r in rows) / len(rows)}
