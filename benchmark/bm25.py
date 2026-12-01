"""
Dependency-free Okapi BM25 lexical retriever.

The project design plan (Phase 1) requires a true lexical baseline (V1 = BM25) in addition
to dense and hybrid retrieval, because a weak baseline (dense-only, no lexical floor)
inflates graph wins — BM25 alone has beaten several graph frameworks on multi-hop QA.
This is a self-contained BM25 (no rank_bm25 dependency) built over the chunk corpus pulled
from the vector store, so it returns the same record shape as the other retrievers.
"""

import math
import re
from collections import Counter
from typing import Any, Dict, List

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


class BM25Index:
    """Okapi BM25 over a fixed set of chunk documents.

    Each "document" is one chunk dict with at least ``content``; the full dict is returned
    (with an added ``score``) so downstream context-building and recall@k work unchanged.
    """

    def __init__(self, chunks: List[Dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.chunks = list(chunks)
        self.doc_tokens: List[List[str]] = [_tokenize(c.get("content", "")) for c in self.chunks]
        self.doc_len = [len(toks) for toks in self.doc_tokens]
        self.N = len(self.chunks)
        self.avgdl = (sum(self.doc_len) / self.N) if self.N else 0.0

        # Document frequency per term, and per-doc term frequencies.
        self.df: Counter = Counter()
        self.tf: List[Counter] = []
        for toks in self.doc_tokens:
            counts = Counter(toks)
            self.tf.append(counts)
            for term in counts:
                self.df[term] += 1

        # Precompute idf with the BM25 (+0.5) smoothing, floored at 0 so very common
        # terms cannot drag scores negative.
        self.idf: Dict[str, float] = {}
        for term, df in self.df.items():
            self.idf[term] = max(0.0, math.log((self.N - df + 0.5) / (df + 0.5) + 1.0))

    def search(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        if self.N == 0:
            return []
        q_terms = [t for t in _tokenize(query) if t in self.idf]
        if not q_terms:
            return []
        scores = [0.0] * self.N
        for term in q_terms:
            idf = self.idf[term]
            for i in range(self.N):
                f = self.tf[i].get(term, 0)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * (self.doc_len[i] / (self.avgdl or 1.0)))
                scores[i] += idf * (f * (self.k1 + 1)) / denom

        ranked = sorted(range(self.N), key=lambda i: scores[i], reverse=True)
        out: List[Dict[str, Any]] = []
        for i in ranked[:limit]:
            if scores[i] <= 0.0:
                break
            rec = dict(self.chunks[i])
            rec["score"] = scores[i]
            out.append(rec)
        return out
