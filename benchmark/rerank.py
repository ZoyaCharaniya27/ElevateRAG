"""
Reranker interface (design-doc V4): re-order retrieved candidates before generation.

The plan's reference vector baseline (V4) is hybrid retrieval followed by a cross-encoder
reranker that cuts the top-50 candidates to the top 5-10. This module provides:

  * "none"    — identity (keep retrieval order).
  * "lexical" — a dependency-free lexical overlap reranker (query-term coverage weighted by
                inverse length). Fully offline; a reasonable stand-in when no model is set.
  * "cross_encoder" — a real cross-encoder (sentence-transformers CrossEncoder, e.g.
                bge-reranker-v2-m3), loaded lazily. Needs the model + torch at runtime; the
                interface is tested offline, inference runs on the user's machine.

Usage: build once with make_reranker(name), then call .rerank(query, records, top_n).
"""

import logging
import math
import re
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

RERANKERS = ("none", "lexical", "cross_encoder")

_WORD = re.compile(r"[a-z0-9]+")


def _tok(text: str) -> List[str]:
    return _WORD.findall((text or "").lower())


class BaseReranker:
    name = "none"

    def rerank(self, query: str, records: List[Dict[str, Any]], top_n: int) -> List[Dict[str, Any]]:
        return list(records)[:top_n]


class LexicalReranker(BaseReranker):
    """Offline reranker: score by query-term coverage, length-normalised. Deterministic."""

    name = "lexical"

    def rerank(self, query: str, records: List[Dict[str, Any]], top_n: int) -> List[Dict[str, Any]]:
        q_terms = set(_tok(query))
        if not q_terms:
            return list(records)[:top_n]
        scored = []
        for rec in records:
            toks = _tok(rec.get("content", ""))
            if not toks:
                scored.append((0.0, rec))
                continue
            matched = sum(1 for t in set(toks) if t in q_terms)
            # coverage of query terms, damped by log length so long chunks don't dominate.
            score = matched / len(q_terms) / math.log2(len(toks) + 2)
            scored.append((score, rec))
        scored.sort(key=lambda s: s[0], reverse=True)
        out = []
        for score, rec in scored[:top_n]:
            rec = dict(rec)
            rec["rerank_score"] = score
            out.append(rec)
        return out


class CrossEncoderReranker(BaseReranker):
    """Real cross-encoder reranker, loaded lazily. Falls back to lexical if unavailable."""

    name = "cross_encoder"

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        self.model_name = model_name
        self._model = None
        self._fallback = LexicalReranker()

    def _ensure_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder  # lazy: needs torch at runtime

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, records: List[Dict[str, Any]], top_n: int) -> List[Dict[str, Any]]:
        if not records:
            return []
        try:
            model = self._ensure_model()
            pairs = [(query, r.get("content", "")) for r in records]
            scores = model.predict(pairs)
            ranked = sorted(zip(scores, records), key=lambda s: float(s[0]), reverse=True)
            out = []
            for score, rec in ranked[:top_n]:
                rec = dict(rec)
                rec["rerank_score"] = float(score)
                out.append(rec)
            return out
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Cross-encoder reranker unavailable (%s); using lexical fallback.", exc
            )
            return self._fallback.rerank(query, records, top_n)


def make_reranker(name: str, model_name: str = "BAAI/bge-reranker-v2-m3") -> BaseReranker:
    name = (name or "none").strip().lower()
    if name == "none":
        return BaseReranker()
    if name == "lexical":
        return LexicalReranker()
    if name == "cross_encoder":
        return CrossEncoderReranker(model_name)
    raise ValueError(f"Unknown reranker '{name}'. Valid: {', '.join(RERANKERS)}")
