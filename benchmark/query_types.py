"""
Rule-based query-type classification.

The design plan requires reporting accuracy *by query type* (single-hop, multi-hop,
comparison, temporal, global) — "the whole hypothesis lives in the breakdown." This module
assigns one type per question using lightweight keyword/pattern rules (the same signals the
R1 rules router uses). If a question already carries an explicit type (e.g. from a dataset
loader), that is preferred.

Types:
  * comparison — "compare", "both", "which ... or", "same/different", "more/less than"
  * global     — corpus-wide / thematic: "overall", "main themes", "across", "summarize"
  * temporal   — time reasoning: "when", "before/after", "earliest/latest", years
  * multi_hop  — bridges two+ entities/clauses ("whose", "that was", multiple capitalised
                 spans, or an explicit gold count >= 2)
  * single_hop — default: a single-fact lookup
"""

import re
from typing import Optional

_COMPARISON = re.compile(
    r"\b(compare|compared|comparison|both|same|different|differ|versus|vs\.?|"
    r"more than|less than|greater|fewer|which .* or )\b",
    re.IGNORECASE,
)
_GLOBAL = re.compile(
    r"\b(overall|main theme|themes|across the|throughout|in general|summar(y|ize|ise)|"
    r"overview|common|trend|patterns?)\b",
    re.IGNORECASE,
)
_TEMPORAL = re.compile(
    r"\b(when|before|after|earliest|latest|first|last|during|year|date|"
    r"how long|older|younger|recent)\b",
    re.IGNORECASE,
)
_MULTIHOP_HINT = re.compile(
    r"\b(whose|who (also|then)|that (was|is|were)|which was|of the .* that|"
    r"the .* of the )\b",
    re.IGNORECASE,
)
# Capitalised spans as a rough named-entity count (two+ suggests a bridge question).
_CAP_SPAN = re.compile(r"\b[A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)*")

VALID_TYPES = ("single_hop", "multi_hop", "comparison", "temporal", "global")


def classify_query_type(question: str, num_gold: int = 0, explicit: Optional[str] = None) -> str:
    """Return one query type for a question.

    ``num_gold`` (number of gold passages) is a strong multi-hop signal when available.
    ``explicit`` (a dataset-provided type) overrides the rules when valid.
    """
    if explicit:
        e = str(explicit).strip().lower().replace("-", "_")
        if e in VALID_TYPES:
            return e
        if e in ("bridge", "2hop", "multihop"):
            return "multi_hop"

    q = question or ""
    if _COMPARISON.search(q):
        return "comparison"
    if _GLOBAL.search(q):
        return "global"
    # Multi-hop: an explicit multi-gold label, a bridge phrase, or 2+ capitalised entities.
    if num_gold >= 2:
        return "multi_hop"
    if _MULTIHOP_HINT.search(q):
        return "multi_hop"
    # Count distinct capitalised spans, ignoring a leading question word.
    spans = _CAP_SPAN.findall(re.sub(r"^\s*\w+\b", "", q))
    if len({s.strip() for s in spans}) >= 2:
        return "multi_hop"
    if _TEMPORAL.search(q):
        return "temporal"
    return "single_hop"
