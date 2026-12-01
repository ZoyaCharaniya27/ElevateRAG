"""
Lightweight, dependency-free entity extraction for graph stores.

This mirrors the regex fallback in ``agent/graph_utils.extract_entities_simple`` but lives
in a module with NO heavy imports (no neo4j / pydantic_ai / sentence_transformers), so the
in-memory NetworkX backend can build a graph without pulling in the LLM/provider stack.
"""

import re
from typing import Dict, List

# Common regulatory/compliance patterns (domain of this corpus).
_PATTERNS = [
    (r"\b(FINRA|SEC|NYSE|NASDAQ|MSRB|CFTC|OCC|FDIC|Federal Reserve)\b", "ORGANIZATION"),
    (r"\b(Rule\s+\d+[a-zA-Z\-\.]*\d*)\b", "RULE"),
    (r"\b(Section\s+\d+[a-zA-Z]*)\b", "LAW"),
    (r"\b(Regulation\s+[A-Z]+)\b", "REGULATION"),
    (r"\b(Exchange\s+Act|Securities\s+Act|Dodd-Frank|Sarbanes-Oxley)\b", "LAW"),
    (r"\b(Form\s+[A-Z0-9\-]+)\b", "REGULATION"),
    (r"\b(NMS|ATS|SRO|BD|RIA|IAR)\b", "CONCEPT"),
]


def extract_entities_simple(content: str, limit: int = 15) -> List[Dict[str, str]]:
    """Regex-based entity extraction. Returns up to ``limit`` ``{name, type}`` dicts."""
    entities: List[Dict[str, str]] = []
    seen = set()
    for pattern, entity_type in _PATTERNS:
        for match in re.findall(pattern, content or "", re.IGNORECASE):
            name = match.strip()
            if name and name.lower() not in seen:
                seen.add(name.lower())
                entities.append({"name": name, "type": entity_type})
    return entities[:limit]
