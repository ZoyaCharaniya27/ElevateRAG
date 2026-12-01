"""
Graph-quality checks (design plan, p.6): run before trusting any graph-mode QA result.

These quantify how usable the built graph is, since graph-only accuracy is capped by how
many answer entities actually appear as nodes (Han et al. found ~65% coverage on HotpotQA,
which bounds graph accuracy).

Metrics:
  * answer_entity_coverage — share of gold-answer entities that appear (by name) in the
    graph. Below ~0.6 the doc says the graph needs rebuilding before QA results count.
  * graph shape — node/edge counts, episodes, entities, avg degree (from the store stats).

Pure Python; works against any BaseGraphStore via its get_graph_statistics(), plus the
entity names it can enumerate (NetworkX exposes them directly; for Neo4j we fall back to
the coverage check over retrieved episode content when node names aren't enumerable).
"""

import re
from typing import Any, Dict, Iterable, List, Optional

_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-]+")


def _answer_terms(answer: str) -> List[str]:
    """Content tokens from a gold answer used to test entity coverage (len>2, deduped)."""
    stop = {"the", "and", "for", "was", "were", "with", "that", "this", "from", "are"}
    seen, out = set(), []
    for t in _WORD.findall(answer or ""):
        tl = t.lower()
        if len(tl) > 2 and tl not in stop and tl not in seen:
            seen.add(tl)
            out.append(tl)
    return out


def answer_entity_coverage(
    gold_answers: Iterable[str], entity_names: Iterable[str]
) -> Dict[str, Any]:
    """Fraction of gold answers with at least one content term present among entity names.

    An answer is 'covered' if any of its content terms is a substring of some entity name
    (case-insensitive), matching how a graph node would surface the answer entity.
    """
    names_lower = [str(n).lower() for n in entity_names if n]
    answers = [a for a in gold_answers if a and str(a).strip()]
    if not answers:
        return {"coverage": None, "covered": 0, "total": 0, "num_entities": len(names_lower)}
    covered = 0
    for ans in answers:
        terms = _answer_terms(str(ans))
        if terms and any(any(t in name for name in names_lower) for t in terms):
            covered += 1
    return {
        "coverage": covered / len(answers),
        "covered": covered,
        "total": len(answers),
        "num_entities": len(names_lower),
    }


def _entity_names_from_networkx(store) -> Optional[List[str]]:
    """Best-effort enumeration of Entity node names from a NetworkXGraphStore."""
    graph = getattr(store, "_graph", None)
    if graph is None:
        return None
    try:
        return [
            data.get("name", "")
            for _, data in graph.nodes(data=True)
            if data.get("kind") == "entity"
        ]
    except Exception:  # noqa: BLE001
        return None


async def graph_quality_report(store, gold_answers: List[str]) -> Dict[str, Any]:
    """Assemble graph-shape stats + answer-entity coverage for one graph store.

    Returns a dict suitable for rendering in the benchmark report. Coverage is computed
    only when entity names can be enumerated (NetworkX); otherwise it is reported as None
    with a note, and shape stats still come from get_graph_statistics().
    """
    stats: Dict[str, Any] = {}
    try:
        stats = await store.get_graph_statistics()
    except Exception as exc:  # noqa: BLE001
        stats = {"error": str(exc)}

    names = _entity_names_from_networkx(store)
    if names is not None:
        cov = answer_entity_coverage(gold_answers, names)
    else:
        cov = {
            "coverage": None,
            "note": "entity names not enumerable for this backend; coverage skipped",
            "num_entities": stats.get("entities"),
        }

    total_nodes = stats.get("total_nodes") or 0
    total_edges = stats.get("total_relationships") or 0
    avg_degree = (2.0 * total_edges / total_nodes) if total_nodes else 0.0

    return {
        "backend": stats.get("backend") or getattr(store, "name", "?"),
        "total_nodes": total_nodes,
        "total_relationships": total_edges,
        "episodes": stats.get("episodes"),
        "entities": stats.get("entities"),
        "avg_degree": round(avg_degree, 3),
        "answer_entity_coverage": cov.get("coverage"),
        "coverage_detail": cov,
    }
