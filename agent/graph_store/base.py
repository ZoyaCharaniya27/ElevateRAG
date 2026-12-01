"""
Abstract base interface for swappable graph stores.

Mirrors ``agent/vector_store/base.py``: all concrete graph backends (Neo4j, NetworkX)
implement this interface so the same episodes/entities can be built into, and queried
from, any backend one at a time, while keeping the result contract identical to what
``benchmark/retrieval.py`` and ``ingestion/graph_builder.py`` already consume.

The graph is an episode/entity model:
  * ``Episode`` nodes = document chunks (content, source, embedding, metadata).
  * ``Entity`` nodes = names extracted from the episode content.
  * ``MENTIONS``  edges: Episode -> Entity.
  * ``RELATED_TO`` edges: Entity -- Entity, between entities co-occurring in one episode.

``search`` ranks episodes by how well the query terms match the entities an episode
mentions (and their one-hop RELATED_TO neighbours) plus the episode text — the same
query-dependent scoring regardless of backend, so backends are directly comparable.
"""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, List, Optional, TypedDict


class GraphRecord(TypedDict, total=False):
    """Result contract returned by all graph stores (one retrieved episode).

    Matches the dict shape the Neo4j client already returns, so downstream
    ``build_context`` / ``recall_at_k`` in ``benchmark/retrieval.py`` work unchanged:
    they read ``content`` and ``source`` (and treat ``source`` as the document source).
    """

    id: str
    content: str
    source: str
    timestamp: Optional[str]
    metadata: Any
    graph_score: float


class BaseGraphStore(ABC):
    """Abstract graph store. Async to match the neo4j/asyncpg codebase."""

    #: Human-readable backend name, e.g. "neo4j", "networkx".
    name: str = "base"

    @abstractmethod
    async def initialize(self) -> None:
        """Open connections / load state. Safe to call more than once."""

    @abstractmethod
    async def close(self) -> None:
        """Release resources / flush state."""

    @abstractmethod
    async def add_episode(
        self,
        episode_id: str,
        content: str,
        source: str,
        timestamp: Optional[datetime] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Add one episode (chunk): extract entities and build MENTIONS/RELATED_TO edges."""

    @abstractmethod
    async def search(self, query: str, limit: int = 10) -> List[GraphRecord]:
        """Query-ranked episode retrieval, best-first. Returns at most ``limit`` records."""

    @abstractmethod
    async def get_graph_statistics(self) -> Dict[str, Any]:
        """Return node/relationship counts and basic stats."""

    @abstractmethod
    async def clear_graph(self) -> None:
        """Delete all nodes/edges for this backend."""


# -- helpers shared by concrete adapters -------------------------------------------------

# A small stop-word set + tokenizer used by every backend's search() so their ranking is
# identical and the comparison is fair. Kept here (not per-backend) to avoid drift.
_STOP_WORDS = {
    "about", "after", "also", "and", "are", "can", "does", "for",
    "from", "how", "into", "that", "the", "their", "them", "then",
    "there", "these", "this", "those", "what", "when", "where",
    "which", "who", "why", "with", "would",
}


def query_terms(query: str) -> List[str]:
    """Normalize a query into de-duplicated content terms (shared by all backends)."""
    terms = list(
        dict.fromkeys(
            term.lower().strip(".,?!:;()[]{}\"'")
            for term in (query or "").split()
            if len(term.strip(".,?!:;()[]{}\"'")) > 2
            and term.lower().strip(".,?!:;()[]{}\"'") not in _STOP_WORDS
        )
    )
    if not terms:
        stripped = (query or "").lower().strip()
        return [stripped] if stripped else []
    return terms
