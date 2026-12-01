"""
Factory for creating graph stores by name, with env-based defaults.

Mirrors ``agent/vector_store/factory.py``. The NetworkX backend is imported lazily inside
its branch so the core app and the Neo4j backend keep working even when ``networkx`` is not
installed (and vice versa).
"""

import os
from typing import Any, Optional

from .base import BaseGraphStore

VALID_GRAPH_BACKENDS = ("neo4j", "networkx")


def create_graph_store(
    name: Optional[str] = None,
    **settings: Any,
) -> BaseGraphStore:
    """
    Create a graph store.

    Args:
        name: Backend name (neo4j | networkx). Defaults to the ``GRAPH_BACKEND`` env var,
            then "neo4j" (so existing behaviour is unchanged unless opted out of).
        **settings: Backend-specific overrides (e.g. ``path`` for networkx).

    Returns:
        A concrete ``BaseGraphStore``.
    """
    name = (name or os.getenv("GRAPH_BACKEND", "neo4j")).strip().lower()

    if name == "neo4j":
        from .neo4j_store import Neo4jGraphStore

        return Neo4jGraphStore()

    if name == "networkx":
        from .networkx_store import NetworkXGraphStore

        path = settings.get("path", os.getenv("NETWORKX_GRAPH_PATH", "./data/networkx_graph.pkl"))
        return NetworkXGraphStore(path=path)

    raise ValueError(
        f"Unknown graph backend '{name}'. Valid options: {', '.join(VALID_GRAPH_BACKENDS)}"
    )
