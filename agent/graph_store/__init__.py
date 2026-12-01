"""
Swappable graph-store adapters.

Public API:
    BaseGraphStore  - abstract interface all graph backends implement
    GraphRecord     - result contract (matches the dicts benchmark/retrieval consumes)
    create_graph_store(name, **settings) - factory (default: neo4j)

Backends are imported lazily by the factory, so importing this package never requires both
neo4j and networkx to be installed.
"""

from .base import BaseGraphStore, GraphRecord, query_terms
from .factory import VALID_GRAPH_BACKENDS, create_graph_store

__all__ = [
    "BaseGraphStore",
    "GraphRecord",
    "query_terms",
    "VALID_GRAPH_BACKENDS",
    "create_graph_store",
]
