"""
Neo4j graph-store adapter.

A thin wrapper around the existing ``Neo4jGraphClient`` so Neo4j is selectable through the
same ``BaseGraphStore`` interface as the in-memory NetworkX backend. This delegates every
call to the existing client, so Neo4j behaviour is unchanged from before the adapter layer
was introduced.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from agent.graph_utils import Neo4jGraphClient

from .base import BaseGraphStore, GraphRecord


class Neo4jGraphStore(BaseGraphStore):
    """Adapter that delegates to the project's existing Neo4jGraphClient."""

    name = "neo4j"

    def __init__(self, client: Optional[Neo4jGraphClient] = None) -> None:
        # Reuse an existing client if one is passed (e.g. a shared singleton); otherwise
        # build one. Construction reads NEO4J_* env vars exactly as before.
        self._client = client or Neo4jGraphClient()

    @property
    def client(self) -> Neo4jGraphClient:
        return self._client

    async def initialize(self) -> None:
        await self._client.initialize()

    async def close(self) -> None:
        await self._client.close()

    async def add_episode(
        self,
        episode_id: str,
        content: str,
        source: str,
        timestamp: Optional[datetime] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        await self._client.add_episode(
            episode_id=episode_id,
            content=content,
            source=source,
            timestamp=timestamp,
            metadata=metadata,
        )

    async def search(self, query: str, limit: int = 10) -> List[GraphRecord]:
        return await self._client.search(query, limit=limit)

    async def get_graph_statistics(self) -> Dict[str, Any]:
        return await self._client.get_graph_statistics()

    async def clear_graph(self) -> None:
        await self._client.clear_graph()
