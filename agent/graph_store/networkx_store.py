"""
NetworkX in-memory graph-store adapter.

An alternative to Neo4j that needs **no external database or server**: the knowledge graph
lives in a ``networkx.MultiDiGraph`` and is persisted to a pickle file under ``./data`` so a
graph built at ingestion time survives into a later benchmark run.

It builds the SAME episode/entity model as the Neo4j backend (Episode/Entity nodes,
MENTIONS/RELATED_TO edges) by reusing the project's existing entity extractor, and ranks
``search`` results with the SAME query-term scoring (entity match = +2, content match = +1,
summed over query terms). That makes the two backends directly comparable — the only
difference is the graph engine, not the retrieval logic.

Node encoding in the MultiDiGraph (a single graph holds both node kinds):
  * Episode node id = ``"ep::<episode_id>"``  with attrs: kind="episode", content, source,
    timestamp, metadata.
  * Entity node id  = ``"ent::<name>"``        with attrs: kind="entity", name, type.
  * MENTIONS edge   : episode_node -> entity_node, key="MENTIONS".
  * RELATED_TO edge : entity_node -> entity_node (added both directions so lookups are
    symmetric), key="RELATED_TO".
"""

import logging
import os
import pickle
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .base import BaseGraphStore, GraphRecord, query_terms

logger = logging.getLogger(__name__)

_EP = "ep::"
_ENT = "ent::"


class NetworkXGraphStore(BaseGraphStore):
    """In-memory knowledge graph backed by networkx, persisted to a pickle file."""

    name = "networkx"

    def __init__(self, path: Optional[str] = None, use_llm_extraction: Optional[bool] = None):
        self.path = path or os.getenv("NETWORKX_GRAPH_PATH", "./data/networkx_graph.pkl")
        # Entity extraction can use the LLM (like Neo4j) or the regex fallback only.
        # Default to regex-only so the NetworkX path needs no Ollama server, which is the
        # point of an in-memory backend; set NETWORKX_USE_LLM=1 to match Neo4j exactly.
        if use_llm_extraction is None:
            use_llm_extraction = os.getenv("NETWORKX_USE_LLM", "").strip().lower() in (
                "1", "true", "yes", "on",
            )
        self.use_llm_extraction = use_llm_extraction
        self._graph = None  # networkx.MultiDiGraph, created in initialize()
        self._initialized = False
        self.llm_base_url = os.getenv(
            "GRAPH_EXTRACTION_BASE_URL",
            os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
        self.llm_choice = os.getenv("GRAPH_EXTRACTION_MODEL", "qwen3:0.6b")

    async def initialize(self) -> None:
        if self._initialized:
            return
        try:
            import networkx as nx
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "The NetworkX graph backend requires the 'networkx' package. "
                "Install it with: pip install networkx"
            ) from exc

        # Load a previously persisted graph if present, else start empty.
        if os.path.exists(self.path):
            try:
                with open(self.path, "rb") as f:
                    self._graph = pickle.load(f)
                if not isinstance(self._graph, nx.MultiDiGraph):
                    logger.warning("Persisted graph at %s is not a MultiDiGraph; resetting.", self.path)
                    self._graph = nx.MultiDiGraph()
                logger.info(
                    "Loaded NetworkX graph from %s (%d nodes, %d edges).",
                    self.path, self._graph.number_of_nodes(), self._graph.number_of_edges(),
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to load NetworkX graph from %s (%s); starting empty.", self.path, exc)
                self._graph = nx.MultiDiGraph()
        else:
            self._graph = nx.MultiDiGraph()
        self._initialized = True

    async def close(self) -> None:
        """Persist the graph to disk so it survives into later runs."""
        if self._graph is not None:
            try:
                os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
                with open(self.path, "wb") as f:
                    pickle.dump(self._graph, f)
                logger.info(
                    "Saved NetworkX graph to %s (%d nodes, %d edges).",
                    self.path, self._graph.number_of_nodes(), self._graph.number_of_edges(),
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to persist NetworkX graph to %s: %s", self.path, exc)
        self._initialized = False

    async def _extract_entities(self, content: str) -> List[Dict[str, str]]:
        # LLM extraction is imported lazily (only when enabled) so the in-memory backend
        # does not drag in the LLM/provider stack at import time. The regex fallback is a
        # dependency-free module.
        if self.use_llm_extraction:
            try:
                from agent.graph_utils import extract_entities_with_llm

                return await extract_entities_with_llm(
                    content, self.llm_base_url, self.llm_choice
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("LLM entity extraction failed (%s); using regex fallback.", exc)
        from .entities import extract_entities_simple

        return extract_entities_simple(content)

    async def add_episode(
        self,
        episode_id: str,
        content: str,
        source: str,
        timestamp: Optional[datetime] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not self._initialized:
            await self.initialize()

        ts = (timestamp or datetime.now(timezone.utc)).isoformat()
        ep_node = _EP + episode_id
        self._graph.add_node(
            ep_node,
            kind="episode",
            content=content,
            source=source,
            timestamp=ts,
            metadata=metadata or {},
        )

        entities = await self._extract_entities(content)
        entity_nodes = []
        for entity in entities:
            name = (entity.get("name") or "").strip()
            if not name:
                continue
            etype = entity.get("type", "CONCEPT")
            ent_node = _ENT + name
            if self._graph.has_node(ent_node):
                self._graph.nodes[ent_node]["mention_count"] = (
                    self._graph.nodes[ent_node].get("mention_count", 0) + 1
                )
            else:
                self._graph.add_node(ent_node, kind="entity", name=name, type=etype, mention_count=1)
            entity_nodes.append(ent_node)
            # MENTIONS: Episode -> Entity
            self._graph.add_edge(ep_node, ent_node, key="MENTIONS")

        # RELATED_TO between every pair of entities in this episode (both directions so
        # neighbour lookups are symmetric, mirroring Neo4j's undirected RELATED_TO).
        for i, n1 in enumerate(entity_nodes):
            for n2 in entity_nodes[i + 1:]:
                if n1 == n2:
                    continue
                self._graph.add_edge(n1, n2, key="RELATED_TO")
                self._graph.add_edge(n2, n1, key="RELATED_TO")

    def _related_entity_names(self, ep_node: str) -> set:
        """Names of entities the episode MENTIONS plus their one-hop RELATED_TO neighbours."""
        names = set()
        for _, ent_node, key in self._graph.out_edges(ep_node, keys=True):
            if key != "MENTIONS":
                continue
            data = self._graph.nodes.get(ent_node, {})
            if data.get("kind") == "entity":
                names.add((data.get("name") or "").lower())
            # one-hop RELATED_TO neighbours of this entity
            for _, nbr, k2 in self._graph.out_edges(ent_node, keys=True):
                if k2 != "RELATED_TO":
                    continue
                ndata = self._graph.nodes.get(nbr, {})
                if ndata.get("kind") == "entity":
                    names.add((ndata.get("name") or "").lower())
        return names

    async def search(self, query: str, limit: int = 10) -> List[GraphRecord]:
        if not self._initialized:
            await self.initialize()

        terms = query_terms(query)
        if not terms or self._graph is None:
            return []

        scored = []
        for node, data in self._graph.nodes(data=True):
            if data.get("kind") != "episode":
                continue
            entity_names = self._related_entity_names(node)
            content_lower = (data.get("content") or "").lower()
            relevance = 0
            for term in terms:
                if any(term in name for name in entity_names if name):
                    relevance += 2
                elif term in content_lower:
                    relevance += 1
            if relevance <= 0:
                continue
            scored.append(
                {
                    "id": node[len(_EP):],
                    "content": data.get("content"),
                    "source": data.get("source"),
                    "timestamp": data.get("timestamp"),
                    "metadata": data.get("metadata"),
                    "graph_score": relevance,
                }
            )

        # Order by score desc, then recency (timestamp desc) — same as the Neo4j query.
        scored.sort(key=lambda r: (r["graph_score"], r.get("timestamp") or ""), reverse=True)
        return scored[:limit]

    async def get_graph_statistics(self) -> Dict[str, Any]:
        if not self._initialized:
            await self.initialize()
        episodes = sum(1 for _, d in self._graph.nodes(data=True) if d.get("kind") == "episode")
        entities = sum(1 for _, d in self._graph.nodes(data=True) if d.get("kind") == "entity")
        mentions = sum(1 for _, _, k in self._graph.edges(keys=True) if k == "MENTIONS")
        related = sum(1 for _, _, k in self._graph.edges(keys=True) if k == "RELATED_TO")
        return {
            "backend": "networkx",
            "initialized": self._initialized,
            "total_nodes": self._graph.number_of_nodes(),
            "total_relationships": self._graph.number_of_edges(),
            "episodes": episodes,
            "entities": entities,
            "mentions_edges": mentions,
            "related_to_edges": related,
            "path": self.path,
        }

    async def clear_graph(self) -> None:
        if not self._initialized:
            await self.initialize()
        self._graph.clear()
        # Also remove the persisted file so a cleared graph stays cleared.
        try:
            if os.path.exists(self.path):
                os.remove(self.path)
        except OSError as exc:  # noqa: BLE001
            logger.warning("Could not remove persisted graph file %s: %s", self.path, exc)
