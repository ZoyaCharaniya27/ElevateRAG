# Swappable graph backends (Neo4j · NetworkX)

The `graph` and fused `hybrid` retrieval modes can run on either of two interchangeable
graph backends, chosen at runtime — the same idea as the swappable vector stores
(pgvector / Qdrant / Chroma). Both build the same episode/entity model and rank results
with the same query-term scoring, so they are directly comparable; the only difference is
the graph engine.

| Backend | Needs a server? | Persistence | When to use |
|---------|-----------------|-------------|-------------|
| `neo4j` (default) | Yes — a running Neo4j | In the Neo4j DB | Production / large graphs |
| `networkx` | **No** — pure in-process | Pickle file under `./data` | Quick local runs, CI, benchmarking the graph path with zero infra |

## How it works

`agent/graph_store/` mirrors `agent/vector_store/`:

- `base.py` — `BaseGraphStore` interface (`initialize`, `add_episode`, `search`,
  `get_graph_statistics`, `clear_graph`) + a shared `query_terms()` tokenizer so both
  backends rank identically.
- `neo4j_store.py` — thin adapter delegating to the existing `Neo4jGraphClient` (Neo4j
  behaviour is unchanged).
- `networkx_store.py` — in-memory `networkx.MultiDiGraph` with `Episode`/`Entity` nodes and
  `MENTIONS`/`RELATED_TO` edges; persisted to a pickle file so a graph built during
  ingestion survives into a later benchmark run.
- `factory.py` — `create_graph_store(name)`, defaulting to `neo4j`.

Ingestion (`ingestion/graph_builder.py`) and retrieval (`benchmark/retrieval.py run_graph`,
plus `benchmark/ask.py`) both go through the factory, so one setting switches the whole
graph path.

## Selecting a backend

Environment variable (applies to ingestion, benchmark, and interactive chat):

```bash
export GRAPH_BACKEND=networkx        # or neo4j (default)
```

Or per benchmark run:

```bash
python -m benchmark --backends pgvector --llms mistral \
  --modes vector graph hybrid closed_book \
  --graph-backend networkx \
  --questions data/eval_questions_real.json --output results/nx.csv
```

Related env vars (NetworkX only):

- `NETWORKX_GRAPH_PATH` — where the graph is persisted (default `./data/networkx_graph.pkl`).
- `NETWORKX_USE_LLM` — `1` to use LLM entity extraction like Neo4j; default is regex-only
  so NetworkX needs no Ollama server.

## End-to-end with NetworkX (no Neo4j needed)

```bash
export GRAPH_BACKEND=networkx
python -m ingestion.ingest --documents ./data/corpus_real --clean   # builds the pickle graph
python -m benchmark --backends pgvector --llms mistral \
  --modes vector graph hybrid closed_book \
  --graph-backend networkx \
  --questions data/eval_questions_real.json --output results/nx.csv
```

Both backends appear in the report under the `mode` column exactly as before; running the
same questions with `--graph-backend neo4j` vs `networkx` lets you compare the two graph
engines head-to-head.

## Tests

`tests/test_graph_store.py` covers the shared tokenizer, factory validation, and the
NetworkX adapter (build/search/stats, persistence round-trip, clear). The NetworkX cases
skip automatically if `networkx` is not installed.

```bash
python -m pytest tests/test_graph_store.py -q
```

Install the dependency with `pip install networkx` (also added to `requirements.txt`).
