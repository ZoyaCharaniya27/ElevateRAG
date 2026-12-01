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

## Cross-product: each vector DB × each graph DB in one run

Use `--graph-backends` (plural) to benchmark every vector backend against every graph
backend in a single run. The graph-dependent modes (`graph`, `hybrid`) are run once per
graph backend, and every row records both engines in the `backend` and `graph_backend`
CSV columns. Non-graph modes (`vector`, `dense_hybrid`, `closed_book`) run once per vector
backend with an empty `graph_backend` (they don't touch the graph, so there's nothing to
multiply).

Each graph backend must be **populated before** the run — the benchmark queries the graphs,
it doesn't build them. So ingest once per graph backend first:

```bash
# build the Neo4j graph
GRAPH_BACKEND=neo4j    python -m ingestion.ingest --documents ./data/corpus_real --clean
# build the NetworkX graph (pickle file)
GRAPH_BACKEND=networkx python -m ingestion.ingest --documents ./data/corpus_real --clean

# one benchmark run over the full cross-product
python -m benchmark --backends pgvector qdrant chroma --load-from-pg \
  --llms mistral llama3 \
  --modes vector graph hybrid closed_book \
  --graph-backends neo4j networkx \
  --questions data/eval_questions_real.json --output results/xprod.csv
```

The report (`golden_report.md`) then includes **By graph backend** and **By vector × graph
combination** tables, ranking every (vector DB, graph DB) pairing by average score. The CSV
has a `graph_backend` column you can pivot on directly.

> Note: re-ingesting the NetworkX graph overwrites `./data/networkx_graph.pkl`; the Neo4j
> graph lives in the Neo4j server. The two are independent, so build both before the
> cross-product run. The single-value `--graph-backend` form still works for one-backend runs.

## Tests

`tests/test_graph_store.py` covers the shared tokenizer, factory validation, and the
NetworkX adapter (build/search/stats, persistence round-trip, clear). The NetworkX cases
skip automatically if `networkx` is not installed.

```bash
python -m pytest tests/test_graph_store.py -q
```

Install the dependency with `pip install networkx` (also added to `requirements.txt`).
