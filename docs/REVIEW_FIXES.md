# Code-review fixes (defects Z1–Z8)

This document records how each defect from the ECE 750 code review of the
`feature/vectordb-benchmark` branch was addressed. The goal of these changes is to make
the benchmark *valid* (measuring what it claims to measure); it does not, by itself, make
this branch outperform any other. One defect (Z3) is architectural and is only mitigated,
not fixed — see below.

All fixes were verified offline (`py_compile` + a new `tests/` suite of 20 unit tests);
the sandbox has no Postgres / Neo4j / Ollama / network, so live end-to-end runs must be
done on a machine with the services available.

| ID | Status | Summary |
|----|--------|---------|
| Z1 | **Fixed** | Graph search ignored the query. |
| Z2 | **Fixed** | Router oracle equalled the router, so regret was always 0. |
| Z3 | **Mitigated** | The "knowledge graph" is co-occurrence, not a real KG. |
| Z4 | **Partially fixed** | No standard baselines. Closed-book added; BM25/reranker not. |
| Z5 | **Fixed** | Only the first gold passage counted toward recall. |
| Z6 | **Fixed** | Unfair generation comparison (no shared budget; judge == generator). |
| Z7 | **Fixed** | Degenerate `IVFFlat (lists = 1)` vector index. |
| Z8 | **Fixed** | `requirements.txt` was UTF-16 / had a bogus dep; no tests. |

## Z1 — graph search now ranks by the query
`Neo4jGraphClient.search` previously returned the first *N* episodes regardless of the
query, so every question received the same arbitrary context. In ElevateRAG it now scores
each episode by how well the query terms match the entities it MENTIONS (and their one-hop
RELATED_TO neighbours) plus the episode text, filters to `relevance > 0`, and orders by
that score — so graph retrieval is query-dependent and uses the graph structure directly.
Files: `agent/graph_utils.py` (`search`).

## Z2 — router oracle is now a genuine best-of
Under a live router (`rules`/`llm`), only the chosen mode was run per question, so the
report's oracle had a single candidate and equalled the router — regret was trivially 0.
Now **every** routable mode runs for every question; only the chosen mode's row carries
`routed_mode`. The report computes the oracle as the best score across all modes and the
router's regret against it, which is now a real quantity.
Files: `benchmark/runner.py` (per-question mode loop), unchanged `benchmark/report.py`
consumes the richer rows.

## Z3 — co-occurrence graph (mitigated, not fixed)
The graph is built from entity co-occurrence within a chunk, not from typed relations, so
it is not a true knowledge graph and multi-hop graph reasoning is limited. This is an
architectural limitation. It is **mitigated** by Z1 (graph results are now at least
query-relevant) and by the fused `hybrid` mode (graph contributes alongside vectors via
RRF, so a weak graph degrades gracefully instead of dominating). Building a real typed KG
(relation extraction + schema) is future work and is called out as a known limitation.

## Z4 — baselines (partially fixed)
Added a **closed-book** retrieval mode (`--modes closed_book`): no retrieval, the model
answers from its own parameters. This is the standard RAG lower bound — comparing a
retrieval mode against closed-book shows how much the retrieved context actually helps.
BM25-only and a cross-encoder reranker were **not** added: a reranker needs a heavy model
and live services (not offline-verifiable here), and the lexical signal is already present
via the `dense_hybrid` mode (dense + Postgres full-text blend). These remain future work.
Files: `benchmark/retrieval.py` (`run_closed_book`), `benchmark/runner.py`,
`benchmark/config.py`, `benchmark/__main__.py`.

## Z5 — recall now counts all gold passages
HotpotQA is multi-hop (usually two gold passages), but recall only credited the first.
The loader now records `relevant_sources` (all golds) plus `num_gold` and a deterministic
dev/test `split`; `recall_at_k` accepts a single path or a list and returns
`(hit, rank, multi_hop_recall)` where `multi_hop_recall` is the fraction of gold passages
retrieved. The CSV gains `num_gold` and `multi_hop_recall` columns.
Files: `data/load_real_dataset.py`, `benchmark/questions.py`, `benchmark/retrieval.py`,
`benchmark/runner.py`.

## Z6 — fair generation comparison
Two issues. (1) No shared context budget: modes that returned more/larger chunks fed the
generator a bigger prompt, so generation latency/token comparisons were not comparable.
`build_context` now caps the **total** assembled context at a shared `MAX_CONTEXT_CHARS`
for every mode/backend (per-chunk truncation still applies). (2) The LLM judge could be
one of the generators under test, grading its own output; the runner now warns loudly when
`--judge` is also in `--llms` and recommends a held-out judge model.
Files: `benchmark/retrieval.py` (`build_context`, `MAX_CONTEXT_CHARS`),
`benchmark/runner.py`.

## Z7 — real ANN index
`CREATE INDEX ... USING ivfflat (...) WITH (lists = 1)` puts every vector in one list, so
a query scans all vectors and the "index" gives no ANN benefit — the reported vector-search
latency did not reflect a real index. Replaced with **HNSW** (`vector_cosine_ops`,
`m = 16`, `ef_construction = 64`), which needs no lists tuning or training pass. Requires
pgvector >= 0.5.0.
Files: `sql/schema.sql`, new `sql/migrations/002_hnsw_embedding_index.sql`.

## Z8 — reproducible environment + tests
`requirements.txt` was UTF-16-encoded (git-unfriendly, can trip some tooling) and listed
`uuid`, which is a Python standard-library module — the PyPI package of that name is an old
Python-2 backport that can shadow the stdlib and break installs. Converted to UTF-8 and
removed `uuid`. Added a real offline test suite under `tests/` (20 tests) covering the Z1
cosine ranking, Z5 multi-hop recall and RRF fusion, Z2 router/oracle regret, Z6 context
budget, and the Z4 closed-book baseline — all runnable with `pytest` and no live services.

Version pinning (exact `==` versions) was **not** applied: resolving correct, mutually
compatible versions requires access to PyPI, which the sandbox lacks, and guessing versions
would be worse than leaving them unpinned. Pin them with
`pip freeze > requirements.lock.txt` on a working install.

## Running the tests
```bash
python -m pytest tests/ -q
```
