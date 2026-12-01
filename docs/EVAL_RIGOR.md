# Evaluation-rigor additions

This batch closes several gaps between this implementation and the project design plan
(and the `nova` reference implementation). Everything here is verified offline by
`tests/test_eval_rigor.py` (pure-Python); features needing a live model/DB are coded with
an offline fallback and clearly marked.

## What was added

### 1. BM25 lexical baseline (design-doc V1)
`benchmark/bm25.py` — a self-contained Okapi BM25 (no `rank_bm25` dependency) over the
chunk corpus. Selectable as `--modes bm25`. The runner builds the index once per vector
backend from the store's chunks (`_build_bm25_index`). The design plan calls a missing
lexical floor the most common fatal flaw in GraphRAG comparisons, so this matters for a
defensible baseline.

```bash
python -m benchmark --backends pgvector --llms mistral --modes vector bm25 graph hybrid closed_book --questions data/eval_questions_real.json --output results/real.csv
```

### 2. Query-type breakdown (the design doc's central figure)
`benchmark/query_types.py` classifies each question as single_hop / multi_hop / comparison /
temporal / global (rules + gold-passage count; a dataset-provided `query_type` overrides).
Added to `EvalQuestion`, the CSV (`query_type` column), and a new report section
**"Accuracy by query type and mode"** with bootstrap 95% CIs per cell. This is where the
hypothesis lives: vector expected to win single-hop, graph/hybrid to win multi-hop and
comparison.

### 3. Statistics (design-doc E10)
`benchmark/stats.py` — bootstrap 95% confidence intervals and a paired **McNemar** test
(continuity-corrected, pure-Python p-value via `erfc`). The report's overall accuracy now
carries a bootstrap CI, and the query-type table shows per-cell CIs.

### 4. Graph-quality checks (design-doc p.6)
`benchmark/graph_quality.py` — **answer-entity coverage** (share of gold answers whose
entity appears as a graph node; the plan treats < 0.60 as a graph needing rebuild) plus
graph shape (nodes, edges, episodes, entities, avg degree). Rendered as a
**"Graph quality checks"** report section, one row per graph backend. Coverage is exact for
the NetworkX backend (node names are enumerable); for Neo4j it reports shape and notes that
name enumeration was skipped.

### 5. Reranker (design-doc V4)
`benchmark/rerank.py` — `--reranker none|lexical|cross_encoder` with `--rerank-top-n`.
`lexical` is a deterministic offline overlap reranker (fully tested here); `cross_encoder`
loads `bge-reranker-v2-m3` lazily and falls back to lexical if the model/torch is absent.
Applied between retrieval and generation for every non-closed-book mode.

## Honest status vs. the full plan / `nova`

Verified offline and ready: BM25, query-type breakdown, bootstrap CIs + McNemar,
graph-quality coverage/shape, lexical reranker.

Coded but requires your machine to run (no network/GPU/live LLM in the dev sandbox):
- `cross_encoder` reranker inference (needs the model + torch).

Still NOT implemented (would be large or needs a framework swap — called out rather than
faked):
- **LightRAG engine** — the plan's recommended framework. This project remains a custom
  pipeline; adopting LightRAG is a rewrite, not an addition.
- **RAGAS faithfulness / context precision-recall** and **LLM-judge correctness as the
  primary metric** — need live LLM calls; present in `nova`, not here.
- **R4 confidence-fallback router** — needs to execute retrieval inside routing; deferred
  because it cannot be verified offline.
- **Multiple datasets** (NQ, MuSiQue, MultiHop-RAG, GraphRAG-Bench) — only HotpotQA is wired.
- **Multiple-comparison correction, effect sizes, judge calibration, cost/$ ledger,
  per-block experiment configs, CI/Docker** — present in `nova`, not here.

## Tests
```bash
python -m pytest tests/test_eval_rigor.py -q
```
