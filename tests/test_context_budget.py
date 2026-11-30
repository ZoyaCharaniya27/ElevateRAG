"""Unit test for the shared total-context budget (the Z6 fairness fix).

build_context must cap the TOTAL assembled context identically for every retrieval
mode, so a mode returning more/larger chunks does not feed the generator a bigger
prompt than another mode.
"""

from benchmark.retrieval import MAX_CHUNK_CHARS, RetrievalOutcome, build_context


def _chunk(text, title="Doc"):
    return {"content": text, "document_title": title}


def test_total_context_respects_budget():
    # Ten large chunks would far exceed the budget if all were included.
    records = [_chunk("A" * 2000, title=f"d{i}") for i in range(10)]
    out = RetrievalOutcome("vector", records)
    ctx = build_context(out, max_context_chars=5000)
    assert len(ctx) <= 5000 + len(" ...")  # trimmed to budget (+ ellipsis on last block)


def test_budget_is_mode_independent():
    # Same budget applied regardless of how many chunks a mode returns.
    few = RetrievalOutcome("vector", [_chunk("X" * 500)])
    many = RetrievalOutcome("hybrid", [_chunk("X" * 500) for _ in range(50)])
    budget = 3000
    ctx_few = build_context(few, max_context_chars=budget)
    ctx_many = build_context(many, max_context_chars=budget)
    assert len(ctx_few) <= budget + len(" ...")
    assert len(ctx_many) <= budget + len(" ...")


def test_per_chunk_truncation_still_applies():
    out = RetrievalOutcome("vector", [_chunk("Z" * (MAX_CHUNK_CHARS + 500))])
    ctx = build_context(out, max_context_chars=100000)
    # The single chunk is truncated to MAX_CHUNK_CHARS (+ ellipsis + header), not full size.
    assert len(ctx) < MAX_CHUNK_CHARS + 200


def test_empty_records_produce_empty_context():
    assert build_context(RetrievalOutcome("vector", []), max_context_chars=5000) == ""
