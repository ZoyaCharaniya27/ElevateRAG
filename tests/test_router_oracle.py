"""Unit test for the router/oracle analysis (the Z2 fix).

The defect: under a live router, only the chosen mode was run per question, so the
report's oracle had a single candidate and equalled the router -> regret always 0.
After the fix, every routable mode runs and only the chosen mode's row carries
routed_mode, so the oracle is a genuine best-of and regret is real.

This test feeds report._router_section the row shape the fixed runner now produces.
"""

import importlib.util
import pathlib


def _load_report():
    path = pathlib.Path(__file__).resolve().parent.parent / "benchmark" / "report.py"
    spec = importlib.util.spec_from_file_location("report_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Cfg:
    output_path = "results/x.csv"
    backends = ["pgvector"]
    llms = ["m"]
    modes = ["vector", "graph", "hybrid"]
    judge_model = None
    router = "rules"


def _row(mode, score, routed=""):
    return {
        "backend": "pgvector",
        "llm_model": "m",
        "question_id": "q1",
        "mode": mode,
        "score_overall": score,
        "routed_mode": routed,
        "retrieval_latency_ms": 1,
        "generation_latency_ms": 1,
        "error": "",
    }


def test_router_regret_is_nonzero_when_router_picks_suboptimal_mode():
    report = _load_report()
    # Router chose 'vector' (0.4) but 'hybrid' (0.9) was the best available mode.
    rows = [
        _row("vector", 0.4, routed="vector"),
        _row("graph", 0.3),
        _row("hybrid", 0.9),
    ]
    section = report._router_section(rows, _Cfg())
    assert "Router analysis" in section
    assert "oracle" in section.lower()
    assert "0.900" in section  # oracle == best mode
    assert "0.400" in section  # router achieved
    assert "0.500" in section  # regret = oracle - router, now genuinely non-zero


def test_router_regret_zero_only_when_router_picks_best():
    report = _load_report()
    rows = [
        _row("vector", 0.4),
        _row("graph", 0.3),
        _row("hybrid", 0.9, routed="hybrid"),  # router picked the best mode
    ]
    section = report._router_section(rows, _Cfg())
    # Oracle 0.9, router 0.9 -> regret 0.0 (correct, because it genuinely chose best).
    assert "Regret (oracle - router): 0.000" in section
