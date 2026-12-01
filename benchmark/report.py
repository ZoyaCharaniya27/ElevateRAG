"""
Golden-standard summary report.

Aggregates the per-row benchmark results into a readable Markdown report
(``results/golden_report.md`` by default): average accuracy (overall golden score) and
average latency, broken down per LLM, per vector backend, and per retrieval mode, plus the
best-scoring configuration and the lowest-scoring questions.
"""

import os
from collections import defaultdict
from statistics import mean
from typing import Any, Dict, List


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _avg(values: List[float]) -> float:
    vals = [v for v in values if v == v]  # drop NaN
    return mean(vals) if vals else float("nan")


def _percentile(values: List[float], pct: float) -> float:
    """Linear-interpolation percentile (pct in [0,100]). NaN if no values."""
    vals = sorted(v for v in values if v == v)
    if not vals:
        return float("nan")
    if len(vals) == 1:
        return vals[0]
    rank = (pct / 100.0) * (len(vals) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(vals) - 1)
    frac = rank - lo
    return vals[lo] + (vals[hi] - vals[lo]) * frac


def _fmt(x: float) -> str:
    return "n/a" if x != x else f"{x:.3f}"


def _fmt_ms(x: float) -> str:
    return "n/a" if x != x else f"{x:.1f}"


def _group_table(rows, key_field, score_field="score_overall") -> str:
    groups: Dict[str, Dict[str, List[float]]] = defaultdict(
        lambda: {"score": [], "ret": [], "gen": [], "n": 0}
    )
    for r in rows:
        if r.get("error"):
            # Still count latency but not score for errored cells.
            pass
        g = groups[str(r.get(key_field, ""))]
        g["score"].append(_f(r.get(score_field)))
        g["ret"].append(_f(r.get("retrieval_latency_ms")))
        g["gen"].append(_f(r.get("generation_latency_ms")))
        g["n"] += 1

    header = (
        f"| {key_field} | rows | avg overall score | avg retrieval ms | avg generation ms |\n"
        "|---|---|---|---|---|\n"
    )
    lines = []
    # Sort by score descending (NaN last).
    def sort_key(item):
        s = _avg(item[1]["score"])
        return (-(s if s == s else -1e9),)

    for name, g in sorted(groups.items(), key=sort_key):
        lines.append(
            f"| {name or '(none)'} | {g['n']} | {_fmt(_avg(g['score']))} "
            f"| {_fmt_ms(_avg(g['ret']))} | {_fmt_ms(_avg(g['gen']))} |"
        )
    return header + "\n".join(lines) + "\n"


def _combo_table(rows, score_field="score_overall") -> str:
    """Average score/latency per (vector backend, graph backend) pairing."""
    groups: Dict[tuple, Dict[str, Any]] = defaultdict(
        lambda: {"score": [], "ret": [], "gen": [], "n": 0}
    )
    for r in rows:
        key = (str(r.get("backend", "")), str(r.get("graph_backend", "")))
        g = groups[key]
        g["score"].append(_f(r.get(score_field)))
        g["ret"].append(_f(r.get("retrieval_latency_ms")))
        g["gen"].append(_f(r.get("generation_latency_ms")))
        g["n"] += 1

    header = (
        "| vector backend | graph backend | rows | avg overall score "
        "| avg retrieval ms | avg generation ms |\n|---|---|---|---|---|---|\n"
    )
    lines = []

    def sort_key(item):
        s = _avg(item[1]["score"])
        return (-(s if s == s else -1e9),)

    for (vb, gb), g in sorted(groups.items(), key=sort_key):
        lines.append(
            f"| {vb or '(none)'} | {gb or '(none)'} | {g['n']} | {_fmt(_avg(g['score']))} "
            f"| {_fmt_ms(_avg(g['ret']))} | {_fmt_ms(_avg(g['gen']))} |"
        )
    return header + "\n".join(lines) + "\n"


def _query_type_mode_table(rows, score_field="score_overall") -> str:
    """Average score for each (query_type, mode) cell, with bootstrap 95% CIs on the mean."""
    from benchmark.stats import bootstrap_ci

    groups: Dict[tuple, List[float]] = defaultdict(list)
    for r in rows:
        qt = str(r.get("query_type") or "")
        if not qt:
            continue
        s = _f(r.get(score_field))
        if s == s:  # drop NaN
            groups[(qt, str(r.get("mode", "")))].append(s)

    header = (
        "| query type | mode | n | avg overall score | 95% CI |\n|---|---|---|---|---|\n"
    )
    if not groups:
        return header + "| (no typed questions) | | 0 | n/a | n/a |\n"
    lines = []
    # Sort by query type then score desc.
    for (qt, mode), vals in sorted(
        groups.items(), key=lambda kv: (kv[0][0], -_avg(kv[1]))
    ):
        mean, lo, hi = bootstrap_ci(vals)
        lines.append(
            f"| {qt} | {mode or '(none)'} | {len(vals)} | {_fmt(mean)} "
            f"| [{_fmt(lo)}, {_fmt(hi)}] |"
        )
    return header + "\n".join(lines) + "\n"


def _dedup_retrieval_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One row per (backend, mode, question_id) for retrieval-centric metrics.

    recall@k and retrieval latency are the same across LLMs for a given retrieval, so we
    keep a single representative row to avoid double-counting them by the number of LLMs.
    """
    seen: Dict[tuple, Dict[str, Any]] = {}
    for r in rows:
        # Include graph_backend so the same (backend, mode, question) under different graph
        # backends is not collapsed in the cross-product.
        key = (r.get("backend"), r.get("graph_backend"), r.get("mode"), r.get("question_id"))
        if key not in seen:
            seen[key] = r
    return list(seen.values())


def _recall_table(rows, key_field) -> str:
    groups: Dict[str, Dict[str, List[float]]] = defaultdict(
        lambda: {"hit": [], "rank": [], "n": 0}
    )
    for r in rows:
        hit = _f(r.get("recall_at_k"))
        if hit != hit:  # not scored (no labelled relevant source)
            continue
        g = groups[str(r.get(key_field, ""))]
        g["hit"].append(hit)
        rank = _f(r.get("relevant_rank"))
        if rank == rank:
            g["rank"].append(rank)
        g["n"] += 1

    header = (
        f"| {key_field} | scored | recall@k | mean rank (when hit) |\n"
        "|---|---|---|---|\n"
    )
    if not groups:
        return header + "| (no labelled questions) | 0 | n/a | n/a |\n"
    lines = []
    for name, g in sorted(groups.items(), key=lambda kv: -_avg(kv[1]["hit"])):
        lines.append(
            f"| {name or '(none)'} | {g['n']} | {_fmt(_avg(g['hit']))} "
            f"| {_fmt(_avg(g['rank']))} |"
        )
    return header + "\n".join(lines) + "\n"


def _latency_table(rows, key_field) -> str:
    groups: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        groups[str(r.get(key_field, ""))].append(_f(r.get("retrieval_latency_ms")))
    header = f"| {key_field} | n | p50 | p95 | p99 | max |\n|---|---|---|---|---|---|\n"
    lines = []
    for name, vals in sorted(groups.items(), key=lambda kv: _percentile(kv[1], 50)):
        clean = [v for v in vals if v == v]
        mx = max(clean) if clean else float("nan")
        lines.append(
            f"| {name or '(none)'} | {len(clean)} | {_fmt_ms(_percentile(vals, 50))} "
            f"| {_fmt_ms(_percentile(vals, 95))} | {_fmt_ms(_percentile(vals, 99))} "
            f"| {_fmt_ms(mx)} |"
        )
    return header + "\n".join(lines) + "\n"


def _gen_latency_table(rows, key_field) -> str:
    groups: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        if r.get("error"):
            continue
        groups[str(r.get(key_field, ""))].append(_f(r.get("generation_latency_ms")))
    header = f"| {key_field} | n | p50 | p95 | p99 | max |\n|---|---|---|---|---|---|\n"
    lines = []
    for name, vals in sorted(groups.items(), key=lambda kv: _percentile(kv[1], 50)):
        clean = [v for v in vals if v == v]
        mx = max(clean) if clean else float("nan")
        lines.append(
            f"| {name or '(none)'} | {len(clean)} | {_fmt_ms(_percentile(vals, 50))} "
            f"| {_fmt_ms(_percentile(vals, 95))} | {_fmt_ms(_percentile(vals, 99))} "
            f"| {_fmt_ms(mx)} |"
        )
    return header + "\n".join(lines) + "\n"


def write_golden_report(rows: List[Dict[str, Any]], config, extra_sections: str = "") -> str:
    output_csv = config.output_path
    report_path = os.path.join(
        os.path.dirname(output_csv) or ".", "golden_report.md"
    )

    scored = [r for r in rows if _f(r.get("score_overall")) == _f(r.get("score_overall"))]
    total = len(rows)
    n_scored = len(scored)

    lines: List[str] = []
    lines.append("# Golden-Standard Benchmark Report\n")
    lines.append(
        f"- Backends: {', '.join(config.backends)}\n"
        f"- LLMs: {', '.join(config.llms)}\n"
        f"- Modes: {', '.join(config.modes)}\n"
        f"- Total rows: {total}  |  Scored rows: {n_scored}\n"
        f"- Scoring: token-F1 + keyword coverage + embedding similarity "
        f"(composite = score_overall); LLM judge: "
        f"{config.judge_model or 'disabled'}\n"
    )

    if scored:
        overall = _avg([_f(r.get("score_overall")) for r in scored])
        f1 = _avg([_f(r.get("score_f1")) for r in scored])
        kw = _avg([_f(r.get("score_keyword_coverage")) for r in scored])
        emb = _avg([_f(r.get("score_embedding_similarity")) for r in scored])
        # Overall recall@k across the deduplicated retrievals that were labelled.
        dedup = _dedup_retrieval_rows(rows)
        recall_vals = [
            _f(r.get("recall_at_k"))
            for r in dedup
            if _f(r.get("recall_at_k")) == _f(r.get("recall_at_k"))
        ]
        overall_recall = _avg(recall_vals) if recall_vals else float("nan")
        # Bootstrap 95% CI on the mean overall score (design-doc statistical rigour).
        from benchmark.stats import bootstrap_ci

        _, ci_lo, ci_hi = bootstrap_ci([_f(r.get("score_overall")) for r in scored])
        lines.append("\n## Overall accuracy\n")
        lines.append(
            f"- **Average overall score: {_fmt(overall)}** "
            f"(95% CI [{_fmt(ci_lo)}, {_fmt(ci_hi)}])\n"
            f"- Average token-F1: {_fmt(f1)}\n"
            f"- Average keyword coverage: {_fmt(kw)}\n"
            f"- Average embedding similarity: {_fmt(emb)}\n"
            f"- Overall retrieval recall@k: {_fmt(overall_recall)} "
            f"(over {len(recall_vals)} labelled retrievals)\n"
        )

    lines.append("\n## By LLM\n")
    lines.append(_group_table(rows, "llm_model"))
    lines.append("\n## By vector backend\n")
    lines.append(_group_table(rows, "backend"))
    lines.append("\n## By retrieval mode\n")
    lines.append(_group_table(rows, "mode"))

    # Accuracy by query type x mode — the design doc's central breakdown ("the whole
    # hypothesis lives in the breakdown"). Shown when any row carries a query_type.
    if any(r.get("query_type") for r in rows):
        lines.append("\n## Accuracy by query type and mode\n")
        lines.append(
            "Average overall score per (query type, retrieval mode). Vector modes are "
            "expected to win single-hop; graph/hybrid to win multi-hop and comparison.\n\n"
        )
        lines.append(_query_type_mode_table(rows))

    # Graph-backend breakdowns only when more than one graph backend was used (or any row
    # carries a graph_backend), so single-graph runs are not cluttered.
    graph_backends_present = sorted(
        {str(r.get("graph_backend")) for r in rows if r.get("graph_backend")}
    )
    if graph_backends_present:
        lines.append("\n## By graph backend (graph/hybrid modes only)\n")
        graph_rows = [r for r in rows if r.get("graph_backend")]
        lines.append(_group_table(graph_rows, "graph_backend"))
        lines.append("\n## By vector × graph combination (graph/hybrid modes only)\n")
        lines.append(
            "Each row is one (vector backend, graph backend) pairing, scored over the "
            "graph-dependent modes (graph, hybrid). This is the cross-product comparison.\n\n"
        )
        lines.append(_combo_table(graph_rows))

    # --- Retrieval-quality & latency sections (dedup to one row per backend/mode/question,
    #     since recall and retrieval latency repeat across LLMs for the same retrieval). ---
    retrieval_rows = _dedup_retrieval_rows(rows)
    lines.append("\n## Retrieval quality — recall@k by vector backend\n")
    lines.append(
        "recall@k = fraction of questions whose labelled relevant document was retrieved "
        "in the top-k results (k = the retrieval limit). mean rank = average 1-based "
        "position of that document when retrieved.\n\n"
    )
    lines.append(_recall_table(retrieval_rows, "backend"))
    lines.append("\n## Retrieval quality — recall@k by retrieval mode\n")
    lines.append(_recall_table(retrieval_rows, "mode"))
    lines.append("\n## Retrieval latency percentiles by vector backend (ms)\n")
    lines.append(_latency_table(retrieval_rows, "backend"))
    lines.append("\n## Generation latency percentiles by LLM (ms)\n")
    lines.append(_gen_latency_table(rows, "llm_model"))

    # Best configuration by average overall score.
    combo: Dict[tuple, List[float]] = defaultdict(list)
    for r in scored:
        combo[(r.get("backend"), r.get("mode"), r.get("llm_model"))].append(
            _f(r.get("score_overall"))
        )
    if combo:
        best = max(combo.items(), key=lambda kv: _avg(kv[1]))
        b, m, l = best[0]
        lines.append("\n## Best configuration (by avg overall score)\n")
        lines.append(
            f"- backend=**{b}**, mode=**{m}**, llm=**{l}** -> {_fmt(_avg(best[1]))}\n"
        )

    # Lowest-scoring questions (by min overall score across configs).
    per_q: Dict[str, List[float]] = defaultdict(list)
    q_text: Dict[str, str] = {}
    for r in scored:
        qid = str(r.get("question_id"))
        per_q[qid].append(_f(r.get("score_overall")))
        q_text[qid] = str(r.get("question", ""))
    if per_q:
        worst = sorted(per_q.items(), key=lambda kv: _avg(kv[1]))[:5]
        lines.append("\n## Lowest-scoring questions (avg overall)\n")
        for qid, vals in worst:
            lines.append(f"- `{qid}` ({_fmt(_avg(vals))}): {q_text.get(qid, '')[:100]}\n")

    # --- Router analysis: oracle upper bound, and (if a live router ran) its regret. ---
    lines.append(_router_section(rows, config))

    # Precomputed sections passed in by the runner (e.g. graph-quality checks).
    if extra_sections:
        lines.append(extra_sections)

    content = "".join(lines)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(content)
    return report_path


# Routable modes the oracle picks among (mirrors config.ROUTABLE_MODES).
_ROUTABLE = ("vector", "graph", "hybrid")


def _router_section(rows: List[Dict[str, Any]], config) -> str:
    """Oracle upper bound + live-router accuracy/regret.

    Oracle: for each (backend, llm, question), the best score_overall achievable across the
    routable modes present in the data. Static baselines: always-vector / always-graph /
    always-hybrid. If the run used a live router (rules/llm), also report the router's
    achieved score and its regret against the oracle.
    """
    router = getattr(config, "router", "none")

    # Index scores by (backend, llm, question, mode).
    by_key: Dict[tuple, float] = {}
    questions = set()
    routed_choice: Dict[tuple, str] = {}
    for r in rows:
        s = _f(r.get("score_overall"))
        if s != s:
            continue
        b, l, q, m = (
            r.get("backend"), r.get("llm_model"), r.get("question_id"), r.get("mode")
        )
        by_key[(b, l, q, m)] = s
        questions.add((b, l, q))
        if r.get("routed_mode"):
            routed_choice[(b, l, q)] = r.get("routed_mode")

    if not questions:
        return ""

    present_modes = [m for m in _ROUTABLE if any(k[3] == m for k in by_key)]

    def avg_for_mode(mode):
        vals = [by_key[(b, l, q, mode)] for (b, l, q) in questions
                if (b, l, q, mode) in by_key]
        return _avg(vals) if vals else float("nan")

    # Oracle = best achievable per question across present routable modes.
    oracle_vals = []
    for (b, l, q) in questions:
        cand = [by_key[(b, l, q, m)] for m in present_modes if (b, l, q, m) in by_key]
        if cand:
            oracle_vals.append(max(cand))
    oracle = _avg(oracle_vals) if oracle_vals else float("nan")

    out = ["\n## Router analysis\n"]
    out.append(f"- Router: **{router}**\n")
    out.append("\n### Static baselines vs oracle (avg overall score)\n")
    out.append("| strategy | avg overall score |\n|---|---|\n")
    for m in present_modes:
        out.append(f"| always-{m} | {_fmt(avg_for_mode(m))} |\n")
    out.append(f"| **oracle (best per question)** | **{_fmt(oracle)}** |\n")

    # If a live router ran, its rows carry routed_mode == mode; score them and show regret.
    if router in ("rules", "llm") and routed_choice:
        router_vals = []
        for (b, l, q), chosen in routed_choice.items():
            if (b, l, q, chosen) in by_key:
                router_vals.append(by_key[(b, l, q, chosen)])
        router_score = _avg(router_vals) if router_vals else float("nan")
        regret = (oracle - router_score) if (oracle == oracle and router_score == router_score) else float("nan")
        out.append(f"\n### Router ({router}) performance\n")
        out.append(f"- Router avg overall score: **{_fmt(router_score)}**\n")
        out.append(f"- Oracle avg overall score: {_fmt(oracle)}\n")
        out.append(f"- **Regret (oracle - router): {_fmt(regret)}** (lower is better)\n")
        # Choice distribution.
        from collections import Counter
        dist = Counter(routed_choice.values())
        total_choices = sum(dist.values())
        out.append("\n### Router mode choices\n")
        out.append("| mode | times chosen | share |\n|---|---|---|\n")
        for m, c in dist.most_common():
            out.append(f"| {m} | {c} | {_fmt(c / total_choices)} |\n")

    return "".join(out)
