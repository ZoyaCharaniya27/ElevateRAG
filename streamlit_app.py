"""Streamlit interface for document upload, RAG Q&A, and comparison runs."""

import asyncio
import hashlib
import os
from pathlib import Path
from typing import Any, Dict

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = ROOT / "data" / "uploads"
RESULTS_DIR = ROOT / "results"
QUESTION_FILE = ROOT / "data" / "eval_questions.json"
ALLOWED_SUFFIXES = {".md", ".markdown", ".txt", ".pdf", ".docx", ".csv", ".xlsx", ".xls"}
VECTOR_BACKENDS = ("pgvector", "qdrant")
RETRIEVAL_MODES = ("vector", "graph", "hybrid")
PROVIDER_CHOICES = ("ollama", "openai", "gemini", "openai-compatible")


def run_async(coro):
    """Run one async operation from Streamlit's synchronous script context."""
    return asyncio.run(coro)


def model_id(provider: str, model: str) -> str:
    return f"{provider}:{model.strip()}"


def configured_model(provider: str) -> str:
    return {
        "ollama": os.getenv("LLM_CHOICE", "llama3.2"),
        "openai": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        "gemini": os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
        "openai-compatible": os.getenv("COMPATIBLE_MODEL", "model-name"),
    }[provider]


def provider_ready(provider: str) -> bool:
    if provider == "ollama":
        return True
    if provider == "openai":
        return bool(os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY"))
    if provider == "gemini":
        return bool(os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY"))
    return bool(os.getenv("LLM_API_KEY") and os.getenv("LLM_BASE_URL"))


async def ingest_uploads() -> list[Dict[str, Any]]:
    from agent.models import IngestionConfig
    from ingestion.ingest import DocumentIngestionPipeline

    pipeline = DocumentIngestionPipeline(
        config=IngestionConfig(),
        documents_folder=str(UPLOAD_DIR),
    )
    try:
        await pipeline.initialize()
        results = await pipeline.ingest_documents()
        return [result.model_dump() for result in results]
    finally:
        await pipeline.close()


async def ask(question: str, backend: str, mode: str, model: str, limit: int):
    from agent.vector_store import create_vector_store
    from benchmark import llm_runner, retrieval
    from benchmark.runner import _load_from_pg_into

    dimension = int(os.getenv("EMBEDDING_DIMENSION", "384"))
    store = create_vector_store(backend, dimension=dimension)
    await store.initialize()
    try:
        if backend != "pgvector":
            # PostgreSQL is the ingestion source of truth. Rebuild the selected local
            # adapter from the same chunks so the backend choice remains comparable.
            await store.clear()
            await _load_from_pg_into(store, dimension)

        embedding = None
        if mode in ("vector", "hybrid"):
            embedding = await retrieval.embed_query(question)

        if mode == "vector":
            outcome = await retrieval.run_vector(store, embedding, limit)
        elif mode == "graph":
            outcome = await retrieval.run_graph(question, limit)
        else:
            outcome = await retrieval.run_hybrid(store, embedding, question, limit)

        context = retrieval.build_context(outcome)
        generated = await llm_runner.generate(question, context, model)
        return outcome, generated
    finally:
        await store.close()


async def run_comparison(backends: list[str], modes: list[str], models: list[str], limit: int):
    from benchmark.config import BenchmarkConfig
    from benchmark.runner import run_benchmark

    output = RESULTS_DIR / "streamlit_comparison.csv"
    config = BenchmarkConfig(
        backends=backends,
        llms=models,
        modes=modes,
        questions_path=str(QUESTION_FILE),
        output_path=str(output),
        limit=limit,
        text_weight=0.3,
        load_from_pg=True,
        use_embedding_score=True,
        router="none",
    )
    await run_benchmark(config)
    return output


st.set_page_config(page_title="ElevateRAG Lab", page_icon="🔎", layout="wide")
st.title("ElevateRAG Lab")
st.caption("Upload documents, compare retrieval approaches, and inspect the exact setup behind each answer.")

with st.sidebar:
    st.subheader("Model access")
    st.write("Model credentials are read from your local `.env` file.")
    for provider in ("ollama", "openai", "gemini", "openai-compatible"):
        status = "Ready" if provider_ready(provider) else "Needs configuration"
        st.write(f"**{provider}** · {status}")
    st.caption("API keys are never displayed in the app.")

upload_tab, ask_tab, compare_tab = st.tabs(["1 · Upload documents", "2 · Ask a question", "3 · Compare configurations"])

with upload_tab:
    st.subheader("Add documents to the shared index")
    st.write("Documents are indexed into PostgreSQL/pgvector and Neo4j. Qdrant is populated from the same vector chunks when selected.")
    uploads = st.file_uploader(
        "Choose files",
        type=[suffix.lstrip(".") for suffix in sorted(ALLOWED_SUFFIXES)],
        accept_multiple_files=True,
    )
    if st.button("Upload and index", type="primary", disabled=not uploads):
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        saved = []
        for upload in uploads or []:
            suffix = Path(upload.name).suffix.lower()
            if suffix not in ALLOWED_SUFFIXES:
                continue
            digest = hashlib.sha256(upload.getvalue()).hexdigest()[:10]
            safe_name = Path(upload.name).name
            destination = UPLOAD_DIR / f"{digest}_{safe_name}"
            destination.write_bytes(upload.getvalue())
            saved.append(destination.name)
        if saved:
            with st.spinner("Ingesting documents and building the graph…"):
                try:
                    results = run_async(ingest_uploads())
                    st.success(f"Indexed {len(results)} new document(s).")
                    st.dataframe(results, use_container_width=True)
                    st.caption("Graph extraction can take longer because it runs an LLM for each chunk.")
                except Exception as exc:
                    st.error(f"Ingestion failed: {exc}")

with ask_tab:
    st.subheader("Ask over your indexed documents")
    with st.form("ask_form"):
        question = st.text_input("Question", placeholder="What are the main requirements in this document?")
        col1, col2, col3, col4 = st.columns(4)
        backend = col1.selectbox("Vector database", VECTOR_BACKENDS, index=0)
        mode = col2.selectbox("Retrieval approach", RETRIEVAL_MODES, index=2)
        provider = col3.selectbox("Model provider", PROVIDER_CHOICES, index=0)
        model = col4.text_input(
            "Model ID", value=configured_model(provider), key=f"ask_model_{provider}"
        )
        limit = st.slider("Maximum retrieved chunks", min_value=1, max_value=20, value=5)
        submitted = st.form_submit_button("Get answer", type="primary")

    if submitted and question.strip():
        chosen_model = model_id(provider, model)
        if not provider_ready(provider):
            st.error(f"Configure credentials for {provider} in `.env` before asking.")
        else:
            with st.spinner("Retrieving context and generating an answer…"):
                try:
                    outcome, generated = run_async(ask(question, backend, mode, chosen_model, limit))
                    st.markdown("### Answer")
                    st.write(generated.answer or generated.error or "No answer returned.")
                    st.markdown("### Configuration and run details")
                    st.json({
                        "vector_database": backend,
                        "graph_database": "Neo4j",
                        "retrieval_approach": mode,
                        "answer_model": chosen_model,
                        "embedding_model": os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
                        "graph_extraction_model": os.getenv("GRAPH_EXTRACTION_MODEL", "qwen3:0.6b"),
                        "top_k": limit,
                        "retrieval_latency_ms": round(outcome.latency_ms, 2),
                        "generation_latency_ms": round(generated.generation_latency_ms, 2),
                        "prompt_tokens": generated.prompt_tokens,
                        "completion_tokens": generated.completion_tokens,
                        "retrieved_chunks": outcome.num_results,
                        "retrieval_error": outcome.error or None,
                    })
                    if outcome.records:
                        st.markdown("### Retrieved sources")
                        st.dataframe([
                            {
                                "title": row.get("document_title") or row.get("source"),
                                "source": row.get("document_source") or row.get("source"),
                                "score": row.get("similarity") or row.get("fused_score"),
                                "excerpt": (row.get("content") or "")[:500],
                            }
                            for row in outcome.records
                        ], use_container_width=True)
                    if generated.error:
                        st.error(generated.error)
                except Exception as exc:
                    st.error(f"Question failed: {exc}")

with compare_tab:
    st.subheader("Run a reproducible comparison")
    st.write("Each selected retrieval mode, vector backend, and answer model is run over the repository's evaluation questions. Results include answer scores, recall, latency, token usage, and errors. The vector backend is not used by graph-only retrieval; Neo4j is the graph database in every run.")
    with st.form("benchmark_form"):
        selected_backends = st.multiselect("Vector databases", VECTOR_BACKENDS, default=["pgvector", "qdrant"])
        selected_modes = st.multiselect("Retrieval approaches", RETRIEVAL_MODES, default=list(RETRIEVAL_MODES))
        selected_providers = st.multiselect("Model providers", PROVIDER_CHOICES, default=["ollama"])
        model_inputs = {}
        for selected_provider in selected_providers:
            model_inputs[selected_provider] = st.text_input(
                f"{selected_provider} model ID(s), comma-separated",
                value=configured_model(selected_provider),
                key=f"benchmark_{selected_provider}",
            )
        benchmark_limit = st.slider("Retrieved chunks per question", 1, 20, 5, key="benchmark_limit")
        run_clicked = st.form_submit_button("Run comparison and create CSV", type="primary")

    if run_clicked:
        models = [
            model_id(provider_name, item.strip())
            for provider_name, value in model_inputs.items()
            if provider_ready(provider_name)
            for item in value.split(",") if item.strip()
        ]
        unconfigured = [name for name in selected_providers if not provider_ready(name)]
        if not selected_backends or not selected_modes or not models:
            st.error("Select at least one database, retrieval mode, and configured model.")
        elif unconfigured:
            st.error("Configure these providers first: " + ", ".join(unconfigured))
        else:
            with st.spinner("Running all selected combinations. This may take a while…"):
                try:
                    output = run_async(run_comparison(selected_backends, selected_modes, models, benchmark_limit))
                    st.success(f"Comparison complete: {output.relative_to(ROOT)}")
                    csv_bytes = output.read_bytes()
                    st.download_button("Download comparison CSV", csv_bytes, file_name=output.name, mime="text/csv")
                    st.dataframe(__import__("pandas").read_csv(output), use_container_width=True)
                except Exception as exc:
                    st.error(f"Comparison failed: {exc}")
