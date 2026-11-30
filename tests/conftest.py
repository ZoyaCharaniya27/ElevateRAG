"""Shared test fixtures/stubs.

These tests exercise the pure retrieval/scoring/routing LOGIC offline, with no
Postgres, Neo4j, Ollama, or network access. Heavy optional imports pulled in by
the modules under test are stubbed here so the logic can be imported and unit
tested in CI.
"""

import sys
import types

import pytest


@pytest.fixture(autouse=True)
def _stub_heavy_imports(monkeypatch):
    """Stub agent.vector_store so benchmark.retrieval imports without real deps."""
    if "agent.vector_store" not in sys.modules:
        vs = types.ModuleType("agent.vector_store")

        class BaseVectorStore:  # minimal stand-in used only for typing imports
            pass

        vs.BaseVectorStore = BaseVectorStore
        # Ensure a parent 'agent' package exists and is a real package path.
        import pathlib

        if "agent" not in sys.modules:
            pkg = types.ModuleType("agent")
            pkg.__path__ = [str(pathlib.Path(__file__).resolve().parent.parent / "agent")]
            sys.modules["agent"] = pkg
        sys.modules["agent.vector_store"] = vs
    yield
