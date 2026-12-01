"""Shared test fixtures/stubs.

These tests exercise the pure retrieval/scoring/routing LOGIC offline, with no
Postgres, Neo4j, Ollama, or network access. Heavy optional imports pulled in by
the modules under test are stubbed here so the logic can be imported and unit
tested in CI.
"""

import sys
import types

import pytest

# Stub optional imports pulled in at MODULE-IMPORT time by modules under test, so test
# collection works without them installed. Guarded so the real packages are used when
# present (e.g. on a developer machine or CI with requirements installed).
if "dotenv" not in sys.modules:
    try:
        import dotenv  # noqa: F401
    except ImportError:
        _dotenv = types.ModuleType("dotenv")
        _dotenv.load_dotenv = lambda *a, **k: None
        sys.modules["dotenv"] = _dotenv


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
