"""Shared pytest configuration.

Replaces the silent ``pytest.importorskip`` pattern with a session-level
hard import that fails the entire session loudly via ``pytest.UsageError``
when the native ``graph_verifier`` extension is not importable. A missing
native build is now indistinguishable from a real test failure in CI logs;
``pytest.importorskip`` is forbidden for first-party modules.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys

import pytest


def pytest_configure(config: pytest.Config) -> None:
    """Verify ``graph_verifier`` is importable before collecting any tests."""
    del config
    if importlib.util.find_spec("graph_verifier") is None:
        raise pytest.UsageError(
            "graph_verifier (native Rust extension) is not importable. "
            "Run `make build` (which invokes maturin) before pytest. "
            "If the venv has graph_verifier on its path but pytest still cannot "
            "import it, the Rust crate failed to compile — run "
            "`cd verifier && cargo build --release` and inspect errors."
        )

    try:
        importlib.import_module("graph_verifier")
    except ImportError as exc:  # pragma: no cover — surfaced via pytest UI
        raise pytest.UsageError(
            f"graph_verifier is on sys.path but failed to import: {exc!r}. "
            "Likely an ABI mismatch between the venv's Python and the compiled "
            "extension. Rebuild with `make clean && make build`."
        ) from exc


@pytest.fixture(scope="session")
def graph_verifier_module() -> object:
    """The imported native module, fetched once per session."""
    return importlib.import_module("graph_verifier")


@pytest.fixture
def gv(graph_verifier_module: object) -> object:
    """Short alias for the native module, scoped per-test."""
    return graph_verifier_module


def pytest_report_header(config: pytest.Config) -> list[str]:
    """Print resolved Python and graph_verifier versions in the test header."""
    del config
    lines = [f"python: {sys.version.split()[0]}"]
    try:
        gv = importlib.import_module("graph_verifier")
        lines.append(f"graph_verifier: {getattr(gv, '__version__', 'unknown')}")
    except ImportError:  # pragma: no cover
        lines.append("graph_verifier: NOT IMPORTABLE")
    return lines
