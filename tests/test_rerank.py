"""Tests for the cross-encoder reranker."""

import logging
import sys
from unittest.mock import patch

import numpy as np
import pytest

from hpm import rerank


class FakeCrossEncoder:
    """Stand-in that returns predictable scores."""

    def __init__(self, *args, **kwargs):
        pass

    def predict(self, pairs, show_progress_bar=False):
        # Return scores that match the input order: longer content = higher score
        return np.array([float(len(p[1])) for p in pairs])


@patch("hpm.rerank._get_reranker")
def test_rerank_returns_top_k(mock_get):
    """rerank returns the top keep results."""
    mock_get.return_value = FakeCrossEncoder()
    candidates = [
        {"id": "1", "content": "short"},
        {"id": "2", "content": "medium length text"},
        {"id": "3", "content": "this is the longest content here"},
    ]
    results = rerank.rerank("test query", candidates, keep=2)
    assert len(results) == 2
    # Longest content should rank highest
    assert results[0]["id"] == "3"
    assert results[1]["id"] == "2"


@patch("hpm.rerank._get_reranker")
def test_rerank_adds_rerank_score(mock_get):
    """Each result gets a rerank_score field."""
    mock_get.return_value = FakeCrossEncoder()
    candidates = [{"id": "1", "content": "test"}]
    results = rerank.rerank("query", candidates)
    assert "rerank_score" in results[0]
    assert isinstance(results[0]["rerank_score"], float)


@patch("hpm.rerank._get_reranker")
def test_rerank_empty(mock_get):
    """rerank returns empty list for empty input."""
    mock_get.return_value = FakeCrossEncoder()
    assert rerank.rerank("query", []) == []


@patch("hpm.rerank._get_reranker")
def test_rerank_singleton(mock_get):
    """rerank single candidate returns it."""
    mock_get.return_value = FakeCrossEncoder()
    candidates = [{"id": "1", "content": "test"}]
    results = rerank.rerank("query", candidates)
    assert len(results) == 1
    assert results[0]["id"] == "1"


def test_unload_no_error():
    """unload can be called even if model wasn't loaded."""
    rerank.unload()  # should not raise


def test_rerank_degrades_when_sentence_transformers_missing(monkeypatch, caplog):
    """Tier 2 degrades to raw hybrid order when the reranker extra is absent.

    ``sentence-transformers`` is an optional dependency (``hpm[reranker]``), so a
    default ``pip install hpm`` must not raise out of ``rerank()``. The absent
    module is simulated by poisoning ``sys.modules`` — ``None`` there makes the
    ``from sentence_transformers import CrossEncoder`` inside ``_get_reranker``
    raise ``ImportError`` regardless of whether the extra is installed locally.
    """
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    monkeypatch.setattr(rerank, "_warned_absent", False)
    candidates = [
        {"id": "1", "content": "short"},
        {"id": "2", "content": "a considerably longer piece of content"},
        {"id": "3", "content": "medium text"},
    ]

    with caplog.at_level(logging.WARNING, logger="hpm.rerank"):
        results = rerank.rerank("query", candidates, keep=2)

    # No exception, ``keep`` honoured, and the original hybrid order preserved.
    assert [r["id"] for r in results] == ["1", "2"]
    # Nothing was scored — the fallback is a plain slice, not a ranking.
    assert all("rerank_score" not in r for r in results)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("sentence-transformers not installed" in m for m in warnings)
    assert any("hpm[reranker]" in m for m in warnings)


def test_get_reranker_returns_none_when_sentence_transformers_missing(monkeypatch):
    """The loader signals absence with ``None`` instead of raising."""
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    monkeypatch.setattr(rerank, "_warned_absent", False)
    monkeypatch.setattr(rerank, "_reranker", FakeCrossEncoder())
    assert rerank._get_reranker() is None


def test_missing_reranker_warning_fires_once_per_process(monkeypatch, caplog):
    """The warning is per-process, not per query.

    ``hpm_mcp_server.py`` reranks on every ``memory_answer`` call in a process
    that lives for the whole session; warning per call would write an identical
    stderr line per request. ``unload()`` must not re-arm it either — every
    caller calls ``unload()`` after each query.
    """
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    monkeypatch.setattr(rerank, "_warned_absent", False)
    candidates = [{"id": "1", "content": "content"}]

    with caplog.at_level(logging.WARNING, logger="hpm.rerank"):
        rerank.rerank("query", candidates)
        rerank.unload()
        rerank.rerank("query", [{"id": "2", "content": "content"}])

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "sentence-transformers not installed" in warnings[0].getMessage()

