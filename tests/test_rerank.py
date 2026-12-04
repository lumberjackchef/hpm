"""Tests for the cross-encoder reranker."""

import logging
import sys
import types
from unittest.mock import patch

import numpy as np

from hpm import rerank

_LOGGER = "hpm.rerank"


class FakeCrossEncoder:
    """Stand-in that returns predictable scores."""

    def __init__(self, *args, **kwargs):
        pass

    def predict(self, pairs, show_progress_bar=False):
        # Return scores that match the input order: longer content = higher score
        return np.array([float(len(p[1])) for p in pairs])


class BrokenModule(types.ModuleType):
    """A module that imports but explodes on attribute access.

    Models a *present but unusable* ``sentence_transformers``: a missing
    ``libtorch``/``libgomp``, an ABI mismatch, a renamed ``CrossEncoder``, or a
    missing transitive dependency.
    """

    def __init__(self, name: str, exc: BaseException) -> None:
        super().__init__(name)
        self._exc = exc

    def __getattr__(self, attr: str):
        raise self._exc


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


def _reset_rerank_state(monkeypatch) -> None:
    """Clear the model and the sticky per-process availability state."""
    monkeypatch.setattr(rerank, "_reranker", None)
    monkeypatch.setattr(rerank, "_unavailable", None)
    monkeypatch.setattr(rerank, "_warned", False)


def _block_sentence_transformers(monkeypatch) -> None:
    """Make ``import sentence_transformers`` fail as if the extra is absent."""
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    _reset_rerank_state(monkeypatch)


def _install_module(monkeypatch, module) -> None:
    """Install a stand-in ``sentence_transformers`` module."""
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    _reset_rerank_state(monkeypatch)


def _install_broken_module(monkeypatch, exc: BaseException) -> None:
    """Install a ``sentence_transformers`` that imports but fails on use."""
    _install_module(monkeypatch, BrokenModule("sentence_transformers", exc))


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == _LOGGER]


def test_rerank_degrades_when_sentence_transformers_missing(monkeypatch, caplog):
    """Tier 2 degrades to raw hybrid order when the reranker extra is absent.

    ``sentence-transformers`` is an optional extra, so a stock install must not
    raise out of ``rerank()``. The absent module is simulated by poisoning
    ``sys.modules`` — ``None`` there makes the ``from sentence_transformers
    import CrossEncoder`` inside ``_get_reranker`` raise ``ModuleNotFoundError``
    regardless of whether the extra is installed locally.
    """
    _block_sentence_transformers(monkeypatch)
    candidates = [
        {"id": "1", "content": "short"},
        {"id": "2", "content": "a considerably longer piece of content"},
        {"id": "3", "content": "medium text"},
    ]

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        results = rerank.rerank("query", candidates, keep=2)

    # No exception, ``keep`` honoured, and the original hybrid order preserved.
    assert [r["id"] for r in results] == ["1", "2"]
    # Nothing was scored — the fallback is a plain slice, not a ranking.
    assert all("rerank_score" not in r for r in results)

    warnings = _warnings(caplog)
    assert any("is not installed" in m for m in warnings)
    # The hint must name the package, and must never send the operator to the
    # unrelated PyPI project called `hpm`.
    assert any("pip install sentence-transformers" in m for m in warnings)
    assert any(sys.executable in m for m in warnings)
    assert not any("pip install hpm" in m for m in warnings)


def test_rerank_degrades_without_reading_content(monkeypatch):
    """The fallback is strictly more tolerant than the rerank path.

    Candidates missing ``content`` would KeyError while scoring; on the degrade
    path they pass through untouched.
    """
    _block_sentence_transformers(monkeypatch)
    candidates = [{"id": "1"}, {"id": "2"}]
    assert rerank.rerank("query", candidates) == candidates


def test_get_reranker_returns_none_when_sentence_transformers_missing(monkeypatch):
    """The loader signals absence with ``None`` instead of raising."""
    _block_sentence_transformers(monkeypatch)
    assert rerank._get_reranker() is None


def test_broken_install_degrades_without_claiming_it_is_absent(monkeypatch, caplog):
    """A present-but-broken install degrades, and says so accurately.

    An ``OSError`` (missing shared library) is not the same thing as an absent
    extra: reporting "not installed" would send the operator to pip for a
    problem a plain install cannot fix.
    """
    _install_broken_module(monkeypatch, OSError("libgomp.so.1: cannot open shared object file"))

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        results = rerank.rerank("query", [{"id": "1", "content": "text"}], keep=5)

    assert [r["id"] for r in results] == ["1"]
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert "failed to import" in warnings[0]
    assert "OSError" in warnings[0]
    assert "is not installed" not in warnings[0]


def test_import_error_from_inside_the_package_is_not_reported_as_absent(monkeypatch, caplog):
    """A renamed symbol (ImportError, not ModuleNotFoundError) is a broken install."""
    _install_broken_module(
        monkeypatch,
        ImportError("cannot import name 'CrossEncoder' from 'sentence_transformers'"),
    )

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        assert rerank.rerank("query", [{"id": "1", "content": "text"}]) == [
            {"id": "1", "content": "text"}
        ]

    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert "is not installed" not in warnings[0]


def test_missing_transitive_dependency_is_not_reported_as_absent(monkeypatch, caplog):
    """A nested ``ModuleNotFoundError`` names the *dependency*, not the extra.

    ``ModuleNotFoundError.name`` is the deciding signal: 'torch' means this extra
    is installed but its dependency is not, which is a repair, not an install.
    """
    missing_torch = ModuleNotFoundError("No module named 'torch'", name="torch")
    _install_broken_module(monkeypatch, missing_torch)

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        rerank.rerank("query", [{"id": "1", "content": "text"}])

    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert "failed to import" in warnings[0]
    assert "'torch'" in warnings[0]
    assert "is not installed" not in warnings[0]


def test_model_load_failure_degrades_and_stops_retrying(monkeypatch, caplog):
    """A model that cannot be constructed degrades recall instead of failing it.

    The offline case: the extra is installed, but the 200 MB weights are neither
    cached nor reachable. ``memory-find`` must not turn into a JSON-RPC internal
    error, and a long-lived server must not re-attempt a doomed download per
    request.
    """
    attempts: list[str] = []

    module = types.ModuleType("sentence_transformers")

    def _cannot_load(*args, **kwargs):
        attempts.append(kwargs.get("device", "?"))
        raise OSError("We couldn't connect to 'https://huggingface.co' to load this model")

    setattr(module, "CrossEncoder", _cannot_load)
    _install_module(monkeypatch, module)

    candidates = [{"id": "1", "content": "short"}, {"id": "2", "content": "longer content"}]
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        first = rerank.rerank("query", candidates, keep=1)
        second = rerank.rerank("query", candidates, keep=1)

    assert [r["id"] for r in first] == ["1"]
    assert [r["id"] for r in second] == ["1"]
    assert all("rerank_score" not in r for r in first)
    # One failed load, not one per query.
    assert attempts == ["cpu"]
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert "could not be loaded" in warnings[0]
    assert "disabled for this process" in warnings[0]
    assert "huggingface.co" in warnings[0]


def test_predict_failure_degrades_frees_the_model_and_retries(monkeypatch, caplog):
    """A scoring failure degrades, unloads, and is retried on the next query.

    Unlike an unimportable or unloadable module, a failed *scoring* pass can be
    transient (a first-call tokenizer hiccup, memory pressure on one batch), so
    it unloads the ~200 MB model instead of pinning it, and does not mark Tier 2
    permanently unavailable.
    """
    loaded: list[str] = []

    class ExplodingEncoder(FakeCrossEncoder):
        def __init__(self, *args, **kwargs):
            loaded.append("load")

        def predict(self, pairs, show_progress_bar=False):
            raise RuntimeError("CUDA out of memory")

    module = types.ModuleType("sentence_transformers")
    setattr(module, "CrossEncoder", ExplodingEncoder)
    _install_module(monkeypatch, module)

    candidates = [{"id": "1", "content": "short"}, {"id": "2", "content": "longer content"}]
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        first = rerank.rerank("query", candidates, keep=2)
        second = rerank.rerank("query", candidates, keep=2)

    # Original order kept, no partial scores, and the model is not retained.
    assert [r["id"] for r in first] == ["1", "2"]
    assert [r["id"] for r in second] == ["1", "2"]
    assert all("rerank_score" not in r for r in first)
    assert rerank._reranker is None
    # Retried with a fresh model, not marked unavailable for the process.
    assert loaded == ["load", "load"]
    assert rerank._unavailable is None
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert "RuntimeError" in warnings[0]
    # A scoring failure is per-query: the warning must not claim Tier 2 is off
    # for the process, and must not send the operator to check the download.
    assert "scoring failed" in warnings[0]
    assert "disabled for this process" not in warnings[0]
    assert "cached" not in warnings[0]


def test_missing_reranker_warning_fires_once_per_process(monkeypatch, caplog):
    """The warning is per-process, not per query.

    The MCP server (``memory-find``) reranks on every request in a process that
    lives for the whole session; warning per call would write an identical
    stderr line per request. ``unload()`` must not re-arm it either — every
    caller calls ``unload()`` after each query.
    """
    _block_sentence_transformers(monkeypatch)

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        rerank.rerank("query", [{"id": "1", "content": "content"}])
        rerank.unload()
        rerank.rerank("query", [{"id": "2", "content": "content"}])

    warnings = [r for r in caplog.records if r.name == _LOGGER and r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "is not installed" in warnings[0].getMessage()
