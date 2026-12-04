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
    missing transitive dependency. ``accesses`` records every attribute the
    import machinery probes, which is how the negative cache is pinned: a second
    import attempt adds to it.
    """

    def __init__(self, name: str, exc: BaseException) -> None:
        super().__init__(name)
        self._exc = exc
        self.accesses: list[str] = []

    def __getattr__(self, attr: str):
        self.accesses.append(attr)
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
def test_rerank_single_candidate(mock_get):
    """rerank with one candidate returns it."""
    mock_get.return_value = FakeCrossEncoder()
    candidates = [{"id": "1", "content": "test"}]
    results = rerank.rerank("query", candidates)
    assert len(results) == 1
    assert results[0]["id"] == "1"


def test_unload_no_error():
    """unload can be called even if model wasn't loaded."""
    rerank.unload()  # should not raise


def _reset_rerank_state(monkeypatch) -> None:
    """Clear the model and the availability/pause state."""
    monkeypatch.setattr(rerank, "_reranker", None)
    monkeypatch.setattr(rerank, "_unavailable", None)
    monkeypatch.setattr(rerank, "_retry_at", None)
    monkeypatch.setattr(rerank, "_warned_stage", None)


def _block_sentence_transformers(monkeypatch) -> None:
    """Make ``import sentence_transformers`` fail as if the extra is absent."""
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    _reset_rerank_state(monkeypatch)


def _install_module(monkeypatch, module) -> None:
    """Install a stand-in ``sentence_transformers`` module."""
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    _reset_rerank_state(monkeypatch)


def _install_broken_module(monkeypatch, exc: BaseException) -> BrokenModule:
    """Install a ``sentence_transformers`` that imports but fails on use."""
    module = BrokenModule("sentence_transformers", exc)
    _install_module(monkeypatch, module)
    return module


def _install_encoder(monkeypatch, encoder) -> None:
    """Install a module whose ``CrossEncoder`` is *encoder*."""
    module = types.ModuleType("sentence_transformers")
    setattr(module, "CrossEncoder", encoder)
    _install_module(monkeypatch, module)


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
    # The hint must name the package and the running interpreter, and must never
    # send the operator to the unrelated PyPI project called `hpm`.
    assert any("pip install" in m and "sentence-transformers>=3.0.0" in m for m in warnings)
    assert any(sys.executable in m for m in warnings)
    assert not any("pip install hpm" in m for m in warnings)


def test_rerank_degrades_without_reading_content(monkeypatch):
    """The fallback is strictly more tolerant than the scoring path.

    Candidates missing ``content`` would KeyError while building pairs; on the
    degrade path they pass through untouched.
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
    assert "--force-reinstall" in warnings[0]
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


def test_failed_import_is_not_retried(monkeypatch):
    """A broken install is diagnosed once, not once per query.

    In the long-lived MCP server a per-query retry would pay the failing import
    (and the library's own stderr noise) on every ``memory-find`` request while
    the warning itself is already spent.
    """
    module = _install_broken_module(monkeypatch, ImportError("libgomp missing"))
    candidates = [{"id": "1", "content": "text"}]

    rerank.rerank("query", candidates)
    first_attempt = len(module.accesses)
    assert first_attempt > 0

    rerank.unload()
    rerank.rerank("query", candidates)

    assert len(module.accesses) == first_attempt


def test_model_load_failure_degrades_and_does_not_retry_immediately(monkeypatch, caplog):
    """A model that cannot be constructed degrades recall instead of failing it.

    The offline case: the extra is installed, but the 200 MB weights are neither
    cached nor reachable. ``memory-find`` must not turn into a JSON-RPC internal
    error, and the pause must stop a single-threaded dispatcher from retrying a
    doomed download on every request.
    """
    attempts: list[str] = []

    def _cannot_load(*args, **kwargs):
        attempts.append(kwargs.get("device", "?"))
        raise OSError("We couldn't connect to 'https://huggingface.co' to load this model")

    _install_encoder(monkeypatch, _cannot_load)

    candidates = [{"id": "1", "content": "short"}, {"id": "2", "content": "longer content"}]
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        first = rerank.rerank("query", candidates, keep=1)
        second = rerank.rerank("query", candidates, keep=1)

    assert [r["id"] for r in first] == ["1"]
    assert [r["id"] for r in second] == ["1"]
    assert all("rerank_score" not in r for r in first)
    # One failed load inside the pause, not one per query.
    assert attempts == ["cpu"]
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert "could not be loaded" in warnings[0]
    assert "huggingface.co" in warnings[0]
    # The recorded reason is a plain string: an exception object would keep its
    # traceback — and the half-built model — alive for the process lifetime.
    assert isinstance(rerank._unavailable, str)


def test_load_failure_is_retried_after_the_pause(monkeypatch, caplog):
    """A transient load failure must not disable Tier 2 for a days-long session."""
    attempts: list[str] = []

    def _cannot_load(*args, **kwargs):
        attempts.append("load")
        raise OSError("hub unreachable")

    _install_encoder(monkeypatch, _cannot_load)
    monkeypatch.setattr(rerank, "RERANK_RETRY_SECONDS", 0.0)

    candidates = [{"id": "1", "content": "text"}]
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        rerank.rerank("query", candidates)
        rerank.rerank("query", candidates)

    assert attempts == ["load", "load"]
    # Same stage twice: still one warning.
    assert len(_warnings(caplog)) == 1


def test_predict_failure_degrades_and_pauses(monkeypatch, caplog):
    """A scoring failure degrades, unloads, and pauses Tier 2.

    A failed scoring pass must not strand the ~200 MB model, and must not be
    retried on the very next request (a permanently broken scoring path would
    otherwise reload the model per query).
    """
    loaded: list[str] = []

    class ExplodingEncoder(FakeCrossEncoder):
        def __init__(self, *args, **kwargs):
            loaded.append("load")

        def predict(self, pairs, show_progress_bar=False):
            raise RuntimeError("CUDA out of memory")

    _install_encoder(monkeypatch, ExplodingEncoder)

    candidates = [{"id": "1", "content": "short"}, {"id": "2", "content": "longer content"}]
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        first = rerank.rerank("query", candidates, keep=2)
        rerank.unload()
        second = rerank.rerank("query", candidates, keep=2)

    # Original order kept, no partial scores, and the model is not retained.
    assert [r["id"] for r in first] == ["1", "2"]
    assert [r["id"] for r in second] == ["1", "2"]
    assert all("rerank_score" not in r for r in first)
    assert rerank._reranker is None
    assert loaded == ["load"]

    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert "scoring failed" in warnings[0]
    assert "RuntimeError" in warnings[0]
    # It is a pause, not a process-wide disablement.
    assert "disabled" not in warnings[0]


def test_predict_failure_is_retried_after_the_pause(monkeypatch, caplog):
    """After the pause, scoring is attempted again with a fresh model."""
    loaded: list[str] = []

    class ExplodingEncoder(FakeCrossEncoder):
        def __init__(self, *args, **kwargs):
            loaded.append("load")

        def predict(self, pairs, show_progress_bar=False):
            raise RuntimeError("CUDA out of memory")

    _install_encoder(monkeypatch, ExplodingEncoder)
    monkeypatch.setattr(rerank, "RERANK_RETRY_SECONDS", 0.0)

    candidates = [{"id": "1", "content": "text"}]
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        rerank.rerank("query", candidates)
        rerank.rerank("query", candidates)

    assert loaded == ["load", "load"]
    assert len(_warnings(caplog)) == 1


def test_scoring_failure_after_a_predict_failure_still_warns(monkeypatch, caplog):
    """A sticky reason must be reported even after a per-query warning.

    The scoring warning promises a retry; if the retry cannot even load the
    model, the operator needs to see that, or the last word they got is a false
    "it will retry".
    """
    state = {"load_fails": False}

    class Encoder:
        def __init__(self, *args, **kwargs):
            if state["load_fails"]:
                raise OSError("hub unreachable")

        def predict(self, pairs, show_progress_bar=False):
            raise RuntimeError("CUDA out of memory")

    _install_encoder(monkeypatch, Encoder)
    monkeypatch.setattr(rerank, "RERANK_RETRY_SECONDS", 0.0)

    candidates = [{"id": "1", "content": "text"}]
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        rerank.rerank("query", candidates)  # scoring failure warns
        state["load_fails"] = True
        rerank.rerank("query", candidates)  # load failure on the retry

    warnings = _warnings(caplog)
    assert len(warnings) == 2
    assert "scoring failed" in warnings[0]
    assert "could not be loaded" in warnings[1]
    assert rerank._warned_stage == "load"


def test_score_shape_mismatch_degrades_without_partial_scores(monkeypatch, caplog):
    """A short score vector degrades instead of raising after half-stamping.

    ``float(scores[i])`` used to run outside every guard, so a malformed predict
    result raised out of ``rerank()`` (a -32603 on MCP ``memory-find``) with the
    first candidates already carrying ``rerank_score``.
    """

    class ShortEncoder(FakeCrossEncoder):
        def predict(self, pairs, show_progress_bar=False):
            return np.array([0.5])  # fewer scores than candidates

    _install_encoder(monkeypatch, ShortEncoder)
    candidates = [{"id": "1", "content": "a"}, {"id": "2", "content": "bb"}]

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        results = rerank.rerank("query", candidates, keep=2)

    assert [r["id"] for r in results] == ["1", "2"]
    assert all("rerank_score" not in r for r in candidates)
    assert "scoring failed" in _warnings(caplog)[0]


def test_two_dimensional_scores_degrade(monkeypatch, caplog):
    """A (n, 2) score array is a scoring failure, not a TypeError to the caller."""

    class MatrixEncoder(FakeCrossEncoder):
        def predict(self, pairs, show_progress_bar=False):
            return np.ones((len(pairs), 2))

    _install_encoder(monkeypatch, MatrixEncoder)
    candidates = [{"id": "1", "content": "a"}, {"id": "2", "content": "bb"}]

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        results = rerank.rerank("query", candidates, keep=2)

    assert [r["id"] for r in results] == ["1", "2"]
    assert all("rerank_score" not in r for r in candidates)


def test_candidate_without_content_degrades_on_the_scoring_path(monkeypatch, caplog):
    """A malformed candidate must not raise once the model is available either."""

    class StrictEncoder(FakeCrossEncoder):
        def predict(self, pairs, show_progress_bar=False):
            return np.array([1.0] * len(pairs))

    _install_encoder(monkeypatch, StrictEncoder)
    candidates = [{"id": "1"}, {"id": "2", "content": "b"}]

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        results = rerank.rerank("query", candidates, keep=2)

    assert [r["id"] for r in results] == ["1", "2"]
    assert all("rerank_score" not in r for r in candidates)


def test_warning_redacts_credentials_and_query_strings(monkeypatch, caplog):
    """Third-party exception text reaches always-on logs, so it must be redacted."""

    class LeakyEncoder(FakeCrossEncoder):
        def predict(self, pairs, show_progress_bar=False):
            raise RuntimeError(
                "hub timeout https://user:s3cr3t@mirror.internal/models/x?X-Amz-Signature=deadbeef"
            )

    _install_encoder(monkeypatch, LeakyEncoder)

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        rerank.rerank("query", [{"id": "1", "content": "text"}])

    message = _warnings(caplog)[0]
    assert "s3cr3t" not in message
    assert "deadbeef" not in message
    assert "<redacted>" in message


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
