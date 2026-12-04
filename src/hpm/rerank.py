"""Cross-encoder reranker for Tier 2 recall.

Loads the model transiently on query, re-ranks candidates, then unloads.
Peak memory: ~200 MB while loaded, freed after each query.

``sentence-transformers`` is an optional extra. Reranking is a quality
enhancement, never a prerequisite: if the module is missing or broken, or the
model cannot be loaded or scored, the recall pipeline answers from raw Tier 1
hybrid order instead of failing. A missing/broken module disables Tier 2 for the
rest of the process (an install needs a restart); load and scoring failures pause
it for :data:`RERANK_RETRY_SECONDS` and are retried after that.
"""

from __future__ import annotations

import logging
import re
import shlex
import sys
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - import-time only
    from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

# Default model — lightweight cross-encoder, good balance of speed/quality
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# How many candidates to feed the reranker (top-N from hybrid search)
RERANK_CANDIDATES = 10

# How many to keep after reranking
RERANK_KEEP = 5

# How long Tier 2 stays paused after a model-load or scoring failure. The causes
# are usually transient (hub unreachable while the VPN comes up, momentary
# memory pressure), and the MCP server lives for days, so a failure must not
# disable reranking until restart. The pause also bounds the retry cost that a
# single-threaded dispatcher would otherwise pay on every request.
RERANK_RETRY_SECONDS = 60.0

# Stages that cannot heal without a restart (the package is absent or broken).
_STICKY_STAGES = ("absent", "broken")

# Install command for the extra. The interpreter that imported this module is
# the one that must receive the package — for the MCP server that is the python
# pinned in the client config, not whatever ``pip`` is first on ``PATH``.
_RERANKER_REQUIREMENT = "sentence-transformers>=3.0.0"


def _pip_hint() -> str:
    """Install command pinned to the interpreter that actually runs hpm.

    The package is named directly rather than via the ``.[reranker]`` extra
    because this module cannot assume the process cwd is an hpm checkout (the MCP
    server's cwd belongs to the client). The PyPI name ``hpm`` belongs to an
    unrelated project, so ``pip install hpm[reranker]`` is never an option — the
    docs use ``pip install -e '.[reranker]'`` for checkout installs.
    """
    return f"{shlex.quote(sys.executable)} -m pip install '{_RERANKER_REQUIREMENT}'"


# Singleton management
_reranker: CrossEncoder | None = None

# Why Tier 2 is off, as a short redacted string — deliberately NOT the exception
# object: keeping the exception alive keeps its traceback alive, and a failed
# ``CrossEncoder.__init__`` frame pins the half-built model (and the ~200 MB of
# weights it already allocated) for the life of the process.
_unavailable: str | None = None

# When the pause ends (``time.monotonic()`` deadline). ``None`` means "never
# retry", which only sticky stages use.
_retry_at: float | None = None

# The stage whose warning has already been printed. A scoring failure is per
# query, so a later sticky-stage failure escalates and warns again — the earlier
# "the next query will retry it" message has just become false.
_warned_stage: str | None = None


def _describe(exc: BaseException) -> str:
    """One short, redacted line about *exc* for an always-on warning.

    Third-party exception text routinely carries pre-signed URLs
    (``…?X-Amz-Signature=…``), proxy credentials (``…://user:pass@host``) or a
    fragment of the input, and these warnings land in MCP client logs, journals
    and terminal scrollback. Keep the shape, drop the secrets; full detail is at
    DEBUG.
    """
    text = " ".join(str(exc).split())
    text = re.sub(r"://[^/@\s]+@", "://<redacted>@", text)
    text = re.sub(r"\?[^\s'\"]*", "?<redacted>", text)
    if len(text) > 200:
        text = text[:197] + "..."
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def _mark_unavailable(stage: str, detail: str) -> None:
    """Record why Tier 2 is off and when it may be retried."""
    global _unavailable, _retry_at
    _unavailable = detail
    _retry_at = None if stage in _STICKY_STAGES else time.monotonic() + RERANK_RETRY_SECONDS


def _reset_availability() -> None:
    """Clear the pause so the next query tries Tier 2 again."""
    global _unavailable, _retry_at
    _unavailable = None
    _retry_at = None


def _warn(stage: str, detail: str) -> None:
    """Warn about the current reason Tier 2 is off — once per stage transition."""
    global _warned_stage
    escalate = _warned_stage == "predict" and stage != "predict"
    if _warned_stage is not None and not escalate:
        return
    _warned_stage = stage
    logger.debug("reranker unavailable (stage=%s): %s", stage, detail, exc_info=True)

    if stage == "absent":
        logger.warning(
            "sentence-transformers is not installed — reranking disabled. Install it for this "
            "interpreter with: %s — then restart the MCP server if one is running.",
            _pip_hint(),
        )
    elif stage == "broken":
        # Installed but unusable: a missing shared library, a torch/ABI mismatch,
        # or a renamed symbol. A plain install fixes none of those, and calling it
        # "not installed" would be a false diagnosis.
        logger.warning(
            "sentence-transformers failed to import (%s) — reranking disabled. Reinstall the "
            "wheel for this interpreter with: %s --force-reinstall, and check the torch/C "
            "runtime it links against. A repair needs a restart of the MCP server.",
            detail,
            _pip_hint(),
        )
    elif stage == "load":
        logger.warning(
            "reranker model %s could not be loaded (%s) — Tier 2 paused for %ds, retried on the "
            "next query after that. Check that the model can be downloaded or is cached.",
            RERANKER_MODEL,
            detail,
            int(RERANK_RETRY_SECONDS),
        )
    else:
        logger.warning(
            "reranker scoring failed (%s) — this query answered from raw Tier 1 order; Tier 2 "
            "is paused for %ds, then retried.",
            detail,
            int(RERANK_RETRY_SECONDS),
        )


def _get_reranker() -> CrossEncoder | None:
    """Load the cross-encoder model (lazy, transient).

    Returns ``None`` while Tier 2 is unavailable — the module is missing or
    broken, the model cannot be constructed, or a pause is still in effect — in
    which case the caller returns raw hybrid-search results instead of failing.
    """
    global _reranker

    if _unavailable is not None:
        if _retry_at is None or time.monotonic() < _retry_at:
            return None
        _reset_availability()

    try:
        from sentence_transformers import CrossEncoder
    except Exception as exc:  # an optional extra must never take down recall
        absent = isinstance(exc, ModuleNotFoundError) and exc.name == "sentence_transformers"
        stage = "absent" if absent else "broken"
        detail = _describe(exc)
        _mark_unavailable(stage, detail)
        _warn(stage, detail)
        return None

    if _reranker is None:
        logger.info("loading reranker model: %s", RERANKER_MODEL)
        try:
            _reranker = CrossEncoder(RERANKER_MODEL, device="cpu")
        except Exception as exc:
            # Weights not cached and the hub unreachable, broken torch, OOM.
            detail = _describe(exc)
            _mark_unavailable("load", detail)
            _warn("load", detail)
            return None
        logger.info("reranker loaded")
    return _reranker


def unload() -> None:
    """Unload the reranker model, freeing memory.

    Does not touch availability: whether Tier 2 may run is governed by
    :data:`_unavailable` / :data:`_retry_at`. Every caller calls this after each
    query (see :func:`rerank`).
    """
    global _reranker
    _reranker = None
    logger.info("reranker unloaded")


def rerank(
    query: str,
    candidates: list[dict[str, Any]],
    keep: int = RERANK_KEEP,
) -> list[dict[str, Any]]:
    """Re-rank candidate memories by relevance to *query*.

    Callers must call :func:`unload` once the results have been used — this
    function keeps the model resident so a single query pays the load once.

    Args:
        query: The original user query.
        candidates: List of memory entries (from hybrid search). Entries are
            mutated in place with a ``rerank_score`` (all of them, not only the
            kept ones); the returned list is a new list.
        keep: How many top results to return.

    Returns:
        The ``keep`` most relevant candidates. Normally sorted by relevance
        with a ``rerank_score`` field added; when the reranker is unavailable
        the input order (Tier 1 hybrid order) is preserved and no score is
        added.
    """
    if not candidates:
        return []

    model = _get_reranker()
    if model is None:
        logger.debug("reranker unavailable — returning raw candidates")
        return candidates[:keep]

    try:
        pairs: list[Any] = [(query, str(c["content"])) for c in candidates]
        scores = model.predict(pairs, show_progress_bar=False)
        if len(scores) != len(candidates):
            raise ValueError(
                f"reranker returned {len(scores)} scores for {len(candidates)} candidates"
            )
        # Convert before mutating anything: a bad element must not leave the
        # caller's dicts half-scored.
        rerank_scores = [float(s) for s in scores]
    except Exception as exc:
        # A failed score must not take down recall, and must not strand the
        # ~200 MB model in a long-lived process.
        unload()
        detail = _describe(exc)
        _mark_unavailable("predict", detail)
        _warn("predict", detail)
        return candidates[:keep]

    for i, c in enumerate(candidates):
        c["rerank_score"] = rerank_scores[i]

    ranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)[:keep]
    logger.debug(
        "reranked %d candidates → kept %d (top score: %.4f)",
        len(candidates),
        len(ranked),
        ranked[0]["rerank_score"] if ranked else 0,
    )
    return ranked
