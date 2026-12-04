"""Cross-encoder reranker for Tier 2 recall.

Loads the model transiently on query, re-ranks candidates, then unloads.
Peak memory: ~200 MB while loaded, freed after each query.

``sentence-transformers`` is an optional extra. Reranking is a quality
enhancement, never a prerequisite: if the module is missing or broken, or the
model cannot be loaded or scored, the recall pipeline answers from raw Tier 1
hybrid order instead of failing. Import and model-load failures disable Tier 2
for the rest of the process; a scoring failure only affects the query that hit
it.
"""

from __future__ import annotations

import logging
import sys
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


def _pip_hint() -> str:
    """Install command pinned to the interpreter that actually runs hpm.

    The extra has to land in the interpreter that imports this module — for the
    MCP server that is the python pinned in ``.mcp.json``, not whatever ``pip``
    is first on ``PATH``. The package is named directly rather than via the
    ``.[reranker]`` extra because the PyPI name ``hpm`` belongs to an unrelated
    project, so ``pip install hpm[reranker]`` installs the wrong thing.
    """
    return f"{sys.executable} -m pip install sentence-transformers"


# Singleton management
_reranker: CrossEncoder | None = None

# Why Tier 2 is off for this process, once it is off. Sticky on purpose for the
# import and model-load stages: retrying a failed import — or a model download
# that cannot reach the hub — on every query would stall the single-threaded MCP
# dispatcher for the whole session. A failed *scoring* pass is not recorded here:
# it unloads and is retried on the next query.
_unavailable: BaseException | None = None

# The one-shot warning. A later, different failure does not re-warn: the operator
# only needs the reason once.
_warned = False


def _warn(exc: BaseException, stage: str) -> None:
    """Warn once per process about why Tier 2 is off or just failed."""
    global _warned
    if _warned:
        return
    _warned = True

    absent = (
        stage == "import"
        and isinstance(exc, ModuleNotFoundError)
        and exc.name == "sentence_transformers"
    )
    if absent:
        logger.warning(
            "sentence-transformers is not installed — reranking disabled. "
            "Install it for this interpreter with: %s",
            _pip_hint(),
        )
    elif stage == "import":
        # Installed but unusable: missing libgomp/torch, an ABI mismatch, or a
        # renamed symbol. Calling that "not installed" is a false diagnosis, and
        # a plain install does not fix an ABI mismatch — hence --force-reinstall.
        logger.warning(
            "sentence-transformers failed to import (%s: %s) — reranking disabled. "
            "Try: %s -m pip install --force-reinstall sentence-transformers",
            type(exc).__name__,
            exc,
            sys.executable,
        )
    elif stage == "load":
        logger.warning(
            "reranker model %s could not be loaded (%s: %s) — reranking disabled for "
            "this process. Check that the model can be downloaded or is cached.",
            RERANKER_MODEL,
            type(exc).__name__,
            exc,
        )
    else:
        # A scoring failure is not sticky: the model is unloaded and the next
        # query retries it. Saying "disabled for this process" here would send
        # the operator looking for a broken install that works fine.
        logger.warning(
            "reranker scoring failed (%s: %s) — this query answered from raw Tier 1 "
            "order; the model was unloaded and the next query will retry it.",
            type(exc).__name__,
            exc,
        )


def _get_reranker() -> CrossEncoder | None:
    """Load the cross-encoder model (lazy, transient).

    Returns ``None`` when Tier 2 is unavailable — the module is missing or
    broken, or the model cannot be constructed — in which case the caller
    returns raw hybrid-search results instead of failing.
    """
    global _reranker, _unavailable

    if _unavailable is not None:
        return None

    try:
        from sentence_transformers import CrossEncoder
    except Exception as exc:  # an optional extra must never take down recall
        _unavailable = exc
        _warn(exc, "import")
        return None

    if _reranker is None:
        logger.info("loading reranker model: %s", RERANKER_MODEL)
        try:
            _reranker = CrossEncoder(RERANKER_MODEL, device="cpu")
        except Exception as exc:
            # Weights not cached and the hub is unreachable, broken torch, OOM.
            _unavailable = exc
            _warn(exc, "load")
            return None
        logger.info("reranker loaded")
    return _reranker


def unload() -> None:
    """Unload the reranker model, freeing memory.

    Does not clear :data:`_unavailable`: availability is a per-process fact, and
    every caller calls this after each query.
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

    Args:
        query: The original user query.
        candidates: List of memory entries (from hybrid search).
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

    pairs: list[Any] = [(query, str(c["content"])) for c in candidates]
    try:
        scores = model.predict(pairs, show_progress_bar=False)
    except Exception as exc:
        # A failed score must not strand the ~200 MB model in a long-lived
        # process, and must not take down recall either.
        unload()
        _warn(exc, "predict")
        return candidates[:keep]

    for i, c in enumerate(candidates):
        c["rerank_score"] = float(scores[i])

    ranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)[:keep]
    logger.debug(
        "reranked %d candidates → kept %d (top score: %.4f)",
        len(candidates),
        len(ranked),
        ranked[0]["rerank_score"] if ranked else 0,
    )
    return ranked
