"""Cross-encoder reranker for Tier 2 recall.

Loads the model transiently on query, re-ranks candidates, then unloads.
Peak memory: ~200 MB while loaded, freed after each query.

``sentence-transformers`` is an optional extra. Reranking is a quality
enhancement, never a prerequisite: when it is unavailable the recall pipeline
runs on raw Tier 1 hybrid order instead of failing.
"""

from __future__ import annotations

import logging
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

# Install hint. This project is installed from a checkout, and the PyPI name
# ``hpm`` belongs to an unrelated package — never recommend ``pip install hpm``.
RERANKER_INSTALL_HINT = "pip install -e '.[reranker]' (or: pip install sentence-transformers)"

# Singleton management
_reranker: CrossEncoder | None = None

# Flipped once the "reranking unavailable" warning has fired. The MCP server
# reranks on every ``memory-find`` request in a process that lives for the whole
# session, so warning per call would emit one identical line per request.
_warned_unavailable = False


def _warn_unavailable(exc: BaseException) -> None:
    """Log why reranking is off — once per process."""
    global _warned_unavailable
    if _warned_unavailable:
        return
    _warned_unavailable = True

    if isinstance(exc, ModuleNotFoundError) and exc.name == "sentence_transformers":
        logger.warning(
            "sentence-transformers is not installed — reranking disabled. Install with: %s",
            RERANKER_INSTALL_HINT,
        )
    else:
        # Installed but unusable (missing libtorch, ABI mismatch, renamed
        # symbol): reporting "not installed" would send the operator to pip for a
        # problem pip cannot fix.
        logger.warning(
            "sentence-transformers failed to import (%s: %s) — reranking disabled. "
            "Repair the install with: %s",
            type(exc).__name__,
            exc,
            RERANKER_INSTALL_HINT,
        )


def _get_reranker() -> CrossEncoder | None:
    """Load the cross-encoder model (lazy, transient).

    Returns ``None`` when the ``reranker`` extra is absent or broken, in which
    case the caller returns raw hybrid-search results instead of failing.
    """
    global _reranker

    try:
        from sentence_transformers import CrossEncoder
    except Exception as exc:  # an optional extra must never take down recall
        _warn_unavailable(exc)
        return None

    if _reranker is None:
        logger.info("loading reranker model: %s", RERANKER_MODEL)
        _reranker = CrossEncoder(RERANKER_MODEL, device="cpu")
        logger.info("reranker loaded")
    return _reranker


def unload() -> None:
    """Unload the reranker model, freeing memory."""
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
    scores = model.predict(pairs, show_progress_bar=False)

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
