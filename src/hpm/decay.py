"""Decay evaluator and spot-check loop for memory hygiene.

Computes exponential decay scores and runs an LLM-based spot-check on the
lowest-scoring entries to catch stale information that doesn't get corrected
through normal use.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import Any

from . import llm
from .db import run_in_write_transaction

logger = logging.getLogger(__name__)

SPOT_CHECK_COUNT = 5
SPOT_CHECK_SYSTEM_PROMPT = (
    "You are a memory quality auditor. Rate each memory entry below as one of:\n"
    "STALE - Information is outdated or no longer accurate\n"
    "QUESTIONABLE - Might be inaccurate, worth reviewing\n"
    "VALID - Still accurate and useful\n"
    "INSUFFICIENT - Not enough context to judge\n\n"
    "Output one rating per line in this format:\n"
    "<index>: <RATING> - brief reason"
)


def run_spot_check(
    conn: "sqlite3.Connection",
    model: str | None = None,
) -> list[dict[str, Any]]:
    """Sample the lowest-scoring entries and rate them via LLM.

    Adjusts scores based on ratings:
      STALE       → score -= 0.3
      QUESTIONABLE → score -= 0.1
      VALID       → score += 0.05
      (clamped to [0.0, 1.0])

    Returns the list of checked entries with their ratings.
    """
    rows = conn.execute(
        "SELECT id, content, timestamp, tags, decay_score FROM memories "
        "ORDER BY decay_score ASC LIMIT ?",
        (SPOT_CHECK_COUNT,),
    ).fetchall()

    if not rows:
        return []

    entries = [dict(r) for r in rows]
    prompt_lines = []
    for i, e in enumerate(entries, 1):
        content = e["content"]
        ts = e["timestamp"]
        tags = e.get("tags", "[]")
        prompt_lines.append(
            f"[{i}] content: {content}\n    ts: {ts}\n    tags: {tags}"
        )
    prompt = "\n\n".join(prompt_lines)

    try:
        feedback = llm.complete(
            messages=[{"role": "user", "content": prompt}],
            system=SPOT_CHECK_SYSTEM_PROMPT,
            model=model,
            max_tokens=512,
            temperature=0.1,
        )
    except ValueError as exc:
        if "API key" in str(exc):
            logger.warning("LLM provider not configured — skipping spot-check")
            return entries
        logger.exception("spot-check LLM call failed")
        return entries
    except Exception:
        logger.exception("spot-check LLM call failed")
        return entries

    # Parse ratings from LLM output
    adjustments: dict[int, float] = {}
    for line in feedback.strip().split("\n"):
        line = line.strip()
        if ":" not in line:
            continue
        idx_str, rest = line.split(":", 1)
        try:
            idx = int(idx_str.strip())
        except ValueError:
            continue
        rating = rest.split("-")[0].strip().upper() if "-" in rest else rest.strip().upper()

        if rating == "STALE":
            adjustments[idx] = -0.3
        elif rating == "QUESTIONABLE":
            adjustments[idx] = -0.1
        elif rating == "VALID":
            adjustments[idx] = +0.05
        else:
            continue

    # Apply adjustments in one transaction — every LLM rating is already in, so
    # the write lock is held for the UPDATEs only.
    updates: list[tuple[float, str, int, float]] = []
    for i, e in enumerate(entries, 1):
        adj = adjustments.get(i, 0)
        if adj != 0:
            updates.append(
                (max(0.0, min(1.0, e["decay_score"] + adj)), e["id"], i, e["decay_score"])
            )

    if updates:
        def apply_adjustments() -> None:
            for new_score, entry_id, _, previous in updates:
                # Compare-and-set: the LLM window is seconds long, so a capture
                # or query that reinforced this row in the meantime must win.
                conn.execute(
                    "UPDATE memories SET decay_score = ? "
                    "WHERE id = ? AND decay_score = ?",
                    (new_score, entry_id, previous),
                )

        run_in_write_transaction(conn, apply_adjustments)

    for new_score, _, i, _ in updates:
        entries[i - 1]["decay_score"] = new_score
        entries[i - 1]["_rating_adjustment"] = adjustments[i]

    return entries
