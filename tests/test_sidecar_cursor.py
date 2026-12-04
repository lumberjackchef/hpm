"""Cursor semantics when a capture fails.

A failed turn must cost only itself: the cursor advances past every turn that
was captured, stops at the first turn that failed, and that one turn is retried
alone. Retries back off, so a dead provider costs one call per window instead of
one per poll — and a turn that was deliberately skipped (too short) is not a
failure at all and must not hold the cursor.
"""

from __future__ import annotations

import logging
import sqlite3
import zlib
from pathlib import Path

import pytest

from hpm import config, daily, db, sidecar, summarize
from hpm import embed as embed_module


# ── Fixtures ─────────────────────────────────────────────────────────────


def _state_db(
    path: Path,
    sessions: list[tuple[str, str]],
    messages: list[tuple[str, str, str]],
) -> None:
    """Create a minimal Hermes state.db holding *messages* for *sessions*."""
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            title TEXT,
            active INTEGER NOT NULL DEFAULT 1
        );
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT,
            timestamp REAL NOT NULL,
            active INTEGER NOT NULL DEFAULT 1
        );
        """
    )
    conn.executemany("INSERT INTO sessions (id, title) VALUES (?, ?)", sessions)
    conn.commit()
    conn.close()
    _add_messages(path, messages)


def _add_messages(path: Path, messages: list[tuple[str, str, str]]) -> None:
    """Append messages, keeping ids and timestamps increasing."""
    conn = sqlite3.connect(path)
    next_ts = conn.execute("SELECT COALESCE(MAX(timestamp), 0) FROM messages").fetchone()[0]
    for offset, (session_id, role, content) in enumerate(messages, start=1):
        conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
            (session_id, role, content, next_ts + offset),
        )
    conn.commit()
    conn.close()


def _patch_embed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every text its own unit vector, so dedup never hides a duplicate."""

    def embed(text: str, *_args: object, **_kwargs: object) -> list[float]:
        vector = [0.0] * config.EMBEDDING_DIM
        vector[zlib.crc32(text.encode("utf-8")) % config.EMBEDDING_DIM] = 1.0
        return vector

    monkeypatch.setattr(embed_module, "embed_text", embed)


def _patch_summarizer(
    monkeypatch: pytest.MonkeyPatch, fail_on: tuple[str, ...] = ()
) -> list[str]:
    """Record every summarize call, raising for turns containing *fail_on*."""
    calls: list[str] = []

    def summarize_turn(turn_text: str, *_args: object, **_kwargs: object) -> str:
        calls.append(turn_text)
        if any(marker in turn_text for marker in fail_on):
            raise RuntimeError("provider returned 500")
        return f"summary of: {turn_text[:60]}"

    monkeypatch.setattr(summarize, "summarize_turn", summarize_turn)
    return calls


def _trail_lines() -> list[str]:
    """Return the captured entries in today's audit trail."""
    day_file = daily._resolve_log_dir() / f"{daily._today()}.md"
    if not day_file.exists():
        return []
    return [line for line in day_file.read_text().splitlines() if line.startswith("- **[")]


def _memory_count() -> int:
    """Return the number of stored memories (the test store is per-test)."""
    conn = db.get_connection()
    try:
        db.init_db(conn)
        return int(conn.execute("SELECT count(*) FROM memories").fetchone()[0])
    finally:
        conn.close()


def _calls_for(calls: list[str], marker: str) -> int:
    return sum(1 for call in calls if marker in call)


TWO_TURNS = [
    ("s1", "user", "first question about the deploy"),
    ("s1", "assistant", "first answer about the deploy"),
    ("s1", "user", "second question about the FAILING provider"),
    ("s1", "assistant", "second answer about the deploy"),
]


# ── The failed turn's neighbours ─────────────────────────────────────────


def test_failed_turn_does_not_recapture_earlier_turns(tmp_path: Path, monkeypatch) -> None:
    """Poll twice with one failing turn: earlier turns are summarized once."""
    _state_db(sidecar.STATE_DB, [("s1", "Deploys")], TWO_TURNS)
    calls = _patch_summarizer(monkeypatch, fail_on=("FAILING",))
    _patch_embed(monkeypatch)

    cursor: dict[str, int] = {}
    failures: dict[str, sidecar.Failure] = {}

    sidecar._poll_once(cursor, failures, now=1000.0)
    sidecar._poll_once(cursor, failures, now=1061.0)

    assert cursor == {"s1": 2}, "cursor advances past the captured turn only"
    assert _calls_for(calls, "first question") == 1, "a successful turn is never re-summarized"
    assert _calls_for(calls, "second question") == 2, "the failed turn is retried"
    assert _memory_count() == 1, "no duplicate memories"
    assert len(_trail_lines()) == 1, "no duplicate trail lines"


def test_turn_after_the_failed_one_waits_its_turn(tmp_path: Path, monkeypatch) -> None:
    """Turns behind a failure are not captured ahead of it — that would duplicate."""
    _state_db(
        sidecar.STATE_DB,
        [("s1", "Deploys")],
        [
            ("s1", "user", "first question about deploys"),
            ("s1", "assistant", "first answer about deploys"),
            ("s1", "user", "second question about the FAILING provider"),
            ("s1", "assistant", "second answer about deploys"),
            ("s1", "user", "third question about deploys"),
            ("s1", "assistant", "third answer about deploys"),
        ],
    )
    calls = _patch_summarizer(monkeypatch, fail_on=("FAILING",))
    _patch_embed(monkeypatch)

    cursor: dict[str, int] = {}
    failures: dict[str, sidecar.Failure] = {}
    sidecar._poll_once(cursor, failures, now=1000.0)

    assert _calls_for(calls, "third question") == 0
    assert cursor == {"s1": 2}


def test_recovered_session_catches_up_from_the_failed_turn(tmp_path: Path, monkeypatch) -> None:
    """Once the provider works again, the held turn and its successors land."""
    _state_db(sidecar.STATE_DB, [("s1", "Deploys")], TWO_TURNS)
    calls = _patch_summarizer(monkeypatch, fail_on=("FAILING",))
    _patch_embed(monkeypatch)

    cursor: dict[str, int] = {}
    failures: dict[str, sidecar.Failure] = {}
    sidecar._poll_once(cursor, failures, now=1000.0)
    assert cursor == {"s1": 2}

    _patch_summarizer(monkeypatch)  # provider healthy again
    sidecar._poll_once(cursor, failures, now=1061.0)

    assert cursor == {"s1": 4}
    assert failures == {}
    assert _memory_count() == 2
    assert len(_trail_lines()) == 2
    assert _calls_for(calls, "first question") == 1


# ── Bounded retries ──────────────────────────────────────────────────────


def test_retries_are_bounded_while_the_provider_is_down(
    tmp_path: Path, monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A minute of 5s polls is one LLM call, not twelve."""
    _state_db(sidecar.STATE_DB, [("s1", "Deploys")], TWO_TURNS[2:])
    calls = _patch_summarizer(monkeypatch, fail_on=("FAILING",))
    _patch_embed(monkeypatch)

    cursor: dict[str, int] = {}
    failures: dict[str, sidecar.Failure] = {}
    with caplog.at_level(logging.WARNING, logger="hpm.sidecar"):
        for poll in range(12):
            sidecar._poll_once(cursor, failures, now=1000.0 + 5 * poll)

    assert len(calls) == 1
    assert cursor == {}
    warnings = [r for r in caplog.records if r.name == "hpm.sidecar"]
    assert len(warnings) == 1
    assert "s1" in warnings[0].getMessage()
    assert "provider returned 500" in warnings[0].getMessage()

    sidecar._poll_once(cursor, failures, now=1000.0 + 61)
    assert len(calls) == 2, "the retry window expires and one attempt is made"


def test_retry_delay_grows_and_stays_capped() -> None:
    """Backoff doubles per attempt and stops at the cap."""
    failure: sidecar.Failure | None = None
    delays = []
    for _ in range(8):
        failure = sidecar._next_failure(failure, RuntimeError("boom"), now=0.0)
        delays.append(failure.retry_at)

    assert delays[0] == sidecar.RETRY_BASE_SECONDS
    assert delays[1] == 2 * sidecar.RETRY_BASE_SECONDS
    assert delays[-1] == sidecar.RETRY_MAX_SECONDS


# ── Skip is not failure, and unanswered messages are not consumed ────────


def test_a_skipped_turn_does_not_hold_the_cursor(tmp_path: Path, monkeypatch) -> None:
    """``None`` (deliberate skip) advances the cursor; a raise does not."""
    _state_db(sidecar.STATE_DB, [("s1", "Deploys")], TWO_TURNS[:2])
    monkeypatch.setattr(sidecar, "capture_turn_to_memory", lambda *_a, **_k: None)

    cursor: dict[str, int] = {}
    failures: dict[str, sidecar.Failure] = {}
    sidecar._poll_once(cursor, failures, now=1000.0)

    assert cursor == {"s1": 2}
    assert failures == {}


def test_unanswered_user_message_is_not_consumed(tmp_path: Path, monkeypatch) -> None:
    """A user message waiting for its reply survives the cursor for the next poll."""
    _state_db(sidecar.STATE_DB, [("s1", "Deploys")], TWO_TURNS[:2])
    _patch_summarizer(monkeypatch)
    _patch_embed(monkeypatch)

    cursor: dict[str, int] = {}
    failures: dict[str, sidecar.Failure] = {}
    sidecar._poll_once(cursor, failures, now=1000.0)
    assert cursor == {"s1": 2}

    _add_messages(sidecar.STATE_DB, [("s1", "user", "third question about deploys")])
    sidecar._poll_once(cursor, failures, now=1001.0)
    assert cursor == {"s1": 2}, "the unanswered user message must stay pending"

    _add_messages(sidecar.STATE_DB, [("s1", "assistant", "third answer about deploys")])
    sidecar._poll_once(cursor, failures, now=1002.0)

    assert cursor == {"s1": 4}
    assert _memory_count() == 2


def test_a_failing_session_does_not_hold_another_sessions_cursor(
    tmp_path: Path, monkeypatch
) -> None:
    """Sessions fail independently."""
    _state_db(
        sidecar.STATE_DB,
        [("s1", "Broken"), ("s2", "Healthy")],
        [
            ("s1", "user", "question with a FAILING provider"),
            ("s1", "assistant", "answer from the failing provider"),
            ("s2", "user", "question for the healthy session"),
            ("s2", "assistant", "answer for the healthy session"),
        ],
    )
    _patch_summarizer(monkeypatch, fail_on=("FAILING",))
    _patch_embed(monkeypatch)

    cursor: dict[str, int] = {}
    failures: dict[str, sidecar.Failure] = {}
    sidecar._poll_once(cursor, failures, now=1000.0)

    assert "s1" not in cursor
    assert cursor["s2"] == 4
