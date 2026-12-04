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

def _set_timestamps(path: Path, stamps: dict[int, float]) -> None:
    """Rewrite message timestamps (ids stay insertion-ordered)."""
    conn = sqlite3.connect(path)
    for message_id, stamp in stamps.items():
        conn.execute("UPDATE messages SET timestamp = ? WHERE id = ?", (stamp, message_id))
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
    monkeypatch: pytest.MonkeyPatch, fail_on: set[str] | None = None
) -> list[str]:
    """Record every summarize call, raising for turns matching *fail_on*.

    The marker set is kept by reference, so a test can clear it mid-run to
    simulate the provider recovering.
    """
    calls: list[str] = []
    failing = set() if fail_on is None else fail_on

    def summarize_turn(turn_text: str, *_args: object, **_kwargs: object) -> str:
        calls.append(turn_text)
        if any(marker in turn_text for marker in failing):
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
    calls = _patch_summarizer(monkeypatch, {"FAILING"})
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
    calls = _patch_summarizer(monkeypatch, {"FAILING"})
    _patch_embed(monkeypatch)

    cursor: dict[str, int] = {}
    failures: dict[str, sidecar.Failure] = {}
    sidecar._poll_once(cursor, failures, now=1000.0)

    assert _calls_for(calls, "third question") == 0
    assert cursor == {"s1": 2}


def test_recovered_session_catches_up_from_the_failed_turn(tmp_path: Path, monkeypatch) -> None:
    """Once the provider works again, the held turn and its successors land."""
    _state_db(sidecar.STATE_DB, [("s1", "Deploys")], TWO_TURNS)
    failing = {"FAILING"}
    calls = _patch_summarizer(monkeypatch, failing)
    _patch_embed(monkeypatch)

    cursor: dict[str, int] = {}
    failures: dict[str, sidecar.Failure] = {}
    sidecar._poll_once(cursor, failures, now=1000.0)
    assert cursor == {"s1": 2}

    failing.clear()  # provider healthy again
    sidecar._poll_once(cursor, failures, now=1061.0)

    assert cursor == {"s1": 4}
    assert failures == {}
    assert _memory_count() == 2
    assert len(_trail_lines()) == 2
    assert _calls_for(calls, "first question") == 1, "the recovery poll re-summarized turn 1"


# ── Bounded retries ──────────────────────────────────────────────────────


def test_retries_are_bounded_while_the_provider_is_down(
    tmp_path: Path, monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A minute of 5s polls is one LLM call, not twelve."""
    _state_db(sidecar.STATE_DB, [("s1", "Deploys")], TWO_TURNS[2:])
    calls = _patch_summarizer(monkeypatch, {"FAILING"})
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


def test_retry_delay_survives_a_long_outage() -> None:
    """A four-figure attempt count must not overflow inside the failure handler."""
    previous = sidecar.Failure(attempts=1024, retry_at=0.0, error="x")

    failure = sidecar._next_failure(previous, RuntimeError("boom"), now=500.0)

    assert failure.attempts == 1025
    assert failure.retry_at == 500.0 + sidecar.RETRY_MAX_SECONDS


def test_failure_warning_redacts_credentials(
    tmp_path: Path, monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The always-on warning must not carry a URL's credentials (contract #7)."""
    _state_db(sidecar.STATE_DB, [("s1", "Deploys")], TWO_TURNS[2:])
    _patch_embed(monkeypatch)

    def summarize_turn(*_args: object, **_kwargs: object) -> str:
        raise RuntimeError("401 for https://user:pass@gw.internal/v1?api_key=sk-live-123")

    monkeypatch.setattr(summarize, "summarize_turn", summarize_turn)

    with caplog.at_level(logging.WARNING, logger="hpm.sidecar"):
        sidecar._poll_once({}, {}, now=1000.0)

    message = "\n".join(r.getMessage() for r in caplog.records if r.name == "hpm.sidecar")
    assert "pass@" not in message
    assert "sk-live-123" not in message
    assert "gw.internal" in message, "the redacted line still says where it failed"


# ── Skip is not failure, and unanswered messages are not consumed ────────


def test_a_skipped_turn_does_not_hold_the_cursor(tmp_path: Path, monkeypatch) -> None:
    """``None`` (deliberate skip) advances the cursor; a raise does not."""
    _state_db(sidecar.STATE_DB, [("s1", "Deploys")], TWO_TURNS[:2])

    # The real function's own skip contract: too short to be worth capturing.
    assert sidecar.capture_turn_to_memory("", "", "s1") is None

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


def test_pending_message_does_not_hold_another_sessions_turn(
    tmp_path: Path, monkeypatch
) -> None:
    """A pending message in one session must not skip it past a later reply."""
    _state_db(
        sidecar.STATE_DB,
        [("s1", "Waiting"), ("s2", "Healthy")],
        [
            ("s1", "user", "question waiting for its reply"),
            ("s2", "user", "question for the healthy session"),
            ("s2", "assistant", "answer for the healthy session"),
        ],
    )
    calls = _patch_summarizer(monkeypatch)
    _patch_embed(monkeypatch)

    cursor: dict[str, int] = {}
    failures: dict[str, sidecar.Failure] = {}
    sidecar._poll_once(cursor, failures, now=1000.0)
    assert cursor == {"s2": 3}, "s1 is left where its last turn ended"

    _add_messages(sidecar.STATE_DB, [("s1", "assistant", "the reply that was coming")])
    sidecar._poll_once(cursor, failures, now=1001.0)

    assert cursor == {"s1": 4, "s2": 3}
    assert _calls_for(calls, "waiting for its reply") == 1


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
    _patch_summarizer(monkeypatch, {"FAILING"})
    _patch_embed(monkeypatch)

    cursor: dict[str, int] = {}
    failures: dict[str, sidecar.Failure] = {}
    sidecar._poll_once(cursor, failures, now=1000.0)

    assert "s1" not in cursor
    assert cursor["s2"] == 4


def test_a_storage_failure_does_not_poison_the_shared_connection(
    tmp_path: Path, monkeypatch
) -> None:
    """A rolled-back write leaves the shared connection usable for the next session.

    The poll cycle shares one connection across captures, and
    ``run_in_write_transaction`` refuses a connection with a transaction still
    open — so this is the invariant that keeps one bad write from failing every
    later turn of the cycle.
    """
    _state_db(
        sidecar.STATE_DB,
        [("s1", "Broken"), ("s2", "Healthy")],
        [
            ("s1", "user", "question that fails to store"),
            ("s1", "assistant", "answer that fails to store"),
            ("s2", "user", "question that stores fine"),
            ("s2", "assistant", "answer that stores fine"),
        ],
    )
    _patch_summarizer(monkeypatch)
    _patch_embed(monkeypatch)

    real_insert_new = db._insert_new

    def insert_new(conn: sqlite3.Connection, *args: object, **kwargs: object) -> str:
        content = args[0] if args else kwargs.get("content", "")
        if "fails to store" in str(content):
            raise RuntimeError("storage exploded")
        return real_insert_new(conn, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(db, "_insert_new", insert_new)

    cursor: dict[str, int] = {}
    failures: dict[str, sidecar.Failure] = {}
    sidecar._poll_once(cursor, failures, now=1000.0)

    assert failures["s1"].attempts == 1
    assert "s1" not in cursor
    assert cursor == {"s2": 4}, "the next session still captured on the same connection"
    assert _memory_count() == 1


# ── Persistence and payload size ─────────────────────────────────────────


def test_cursor_survives_a_reload(tmp_path: Path, monkeypatch) -> None:
    """The per-turn position is persisted, and a restart does not re-capture."""
    _state_db(sidecar.STATE_DB, [("s1", "Deploys")], TWO_TURNS[:2])
    calls = _patch_summarizer(monkeypatch)
    _patch_embed(monkeypatch)

    sidecar._poll_once({}, {}, now=1000.0)

    reloaded = sidecar._load_cursor()
    assert reloaded == {"s1": 2}

    sidecar._poll_once(reloaded, {}, now=1001.0)
    assert _calls_for(calls, "first question") == 1


def test_oversized_turn_is_truncated_before_summarizing(
    tmp_path: Path, monkeypatch
) -> None:
    """A turn too large for the provider is capped, not re-sent until it parks."""
    _state_db(
        sidecar.STATE_DB,
        [("s1", "Deploys")],
        [
            ("s1", "user", "question with a huge log"),
            ("s1", "assistant", "LOGSTART" + "x" * 60_000 + "LOGEND"),
        ],
    )
    calls = _patch_summarizer(monkeypatch)
    _patch_embed(monkeypatch)

    cursor: dict[str, int] = {}
    failures: dict[str, sidecar.Failure] = {}
    sidecar._poll_once(cursor, failures, now=1000.0)

    assert failures == {}
    assert cursor == {"s1": 2}
    assert len(calls) == 1
    assert len(calls[0]) <= sidecar.TURN_MAX_CHARS, "the cap is the payload limit"
    assert "question with a huge log" in calls[0], "the head is kept"
    assert "LOGEND" in calls[0], "the tail is kept"


def test_turn_pairing_follows_message_ids_not_timestamps(
    tmp_path: Path, monkeypatch
) -> None:
    """Ids are the cursor's domain: a clock step must not hide or mispair a turn."""
    _state_db(sidecar.STATE_DB, [("s1", "Deploys")], TWO_TURNS[:2])
    # The assistant message is stamped *before* the question it answers.
    _set_timestamps(sidecar.STATE_DB, {1: 100.0, 2: 50.0})
    calls = _patch_summarizer(monkeypatch)
    _patch_embed(monkeypatch)

    cursor: dict[str, int] = {}
    failures: dict[str, sidecar.Failure] = {}
    sidecar._poll_once(cursor, failures, now=1000.0)

    assert len(calls) == 1
    assert cursor == {"s1": 2}


def test_malformed_cursor_value_is_dropped_with_a_warning(
    tmp_path: Path, monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Bad positions are dropped: a string excludes a session, an out-of-range
    int raises inside the message query and aborts every poll."""
    sidecar.CURSOR_FILE.write_text(
        '{"s1": "2", "s2": 5, "s3": 100000000000000000000000000000, "s4": true}'
    )

    with caplog.at_level(logging.WARNING, logger="hpm.sidecar"):
        cursor = sidecar._load_cursor()

    assert cursor == {"s2": 5}
    assert any("malformed cursor" in r.getMessage() for r in caplog.records)


def test_trail_failure_after_a_stored_memory_does_not_hold_the_cursor(
    tmp_path: Path, monkeypatch
) -> None:
    """A post-commit raise would re-summarize a turn whose memory already exists."""
    _state_db(sidecar.STATE_DB, [("s1", "Deploys")], TWO_TURNS[:2])
    _patch_summarizer(monkeypatch)
    _patch_embed(monkeypatch)

    def explode(**_kwargs: object) -> str:
        raise TypeError("trail writer raised outside its own contract")

    monkeypatch.setattr(daily, "append_to_daily_log", explode)

    cursor: dict[str, int] = {}
    failures: dict[str, sidecar.Failure] = {}
    sidecar._poll_once(cursor, failures, now=1000.0)
    sidecar._poll_once(cursor, failures, now=1001.0)

    assert failures == {}
    assert cursor == {"s1": 2}
    assert _memory_count() == 1, "the stored memory is not duplicated by a retry"


def test_stale_failure_records_are_pruned_on_an_idle_poll(tmp_path: Path) -> None:
    """Pruning happens on every poll, including one with nothing to capture."""
    _state_db(sidecar.STATE_DB, [("s1", "Idle")], [])

    now = 10_000.0
    stale = now - sidecar.STALE_FAILURE_SECONDS - 1
    failures = {
        "gone": sidecar.Failure(attempts=3, retry_at=stale, error="x"),
        "live": sidecar.Failure(attempts=3, retry_at=now - 60.0, error="y"),
    }

    sidecar._poll_once({}, failures, now=now)

    assert set(failures) == {"live"}
