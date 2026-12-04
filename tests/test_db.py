"""Tests for the hpm database layer."""

import json
import sqlite3
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from hpm import db


@pytest.fixture
def conn():
    """Create a fresh in-memory database for each test."""
    c = db.get_connection(":memory:")
    db.init_db(c)
    yield c
    c.close()


def test_schema_creation(conn):
    """Verify the schema tables exist after init."""
    tables = [
        row["name"]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    ]
    assert "memories" in tables
    assert "memories_vec" in tables
    assert "memories_fts" in tables


def test_wal_mode():
    """Verify WAL mode is enabled (requires file-backed DB)."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    try:
        c = db.get_connection(db_path)
        db.init_db(c)
        mode = c.execute("PRAGMA journal_mode").fetchone()[0]
        c.close()
        assert mode == "wal"
    finally:
        Path(db_path).unlink(missing_ok=True)
        wal = db_path + "-wal"
        shm = db_path + "-shm"
        Path(wal).unlink(missing_ok=True)
        Path(shm).unlink(missing_ok=True)


def test_busy_timeout(conn):
    """Verify busy timeout is set."""
    timeout = conn.execute("PRAGMA busy_timeout").fetchone()[0]
    assert timeout == 1000


def test_synchronous_normal_only_when_wal(tmp_path):
    """WAL pairs with synchronous=NORMAL so commits don't fsync per write.

    1 == NORMAL. With FULL (2) a write lock is held for tens of milliseconds,
    which outlasts the retry budget under concurrent writers.
    """
    c = db.get_connection(str(tmp_path / "wal.db"))
    try:
        assert c.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert c.execute("PRAGMA synchronous").fetchone()[0] == 1
    finally:
        c.close()


def test_non_wal_connection_keeps_synchronous_full():
    """:memory: never reaches WAL, so it keeps SQLite's FULL default.

    NORMAL outside WAL opens a power-loss corruption window; the pragma must
    follow the mode SQLite actually reached, not the mode we asked for.
    """
    c = db.get_connection(":memory:")
    try:
        assert c.execute("PRAGMA journal_mode").fetchone()[0] == "memory"
        assert c.execute("PRAGMA synchronous").fetchone()[0] == 2
    finally:
        c.close()


def test_insert_and_vector_query(conn):
    """Insert a memory and find it via vector similarity."""
    vec = np.array([0.1] * 384, dtype=np.float32)
    mem_id = db.insert_memory(
        conn,
        content="Test memory about jarvis travel",
        embedding=vec,
        source="hermes",
        session_id="test-session-1",
        tags=["project:jarvis", "topic:testing"],
    )
    assert mem_id is not None
    assert isinstance(mem_id, str)

    # Verify it's stored
    row = db.get_memory_by_id(conn, mem_id)
    assert row is not None
    assert row["content"] == "Test memory about jarvis travel"
    assert row["source"] == ["hermes"]
    assert row["session_id"] == "test-session-1"
    assert row["tags"] == ["project:jarvis", "topic:testing"]
    assert 0.0 <= row["decay_score"] <= 1.0


def test_vector_search_returns_closest(conn):
    """Query vector search returns the most similar memory."""
    # Insert two memories with different embeddings
    db.insert_memory(
        conn,
        content="Captain America stuff",
        embedding=np.array([1.0] * 384, dtype=np.float32),
        tags=["topic:marvel"],
    )
    db.insert_memory(
        conn,
        content="Iron Man stuff",
        embedding=np.array([-1.0] * 384, dtype=np.float32),
        tags=["topic:marvel"],
    )

    # Query with a vector close to Captain America
    query_vec = np.array([0.95] * 384, dtype=np.float32)
    results = db.query_vector(conn, query_vec, limit=2)

    assert len(results) >= 1
    # The vector closest to [0.95...] should be [1.0...] (Captain America)
    assert results[0]["content"] == "Captain America stuff"
    assert results[0]["distance"] <= results[1]["distance"]


def test_keyword_search(conn):
    """FTS5 keyword search returns matching memories."""
    db.insert_memory(
        conn,
        content="Discussed Japanese market entry with Paddle",
        embedding=np.array([0.1] * 384, dtype=np.float32),
        tags=["project:jarvis"],
    )
    db.insert_memory(
        conn,
        content="Uncle Red's nursery planting schedule for spring",
        embedding=np.array([0.2] * 384, dtype=np.float32),
        tags=["project:nursery"],
    )

    results = db.query_keyword(conn, "Japanese Paddle", limit=5)
    assert len(results) >= 1
    assert any("Japanese" in r["content"] for r in results)


def test_with_retry_success():
    """with_retry succeeds on first try."""
    result = db.with_retry(lambda: 42)
    assert result == 42


def _sleeps(monkeypatch) -> list[float]:
    """Record (and stub) the backoff sleeps so tests stay fast."""
    recorded: list[float] = []
    monkeypatch.setattr(db.time, "sleep", lambda s: recorded.append(s))
    return recorded


def _raise_locked(message: str = "database is locked") -> None:
    """Raise the OperationalError CPython actually produces for SQLITE_BUSY."""
    raise sqlite3.OperationalError(message)


def test_with_retry_retries_database_is_locked(monkeypatch):
    """A 'database is locked' OperationalError is retried, then succeeds."""
    sleeps = _sleeps(monkeypatch)
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            _raise_locked()
        return "ok"

    assert db.with_retry(flaky) == "ok"
    assert len(calls) == 3
    assert sleeps == [0.1, 0.2]


def _coded_error(message: str, code: int) -> sqlite3.OperationalError:
    """Build an OperationalError carrying the sqlite_errorcode CPython 3.11+ sets."""
    exc = sqlite3.OperationalError(message)
    exc.sqlite_errorcode = code  # type: ignore[attr-defined]
    return exc


@pytest.mark.parametrize("code", [sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, 517])
def test_with_retry_retries_on_sqlite_errorcode(monkeypatch, code):
    """Contention is decided by sqlite_errorcode, even when wording differs.

    517 is SQLITE_BUSY_SNAPSHOT: the extended code shares the SQLITE_BUSY
    primary code in its low byte.
    """
    _sleeps(monkeypatch)
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 2:
            raise _coded_error("unable to obtain write permission", code)
        return "ok"

    assert db.with_retry(flaky) == "ok"
    assert len(calls) == 2


def test_with_retry_does_not_retry_code_without_contention(monkeypatch):
    """The error code is authoritative: SQLITE_ERROR is raised on attempt 0."""
    sleeps = _sleeps(monkeypatch)
    calls = []

    def failing():
        calls.append(1)
        raise _coded_error("no such table: busy_log", sqlite3.SQLITE_ERROR)

    with pytest.raises(sqlite3.OperationalError, match="no such table"):
        db.with_retry(failing)
    assert len(calls) == 1
    assert sleeps == []


def test_with_retry_exhausts_after_five_attempts(monkeypatch):
    """Five failed attempts raise a labelled SQLITE_BUSY error, with full backoff."""
    sleeps = _sleeps(monkeypatch)
    calls = []

    def always_locked():
        calls.append(1)
        _raise_locked("database table is locked")

    with pytest.raises(sqlite3.OperationalError, match="SQLITE_BUSY after 5 retries"):
        db.with_retry(always_locked)
    assert len(calls) == 5
    assert sleeps == [0.1, 0.2, 0.4, 0.8]


def test_exhaustion_is_not_retried_by_an_enclosing_with_retry(monkeypatch):
    """A spent budget stays spent: nesting must not become 5x5 attempts."""
    sleeps = _sleeps(monkeypatch)

    def always_locked():
        _raise_locked()

    with pytest.raises(sqlite3.OperationalError, match="SQLITE_BUSY after 5 retries"):
        db.with_retry(lambda: db.with_retry(always_locked))
    assert sleeps == [0.1, 0.2, 0.4, 0.8]


class _FailingConn:
    """Connection proxy that raises when SQL containing *marker* is executed."""

    def __init__(self, conn, marker: str):
        self._conn = conn
        self._marker = marker

    def execute(self, sql, params=()):
        if self._marker in sql:
            raise RuntimeError("forced mid-write failure")
        return self._conn.execute(sql, params)

    def __getattr__(self, name):
        return getattr(self._conn, name)


def _orphan_memory_count(conn) -> int:
    """Memories rows with no matching vector row."""
    return conn.execute(
        "SELECT COUNT(*) FROM memories "
        "WHERE rowid NOT IN (SELECT rowid FROM memories_vec)"
    ).fetchone()[0]


def test_insert_failure_leaves_no_orphan_memory(conn):
    """A failure between the row and vector writes rolls the row back too."""
    failing = _FailingConn(conn, "INSERT INTO memories_vec")
    with pytest.raises(RuntimeError, match="forced mid-write failure"):
        db.insert_memory(
            failing,
            content="orphan candidate",
            embedding=np.zeros(384, dtype=np.float32),
        )
    assert conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0
    assert _orphan_memory_count(conn) == 0


class _BusyCommitConn:
    """Connection proxy whose first commit carrying a new row reports contention."""

    def __init__(self, conn, content: str):
        self._conn = conn
        self._content = content
        self._failed = False

    def execute(self, sql, params=()):
        return self._conn.execute(sql, params)

    def commit(self):
        if not self._failed:
            stored = self._conn.execute(
                "SELECT COUNT(*) FROM memories WHERE content = ?", (self._content,)
            ).fetchone()[0]
            if stored:
                self._failed = True
                raise _coded_error("database is locked", sqlite3.SQLITE_BUSY)
        self._conn.commit()

    def __getattr__(self, name):
        return getattr(self._conn, name)


def test_contended_commit_retries_without_duplicating_the_row(conn, monkeypatch):
    """A busy commit is retried as a whole transaction, not replayed mid-way."""
    _sleeps(monkeypatch)
    busy = _BusyCommitConn(conn, "commit was contended")
    mem_id = db.insert_memory(
        busy, content="commit was contended", embedding=np.zeros(384, dtype=np.float32)
    )
    assert conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 1
    assert db.get_memory_by_id(conn, mem_id)["content"] == "commit was contended"
    assert _orphan_memory_count(conn) == 0


def test_write_takes_the_lock_before_reading(conn):
    """BEGIN IMMEDIATE precedes the dedup read, so check and write share a lock."""
    seen: list[tuple[str, bool]] = []

    class Recorder:
        def __init__(self, inner):
            self._conn = inner

        def execute(self, sql, params=()):
            seen.append((sql.strip().split()[0].upper(), self._conn.in_transaction))
            return self._conn.execute(sql, params)

        def __getattr__(self, name):
            return getattr(self._conn, name)

    db.insert_memory(
        Recorder(conn), content="recorded order", embedding=np.zeros(384, dtype=np.float32)
    )
    order = [stmt for stmt, _ in seen]
    assert order[0] == "BEGIN"
    assert order[1] == "SELECT", order
    assert seen[1][1] is True, "dedup read ran outside the write transaction"


def test_capture_refuses_a_connection_with_an_open_transaction(conn):
    """A caller's unit of work is never silently committed on its behalf."""
    conn.execute(
        "INSERT INTO memories (id, content, timestamp) "
        "VALUES ('pending', 'x', '2026-01-01T00:00:00Z')"
    )
    assert conn.in_transaction
    with pytest.raises(RuntimeError, match="no open transaction"):
        db.insert_memory(
            conn, content="blocked", embedding=np.zeros(384, dtype=np.float32)
        )
    assert conn.in_transaction, "caller's transaction was ended by the helper"
    conn.rollback()
    assert conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0


def test_identical_capture_across_a_held_lock_merges_instead_of_duplicating(tmp_path):
    """A lane that waits on the lock must see the winner and merge into it."""
    path = str(tmp_path / "dedup.db")
    setup = db.get_connection(path)
    db.init_db(setup)
    setup.close()
    lane_b = db.get_connection(path)
    vec = np.zeros(384, dtype=np.float32)
    held = threading.Event()
    errors: list[BaseException] = []

    def lane_a() -> None:
        conn = db.get_connection(path)
        try:
            def work() -> None:
                db._insert_new(conn, "lane-a", vec, "hermes", None, ["a"], "all")
                held.set()
                time.sleep(0.3)  # lane B waits here, then must still see this row

            db.run_in_write_transaction(conn, work)
        except BaseException as exc:  # noqa: BLE001 - surfaced by the assertion below
            errors.append(exc)
            held.set()
        finally:
            conn.close()

    thread = threading.Thread(target=lane_a)
    thread.start()
    try:
        assert held.wait(2.0), "lane A never took the lock"
        db.insert_memory(lane_b, content="lane-b", embedding=vec, source="pi", tags=["b"])
    finally:
        thread.join(5)
    assert not errors, errors

    rows = lane_b.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    assert rows == 1, f"duplicate capture: {rows} rows for the same embedding"
    stored = lane_b.execute("SELECT source, tags FROM memories").fetchone()
    assert json.loads(stored["source"]) == ["hermes", "pi"]
    assert json.loads(stored["tags"]) == ["a", "b"]


def test_merge_refreshes_last_accessed_so_decay_does_not_evict_it(conn):
    """A merged capture is fresh evidence: decay must not treat it as stale."""
    vec = np.zeros(384, dtype=np.float32)
    mem_id = db.insert_memory(conn, content="first capture", embedding=vec)
    conn.execute(
        "UPDATE memories SET last_accessed = '2020-01-01T00:00:00Z' WHERE id = ?",
        (mem_id,),
    )
    conn.commit()

    db.insert_memory(conn, content="re-captured fact", embedding=vec, source="pi")

    row = db.get_memory_by_id(conn, mem_id)
    assert row["content"] == "re-captured fact"
    assert row["last_accessed"] is not None
    assert row["last_accessed"].startswith(str(datetime.now(timezone.utc).year))
    db.run_decay(conn)
    decayed = db.get_memory_by_id(conn, mem_id)["decay_score"]
    assert decayed > 0.99, f"a just-merged row decayed to {decayed}"
    assert db.store_stats(conn)["entries_below_eviction"] == 0


def test_write_transaction_rejects_a_work_that_commits(conn):
    """A unit that commits behind the helper's back must fail loudly."""
    def leaky() -> None:
        conn.execute(
            "INSERT INTO memories (id, content, timestamp) "
            "VALUES ('leak', 'x', '2026-01-01T00:00:00Z')"
        )
        conn.commit()

    with pytest.raises(RuntimeError, match="committed the transaction"):
        db.run_in_write_transaction(conn, leaky)

    # The escaped row is committed rather than silently attributed to the unit;
    # the point of the guard is that this can be seen, not that it is undone.
    assert conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 1


def test_query_reinforces_all_hits_in_one_transaction(conn):
    """A search must not open one write transaction per hit."""
    rng = np.random.default_rng(7)
    for i in range(5):
        vec = rng.random(384).astype(np.float32)
        db.insert_memory(conn, content=f"hit {i}", embedding=vec)
    assert conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 5

    begun: list[str] = []

    class Counter:
        def __init__(self, inner):
            self._conn = inner

        def execute(self, sql, params=()):
            if sql.strip().upper().startswith("BEGIN"):
                begun.append(sql)
            return self._conn.execute(sql, params)

        def __getattr__(self, name):
            return getattr(self._conn, name)

    results = db.query_vector(Counter(conn), rng.random(384).astype(np.float32), limit=5)
    assert len(results) == 5
    assert len(begun) == 1, f"{len(begun)} write transactions for one search"
    assert not conn.in_transaction


def test_legacy_non_json_tags_do_not_break_reads_or_capture(conn):
    """A comma-list tags column (hand-edited v1 row) stays usable."""
    vec = np.zeros(384, dtype=np.float32)
    mem_id = db.insert_memory(conn, content="legacy tags", embedding=vec)
    conn.execute("UPDATE memories SET tags = 'project:hpm,topic:db' WHERE id = ?", (mem_id,))
    conn.commit()

    assert db.get_memory_by_id(conn, mem_id)["tags"] == ["project:hpm", "topic:db"]
    db.insert_memory(conn, content="merged into legacy", embedding=vec, source="pi", tags=["x"])
    assert db.get_memory_by_id(conn, mem_id)["tags"] == ["project:hpm", "topic:db", "x"]


def test_merge_failure_rolls_back_the_row_update(conn):
    """A failed vector update must not leave the merged content committed."""
    vec = np.zeros(384, dtype=np.float32)
    mem_id = db.insert_memory(conn, content="original content", embedding=vec)
    before = db.get_memory_by_id(conn, mem_id)

    failing = _FailingConn(conn, "UPDATE memories_vec")
    with pytest.raises(RuntimeError, match="forced mid-write failure"):
        db.insert_memory(
            failing, content="rewritten content", embedding=vec,
            source="pi", tags=["topic:new"],
        )

    after = db.get_memory_by_id(conn, mem_id)
    assert after["content"] == before["content"]
    assert after["source"] == ["hermes"]
    assert after["tags"] == []
    assert _orphan_memory_count(conn) == 0


def test_get_memory_by_id_not_found(conn):
    """get_memory_by_id returns None for missing ID."""
    assert db.get_memory_by_id(conn, "nonexistent-uuid") is None


def test_default_db_path():
    """Default DB path uses HPM_DB_PATH env var when set."""
    import os

    os.environ["HPM_DB_PATH"] = "/tmp/test-hpm/memories.db"
    try:
        path = db._default_db_path()
        assert path == "/tmp/test-hpm/memories.db"
        # Ensure parent dir was created
        assert Path("/tmp/test-hpm").exists()
    finally:
        del os.environ["HPM_DB_PATH"]
        # Clean up
        import shutil

        shutil.rmtree("/tmp/test-hpm", ignore_errors=True)


def test_hybrid_search_returns_results(conn):
    """Hybrid search returns deduplicated results from both vector and keyword."""
    db.insert_memory(
        conn,
        content="Discussed Japanese market entry with Paddle",
        embedding=np.array([0.1] * 384, dtype=np.float32),
        tags=["project:jarvis"],
    )
    db.insert_memory(
        conn,
        content="Uncle Red's nursery planting schedule for spring",
        embedding=np.array([0.2] * 384, dtype=np.float32),
        tags=["project:nursery"],
    )

    query_vec = np.array([0.15] * 384, dtype=np.float32)
    results = db.query_hybrid(conn, "Japanese Paddle", query_vec, limit=5)

    assert len(results) >= 1
    contents = [r["content"] for r in results]
    assert any("Japanese" in c for c in contents)


def test_hybrid_search_vector_weight(conn):
    """Vector weight=0 gives keyword-only, weight=1 gives vector-only."""
    db.insert_memory(
        conn,
        content="Python programming language guide",
        embedding=np.array([0.9] * 384, dtype=np.float32),
    )
    db.insert_memory(
        conn,
        content="Snake species identification",
        embedding=np.array([0.1] * 384, dtype=np.float32),
    )

    query_vec = np.array([0.85] * 384, dtype=np.float32)

    # Keyword search: "Python" matches both "Python programming" and not "Snake"
    kw_results = db.query_hybrid(conn, "Python", query_vec, limit=5, vector_weight=0.0)
    kw_contents = [r["content"] for r in kw_results]
    assert any("Python" in c for c in kw_contents)

    # Vector search: [0.85] is closer to [0.9] than [0.1]
    vec_results = db.query_hybrid(conn, "Python", query_vec, limit=5, vector_weight=1.0)
    assert "Python" in vec_results[0]["content"]
