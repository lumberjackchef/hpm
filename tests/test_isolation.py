"""Regression tests: the suite must never write into the live HPM store.

Architecture req #9 makes ``~/.hpm/daily/YYYY-MM-DD.md`` an audit trail. A test
that appends to it puts fixture text in the same file as real captures, so a
reader cannot tell them apart. These tests pin the isolation that
``tests/conftest.py`` provides: without its autouse fixture they resolve
``~/.hpm/daily`` and go red.
"""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from hpm import config, daily, db


def test_daily_log_resolves_inside_tmp_path(tmp_path: Path) -> None:
    """The writer resolves the daily directory under the test's tmp_path."""
    resolved = daily._resolve_log_dir()

    assert resolved.is_relative_to(tmp_path), resolved
    assert not resolved.is_relative_to(Path.home() / ".hpm"), resolved


def test_db_path_resolves_inside_tmp_path(tmp_path: Path) -> None:
    """The default DB path resolves under the test's tmp_path."""
    assert Path(db._default_db_path()).is_relative_to(tmp_path)


def test_daily_log_honours_env_override(monkeypatch, tmp_path: Path) -> None:
    """HPM_DAILY_LOG is honoured at call time, not only at import time."""
    target = tmp_path / "explicit-daily"
    monkeypatch.setenv("HPM_DAILY_LOG", str(target))

    assert daily._resolve_log_dir() == target


def test_save_and_capture_handlers_write_into_tmp_path(tmp_path: Path, monkeypatch) -> None:
    """memory-save and memory-capture append to tmp_path, not the live trail."""
    from hpm import embed, summarize
    from hpm_mcp_server import handle_memory_capture, handle_memory_save

    monkeypatch.setattr(embed, "embed_text", lambda *_a, **_k: [0.0] * config.EMBEDDING_DIM)
    monkeypatch.setattr(summarize, "summarize_turn", lambda text, *_a, **_k: text)
    monkeypatch.setattr(db, "insert_memory", lambda *_a, **_k: "probe-id")

    probe_save = f"isolation-probe-save-{uuid4()}"
    probe_capture = f"isolation-probe-capture-{uuid4()}"

    assert "saved: probe-id" in handle_memory_save(probe_save)
    assert "captured: probe-id" in handle_memory_capture(probe_capture)

    for live in (Path.home() / ".hpm" / "daily").glob("*.md"):
        live_text = live.read_text(encoding="utf-8")
        assert probe_save not in live_text, f"save handler leaked into live trail {live}"
        assert probe_capture not in live_text, f"capture handler leaked into live trail {live}"

    written = sorted(tmp_path.rglob("*.md"))
    assert written, f"handlers wrote no daily log under {tmp_path}"
    text = written[0].read_text(encoding="utf-8")
    assert probe_save in text
    assert probe_capture in text
    print(f"\nhandlers wrote their lines to: {written[0]}")
