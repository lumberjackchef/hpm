"""Behaviour of the daily audit trail when it cannot be written.

The trail is a backup, not the recall source (AGENTS contract #9). A capture
that reached the vector store must not be reported as failed just because the
daily file could not be written, the failure has to surface once per distinct
cause — not per capture, and not as an endless sidecar retry — and the trail
itself has to be created private.

Permission-denial cases need a non-root uid (root ignores directory modes); the
rest run everywhere.
"""

from __future__ import annotations

import logging
import os
import stat
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

import pytest

from hpm import config, daily

needs_permission_denial = pytest.mark.skipif(
    os.geteuid() == 0, reason="root ignores directory permissions, so denial cannot be driven"
)


def _today_file(directory: Path) -> Path:
    """Return the day file path inside *directory*."""
    return directory / f"{datetime.now(timezone.utc).strftime('%Y-%m-%d')}.md"


def _close_trail(trail: Path) -> None:
    """Make the trail unwritable: no new files, no appends to existing ones."""
    for day_file in trail.glob("*.md"):
        day_file.chmod(0o400)
    trail.chmod(0o500)


def _open_trail(trail: Path) -> None:
    trail.chmod(0o700)
    for day_file in trail.glob("*.md"):
        if day_file.is_symlink():
            continue
        day_file.chmod(0o600)


def _warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    """Return this module's own warnings, ignoring any other logger."""
    return [r for r in caplog.records if r.name == "hpm.daily" and r.levelno == logging.WARNING]


@pytest.fixture
def unwritable_trail(monkeypatch, tmp_path: Path) -> Iterator[Path]:
    """Point HPM_DAILY_LOG at a directory the process cannot write to."""
    trail = tmp_path / "blocked" / "daily"
    trail.mkdir(parents=True)
    monkeypatch.setenv("HPM_DAILY_LOG", str(trail))
    daily._reset_trail_health()
    _close_trail(trail)
    yield trail
    _open_trail(trail)


@needs_permission_denial
def test_mcp_save_reports_success_when_trail_is_unwritable(
    unwritable_trail, monkeypatch
) -> None:
    """A stored memory is reported as saved even when the trail write fails."""
    from hpm import embed
    from hpm_mcp_server import handle_memory_save

    monkeypatch.setattr(embed, "embed_text", lambda *_a, **_k: [0.0] * config.EMBEDDING_DIM)

    result = handle_memory_save("resilience probe")

    assert result.startswith("saved: ")
    assert list(unwritable_trail.iterdir()) == []


@needs_permission_denial
def test_cli_save_succeeds_when_trail_is_unwritable(unwritable_trail, monkeypatch) -> None:
    """`hpm save` exits 0 for a memory it stored, trail or no trail."""
    from click.testing import CliRunner

    from hpm import embed
    from hpm.__main__ import cli

    monkeypatch.setattr(embed, "embed_text", lambda *_a, **_k: [0.0] * config.EMBEDDING_DIM)

    result = CliRunner().invoke(cli, ["save", "resilience probe"])

    assert result.exit_code == 0, result.output
    assert "saved: " in result.output


@needs_permission_denial
def test_sidecar_returns_the_id_when_trail_is_unwritable(unwritable_trail, monkeypatch) -> None:
    """A trail-only failure does not put the turn back in the retry set."""
    from hpm import db, embed, sidecar, summarize

    monkeypatch.setattr(embed, "embed_text", lambda *_a, **_k: [0.0] * config.EMBEDDING_DIM)
    monkeypatch.setattr(summarize, "summarize_turn", lambda text, *_a, **_k: text)

    conn = db.get_connection()
    try:
        db.init_db(conn)
        mem_id = sidecar.capture_turn_to_memory(
            "user turn", "assistant turn", "resilience-session", conn=conn
        )
    finally:
        conn.close()

    # A raise means "capture failed" to the sidecar, which then holds the cursor
    # and re-summarizes the same turn; a trail failure must not turn into one.
    assert mem_id is not None
    assert list(unwritable_trail.iterdir()) == []


@needs_permission_denial
def test_trail_warning_is_silent_for_the_same_cause(unwritable_trail, caplog) -> None:
    """Repeated failures for one cause log one warning, with a useful message."""
    with caplog.at_level(logging.WARNING, logger="hpm.daily"):
        for _ in range(3):
            assert daily.append_to_daily_log("resilience probe") is None

    assert len(_warnings(caplog)) == 1
    message = _warnings(caplog)[0].getMessage()
    assert "daily audit trail unavailable" in message
    assert str(_today_file(unwritable_trail)) in message


@needs_permission_denial
def test_trail_warning_rearms_after_recovery(unwritable_trail, caplog) -> None:
    """A success clears the episode, so the next failure of the same cause warns."""
    with caplog.at_level(logging.WARNING, logger="hpm.daily"):
        assert daily.append_to_daily_log("resilience probe") is None
        assert len(_warnings(caplog)) == 1

        _open_trail(unwritable_trail)
        assert daily.append_to_daily_log("resilience probe") is not None
        assert len(_warnings(caplog)) == 1  # a success is silent

        _close_trail(unwritable_trail)
        assert daily.append_to_daily_log("resilience probe") is None
        assert len(_warnings(caplog)) == 2


@needs_permission_denial
def test_trail_warning_rearms_on_a_different_cause(unwritable_trail, caplog) -> None:
    """A new failure cause is worth one more line, without a success between."""
    with caplog.at_level(logging.WARNING, logger="hpm.daily"):
        assert daily.append_to_daily_log("resilience probe") is None
        assert len(_warnings(caplog)) == 1

        _open_trail(unwritable_trail)
        day_file = _today_file(unwritable_trail)
        day_file.symlink_to(unwritable_trail / "elsewhere.md")
        assert daily.append_to_daily_log("resilience probe") is None

    assert len(_warnings(caplog)) == 2


@needs_permission_denial
def test_uncreatable_trail_directory_degrades(monkeypatch, tmp_path: Path, caplog) -> None:
    """An unwritable parent (no trail dir, mkdir fails) degrades the same way."""
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    monkeypatch.setenv("HPM_DAILY_LOG", str(locked / "daily"))
    daily._reset_trail_health()
    try:
        with caplog.at_level(logging.WARNING, logger="hpm.daily"):
            assert daily.append_to_daily_log("resilience probe") is None
        assert len(_warnings(caplog)) == 1
        assert not (locked / "daily").exists()
    finally:
        locked.chmod(0o700)


def test_unresolvable_trail_path_degrades(monkeypatch, caplog) -> None:
    """A path that cannot be resolved (~unknown-user) degrades, not raises."""
    monkeypatch.setenv("HPM_DAILY_LOG", "~no-such-user-oss193/daily")
    daily._reset_trail_health()

    with caplog.at_level(logging.WARNING, logger="hpm.daily"):
        assert daily.append_to_daily_log("resilience probe") is None

    assert len(_warnings(caplog)) == 1
    assert "unresolved" in _warnings(caplog)[0].getMessage()


def test_unencodable_entry_is_still_written(tmp_path: Path, monkeypatch) -> None:
    """A lone surrogate in the entry is replaced, not turned into a lost line."""
    trail = tmp_path / "surrogates"
    monkeypatch.setenv("HPM_DAILY_LOG", str(trail))
    daily._reset_trail_health()

    log_path = daily.append_to_daily_log("probe \ud800 tag", tags=["\udfff"])

    assert log_path is not None
    text = Path(log_path).read_text(encoding="utf-8")
    assert "probe" in text
    assert "\ud800" not in text


def test_torn_trailing_line_is_repaired(tmp_path: Path, monkeypatch) -> None:
    """An entry left mid-line by an earlier failed write gets its own line."""
    trail = tmp_path / "torn"
    trail.mkdir()
    day_file = _today_file(trail)
    day_file.write_bytes(b"- **[00:00:00]** truncated entry")
    monkeypatch.setenv("HPM_DAILY_LOG", str(trail))

    assert daily.append_to_daily_log("next entry") is not None

    lines = day_file.read_bytes().split(b"\n")
    assert lines[0] == b"- **[00:00:00]** truncated entry"
    assert b"next entry" in lines[1]


def test_symlinked_day_file_is_not_followed(tmp_path: Path, monkeypatch, caplog) -> None:
    """A day file that is a symlink is a trail failure, not a write elsewhere."""
    if not getattr(os, "O_NOFOLLOW", 0):
        pytest.skip("platform has no O_NOFOLLOW")

    trail = tmp_path / "linked"
    trail.mkdir()
    target = tmp_path / "target.md"
    target.write_text("untouched\n", encoding="utf-8")
    _today_file(trail).symlink_to(target)
    monkeypatch.setenv("HPM_DAILY_LOG", str(trail))
    daily._reset_trail_health()

    with caplog.at_level(logging.WARNING, logger="hpm.daily"):
        assert daily.append_to_daily_log("resilience probe") is None

    assert len(_warnings(caplog)) == 1
    assert target.read_text(encoding="utf-8") == "untouched\n"


def test_new_trail_dir_and_file_are_private(tmp_path: Path, monkeypatch) -> None:
    """A trail created from scratch is owner-only (0700 dir, 0600 file)."""
    trail = tmp_path / "fresh" / "daily"
    monkeypatch.setenv("HPM_DAILY_LOG", str(trail))
    daily._reset_trail_health()

    log_path = daily.append_to_daily_log("permission probe")

    assert log_path is not None
    assert stat.S_IMODE(trail.stat().st_mode) == 0o700
    assert stat.S_IMODE(Path(log_path).stat().st_mode) == 0o600


def test_existing_trail_stays_world_readable(tmp_path: Path, monkeypatch) -> None:
    """Existing history keeps its mode: the policy applies to new files only."""
    trail = tmp_path / "history"
    trail.mkdir()
    trail.chmod(0o775)  # mkdir's mode is umask-masked; chmod makes the fixture exact
    day_file = _today_file(trail)
    day_file.write_text("- **[00:00:00]** earlier entry\n", encoding="utf-8")
    day_file.chmod(0o664)
    monkeypatch.setenv("HPM_DAILY_LOG", str(trail))
    daily._reset_trail_health()

    assert daily.append_to_daily_log("permission probe") is not None

    assert stat.S_IMODE(trail.stat().st_mode) == 0o775
    assert stat.S_IMODE(day_file.stat().st_mode) == 0o664
