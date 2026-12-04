"""Behaviour of the daily audit trail when it cannot be written.

The trail is a backup, not the recall source (AGENTS contract #9). A capture
that reached the vector store must not be reported as failed just because the
daily file could not be written, and the failure has to surface once — not per
capture, and not as an endless sidecar retry.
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

pytestmark = pytest.mark.skipif(
    os.geteuid() == 0, reason="root ignores directory permissions, so the failure cannot be driven"
)


def _close_trail(trail: Path) -> None:
    """Make the trail unwritable: no new files, no appends to existing ones."""
    for day_file in trail.glob("*.md"):
        day_file.chmod(0o400)
    trail.chmod(0o500)


def _open_trail(trail: Path) -> None:
    trail.chmod(0o700)
    for day_file in trail.glob("*.md"):
        day_file.chmod(0o600)


@pytest.fixture
def unwritable_trail(monkeypatch, tmp_path: Path) -> Iterator[Path]:
    """Point HPM_DAILY_LOG at a directory the process cannot write to."""
    trail = tmp_path / "blocked" / "daily"
    trail.mkdir(parents=True)
    monkeypatch.setenv("HPM_DAILY_LOG", str(trail))
    # The warning is one-per-episode for the life of the process; start clean so
    # tests do not depend on each other's failure state.
    monkeypatch.setattr(daily, "_trail_warning_emitted", False)
    _close_trail(trail)
    yield trail
    _open_trail(trail)


def test_mcp_save_reports_success_when_trail_is_unwritable(unwritable_trail, monkeypatch) -> None:
    """A stored memory is reported as saved even when the trail write fails."""
    from hpm import embed
    from hpm_mcp_server import handle_memory_save

    monkeypatch.setattr(embed, "embed_text", lambda *_a, **_k: [0.0] * config.EMBEDDING_DIM)

    result = handle_memory_save("resilience probe")

    assert result.startswith("saved: ")
    assert list(unwritable_trail.iterdir()) == []


def test_trail_failure_warns_once_per_episode(unwritable_trail, caplog) -> None:
    """The failure is warned once, and warned again only after a recovery."""
    with caplog.at_level(logging.WARNING, logger="hpm.daily"):
        for _ in range(3):
            assert daily.append_to_daily_log("resilience probe") is None
        assert len(caplog.records) == 1

        _open_trail(unwritable_trail)
        assert daily.append_to_daily_log("resilience probe") is not None
        caplog.clear()

        _close_trail(unwritable_trail)
        assert daily.append_to_daily_log("resilience probe") is None
        assert len(caplog.records) == 1


def test_cli_save_succeeds_when_trail_is_unwritable(unwritable_trail, monkeypatch) -> None:
    """`hpm save` exits 0 for a memory it stored, trail or no trail."""
    from click.testing import CliRunner

    from hpm import embed
    from hpm.__main__ import cli

    monkeypatch.setattr(embed, "embed_text", lambda *_a, **_k: [0.0] * config.EMBEDDING_DIM)

    result = CliRunner().invoke(cli, ["save", "resilience probe"])

    assert result.exit_code == 0, result.output
    assert "saved: " in result.output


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

    # None means "capture failed" to the sidecar, which then holds the cursor
    # and re-summarizes the same turn on every poll.
    assert mem_id is not None
    assert list(unwritable_trail.iterdir()) == []


def test_new_trail_dir_and_file_are_private(tmp_path, monkeypatch) -> None:
    """A trail created from scratch is owner-only (0700 dir, 0600 file)."""
    trail = tmp_path / "fresh" / "daily"
    monkeypatch.setenv("HPM_DAILY_LOG", str(trail))

    log_path = daily.append_to_daily_log("permission probe")

    assert log_path is not None
    assert stat.S_IMODE(trail.stat().st_mode) == 0o700
    assert stat.S_IMODE(Path(log_path).stat().st_mode) == 0o600


def test_existing_trail_stays_world_readable(tmp_path, monkeypatch) -> None:
    """Existing history keeps its mode: the policy applies to new files only."""
    trail = tmp_path / "history"
    trail.mkdir(mode=0o775)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    day_file = trail / f"{today}.md"
    day_file.write_text("- **[00:00:00]** earlier entry\n", encoding="utf-8")
    day_file.chmod(0o664)
    monkeypatch.setenv("HPM_DAILY_LOG", str(trail))

    assert daily.append_to_daily_log("permission probe") is not None

    assert stat.S_IMODE(trail.stat().st_mode) == 0o775
    assert stat.S_IMODE(day_file.stat().st_mode) == 0o664
