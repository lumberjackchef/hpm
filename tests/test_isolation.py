"""Regression tests: the suite must never write into the live HPM store.

Architecture req #9 makes ``~/.hpm/daily/YYYY-MM-DD.md`` an audit trail. A test
that appends to it puts fixture text in the same file as real captures, so a
reader cannot tell them apart. These tests pin the isolation that
``tests/conftest.py`` provides: without its autouse fixture they resolve
``~/.hpm/daily`` and go red.

Every writer that takes no explicit ``log_dir`` is covered here — the MCP
handlers, the CLI, and the sidecar — because any one of them regressing is
enough to put fixture text back in the live trail.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from hpm import config, daily, db


def _today_file(directory: Path) -> Path:
    """Return the daily log path for today inside *directory*."""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return directory / f"{today}.md"


def _assert_absent_from_live_trail(*probes: str) -> None:
    """Assert none of *probes* reached today's live audit trail."""
    live = _today_file(Path.home() / ".hpm" / "daily")
    if not live.exists():
        # Fresh machine or CI: no live trail to leak into. The resolution
        # tests above still pin where the writers are pointed.
        return
    text = live.read_text(encoding="utf-8")
    for probe in probes:
        assert probe not in text, f"{probe} leaked into the live trail {live}"


def test_daily_log_resolves_inside_tmp_path(tmp_path: Path) -> None:
    """The writer resolves the daily directory under the test's tmp_path."""
    resolved = daily._resolve_log_dir()

    assert resolved == tmp_path / "daily"
    assert not resolved.is_relative_to(Path.home() / ".hpm")


def test_db_path_resolves_inside_tmp_path(tmp_path: Path) -> None:
    """The default DB path resolves under the test's tmp_path."""
    assert db._default_db_path() == str(tmp_path / "memories.db")


def test_daily_log_honours_env_override(monkeypatch, tmp_path: Path) -> None:
    """HPM_DAILY_LOG is honoured at call time, not only at import time."""
    target = tmp_path / "explicit-daily"
    monkeypatch.setenv("HPM_DAILY_LOG", str(target))

    assert daily._resolve_log_dir() == target


def test_daily_log_falls_back_to_canonical_dir(monkeypatch) -> None:
    """With the override unset the canonical data dir applies, not a stale one."""
    monkeypatch.delenv("HPM_DAILY_LOG")

    assert daily._resolve_log_dir() == config.DAILY_LOG_DIR


def test_daily_log_value_with_suffix_is_a_file(monkeypatch, tmp_path: Path) -> None:
    """A suffixed value names a file; a dotted *existing* dir stays a dir."""
    monkeypatch.setenv("HPM_DAILY_LOG", str(tmp_path / "trail.md"))
    assert daily._resolve_log_dir() == tmp_path

    dotted_dir = tmp_path / "v1.2"
    dotted_dir.mkdir()
    monkeypatch.setenv("HPM_DAILY_LOG", str(dotted_dir))
    assert daily._resolve_log_dir() == dotted_dir


def test_mcp_handlers_write_into_tmp_path(tmp_path: Path, monkeypatch) -> None:
    """memory-save and memory-capture append to tmp_path, not the live trail."""
    from hpm import embed, summarize
    from hpm_mcp_server import handle_memory_capture, handle_memory_save

    monkeypatch.setattr(embed, "embed_text", lambda *_a, **_k: [0.0] * config.EMBEDDING_DIM)
    monkeypatch.setattr(summarize, "summarize_turn", lambda text, *_a, **_k: text)
    monkeypatch.setattr(db, "insert_memory", lambda *_a, **_k: "probe-id")

    probe_save = f"isolation-probe-mcp-save-{uuid4()}"
    probe_capture = f"isolation-probe-mcp-capture-{uuid4()}"

    assert "saved: probe-id" in handle_memory_save(probe_save)
    assert "captured: probe-id" in handle_memory_capture(probe_capture)

    _assert_absent_from_live_trail(probe_save, probe_capture)

    log_file = _today_file(tmp_path / "daily")
    assert log_file.exists(), f"handlers wrote no daily log at {log_file}"
    text = log_file.read_text(encoding="utf-8")
    assert probe_save in text
    assert probe_capture in text


def test_cli_and_sidecar_write_into_tmp_path(tmp_path: Path, monkeypatch) -> None:
    """The CLI and the sidecar append to tmp_path, not the live trail."""
    from click.testing import CliRunner

    from hpm import embed, sidecar, summarize
    from hpm.__main__ import cli

    monkeypatch.setattr(embed, "embed_text", lambda *_a, **_k: [0.0] * config.EMBEDDING_DIM)
    monkeypatch.setattr(summarize, "summarize_turn", lambda text, *_a, **_k: text)

    probe_cli = f"isolation-probe-cli-{uuid4()}"
    probe_sidecar = f"isolation-probe-sidecar-{uuid4()}"

    runner = CliRunner()
    for args in (["save", probe_cli], ["capture", probe_cli, "--no-summarize"]):
        result = runner.invoke(cli, args)
        assert result.exit_code == 0, f"hpm {args[0]} failed: {result.output}"

    conn = db.get_connection()
    try:
        db.init_db(conn)
        sidecar.capture_turn_to_memory(
            "user turn", probe_sidecar, "isolation-session", conn=conn
        )
    finally:
        conn.close()

    _assert_absent_from_live_trail(probe_cli, probe_sidecar)

    text = _today_file(tmp_path / "daily").read_text(encoding="utf-8")
    assert probe_cli in text
    assert probe_sidecar in text
