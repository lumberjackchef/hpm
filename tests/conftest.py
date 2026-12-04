"""Test-suite isolation from the live HPM store.

Every test runs with its HPM data paths pointed at its own ``tmp_path``. The
daily log is the capture audit trail (architecture req #9), so a test that
appends to ``~/.hpm/daily`` makes a fixture indistinguishable from a real
capture.

Redirected here:

- ``HPM_DAILY_LOG`` / ``HPM_DB_PATH`` — read at call time by
  ``daily._resolve_log_dir`` and ``db._default_db_path``, so this covers every
  writer that passes no explicit path: the CLI, the MCP handlers, the sidecar.
- ``config.WIKI_DIR`` — read at call time by ``answer`` when it checks for
  contested pages, so prompts do not depend on the live wiki.
- ``sidecar.CURSOR_FILE`` / ``sidecar.STATE_DB`` — module constants bound at
  import, so they are patched rather than set through the environment.

Not redirected: ``~/.hpm/.env``, which ``config._ensure_hpm_dir()`` writes at
import on a machine that has no ``~/.hpm`` yet. That is the install bootstrap,
not a capture write.
"""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolated_hpm_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point every HPM data path at a throwaway directory for this test."""
    daily_dir = tmp_path / "daily"
    # 0700 like production's trail (daily._append_entry creates it that way), so
    # the suite's steady state matches rather than a default-umask directory.
    daily_dir.mkdir(mode=0o700)
    daily_dir.chmod(0o700)
    wiki_dir = tmp_path / "wiki"
    wiki_dir.mkdir()

    monkeypatch.setenv("HPM_DAILY_LOG", str(daily_dir))
    monkeypatch.setenv("HPM_DB_PATH", str(tmp_path / "memories.db"))
    monkeypatch.setattr("hpm.config.WIKI_DIR", wiki_dir)
    monkeypatch.setattr("hpm.sidecar.CURSOR_FILE", tmp_path / ".sidecar-cursor.json")
    monkeypatch.setattr("hpm.sidecar.STATE_DB", tmp_path / "state.db")
    return tmp_path
