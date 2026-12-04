"""Test-suite isolation from the live HPM store.

Every test runs with ``HPM_DAILY_LOG`` and ``HPM_DB_PATH`` pointed at its own
``tmp_path``. The daily log is an audit trail (architecture req #9), so a test
that appends to ``~/.hpm/daily`` makes a test fixture indistinguishable from a
real capture.

Both env vars are read at call time (``daily._resolve_log_dir``,
``db._default_db_path``), so setting them here covers every code path —
including the MCP handlers and the sidecar, which pass no explicit path.
"""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolated_hpm_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point every HPM data path at a throwaway directory for this test."""
    daily_dir = tmp_path / "daily"
    daily_dir.mkdir()
    monkeypatch.setenv("HPM_DAILY_LOG", str(daily_dir))
    monkeypatch.setenv("HPM_DB_PATH", str(tmp_path / "memories.db"))
    return tmp_path
