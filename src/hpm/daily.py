"""Daily markdown log writer.

Appends captured memories to ``~/.hpm/daily/YYYY-MM-DD.md``
as a plain-text backup and audit trail.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

from . import config


def append_to_daily_log(
    content: str,
    source: str = "hermes",
    session_id: str | None = None,
    tags: list[str] | None = None,
    log_dir: str | None = None,
) -> str:
    """Append a memory entry to today's daily log file.

    Returns the file path of the log.
    """
    log_dir_path = _resolve_log_dir(log_dir)
    log_dir_path.mkdir(parents=True, exist_ok=True)

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    log_path = log_dir_path / f"{today}.md"

    tags_str = ", ".join(tags) if tags else ""
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    session_str = f" (session: {session_id})" if session_id else ""

    entry_parts = [
        f"- **[{ts}]** {content}",
    ]
    if tags_str:
        entry_parts.append(f"  tags: {tags_str}")
    if session_str:
        entry_parts.append(f"  source: {source}{session_str}")

    entry = "\n".join(entry_parts) + "\n"

    with open(log_path, "a", encoding="utf-8") as f:
        f.write(entry)

    return str(log_path)


def _resolve_log_dir(override: str | None = None) -> Path:
    """Return the daily log directory path.

    ``HPM_DAILY_LOG`` is read on every call (the way ``HPM_DB_PATH`` is read in
    ``db._default_db_path``); when it is unset the canonical
    ``config.DAILY_LOG_DIR`` applies. A value that carries a suffix and is not
    an existing directory names a file (``trail.md``), so its parent is the
    directory; anything else is taken as the directory itself.
    """
    if override:
        return Path(override)
    env_path = os.environ.get("HPM_DAILY_LOG") or config.DAILY_LOG_DIR
    p = Path(env_path).expanduser()
    if p.suffix and not p.is_dir():
        return p.parent
    return p
