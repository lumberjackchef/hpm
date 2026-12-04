"""Daily markdown log writer.

Appends captured memories to ``~/.hpm/daily/YYYY-MM-DD.md``
as a plain-text backup and audit trail.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from pathlib import Path

from . import config

logger = logging.getLogger(__name__)

# One warning per failure episode: the trail can be down for a long stretch, and
# a per-capture warning would flood a sidecar's stderr. Reset by a success.
_trail_warning_emitted = False


def append_to_daily_log(
    content: str,
    source: str = "hermes",
    session_id: str | None = None,
    tags: list[str] | None = None,
    log_dir: str | None = None,
) -> str | None:
    """Append a memory entry to today's daily log file.

    The trail is a best-effort backup (contract #9): the caller's memory is
    already committed, so an unwritable trail must not be reported as a failed
    capture. Returns the log path, or ``None`` when the write failed.
    """
    log_dir_path = _resolve_log_dir(log_dir)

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

    try:
        log_dir_path.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(log_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            f.write(entry)
    except OSError as exc:
        _warn_trail_unavailable(log_path, exc)
        return None

    _clear_trail_warning()
    return str(log_path)


def _warn_trail_unavailable(log_path: Path, exc: OSError) -> None:
    """Warn once per failure episode that the audit trail is not being written."""
    global _trail_warning_emitted
    if _trail_warning_emitted:
        return
    _trail_warning_emitted = True
    logger.warning(
        "daily audit trail unavailable (%s); memory kept, trail line dropped: %s",
        exc,
        log_path,
    )


def _clear_trail_warning() -> None:
    """End the current failure episode so the next failure warns again."""
    global _trail_warning_emitted
    _trail_warning_emitted = False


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
