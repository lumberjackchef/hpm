"""Daily markdown log writer.

Appends captured memories to ``~/.hpm/daily/YYYY-MM-DD.md`` as a plain-text
backup and audit trail.

The trail is best-effort (AGENTS contract #9): the vector store is the recall
source, so a trail that cannot be written never fails a capture that is already
committed. A failure warns once per distinct cause and returns ``None``. New
trail directories are created ``0700`` and new day files ``0600``; existing
files are left alone, mode and content.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

from . import config

logger = logging.getLogger(__name__)

# Keyed by failure cause, not a plain bool: a sidecar runs for days, and a trail
# outage that changes cause (EACCES -> ENOSPC) is worth one more line, while the
# same cause should not warn per capture. Cleared by the next successful append.
_trail_failure: str | None = None


def append_to_daily_log(
    content: str,
    source: str = "hermes",
    session_id: str | None = None,
    tags: list[str] | None = None,
    log_dir: str | None = None,
) -> str | None:
    """Append a memory entry to today's daily log file.

    Returns the log path, or ``None`` when the entry could not be written (the
    failure is logged; the caller's memory is stored either way).
    """
    log_path: Path | None = None
    try:
        log_path = _resolve_log_dir(log_dir) / f"{_today()}.md"
        _append_entry(log_path, _format_entry(content, source, session_id, tags))
    except (OSError, ValueError, RuntimeError) as exc:
        # OSError: the filesystem refused. ValueError: an unencodable path or
        # entry. RuntimeError: `~` that does not expand to a home directory.
        _warn_trail_unavailable(exc, log_path)
        return None

    _clear_trail_failure()
    return str(log_path)


def _today() -> str:
    """Return the UTC date used for the day file name."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _format_entry(
    content: str,
    source: str,
    session_id: str | None,
    tags: list[str] | None,
) -> str:
    """Render one markdown entry (a line plus optional indented metadata)."""
    tags_str = ", ".join(tags) if tags else ""
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    session_str = f" (session: {session_id})" if session_id else ""

    entry_parts = [f"- **[{ts}]** {content}"]
    if tags_str:
        entry_parts.append(f"  tags: {tags_str}")
    if session_str:
        entry_parts.append(f"  source: {source}{session_str}")
    return "\n".join(entry_parts) + "\n"


def _append_entry(log_path: Path, entry: str) -> None:
    """Append one entry to *log_path*, creating a private trail if needed.

    Unencodable characters are replaced rather than dropping the whole line:
    the audit record is worth more than an exact tag string. A file left
    mid-line by an earlier failed write (full disk) gets a newline first, so
    entries never run together.
    """
    log_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)

    flags = os.O_RDWR | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(log_path, flags, 0o600)
    try:
        handle = os.fdopen(fd, "ab+")
    except OSError:
        os.close(fd)
        raise

    with handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() and _last_byte(handle) != b"\n":
            handle.write(b"\n")
        handle.write(entry.encode("utf-8", "replace"))


def _last_byte(handle: BinaryIO) -> bytes:
    """Return the final byte of an open binary file without moving past it."""
    handle.seek(-1, os.SEEK_END)
    return handle.read(1)


def _warn_trail_unavailable(exc: BaseException, log_path: Path | None) -> None:
    """Warn once per distinct failure cause that the trail is not being written."""
    global _trail_failure
    reason = getattr(exc, "strerror", None) or type(exc).__name__
    key = f"{type(exc).__name__}:{reason}"
    if _trail_failure == key:
        return
    _trail_failure = key
    location = str(log_path) if log_path else "HPM_DAILY_LOG (unresolved)"
    logger.warning(
        "daily audit trail unavailable (%s); memory kept, trail line dropped: %s",
        reason,
        location,
    )


def _clear_trail_failure() -> None:
    """End the current failure episode so the next failure warns again."""
    global _trail_failure
    _trail_failure = None


def _reset_trail_health() -> None:
    """Forget any recorded trail failure (test seam)."""
    _clear_trail_failure()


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
