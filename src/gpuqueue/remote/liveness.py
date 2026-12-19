"""Tell a live Claude Code session from an ended one."""
from __future__ import annotations

import json
from pathlib import Path


def proc_start(pid: int, proc_root: Path) -> str | None:
    """Field 22 of ``<proc_root>/<pid>/stat`` (start time), or None.

    The command name is in parentheses and may contain spaces or parentheses,
    so fields are counted from after the last ``)``.
    """
    try:
        text = (Path(proc_root) / str(pid) / "stat").read_text()
    except (OSError, UnicodeDecodeError):
        return None
    _, sep, tail = text.rpartition(")")
    if not sep:
        return None
    fields = tail.split()  # field 3 is fields[0], so field 22 is fields[19]
    if len(fields) < 20:
        return None
    return fields[19]


def session_alive(session_id: str, sessions_dir: Path, proc_root: Path) -> bool:
    """True when a session file for ``session_id`` names a process still running.

    A pid alone is not enough because pids are reused, so the file's
    ``procStart`` must equal the process's current start time.
    """
    want = session_id.lower()
    try:
        files = list(Path(sessions_dir).glob("*.json"))
    except OSError:
        return False
    for f in files:
        try:
            data = json.loads(f.read_text())
        except (OSError, ValueError):  # UnicodeDecodeError is a ValueError
            continue
        if not isinstance(data, dict):
            continue
        sid, pid, start = data.get("sessionId"), data.get("pid"), data.get("procStart")
        if not isinstance(sid, str) or sid.lower() != want:
            continue
        if isinstance(pid, bool) or not isinstance(pid, int) or start is None:
            continue
        if proc_start(pid, proc_root) == str(start):
            return True
    return False
