"""Tell the owner something by running the configured notify command."""
from __future__ import annotations

import re
import subprocess

from .config import WakeConfig

# remind-owner reads only $1 (WHEN) and $2 (NAME), and ssh joins its argv into one remote
# shell string, so both must be free of shell metacharacters and spaces.
_SAFE = re.compile(r"[A-Za-z0-9.:+_-]{1,64}")
MAX_CHARS = 4000


def _clean(message: str) -> str:
    out = "".join(c if (c == "\n" or c.isprintable()) else " " for c in message)
    return out[:MAX_CHARS]


def notify_owner(cfg: WakeConfig, name: str, message: str, run=subprocess.run) -> bool:
    if not _SAFE.fullmatch(name) or not _SAFE.fullmatch(cfg.notify_when):
        return False
    try:
        r = run(cfg.notify_cmd + [cfg.notify_when, name], input=_clean(message),
                capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=60)
    except (OSError, ValueError, subprocess.SubprocessError):
        return False
    return r.returncode == 0
