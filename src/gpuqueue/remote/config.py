"""Laptop-side configuration for gpuq-remote."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

from ..config import ConfigError

DEFAULT_PATH = Path("~/.config/gpuq-wake/config.toml")
_PATH_FIELDS = ("state_dir", "sessions_dir", "proc_root", "reports_dir")
_NOTES = "docs/ai/notes/2026-12-19-bg-resume-check.md"


def _tools() -> list[str]:
    return [
        "Read", "Grep", "Glob", "Edit", "Write",
        "Bash(gpuq-remote:*)", "Bash(git status:*)", "Bash(git diff:*)",
        "Bash(git log:*)", "Bash(git add:*)", "Bash(git commit:*)",
        "Bash(git push:*)", "Bash(git fetch:*)", "Bash(git pull:*)",
        "Bash(uv run:*)",
    ]


@dataclass
class WakeConfig:
    owner: str = "FibonAdithya"
    state_dir: Path = field(default_factory=lambda: Path("~/.local/state/gpuq-wake").expanduser())
    sessions_dir: Path = field(default_factory=lambda: Path("~/.claude/sessions").expanduser())
    proc_root: Path = Path("/proc")
    claude_bin: str = "claude"
    resume_mode: str = "print"
    allowed_tools: list[str] = field(default_factory=_tools)
    daily_cap: int = 10
    resume_timeout_s: int = 1800
    box_gone_after_s: int = 21600
    orphan_final_after_s: int = 1800
    wait_poll_s: int = 30
    ssh_timeout_s: int = 60
    log_tail_lines: int = 50
    log_tail_bytes: int = 8192
    # BatchMode: the timer's service has no terminal and no ssh agent, so a password or
    # host-key prompt must fail at once. install-wake.sh checks ssh to this host.
    notify_cmd: list[str] = field(
        default_factory=lambda: ["ssh", "-o", "BatchMode=yes", "hermes-vm",
                                 "~/.local/bin/remind-owner"])
    notify_when: str = "1m"
    default_prefix: str = "/workspace"
    report_url_base: str = "http://127.0.0.1:8765/reports/"
    reports_dir: Path | None = None

    def __post_init__(self):
        # here, not in load_wake_config: tests build WakeConfig(state_dir=...) directly
        if self.reports_dir is None:
            self.reports_dir = Path(self.state_dir) / "reports"


def load_wake_config(path: Path | None = None) -> WakeConfig:
    p = Path(path if path is not None else DEFAULT_PATH).expanduser()
    if not p.exists():
        return WakeConfig()
    try:
        data = tomllib.loads(p.read_text())
    except (tomllib.TOMLDecodeError, OSError, UnicodeDecodeError) as e:
        raise ConfigError(f"cannot read {p}: {e}") from e
    known = {f.name for f in fields(WakeConfig)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ConfigError(f"unknown key(s) in {p}: {', '.join(unknown)}")
    for k in _PATH_FIELDS:
        if k in data:
            if not isinstance(data[k], str):
                raise ConfigError(f"{k} in {p} must be a string")
            data[k] = Path(data[k]).expanduser()
    cfg = WakeConfig(**data)
    if cfg.resume_mode != "print":
        raise ConfigError(
            f"resume_mode {cfg.resume_mode!r} is not implemented, only 'print' is; "
            f"see {_NOTES}")
    return cfg
