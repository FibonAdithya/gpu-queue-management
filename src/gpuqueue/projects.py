"""Add a `[project.NAME]` block to gpuq.toml.

The runner re-reads `[project.*]` when the file's (mtime_ns, inode, size)
changes, so the atomic `os.replace` here is picked up without a restart.
"""
from __future__ import annotations

import fcntl
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .config import ProjectConfig, load_config
from .git_ops import ensure_checkout, GitError

_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")


class ProjectExists(ValueError):
    pass


@dataclass
class AddResult:
    project: ProjectConfig
    clone_error: str | None


def _quote(label: str, value: str) -> str:
    """A TOML basic string, after refusing everything that needs an escape."""
    for ch in value:
        if ch in '"\\' or ord(ch) < 0x20 or ord(ch) == 0x7F:
            raise ValueError(f"{label} contains a character that is not allowed: {ch!r}")
    return f'"{value}"'


def _abs(path) -> str:
    return os.path.abspath(os.path.expanduser(path))


def add_project(config_path: Path, name: str, remote: str,
                checkout: Path | None = None, venv: Path | None = None,
                commit_artifacts: bool = False, clone=None) -> AddResult:
    # a `~/x` path arrives literally over ssh, unexpanded by any shell
    config_path = Path(_abs(config_path))
    if not _NAME.fullmatch(name):
        raise ValueError(f"project name must match [A-Za-z0-9_-]{{1,64}}: {name!r}")
    if checkout is None:
        checkout = config_path.parent / "checkouts" / name
    checkout = Path(_abs(checkout))
    if venv is not None:
        venv = Path(_abs(venv))
    q_remote = _quote("remote", remote)
    q_checkout = _quote("checkout", str(checkout))
    q_venv = _quote("venv", str(venv)) if venv is not None else None

    lock_path = config_path.with_name(config_path.name + ".lock")
    with open(lock_path, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = load_config(config_path).projects
        if name in existing:
            raise ProjectExists(f"project {name!r} already exists")
        if q_venv is None:
            venvs = {p.venv for p in existing.values()}
            if len(venvs) != 1:
                raise ValueError(
                    "cannot choose a venv: " + (
                        "no projects to copy it from" if not venvs
                        else "existing projects use different venvs")
                    + "; pass --venv")
            only = next(iter(venvs))
            if only is not None:
                venv = only
                q_venv = _quote("venv", str(only))

        block = f'\n[project.{name}]\nremote = {q_remote}\ncheckout = {q_checkout}\n'
        if q_venv is not None:
            block += f"venv = {q_venv}\n"
        if commit_artifacts:
            block += "commit_artifacts = true\n"

        text = config_path.read_text()
        if text and not text.endswith("\n"):
            text += "\n"
        fd, tmp = tempfile.mkstemp(dir=config_path.parent, prefix=config_path.name + ".")
        try:
            with os.fdopen(fd, "w") as f:
                f.write(text + block)
            project = load_config(Path(tmp)).projects[name]
            os.chmod(tmp, config_path.stat().st_mode & 0o7777)
            os.replace(tmp, config_path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    do_clone = clone if clone is not None else ensure_checkout
    try:
        do_clone(project)
    except (GitError, OSError) as e:
        return AddResult(project, str(e))
    return AddResult(project, None)
