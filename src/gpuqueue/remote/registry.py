"""Job registry for gpuq-remote: one JSON file per (box, job, session)."""
from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import re
import tempfile
import uuid
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Iterator

from ..spec import _SAFE_ID

log = logging.getLogger(__name__)
_BOX = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


@dataclass
class Record:
    job_id: str
    box: str
    prefix: str
    session_id: str
    claude_pid: int | None
    cwd: str
    submitted_at: float
    status: str = "waiting"
    final: dict | None = None
    unreachable_since: float | None = None
    orphaned_since: float | None = None
    missing_since: float | None = None
    resume: dict | None = None
    resumed_at: float | None = None
    resume_exit: int | None = None
    notified: bool = False
    report_title: str | None = None


# Field -> allowed types; a field here may also be bool only if bool is listed explicitly,
# since bool is a subclass of int and every numeric field here means a real number.
_FIELD_TYPES: dict[str, tuple[type, ...]] = {
    "prefix": (str,),
    "cwd": (str,),
    "status": (str,),
    "claude_pid": (int, type(None)),
    "submitted_at": (int, float),
    "final": (dict, type(None)),
    "unreachable_since": (int, float, type(None)),
    "orphaned_since": (int, float, type(None)),
    "missing_since": (int, float, type(None)),
    "resume": (dict, type(None)),
    "resumed_at": (int, float, type(None)),
    "resume_exit": (int, type(None)),
    "notified": (bool,),
    "report_title": (str, type(None)),
}


def _check_types(rec: Record) -> None:
    for name, types in _FIELD_TYPES.items():
        v = getattr(rec, name)
        if (isinstance(v, bool) and bool not in types) or not isinstance(v, types):
            raise TypeError(f"{name} has the wrong type: {v!r}")


def _check(box: str, job_id: str, session_id: str) -> None:
    if not isinstance(box, str) or not _BOX.match(box) or box in (".", ".."):
        raise ValueError(f"bad box name {box!r}")
    if not isinstance(job_id, str) or not _SAFE_ID.match(job_id):
        raise ValueError(f"bad job id {job_id!r}")
    try:
        ok = str(uuid.UUID(session_id)) == str(session_id).lower()
    except (ValueError, AttributeError, TypeError):
        ok = False
    if not ok:
        raise ValueError(f"session id is not a UUID: {session_id!r}")


class Registry:
    def __init__(self, state_dir: Path):
        self.state_dir = Path(state_dir)

    def _path(self, box: str, job_id: str, session_id: str) -> Path:
        _check(box, job_id, session_id)
        return self.state_dir / "jobs" / box / job_id / f"{session_id}.json"

    def put(self, rec: Record) -> None:
        rec.session_id = str(rec.session_id).lower() if isinstance(rec.session_id, str) else rec.session_id
        path = self._path(rec.box, rec.job_id, rec.session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".rec-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(asdict(rec), f, indent=1)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise

    @staticmethod
    def _load(path: Path) -> Record:
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            raise ValueError(f"record is not a JSON object: {path}")
        names = {f.name for f in fields(Record)}
        rec = Record(**{k: v for k, v in data.items() if k in names})
        _check(rec.box, rec.job_id, rec.session_id)
        _check_types(rec)
        return rec

    def get(self, box: str, job_id: str, session_id: str) -> Record | None:
        path = self._path(box, job_id, str(session_id).lower())
        try:
            return self._load(path)
        except FileNotFoundError:
            return None

    def all(self) -> list[Record]:
        out = []
        for path in sorted((self.state_dir / "jobs").glob("*/*/*.json")):
            try:
                out.append(self._load(path))
            except (OSError, ValueError, TypeError) as e:
                log.warning("skipping unreadable registry record %s: %s", path, e)
        return out

    def by_session(self, session_id: str) -> list[Record]:
        sid = str(session_id).lower()
        return [r for r in self.all() if r.session_id.lower() == sid]

    @contextlib.contextmanager
    def lock(self, blocking: bool = True) -> Iterator[bool]:
        """Exclusive flock on <state_dir>/registry.lock. Not re-entrant."""
        self.state_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.state_dir / "registry.lock", os.O_RDWR | os.O_CREAT, 0o600)
        held = False
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
                held = True
            except BlockingIOError:
                pass
            yield held
        finally:
            if held:
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
