"""What the machine and each job run used, recorded under <queue root>/usage.

The runner's main loop reports run starts and ends, and a `Sampler` thread
takes readings. Recording is never allowed to affect a job, so no public
method raises. The lock guards the open runs and the files, and is never
held during a reading: the main loop must not wait for /proc or nvidia-smi.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import socket
import threading
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

from gpuqueue.usage_read import read_gpus, read_machine, read_trees

log = logging.getLogger(__name__)

_SAMPLES = re.compile(r"samples-(\d{8})\.jsonl")


def _dumps(obj: dict) -> str:
    return json.dumps(obj, separators=(",", ":"))


def _load(path: Path) -> dict:
    """The JSON object in `path`, or {} if it is missing or invalid.

    Any other read error raises: the file may be fine."""
    try:
        data = json.loads(path.read_bytes())
    except (FileNotFoundError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _replace(path: Path, obj: dict) -> None:
    part = path.with_name(path.name + ".part")
    part.write_text(_dumps(obj))
    os.replace(part, path)


def _append(path: Path, line: str) -> None:
    fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o666)
    try:
        data = (line + "\n").encode()
        size = os.fstat(fd).st_size
        if size and os.pread(fd, 1, size - 1) != b"\n":
            data = b"\n" + data
        if os.write(fd, data) != len(data):
            raise OSError(f"short write to {path}")
    finally:
        os.close(fd)


def _is_time(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _day(t: float) -> datetime:
    return datetime.fromtimestamp(t, timezone.utc)


_GPU_KEYS = ("uuid", "name", "vram_mb")


def _gpu_names(gpus: list[dict]) -> list[dict]:
    return [{k: g[k] for k in _GPU_KEYS} for g in gpus]


def _known_gpus(box: dict) -> list[dict]:
    """The gpus of an earlier box.json, or [] if they are not a valid list."""
    gpus = box.get("gpus")
    if not isinstance(gpus, list) or not all(
            isinstance(g, dict) and all(k in g for k in _GPU_KEYS)
            for g in gpus):
        return []
    return _gpu_names(gpus)


class _Stat:
    """Average and peak of the values that were not None."""

    def __init__(self):
        self.n, self.total, self.peak = 0, 0, None

    def add(self, value) -> None:
        if value is None:
            return
        self.n += 1
        self.total += value
        self.peak = value if self.peak is None else max(self.peak, value)

    @property
    def avg(self):
        return self.total / self.n if self.n else None


class _Run:
    def __init__(self, job: str, project: str, lane: str, pid: int,
                 t0: float, m0: float):
        self.id = f"{job}@{int(t0 * 1000)}"
        self.job, self.project, self.lane, self.pid = job, project, lane, pid
        self.t0 = self.t_last = t0
        # The job's tree starts with no CPU time used.
        self.cpu_s, self.mono = 0.0, m0
        self.n = self.gpu_n = self.gpu_alone_n = 0
        self.cpu, self.ram = _Stat(), _Stat()
        self.util, self.vram = _Stat(), _Stat()

    def record(self, t1: float, outcome: str | None = None,
               exit_code: int | None = None) -> dict:
        return {
            "run": self.id, "job": self.job, "project": self.project,
            "lane": self.lane, "t0": self.t0, "t1": t1, "outcome": outcome,
            "exit": exit_code, "n": self.n,
            "cpu_avg": self.cpu.avg, "cpu_peak": self.cpu.peak,
            "ram_avg": self.ram.avg, "ram_peak": self.ram.peak,
            "gpu_n": self.gpu_n, "gpu_alone_n": self.gpu_alone_n,
            "util_avg": self.util.avg, "util_peak": self.util.peak,
            "vram_avg": self.vram.avg, "vram_peak": self.vram.peak}


class Recorder:
    def __init__(self, root: Path, keep_days: int = 14,
                 holders: Callable[[], list[int | None]] = list,
                 clock=time.time, mono=time.monotonic,
                 machine=read_machine, trees=read_trees, gpus=read_gpus):
        """`root` is <queue root>/usage. `holders` gives the usage_pid of
        each live claim on card 0. Does no I/O."""
        self.root = Path(root)
        self.keep_days = keep_days
        self._holders, self._clock, self._mono = holders, clock, mono
        self._machine, self._trees, self._gpus = machine, trees, gpus
        self._lock = threading.Lock()
        self._runs: dict[str, _Run] = {}          # job id -> its open run
        self._previous: tuple[float | None, float] | None = None
        self._no_gpu = False
        self._gpu_count = 0
        self._box: dict = {}                      # as last written
        self._box_stale = False                   # its gpus are not fresh
        self._pruned: str | None = None
        self._failed = False
        self._lines: list[str] = []               # not yet in runs.jsonl
        self._open_steps: list[Callable[[], None]] = []   # not yet done
        self._leftovers_read = False
        # While True, active.json still holds the previous process's runs.
        self._keep_active = False

    def open(self) -> None:
        """Make the directory, write box.json, close leftover runs.

        `sample` retries whatever fails here."""
        self._keep_active = not self._leftovers_read
        self._open_steps = [self._mkdir, self._write_box,
                            self._close_leftovers]
        self._try_open()

    def run_started(self, job: str, project: str, lane: str,
                    pid: int) -> None:
        try:
            with self._lock:
                old = self._runs.pop(job, None)
                if old is not None:     # its end was never reported
                    self._queue_end(old, old.t_last, "interrupted", None)
                run = _Run(job, project, lane, pid,
                           self._clock(), self._mono())
                # Queued first: a run that cannot be written is not tracked.
                self._queue({
                    "ev": "start", "run": run.id, "job": job,
                    "project": project, "lane": lane, "t0": run.t0})
                self._runs[job] = run
                self._save()
        except Exception:
            self._report()

    def run_ended(self, job: str, outcome: str, exit_code: int | None,
                  at: float | None = None) -> None:
        try:
            with self._lock:
                run = self._runs.pop(job, None)
                if run is None:
                    return
                t1 = self._clock() if at is None else at
                self._queue_end(run, t1, outcome, exit_code)
                self._save()
        except Exception:
            self._report()

    def _queue(self, line: dict) -> None:
        """Serialised now, so that only a failed write is ever retried."""
        self._lines.append(_dumps(line))

    def _queue_end(self, run: _Run, t1: float, outcome: str,
                   exit_code: int | None) -> None:
        # The clock may have stepped back since the start.
        self._queue({"ev": "end",
                     **run.record(max(t1, run.t0), outcome, exit_code)})

    def sample(self) -> None:
        try:
            self._restore_directory()
            opened = self._try_open()
            if self._sample() and opened:
                self._failed = False
        except Exception:
            self._report()

    def _try_open(self) -> bool:
        """Do the steps of `open` still to be done. True when none are left."""
        for step in list(self._open_steps):
            try:
                step()
                self._open_steps.remove(step)
            except Exception:
                self._report()
                # Without the directory, "no active.json" proves nothing.
                if step == self._mkdir:
                    break
        return not self._open_steps

    def _restore_directory(self) -> None:
        """Redo `open` if usage/ was removed while we were running."""
        if self._mkdir in self._open_steps or self.root.is_dir():
            return
        redo = [self._mkdir, self._write_box]
        self._open_steps = redo + [s for s in self._open_steps
                                   if s not in redo]

    def _mkdir(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)

    def _sample(self) -> bool:
        """Take and write one reading. False if holders() failed."""
        with self._lock:
            runs = list(self._runs.values())

        # No lock while reading: these can take seconds.
        t, now = self._clock(), self._mono()
        machine = self._machine()
        # Job intervals end where the trees are read.
        read_at = self._mono() if runs else now
        trees = self._trees([r.pid for r in runs]) if runs else {}
        # The holders on both sides of the GPU reading: one that came or
        # went during it may be in the figures.
        before = self._read_holders() if runs else []
        gpus = self._read_gpus()
        after = self._read_holders() if runs else []
        held = before is not None and after is not None
        if not held:
            before = after = []

        cpu = None
        if self._previous is not None and machine.cpu_s is not None:
            used_s, then = self._previous
            if used_s is not None and machine.cpu_s >= used_s and now > then:
                cpu = (machine.cpu_s - used_s) / (now - then)
        self._previous = (machine.cpu_s, now)

        if gpus is None:
            readings = [{"util": None, "vram": None}
                        for _ in range(self._gpu_count)]
        else:
            self._gpu_count = len(gpus)
            readings = [{"util": g["util"], "vram": g["vram"]} for g in gpus]

        # Before writing: a full disk must still be able to free space.
        pruned = True
        try:
            self._prune(t)
        except Exception:
            self._report()
            pruned = False

        with self._lock:
            jobs = []
            for run in runs:
                # Ended, or requeued as a new run, while we were reading.
                if self._runs.get(run.job) is not run or run.pid not in trees:
                    continue
                cpu_s, rss = trees[run.pid]
                # Over under a second the rate is noise. Keep the baseline,
                # so that the next sample covers the whole time.
                used = None
                if read_at - run.mono >= 1:
                    used = max(cpu_s - run.cpu_s, 0.0) / (read_at - run.mono)
                    run.cpu_s, run.mono = cpu_s, read_at
                run.t_last = t
                run.n += 1
                run.cpu.add(used)
                run.ram.add(rss)
                if run.pid in before or run.pid in after:
                    run.gpu_n += 1
                    # A shared card's figures belong to no one job.
                    if before == after == [run.pid]:
                        run.gpu_alone_n += 1
                        if gpus:          # gpuq manages card 0 only
                            run.util.add(gpus[0]["util"])
                            run.vram.add(gpus[0]["vram"])
                jobs.append({"run": run.id, "cpu": used, "ram": rss})
            _append(self.root / f"samples-{_day(t):%Y%m%d}.jsonl",
                    _dumps({"t": t, "cpu": cpu, "ram": machine.ram,
                            "gpu": readings, "jobs": jobs}))
            self._save()
            if gpus is not None and self._box_stale:
                box = {**self._box, "gpus": _gpu_names(gpus)}
                _replace(self.root / "box.json", box)
                self._box, self._box_stale = box, False
        return held and pruned

    def _read_holders(self) -> list[int | None] | None:
        try:
            return self._holders()
        except Exception:
            self._report()
            return None

    def _read_gpus(self) -> list[dict] | None:
        if self._no_gpu:
            return []
        gpus = self._gpus()
        # [] means there is no nvidia-smi, so never ask again.
        self._no_gpu = gpus == []
        return gpus

    def _write_box(self) -> None:
        machine = self._machine()
        gpus = self._read_gpus()
        with self._lock:
            # What we wrote ourselves stands in for a file since removed.
            old = _load(self.root / "box.json") or self._box
            old_id = old.get("id")
            known = _gpu_names(gpus) if gpus is not None else _known_gpus(old)
            box = {"v": 1,
                   "id": old_id if isinstance(old_id, str) and old_id
                   else uuid.uuid4().hex,
                   "host": socket.gethostname(), "cores": machine.cores,
                   "ram": machine.ram_total, "gpus": known}
            self._gpu_count = len(known)
            _replace(self.root / "box.json", box)
            # A failed query is not "no GPU": a later sample refreshes it.
            self._box, self._box_stale = box, gpus is None

    def _close_leftovers(self) -> None:
        """End the runs a previous runner left in active.json."""
        with self._lock:
            if not self._leftovers_read:
                # {} if there is none, or a power cut tore it.
                active = _load(self.root / "active.json")
                runs, t = active.get("runs"), active.get("t")
                for run in runs if isinstance(runs, list) else []:
                    if isinstance(run, dict):
                        t0 = run.get("t0")
                        t1 = next((v for v in (t, run.get("t1"), t0)
                                   if _is_time(v)), None)
                        if _is_time(t0) and t1 is not None:
                            t1 = max(t1, t0)
                        self._queue({"ev": "end", **run, "t1": t1,
                                     "outcome": "interrupted", "exit": None})
                self._leftovers_read, self._keep_active = True, False
            self._save()

    def _save(self) -> None:
        """Write the waiting lines, then active.json. Call with the lock.

        A line that cannot be written stays for the next call, and
        active.json is left alone until then, so that leftover runs are
        not forgotten before their end lines are written."""
        while self._lines:
            _append(self.root / "runs.jsonl", self._lines[0])
            del self._lines[0]
        if not self._keep_active:
            self._write_active()

    def _write_active(self) -> None:
        """Call with the lock held."""
        _replace(self.root / "active.json", {
            "t": self._clock(),
            "runs": [r.record(r.t_last) for r in self._runs.values()]})

    def _prune(self, t: float) -> None:
        today = f"{_day(t):%Y%m%d}"
        if today == self._pruned:
            return
        oldest = f"{_day(t) - timedelta(days=self.keep_days):%Y%m%d}"
        for path in self.root.iterdir():
            match = _SAMPLES.fullmatch(path.name)
            if match and match[1] < oldest:
                path.unlink(missing_ok=True)
        self._pruned = today

    def _report(self) -> None:
        """Log the first failure; say no more until a sample succeeds."""
        if not self._failed:
            self._failed = True
            log.error("usage recording failed", exc_info=True)


class Sampler(threading.Thread):
    def __init__(self, recorder: Recorder, interval_s: float):
        super().__init__(name="usage-sampler", daemon=True)
        self._recorder = recorder
        self._interval_s = interval_s
        self._stopping = threading.Event()

    def run(self) -> None:
        while not self._stopping.is_set():
            self._recorder.sample()
            self._stopping.wait(self._interval_s)

    def stop(self) -> None:
        self._stopping.set()


class NullRecorder:
    """Stands in for a Recorder when sampling is off."""

    def run_started(self, job: str, project: str, lane: str,
                    pid: int) -> None:
        pass

    def run_ended(self, job: str, outcome: str, exit_code: int | None,
                  at: float | None = None) -> None:
        pass

    def sample(self) -> None:
        pass
