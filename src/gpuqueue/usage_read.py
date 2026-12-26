"""One reading of what the machine, its job trees and its GPUs are using.

Imports nothing from gpuqueue, like `procs.py`. Nothing here raises on an
unreadable file or a process that has exited: what could not be read is
None, never 0, because a zero would be recorded as an idle machine.
"""
from __future__ import annotations

import os
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

GPU_QUERY = ["nvidia-smi",
             "--query-gpu=uuid,name,memory.total,utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"]


@dataclass(frozen=True)
class Machine:
    cpu_s: float | None      # cumulative CPU seconds used by the machine or container
    cores: float | None
    ram: int | None
    ram_total: int | None


def _text(*parts: str) -> str | None:
    try:
        return Path(*parts).read_text().strip()
    except (OSError, ValueError):
        return None


def _int(text: str | None) -> int | None:
    try:
        return int(text)
    except (TypeError, ValueError):
        return None


def _field(text: str | None, key: str) -> int | None:
    """The number after `key` in a file of `key value` lines."""
    for line in (text or "").splitlines():
        words = line.split()
        if len(words) > 1 and words[0] == key:
            return _int(words[1])
    return None


def _host_cpu(proc: str) -> tuple[float | None, float | None]:
    """(CPU seconds used, core count) from /proc/stat."""
    lines = (_text(proc, "stat") or "").splitlines()
    cores = sum(1 for l in lines if l.startswith("cpu") and l[3:4].isdigit())
    cpu_s = None
    for line in lines:
        words = line.split()
        if words[:1] == ["cpu"]:
            try:
                # user nice system, then irq softirq: not idle, iowait or
                # steal, and guest time is not added a second time.
                ticks = sum(int(words[i]) for i in (1, 2, 3, 6, 7))
                cpu_s = ticks / os.sysconf("SC_CLK_TCK")
            except (IndexError, ValueError):
                pass
    return cpu_s, float(cores) if cores else None


def read_machine(proc: str = "/proc",
                 cgroup: str = "/sys/fs/cgroup") -> Machine:
    cpu_s, cores = _host_cpu(proc)
    meminfo = _text(proc, "meminfo")
    total_kb = _field(meminfo, "MemTotal:")
    free_kb = _field(meminfo, "MemAvailable:")
    ram_total = None if total_kb is None else total_kb * 1024

    # A limited container exactly when cpu.max exists. Its usage is its
    # own; only a limit of "max" falls back to the host's total.
    if not os.path.exists(os.path.join(cgroup, "cpu.max")):
        ram = (None if total_kb is None or free_kb is None
               else (total_kb - free_kb) * 1024)
        return Machine(cpu_s, cores, ram, ram_total)

    usec = _field(_text(cgroup, "cpu.stat"), "usage_usec")
    quota = (_text(cgroup, "cpu.max") or "").split()
    if quota[:1] != ["max"]:
        try:
            cores = int(quota[0]) / int(quota[1])
        except (IndexError, ValueError, ZeroDivisionError):
            cores = None
    limit = _text(cgroup, "memory.max")
    if limit != "max":
        ram_total = _int(limit)
    current = _int(_text(cgroup, "memory.current"))
    cache = _field(_text(cgroup, "memory.stat"), "inactive_file")
    return Machine(
        None if usec is None else usec / 1e6,
        cores,
        None if current is None or cache is None else current - cache,
        ram_total)


def _processes(proc: str) -> dict[int, tuple[str, int, int, int, int]]:
    """pid -> (state, ppid, session, CPU ticks, resident pages)."""
    try:
        names = os.listdir(proc)
    except OSError:
        return {}
    found = {}
    for name in names:
        if not name.isdigit():
            continue
        try:
            raw = Path(proc, name, "stat").read_bytes()
            # The process name is free-form and may hold ")" or a newline.
            f = raw[raw.rindex(b")") + 1:].split()
            found[int(name)] = (
                f[0].decode(), int(f[1]), int(f[3]),
                # utime stime, and the same for children already reaped
                sum(int(v) for v in f[11:15]), int(f[21]))
        except (OSError, ValueError, IndexError):
            continue
    return found


def read_trees(pids: Iterable[int],
               proc: str = "/proc") -> dict[int, tuple[float, int]]:
    """Root pid -> (cumulative CPU seconds, resident bytes).

    A process belongs to a root when it descends from it or is in the
    session the root leads, which still holds after it is reparented.
    """
    roots = set(pids)
    procs = _processes(proc)
    totals: dict[int, list[int]] = {}
    live: set[int] = set()
    for pid, (state, _, session, ticks, pages) in procs.items():
        owners = roots & {session}
        seen: set[int] = set()
        up = pid
        # `seen` because the scan is not atomic: a reused pid can loop.
        while up in procs and up not in seen:
            seen.add(up)
            owners |= roots & {up}
            up = procs[up][1]
        for root in owners:
            total = totals.setdefault(root, [0, 0])
            total[0] += ticks
            total[1] += pages
            if state not in ("Z", "X"):
                live.add(root)
    tick, page = os.sysconf("SC_CLK_TCK"), os.sysconf("SC_PAGE_SIZE")
    return {r: (totals[r][0] / tick, totals[r][1] * page) for r in live}


def read_gpus(run=subprocess.run) -> list[dict] | None:
    """One entry per GPU; [] without nvidia-smi, None if the query failed."""
    try:
        out = run(GPU_QUERY, capture_output=True, text=True, timeout=5)
        if out.returncode != 0:
            return None
        gpus = []
        for line in out.stdout.splitlines():
            if not line.strip():
                continue
            uuid, name, total, util, used = (v.strip() for v in line.split(","))
            # "[N/A]" and "[Not Supported]" are not numbers, so None.
            util = None if util.startswith("[") else float(util)
            gpus.append({"uuid": uuid, "name": name, "vram_mb": _int(total),
                         "util": util, "vram": _int(used)})
        return gpus
    except FileNotFoundError:
        return []
    except Exception:
        return None
