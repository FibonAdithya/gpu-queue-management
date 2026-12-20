"""wake-tick: poll the boxes for waiting jobs and settle their states."""
from __future__ import annotations

import sys

from .config import WakeConfig
from .registry import Record, Registry
from .result import is_final, poll_states
from .ssh import SshFailed

MISSING_CONFIRM_S = 120


def _err(msg: str) -> None:
    print(f"gpuq-remote: {msg}", file=sys.stderr)


def _fresh(reg: Registry, rec: Record) -> Record | None:
    """Re-read a record just before changing it; None if it is no longer waiting."""
    cur = reg.get(rec.box, rec.job_id, rec.session_id)
    if cur is None or cur.status != "waiting":
        return None
    return cur


def settle(reg: Registry, cfg: WakeConfig, box_factory, now: float, notifier) -> None:
    """Called with the registry lock held by `tick`, so it never takes the lock itself.
    Each record is re-read before it is written and only the fields settle owns change."""
    groups: dict[tuple[str, str], list[Record]] = {}
    for rec in reg.all():
        if rec.status == "waiting" and rec.final is None:
            groups.setdefault((rec.box, rec.prefix), []).append(rec)
    gone: list[Record] = []
    for (box, prefix), recs in groups.items():
        ids = sorted({r.job_id for r in recs})
        rows = None
        try:
            rows = poll_states(box_factory(box, prefix, timeout_s=cfg.ssh_timeout_s), ids)
        except (SshFailed, ValueError) as e:
            _err(f"{box}: {e}")
        for rec in recs:
            cur = _fresh(reg, rec)
            if cur is None:
                continue
            if rows is None:
                # the streak starts at the first failure of this run of failures,
                # never at the last success (a suspended laptop has long gaps)
                if cur.unreachable_since is None:
                    cur.unreachable_since = now
                if now - cur.unreachable_since >= cfg.box_gone_after_s:
                    cur.status = "box_gone"
                    gone.append(cur)
                reg.put(cur)
                continue
            cur.unreachable_since = None
            row = rows.get(cur.job_id)
            if row is None:
                if cur.missing_since is None:
                    cur.missing_since = now
                elif now - cur.missing_since >= MISSING_CONFIRM_S:
                    cur.status = "box_gone"
                    gone.append(cur)
            else:
                cur.missing_since = None
                if is_final(row):
                    cur.final = row
                    cur.orphaned_since = None
                elif row.get("orphaned"):
                    if cur.orphaned_since is None:
                        cur.orphaned_since = now
                    elif now - cur.orphaned_since >= cfg.orphan_final_after_s:
                        cur.final = {**row, "state": "orphaned"}
                else:
                    cur.orphaned_since = None
            reg.put(cur)
    if gone:
        lines = [f"- box {r.box}, job {r.job_id}, session {r.session_id}" for r in gone]
        msg = "These gpuq jobs are marked box_gone (box unreachable or job vanished):\n" \
              + "\n".join(lines)
        try:
            ok = notifier("gpuq-box-gone", msg)
        except Exception as e:  # a failed message must not abort the tick
            ok, _ = False, _err(f"notification raised: {e}")
        if not ok:
            _err("could not notify the owner about box_gone jobs")


def tick(reg: Registry, cfg: WakeConfig, *, box_factory, now: float, notifier,
         claude_runner=None, session_alive=None) -> None:
    with reg.lock(blocking=False) as held:
        if not held:
            return
        settle(reg, cfg, box_factory, now, notifier)
