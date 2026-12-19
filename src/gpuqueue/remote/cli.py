"""gpuq-remote: submit GPU jobs to a box over ssh and record who submitted them."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from ..config import ConfigError
from ..spec import _SAFE_ID
from .config import WakeConfig, load_wake_config
from .registry import Record, Registry
from .ssh import Box, SshFailed


def headless_boxes(reg: Registry, session_id: str) -> set[str] | None:
    """None unless some record of the session is `resuming` (a headless resume);
    then the boxes the session has records for."""
    recs = reg.by_session(session_id)
    if not any(r.status == "resuming" for r in recs):
        return None
    return {r.box for r in recs}


def _err(msg: str) -> None:
    print(f"gpuq-remote: {msg}", file=sys.stderr)


def _claude_pid(env) -> int | None:
    try:
        return int(env.get("CLAUDE_PID", ""))
    except (TypeError, ValueError):
        return None


def _submit(a, cfg, reg, env, box_factory, now, cwd) -> int:
    # only gpuq submit's own flags, before its first `--`; the job's command after it is
    # never inspected
    own = a.args[:a.args.index("--")] if "--" in a.args else a.args
    if any(x == "--wait" or x.startswith("--wait=") for x in own):
        _err("--wait is not supported here, because gpuq prints more after the id; "
             "submit, then use `gpuq-remote wait`")
        return 2
    session = env.get("CLAUDE_CODE_SESSION_ID")
    if session:
        allowed = headless_boxes(reg, session)
        if allowed is not None and a.box not in allowed:
            _err(f"this is a headless resume and may only use box(es): "
                 f"{', '.join(sorted(allowed))}")
            return 2
    prefix = a.prefix if a.prefix is not None else cfg.default_prefix
    try:
        r = box_factory(a.box, prefix, timeout_s=cfg.ssh_timeout_s).gpuq(["submit", *a.args])
    except SshFailed as e:
        _err(f"{e}. The job may have been queued on {a.box} anyway; check with "
             "`gpuq-remote show` or `gpuq list` on the box. Nothing was recorded, so no "
             "session will be woken for it.")
        return 3
    sys.stdout.write(r.stdout or "")
    sys.stderr.write(r.stderr or "")
    if r.returncode != 0:
        return r.returncode
    lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip()]
    job_id = lines[-1] if lines else ""
    if not _SAFE_ID.match(job_id):
        _err("could not read a job id from gpuq's output; nothing will be woken for this job")
        return 0
    if not session:
        _err("no session (CLAUDE_CODE_SESSION_ID is not set); no session will be woken "
             f"when {job_id} ends")
        return 0
    try:
        reg.put(Record(job_id=job_id, box=a.box, prefix=prefix, session_id=session,
                       claude_pid=_claude_pid(env), cwd=cwd, submitted_at=now()))
    except (ValueError, OSError) as e:
        _err(f"job {job_id} was queued but not recorded, so no session will be woken: {e}")
    return 0


def _resolve(spec: str, cfg, reg, env):
    """-> (box, job_id, prefix) or an error string."""
    if ":" in spec:
        box, job_id = spec.split(":", 1)
        for r in reg.all():
            if r.box == box and r.job_id == job_id:
                return box, job_id, r.prefix
        return box, job_id, cfg.default_prefix
    session = env.get("CLAUDE_CODE_SESSION_ID")
    pools = ([reg.by_session(session)] if session else []) + [reg.all()]
    for pool in pools:
        hits = {(r.box, r.prefix) for r in pool if r.job_id == spec}
        if len(hits) == 1:
            (box, prefix), = hits
            return box, spec, prefix
        if len(hits) > 1:
            return (f"job {spec} exists on several boxes "
                    f"({', '.join(sorted(b for b, _ in hits))}); use BOX:ID")
    return f"no such job: {spec}"


def _lookup(a, cfg, reg, env, box_factory):
    res = _resolve(a.job, cfg, reg, env)
    if isinstance(res, str):
        _err(res)
        return None
    box, job_id, prefix = res
    b = box_factory(box, prefix, timeout_s=cfg.ssh_timeout_s)
    row = b.show(job_id)
    if row is None:
        _err(f"no such job: {job_id} on {box}")
        return None
    return b, row


_USAGE = "usage: gpuq-remote submit BOX [--prefix PREFIX] -- <arguments for gpuq submit>"


def _parse_submit(rest: list[str]):
    """BOX and --prefix come before the first `--`; everything after it is forwarded
    verbatim to `gpuq submit`. The first `--` itself is not forwarded."""
    if "--" not in rest:
        raise UsageError("missing `--` before the gpuq submit arguments")
    i = rest.index("--")
    own, fwd = rest[:i], rest[i + 1:]
    prefix, pos, k = None, [], 0
    while k < len(own):
        x = own[k]
        if x == "--prefix" and k + 1 < len(own):
            prefix, k = own[k + 1], k + 2
        elif x.startswith("--prefix="):
            prefix, k = x[len("--prefix="):], k + 1
        else:
            pos.append(x)
            k += 1
    if len(pos) != 1 or pos[0].startswith("-"):
        raise UsageError("expected exactly one BOX before `--`")
    return argparse.Namespace(cmd="submit", prefix=prefix, box=pos[0], args=fwd)


class UsageError(Exception):
    pass


def main(argv=None, *, env=os.environ, cfg: WakeConfig | None = None, box_factory=Box,
         notifier=None, now=time.time, cwd=None) -> int:
    p = argparse.ArgumentParser(prog="gpuq-remote")
    sub = p.add_subparsers(dest="cmd", required=True)
    # submit's arguments are forwarded verbatim, including a literal `--`, which
    # argparse would swallow, so they are split off by hand below.
    sub.add_parser("submit", help="gpuq-remote submit [--prefix P] BOX [gpuq submit args...]")
    sh = sub.add_parser("show", help="gpuq show for a job")
    sh.add_argument("job", help="ID or BOX:ID")
    lg = sub.add_parser("log", help="tail a job's log")
    lg.add_argument("job", help="ID or BOX:ID")
    lg.add_argument("--stderr", action="store_true")
    lg.add_argument("--lines", type=int, default=None)
    try:
        argv = list(sys.argv[1:] if argv is None else argv)
        if argv[:1] == ["submit"]:
            a = _parse_submit(argv[1:])
        else:
            a = p.parse_args(argv)
        cfg = cfg if cfg is not None else load_wake_config()
    except (ConfigError, UsageError) as e:
        _err(str(e))
        if isinstance(e, UsageError):
            print(_USAGE, file=sys.stderr)
        return 2
    reg = Registry(cfg.state_dir)
    try:
        if a.cmd == "submit":
            return _submit(a, cfg, reg, env, box_factory, now,
                           cwd if cwd is not None else os.getcwd())
        found = _lookup(a, cfg, reg, env, box_factory)
        if found is None:
            return 2
        box, row = found
        if a.cmd == "show":
            print(json.dumps(row, indent=1))
            return 0
        path = row.get("stderr_log" if a.stderr else "stdout_log")
        if not path:
            _err("job has no such log")
            return 2
        lines = a.lines if a.lines is not None else cfg.log_tail_lines
        r = box.tail(path, lines)
        sys.stdout.write(r.stdout or "")
        sys.stderr.write(r.stderr or "")
        return r.returncode
    except SshFailed as e:
        _err(str(e))
        return 3


if __name__ == "__main__":
    sys.exit(main())
