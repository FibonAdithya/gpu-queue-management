"""gpuq-remote: submit GPU jobs to a box over ssh and record who submitted them."""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

from ..config import ConfigError
from ..spec import _SAFE_ID
from .config import WakeConfig, load_wake_config
from . import liveness
from .notify import notify_owner
from .owner import is_owner_repo
from .registry import Record, Registry
from .reports import (
    SUMMARY_MAX, check_report_file, check_title, due_reports, load_registration, record_final,
    report_cwd, report_section, report_url, reports_of, startable, write_registration)
from .result import is_final, result_text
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


def _session_cwd(cfg, env, session: str, cwd: str) -> str:
    """The directory the session started in, from its session file, else `cwd`.
    The shell may have cd'd into a subdirectory, and `claude --resume` finds a transcript
    by the session's project directory."""
    pid = _claude_pid(env)
    if pid is None:
        return cwd
    try:
        data = json.loads((Path(cfg.sessions_dir) / f"{pid}.json").read_text())
    except (OSError, ValueError):
        return cwd
    if not isinstance(data, dict):
        return cwd
    sid, start = data.get("sessionId"), data.get("cwd")
    if isinstance(sid, str) and sid.lower() == session.lower() and isinstance(start, str) \
            and start:
        return start
    return cwd


def _submit(a, cfg, reg, env, box_factory, now, cwd) -> int:
    # only gpuq submit's own flags, before its first `--`; the job's command after it is
    # never inspected
    own = a.args[:a.args.index("--")] if "--" in a.args else a.args
    if any(x == "--wait" or x.startswith("--wait=") for x in own):
        _err("--wait is not supported here, because gpuq prints more after the id; "
             "submit, then use `gpuq-remote wait`")
        return 2
    session = env.get("CLAUDE_CODE_SESSION_ID")
    if a.report is not None:
        bad = check_title(a.report)
        if bad:
            _err(bad)
            return 2
        if not session:
            _err("--report needs CLAUDE_CODE_SESSION_ID, which is not set, so the report "
                 "could not be tied to a session; nothing was submitted")
            return 2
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
    # `gpuq submit --dedupe-key` can return the id of a job already recorded for this
    # session; overwriting that record would reset a `resuming` record to `waiting` and
    # drop its resume handle and final result. A record that fails to parse (TypeError, a
    # bad field type) is still a record: it must not be overwritten either.
    try:
        exists = reg.get(a.box, job_id, session) is not None
    except TypeError:
        exists = True
    except (ValueError, OSError) as e:
        _err(f"job {job_id} was queued but not recorded, so no session will be woken: {e}")
        return 0
    if exists:
        _err(f"job {job_id} on {a.box} was already recorded for this session; "
             "its record is left unchanged")
        return 0
    try:
        reg.put(Record(job_id=job_id, box=a.box, prefix=prefix, session_id=session,
                       claude_pid=_claude_pid(env), cwd=_session_cwd(cfg, env, session, cwd),
                       submitted_at=now(), report_title=a.report))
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


def _wait(a, cfg, reg, env, box_factory, now, sleep, alive) -> int:
    session = env.get("CLAUDE_CODE_SESSION_ID")
    jobs = {}  # (box, job_id) -> prefix
    for spec in a.jobs:
        res = _resolve(spec, cfg, reg, env)
        if isinstance(res, str):
            _err(res)
            return 2
        box, job_id, prefix = res
        if not any(r.box == box and r.job_id == job_id for r in reg.all()):
            _err(f"no such job: {spec}")
            return 2
        jobs[(box, job_id)] = prefix
    boxes = {}
    for (box, _), prefix in jobs.items():
        boxes.setdefault(box, box_factory(box, prefix, timeout_s=cfg.ssh_timeout_s))
    finals: dict[tuple, dict] = {}
    gone: set[tuple] = set()
    missing: dict[tuple, float] = {}
    orphaned: dict[tuple, float] = {}
    unreachable: dict[str, float] = {}
    while True:
        for box, b in boxes.items():
            pending = [j for (bx, j) in jobs if bx == box
                       and (bx, j) not in finals and (bx, j) not in gone]
            if not pending:
                continue
            t = now()
            try:
                rows = {r.get("id"): r for r in b.list_jobs()}
            except (SshFailed, ValueError) as e:
                _err(f"{e}; retrying")
                since = unreachable.setdefault(box, t)
                if t - since >= cfg.box_gone_after_s:
                    _err(f"{box} has been unreachable for {t - since:.0f}s; giving up on it")
                    gone.update((box, j) for j in pending)
                continue
            unreachable.pop(box, None)
            for j in pending:
                k, row = (box, j), rows.get(j)
                if row is None:
                    since = missing.setdefault(k, t)
                    if t - since >= 120:
                        _err(f"job {j} is not on {box}")
                        gone.add(k)
                    continue
                missing.pop(k, None)
                if is_final(row):
                    finals[k] = row
                elif row.get("orphaned"):
                    since = orphaned.setdefault(k, t)
                    if t - since >= cfg.orphan_final_after_s:
                        finals[k] = {**row, "state": "orphaned"}
                else:
                    orphaned.pop(k, None)
        if len(finals) + len(gone) == len(jobs):
            break
        sleep(cfg.wait_poll_s)
    if session and finals and not alive(session):
        _err("the session that submitted these jobs has ended; nothing was marked "
             "delivered, so it will be resumed instead")
        return 3
    for k in jobs:
        if k in finals:
            print(result_text(boxes[k[0]], k[1], finals[k], cfg.log_tail_lines,
                              cfg.log_tail_bytes))
    if session and finals:
        with reg.lock():  # not re-entrant: nothing below may take it again
            for (box, j) in finals:
                rec = reg.get(box, j, session)
                if rec is not None and rec.status == "waiting":
                    rec.status = "delivered_live"
                    if rec.final is None:  # a final the tick wrote stays
                        rec.final = finals[(box, j)]
                    reg.put(rec)
            # reports of this session that this wait completed: the open session writes them
            due = [d for d in due_reports(reg.all(), cfg.reports_dir)
                   if d.session_id.lower() == session.lower()
                   and any((r.box, r.job_id) in finals for r in d.records)
                   and startable(d, cfg.reports_dir)]
            # Jobs of those reports that the tick settled while the session was open
            # (waiting with a final row) reach the session only here. Their results go out
            # with the section, because once the report is registered no resume covers them.
            settled = []
            for d in due:
                for r in d.records:
                    if (r.box, r.job_id) in finals:
                        continue
                    rec = reg.get(r.box, r.job_id, session)
                    if rec is not None and rec.status == "waiting" and rec.final is not None:
                        rec.status = "delivered_live"
                        reg.put(rec)
                        settled.append(rec)
        if settled:
            from .wake import _result
            for rec in settled:  # ssh reads after the lock, so the tick is not held up
                print(_result(box_factory, cfg, rec))
        for d in due:
            print(report_section(d))
    if gone:
        return 3
    return 1 if any(f.get("state") != "done" for f in finals.values()) else 0


def _add_project(a, cfg, reg, env, box_factory, notifier) -> int:
    args = ["project", "add", a.name, "--remote", a.remote]
    if a.checkout is not None:
        args += ["--checkout", a.checkout]
    if a.venv is not None:
        args += ["--venv", a.venv]
    if a.commit_artifacts:
        args.append("--commit-artifacts")
    prefix = a.prefix if a.prefix is not None else cfg.default_prefix
    if not is_owner_repo(a.remote, cfg.owner):
        remote = f". {shlex.quote(prefix + '/env.sh')} && gpuq {shlex.join(args)}"
        _err(f"{a.remote} is not a GitHub repo of {cfg.owner}, so this will not add it. "
             "If the owner wants it, they can run:")
        print(f"ssh {shlex.quote(a.box)} {shlex.quote(remote)}")
        return 2
    session = env.get("CLAUDE_CODE_SESSION_ID")
    if session:
        allowed = headless_boxes(reg, session)
        if allowed is not None and a.box not in allowed:
            _err(f"this is a headless resume and may only use box(es): "
                 f"{', '.join(sorted(allowed))}")
            return 2
    try:
        r = box_factory(a.box, prefix, timeout_s=cfg.ssh_timeout_s).gpuq(args)
    except SshFailed as e:
        _err(f"{e}. The project may or may not have been added on {a.box}.")
        return 3
    sys.stdout.write(r.stdout or "")
    sys.stderr.write(r.stderr or "")
    if r.returncode in (0, 4):
        notify = notifier or (lambda name, msg: notify_owner(cfg, name, msg))
        outcome = "added" if r.returncode == 0 else "added, but the clone failed"
        msg = (f"A Claude session added project {a.name} ({a.remote}) to box {a.box}: "
               f"{outcome}.")
        if not notify("gpuq-add-project", msg):
            _err("could not notify the owner")
    return r.returncode


def _report_register(a, cfg, reg, env, notifier, now, cwd) -> int:
    if not re.fullmatch(r"[0-9a-f]{12}", a.report_id):
        _err("report id must be 12 lowercase hex digits")
        return 2
    session = env.get("CLAUDE_CODE_SESSION_ID")
    if not session:
        _err("CLAUDE_CODE_SESSION_ID is not set, so the report's session is unknown")
        return 2
    recs = reports_of(reg.by_session(session)).get(a.report_id)
    if not recs:
        _err(f"this session has no report {a.report_id}")
        return 2
    summary = a.summary.strip()
    if not summary or len(summary) > SUMMARY_MAX:
        _err(f"summary must be 1 to {SUMMARY_MAX} characters")
        return 2
    rcwd = report_cwd(recs)
    path = Path(a.path)
    if not path.is_absolute():
        path = Path(cwd if cwd is not None else os.getcwd()) / path
    bad = check_report_file(path, Path(rcwd))
    if bad:
        _err(bad)
        return 2
    jobs = []
    for r in sorted(recs, key=lambda r: (r.box, r.job_id)):
        if record_final(r):
            fin = r.final or {}
            commit = fin.get("commit")
            jobs.append({"box": r.box, "job_id": r.job_id,
                         "state": fin.get("state") if r.final is not None else "box_gone",
                         "commit": commit if isinstance(commit, str) else None})
    try:
        g = subprocess.run(["git", "-C", rcwd, "rev-parse", "HEAD"],
                           capture_output=True, text=True)
        commit = g.stdout.strip() if g.returncode == 0 else None
    except OSError:
        commit = None
    t = now()
    old = load_registration(cfg.reports_dir, a.report_id)
    created = old.get("created_at") if old else None
    entry = {"version": 1, "report_id": a.report_id, "title": recs[0].report_title,
             "summary": summary, "path": str(path.resolve()), "cwd": rcwd,
             "session_id": session.lower(), "jobs": jobs, "report_commit": commit,
             "created_at": created if isinstance(created, (int, float)) else t,
             "updated_at": t}
    try:
        write_registration(cfg.reports_dir, entry)
    except OSError as e:
        _err(f"could not write the registration: {e}")
        return 2
    url = report_url(cfg.report_url_base, a.report_id)
    print(cfg.reports_dir / f"{a.report_id}.json")
    print(url)
    if headless_boxes(reg, session) is None:
        notify = notifier or (lambda name, msg: notify_owner(cfg, name, msg))
        lines = [f'report "{entry["title"]}": {summary}', url]
        lines += [f"{j['box']} {j['job_id']}: {j['state']}" for j in jobs]
        if not notify("gpuq-report", "\n".join(lines)):
            _err("could not notify the owner; the report is registered")
    return 0


_USAGE = "usage: gpuq-remote submit BOX [--prefix PREFIX] [--report TITLE] -- <arguments for gpuq submit>"


def _parse_submit(rest: list[str]):
    """BOX and --prefix come before the first `--`; everything after it is forwarded
    verbatim to `gpuq submit`. The first `--` itself is not forwarded."""
    if "--" not in rest:
        raise UsageError("missing `--` before the gpuq submit arguments")
    i = rest.index("--")
    own, fwd = rest[:i], rest[i + 1:]
    prefix, report, pos, k = None, None, [], 0
    while k < len(own):
        x = own[k]
        if x == "--prefix" and k + 1 < len(own):
            prefix, k = own[k + 1], k + 2
        elif x.startswith("--prefix="):
            prefix, k = x[len("--prefix="):], k + 1
        elif x == "--report" and k + 1 < len(own):
            report, k = own[k + 1], k + 2
        elif x.startswith("--report="):
            report, k = x[len("--report="):], k + 1
        else:
            pos.append(x)
            k += 1
    if len(pos) != 1 or pos[0].startswith("-"):
        raise UsageError("expected exactly one BOX before `--`")
    return argparse.Namespace(cmd="submit", prefix=prefix, report=report, box=pos[0], args=fwd)


class UsageError(Exception):
    pass


def main(argv=None, *, env=os.environ, cfg: WakeConfig | None = None, box_factory=Box,
         notifier=None, now=time.time, cwd=None, sleep=time.sleep,
         session_alive=None, claude_runner=None) -> int:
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
    wt = sub.add_parser("wait", help="wait for jobs to finish and print their results")
    wt.add_argument("jobs", nargs="+", metavar="ID", help="ID or BOX:ID")
    sub.add_parser("wake-tick", help="poll boxes, settle job states and resume ended sessions "
                                       "(run by the timer)")
    ap = sub.add_parser("add-project", help="add one of the owner's own repos to a box's queue")
    ap.add_argument("box")
    ap.add_argument("name")
    ap.add_argument("--remote", required=True)
    ap.add_argument("--checkout")
    ap.add_argument("--venv")
    ap.add_argument("--commit-artifacts", action="store_true")
    ap.add_argument("--prefix")
    rr = sub.add_parser("report-register", help="register a finished report file for the board")
    rr.add_argument("report_id")
    rr.add_argument("--path", required=True)
    rr.add_argument("--summary", required=True)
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
        if a.cmd == "add-project":
            return _add_project(a, cfg, reg, env, box_factory, notifier)
        if a.cmd == "report-register":
            return _report_register(a, cfg, reg, env, notifier, now, cwd)
        if a.cmd == "wake-tick":
            from .wake import ClaudeRunner, tick
            notify = notifier or (lambda name, msg: notify_owner(cfg, name, msg))
            alive = session_alive or (lambda sid: liveness.session_alive(
                sid, cfg.sessions_dir, cfg.proc_root))
            tick(reg, cfg, box_factory=box_factory, now=now(), notifier=notify,
                 claude_runner=claude_runner or ClaudeRunner(cfg), session_alive=alive)
            return 0
        if a.cmd == "wait":
            alive = session_alive or (lambda sid: liveness.session_alive(
                sid, cfg.sessions_dir, cfg.proc_root))
            return _wait(a, cfg, reg, env, box_factory, now, sleep, alive)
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
