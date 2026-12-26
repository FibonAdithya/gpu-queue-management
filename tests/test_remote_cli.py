import io
import json
import subprocess
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from gpuqueue.remote.cli import main
from gpuqueue.remote.config import WakeConfig
from gpuqueue.remote.registry import Record, Registry
from gpuqueue.remote.ssh import SshFailed

S1 = "11111111-1111-4111-8111-111111111111"
S2 = "22222222-2222-4222-8222-222222222222"


def cp(rc=0, out="", err=""):
    return subprocess.CompletedProcess([], rc, out, err)


class FakeBox:
    made = []

    def __init__(self, alias, prefix, timeout_s=60, gpuq_result=None, shown=None, tails=None):
        self.alias, self.prefix, self.timeout_s = alias, prefix, timeout_s
        self.gpuq_calls, self.tail_calls = [], []
        FakeBox.made.append(self)

    def gpuq(self, args):
        self.gpuq_calls.append(args)
        return FakeBox.result

    def show(self, job_id):
        return FakeBox.shown

    def tail(self, path, lines):
        self.tail_calls.append((path, lines))
        return cp(0, f"tail of {path}\n")


_orig_gpuq = FakeBox.gpuq


def setup(tmp_path, result=None, shown=None):
    FakeBox.made = []
    FakeBox.result = result if result is not None else cp(0, "j1\n")
    FakeBox.shown = shown
    cfg = WakeConfig(state_dir=tmp_path / "state", sessions_dir=tmp_path / "sessions")
    return cfg, Registry(tmp_path / "state")


def run(argv, cfg, env=None):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = main(argv, env=env if env is not None else {}, cfg=cfg, box_factory=FakeBox)
    return rc, out.getvalue(), err.getvalue()


ENV = {"CLAUDE_CODE_SESSION_ID": S1, "CLAUDE_PID": "4242"}


def test_submit_records_session(tmp_path):
    # catches: recording os.getpid() instead of CLAUDE_PID
    cfg, reg = setup(tmp_path)
    rc, out, err = run(["submit", "--prefix", "/p", "b1", "--", "python", "x.py"], cfg, ENV)
    assert (rc, out) == (0, "j1\n")
    assert FakeBox.made[0].gpuq_calls == [["submit", "python", "x.py"]]
    assert FakeBox.made[0].timeout_s == cfg.ssh_timeout_s
    r = reg.get("b1", "j1", S1)
    assert (r.status, r.claude_pid, r.prefix, r.box) == ("waiting", 4242, "/p", "b1")


def test_submit_records_session_start_cwd_from_session_file(tmp_path):
    # catches: recording the shell's cwd (maybe a subdirectory the session cd'd into) when the
    # session file names the directory the session started in
    cfg, reg = setup(tmp_path)
    sd = tmp_path / "sessions"
    sd.mkdir()
    (sd / "4242.json").write_text(json.dumps(
        {"sessionId": S1.upper(), "pid": 4242, "cwd": "/home/o/repo"}))
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        main(["submit", "b1", "--"], env=ENV, cfg=cfg, box_factory=FakeBox,
             cwd="/home/o/repo/sub")
    assert reg.get("b1", "j1", S1).cwd == "/home/o/repo"


def test_submit_falls_back_to_cwd_without_matching_session_file(tmp_path):
    # catches: trusting a session file of another session, or crashing on a bad file
    sd = tmp_path / "sessions"
    for i, content in enumerate([
            None,                                                  # no file
            json.dumps({"sessionId": S2, "pid": 4242, "cwd": "/other"}),  # another session
            json.dumps({"sessionId": S1, "pid": 4242, "cwd": 7}),        # cwd not a string
            "not json"]):
        cfg, reg = setup(tmp_path / str(i))
        cfg.sessions_dir = sd / str(i)
        if content is not None:
            cfg.sessions_dir.mkdir(parents=True)
            (cfg.sessions_dir / "4242.json").write_text(content)
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = main(["submit", "b1", "--"], env=ENV, cfg=cfg, box_factory=FakeBox,
                      cwd="/shell/cwd")
        assert rc == 0 and reg.get("b1", "j1", S1).cwd == "/shell/cwd", content


def test_submit_claude_pid_zero_and_bad(tmp_path):
    # catches: truthiness on CLAUDE_PID; crashing on a non-integer
    cfg, reg = setup(tmp_path)
    run(["submit", "b1", "--"], cfg, {**ENV, "CLAUDE_PID": "0"})
    assert reg.get("b1", "j1", S1).claude_pid == 0
    cfg, reg = setup(tmp_path / "x")
    run(["submit", "b1", "--"], cfg, {**ENV, "CLAUDE_PID": "abc"})
    assert reg.get("b1", "j1", S1).claude_pid is None


def test_submit_unparseable_id_not_recorded(tmp_path):
    # catches: recording garbage as a job id
    cfg, reg = setup(tmp_path, cp(0, "oops: x y\n"))
    rc, out, err = run(["submit", "b1", "--"], cfg, ENV)
    assert rc == 0 and out == "oops: x y\n"
    assert "could not read a job id" in err and "woken" in err
    assert reg.all() == []


def test_submit_id_is_last_nonempty_line(tmp_path):
    # catches: taking the first line as the id
    cfg, reg = setup(tmp_path, cp(0, "note\nj9\n\n"))
    run(["submit", "b1", "--"], cfg, ENV)
    assert reg.get("b1", "j9", S1) is not None


def test_submit_without_session_records_nothing_and_warns(tmp_path):
    # catches: recording a record with no session
    cfg, reg = setup(tmp_path)
    rc, out, err = run(["submit", "b1", "--"], cfg, {})
    assert (rc, out) == (0, "j1\n")
    assert "no session" in err and "woken" in err
    assert reg.all() == []


def test_submit_failure_passes_through(tmp_path):
    # catches: recording a job that was never queued
    cfg, reg = setup(tmp_path, cp(2, "", "gpuq: bad spec\n"))
    rc, out, err = run(["submit", "b1", "--"], cfg, ENV)
    assert rc == 2 and "gpuq: bad spec" in err
    assert reg.all() == []


def test_submit_default_prefix_is_workspace(tmp_path):
    # catches: a different default prefix
    cfg, reg = setup(tmp_path)
    run(["submit", "b1", "--"], cfg, ENV)
    assert FakeBox.made[0].prefix == "/workspace"
    assert reg.get("b1", "j1", S1).prefix == "/workspace"


def test_submit_refuses_wait(tmp_path):
    # catches: forwarding --wait, whose extra output breaks id parsing
    for a in (["--wait"], ["--wait=5"]):
        cfg, reg = setup(tmp_path)
        rc, out, err = run(["submit", "b1", "--", *a], cfg, ENV)
        assert rc == 2 and "gpuq-remote wait" in err
        assert FakeBox.made == []


def _resuming(reg, box="a"):
    reg.put(Record(job_id="old", box=box, prefix="/workspace", session_id=S1,
                   claude_pid=None, cwd="/", submitted_at=0.0, status="resuming"))


def test_headless_resume_refused_other_box(tmp_path):
    # catches: restriction never applied or applied to interactive sessions
    cfg, reg = setup(tmp_path)
    _resuming(reg, "a")
    rc, out, err = run(["submit", "b", "--"], cfg, ENV)
    assert rc == 2 and err.strip().endswith("may only use box(es): a") and FakeBox.made == []
    rc, out, err = run(["submit", "a", "--"], cfg, ENV)
    assert rc == 0 and reg.get("a", "j1", S1) is not None


def test_interactive_session_may_use_any_box(tmp_path):
    # catches: restricting sessions that are not headless resumes
    cfg, reg = setup(tmp_path)
    reg.put(Record(job_id="old", box="a", prefix="/w", session_id=S1, claude_pid=None,
                   cwd="/", submitted_at=0.0, status="waiting"))
    rc, _, _ = run(["submit", "c", "--"], cfg, ENV)
    assert rc == 0


def test_show_prints_box_json(tmp_path):
    # catches: printing the wrong thing
    cfg, reg = setup(tmp_path, shown={"state": "done", "stdout_log": "/o"})
    rc, out, _ = run(["show", "b1:j1"], cfg, ENV)
    assert rc == 0 and json.loads(out)["state"] == "done"
    assert FakeBox.made[0].alias == "b1"


def test_show_resolves_session_record_prefix(tmp_path):
    # catches: ignoring the recorded prefix
    cfg, reg = setup(tmp_path, shown={"state": "done"})
    reg.put(Record(job_id="j1", box="b1", prefix="/rec", session_id=S1, claude_pid=1,
                   cwd="/", submitted_at=0.0))
    assert run(["show", "j1"], cfg, ENV)[0] == 0
    assert FakeBox.made[0].prefix == "/rec"


def test_show_ambiguous_across_boxes_exits_2(tmp_path):
    # catches: silently picking one of two boxes
    cfg, reg = setup(tmp_path, shown={"state": "done"})
    for b in ("b1", "b2"):
        reg.put(Record(job_id="j1", box=b, prefix="/w", session_id=S2, claude_pid=1,
                       cwd="/", submitted_at=0.0))
    rc, _, err = run(["show", "j1"], cfg, ENV)
    assert rc == 2 and "BOX:ID" in err


def test_log_tails_stdout_by_default_and_stderr_with_flag(tmp_path):
    # catches: reading the wrong log; ignoring --lines
    cfg, _ = setup(tmp_path, shown={"state": "done", "stdout_log": "/o", "stderr_log": "/e"})
    rc, out, _ = run(["log", "b1:j1"], cfg, ENV)
    assert rc == 0 and out == "tail of /o\n"
    assert FakeBox.made[0].tail_calls == [("/o", 50)]
    run(["log", "b1:j1", "--stderr", "--lines", "5"], cfg, ENV)
    assert FakeBox.made[1].tail_calls == [("/e", 5)]


def test_show_unknown_job_exits_2(tmp_path):
    # catches: exit 0 with empty output
    cfg, _ = setup(tmp_path)
    rc, out, err = run(["show", "nope"], cfg, ENV)
    assert rc == 2 and out == "" and "nope" in err
    assert FakeBox.made == []


def test_show_job_missing_on_box_exits_2(tmp_path):
    # catches: exit 0 when the box says no such job
    cfg, _ = setup(tmp_path, shown=None)
    rc, out, err = run(["show", "b1:j1"], cfg, ENV)
    assert rc == 2 and "no such job" in err


FWD = ["--project", "x", "--", "python", "-c", "print(1)"]


def test_submit_prefix_after_box_and_separator_not_forwarded(tmp_path):
    # catches: forwarding the first `--`; ignoring --prefix after BOX
    cfg, reg = setup(tmp_path)
    rc, _, _ = run(["submit", "boxA", "--prefix", "/p1", "--", *FWD], cfg, ENV)
    assert rc == 0
    assert FakeBox.made[0].gpuq_calls == [["submit", *FWD]]
    assert FakeBox.made[0].prefix == "/p1"
    assert reg.get("boxA", "j1", S1).prefix == "/p1"


def test_submit_prefix_before_box_and_equals_form(tmp_path):
    # catches: forwarding the first `--`; ignoring --prefix before BOX or --prefix=P
    for pre in (["--prefix", "/p2", "boxB"], ["boxB", "--prefix=/p2"]):
        cfg, reg = setup(tmp_path)
        rc, _, _ = run(["submit", *pre, "--", *FWD], cfg, ENV)
        assert rc == 0
        assert FakeBox.made[0].gpuq_calls == [["submit", *FWD]]
        assert reg.get("boxB", "j1", S1).prefix == "/p2"


def test_submit_prefix_after_separator_is_forwarded_not_parsed(tmp_path):
    # catches: parsing --prefix inside the gpuq submit arguments
    cfg, reg = setup(tmp_path)
    run(["submit", "boxA", "--", "--prefix", "/zzz"], cfg, ENV)
    assert FakeBox.made[0].gpuq_calls == [["submit", "--prefix", "/zzz"]]
    assert FakeBox.made[0].prefix == "/workspace"


def test_submit_missing_separator_exits_2_and_runs_nothing(tmp_path):
    # catches: running gpuq without the required `--`
    cfg, reg = setup(tmp_path)
    rc, out, err = run(["submit", "boxA", "--prefix", "/p"], cfg, ENV)
    assert rc == 2 and "usage: gpuq-remote submit" in err
    assert FakeBox.made == [] and reg.all() == []


def test_submit_wait_after_inner_separator_is_forwarded(tmp_path):
    # catches: scanning the job's own command for --wait
    cfg, _ = setup(tmp_path)
    rc, _, _ = run(["submit", "b1", "--", "--project", "x", "--", "python", "t.py", "--wait"],
                   cfg, ENV)
    assert rc == 0
    assert FakeBox.made[0].gpuq_calls == [
        ["submit", "--project", "x", "--", "python", "t.py", "--wait"]]
    rc, _, err = run(["submit", "b1", "--", "--wait", "--", "python", "t.py"], cfg, ENV)
    assert rc == 2 and "gpuq-remote wait" in err


def test_submit_registry_oserror_warns_and_returns_0(tmp_path):
    # catches: a traceback and exit 1 for a job that is already queued
    (tmp_path / "f").write_text("")
    cfg = WakeConfig(state_dir=tmp_path / "f" / "state", sessions_dir=tmp_path / "sessions")
    FakeBox.made = []
    FakeBox.result, FakeBox.shown = cp(0, "j1\n"), None
    rc, out, err = run(["submit", "b1", "--"], cfg, ENV)
    assert rc == 0 and out == "j1\n"
    assert "queued but not recorded" in err and "no session will be woken" in err


def test_submit_registry_valueerror_warns_and_returns_0(tmp_path):
    # catches: a traceback for an unrecordable session id
    cfg, reg = setup(tmp_path)
    rc, out, err = run(["submit", "b1", "--"], cfg, {"CLAUDE_CODE_SESSION_ID": "nope"})
    assert rc == 0 and out == "j1\n"
    assert "queued but not recorded" in err and reg.all() == []


def test_submit_ssh_failure_says_job_may_be_queued(tmp_path):
    # catches: a generic ssh error that hides that the job may exist
    cfg, reg = setup(tmp_path)

    def boom(self, args):
        raise SshFailed("ssh to b1 timed out after 60s")
    FakeBox.gpuq = boom
    try:
        rc, out, err = run(["submit", "b1", "--"], cfg, ENV)
    finally:
        FakeBox.gpuq = _orig_gpuq
    assert rc == 3 and "may have been queued" in err
    assert "gpuq-remote show" in err and "no session will be woken" in err
    assert reg.all() == []


# ---- wait ------------------------------------------------------------------

class WaitBox:
    """list_jobs steps through rounds; an Exception in a round is raised."""
    rounds = []
    calls = 0

    def __init__(self, alias, prefix, timeout_s=60):
        pass

    def list_jobs(self):
        r = WaitBox.rounds[min(WaitBox.calls, len(WaitBox.rounds) - 1)]
        WaitBox.calls += 1
        if isinstance(r, Exception):
            raise r
        return r

    def show(self, job_id):
        return {"id": job_id, "stdout_log": "/o", "stderr_log": "/e"}

    def tail(self, path, lines):
        return cp(0, f"tail of {path}\n")


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def row(i, state="running", **kw):
    return {"id": i, "state": state, "orphaned": False, "exit_code": None, "error": None, **kw}


def wait_setup(tmp_path, rounds, ids=("j1",), alive=True):
    WaitBox.rounds, WaitBox.calls = rounds, 0
    cfg = WakeConfig(state_dir=tmp_path / "state", sessions_dir=tmp_path / "sessions")
    reg = Registry(tmp_path / "state")
    for i in ids:
        reg.put(Record(job_id=i, box="b1", prefix="/p", session_id=S1, claude_pid=1,
                       cwd="/", submitted_at=1.0))
    return cfg, reg, Clock(), [alive]


def run_wait(cfg, clock, alive, ids=("j1",), env=ENV, on_sleep=None):
    out, err = io.StringIO(), io.StringIO()

    def sleep(s):
        clock.sleep(s)
        if on_sleep:
            on_sleep()

    with redirect_stdout(out), redirect_stderr(err):
        rc = main(["wait", *ids], env=env, cfg=cfg, box_factory=WaitBox, now=clock,
                  sleep=sleep, session_alive=lambda sid: alive[0])
    return rc, out.getvalue(), err.getvalue()


def test_wait_returns_when_all_final_and_prints_results(tmp_path):
    # catches: returning after the first job finishes
    cfg, reg, clock, alive = wait_setup(tmp_path, [
        [row("j1"), row("j2")],
        [row("j1", "done", exit_code=0), row("j2", "failed", exit_code=3)],
    ], ids=("j1", "j2"))
    rc, out, err = run_wait(cfg, clock, alive, ids=("j1", "j2"))
    assert rc == 1
    assert "job j1" in out and "job j2" in out and "exit_code: 3" in out
    assert "tail of /o" in out and "tail of /e" in out
    assert "stdout_log: /o" in out and "stderr_log: /e" in out
    assert [reg.get("b1", i, S1).status for i in ("j1", "j2")] == ["delivered_live"] * 2


def test_ssh_drop_is_retried_not_a_result(tmp_path):
    # catches: exiting on the first SshFailed
    cfg, reg, clock, alive = wait_setup(tmp_path, [
        SshFailed("x"), SshFailed("x"), [row("j1", "done", exit_code=0)]])
    rc, out, err = run_wait(cfg, clock, alive)
    assert rc == 0 and "job j1" in out and "retrying" in err


def test_gives_up_after_box_gone_window(tmp_path):
    # catches: wait marking box_gone itself (the tick owns that state)
    cfg, reg, clock, alive = wait_setup(tmp_path, [SshFailed("x")])
    rc, out, err = run_wait(cfg, clock, alive)
    assert rc == 3 and clock.t - 1000.0 == cfg.box_gone_after_s  # first poll at or after
    assert reg.get("b1", "j1", S1).status == "waiting"


def test_missing_job_gives_up_only_after_two_polls(tmp_path):
    # catches: a single absence treated as gone
    cfg, reg, clock, alive = wait_setup(tmp_path, [
        [], [row("j1")], [], [], [], []])  # t, +30, +60, +90, +120(...)
    seen = []
    rc, out, err = run_wait(cfg, clock, alive, on_sleep=lambda: seen.append(clock.t - 1000.0))
    # polls at 0..180 step 30: missing since 60, gone at 180 (120 s later)
    assert rc == 3 and WaitBox.calls == 7 and seen[-1] == 180.0


def test_marking_keeps_final_written_by_tick(tmp_path):
    # catches: writing a stale copy instead of re-reading under the lock
    cfg, reg, clock, alive = wait_setup(tmp_path, [[row("j1", "done", exit_code=0)]])
    real = alive

    def tick_writes_final(sid):
        r = reg.get("b1", "j1", S1)
        r.final = {"state": "done", "from": "tick"}
        reg.put(r)
        return True

    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = main(["wait", "j1"], env=ENV, cfg=cfg, box_factory=WaitBox, now=clock,
                  sleep=clock.sleep, session_alive=tick_writes_final)
    r = reg.get("b1", "j1", S1)
    assert rc == 0 and r.status == "delivered_live" and r.final == {"state": "done", "from": "tick"}


def test_orphaned_counts_final_after_window(tmp_path):
    # catches: waiting forever on an orphan, or counting it final at once
    cfg, reg, clock, alive = wait_setup(tmp_path, [[row("j1", orphaned=True)]])
    rc, out, err = run_wait(cfg, clock, alive)
    assert rc == 1 and "state: orphaned" in out
    assert clock.t - 1000.0 == cfg.orphan_final_after_s  # 60 polls of 30 s, not fewer


def test_wait_delivered_live_stores_final(tmp_path):
    # catches: delivering live without keeping the final row (report job would look unfinished)
    cfg, reg, clock, alive = wait_setup(tmp_path, [[row("j1", "done", exit_code=0)]])
    rc, out, err = run_wait(cfg, clock, alive)
    rec = reg.get("b1", "j1", S1)
    assert rc == 0 and rec.status == "delivered_live"
    assert rec.final["state"] == "done" and rec.final["exit_code"] == 0


def test_wait_orphaned_final_stored_as_orphaned(tmp_path):
    # catches: storing the raw orphaned row, whose state is still "running"
    cfg, reg, clock, alive = wait_setup(tmp_path, [[row("j1", orphaned=True)]])
    rc, out, err = run_wait(cfg, clock, alive)
    rec = reg.get("b1", "j1", S1)
    assert rec.status == "delivered_live" and rec.final["state"] == "orphaned"


def test_session_gone_exits_without_marking(tmp_path):
    # catches: marking delivered_live without the liveness check
    cfg, reg, clock, alive = wait_setup(tmp_path, [[row("j1", "done", exit_code=0)]],
                                        alive=False)
    rc, out, err = run_wait(cfg, clock, alive)
    assert rc == 3 and out == ""
    assert reg.get("b1", "j1", S1).status == "waiting"


def test_wait_without_session_prints_and_marks_nothing(tmp_path):
    # catches: marking, or calling the liveness check, with no session id (R4)
    cfg, reg, clock, alive = wait_setup(tmp_path, [[row("j1", "done", exit_code=0)]],
                                        alive=False)
    rc, out, err = run_wait(cfg, clock, alive, env={})
    assert rc == 0 and "job j1" in out
    assert reg.get("b1", "j1", S1).status == "waiting"


def test_wait_unknown_id_exits_2(tmp_path):
    # catches: waiting on an id with no registry record
    cfg, reg, clock, alive = wait_setup(tmp_path, [[]])
    rc, out, err = run_wait(cfg, clock, alive, ids=("nope",))
    assert rc == 2 and WaitBox.calls == 0


def test_unreachable_streak_resets_on_success(tmp_path):
    # catches: not resetting the streak (deleting unreachable.pop), or measuring from the
    # first-ever failure
    cfg, reg, clock, alive = wait_setup(tmp_path, [
        SshFailed("x"), SshFailed("x"), SshFailed("x"), SshFailed("x"),  # t=0..90
        [row("j1")],                                                      # t=120 succeeds
        SshFailed("x")])                                                  # from t=150 on
    rc, out, err = run_wait(cfg, clock, alive)
    assert rc == 3 and clock.t - 1000.0 == 150 + cfg.box_gone_after_s


def test_orphan_window_resets_when_job_stops_being_orphaned(tmp_path):
    # catches: not resetting the orphan window (deleting orphaned.pop)
    cfg, reg, clock, alive = wait_setup(tmp_path, [
        *[[row("j1", orphaned=True)]] * 40,  # t=0..1170
        [row("j1")],                         # t=1200 healthy again
        [row("j1", orphaned=True)]])         # from t=1230 on
    rc, out, err = run_wait(cfg, clock, alive)
    assert rc == 1 and clock.t - 1000.0 == 1230 + cfg.orphan_final_after_s


def test_marking_leaves_status_the_tick_set(tmp_path):
    # catches: overwriting any status with delivered_live instead of only `waiting`
    cfg, reg, clock, alive = wait_setup(tmp_path, [[row("j1", "done", exit_code=0)]])

    def tick_marks_box_gone(sid):
        r = reg.get("b1", "j1", S1)
        r.status = "box_gone"
        reg.put(r)
        return True

    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        main(["wait", "j1"], env=ENV, cfg=cfg, box_factory=WaitBox, now=clock,
             sleep=clock.sleep, session_alive=tick_marks_box_gone)
    assert reg.get("b1", "j1", S1).status == "box_gone"


import shlex

OWN = "git@github.com:FibonAdithya/r.git"


def run_n(argv, cfg, env=None, notifier=None):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = main(argv, env=env if env is not None else {}, cfg=cfg, box_factory=FakeBox,
                  notifier=notifier)
    return rc, out.getvalue(), err.getvalue()


def test_add_project_other_owner_refused_with_command(tmp_path):
    # catches: running the box command for a non-owner repo; an unquoted printed command
    cfg, reg = setup(tmp_path)
    calls = []
    url = "https://github.com/evil/r; rm -rf x"
    rc, out, err = run_n(["add-project", "b1", "NAME", "--remote", url, "--prefix", "/p q"],
                         cfg, notifier=lambda n, m: calls.append((n, m)) or True)
    assert rc == 2 and FakeBox.made == [] and calls == []
    line = [ln for ln in out.splitlines() if ln.startswith("ssh ")][0]
    words = shlex.split(line)
    assert words[:2] == ["ssh", "b1"] and len(words) == 3
    assert words[2] == ". '/p q/env.sh' && gpuq project add NAME --remote " + shlex.quote(url)
    rc, out, _ = run_n(["add-project", "b1", "NAME", "--remote", "https://evil.com/x/r"], cfg)
    assert "gpuq project add NAME --remote https://evil.com/x/r" in out


def test_add_project_runs_box_command_and_notifies(tmp_path):
    # catches: notifying on a refused add (exit 2); not notifying on exit 4
    for code, notified in ((0, 1), (4, 1), (2, 0)):
        cfg, reg = setup(tmp_path / str(code), result=cp(code, "added NAME; checkout /c\n", "e"))
        calls = []
        rc, out, err = run_n(["add-project", "b1", "NAME", "--remote", OWN, "--checkout", "/c",
                              "--venv", "/v", "--commit-artifacts"], cfg,
                             notifier=lambda n, m: calls.append((n, m)) or True)
        assert rc == code and len(calls) == notified
        assert FakeBox.made[0].gpuq_calls == [["project", "add", "NAME", "--remote", OWN,
                                               "--checkout", "/c", "--venv", "/v",
                                               "--commit-artifacts"]]
        if notified:
            assert calls[0][0] == "gpuq-add-project"
            assert OWN in calls[0][1] and "b1" in calls[0][1]


def test_add_project_notify_failure_is_warning_only(tmp_path):
    # catches: a failed notification changing the exit code
    cfg, reg = setup(tmp_path, result=cp(0, "added\n"))
    rc, out, err = run_n(["add-project", "b1", "N", "--remote", OWN], cfg,
                         notifier=lambda n, m: False)
    assert rc == 0 and "notif" in err


def test_add_project_ssh_failure_exits_3_without_notify(tmp_path):
    # catches: notifying or exiting 0 when ssh failed
    cfg, reg = setup(tmp_path)

    def boom(self, args):
        raise SshFailed("down")
    calls = []
    orig = FakeBox.gpuq
    FakeBox.gpuq = boom
    try:
        rc, out, err = run_n(["add-project", "b1", "N", "--remote", OWN], cfg,
                             notifier=lambda n, m: calls.append(1) or True)
    finally:
        FakeBox.gpuq = orig
    assert rc == 3 and calls == [] and "down" in err


def test_add_project_headless_box_restriction(tmp_path):
    # catches: the restriction applied only to submit
    cfg, reg = setup(tmp_path, result=cp(0, "added\n"))
    _resuming(reg, "a")
    rc, out, err = run_n(["add-project", "b", "N", "--remote", OWN], cfg, ENV,
                         notifier=lambda n, m: True)
    assert rc == 2 and FakeBox.made == [] and "may only use box(es): a" in err
    rc, _, _ = run_n(["add-project", "a", "N", "--remote", OWN], cfg, ENV,
                     notifier=lambda n, m: True)
    assert rc == 0


def test_add_project_default_notifier_passes_name_when_and_message(tmp_path):
    # catches: swapped notify_owner arguments in the default notifier
    import sys
    out_file = tmp_path / "n.txt"
    code = ("import sys; open(sys.argv[1],'w').write("
            "'|'.join([sys.stdin.read(), sys.argv[2], sys.argv[3]]))")
    cfg, reg = setup(tmp_path, result=cp(0, "added\n"))
    cfg.notify_cmd = [sys.executable, "-c", code, str(out_file)]
    rc, _, err = run_n(["add-project", "b1", "N", "--remote", OWN], cfg)
    assert rc == 0, err
    msg, when, name = out_file.read_text().split("|")[-3:]
    assert (when, name) == (cfg.notify_when, "gpuq-add-project")
    assert OWN in msg and "b1" in msg


def test_submit_returning_recorded_id_leaves_record_unchanged(tmp_path):
    # catches: unconditional reg.put on a --dedupe-key resubmit, which resets a resuming
    # record to waiting and drops its resume handle and final result
    cfg, reg = setup(tmp_path, result=cp(0, "j1\n"))
    before = Record(job_id="j1", box="a", prefix="/p", session_id=S1, claude_pid=7,
                    cwd="/start", submitted_at=5.0, status="resuming",
                    final={"state": "done", "exit_code": 0},
                    resume={"pid": 99, "started_at": 10.0}, resumed_at=10.0)
    reg.put(before)
    rc, out, err = run(["submit", "a", "--", "--dedupe-key", "k", "--", "python", "x.py"],
                       cfg, ENV)
    assert (rc, out) == (0, "j1\n")
    assert "already recorded" in err
    assert reg.get("a", "j1", S1) == before


def test_submit_returning_id_with_bad_record_type_still_reports_recorded(tmp_path):
    # catches: reg.get's _check_types raising TypeError on a corrupt existing record,
    # which _submit's except (ValueError, OSError) does not catch, so a --dedupe-key
    # resubmit crashes instead of printing "already recorded" and returning 0
    cfg, reg = setup(tmp_path, result=cp(0, "j1\n"))
    before = Record(job_id="j1", box="a", prefix="/p", session_id=S1, claude_pid=7,
                    cwd="/start", submitted_at=5.0, status="resuming", final="oops")
    reg.put(before)
    rc, out, err = run(["submit", "a", "--", "--dedupe-key", "k", "--", "python", "x.py"],
                       cfg, ENV)
    assert (rc, out) == (0, "j1\n")
    assert "already recorded" in err


TITLE = "lr sweep, \"v2\" — naïve $X"


def test_submit_report_flag_recorded_and_not_forwarded(tmp_path):
    # catches: forwarding --report to gpuq; not storing the title (either flag form)
    for rep in (["--report", TITLE], [f"--report={TITLE}"]):
        cfg, reg = setup(tmp_path)
        rc, _, _ = run(["submit", *rep, "boxA", "--", *FWD], cfg, ENV)
        assert rc == 0
        assert FakeBox.made[-1].gpuq_calls == [["submit", *FWD]]
        assert reg.get("boxA", "j1", S1).report_title == TITLE


def test_submit_report_after_separator_is_forwarded_not_parsed(tmp_path):
    # catches: parsing --report inside the gpuq submit arguments
    cfg, reg = setup(tmp_path)
    run(["submit", "boxA", "--", "--report", "x"], cfg, ENV)
    assert FakeBox.made[0].gpuq_calls == [["submit", "--report", "x"]]
    assert reg.get("boxA", "j1", S1).report_title is None


def test_submit_report_without_session_refused_before_submit(tmp_path):
    # catches: submitting and then failing to record the title
    cfg, reg = setup(tmp_path)
    rc, _, err = run(["submit", "--report", "t", "boxA", "--", *FWD], cfg, {})
    assert rc == 2 and "CLAUDE_CODE_SESSION_ID" in err
    assert FakeBox.made == []


def test_submit_report_bad_title_refused_before_submit(tmp_path):
    # catches: skipping check_title, or checking it after box_factory
    for bad in ("x\ny", "", "a" * 81):
        cfg, reg = setup(tmp_path)
        rc, _, err = run(["submit", "--report", bad, "boxA", "--", *FWD], cfg, ENV)
        assert rc == 2 and err.startswith("gpuq-remote:")
        assert FakeBox.made == []


def test_submit_without_report_leaves_title_none(tmp_path):
    cfg, reg = setup(tmp_path)
    run(["submit", "boxA", "--", *FWD], cfg, ENV)
    assert reg.get("boxA", "j1", S1).report_title is None


def test_old_record_without_report_title_loads(tmp_path):
    cfg, reg = setup(tmp_path)
    run(["submit", "boxA", "--", *FWD], cfg, ENV)
    p = reg._path("boxA", "j1", S1)
    d = json.loads(p.read_text())
    del d["report_title"]
    p.write_text(json.dumps(d))
    assert reg.get("boxA", "j1", S1).report_title is None


# --- report-register -----------------------------------------------------------------------

import os
import pytest
from gpuqueue.remote.reports import report_id, load_registration, due_reports

RTITLE = "lr sweep"
RID = report_id(S1, RTITLE)


def rrec(job, box="b1", sid=S1, status="delivered_live", final=None, cwd=None, title=RTITLE):
    return Record(job_id=job, box=box, prefix="/p", session_id=sid, claude_pid=1, cwd=cwd,
                  submitted_at=1.0, status=status, final=final, report_title=title)


def rsetup(tmp_path, recs=None, html="<html>ok</html>"):
    cfg, reg = setup(tmp_path)
    cwd = tmp_path / "work"
    (cwd / "reports").mkdir(parents=True)
    f = cwd / "reports" / "x.html"
    f.write_text(html)
    for r in recs if recs is not None else [rrec("j1", final={"state": "done", "commit": "abc"})]:
        r.cwd = str(cwd)
        reg.put(r)
    return cfg, reg, cwd, f


def rrun(argv, cfg, env=ENV, notifier=None, cwd=None, t=1000.0):
    out, err, calls = io.StringIO(), io.StringIO(), []

    def n(name, msg):
        calls.append((name, msg))
        return True
    with redirect_stdout(out), redirect_stderr(err):
        rc = main(argv, env=env, cfg=cfg, box_factory=FakeBox, notifier=notifier or n,
                  now=lambda: t, cwd=cwd)
    return rc, out.getvalue(), err.getvalue(), calls


def reg_args(f, summary="it worked", rid=RID):
    return ["report-register", rid, "--path", str(f), "--summary", summary]


def reg_file(cfg, rid=RID):
    return cfg.reports_dir / f"{rid}.json"


def test_register_unknown_report_id(tmp_path):
    cfg, reg, cwd, f = rsetup(tmp_path)
    rc, _, err, calls = rrun(reg_args(f, rid="0" * 12), cfg)
    assert rc == 2 and "report" in err and not reg_file(cfg, "0" * 12).exists() and not calls


@pytest.mark.parametrize("rid", ["../x", "A" * 12, "abc", "0" * 13, "/etc/passwd", ""])
def test_register_bad_id_shape_refused_before_any_io(tmp_path, rid):
    # catches: an id with path parts reaching reports_dir / f"{rid}.json"
    cfg, reg, cwd, f = rsetup(tmp_path)
    rc, _, err, _ = rrun(reg_args(f, rid=rid), cfg)
    assert rc == 2 and "report id" in err
    assert not cfg.reports_dir.exists() or not list(cfg.reports_dir.rglob("*"))
    assert not (tmp_path / "x.json").exists()


def test_register_without_session_env(tmp_path):
    cfg, reg, cwd, f = rsetup(tmp_path)
    rc, _, err, _ = rrun(reg_args(f), cfg, env={})
    assert rc == 2 and not reg_file(cfg).exists()


def test_register_other_sessions_report(tmp_path):
    # catches: looking the id up among all sessions' records
    cfg, reg, cwd, f = rsetup(tmp_path)
    rc, _, err, _ = rrun(reg_args(f), cfg, env={"CLAUDE_CODE_SESSION_ID": S2})
    assert rc == 2 and not reg_file(cfg).exists()


def test_register_file_outside_cwd(tmp_path):
    cfg, reg, cwd, f = rsetup(tmp_path)
    g = tmp_path / "elsewhere.html"
    g.write_text("<html>")
    rc, _, err, _ = rrun(reg_args(g), cfg)
    assert rc == 2 and "outside" in err and not reg_file(cfg).exists()


def test_register_symlink_escaping_cwd(tmp_path):
    cfg, reg, cwd, f = rsetup(tmp_path)
    g = tmp_path / "elsewhere.html"
    g.write_text("<html>")
    (cwd / "reports" / "l.html").symlink_to(g)
    rc, _, err, _ = rrun(reg_args(cwd / "reports" / "l.html"), cfg)
    assert rc == 2 and not reg_file(cfg).exists()


@pytest.mark.parametrize("html", [
    "", "plain", "<html><script>x</script>", '<html><img src="http://x">',
    '<html><link href="//x" rel=stylesheet>', "<html><style>@import 'http://x';</style>"])
def test_register_bad_file_refused(tmp_path, html):
    cfg, reg, cwd, f = rsetup(tmp_path, html=html)
    rc, _, err, calls = rrun(reg_args(f), cfg)
    assert rc == 2 and err.startswith("gpuq-remote: ") and not reg_file(cfg).exists()
    assert not calls


def test_register_over_20_mib(tmp_path):
    cfg, reg, cwd, f = rsetup(tmp_path)
    with open(f, "r+b") as fh:
        fh.truncate(20 * 1024 * 1024 + 1)
    rc, _, err, _ = rrun(reg_args(f), cfg)
    assert rc == 2 and not reg_file(cfg).exists()


def test_register_exactly_20_mib_allowed(tmp_path):
    cfg, reg, cwd, f = rsetup(tmp_path, html="<html>" + " " * (20 * 1024 * 1024 - 6))
    assert f.stat().st_size == 20 * 1024 * 1024
    rc, *_ = rrun(reg_args(f), cfg)
    assert rc == 0 and reg_file(cfg).exists()


def test_register_not_utf8(tmp_path):
    cfg, reg, cwd, f = rsetup(tmp_path)
    f.write_bytes(b"<html>\xff")
    rc, *_ = rrun(reg_args(f), cfg)
    assert rc == 2 and not reg_file(cfg).exists()


@pytest.mark.parametrize("summary", ["", "   ", "x" * 301])
def test_register_summary_empty_or_301_chars(tmp_path, summary):
    cfg, reg, cwd, f = rsetup(tmp_path)
    rc, _, err, _ = rrun(reg_args(f, summary=summary), cfg)
    assert rc == 2 and "summary" in err and not reg_file(cfg).exists()


def test_register_summary_300_chars_ok(tmp_path):
    # catches: off-by-one on the summary bound
    cfg, reg, cwd, f = rsetup(tmp_path)
    rc, *_ = rrun(reg_args(f, summary="x" * 300), cfg)
    assert rc == 0


def test_register_data_uri_img_allowed(tmp_path):
    cfg, reg, cwd, f = rsetup(tmp_path, html='<html><img src="data:image/png;base64,AAAA">')
    rc, *_ = rrun(reg_args(f), cfg)
    assert rc == 0


def test_register_relative_path(tmp_path):
    # catches: resolving a relative --path against the record cwd or the real process cwd
    cfg, reg, cwd, f = rsetup(tmp_path)
    rc, *_ = rrun(["report-register", RID, "--path", "x.html", "--summary", "s"], cfg,
                  cwd=str(cwd / "reports"))
    assert rc == 0
    assert load_registration(cfg.reports_dir, RID)["path"] == str(f)


def _git_repo(d):
    g = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(d)]
    subprocess.run(g + ["init", "-q"], check=True)
    subprocess.run(g + ["commit", "-q", "--allow-empty", "-m", "m"], check=True)
    return subprocess.run(g + ["rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


def test_register_writes_file(tmp_path):
    # catches: wrong keys; non-final job included; unsorted jobs; commit not str -> None;
    # report_commit from the wrong dir; box_gone state
    recs = [rrec("j2", box="b2", final={"state": "failed", "commit": 7}),
            rrec("j1", box="b2", final={"state": "done", "commit": "abc"}),
            rrec("j9", box="b1", status="box_gone"),
            rrec("j5", box="b1", status="waiting")]
    cfg, reg, cwd, f = rsetup(tmp_path, recs)
    head = _git_repo(cwd)
    rc, out, err, _ = rrun(reg_args(f, summary="sum"), cfg, t=1234.5)
    assert rc == 0, err
    d = json.loads(reg_file(cfg).read_text())
    assert d == {
        "version": 1, "report_id": RID, "title": RTITLE, "summary": "sum", "path": str(f),
        "cwd": str(cwd), "session_id": S1,
        "jobs": [{"box": "b1", "job_id": "j9", "state": "box_gone", "commit": None},
                 {"box": "b2", "job_id": "j1", "state": "done", "commit": "abc"},
                 {"box": "b2", "job_id": "j2", "state": "failed", "commit": None}],
        "report_commit": head, "created_at": 1234.5, "updated_at": 1234.5}
    assert str(reg_file(cfg)) in out and cfg.report_url_base + RID in out
    assert not list(cfg.reports_dir.glob(".*"))


def test_register_commit_none_in_plain_dir(tmp_path):
    cfg, reg, cwd, f = rsetup(tmp_path)
    rc, *_ = rrun(reg_args(f), cfg)
    assert rc == 0 and load_registration(cfg.reports_dir, RID)["report_commit"] is None


def test_register_again_keeps_created_at(tmp_path):
    cfg, reg, cwd, f = rsetup(tmp_path)
    rrun(reg_args(f, summary="one"), cfg, t=10.0)
    rc, *_ = rrun(reg_args(f, summary="two"), cfg, t=20.0)
    d = load_registration(cfg.reports_dir, RID)
    assert rc == 0 and (d["summary"], d["created_at"], d["updated_at"]) == ("two", 10.0, 20.0)


def test_register_early_then_last_job_due_again(tmp_path):
    # catches: listing a running job in jobs (the report would never be due again)
    recs = [rrec("a", final={"state": "done"}), rrec("b", status="waiting")]
    cfg, reg, cwd, f = rsetup(tmp_path, recs)
    rc, *_ = rrun(reg_args(f), cfg)
    assert rc == 0
    assert due_reports(reg.all(), cfg.reports_dir) == []
    b = reg.get("b1", "b", S1)
    b.final = {"state": "done"}
    reg.put(b)
    assert [d.report_id for d in due_reports(reg.all(), cfg.reports_dir)] == [RID]


def test_register_open_session_notifies_once(tmp_path):
    # catches: no notification, or one per job
    recs = [rrec("j1", final={"state": "done"}), rrec("j2", final={"state": "failed"})]
    cfg, reg, cwd, f = rsetup(tmp_path, recs)
    rc, _, _, calls = rrun(reg_args(f, summary="the sum"), cfg)
    assert rc == 0 and len(calls) == 1
    name, msg = calls[0]
    assert name == "gpuq-report"
    assert f'report "{RTITLE}": the sum' in msg and cfg.report_url_base + RID in msg
    assert "j1" in msg and "done" in msg and "j2" in msg and "failed" in msg


def test_register_headless_does_not_notify(tmp_path):
    # catches: notifying from a headless resume
    recs = [rrec("j1", final={"state": "done"}), rrec("j2", status="resuming", final={"state": "done"})]
    cfg, reg, cwd, f = rsetup(tmp_path, recs)
    rc, _, _, calls = rrun(reg_args(f), cfg)
    assert rc == 0 and calls == [] and reg_file(cfg).exists()


def test_register_notify_failure_still_zero(tmp_path):
    cfg, reg, cwd, f = rsetup(tmp_path)
    rc, _, err, _ = rrun(reg_args(f), cfg, notifier=lambda n, m: False)
    assert rc == 0 and "could not notify" in err and reg_file(cfg).exists()


def test_register_checks_against_the_cwd_due_report_gives(tmp_path):
    # catches: register and the due prompt using different cwds (agreement test; the glob
    # order of Registry.all() happens to equal the (box, job_id) order, see test_report_cwd)
    from gpuqueue.remote.reports import due_reports
    cfg, reg = setup(tmp_path)
    good, other = tmp_path / "good", tmp_path / "other"
    for d in (good, other):
        d.mkdir()
    (good / "x.html").write_text("<html>")
    fin = {"state": "done"}
    reg.put(rrec("j1", box="gpu", final=fin, cwd=str(good)))
    reg.put(rrec("j1", box="gpu-2", final=fin, cwd=str(other)))
    due = due_reports(reg.all(), cfg.reports_dir)
    assert due[0].cwd == str(good)
    rc, _, err, _ = rrun(reg_args(good / "x.html"), cfg)
    assert rc == 0, err


def test_register_registration_write_failure_is_rc2(tmp_path):
    # catches: a traceback when reports_dir cannot be created
    cfg, reg, cwd, f = rsetup(tmp_path)
    blocker = tmp_path / "blocker"
    blocker.write_text("x")
    cfg.reports_dir = blocker / "reports"
    rc, _, err, _ = rrun(reg_args(f), cfg)
    assert rc == 2 and "could not write the registration" in err


def test_register_record_cwd_symlink_accepted(tmp_path):
    # catches: not resolving the record cwd before the is_relative_to check
    cfg, reg, cwd, f = rsetup(tmp_path)
    link = tmp_path / "link"
    link.symlink_to(cwd)
    r = reg.get("b1", "j1", S1)
    r.cwd = str(link)
    reg.put(r)
    rc, _, err, _ = rrun(reg_args(f), cfg)
    assert rc == 0, err


def test_register_final_row_without_state(tmp_path):
    # catches: KeyError on a final row with no state
    cfg, reg, cwd, f = rsetup(tmp_path, [rrec("j1", final={"exit_code": 0})])
    rc, *_ = rrun(reg_args(f), cfg)
    assert rc == 0 and load_registration(cfg.reports_dir, RID)["jobs"][0]["state"] is None


# --- wait prints the report section ------------------------------------------------------

from gpuqueue.remote.reports import report_section


def _mark(reg, ids, title=RTITLE):
    for i in ids:
        r = reg.get("b1", i, S1)
        r.report_title = title
        reg.put(r)


def test_wait_prints_section_when_report_due(tmp_path):
    # catches: an open session never told to write a report that became due while it waited,
    # or the section printed before the results it refers to
    cfg, reg, clock, alive = wait_setup(tmp_path, [
        [row("j1", "done", exit_code=0), row("j2", "failed", exit_code=3)]], ids=("j1", "j2"))
    _mark(reg, ("j1", "j2"))
    rc, out, err = run_wait(cfg, clock, alive, ids=("j1", "j2"))
    [d] = due_reports(reg.all(), cfg.reports_dir)
    section = report_section(d)
    assert rc == 1 and out.count(section) == 1
    assert out.index("job j2") < out.index(section) and out.index("job j1") < out.index(section)
    assert [reg.get("b1", i, S1).status for i in ("j1", "j2")] == ["delivered_live"] * 2


def test_wait_prints_no_section_while_report_pending(tmp_path):
    # catches: printing a section for a report whose other job is still running
    cfg, reg, clock, alive = wait_setup(tmp_path, [[row("j1", "done", exit_code=0)]],
                                        ids=("j1", "j2"))
    _mark(reg, ("j1", "j2"))
    rc, out, err = run_wait(cfg, clock, alive, ids=("j1",))
    assert rc == 0 and "job j1" in out and "is due" not in out


def test_wait_prints_no_section_for_report_it_did_not_deliver(tmp_path):
    # catches: printing every due report of the session, not only those this wait completed
    cfg, reg, clock, alive = wait_setup(tmp_path, [[row("j3", "done", exit_code=0)]],
                                        ids=("j1", "j3"))
    _mark(reg, ("j1",))
    r = reg.get("b1", "j1", S1)
    r.status, r.final = "delivered_live", {"state": "done"}
    reg.put(r)
    assert len(due_reports(reg.all(), cfg.reports_dir)) == 1
    rc, out, err = run_wait(cfg, clock, alive, ids=("j3",))
    assert rc == 0 and "job j3" in out and "is due" not in out


def test_wait_prints_no_section_when_session_ended(tmp_path):
    # catches: printing the section on the path that leaves the jobs for the wake timer
    cfg, reg, clock, alive = wait_setup(tmp_path, [[row("j1", "done", exit_code=0)]],
                                        alive=False)
    _mark(reg, ("j1",))
    rc, out, err = run_wait(cfg, clock, alive)
    assert rc == 3 and "is due" not in out


def test_wait_prints_no_section_without_a_startable_record(tmp_path):
    # catches: printing the section for a due report whose only unregistered record is box_gone
    # (nothing would resume it, and the registered job needs no new report)
    from gpuqueue.remote.reports import write_registration
    cfg, reg, clock, alive = wait_setup(tmp_path, [[row("jA", "done", exit_code=0)]],
                                        ids=("jA", "jB"))
    _mark(reg, ("jA", "jB"))
    b = reg.get("b1", "jB", S1)
    b.status = "box_gone"
    reg.put(b)
    write_registration(cfg.reports_dir, {"version": 1, "report_id": RID,
                                         "jobs": [{"box": "b1", "job_id": "jA"}]})
    rc, out, err = run_wait(cfg, clock, alive, ids=("jA",))
    assert rc == 0 and "job jA" in out and "is due" not in out
    assert reg.get("b1", "jA", S1).status == "delivered_live"
    d = [d for d in due_reports(reg.all(), cfg.reports_dir)]
    assert [x.report_id for x in d] == [RID]  # the report is due, it just has nothing startable


def test_wait_due_report_prints_results_the_tick_settled(tmp_path):
    # catches: a report made due by `wait` while a sibling job was settled by the tick
    # (waiting + final): the open session is told to write the report without ever seeing
    # that job's result, and the record then stays `waiting` for good once the report is
    # registered, so its result never reaches the session at all
    cfg, reg, clock, alive = wait_setup(tmp_path, [[row("j2", "done", exit_code=0)]],
                                        ids=("j1", "j2"))
    _mark(reg, ("j1", "j2"))
    r = reg.get("b1", "j1", S1)
    r.final = row("j1", "failed", exit_code=7)
    reg.put(r)
    rc, out, err = run_wait(cfg, clock, alive, ids=("j2",))
    assert "is due" in out
    assert "exit_code: 7" in out
    assert out.index("exit_code: 7") < out.index("is due")
    assert reg.get("b1", "j1", S1).status == "delivered_live"
    assert reg.get("b1", "j1", S1).final["exit_code"] == 7
