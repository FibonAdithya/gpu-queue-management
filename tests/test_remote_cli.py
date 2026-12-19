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
    return WakeConfig(state_dir=tmp_path / "state"), Registry(tmp_path / "state")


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
    cfg = WakeConfig(state_dir=tmp_path / "f" / "state")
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
