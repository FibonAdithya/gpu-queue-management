import io
from contextlib import redirect_stderr

from gpuqueue.remote.cli import main
from gpuqueue.remote.config import WakeConfig
from gpuqueue.remote.registry import Record, Registry
from gpuqueue.remote.ssh import SshFailed
from gpuqueue.remote.wake import settle, tick

S1 = "11111111-1111-4111-8111-111111111111"
S2 = "22222222-2222-4222-8222-222222222222"
NOW = 1_000_000.0


class Boxes:
    """box_factory double: rows per alias, or an exception to raise from list_jobs."""

    def __init__(self, rows=None, fail=None, hook=None):
        self.rows, self.fail, self.hook = rows or {}, fail, hook
        self.made, self.list_calls = [], 0

    def __call__(self, alias, prefix, timeout_s=60):
        self.made.append((alias, prefix, timeout_s))
        outer = self

        class B:
            def list_jobs(self):
                outer.list_calls += 1
                if outer.hook:
                    outer.hook()
                if outer.fail:
                    raise outer.fail
                return outer.rows.get(alias, [])
        return B()


class Notes:
    def __init__(self, ok=True):
        self.calls, self.ok = [], ok

    def __call__(self, name, message):
        self.calls.append((name, message))
        return self.ok


def mk(tmp_path, job="j1", box="a", session=S1, **kw):
    reg = Registry(tmp_path / "state")
    kw.setdefault("submitted_at", NOW - 100)
    reg.put(Record(job_id=job, box=box, prefix="/w", session_id=session, claude_pid=1,
                   cwd="/x", **kw))
    return reg


def cfg(tmp_path):
    return WakeConfig(state_dir=tmp_path / "state")


def test_one_poll_per_box_per_tick(tmp_path):
    reg = mk(tmp_path, "j0")
    for i in range(1, 5):
        mk(tmp_path, f"j{i}")
    boxes = Boxes({"a": [{"id": f"j{i}", "state": "running"} for i in range(5)]})
    settle(reg, cfg(tmp_path), boxes, NOW, Notes())
    assert boxes.list_calls == 1
    assert boxes.made == [("a", "/w", 60)]


def test_finished_job_gets_final(tmp_path):
    reg = mk(tmp_path)
    row = {"id": "j1", "state": "done"}
    settle(reg, cfg(tmp_path), Boxes({"a": [row]}), NOW, Notes())
    r = reg.get("a", "j1", S1)
    assert r.status == "waiting" and r.final == row


def test_failure_right_after_suspend_does_not_mark_box_gone(tmp_path):
    # catches: measuring the unreachable window from the last successful poll
    reg = mk(tmp_path, submitted_at=NOW - 8 * 3600)
    notes = Notes()
    settle(reg, cfg(tmp_path), Boxes(fail=SshFailed("down")), NOW, notes)
    r = reg.get("a", "j1", S1)
    assert r.unreachable_since == NOW and r.status == "waiting"
    assert notes.calls == []


def test_box_gone_after_window(tmp_path):
    reg = mk(tmp_path, unreachable_since=NOW - 21601)
    notes = Notes()
    c = cfg(tmp_path)
    settle(reg, c, Boxes(fail=SshFailed("down")), NOW, notes)
    assert reg.get("a", "j1", S1).status == "box_gone"
    assert len(notes.calls) == 1
    name, msg = notes.calls[0]
    assert name == "gpuq-box-gone" and "j1" in msg and S1 in msg and "a" in msg
    settle(reg, c, Boxes(fail=SshFailed("down")), NOW + 120, notes)
    assert len(notes.calls) == 1


def test_value_error_counts_as_unreachable(tmp_path):
    # catches: only SshFailed handled
    reg = mk(tmp_path)
    settle(reg, cfg(tmp_path), Boxes(fail=ValueError("bad json")), NOW, Notes())
    assert reg.get("a", "j1", S1).unreachable_since == NOW


def test_success_clears_unreachable_since(tmp_path):
    reg = mk(tmp_path, unreachable_since=NOW - 500)
    settle(reg, cfg(tmp_path), Boxes({"a": [{"id": "j1", "state": "running"}]}), NOW, Notes())
    assert reg.get("a", "j1", S1).unreachable_since is None


def test_unreachable_since_kept_across_failures(tmp_path):
    # catches: streak restarted on every failed tick
    reg = mk(tmp_path, unreachable_since=NOW - 500)
    settle(reg, cfg(tmp_path), Boxes(fail=SshFailed("x")), NOW, Notes())
    assert reg.get("a", "j1", S1).unreachable_since == NOW - 500


def test_missing_job_is_box_gone_after_two_polls(tmp_path):
    # catches: marking box_gone on a single missing listing, or never
    reg = mk(tmp_path)
    notes = Notes()
    c = cfg(tmp_path)
    settle(reg, c, Boxes({"a": []}), NOW, notes)
    r = reg.get("a", "j1", S1)
    assert r.status == "waiting" and r.missing_since == NOW
    settle(reg, c, Boxes({"a": []}), NOW + 120, notes)
    assert reg.get("a", "j1", S1).status == "box_gone"
    assert len(notes.calls) == 1


def test_present_between_clears_missing_since(tmp_path):
    # catches: missing_since never reset
    reg = mk(tmp_path, missing_since=NOW - 200)
    settle(reg, cfg(tmp_path), Boxes({"a": [{"id": "j1", "state": "running"}]}), NOW, Notes())
    r = reg.get("a", "j1", S1)
    assert r.missing_since is None and r.status == "waiting"


def test_tick_writes_under_lock_and_rereads(tmp_path):
    # catches: lost update (writing a stale copy over another writer's record)
    reg = mk(tmp_path)

    def other_writer():
        r = reg.get("a", "j1", S1)
        r.status = "delivered_live"
        reg.put(r)

    boxes = Boxes({"a": [{"id": "j1", "state": "done"}]}, hook=other_writer)
    settle(reg, cfg(tmp_path), boxes, NOW, Notes())
    r = reg.get("a", "j1", S1)
    assert r.status == "delivered_live" and r.final is None


def test_orphaned_final_after_window(tmp_path):
    reg = mk(tmp_path)
    row = {"id": "j1", "state": "running", "orphaned": True}
    c = cfg(tmp_path)
    settle(reg, c, Boxes({"a": [row]}), NOW, Notes())
    r = reg.get("a", "j1", S1)
    assert r.orphaned_since == NOW and r.final is None
    settle(reg, c, Boxes({"a": [row]}), NOW + 1801, Notes())
    assert reg.get("a", "j1", S1).final["state"] == "orphaned"


def test_not_orphaned_clears_orphaned_since(tmp_path):
    # catches: orphaned_since kept after the job recovers
    reg = mk(tmp_path, orphaned_since=NOW - 100)
    settle(reg, cfg(tmp_path), Boxes({"a": [{"id": "j1", "state": "running"}]}), NOW, Notes())
    assert reg.get("a", "j1", S1).orphaned_since is None


def test_only_waiting_without_final_are_polled(tmp_path):
    # catches: polling finished or delivered records
    reg = mk(tmp_path, "j1", final={"state": "done"})
    mk(tmp_path, "j2", session=S2, status="delivered_live")
    boxes = Boxes({"a": []})
    settle(reg, cfg(tmp_path), boxes, NOW, Notes())
    assert boxes.list_calls == 0


def test_failed_notification_is_logged_not_raised(tmp_path):
    # catches: a failed owner message aborting the tick
    reg = mk(tmp_path, unreachable_since=NOW - 21601)
    err = io.StringIO()
    with redirect_stderr(err):
        settle(reg, cfg(tmp_path), Boxes(fail=SshFailed("x")), NOW, Notes(ok=False))
    assert reg.get("a", "j1", S1).status == "box_gone"
    assert err.getvalue()


def test_overlapping_tick_exits_immediately(tmp_path):
    reg = mk(tmp_path)
    boxes = Boxes({"a": []})
    with reg.lock() as held:
        assert held
        tick(reg, cfg(tmp_path), box_factory=boxes, now=NOW, notifier=Notes(),
             claude_runner=None, session_alive=None)
    assert boxes.made == []


def test_tick_runs_settle_under_lock(tmp_path):
    reg = mk(tmp_path)
    row = {"id": "j1", "state": "done"}
    tick(reg, cfg(tmp_path), box_factory=Boxes({"a": [row]}), now=NOW, notifier=Notes(),
         claude_runner=None, session_alive=None)
    assert reg.get("a", "j1", S1).final == row


def test_wake_tick_cli(tmp_path):
    reg = mk(tmp_path)
    row = {"id": "j1", "state": "done"}
    rc = main(["wake-tick"], env={}, cfg=cfg(tmp_path), box_factory=Boxes({"a": [row]}),
              notifier=Notes(), now=lambda: NOW)
    assert rc == 0 and reg.get("a", "j1", S1).final == row
