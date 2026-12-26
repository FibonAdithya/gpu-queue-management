import json
import multiprocessing
import os
import time
import uuid
from dataclasses import asdict

import pytest

from gpuqueue.remote.registry import Record, Registry

S1 = "11111111-1111-4111-8111-111111111111"
S2 = "22222222-2222-4222-8222-222222222222"


def rec(session=S1, job="j1", box="b1", **kw):
    return Record(job_id=job, box=box, prefix="/workspace", session_id=session,
                  claude_pid=0, cwd="/w", submitted_at=1.5, **kw)


def test_put_get_roundtrip(tmp_path):
    # catches: a field dropped in (de)serialisation
    reg = Registry(tmp_path)
    r = rec(final={"state": "done", "exit": 0}, unreachable_since=0.0, orphaned_since=2.0,
            missing_since=3.0, resume={"pid": 7}, resumed_at=4.0, resume_exit=0,
            notified=True, status="resumed")
    reg.put(r)
    assert reg.get("b1", "j1", S1) == r
    assert reg.get("b1", "j1", S2) is None
    assert (tmp_path / "jobs/b1/j1" / f"{S1}.json").is_file()


def test_same_job_two_sessions_two_records(tmp_path):
    # catches: keying by job id alone
    reg = Registry(tmp_path)
    reg.put(rec(S1))
    reg.put(rec(S2))
    assert {r.session_id for r in reg.all()} == {S1, S2}
    assert [r.session_id for r in reg.by_session(S2)] == [S2]
    assert reg.by_session(str(uuid.uuid4())) == []


def test_put_overwrites(tmp_path):
    # catches: put refusing/ignoring an existing record
    reg = Registry(tmp_path)
    reg.put(rec())
    reg.put(rec(status="resumed"))
    assert reg.get("b1", "j1", S1).status == "resumed"


def test_put_is_atomic(tmp_path, monkeypatch):
    # catches: writing the record in place instead of temp + os.replace
    reg = Registry(tmp_path)
    reg.put(rec())

    def boom(*a, **k):
        raise OSError("boom")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        reg.put(rec(status="resumed"))
    monkeypatch.undo()
    assert reg.get("b1", "j1", S1).status == "waiting"
    assert list(tmp_path.rglob("*.tmp")) == []


@pytest.mark.parametrize("box,job,sess", [
    ("../x", "j1", S1), ("..", "j1", S1), ("b1", "../../etc", S1), ("b1", "j1", "not-a-uuid"),
    ("b" * 65, "j1", S1), ("", "j1", S1), ("b1", "", S1),
])
def test_put_refuses_path_escape(tmp_path, box, job, sess):
    # catches: no validation of box, job id or session id
    reg = Registry(tmp_path)
    with pytest.raises(ValueError):
        reg.put(rec(sess, job, box))
    assert not any(tmp_path.rglob("*.json"))


def _hold(state_dir, held, release):
    reg = Registry(state_dir)
    with reg.lock():
        held.set()
        release.wait(20)


def test_lock_is_exclusive(tmp_path):
    # catches: a lock that always yields True
    ctx = multiprocessing.get_context("fork")
    held, release = ctx.Event(), ctx.Event()
    p = ctx.Process(target=_hold, args=(tmp_path, held, release))
    p.start()
    try:
        assert held.wait(10)
        reg = Registry(tmp_path)
        with reg.lock(blocking=False) as got:
            assert got is False
        release.set()
        p.join(10)
        with reg.lock(blocking=False) as got:
            assert got is True
    finally:
        release.set()
        p.join(10)


def test_lock_blocking_waits(tmp_path):
    # catches: blocking=True returning without the lock
    ctx = multiprocessing.get_context("fork")
    held, release = ctx.Event(), ctx.Event()
    p = ctx.Process(target=_hold, args=(tmp_path, held, release))
    p.start()
    try:
        assert held.wait(10)
        threading_release = __import__("threading").Timer(0.3, release.set)
        threading_release.start()
        t0 = time.monotonic()
        with Registry(tmp_path).lock() as got:
            assert got is True
        assert time.monotonic() - t0 >= 0.2
    finally:
        release.set()
        p.join(10)


@pytest.mark.parametrize("content", ["{", "[]", "null", "3"])
def test_corrupt_record_skipped_not_fatal(tmp_path, caplog, content):
    # catches: one bad file stopping every wake (incl. valid JSON that is not an object)
    reg = Registry(tmp_path)
    reg.put(rec())
    bad = tmp_path / "jobs/b1/j2"
    bad.mkdir(parents=True)
    (bad / f"{S1}.json").write_text(content)
    with caplog.at_level("WARNING"):
        got = reg.all()
    assert [r.job_id for r in got] == ["j1"]
    assert any("j2" in m for m in caplog.messages)


def test_bad_field_types_skipped_not_fatal(tmp_path, caplog):
    # catches: _load building a Record from any JSON object without type-checking
    # fields, so a bad session_id (e.g. an int) blows up later as an uncaught
    # ValueError instead of being skipped like other corrupt records
    reg = Registry(tmp_path)
    reg.put(rec())
    bad = tmp_path / "jobs/b1/j2"
    bad.mkdir(parents=True)
    (bad / f"{S1}.json").write_text(json.dumps({**asdict(rec(job="j2")), "session_id": 123}))
    with caplog.at_level("WARNING"):
        got = reg.all()
    assert [r.job_id for r in got] == ["j1"]
    assert any("j2" in m for m in caplog.messages)


@pytest.mark.parametrize("field,value", [
    ("final", "not-a-dict"), ("resume", "not-a-dict"), ("unreachable_since", "soon"),
    ("orphaned_since", "soon"), ("missing_since", "soon"), ("resumed_at", "soon"),
    ("report_title", 3), ("notified", 1), ("prefix", 3),
    ("status", 3), ("cwd", 3), ("claude_pid", "3"), ("submitted_at", "soon"),
    ("resume_exit", "0"), ("submitted_at", True),
])
def test_bad_optional_field_types_skipped_not_fatal(tmp_path, caplog, field, value):
    # catches: _load only type-checking claude_pid, cwd and submitted_at, so a bad value in
    # any other field (e.g. final as a string) reaches wake.tick unvalidated and blows up
    # there as an uncaught TypeError instead of being skipped like other corrupt records
    reg = Registry(tmp_path)
    reg.put(rec())
    bad = tmp_path / "jobs/b1/j2"
    bad.mkdir(parents=True)
    (bad / f"{S1}.json").write_text(json.dumps({**asdict(rec(job="j2")), field: value}))
    with caplog.at_level("WARNING"):
        got = reg.all()
    assert [r.job_id for r in got] == ["j1"]
    assert any("j2" in m for m in caplog.messages)


def test_default_optionals_roundtrip(tmp_path):
    # catches: None converted to 0/False/"" in (de)serialisation
    reg = Registry(tmp_path)
    r = Record(job_id="j1", box="b1", prefix="/p", session_id=S1, claude_pid=None,
               cwd="/w", submitted_at=0.0)
    reg.put(r)
    got = reg.get("b1", "j1", S1)
    assert got == r
    assert got.final is None and got.resume is None and got.resume_exit is None
    assert got.unreachable_since is None and got.notified is False


def test_uppercase_session_is_same_record(tmp_path):
    # catches: case-sensitive session id giving two records for one session
    reg = Registry(tmp_path)
    sess = "AAAAAAAA-AAAA-4AAA-8AAA-AAAAAAAAAAAA"
    reg.put(rec(sess))
    reg.put(rec(sess.lower(), status="resumed"))
    assert len(reg.all()) == 1
    assert reg.get("b1", "j1", sess).status == "resumed"
    assert reg.all()[0].session_id == sess.lower()
    assert len(reg.by_session(sess)) == 1
