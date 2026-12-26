import json
import logging
import os
import shutil
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from gpuqueue.usage import NullRecorder, Recorder, Sampler
from gpuqueue.usage_read import Machine

T0 = datetime(2026, 3, 10, 12, 0, tzinfo=timezone.utc).timestamp()
PID = 4242
GPU = {"uuid": "GPU-a", "name": "RTX", "vram_mb": 24000, "util": 50.0,
       "vram": 1000}
END_KEYS = ["ev", "run", "job", "project", "lane", "t0", "t1", "outcome",
            "exit", "n", "cpu_avg", "cpu_peak", "ram_avg", "ram_peak",
            "gpu_n", "gpu_alone_n", "util_avg", "util_peak", "vram_avg",
            "vram_peak"]


class World:
    """Fake clocks and readers; a test sets the fields between samples."""

    def __init__(self, root):
        self.root = root
        self.t, self.m = T0, 0.0
        self.cpu_s, self.ram = 100.0, 5000
        self.tree = {}
        self.gpu_list = [dict(GPU)]
        self.holding = []
        self.gpu_calls = 0

    def gpus(self):
        self.gpu_calls += 1
        return self.gpu_list

    def recorder(self, **over):
        kw = dict(holders=lambda: list(self.holding),
                  clock=lambda: self.t, mono=lambda: self.m,
                  machine=lambda: Machine(self.cpu_s, 8.0, self.ram, 64000),
                  trees=lambda pids: {p: self.tree[p] for p in pids
                                      if p in self.tree},
                  gpus=self.gpus)
        kw.update(over)
        return Recorder(self.root, **kw)

    def tick(self, seconds=15.0):
        self.t += seconds
        self.m += seconds

    def lines(self, name):
        path = self.root / name
        if not path.exists():
            return []
        return [json.loads(x) for x in path.read_text().splitlines()]

    def samples(self):
        return [s for p in sorted(self.root.glob("samples-*.jsonl"))
                for s in self.lines(p.name)]

    def ends(self):
        return [r for r in self.lines("runs.jsonl") if r["ev"] == "end"]

    def json(self, name):
        return json.loads((self.root / name).read_text())


@pytest.fixture
def w(tmp_path):
    return World(tmp_path / "queue" / "usage")


def start(rec, job="j", pid=PID):
    rec.run_started(job, "proj", "gpu", pid)


def test_construction_does_no_io(w):
    w.recorder()
    assert not w.root.parent.exists()
    assert w.gpu_calls == 0


def test_open_writes_box_json(w, monkeypatch):
    monkeypatch.setattr("socket.gethostname", lambda: "box1")
    w.recorder().open()
    box = w.json("box.json")
    assert len(box.pop("id")) == 32
    assert box == {"v": 1, "host": "box1", "cores": 8.0, "ram": 64000,
                   "gpus": [{"uuid": "GPU-a", "name": "RTX",
                             "vram_mb": 24000}]}
    assert not list(w.root.glob("*.part"))


def test_gpus_unknown_at_open_are_filled_in_by_a_later_sample(w):
    w.gpu_list = None
    rec = w.recorder()
    rec.open()
    before = w.json("box.json")
    assert before["gpus"] == []
    w.gpu_list = [dict(GPU)]
    rec.sample()
    after = w.json("box.json")
    assert after["gpus"] == [{"uuid": "GPU-a", "name": "RTX",
                              "vram_mb": 24000}]
    assert after["id"] == before["id"]


def test_sample_line_format(w):
    rec = w.recorder()
    rec.open()
    start(rec)
    w.tree = {PID: (30.0, 700)}
    w.tick()
    rec.sample()
    assert w.samples() == [{
        "t": T0 + 15, "cpu": None, "ram": 5000,
        "gpu": [{"util": 50.0, "vram": 1000}],
        "jobs": [{"run": f"j@{int(T0 * 1000)}", "cpu": 2.0, "ram": 700}]}]
    assert (w.root / "samples-20260310.jsonl").exists()


def test_a_failed_gpu_reading_is_null_not_absent_or_zero(w):
    rec = w.recorder()
    rec.open()
    w.gpu_list = None
    rec.sample()
    assert w.samples()[0]["gpu"] == [{"util": None, "vram": None}]


def test_first_sample_has_no_machine_cpu_then_uses_the_interval(w):
    rec = w.recorder()
    rec.open()
    rec.sample()
    w.cpu_s, w.m, w.t = 130.0, 15.0, w.t - 3600
    rec.sample()
    cpu = [s["cpu"] for s in w.lines("samples-20260310.jsonl")]
    assert cpu == [None, 2.0]


def test_counter_going_backwards_is_null_for_the_machine_and_zero_for_a_job(w):
    rec = w.recorder()
    rec.open()
    start(rec)
    w.tree = {PID: (30.0, 1)}
    w.tick()
    rec.sample()
    w.cpu_s, w.tree = 50.0, {PID: (10.0, 1)}
    w.tick()
    rec.sample()
    last = w.samples()[-1]
    assert last["cpu"] is None
    assert last["jobs"][0]["cpu"] == 0


def test_run_summary(w):
    rec = w.recorder()
    rec.open()
    start(rec)
    for cpu_s, rss in ((15.0, 100), (60.0, 300)):
        w.tree = {PID: (cpu_s, rss)}
        w.tick()
        rec.sample()
    rec.run_ended("j", "done", 0, at=T0 + 40)
    e, = w.ends()
    assert list(e) == END_KEYS
    assert (e["n"], e["cpu_avg"], e["cpu_peak"], e["ram_avg"],
            e["ram_peak"]) == (2, 2.0, 3.0, 200, 300)
    assert (e["t1"], e["outcome"], e["exit"]) == (T0 + 40, "done", 0)
    assert (e["run"], e["job"], e["project"], e["lane"], e["t0"]) == (
        f"j@{int(T0 * 1000)}", "j", "proj", "gpu", T0)
    assert w.lines("runs.jsonl")[0] == {
        "ev": "start", "run": f"j@{int(T0 * 1000)}", "job": "j",
        "project": "proj", "lane": "gpu", "t0": T0}


def test_end_time_defaults_to_the_clock_and_zero_is_a_time(w):
    rec = w.recorder()
    rec.open()
    start(rec, "a")
    start(rec, "b", PID + 1)
    w.tick()
    rec.run_ended("a", "failed", 1)
    rec.run_ended("b", "stopped", None, at=0.0)
    # 0 is before the start, so it is raised to t0; "not given" would be T0 + 15.
    assert [e["t1"] for e in w.ends()] == [T0 + 15, T0]


def test_ending_an_unknown_job_writes_nothing(w, caplog):
    rec = w.recorder()
    rec.open()
    rec.run_ended("nope", "done", 0)
    assert w.lines("runs.jsonl") == []
    assert not caplog.records


def test_gpu_credit_only_when_alone(w):
    rec = w.recorder()
    rec.open()
    start(rec)
    w.tree = {PID: (1.0, 1)}
    for holding, util, vram in (([PID], 80.0, 500), ([PID, None], 90.0, 900),
                                ([999], 100.0, 950)):
        w.holding = holding
        w.gpu_list = [dict(GPU, util=util, vram=vram),
                      dict(GPU, util=1.0, vram=9999)]
        w.tick()
        rec.sample()
    rec.run_ended("j", "done", 0)
    e, = w.ends()
    assert (e["gpu_n"], e["gpu_alone_n"], e["util_avg"],
            e["vram_peak"]) == (2, 1, 80.0, 500)
    assert (e["util_peak"], e["vram_avg"]) == (80.0, 500)


def test_gpu_averages_skip_missing_values(w):
    rec = w.recorder()
    rec.open()
    start(rec)
    w.tree, w.holding = {PID: (1.0, 1)}, [PID]
    for util, vram in ((None, 100), (60.0, 300)):
        w.gpu_list = [dict(GPU, util=util, vram=vram)]
        w.tick()
        rec.sample()
    rec.run_ended("j", "done", 0)
    e, = w.ends()
    assert (e["gpu_alone_n"], e["util_avg"], e["util_peak"], e["vram_avg"],
            e["vram_peak"]) == (2, 60.0, 60.0, 200, 300)


def test_cpu_job_beside_a_gpu_job_has_no_gpu_figures(w):
    rec = w.recorder()
    rec.open()
    start(rec, "cpu", PID)
    w.tree, w.holding = {PID: (1.0, 1)}, [PID + 1]
    w.tick()
    rec.sample()
    rec.run_ended("cpu", "done", 0)
    e, = w.ends()
    assert (e["gpu_n"], e["gpu_alone_n"], e["util_avg"]) == (0, 0, None)


def test_short_run_has_zero_samples_and_null_usage(w):
    rec = w.recorder()
    rec.open()
    start(rec)
    rec.run_ended("j", "done", 0)
    e, = w.ends()
    assert e["n"] == 0
    assert [e[k] for k in ("cpu_avg", "cpu_peak", "ram_avg", "ram_peak",
                           "util_avg", "util_peak", "vram_avg",
                           "vram_peak")] == [None] * 8


def test_dead_job_pid_is_not_counted_as_a_sample(w):
    rec = w.recorder()
    rec.open()
    start(rec)
    w.tree, w.holding = {PID: (15.0, 100)}, [PID]
    w.tick()
    rec.sample()
    w.tree = {}
    w.tick()
    rec.sample()
    assert w.samples()[-1]["jobs"] == []
    rec.run_ended("j", "done", 0)
    e, = w.ends()
    assert (e["n"], e["gpu_n"], e["cpu_avg"]) == (1, 1, 1.0)


def test_active_json_tracks_open_runs_from_the_start(w):
    rec = w.recorder()
    rec.open()
    assert w.json("active.json")["runs"] == []
    start(rec)
    active = w.json("active.json")
    assert active["t"] == T0
    run, = active["runs"]
    assert list(run) == END_KEYS[1:]
    assert (run["t1"], run["n"], run["outcome"], run["exit"]) == (
        T0, 0, None, None)
    w.tree = {PID: (15.0, 100)}
    w.tick()
    rec.sample()
    run, = w.json("active.json")["runs"]
    assert (run["t1"], run["n"], run["cpu_avg"]) == (T0 + 15, 1, 1.0)
    rec.run_ended("j", "done", 0)
    assert w.json("active.json")["runs"] == []


def test_leftover_runs_are_closed_as_interrupted_once(w):
    old = w.recorder()
    old.open()
    start(old)
    w.tree = {PID: (15.0, 100)}
    w.tick()
    old.sample()
    w.tick()
    start(old, "k", PID + 1)          # rewrites active.json at T0 + 30
    w.tick(1000)
    new = w.recorder()
    new.open()
    new.open()
    ends = w.ends()
    assert [(e["job"], e["outcome"], e["exit"], e["t1"], e["n"])
            for e in ends] == [("j", "interrupted", None, T0 + 30, 1),
                               ("k", "interrupted", None, T0 + 30, 0)]
    assert list(ends[0]) == END_KEYS
    assert w.json("active.json")["runs"] == []


def test_requeued_job_gives_two_run_ids(w):
    rec = w.recorder()
    rec.open()
    start(rec)
    rec.run_ended("j", "requeued", None)
    w.tick()
    start(rec)
    rec.run_ended("j", "done", 0)
    assert [e["run"] for e in w.ends()] == [
        f"j@{int(T0 * 1000)}", f"j@{int((T0 + 15) * 1000)}"]


def test_box_id_is_kept_across_restarts_and_replaced_when_unreadable(w):
    w.recorder().open()
    first = w.json("box.json")["id"]
    w.recorder().open()
    assert w.json("box.json")["id"] == first
    for garbage in (b'{"v":1,"id":"ab', b"\xff\x00", b"[1]", b'{"id":7}'):
        (w.root / "box.json").write_bytes(garbage)
        w.recorder().open()
        new = w.json("box.json")["id"]
        assert len(new) == 32 and new != first


@pytest.mark.parametrize("garbage", [
    b'{"t":1,"runs":[{"ru', b"\xff", b"[]", b'{"t":1,"runs":[5]}'])
def test_garbage_active_json_is_replaced_without_an_error(w, garbage, caplog):
    w.root.mkdir(parents=True)
    (w.root / "active.json").write_bytes(garbage)
    w.recorder().open()
    assert w.json("active.json")["runs"] == []
    assert w.ends() == []
    assert not caplog.records


def test_a_torn_last_line_is_ended_before_appending(w):
    rec = w.recorder()
    rec.open()
    (w.root / "runs.jsonl").write_text('{"ev":"sta')
    start(rec)
    torn, line = (w.root / "runs.jsonl").read_text().splitlines()
    assert torn == '{"ev":"sta'
    assert json.loads(line)["ev"] == "start"


def test_old_samples_are_pruned_and_nothing_else(w):
    w.root.mkdir(parents=True)
    today = datetime.fromtimestamp(T0, timezone.utc)

    def name(age):
        return f"samples-{today - timedelta(days=age):%Y%m%d}.jsonl"

    keep = [name(14), "samples-notes.jsonl", "runs.jsonl", "keep.txt"]
    for n in [name(15), *keep]:
        (w.root / n).write_text("")
    rec = w.recorder(keep_days=14)
    rec.sample()
    assert not (w.root / name(15)).exists()
    assert all((w.root / n).exists() for n in keep)
    # once a day only
    (w.root / name(20)).write_text("")
    w.tick()
    rec.sample()
    assert (w.root / name(20)).exists()
    w.tick(86400)
    rec.sample()
    assert not (w.root / name(20)).exists()
    assert not (w.root / name(14)).exists()


@pytest.mark.parametrize("answer, calls", [([], 1), (None, 4)])
def test_no_binary_is_asked_once_but_a_failure_is_retried(w, answer, calls):
    w.gpu_list = answer
    rec = w.recorder()
    rec.open()
    for _ in range(3):
        w.tick()
        rec.sample()
    assert w.gpu_calls == calls
    assert [s["gpu"] for s in w.samples()] == [[]] * 3


def test_nothing_raises_on_an_unwritable_root(tmp_path, caplog):
    (tmp_path / "file").write_text("")
    w = World(tmp_path / "file" / "usage")
    rec = w.recorder()
    rec.open()
    start(rec)
    w.tree = {PID: (1.0, 1)}
    rec.sample()
    rec.run_ended("j", "done", 0)
    rec.sample()
    assert [r.levelno for r in caplog.records] == [logging.ERROR]


def test_an_error_is_logged_again_after_a_whole_sample_succeeds(w, caplog):
    broken = []

    def machine():
        if broken:
            raise RuntimeError(broken[0])
        return Machine(1.0, 8.0, 1, 2)

    rec = w.recorder(machine=machine)
    rec.open()
    broken.append("first")
    rec.sample()
    broken[0] = "second"
    rec.sample()
    assert len(caplog.records) == 1
    broken.clear()
    rec.sample()
    broken.append("third")
    rec.sample()
    assert len(caplog.records) == 2


def test_a_raising_holders_or_clock_does_not_escape(w):
    def boom():
        raise RuntimeError("boom")

    rec = w.recorder(holders=boom)
    rec.open()
    start(rec)
    rec.sample()
    broken = w.recorder(clock=boom, mono=boom)
    broken.open()
    start(broken)
    broken.run_ended("j", "done", 0)
    broken.sample()


def test_a_raising_reader_does_not_end_the_thread(w):
    worked = threading.Event()
    calls = []

    def machine():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("boom")
        if len(calls) > 2:
            worked.set()          # so at least one sample was written
        return Machine(1.0, 8.0, 1, 2)

    sampler = Sampler(w.recorder(machine=machine), 0.01)
    w.root.mkdir(parents=True)
    assert sampler.daemon
    sampler.start()
    try:
        assert worked.wait(5)
        assert sampler.is_alive()
    finally:
        sampler.stop()
        sampler.join(5)
    assert not sampler.is_alive()
    assert w.samples()


def test_stop_interrupts_the_wait_between_samples(w):
    sampled = threading.Event()

    class Once:
        def sample(self):
            sampled.set()

    sampler = Sampler(Once(), 3600)
    sampler.start()
    assert sampled.wait(5)
    sampler.stop()
    sampler.join(5)
    assert not sampler.is_alive()


def in_thread(fn):
    t = threading.Thread(target=fn, daemon=True)
    t.start()
    return t


def returns_within_a_second(fn):
    t = in_thread(fn)
    t.join(1)
    return not t.is_alive()


@pytest.mark.parametrize("slow", ["machine", "trees", "gpus", "holders"])
def test_run_started_does_not_wait_for_a_slow_reader(w, slow):
    entered, release = threading.Event(), threading.Event()
    armed = []
    answers = {"machine": Machine(1.0, 8.0, 1, 2), "trees": {},
               "gpus": [dict(GPU)], "holders": []}

    def reader(*_):
        if armed:
            entered.set()
            release.wait(10)
        return answers[slow]

    rec = w.recorder(**{slow: reader})
    rec.open()
    start(rec, "a")
    armed.append(1)
    sampling = in_thread(rec.sample)
    try:
        assert entered.wait(5)
        assert returns_within_a_second(lambda: start(rec, "b", PID + 1))
        assert returns_within_a_second(
            lambda: rec.run_ended("b", "done", 0))
    finally:
        release.set()
        sampling.join(5)


@pytest.mark.parametrize("requeued", [False, True])
def test_a_run_ended_during_a_reading_gains_nothing(w, requeued):
    def gpus():
        if w.holding:
            w.holding = []
            rec.run_ended("j", "requeued" if requeued else "done", None)
            if requeued:
                w.t += 1
                start(rec, "j", PID + 1)
        return [dict(GPU)]

    rec = w.recorder(gpus=gpus, holders=lambda: [PID])
    rec.open()
    start(rec)
    w.tree = {PID: (15.0, 100)}
    w.holding = [PID]
    w.tick()
    assert returns_within_a_second(rec.sample)
    assert w.samples()[0]["jobs"] == []
    runs = w.json("active.json")["runs"]
    assert [r["n"] for r in runs] == ([0] if requeued else [])
    assert w.ends()[0]["n"] == 0


def test_null_recorder_does_nothing():
    rec = NullRecorder()
    rec.run_started("j", "p", "gpu", 1)
    rec.run_ended("j", "done", 0, at=1.0)
    rec.run_ended("j", "done", None)
    rec.sample()


def one_gpu_sample(w, holders):
    """One sample of a run whose holders() calls give `holders` in turn."""
    answers = iter(holders)

    def read():
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    rec = w.recorder(holders=read)
    rec.open()
    start(rec)
    w.tree = {PID: (15.0, 100)}
    w.tick()
    rec.sample()
    rec.run_ended("j", "done", 0)
    assert len(w.samples()) == 1
    e, = w.ends()
    assert e["n"] == 1
    return e


@pytest.mark.parametrize("before, after", [
    ([PID, 999], [PID]),        # a co-holder leaves during the GPU reading
    ([PID], [PID, None]),       # one arrives during it
    ([PID], []),                # the job itself lets go
    ([], [PID]),                # or takes the card
])
def test_a_holder_change_during_the_gpu_reading_gives_no_figures(
        w, before, after):
    e = one_gpu_sample(w, [before, after])
    assert (e["gpu_n"], e["gpu_alone_n"]) == (1, 0)
    assert [e[k] for k in ("util_avg", "util_peak", "vram_avg",
                           "vram_peak")] == [None] * 4


def test_holders_are_read_on_both_sides_of_the_gpu_reading(w):
    order = []
    rec = w.recorder(
        holders=lambda: order.append("holders") or [],
        gpus=lambda: order.append("gpus") or [dict(GPU)])
    rec.open()
    start(rec)
    del order[:]
    rec.sample()
    assert order == ["holders", "gpus", "holders"]


@pytest.mark.parametrize("holders", [
    [RuntimeError("before"), [PID]], [[PID], RuntimeError("after")]])
def test_a_failed_holders_call_credits_no_job(w, holders, caplog):
    e = one_gpu_sample(w, holders)
    assert (e["gpu_n"], e["gpu_alone_n"], e["util_avg"]) == (0, 0, None)
    assert [r.levelno for r in caplog.records] == [logging.ERROR]


def leftover(w):
    """A previous process that stopped with the run "old" open."""
    before = w.recorder()
    before.open()
    start(before, "old", 1)


def block(w):
    """Put a file where usage/ is, so nothing under it can be used."""
    aside = w.root.with_name("aside")
    w.root.rename(aside)
    w.root.write_text("")

    def unblock():
        w.root.unlink()
        aside.rename(w.root)

    return unblock


def outcomes(w):
    return [(e["job"], e["outcome"]) for e in w.ends()]


def test_a_failed_open_is_retried_by_sample(w, caplog):
    leftover(w)
    unblock = block(w)
    (w.root.with_name("aside") / "box.json").unlink()
    rec = w.recorder()
    w.tick()
    rec.open()
    w.tick()
    start(rec, "new")
    started = w.t
    w.tree = {PID: (15.0, 100)}
    w.tick()
    rec.sample()
    unblock()
    w.tick()
    rec.sample()
    assert w.json("box.json")["v"] == 1
    starts = {r["job"]: r["t0"] for r in w.lines("runs.jsonl")
              if r["ev"] == "start"}
    assert starts == {"old": T0, "new": started}
    assert outcomes(w) == [("old", "interrupted")]
    assert [r["job"] for r in w.json("active.json")["runs"]] == ["new"]
    rec.run_ended("new", "done", 0)
    w.tick()
    rec.sample()
    assert outcomes(w) == [("old", "interrupted"), ("new", "done")]
    assert w.ends()[-1]["n"] == 2
    assert [r.levelno for r in caplog.records] == [logging.ERROR]


def test_a_run_over_before_open_succeeds_is_still_recorded(w):
    leftover(w)
    unblock = block(w)
    rec = w.recorder()
    rec.open()
    start(rec, "new")
    rec.run_ended("new", "done", 0)
    unblock()
    rec.sample()
    assert [(r["ev"], r["job"]) for r in w.lines("runs.jsonl")
            if r["job"] == "new"] == [("start", "new"), ("end", "new")]
    assert sorted(outcomes(w)) == [("new", "done"), ("old", "interrupted")]


def test_a_start_before_the_retry_does_not_lose_the_leftovers(w):
    leftover(w)
    unblock = block(w)
    rec = w.recorder()
    rec.open()
    unblock()
    start(rec, "new")               # the disk is back, open not yet retried
    rec.sample()
    rec.sample()
    assert outcomes(w) == [("old", "interrupted")]
    assert [r["job"] for r in w.json("active.json")["runs"]] == ["new"]


@pytest.mark.parametrize("failing", ["second append", "active.json"])
def test_a_half_done_close_does_not_repeat_an_end_line(
        w, monkeypatch, failing):
    before = w.recorder()
    before.open()
    start(before, "a", 1)
    start(before, "b", 2)
    real_write, real_replace = os.write, os.replace
    ends, broken = [], [True]

    def write(fd, data):
        if b'"ev":"end"' in data:
            ends.append(1)
            if failing == "second append" and len(ends) == 2 and broken:
                raise OSError("disk full")
        return real_write(fd, data)

    def replace(src, dst):
        if (failing == "active.json" and broken
                and str(dst).endswith("active.json")):
            raise OSError("disk full")
        return real_replace(src, dst)

    monkeypatch.setattr("os.write", write)
    monkeypatch.setattr("os.replace", replace)
    rec = w.recorder()
    rec.open()
    broken.clear()
    rec.sample()
    rec.sample()
    rec.open()
    assert outcomes(w) == [("a", "interrupted"), ("b", "interrupted")]
    assert w.json("active.json")["runs"] == []


def test_one_error_while_only_part_of_open_keeps_failing(w, caplog):
    (w.root / "box.json").mkdir(parents=True)     # cannot be replaced
    rec = w.recorder()
    rec.open()
    rec.sample()
    rec.sample()
    assert len(w.samples()) == 2
    assert [r.levelno for r in caplog.records] == [logging.ERROR]
    (w.root / "box.json").rmdir()
    rec.sample()
    assert w.json("box.json")["v"] == 1


GPU_BOX = [{"uuid": "GPU-a", "name": "RTX", "vram_mb": 24000}]


def test_a_failed_gpu_query_at_restart_keeps_the_known_gpus(w):
    w.recorder().open()
    w.gpu_list = None
    rec = w.recorder()
    rec.open()
    assert w.json("box.json")["gpus"] == GPU_BOX
    rec.sample()
    assert w.samples()[0]["gpu"] == [{"util": None, "vram": None}]
    w.gpu_list = [dict(GPU, name="other")]
    rec.sample()
    assert w.json("box.json")["gpus"][0]["name"] == "other"


@pytest.mark.parametrize("gpus", ['"x"', "[1]", '[{"uuid":"a"}]'])
def test_an_invalid_old_gpu_list_is_not_kept(w, gpus):
    w.root.mkdir(parents=True)
    (w.root / "box.json").write_text('{"id":"abc","gpus":%s}' % gpus)
    w.gpu_list = None
    w.recorder().open()
    assert w.json("box.json")["gpus"] == []


def test_starting_a_job_that_is_still_open_closes_the_old_run(w):
    rec = w.recorder()
    rec.open()
    start(rec)
    w.tree = {PID: (15.0, 100)}
    w.tick()
    rec.sample()
    w.tick()
    start(rec, "j", PID + 1)
    assert [(r["ev"], r["run"]) for r in w.lines("runs.jsonl")] == [
        ("start", f"j@{int(T0 * 1000)}"), ("end", f"j@{int(T0 * 1000)}"),
        ("start", f"j@{int((T0 + 30) * 1000)}")]
    e, = w.ends()
    assert (e["outcome"], e["exit"], e["t1"], e["n"]) == (
        "interrupted", None, T0 + 15, 1)
    assert len(w.json("active.json")["runs"]) == 1


def test_cpu_over_a_tiny_interval_waits_for_the_next_sample(w):
    rec = w.recorder()
    rec.open()
    start(rec)
    w.tree = {PID: (0.04, 100)}
    w.tick(0.001)
    rec.sample()
    assert w.samples()[-1]["jobs"] == [
        {"run": f"j@{int(T0 * 1000)}", "cpu": None, "ram": 100}]
    w.tree = {PID: (30.0, 300)}
    w.tick(14.999)
    rec.sample()
    assert w.samples()[-1]["jobs"][0]["cpu"] == pytest.approx(2.0)
    rec.run_ended("j", "done", 0)
    e, = w.ends()
    assert (e["n"], e["ram_avg"]) == (2, 200)
    assert e["cpu_peak"] == pytest.approx(2.0)


def test_job_cpu_is_timed_next_to_the_tree_reading(w):
    def machine():
        w.m += 5                      # a slow reading before the trees
        return Machine(1.0, 8.0, 1, 2)

    rec = w.recorder(machine=machine)
    rec.open()
    start(rec)
    started = w.m
    w.tree = {PID: (30.0, 100)}
    w.m = started + 10
    rec.sample()
    assert w.samples()[0]["jobs"][0]["cpu"] == 2.0


def test_leftovers_wait_for_a_directory_that_appears_later(w, monkeypatch):
    leftover(w)
    aside = w.root.with_name("aside")
    w.root.rename(aside)
    real = Path.mkdir

    def mkdir(self, *a, **kw):
        if self == w.root:
            raise OSError("not mounted")
        return real(self, *a, **kw)

    monkeypatch.setattr(Path, "mkdir", mkdir)
    rec = w.recorder()
    rec.open()
    assert not w.root.exists()
    aside.rename(w.root)              # the late mount
    monkeypatch.setattr(Path, "mkdir", real)
    start(rec, "new")
    rec.sample()
    assert outcomes(w) == [("old", "interrupted")]


def test_a_line_that_cannot_be_serialised_does_not_block_the_others(w):
    rec = w.recorder()
    rec.open()
    rec.run_started("bad", object(), "gpu", 1)
    start(rec, "a")
    start(rec, "b", PID + 1)
    rec.run_ended("a", object(), 0)
    rec.run_ended("b", "done", 0)
    assert [(r["ev"], r["job"]) for r in w.lines("runs.jsonl")] == [
        ("start", "a"), ("start", "b"), ("end", "b")]
    assert w.json("active.json")["runs"] == []


def test_old_samples_are_pruned_even_when_writes_fail(w, monkeypatch):
    w.root.mkdir(parents=True)
    old = w.root / "samples-20000101.jsonl"
    old.write_text("")

    def full(fd, data):
        raise OSError("disk full")

    monkeypatch.setattr("os.write", full)
    w.recorder().sample()
    assert not old.exists()


def test_a_failed_prune_does_not_stop_samples(w, caplog):
    (w.root / "samples-20000101.jsonl").mkdir(parents=True)
    rec = w.recorder()
    rec.sample()
    rec.sample()
    assert len([s for p in w.root.glob("samples-2026*.jsonl")
                for s in w.lines(p.name)]) == 2
    assert [r.levelno for r in caplog.records] == [logging.ERROR]


@pytest.mark.parametrize("gpus_after", [[dict(GPU)], None])
def test_a_deleted_usage_directory_comes_back(w, gpus_after):
    rec = w.recorder()
    rec.open()
    before = w.json("box.json")
    start(rec)
    shutil.rmtree(w.root)
    w.gpu_list = gpus_after
    w.tick()
    rec.sample()
    assert w.json("box.json") == before
    assert len(w.samples()) == 1
    assert [r["job"] for r in w.json("active.json")["runs"]] == ["j"]


def test_a_box_json_read_error_never_replaces_the_id(w, monkeypatch, caplog):
    w.recorder().open()
    before = w.json("box.json")
    real = Path.read_bytes
    broken = [True]

    def read_bytes(self):
        if broken and self.name == "box.json":
            raise OSError(5, "I/O error")
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    rec = w.recorder()
    rec.open()
    rec.sample()
    assert json.loads((w.root / "box.json").read_text()) == before
    assert [r.levelno for r in caplog.records] == [logging.ERROR]
    broken.clear()
    w.tick()
    monkeypatch.setattr("socket.gethostname", lambda: "renamed")
    rec.sample()
    after = w.json("box.json")
    assert (after["id"], after["host"]) == (before["id"], "renamed")


def test_a_clock_stepped_back_does_not_end_a_run_before_it_started(w):
    rec = w.recorder()
    rec.open()
    start(rec)
    w.tick(-100)
    rec.run_ended("j", "done", 0)

    assert [(e["t0"], e["t1"]) for e in w.ends()] == [(T0, T0)]


@pytest.mark.parametrize("t", [{}, {"t": None}, {"t": "soon"},
                               {"t": float("nan")}, {"t": True}])
@pytest.mark.parametrize("own, expected", [
    ({"t1": T0 + 5}, T0 + 5), ({}, T0), ({"t1": None}, T0),
    ({"t1": "x"}, T0), ({"t1": float("inf")}, T0), ({"t1": T0 - 5}, T0)])
def test_a_leftover_without_a_usable_time_still_gets_an_end(w, t, own,
                                                            expected):
    w.root.mkdir(parents=True)
    (w.root / "active.json").write_text(json.dumps(
        {**t, "runs": [{"run": "j@1", "job": "j", "t0": T0, **own}]}))
    w.recorder().open()

    assert [e["t1"] for e in w.ends()] == [expected]


def test_a_leftover_is_not_ended_before_it_started(w):
    w.root.mkdir(parents=True)
    (w.root / "active.json").write_text(json.dumps(
        {"t": T0 - 100, "runs": [{"run": "j@1", "job": "j", "t0": T0}]}))
    w.recorder().open()

    assert [e["t1"] for e in w.ends()] == [T0]
