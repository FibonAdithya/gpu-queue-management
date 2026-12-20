import subprocess

from gpuqueue.remote.config import WakeConfig
from gpuqueue.remote.notify import notify_owner


def _runner(rc=0, exc=None):
    calls = []

    def run(argv, **kw):
        calls.append((argv, kw))
        if exc:
            raise exc
        return subprocess.CompletedProcess(argv, rc, "", "")
    return run, calls


def test_notify_cuts_and_cleans():
    # catches: a 5000-character message; control characters passed through
    run, calls = _runner()
    cfg = WakeConfig()
    assert notify_owner(cfg, "gpuq-add-project", "a\x00b\tc\nd\x1b" + "x" * 5000, run=run)
    argv, kw = calls[0]
    assert argv == cfg.notify_cmd + [cfg.notify_when, "gpuq-add-project"]
    msg = kw["input"]
    assert len(msg) == 4000 and msg.startswith("a b c\nd ")


def test_notify_failure_returns_false():
    # catches: an exception escaping; a non-zero exit counted as success
    cfg = WakeConfig()
    assert notify_owner(cfg, "n", "m", run=_runner(rc=1)[0]) is False
    assert notify_owner(cfg, "n", "m", run=_runner(exc=FileNotFoundError())[0]) is False
    assert notify_owner(cfg, "n", "m", run=_runner(exc=subprocess.TimeoutExpired("x", 1))[0]) is False


def test_notify_refuses_unsafe_name_or_when():
    # catches: a name or WHEN with a space or `;` reaching the remote shell string
    cfg = WakeConfig()
    for bad in ("a b", "a;rm -rf x", "", "x" * 65):
        run, calls = _runner()
        assert notify_owner(cfg, bad, "m", run=run) is False and calls == []
    run, calls = _runner()
    assert notify_owner(WakeConfig(notify_when="1m; id"), "ok", "m", run=run) is False
    assert calls == []


def test_notify_non_ascii_message_and_valueerror():
    # catches: dropping encoding="utf-8"/errors="replace"; ValueError escaping
    seen = {}

    def run(argv, **kw):
        seen.update(kw)
        kw["input"].encode("ascii", errors=kw.get("errors", "strict")) \
            if kw.get("encoding") is None else None
        return subprocess.CompletedProcess(argv, 0, "", "")
    cfg = WakeConfig()
    assert notify_owner(cfg, "n", "repo é日本 box", run=run) is True
    assert seen["encoding"] == "utf-8" and seen["errors"] == "replace"
    # a run that encodes strictly as ASCII, as the real call would under an ASCII locale
    def strict(argv, **kw):
        if kw.get("encoding") is None:
            kw["input"].encode("ascii")
        return subprocess.CompletedProcess(argv, 0, "", "")
    assert notify_owner(cfg, "n", "é", run=strict) is True

    def bad(argv, **kw):
        raise ValueError("x")
    assert notify_owner(cfg, "n", "m", run=bad) is False
