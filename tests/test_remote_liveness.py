import json
from pathlib import Path

from gpuqueue.remote.liveness import proc_start, session_alive

SID = "26b4c2ed-5e1a-4bae-a754-80ed46a819e1"


def _stat(proc_root: Path, pid: int, start: str, comm: str = "claude") -> None:
    d = proc_root / str(pid)
    d.mkdir(parents=True, exist_ok=True)
    # fields 3..21 after the comm: state + 18 more, then starttime is field 22
    rest = ["S"] + ["1"] * 18 + [start] + ["0"] * 5
    (d / "stat").write_text(f"{pid} ({comm}) " + " ".join(rest) + "\n")


def _session(sessions: Path, pid: int, start, sid: str = SID) -> None:
    sessions.mkdir(parents=True, exist_ok=True)
    (sessions / f"{pid}.json").write_text(
        json.dumps({"pid": pid, "sessionId": sid, "procStart": start, "kind": "bg"}))


def test_alive_when_pid_and_start_match(tmp_path):
    # catches: comparing procStart as int vs str
    _stat(tmp_path / "proc", 10, "109995744")
    _session(tmp_path / "s", 10, "109995744")
    assert session_alive(SID, tmp_path / "s", tmp_path / "proc") is True


def test_alive_with_upper_case_id(tmp_path):
    # catches: case-sensitive sessionId comparison
    _stat(tmp_path / "proc", 10, "5")
    _session(tmp_path / "s", 10, "5", sid=SID.upper())
    assert session_alive(SID, tmp_path / "s", tmp_path / "proc") is True


def test_dead_when_pid_reused(tmp_path):
    # catches: pid-only check
    _stat(tmp_path / "proc", 10, "999")
    _session(tmp_path / "s", 10, "109995744")
    assert session_alive(SID, tmp_path / "s", tmp_path / "proc") is False


def test_dead_when_no_proc_entry(tmp_path):
    (tmp_path / "proc").mkdir()
    _session(tmp_path / "s", 10, "5")
    assert session_alive(SID, tmp_path / "s", tmp_path / "proc") is False


def test_alive_under_a_different_pid(tmp_path):
    # catches: only looking at the first pid recorded for the session
    _stat(tmp_path / "proc", 10, "1")
    _stat(tmp_path / "proc", 20, "2")
    _session(tmp_path / "s", 10, "7")  # stale, mismatched
    _session(tmp_path / "s", 20, "2")
    assert session_alive(SID, tmp_path / "s", tmp_path / "proc") is True


def test_other_session_id_is_not_alive(tmp_path):
    # catches: ignoring sessionId
    _stat(tmp_path / "proc", 10, "5")
    _session(tmp_path / "s", 10, "5", sid="other")
    assert session_alive(SID, tmp_path / "s", tmp_path / "proc") is False


def test_comm_with_spaces_and_parens(tmp_path):
    # catches: splitting the stat line on whitespace without cutting at the last ')'
    d = tmp_path / "proc" / "123"
    d.mkdir(parents=True)
    rest = ["S"] + ["1"] * 18 + ["424242"] + ["0"] * 5
    (d / "stat").write_text("123 (a) b (c)) " + " ".join(rest) + "\n")
    assert proc_start(123, tmp_path / "proc") == "424242"


def test_proc_start_missing_is_none(tmp_path):
    # catches: raising on a missing process
    assert proc_start(1, tmp_path) is None


def test_unreadable_or_corrupt_session_file_ignored(tmp_path):
    # catches: an exception escaping on a half-written session file
    s = tmp_path / "s"
    s.mkdir()
    (s / "1.json").write_text("{not json")
    (s / "2.json").write_text("[]")
    (s / "3.json").write_bytes(b"\xff\xfe")
    (s / "4.json").mkdir()
    _stat(tmp_path / "proc", 10, "5")
    _session(s, 10, "5")
    assert session_alive(SID, s, tmp_path / "proc") is True
    assert session_alive(SID, tmp_path / "nonexistent", tmp_path / "proc") is False
