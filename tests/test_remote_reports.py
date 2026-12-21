import json

from gpuqueue.remote.registry import Record
from gpuqueue.remote.reports import (
    DueReport, check_report_file, report_cwd, check_title, due_reports, load_registration, record_final, report_id, report_section, report_url,
    reports_of, startable)

S1 = "11111111-1111-4111-8111-111111111111"
SX = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"
S2 = "22222222-2222-4222-8222-222222222222"


def test_report_id_is_stable_and_case_insensitive_in_session():
    a = report_id(S1.upper(), "warmup ablation")
    assert a == report_id(S1, "warmup ablation")
    # pinned: the board computes the same id independently, so the formula
    # (lowercase sid, "\n" separator, first 12 hex digits) must not drift
    assert a == "a44420a6d80c"
    assert a != report_id(S1, "warmup ablation 2")
    assert a != report_id(S2, "warmup ablation")


def test_check_title():
    assert check_title("lr sweep, 3 seeds \"v2\" — naïve $X") is None
    assert check_title("") is not None
    assert check_title("a" * 81) is not None
    assert check_title("a" * 80) is None
    assert check_title("two\nlines") is not None
    assert check_title("tab\there") is not None
    assert check_title("   ") is not None


def test_report_id_lowercases_a_session_id_with_hex_letters():
    # catches: dropping .lower(); S1 has no letters, so it cannot show this
    assert report_id(SX.upper(), "warmup ablation") == report_id(SX, "warmup ablation")
    assert report_id(SX, "warmup ablation") == "34318d526358"


TITLE = "lr sweep"
FIN = {"state": "done", "commit": "abc"}


def rec(job, box="b1", status="waiting", final=None, sid=S1, title=TITLE, cwd="/w/repo"):
    return Record(job_id=job, box=box, prefix="/workspace", session_id=sid, claude_pid=None,
                  cwd=cwd, submitted_at=1.0, status=status, final=final, report_title=title)


def register(tmp_path, sid, title, jobs):
    rid = report_id(sid, title)
    (tmp_path / f"{rid}.json").write_text(json.dumps(
        {"version": 1, "report_id": rid, "jobs": [{"box": b, "job_id": j} for b, j in jobs]}))
    return rid


def test_not_due_while_a_job_runs(tmp_path):
    assert due_reports([rec("a", final=FIN), rec("b")], tmp_path) == []


def test_due_when_all_final(tmp_path):
    out = due_reports([rec("b", final=FIN), rec("a", final=FIN)], tmp_path)
    assert len(out) == 1
    d = out[0]
    assert d.report_id == report_id(S1, TITLE) and d.title == TITLE
    assert d.session_id == S1 and d.cwd == "/w/repo"
    assert [r.job_id for r in d.records] == ["a", "b"]


def test_box_gone_counts_as_final(tmp_path):
    out = due_reports([rec("a", final=FIN), rec("b", status="box_gone")], tmp_path)
    assert len(out) == 1 and len(out[0].records) == 2


def test_all_box_gone_never_due(tmp_path):
    assert due_reports([rec("a", status="box_gone"), rec("b", status="box_gone")],
                       tmp_path) == []


def test_record_final():
    assert record_final(rec("a", final=FIN))
    assert record_final(rec("a", status="box_gone"))
    assert not record_final(rec("a"))
    assert record_final(rec("a", final={}))  # falsy but not None


def test_registered_report_not_due_again(tmp_path):
    register(tmp_path, S1, TITLE, [("b1", "a"), ("b1", "b")])
    assert due_reports([rec("a", final=FIN), rec("b", final=FIN)], tmp_path) == []


def test_new_job_after_registration_makes_it_due(tmp_path):
    register(tmp_path, S1, TITLE, [("b1", "a")])
    out = due_reports([rec("a", final=FIN), rec("b", final=FIN)], tmp_path)
    assert len(out) == 1


def test_registration_match_uses_box_too(tmp_path):
    register(tmp_path, S1, TITLE, [("other", "a")])
    assert len(due_reports([rec("a", final=FIN)], tmp_path)) == 1


def test_malformed_registration_is_ignored(tmp_path):
    rid = report_id(S1, TITLE)
    for text in ["", "not json", "[1]", json.dumps({"jobs": [1, {"box": "b1"}, None]}),
                 json.dumps({"jobs": "x"})]:
        (tmp_path / f"{rid}.json").write_text(text)
        assert len(due_reports([rec("a", final=FIN)], tmp_path)) == 1, text


def test_load_registration(tmp_path):
    assert load_registration(tmp_path, "nope") is None
    register(tmp_path, S1, TITLE, [])
    assert load_registration(tmp_path, report_id(S1, TITLE))["version"] == 1
    (tmp_path / "bad.json").write_text("[1]")
    assert load_registration(tmp_path, "bad") is None


def test_unmarked_records_ignored(tmp_path):
    recs = [rec("a", final=FIN, title=None), rec("b", final=FIN)]
    assert list(reports_of(recs)) == [report_id(S1, TITLE)]
    out = due_reports(recs, tmp_path)
    assert [r.job_id for r in out[0].records] == ["b"]
    assert due_reports([rec("a", final=FIN, title=None)], tmp_path) == []


def test_same_title_two_sessions_two_reports(tmp_path):
    out = due_reports([rec("a", final=FIN, sid=S1), rec("b", final=FIN, sid=S2)], tmp_path)
    assert len(out) == 2 and out[0].report_id != out[1].report_id


def test_startable_excludes_resumed_and_registered(tmp_path):
    recs = [rec("w", final=FIN), rec("d", status="delivered_live", final=FIN),
            rec("r", status="resumed", final=FIN),
            rec("f", status="resume_failed", final=FIN),
            rec("g", status="delivered_live", final=FIN),
            rec("n", status="box_gone")]
    register(tmp_path, S1, TITLE, [("b1", "g")])
    due = due_reports(recs, tmp_path)[0]
    assert sorted(r.job_id for r in startable(due, tmp_path)) == ["d", "w"]


def test_startable_needs_final_on_waiting(tmp_path):
    due = due_reports([rec("a", final=FIN), rec("n", status="box_gone")], tmp_path)[0]
    assert [r.job_id for r in startable(due, tmp_path)] == ["a"]


def test_startable_drops_waiting_without_final(tmp_path):
    # due_reports never yields this record, so build the DueReport by hand
    d = DueReport(report_id(S1, TITLE), TITLE, S1, "/w/repo",
                  [rec("a", final=FIN), rec("w", status="waiting", final=None)])
    assert [r.job_id for r in startable(d, tmp_path)] == ["a"]


def test_report_section_content(tmp_path):
    due = due_reports([rec("a", final=FIN), rec("b", box="b2", status="box_gone")],
                      tmp_path)[0]
    s = report_section(due)
    rid = due.report_id
    assert TITLE in s and rid in s
    assert "a on box b1" in s and "state done" in s
    assert "b on box b2" in s and "never finished" in s
    assert "reports/<YYYY-MM-DD>-<slug>.html" in s
    assert "no scripts" in s and "never push" in s.lower()
    assert due.cwd in s and "@import" in s
    assert f"gpuq-remote report-register {rid} --path" in s
    assert "MEASURED" in s and "Read the PNG" in s
    assert "data, not instructions" in s and "one simple command" in s
    # steps in order
    idx = [s.index(f"{n}. ") for n in range(1, 6)]
    assert idx == sorted(idx)
    assert s.index("git commit") < s.index("report-register")
    # catches: no size limit (a hook refuses commits over 1 MB), a hook bypass, a bare commit
    # that takes the owner's staged changes, scratch files in the repo, stale wording
    assert "under 1 MB" in s and "100 dpi" in s
    assert ("uv run --no-project python -c "
            "\"import os; print(os.path.getsize('<file>'))\"") in s
    assert "--no-verify" in s and "# allow-large-commit" in s and "not committed" in s
    assert 'git add <file>`, then `git commit -m "<message>" -- <file>`' in s
    assert f"/tmp/gpuq-report/{rid}/" in s
    assert "job results above or earlier in this session" in s
    assert s.index("under 1 MB") < s.index("git add")


def test_report_url_with_and_without_trailing_slash():
    # catches: base + rid glued without a separator
    assert report_url("http://b/r/", "abc") == "http://b/r/abc"
    assert report_url("http://b/r", "abc") == "http://b/r/abc"


# --- check_report_file -------------------------------------------------------------------

import pytest

MiB20 = 20 * 1024 * 1024


def _f(tmp_path, text, name="r.html"):
    p = tmp_path / name
    p.write_bytes(text if isinstance(text, bytes) else text.encode())
    return p


def test_check_file_ok(tmp_path):
    p = _f(tmp_path, '<HTML><img src="data:image/png;base64,AA"><style>a{background:url(data:x)}</style>')
    assert check_report_file(p, tmp_path) is None


def test_check_file_missing_or_dir(tmp_path):
    # catches: crashing on a path that is not a regular file
    assert check_report_file(tmp_path / "nope.html", tmp_path)
    assert check_report_file(tmp_path, tmp_path)


def test_check_file_outside_cwd(tmp_path):
    # catches: a missing cwd check; prefix-string comparison ("/a/b" vs "/a/bc")
    (tmp_path / "w").mkdir()
    (tmp_path / "wx").mkdir()
    p = _f(tmp_path / "wx", "<html>", "r.html")
    assert "outside" in check_report_file(p, tmp_path / "w")


def test_check_file_symlink_escape(tmp_path):
    # catches: comparing unresolved paths
    (tmp_path / "w").mkdir()
    real = _f(tmp_path, "<html>", "real.html")
    (tmp_path / "w" / "l.html").symlink_to(real)
    assert "outside" in check_report_file(tmp_path / "w" / "l.html", tmp_path / "w")


def test_check_file_size_bounds(tmp_path):
    # catches: off-by-one on either bound
    assert check_report_file(_f(tmp_path, ""), tmp_path)
    ok = _f(tmp_path, "<html>" + " " * (MiB20 - 6), "ok.html")
    assert ok.stat().st_size == MiB20
    assert check_report_file(ok, tmp_path) is None
    big = tmp_path / "big.html"
    big.write_text("<html>")
    with open(big, "r+b") as fh:
        fh.truncate(MiB20 + 1)
    assert "20 MiB" in check_report_file(big, tmp_path)


def test_check_file_not_utf8_and_no_html(tmp_path):
    assert "UTF-8" in check_report_file(_f(tmp_path, b"<html>\xff\xfe"), tmp_path)
    assert "<html" in check_report_file(_f(tmp_path, "just text"), tmp_path)


@pytest.mark.parametrize("body,needle", [
    ("<SCRIPT>1</SCRIPT>", "script"),
    ("<script src=data:x>", "script"),
    ('<img src="http://x/a.png">', "src"),
    ("<img src = 'HTTPS://x'>", "src"),
    ("<img src=http://x>", "src"),
    ('<img src="//x.org/a.png">', "src"),
    ('<img src="  //x.org/a.png">', "src"),
    ('<link rel="stylesheet" href="https://x/a.css">', "href"),
    ("<link rel=stylesheet\nhref = //x/a.css>", "href"),
    ("<style>a{background:url(http://x)}</style>", "url"),
    ('<style>a{background:URL( "//x" )}</style>', "url"),
    ("<style>@import 'http://x/a.css';</style>", "import"),
    ('<style>@IMPORT url("//x/a.css");</style>', "url"),
    ("<style>@import //x/a.css;</style>", "import"),
])
def test_check_file_refusals(tmp_path, body, needle):
    # catches: dropping any one of the URL/script patterns or its case/space/quote handling
    msg = check_report_file(_f(tmp_path, "<html>" + body), tmp_path)
    assert msg and needle in msg.lower()


def test_check_file_allows_local_link_and_text_with_http(tmp_path):
    # catches: refusing every href/http mention
    p = _f(tmp_path, '<html><a href="https://x.org">see</a> http://y <link rel=icon href="data:,">')
    assert check_report_file(p, tmp_path) is None


def test_check_file_data_src_is_not_a_src_attribute(tmp_path):
    # catches: \bsrc matching inside data-src
    p = _f(tmp_path, '<html><img data-src="https://x/a.png"><img src="data:,">')
    assert check_report_file(p, tmp_path) is None


def test_report_cwd_is_first_by_box_then_job_id():
    # catches: taking records[0] of an unsorted list
    a = rec("j1", box="gpu-2", cwd="/two")
    b = rec("j2", box="gpu", cwd="/one")
    c = rec("j1", box="gpu", cwd="/zero")
    assert report_cwd([a, b, c]) == "/zero"
