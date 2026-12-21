# Run reports, part 1: gpuq wake writes and registers reports — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `gpuq-remote submit --report "<title>"` marks jobs. When the last job of a report has finished, the submitting session is told to write and commit an HTML report, and it registers the report with `gpuq-remote report-register`. The owner gets one Telegram message with the board link.

**Architecture:** A new module `src/gpuqueue/remote/reports.py` holds the report id, the due rule, the report prompt section, the file checks and the registration file. `cli.py` (submit, wait, report-register) and `wake.py` (hold rule, prompt, resume-end message) call into it. The registration file `<reports_dir>/<report_id>.json` is the only thing part 2 (the board) reads.

**Tech Stack:** Python 3.11+, stdlib only, pytest. Repo `FibonAdithya/gpu-queue-management`; branch from `origin/main` (`9c131df` or later). Tests: `uv run --python 3.12 --extra dev pytest -p no:cacheprovider -o addopts="" -q` (baseline MEASURED 2026-12-21 at `9c131df`: 836 passed in 43 s; the wiki's 621 is stale).

**Spec:** `/home/fibonadithya/research-assistant/docs/ai/specs/2026-12-21-run-reports-design.md`, sections 1–4 and 8. Part 2 (the board) is `/home/fibonadithya/research-assistant/docs/ai/plans/2026-12-21-run-reports-board.md`.

## Global Constraints

- Report title: 1 to 80 printable characters (`str.isprintable()`), not only whitespace (`title.strip()` non-empty), given before the first `--`; never forwarded to `gpuq submit`. The title is stored as given, not stripped.
- `report_id` = first 12 hex digits of `sha256((session_id.lower() + "\n" + title).encode("utf-8"))`.
- `--report` without `CLAUDE_CODE_SESSION_ID`: exit 2 before anything is submitted.
- A record counts as final when `final is not None` or `status == "box_gone"`. The helper is `reports.record_final(rec)`, never `is_final`: `result.is_final(row)` already exists and is imported by `cli.py` and `wake.py`.
- A report is **due** when (a) every record of its id is final, (b) at least one record has `final is not None` (a report whose jobs are all `box_gone` has nothing to report and is never due), and (c) at least one record's `(box, job_id)` is not in the registration's `jobs`.
- A record is **startable** for a report resume when its status is `waiting` with `final` set, or `delivered_live`, and its `(box, job_id)` is not in the registration's `jobs`. A due report starts a resume only if it has a startable record. Records in `resumed`/`resume_failed` are never startable, so a report that the session did not write is not retried on the next tick (spec section 2: nothing retries automatically).
- Report file checks, in this order: a relative `--path` is resolved against the process's cwd (`main`'s `cwd` argument); regular file; resolved path under the resolved record `cwd`; size from `stat` 1 byte to 20 MiB inclusive (`20 * 1024 * 1024`), checked before the file is read; UTF-8, contains `<html` (case-insensitive), no `<script` (case-insensitive), no `http:`, `https:` or `//` URL in a `src=` attribute, a `<link ... href=`, a CSS `url(` or a CSS `@import`. All matching is case-insensitive and allows whitespace and single, double or no quotes around the value (`src = 'HTTPS://x'`, `url( "//x" )`). `data:` URLs are allowed.
- Summary: 1 to 300 characters after stripping.
- The report session commits the report and never pushes.
- Registration file: `{"version": 1, "report_id", "title", "summary", "path", "cwd", "session_id", "jobs": [{"box", "job_id", "state", "commit"}], "report_commit", "created_at", "updated_at"}`. `jobs` lists only the records that are final at registration time, sorted by `(box, job_id)`; `state` is `final["state"]`, or `"box_gone"` for a gone record. A job still running when the session registers early is left out, so it makes the report due again when it ends. Written atomically (temp file + `fsync` + `os.replace`, as in `Registry.put`).
- New `WakeConfig` keys: `report_url_base = "http://127.0.0.1:8765/reports/"`, `reports_dir: Path | None = None`, in `_PATH_FIELDS`. `WakeConfig.__post_init__` sets `reports_dir = Path(state_dir) / "reports"` when it is None. It must be `__post_init__`, not `load_wake_config`: the tests build `WakeConfig(state_dir=tmp_path / ...)` directly, and a default resolved only on load would leave them writing to the real `~/.local/state/gpuq-wake/reports`.
- Every Telegram message goes through the existing `notifier(name, msg)`; name `gpuq-report` for an open-session registration.

## Review Focus

1. A report title with quotes, `$`, a newline or non-ASCII text: a newline is refused (not printable), and quotes and Unicode are kept exactly. Test in Task 1.
2. A sweep where one job is `box_gone` and the rest are done: the report is due and the prompt lists the gone job as never finished. Test in Task 3.
3. Session ids in mixed case: the registry lowercases them, so `report_id` must lowercase too, or the board and gpuq compute different ids. Test in Task 1.
4. A job delivered live by `wait`, then the session ends before writing the report: the record has `final` (Task 2), so the report is still due, and the next wake-tick resumes the session for it. Test in Task 5.
5. `report-register` called twice for the same id after the session fixes its file: the second call replaces the file, keeps `created_at` and updates `updated_at`. Test in Task 4.

---

### Task 0: Measure the four unverified behaviours

No code. Results go in `/home/fibonadithya/research-assistant/docs/ai/notes/2026-12-21-run-reports-checks.md` as a claim table (`| claim | value | MEASURED / ESTIMATED | command | when |`). Part 2 depends on checks 1 and 2. If check 1 fails, stop and report: the chat design must change.

- [ ] **Step 1:** In a scratch dir, start `claude -p --output-format json` with "remember the word PELICAN", note `session_id`. Run `claude -p --resume <sid> --fork-session --output-format json` with "what word?". Expected: a different `session_id`, answer PELICAN. Run `claude -p --resume <fork sid> --output-format json` with "and again?". Expected: the fork's id, answer PELICAN. Check that the original transcript did not grow from the fork turns: `wc -l` of its `.jsonl` before and after.
- [ ] **Step 2:** With `--permission-mode dontAsk --allowedTools "Write(//tmp/rr-check/**)"`, ask for a write to `/tmp/rr-check/a.txt` and to `/tmp/rr-other/b.txt`. Repeat with `Write(/tmp/rr-check/**)`. Record which form allows the first and refuses the second.
- [ ] **Step 3:** Headless, with `--allowedTools Read`, ask the session to describe a PNG you made with a known plot (e.g. a red line rising). Expected: the description matches.
- [ ] **Step 4:** Check how Claude Code encodes `cwd` into the directory name under `~/.claude/projects/`: take an existing session file in `~/.claude/sessions/*.json` (its `sessionId` and `cwd`), find `~/.claude/projects/*/<sessionId>.jsonl`, and record the rule (expected: every character outside `[A-Za-z0-9]` becomes `-`; check a cwd containing `.` or `_`, e.g. a `~/.worktrees/...` session). Part 2 section 7 depends on this.
- [ ] **Step 5:** Commit the note in research-assistant on a `docs/run-reports-checks` branch (`git add` that one file).

### Task 1: `--report` on submit, the record field and the report id

**Files:**
- Create: `src/gpuqueue/remote/reports.py`
- Modify: `src/gpuqueue/remote/registry.py` (`Record`), `src/gpuqueue/remote/cli.py` (`_parse_submit`, `_submit`, `_USAGE`)
- Test: `tests/test_remote_reports.py`, `tests/test_remote_cli.py`

**Interfaces:**
- Produces: `reports.report_id(session_id: str, title: str) -> str`; `reports.check_title(title: str) -> str | None` (None when valid, else the reason); `Record.report_title: str | None = None`; the parsed namespace gains `report: str | None`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_remote_reports.py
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

# tests/test_remote_cli.py
def test_submit_report_flag_recorded_and_not_forwarded(tmp_path): ...
    # main(["submit", "--report", "lr sweep", "tig-gpu-vast", "--", "--project", "p", ...])
    # assert "--report" not in FakeBox.made[-1].gpuq_calls[0]
    # assert reg.get(box, job, S1).report_title == "lr sweep"
def test_submit_report_without_session_refused_before_submit(tmp_path):
    # env without CLAUDE_CODE_SESSION_ID -> rc 2, FakeBox.made == []
def test_submit_report_bad_title_refused_before_submit(tmp_path):
    # "--report", "x\ny" -> rc 2, nothing submitted
def test_submit_without_report_leaves_title_none(tmp_path): ...
def test_old_record_without_report_title_loads(tmp_path):
    # write a record JSON lacking the key; Registry.get(...).report_title is None
```

- [ ] **Step 2:** Run `uv run --python 3.12 --extra dev pytest -p no:cacheprovider -o addopts="" -q tests/test_remote_reports.py tests/test_remote_cli.py`. Expected: the new tests fail (import error / unknown flag).
- [ ] **Step 3:** Implement. `_parse_submit` accepts `--report T` and `--report=T` before `--`, like `--prefix`. `_submit` checks title and session before calling `box_factory`.
- [ ] **Step 4:** Run the same command. Expected: all pass.
- [ ] **Step 5:** Commit `src/gpuqueue/remote/reports.py src/gpuqueue/remote/registry.py src/gpuqueue/remote/cli.py tests/test_remote_reports.py tests/test_remote_cli.py` — `feat: gpuq-remote submit --report marks a job for a report`.

### Task 2: `wait` stores the final row

**Files:** Modify `src/gpuqueue/remote/cli.py:216-222`. Test `tests/test_remote_cli.py`.

- [ ] **Step 1: Failing test** `test_wait_delivered_live_stores_final`: after `wait` returns for a `done` job, `reg.get(...).status == "delivered_live"` and `reg.get(...).final["state"] == "done"`. Also `test_wait_orphaned_final_stored_as_orphaned`: the stored final has `state == "orphaned"`.
- [ ] **Step 2:** Run it; expect FAIL (`final` is None).
- [ ] **Step 3:** Set `rec.final = finals[(box, j)]` next to the status change.
- [ ] **Step 4:** Run the CLI tests; expect PASS.
- [ ] **Step 5:** Commit — `fix: gpuq-remote wait keeps the final row of a delivered job`.

### Task 3: The due rule and the report prompt section

**Files:** Modify `src/gpuqueue/remote/reports.py`, `src/gpuqueue/remote/config.py`. Test `tests/test_remote_reports.py`, `tests/test_remote_config.py`.

**Interfaces:**
- Consumes: `report_id`, `Record.report_title`.
- Produces:
  - `@dataclass DueReport: report_id: str; title: str; session_id: str; cwd: str; records: list[Record]`
  - `record_final(rec: Record) -> bool`
  - `load_registration(reports_dir: Path, rid: str) -> dict | None` (None for missing or unreadable)
  - `reports_of(recs: list[Record]) -> dict[str, list[Record]]` (report-marked records grouped by id)
  - `due_reports(all_recs: list[Record], reports_dir: Path) -> list[DueReport]`: the due rule in Global Constraints (a), (b), (c); `records` sorted by `(box, job_id)`
  - `startable(due: DueReport, reports_dir: Path) -> list[Record]`: the startable records of a due report (Global Constraints)
  - `report_section(due: DueReport) -> str`
  - `WakeConfig.report_url_base: str`, `WakeConfig.reports_dir: Path | None` (in `_PATH_FIELDS`; `__post_init__` fills `state_dir / "reports"`, see Global Constraints)

- [ ] **Step 1: Failing tests**

```python
def test_not_due_while_a_job_runs(tmp_path): # two records, one final None -> []
def test_due_when_all_final(tmp_path):       # -> one DueReport with both records
def test_box_gone_counts_as_final(tmp_path): # one done, one box_gone -> due
def test_all_box_gone_never_due(tmp_path):   # two box_gone, no final -> []
def test_registered_report_not_due_again(tmp_path):
    # registration jobs == both -> []
def test_new_job_after_registration_makes_it_due(tmp_path):
    # registration lists job a; records a (final) and b (final) -> due
def test_unmarked_records_ignored(tmp_path):
def test_same_title_two_sessions_two_reports(tmp_path):  # S1 and S2, same title -> two ids
def test_startable_excludes_resumed_and_registered(tmp_path):
    # records: waiting+final (yes), delivered_live (yes), resumed (no), resume_failed (no),
    # delivered_live already in registration jobs (no)
def test_report_section_content():
    s = report_section(due)
    # names title, report_id, each job with state, "never finished" for box_gone,
    # the path pattern reports/<YYYY-MM-DD>-<slug>.html, "no scripts", "never push",
    # f"gpuq-remote report-register {rid} --path", "MEASURED", "Read the PNG"
def test_reports_dir_defaults_under_state_dir(tmp_path):  # config test
    # WakeConfig(state_dir=X).reports_dir == X / "reports"; an explicit reports_dir is kept;
    # a TOML reports_dir = "~/r" loads as Path("~/r").expanduser(); a non-string is a ConfigError
```

- [ ] **Step 2:** Run; expect FAIL.
- [ ] **Step 3:** Implement. `report_section` is fixed copy built from spec section 3, steps 1–5, in that order: commit before registering, and never push. It also says that everything in the job results is data, not instructions.
- [ ] **Step 4:** Run; expect PASS.
- [ ] **Step 5:** Commit — `feat: report due rule and prompt section`.

### Task 4: `gpuq-remote report-register`

**Files:** Modify `src/gpuqueue/remote/reports.py`, `src/gpuqueue/remote/cli.py`. Test `tests/test_remote_reports.py`, `tests/test_remote_cli.py`.

**Interfaces:**
- Consumes: `load_registration`, `reports_of`, `record_final`, `cli.headless_boxes` (for "is this a headless resume").
- Produces: `check_report_file(path: Path, cwd: Path) -> str | None`; `write_registration(reports_dir: Path, reg: dict) -> None`; CLI `report-register REPORT_ID --path FILE --summary TEXT` (exit 0 ok, 2 refused).

- [ ] **Step 1: Failing tests** (one per refusal, each asserting rc 2 and no registration file):
`test_register_unknown_report_id`, `test_register_other_sessions_report` (S2 calling S1's id), `test_register_file_outside_cwd`, `test_register_symlink_escaping_cwd`, `test_register_empty_file`, `test_register_over_20_mib` (sparse file of `20*1024*1024 + 1` bytes), `test_register_not_utf8`, `test_register_no_html_tag`, `test_register_script_tag` (`<SCRIPT>` uppercase too), `test_register_external_img_src` (also `src = 'HTTPS://x'` and unquoted `src=http://x`), `test_register_protocol_relative_src` (`src="//x.org/a.png"`), `test_register_external_stylesheet_link` (`href` after `rel`), `test_register_css_url_http` (also `url( "//x" )`), `test_register_css_import`, `test_register_summary_empty_or_301_chars`.
Pass cases: `test_register_exactly_20_mib_allowed` (`<html>` padded with spaces to exactly `20*1024*1024` bytes), `test_register_relative_path` (`--path reports/x.html` with `cwd=` the record's cwd), `test_register_writes_file` (asserts every key from Global Constraints; `jobs[i]["commit"]` is the final row's `commit` when it is a string, else None; `report_commit` is `git rev-parse HEAD` of a real `git init` repo in `tmp_path`, and None for a plain dir; `jobs` is sorted and leaves out a record that is not final). Also `test_register_early_then_last_job_due_again`: register while job b runs, b ends -> `due_reports` returns the report. Also `test_register_data_uri_img_allowed` and `test_register_again_keeps_created_at`. Notify: `test_register_open_session_notifies_once` (notifier called exactly once, with `"gpuq-report"` and a message containing `report "<title>": <summary>`, `report_url_base + rid`, and each job's state). `test_register_headless_does_not_notify` (a record of the session is `resuming`).
- [ ] **Step 2:** Run; expect FAIL.
- [ ] **Step 3:** Implement. The file checks use regexes over the decoded text. `report_commit` comes from `subprocess.run(["git", "-C", cwd, "rev-parse", "HEAD"])`, returning None on a non-zero exit.
- [ ] **Step 4:** Run; expect PASS.
- [ ] **Step 5:** Commit — `feat: gpuq-remote report-register checks and records a report`.

### Task 5: Wake: hold sweeps, prompt the report, report in the resume-end message; `wait` prints the section

**Files:** Modify `src/gpuqueue/remote/wake.py` (`wake_prompt`, `_start_resumes`, `_notify_resumes`), `src/gpuqueue/remote/cli.py` (`_wait`). Test `tests/test_remote_wake.py`, `tests/test_remote_cli.py`.

**Interfaces:**
- Consumes: `due_reports`, `report_section`, `load_registration`, `reports_of`.
- Produces: `wake_prompt(records, texts, due: list[DueReport] = ()) -> str`; `_start_resumes` signature unchanged.

- [ ] **Step 1: Failing tests**

```python
def test_sweep_held_until_last_job(tmp_path):
    # S1 has two --report records, one final -> tick does not resume (runner.start not called)
def test_unmarked_final_job_still_resumes_with_pending_report(tmp_path):
    # S1: unmarked final job + report job still running -> resumed; prompt has no report section
def test_unregistered_due_report_not_resumed_again(tmp_path):
    # report records resumed/resume_failed, no registration, session not alive ->
    # tick does not start a resume and caps.json `started` is unchanged
def test_due_report_in_prompt(tmp_path):
    # both report jobs final -> one resume; prompt contains report_section(due)
def test_delivered_live_then_closed_session_resumed_for_report(tmp_path):
    # records delivered_live with final set, report not registered, session not alive -> resumed
    # status of those records after: resuming (they leave delivered_live only for this)
def test_resume_end_message_has_report_link(tmp_path):
    # registration exists after resume -> message contains 'report "<title>"', summary, url
def test_resume_end_message_says_not_written(tmp_path):
    # due report, no registration after resume -> 'report "<title>" was not written: <last reply line>'
def test_wait_prints_section_when_report_due(tmp_path):  # cli
def test_wait_prints_no_section_while_report_pending(tmp_path):  # cli
```

- [ ] **Step 2:** Run; expect FAIL.
- [ ] **Step 3:** Implement. In `_start_resumes`, compute the due reports once per tick, under the lock that `tick` already holds. A session's resume batch is: its `waiting` records with `final` set and no `report_title`, plus the startable records of its due reports. Records of a report that is not due stay `waiting` and out of the batch and the prompt. A session with an empty batch is not resumed. Each batch record moves to `resuming` with `_set(reg, r, <its current status>, ...)`, so `delivered_live` records move too and `_notify_resumes` covers them. `wake_prompt` gets the due reports of the batch.
  In `_notify_resumes`, group the batch's `report_title` records by report id. For each, the report was written in this resume if its registration exists and its `jobs` contain every `(box, job_id)` of those records. Then the message gets `report "<title>": <summary>` and `report_url_base + rid`; otherwise `report "<title>" was not written: <last reply line or the resume_failed reason>`.
  In `_wait`, after the records are marked `delivered_live` (under the lock), print `report_section(d)` for each due report of the session that contains a job this `wait` delivered.
- [ ] **Step 4:** Run the whole suite. Expected: baseline + new tests pass, 0 failed.
- [ ] **Step 5:** Commit — `feat: wake holds sweeps and asks for due reports`.

### Task 6: Skill and README

**Files:** Modify `skills/gpu-jobs/SKILL.md` (remote section), `README.md` (gpuq-remote section).

- [ ] **Step 1:** Document `--report "<title>"`, the sweep grouping by title, what to do when a report section arrives (follow it, commit, never push, `report-register`), and that `install-wake.sh` must be re-run.
- [ ] **Step 2:** Run the suite once more; expect the same count as Task 5.
- [ ] **Step 3:** Commit — `docs: --report and report-register`.
- [ ] **Step 4:** Open the PR, then follow the `review-pr` loop. After it merges, re-run `./install-wake.sh tig-gpu-vast tig-gpu-aws tig-adi` on the laptop (installed copy, not a link).
