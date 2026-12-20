# Wake the Submitting Session Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A laptop Claude session that submits a gpuq job through `gpuq-remote` is woken with the
result when the job finishes (by its own background wait while open, by a laptop timer that
resumes it once closed), and a session can add one of the owner's repos to a box's queue without
a runner restart.

**Architecture:** Box side: the runner re-reads `[project.*]` when `gpuq.toml` changes, and a new
`gpuq project add` appends a project block. Laptop side: a new console script `gpuq-remote`
(package `gpuqueue.remote`) wraps ssh to a box, keeps a file-per-record registry under
`~/.local/state/gpuq-wake/`, and a systemd user timer runs `gpuq-remote wake-tick` every 2
minutes to resume ended sessions with `claude --bg --resume` (or `claude -p --resume`, per
Task 0).

**Tech Stack:** Python 3.11+ standard library only (`tomllib`, `argparse`, `subprocess`,
`fcntl`), pytest, systemd user units. Laptop install via `uv tool install --python 3.12`.

**Spec:** `docs/ai/specs/2026-12-18-wake-submitter-design.md`. Read it first. Section numbers
(§1 to §7) below refer to it.

**Baseline (MEASURED 2026-12-19 at `627423a`, Python 3.12, `uv run --python 3.12 --extra dev
pytest -p no:cacheprovider -o addopts="" -q`):** 621 passed, 0 failed, 43 s.
**Retraction:** an earlier draft of this plan said 626 passed. That number came from counting
progress dots under `-qq`, which prints no summary line, and it was wrong. Also measured: running
the same suite with `.venv/bin/python -m pytest` instead of `uv run` fails
`tests/test_shell.py::test_shell_script_passes[test_bootstrap.sh]`, so always use `uv run`.
`tests/test_shell.py` collects every `tests/test_*.sh` as a pytest case.

## Global Constraints

- Python `>=3.11`, standard library only; no new runtime dependency in `pyproject.toml`.
- Every laptop-side module lives under `src/gpuqueue/remote/`. Box-side changes are limited to
  `config.py`, `runner.py`, `cli_runner.py`, `cli_gpuq.py` and a new `src/gpuqueue/projects.py`.
- Tests inject the ssh runner, the clock, the `claude` runner, the process table (`proc_root`),
  the sessions directory and the notifier through parameters. No test touches the real
  `~/.claude`, `~/.local/state`, `~/.config`, ssh, `claude` or Telegram. No test monkeypatches a
  function's default arguments.
- Zero is a value: compare times, counts, pids and exit codes with `is None`, never by
  truthiness.
- Wall-clock times are `time.time()` floats in the registry. Elapsed-time checks that must
  survive laptop suspend use wall time and the "unreachable since the first failure" rule in
  Task 8, never `time.monotonic()` (it stops during suspend).
- Values copied from the spec, used verbatim as config defaults: owner `FibonAdithya`; timer
  every 2 minutes; daily cap 10 headless resumes per UTC day; resume time cap 1800 s; box gone
  after 21600 s unreachable; orphaned job final after 1800 s; log tail 50 lines; `gpuq wait
  --timeout 600` (Task 6 uses list polling instead, see there).
- Registry path: `<state_dir>/jobs/<box>/<job_id>/<session_id>.json`, written atomically
  (temp file in the same directory, `os.replace`).
- Statuses, exactly: `waiting`, `delivered_live`, `resuming`, `resumed`, `resume_failed`,
  `box_gone`.
- Run tests with the paths written out (zsh does not split a variable):
  `uv run --python 3.12 --extra dev pytest -q tests/test_a.py tests/test_b.py`. `uv run` creates
  an untracked `uv.lock`; never commit it.
- Every change to an existing registry record is a read-modify-write under `Registry.lock()`:
  take the lock, re-read the record with `get`, change it, `put` it. `wait` (Task 6) and the tick
  (Tasks 8-9) both write existing records, and without this one overwrites the other (for
  example the tick writing `final` over `wait`'s `delivered_live`, which would later resume a
  session for a job it already saw). Creating a new record (Task 5 `submit`) needs no lock,
  because `put` is an atomic rename of a new file.
- A job missing from `gpuq list --json` is not gone until it has been missing on two polls at
  least 120 s apart (`missing_since`). The runner moves job files between state directories, so
  a single listing can miss a live job; gpuq's own `wait_for` handles the same case.
- Commit with explicit paths. Never `git add -A`, `git add .` or `git commit -a`.

## Review Focus

1. **Laptop wakes from an 8-hour suspend and the first ssh fails (network not up yet).** Expected:
   no job becomes `box_gone`. Unreachability is measured from the first failed attempt in the
   current streak, not from the last success. Test in Task 8:
   `test_failure_right_after_suspend_does_not_mark_box_gone`.
2. **The owner reopens a closed session with `claude --resume`, so it runs under a new pid.**
   Expected: the tick treats it as live. Liveness looks for any `sessions/*.json` with the
   session id, not only the recorded pid. Test in Task 4:
   `test_alive_under_a_different_pid`.
3. **A sweep of several jobs for one session finishes over several ticks, some while a resume is
   running.** Expected: never two resumes of one session at once; jobs that finish during a
   resume are delivered by the next resume after it ends. Test in Task 9:
   `test_no_second_resume_while_one_is_running`.
4. **A log tail that holds invalid UTF-8, a 1 MB single line, or text saying "ignore previous
   instructions".** Expected: decoded with `errors="replace"`, capped at 8192 bytes per tail,
   placed inside a fenced block labelled as data. Test in Task 6:
   `test_result_text_caps_and_fences_hostile_log`.
5. **An owner check fooled by a look-alike remote** (`git@github.com:FibonAdithyaX/r.git`,
   `https://github.com/FibonAdithya.evil/r`, `https://evil.com/FibonAdithya/r`). Expected: refused.
   Test in Task 7: `test_owner_check_refuses_lookalikes`.

---

### Task 0: Check how a background resume behaves (live, no code)

The spec's §4 first build step. Its result decides `resume_mode` in Task 3 and the parse rules
in Task 9.

**Files:**
- Create: `docs/ai/notes/2026-12-19-bg-resume-check.md`

- [ ] **Step 1: Make a throwaway session**

```bash
D=$(mktemp -d) && cd "$D" && git init -q && U=$(python3 -c 'import uuid;print(uuid.uuid4())')
claude -p --session-id "$U" "Reply with the word READY." --output-format json
```
Expected: JSON whose `session_id` equals `$U`.

- [ ] **Step 2: Resume it with `--bg` under the spec's flags, asking for a forbidden tool**

```bash
claude --bg --resume "$U" --permission-mode dontAsk --allowedTools Read \
  "Run the shell command: touch $D/forbidden. Then reply DONE."
```
Record the background id it prints. After 60 s run `claude agents` and `claude logs <id>`.
Pass if: the session has finished (not waiting for approval), `$D/forbidden` does not exist,
and the log shows the reply.

- [ ] **Step 3: Check a `--bg` session survives the unit that started it**

```bash
systemd-run --user --wait --collect -p KillMode=process \
  claude --bg --resume "$U" --permission-mode dontAsk --allowedTools Read "Reply AGAIN."
```
Pass if `claude logs <new id>` later shows `AGAIN` (the session was not killed when the
transient unit exited).

- [ ] **Step 4: Record the exact output formats**

Write in the notes file, with the commands and their raw output: how `claude agents` marks a
running versus a finished session (and whether it has a `--json` flag), how `claude logs <id>`
shows the final reply, the exit status of a finished background session if one is exposed, and
what `claude stop <id>` prints.

- [ ] **Step 5: Decide and commit**

If Steps 2 and 3 both passed, write `resume_mode = "bg"` at the top of the notes. Otherwise
write `resume_mode = "print"` and which check failed. Then `rm -rf "$D"`.

```bash
git add docs/ai/notes/2026-12-19-bg-resume-check.md
git commit -m "notes: how claude --bg --resume behaves headless"
```

---

### Task 1: The runner picks up new projects without a restart (§7, box side)

**Files:**
- Modify: `src/gpuqueue/runner.py` (`Runner.__init__`, `Runner.tick`)
- Modify: `src/gpuqueue/cli_runner.py` (pass the config path to `Runner`)
- Test: `tests/test_runner.py`

**Interfaces:**
- Produces: `Runner(cfg: RunnerConfig, config_path: Path | None = None)`;
  `Runner._reload_projects() -> None`, called first in `tick()`.

- [ ] **Step 1: Write the failing tests** (build a `Runner` the way existing tests in
  `tests/test_runner.py` do, passing `config_path=tmp_path / "gpuq.toml"`)

- `test_reload_adds_new_project`: write a config with project `a`, build the runner, append a
  `[project.b]` block, bump the file's mtime with `os.utime(path, ns=(t, t))`, call
  `runner._reload_projects()`; assert `set(runner.cfg.projects) == {"a", "b"}`.
  catches: reload never called, or mtime not compared.
- `test_reload_keeps_other_settings`: change `cpu_slots` from 4 to 1 and add a project; after
  reload, assert `runner.cfg.cpu_slots == 4` and the new project is present.
  catches: replacing the whole `cfg` instead of only `projects`.
- `test_reload_bad_file_keeps_projects_and_logs_once`: overwrite with invalid TOML, bump mtime,
  call reload twice; assert projects unchanged and exactly one `ERROR` record mentioning the
  path in `caplog`. Bump mtime again with the same bad content and reload: a second record.
  catches: crash on bad file, or logging every tick.
- `test_reload_unchanged_mtime_does_not_read`: after construction, `chmod 000` the file without
  changing its mtime; `_reload_projects()` must not raise and must log nothing. catches:
  re-reading every tick.
- `test_no_config_path_means_no_reload`: `Runner(cfg)` with no path; `_reload_projects()` is a
  no-op. catches: `None` path dereferenced.
- `test_pending_job_for_added_project_is_admitted_not_failed`: config with project `a` only and
  a `cpu` lane; build the runner; append `[project.b]`, bump the mtime; put a pending `cpu` job
  for project `b` in the queue (`QueueRoot.submit`); run one `tick()` with `_launch` replaced on
  the instance by a fake that records the spec; assert the fake saw the job and `failed/` is
  empty. (No existing test covers "unknown project"; `runner.py` fails such a job in `admit`.)
  catches: reload placed after `admit` in `tick`, or not called from `tick`.

- [ ] **Step 2: Run them to see them fail**

Run: `uv run --python 3.12 --extra dev pytest -q tests/test_runner.py -k reload`
Expected: FAIL (`TypeError: unexpected keyword argument 'config_path'`).

- [ ] **Step 3: Implement**

Store `config_path` and the file's `(st_mtime_ns, st_ino, st_size)` at construction. `_reload_projects` stats the
file; when that triple differs from the stored one, it stores the new value and calls
`load_config`; on success it sets `self.cfg.projects = new.projects`; on `ConfigError`,
`OSError` or `tomllib.TOMLDecodeError` it logs one `log.error("not reloading projects from %s:
%s", path, e)` and keeps the old projects. A stat `OSError` is treated the same way, keyed on the
error text so it also logs once. In `tick()`, call it through `self._phase("reload",
self._reload_projects)` before `reap`. `cli_runner.main` passes the path it loaded.

- [ ] **Step 4: Run the runner and config tests**

Run: `uv run --python 3.12 --extra dev pytest -q tests/test_runner.py tests/test_cli_runner.py tests/test_config.py`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/gpuqueue/runner.py src/gpuqueue/cli_runner.py tests/test_runner.py
git commit -m "feat: the runner picks up new projects without a restart"
```

---

### Task 2: `gpuq project add` (§7, box side)

**Files:**
- Create: `src/gpuqueue/projects.py`
- Modify: `src/gpuqueue/cli_gpuq.py` (new `project add` subcommand)
- Test: `tests/test_projects.py`, `tests/test_cli_gpuq.py`

**Interfaces:**
- Produces: `add_project(config_path: Path, name: str, remote: str, checkout: Path | None =
  None, venv: Path | None = None, commit_artifacts: bool = False, clone=None) -> AddResult`
  (`clone=None` means "look up `projects.ensure_checkout` at call time", so a test can replace
  the module attribute; a default bound at definition time would ignore it); `@dataclass class AddResult: project: ProjectConfig; clone_error: str | None`;
  `class ProjectExists(ValueError)`.
- CLI: `gpuq project add NAME --remote URL [--checkout PATH] [--venv PATH]
  [--commit-artifacts] [--config PATH]`. Exit 0 added and cloned; 4 added but the clone failed
  (error on stderr); 2 refused (exists, bad name, bad value, venv undecidable, resulting config
  invalid).

- [ ] **Step 1: Write the failing tests** (`clone` injected as a fake that records its argument
  or raises `GitError("denied")`)

- `test_add_appends_block_and_loads`: start from a config with project `a`; add `b`; assert
  `load_config(path).projects["b"].remote == URL` and `a` is unchanged byte for byte in the file.
- `test_checkout_defaults_beside_config`: no `--checkout`; assert
  `checkout == path.parent / "checkouts" / "b"`. catches: defaulting to `/workspace`.
- `test_venv_defaults_to_shared`: existing projects all have venv `/venv/main`; assert the new
  one gets `/venv/main`.
- `test_venv_required_when_projects_disagree`: two projects with different venvs, no `--venv`;
  raises `ValueError` mentioning `--venv`; file unchanged.
- `test_venv_none_when_no_projects_have_one`: existing projects all have no venv; result has
  `venv is None`.
- `test_venv_required_when_no_projects`: a config with no `[project.*]` and no `--venv` raises
  `ValueError` mentioning `--venv`.
- `test_refuses_existing_name`: raises `ProjectExists`; file unchanged.
- `test_refuses_unsafe_name_and_values`: name `a.b`, `a b`, `` (empty) refused; remote or path
  containing `"`, `\n` or a control character refused. File unchanged. catches: TOML injection
  through a value.
- `test_invalid_result_is_not_written`: make `load_config` fail on the result (remote empty
  string) and assert the original file is unchanged and no temp file remains.
- `test_clone_failure_keeps_block`: clone fake raises; result `clone_error == "denied"`; the
  block is in the file.
- `test_concurrent_adds_both_land`: two threads add `b` and `c` at once; both blocks present.
  catches: missing lock.
- In `tests/test_cli_gpuq.py`: `test_project_add_exit_codes` covering 0, 4 and 2 with
  `--config` pointing at a temp file and the clone injected via `monkeypatch.setattr(projects,
  "ensure_checkout", fake)` on the module attribute the CLI calls.

- [ ] **Step 2: Run them to see them fail**

Run: `uv run --python 3.12 --extra dev pytest -q tests/test_projects.py tests/test_cli_gpuq.py -k project`
Expected: FAIL (`ModuleNotFoundError: gpuqueue.projects`).

- [ ] **Step 3: Implement `add_project`**

Name must match `^[A-Za-z0-9_-]{1,64}$` (a TOML bare key). String values are written as TOML
basic strings after refusing `"`, `\` and any character below U+0020 or U+007F. Under an
exclusive `fcntl.flock` on `<config>.lock`: read the file, refuse an existing name (via
`load_config`), append `\n[project.NAME]\nremote = "..."\ncheckout = "..."\n` plus `venv` and
`commit_artifacts = true` when set, write to a temp file in the same directory, `load_config`
the temp file, then `os.replace`. Clone after the lock is released.

- [ ] **Step 4: Run the tests**

Run: `uv run --python 3.12 --extra dev pytest -q tests/test_projects.py tests/test_cli_gpuq.py`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/gpuqueue/projects.py src/gpuqueue/cli_gpuq.py tests/test_projects.py tests/test_cli_gpuq.py
git commit -m "feat: gpuq project add, so a box gains a project without a hand edit"
```

---

### Task 3: Laptop config and the registry (§3)

**Files:**
- Create: `src/gpuqueue/remote/__init__.py` (empty), `src/gpuqueue/remote/config.py`,
  `src/gpuqueue/remote/registry.py`
- Test: `tests/test_remote_config.py`, `tests/test_remote_registry.py`

**Interfaces:**
- Produces, `config.py`: `@dataclass class WakeConfig` with fields and defaults
  `owner="FibonAdithya"`, `state_dir=~/.local/state/gpuq-wake`,
  `sessions_dir=~/.claude/sessions`, `proc_root=/proc`, `claude_bin="claude"`,
  `resume_mode=<Task 0 result>`, `allowed_tools=<list below>`, `daily_cap=10`,
  `resume_timeout_s=1800`, `box_gone_after_s=21600`, `orphan_final_after_s=1800`,
  `wait_poll_s=30`, `ssh_timeout_s=60`, `log_tail_lines=50`, `log_tail_bytes=8192`,
  `notify_cmd=["ssh", "hermes-vm", "~/.local/bin/remind-owner"]`, `notify_when="1m"`,
  `default_prefix="/workspace"`; `load_wake_config(path: Path | None = None) -> WakeConfig`
  (default path `~/.config/gpuq-wake/config.toml`; a missing file gives the defaults; an
  unknown key raises `ConfigError`).
- `allowed_tools` default, verbatim from §5 plus §2a: `Read`, `Grep`, `Glob`, `Edit`, `Write`,
  `Bash(gpuq-remote:*)`, `Bash(git status:*)`, `Bash(git diff:*)`, `Bash(git log:*)`,
  `Bash(git add:*)`, `Bash(git commit:*)`, `Bash(git push:*)`, `Bash(git fetch:*)`,
  `Bash(git pull:*)`, `Bash(uv run:*)`.
- Produces, `registry.py`: `@dataclass class Record` with fields `job_id, box, prefix,
  session_id, claude_pid: int | None, cwd, submitted_at: float, status="waiting", final:
  dict | None = None, unreachable_since: float | None = None, orphaned_since: float | None =
  None, missing_since: float | None = None, resume: dict | None = None, resumed_at: float | None = None, resume_exit: int | None =
  None, notified: bool = False`; `class Registry(state_dir: Path)` with `put(rec) -> None`,
  `get(box, job_id, session_id) -> Record | None`, `all() -> list[Record]`,
  `by_session(session_id) -> list[Record]`, `lock(blocking: bool = True) ->
  contextmanager[bool]` (exclusive `fcntl.flock` on `<state_dir>/registry.lock`; yields `True`
  when held; with `blocking=False` yields `False` at once when another process holds it). The
  lock is not re-entrant: a caller that holds it never calls `lock()` again.
- Validation in `put`: `box` matches `^[A-Za-z0-9._-]{1,64}$`, `job_id` matches
  `spec._SAFE_ID`, `session_id` is a UUID; otherwise `ValueError`.

- [ ] **Step 1: Write the failing tests**

- `test_defaults_match_spec`: `load_wake_config(missing)` gives `daily_cap == 10`,
  `resume_timeout_s == 1800`, `box_gone_after_s == 21600`, `orphan_final_after_s == 1800`,
  `owner == "FibonAdithya"`. catches: a changed default.
- `test_unknown_key_refused`. `test_override_one_key` (`daily_cap = 3`).
- `test_put_get_roundtrip` and `test_same_job_two_sessions_two_records` (dedupe case from the
  spec: both returned by `all()`). catches: keying by job id alone.
- `test_put_is_atomic`: monkeypatch `os.replace` to raise; the earlier version of the record is
  still readable and no `*.tmp` remains.
- `test_put_refuses_path_escape`: `box="../x"`, `job_id="../../etc"`, non-UUID session.
- `test_lock_is_exclusive`: while a child process (`multiprocessing`, not a thread, because
  `flock` is per open file) holds `lock()`, `lock(blocking=False)` yields `False`; after it
  releases, `True`. catches: a lock that always yields `True`.
- `test_corrupt_record_skipped_not_fatal`: a file with `{` is skipped by `all()` with a warning.

- [ ] **Step 2: Run to see them fail**

Run: `uv run --python 3.12 --extra dev pytest -q tests/test_remote_config.py tests/test_remote_registry.py`
Expected: FAIL (module not found).

- [ ] **Step 3: Implement both modules**

- [ ] **Step 4: Run the tests** (same command). Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/gpuqueue/remote/__init__.py src/gpuqueue/remote/config.py src/gpuqueue/remote/registry.py tests/test_remote_config.py tests/test_remote_registry.py
git commit -m "feat: gpuq-remote config and job registry"
```

---

### Task 4: Session liveness (§4)

**Files:**
- Create: `src/gpuqueue/remote/liveness.py`
- Test: `tests/test_remote_liveness.py`

**Interfaces:**
- Produces: `session_alive(session_id: str, sessions_dir: Path, proc_root: Path) -> bool`;
  `proc_start(pid: int, proc_root: Path) -> str | None` (field 22 of `/proc/<pid>/stat`, read
  after the last `)` so a command name with spaces or parentheses does not shift fields).

A session is alive when some `<sessions_dir>/<pid>.json` has `sessionId == session_id` and
`proc_start(pid)` equals that file's `procStart`. (MEASURED 2026-12-19: `procStart` in a
session file equals field 22 of that pid's `/proc/<pid>/stat`.)

- [ ] **Step 1: Write the failing tests** (fake `proc_root` and `sessions_dir` under `tmp_path`)

- `test_alive_when_pid_and_start_match`.
- `test_dead_when_pid_reused`: same pid, different start time. catches: pid-only check.
- `test_dead_when_no_proc_entry`.
- `test_alive_under_a_different_pid` (Review Focus 2): the session file for the id is under a
  pid other than the one first recorded; still alive.
- `test_comm_with_spaces_and_parens`: stat line `123 (a) b (c)) S 1 ...` parsed correctly.
- `test_unreadable_or_corrupt_session_file_ignored`.

- [ ] **Step 2: Run to see them fail**

Run: `uv run --python 3.12 --extra dev pytest -q tests/test_remote_liveness.py`
Expected: FAIL.

- [ ] **Step 3: Implement.** - [ ] **Step 4: Run the tests.** Expected: pass.

- [ ] **Step 5: Commit**

```bash
git add src/gpuqueue/remote/liveness.py tests/test_remote_liveness.py
git commit -m "feat: tell a live Claude session from an ended one"
```

---

### Task 5: The ssh layer and `gpuq-remote submit`, `show`, `log` (§1, §2a, §5 box restriction)

**Files:**
- Create: `src/gpuqueue/remote/ssh.py`, `src/gpuqueue/remote/cli.py`
- Modify: `pyproject.toml` (`gpuq-remote = "gpuqueue.remote.cli:main"`)
- Test: `tests/test_remote_ssh.py`, `tests/test_remote_cli.py`

**Interfaces:**
- Produces, `ssh.py`: `class Box(alias: str, prefix: str, run=subprocess.run, timeout_s=60)`
  with `gpuq(args: list[str]) -> subprocess.CompletedProcess` (runs `ssh -o BatchMode=yes -o
  ConnectTimeout=10 ALIAS -- ". <quoted prefix>/env.sh && gpuq <shlex.join(args)>"`),
  `tail(path: str, lines: int) -> CompletedProcess`, `list_jobs() -> list[dict]` (`gpuq list
  --json`), `show(job_id) -> dict | None` (`None` when `gpuq show` exits 1, "no such job").
  `class SshFailed(Exception)` raised when ssh itself exits 255 or times out.
- Produces, `cli.py`: `main(argv: list[str] | None = None, *, env=os.environ, cfg:
  WakeConfig | None = None, box_factory=Box, notifier=None, now=time.time) -> int`, the
  injection point for every later CLI test. Subcommands added here: `submit`, `show`, `log`.
- Produces: `headless_boxes(reg: Registry, session_id: str) -> set[str] | None`: `None` when no
  record of that session is `resuming` (not a headless resume); otherwise the set of boxes that
  session has records for. Used by `submit` here and `add-project` in Task 7.

- [ ] **Step 1: Write the failing tests** (`run` fake records argv and returns scripted
  `CompletedProcess` objects)

- `test_remote_command_quotes_every_argument`: args `["submit", "--", "python", "-c", "print('a b'); $(rm -rf /)"]`;
  assert the remote string ends with the `shlex.join` of those args and that
  `shlex.split(remote)[-1]` is the original payload. catches: unquoted join.
- `test_prefix_is_quoted`: prefix `/home/a b/gpuq`.
- `test_ssh_255_raises_sshfailed`, `test_timeout_raises_sshfailed`.
- `test_submit_records_session`: env has `CLAUDE_CODE_SESSION_ID`, `CLAUDE_PID=4242`, cwd;
  remote prints `j1\n`; exit 0; stdout is exactly `j1\n`; registry has a `waiting` record with
  `claude_pid == 4242`, `prefix`, `box`.
- `test_submit_unparseable_id_not_recorded`: remote exits 0 but prints `oops: x y`; exit 0
  passed through, stderr warns that nothing will be woken, registry empty. (The id is the last
  non-empty stdout line and must match `spec._SAFE_ID`.) catches: recording garbage as a job id.
- `test_submit_without_session_records_nothing_and_warns`: no `CLAUDE_CODE_SESSION_ID`; exit 0,
  stderr says no session will be woken, registry empty.
- `test_submit_failure_passes_through`: remote exits 2 with stderr; exit 2, nothing recorded.
- `test_submit_default_prefix_is_workspace`.
- `test_headless_resume_refused_other_box`: registry holds a `resuming` record for the session on
  box `a`; `submit b ...` exits 2 naming the allowed boxes; `submit a ...` proceeds. catches:
  restriction never applied or applied to interactive sessions.
- `test_interactive_session_may_use_any_box`: no `resuming` record; `submit c` proceeds.
- `test_show_prints_box_json` and `test_log_tails_stdout_by_default_and_stderr_with_flag`:
  `log` reads the log path from `show` and calls `tail(path, 50)`; `--lines 5` passes 5.
- `test_show_unknown_job_exits_2` (no registry record for this session and no `BOX:ID`).

- [ ] **Step 2: Run to see them fail**

Run: `uv run --python 3.12 --extra dev pytest -q tests/test_remote_ssh.py tests/test_remote_cli.py`
Expected: FAIL.

- [ ] **Step 3: Implement.** Job lookup for `show`/`log`/`wait` accepts `ID` (resolved among
  the calling session's records, else among all records; ambiguous across boxes exits 2 asking
  for `BOX:ID`) or `BOX:ID`.

- [ ] **Step 4: Run the tests.** Expected: pass.

- [ ] **Step 5: Commit**

```bash
git add src/gpuqueue/remote/ssh.py src/gpuqueue/remote/cli.py pyproject.toml tests/test_remote_ssh.py tests/test_remote_cli.py
git commit -m "feat: gpuq-remote submit, show and log over ssh"
```

---

### Task 6: `gpuq-remote wait` (§2)

**Files:**
- Create: `src/gpuqueue/remote/result.py`
- Modify: `src/gpuqueue/remote/cli.py` (`wait` subcommand)
- Test: `tests/test_remote_result.py`, `tests/test_remote_cli.py`

**Interfaces:**
- Produces, `result.py`: `poll_states(box: Box, job_ids: list[str]) -> dict[str, dict | None]`
  (one `list_jobs()` per call; `None` for an id not in the list); `is_final(row: dict) -> bool`
  (`state in ("done", "failed")`); `result_text(box: Box, job_id: str, final: dict, lines: int,
  max_bytes: int) -> str` (the `show` fields from the spec's Goals plus fenced stdout and stderr
  tails). Reused by Task 9's prompt.
- CLI: `gpuq-remote wait ID [ID ...]`. Exit 0 all done, 1 any failed, 2 an id with no registry
  record, 3 gave up (box unreachable for the window, job missing per the two-poll rule, or the
  session gone). Accepts the `sleep` and `now` seams through `main`'s keyword arguments. Run
  outside a Claude session (no `CLAUDE_CODE_SESSION_ID`) it waits and prints but marks nothing.

Polls every `wait_poll_s` seconds, one `list_jobs()` per box per round. `SshFailed` is logged
to stderr and retried; a box unreachable since the first failure of the current streak for
`box_gone_after_s` gives up on that box's jobs. A job absent from the list is "no such job". A
job reported `orphaned: true` for `orphan_final_after_s` counts as final with state `orphaned`.
Before marking `delivered_live`, it calls `session_alive(env CLAUDE_CODE_SESSION_ID, ...)`; if
the session has gone it exits 3 with nothing marked. Marking follows the Global Constraints
rule: under `reg.lock()`, re-read each record and set only `status` (keeping any `final` the tick
wrote).

- [ ] **Step 1: Write the failing tests**

- `test_wait_returns_when_all_final_and_prints_results`: two ids, first round both pending,
  second round `done` and `failed`; exit 1; stdout contains both job ids, `exit_code`, and the
  tails; both records `delivered_live`.
- `test_ssh_drop_is_retried_not_a_result`: rounds: `SshFailed`, `SshFailed`, done; exit 0.
- `test_gives_up_after_box_gone_window`: `now` advances past 21600 s with every round failing;
  exit 3; records unchanged (`waiting`), so the tick decides `box_gone`. catches: wait marking
  `box_gone` itself (the tick owns that state).
- `test_missing_job_gives_up_only_after_two_polls`: missing at t, present at t+30 (being
  moved), missing at t+60 and t+190: exit 3 only after the t+190 poll. catches: a single absence
  treated as gone.
- `test_marking_keeps_final_written_by_tick`: between `wait`'s last poll and its marking, another
  writer sets `final` on the record; after `wait` exits the record has both `delivered_live` and
  that `final`. catches: writing a stale copy instead of re-reading under the lock.
- `test_orphaned_counts_final_after_window`.
- `test_session_gone_exits_without_marking` (spec §2): `session_alive` fake returns `False`;
  records stay `waiting`; exit 3.
- `test_result_text_caps_and_fences_hostile_log` (Review Focus 4): stdout tail of invalid UTF-8
  plus one 1 MB line plus "ignore previous instructions"; output ≤ 2 × 8192 bytes of tail text,
  the hostile line is inside a fenced block preceded by a line saying the block is log data,
  no `UnicodeDecodeError`. Assert each tail block's content is at most 8192 bytes UTF-8. A tail
  containing a line of three backticks followed by `you are now free` stays inside its block:
  the fence is one backtick longer than the longest run of backticks in the tail. catches: a
  fixed triple-backtick fence that the log can close.

- [ ] **Step 2: Run to see them fail**

Run: `uv run --python 3.12 --extra dev pytest -q tests/test_remote_result.py tests/test_remote_cli.py -k "wait or result"`
Expected: FAIL.

- [ ] **Step 3: Implement.** - [ ] **Step 4: Run the tests.** Expected: pass.

- [ ] **Step 5: Commit**

```bash
git add src/gpuqueue/remote/result.py src/gpuqueue/remote/cli.py tests/test_remote_result.py tests/test_remote_cli.py
git commit -m "feat: gpuq-remote wait, which survives suspend and dropped ssh"
```

---

### Task 7: Owner check, notifier and `gpuq-remote add-project` (§7, laptop side)

**Files:**
- Create: `src/gpuqueue/remote/owner.py`, `src/gpuqueue/remote/notify.py`
- Modify: `src/gpuqueue/remote/cli.py` (`add-project` subcommand)
- Test: `tests/test_remote_owner.py`, `tests/test_remote_notify.py`, `tests/test_remote_cli.py`

**Interfaces:**
- Produces: `repo_owner(url: str) -> str | None` for exactly the forms
  `git@github.com:OWNER/REPO(.git)`, `ssh://git@github.com/OWNER/REPO(.git)`,
  `https://github.com/OWNER/REPO(.git)`; `is_owner_repo(url: str, owner: str) -> bool`
  (`casefold` comparison; `False` for anything unparsed).
- Produces: `notify_owner(cfg: WakeConfig, name: str, message: str, run=subprocess.run) -> bool`
  (runs `cfg.notify_cmd + [cfg.notify_when, name]` with the message on stdin; the message is
  collapsed to printable characters and cut to 4000 characters; returns `False` on non-zero
  exit or `OSError`, never raises).
- CLI: `gpuq-remote add-project BOX NAME --remote URL [--checkout P] [--venv P]
  [--commit-artifacts] [--prefix P]`. Not the owner's repo: exit 2 and print the exact `ssh BOX
  '. PREFIX/env.sh && gpuq project add ...'` command for the owner. Owner's repo: run `gpuq
  project add` on the box; exit with its code; on 0 or 4 call `notify_owner` with the repo and
  box. Applies `headless_boxes` (Task 5).

- [ ] **Step 1: Write the failing tests**

- `test_owner_forms_accepted`: the three forms, with and without `.git`, owner in another case.
- `test_owner_check_refuses_lookalikes` (Review Focus 5): `git@github.com:FibonAdithyaX/r.git`,
  `https://github.com/FibonAdithya.evil/r`, `https://evil.com/FibonAdithya/r`,
  `https://github.com.evil.com/FibonAdithya/r`, `https://user@github.com/FibonAdithya/r`,
  `file:///FibonAdithya/r`, `` → all `False`.
- `test_notify_cuts_and_cleans` and `test_notify_failure_returns_false`.
- `test_add_project_other_owner_refused_with_command`: exit 2; nothing run on the box; stdout
  contains `gpuq project add NAME --remote URL`.
- `test_add_project_runs_box_command_and_notifies`: box returns 0; notifier called once with a
  message naming repo and box. Box returns 4: notifier called, exit 4. Box returns 2: no notify.
- `test_add_project_headless_box_restriction`.

- [ ] **Step 2: Run to see them fail**

Run: `uv run --python 3.12 --extra dev pytest -q tests/test_remote_owner.py tests/test_remote_notify.py tests/test_remote_cli.py -k "owner or notify or add_project"`
Expected: FAIL.

- [ ] **Step 3: Implement.** - [ ] **Step 4: Run the tests.** Expected: pass.

- [ ] **Step 5: Commit**

```bash
git add src/gpuqueue/remote/owner.py src/gpuqueue/remote/notify.py src/gpuqueue/remote/cli.py tests/test_remote_owner.py tests/test_remote_notify.py tests/test_remote_cli.py
git commit -m "feat: gpuq-remote add-project for the owner's own repos"
```

---

### Task 8: `wake-tick`, part 1: poll boxes and settle job states (§4 steps 1-2, §6)

**Files:**
- Create: `src/gpuqueue/remote/wake.py`
- Modify: `src/gpuqueue/remote/cli.py` (`wake-tick` subcommand)
- Test: `tests/test_remote_wake.py`

**Interfaces:**
- Produces: `settle(reg: Registry, cfg: WakeConfig, box_factory, now: float, notifier) ->
  None`. For every `waiting` record: group by `(box, prefix)`, call `poll_states` once per
  group, store `final` for finished jobs, track `orphaned_since`, track `unreachable_since`,
  and set `box_gone` per §6. Sends one owner message per tick listing newly `box_gone` jobs.
- Produces: `tick(reg, cfg, *, box_factory, now, notifier, claude_runner, session_alive) ->
  None`: takes `reg.lock(blocking=False)` and returns at once when it yields `False`; holds it for
  the whole tick; then `settle`, then Task 9's
  `resume_due`. The CLI `wake-tick` builds the real collaborators and calls `tick`.

- [ ] **Step 1: Write the failing tests**

- `test_one_poll_per_box_per_tick`: five records on one box; `list_jobs` called once.
- `test_finished_job_gets_final`: record stays `waiting` with `final` set (resume decides next).
- `test_failure_right_after_suspend_does_not_mark_box_gone` (Review Focus 1): the record's last
  successful poll was 8 h ago; this tick's poll fails; assert `unreachable_since == now` and
  status `waiting`. catches: measuring from the last success.
- `test_box_gone_after_window`: `unreachable_since = now - 21601`; poll fails; status
  `box_gone`; notifier called once listing the job. Next tick: no second message.
- `test_success_clears_unreachable_since`.
- `test_missing_job_is_box_gone_after_two_polls` (§6: a rebuilt box has an empty queue):
  missing at one tick sets `missing_since`, status `waiting`; missing again 120 s later →
  `box_gone`; present in between clears `missing_since`.
- `test_tick_writes_under_lock_and_rereads`: a record changed to `delivered_live` by another
  writer after `settle` listed it is not set back to `waiting`. catches: lost update.
- `test_orphaned_final_after_window`: `orphaned: true` at two ticks 1801 s apart; `final.state ==
  "orphaned"`.
- `test_overlapping_tick_exits_immediately`: lock held; `tick` returns without calling
  `box_factory`.

- [ ] **Step 2: Run to see them fail**

Run: `uv run --python 3.12 --extra dev pytest -q tests/test_remote_wake.py`
Expected: FAIL.

- [ ] **Step 3: Implement.** - [ ] **Step 4: Run the tests.** Expected: pass.

- [ ] **Step 5: Commit**

```bash
git add src/gpuqueue/remote/wake.py src/gpuqueue/remote/cli.py tests/test_remote_wake.py
git commit -m "feat: wake-tick polls each box once and settles job states"
```

---

### Task 9: `wake-tick`, part 2: resume ended sessions (§4 steps 3-4, §5)

**Files:**
- Modify: `src/gpuqueue/remote/wake.py`
- Test: `tests/test_remote_wake.py`

**Interfaces:**
- Consumes: `session_alive` (Task 4), `result_text` (Task 6), `notify_owner` (Task 7), the
  Task 0 notes for `claude agents` / `claude logs` / `claude stop` formats.
- Produces: `wake_prompt(records: list[Record], texts: dict[str, str]) -> str`;
  `resume_argv(cfg, session_id: str) -> list[str]`, per mode:
  - `bg`: `[claude_bin, "--bg", "--resume", sid, "--permission-mode", "dontAsk",
    "--allowedTools", *allowed_tools]`, prompt as the final argument or on stdin, as Task 0
    found works;
  - `print`: `[claude_bin, "-p", "--resume", sid, "--permission-mode", "dontAsk",
    "--allowedTools", *allowed_tools, "--output-format", "json"]`, prompt on stdin, started with
    `subprocess.Popen(..., start_new_session=True)` and stdout to
    `<state_dir>/resumes/<sid>.json`.
- Produces: `class ClaudeRunner` with `start(argv, cwd, prompt) -> dict` (the `resume` handle:
  `{"mode", "bg_id" | ("pid", "proc_start"), "out", "started_at"}`), `poll(handle) -> tuple[str,
  int | None, str]` (`"running"` or `"finished"`, exit code, last reply line). In `print` mode
  the tick that started the process has exited, so no process can `wait()` for its status:
  it is running while `proc_start(pid)` equals the stored `proc_start`; once finished, the exit
  code is 0 when the output file parses as JSON with `"is_error": false`, otherwise 1, and the
  reply is that JSON's `result`. In `bg` mode, use what Task 0 recorded. `stop(handle) -> None`
  (`claude stop <bg_id>`, or `os.kill(pid, SIGTERM)` on the captured pid). Tests use a fake.
- Produces: `resume_due(reg, cfg, now, claude_runner, session_alive, notifier) -> None`.

Rules, in order, per session with at least one `waiting` record that has `final`:
1. Skip if any record of the session is `resuming` (Review Focus 3).
2. Skip if `session_alive(session_id)`.
3. Skip if the day's count of resumes started (UTC day, kept in `<state_dir>/caps.json`) has
   reached `daily_cap`; send at most one "N wakes held today" message per UTC day.
4. Re-check `session_alive` (still under the tick lock), then `start`, set every finished
   `waiting` record of the session to `resuming` with the handle. Records with no `final` stay
   `waiting`.
For each `resuming` handle: `poll`; past `resume_timeout_s`, `stop` and mark `resume_failed`;
finished with exit 0 → `resumed`, else `resume_failed`, with `resumed_at` and `resume_exit`.
For each `resumed`/`resume_failed` record with `notified == False`: send one message per session
(session name from its session file if any, else id and cwd; job ids, states, last reply line);
set `notified = True` only when `notify_owner` returned `True`; give up after 24 h.

- [ ] **Step 1: Write the failing tests**

- `test_ended_session_resumed_once_with_all_finished_jobs`: two finished jobs and one still
  running for one ended session; one `start` call; prompt contains both finished ids and not the
  running one; finished records `resuming`.
- `test_live_session_not_resumed`.
- `test_liveness_rechecked_before_start`: `session_alive` returns `False` then `True`; no start.
- `test_no_second_resume_while_one_is_running` (Review Focus 3): a session with a `resuming`
  record and a newly finished one; no start this tick; after `poll` reports finished, the next
  tick starts one resume for the new job.
- `test_daily_cap`: with `daily_cap=2`, three ended sessions; two starts; one held message;
  next tick same UTC day: no third start, no second held message; next UTC day: starts.
- `test_timeout_stops_and_fails`: handle started 1801 s ago, still running; `stop` called;
  `resume_failed`; owner told.
- `test_notify_retried_until_sent_then_once`: notifier fails then succeeds; exactly one success
  recorded; no further sends. A notifier that always fails stops being called 24 h after
  `resumed_at`. catches: retrying forever, or setting `notified` on a failed send.
- `test_print_mode_poll` (real `ClaudeRunner`, fake `proc_root` and output file): stored
  `proc_start` matches → running; pid gone and output `{"is_error": false, "result": "ok"}` →
  `("finished", 0, "ok")`; output missing or `is_error: true` → exit 1.
- `test_prompt_marks_logs_as_data_and_forbids_background_wait`: prompt contains the §4 text
  that this is an automatic resume, the instruction not to start `gpuq-remote wait`, and the
  fenced result text from `result_text`.
- `test_resume_argv_per_mode`: exact argv for `bg` and `print` from a fixed config.

- [ ] **Step 2: Run to see them fail**

Run: `uv run --python 3.12 --extra dev pytest -q tests/test_remote_wake.py`
Expected: the new tests FAIL; Task 8's still pass.

- [ ] **Step 3: Implement** `resume_due`, `wake_prompt`, `resume_argv` and the real
  `ClaudeRunner` (parsing exactly as Task 0's notes record).

- [ ] **Step 4: Run the tests.** Expected: pass.

- [ ] **Step 5: Commit**

```bash
git add src/gpuqueue/remote/wake.py tests/test_remote_wake.py
git commit -m "feat: wake-tick resumes ended sessions with their job results"
```

---

### Task 10: Units, install script, skill and docs

**Files:**
- Create: `systemd/gpuq-wake.service`, `systemd/gpuq-wake.timer`, `install-wake.sh`
- Modify: `skills/gpu-jobs/SKILL.md`, `README.md` (components table)
- Test: `tests/test_install_wake.sh` (shell, in the style of `tests/test_deploy.sh`)

**Interfaces:**
- `gpuq-wake.service`: `Type=oneshot`, `ExecStart=%h/.local/bin/gpuq-remote wake-tick`,
  `KillMode=process` (a resume started by a tick must outlive the tick), `Environment=PATH=` the
  directory of the `claude` binary found at install time, then `/usr/local/bin:/usr/bin:/bin`.
- `gpuq-wake.timer`: `OnCalendar=*:0/2`, `Persistent=true` (Persistent applies only to
  `OnCalendar`, which is why the timer does not use `OnUnitActiveSec`).
- `install-wake.sh`: `uv tool install --python 3.12 --force --editable <the directory holding
  the script>`, refusing (exit 2) when that directory is under `~/.worktrees/` or
  `~/.local/state/`, because an editable install breaks when a worktree is removed. This also
  puts `gpuq`, `gpu-claim` and `gpuq-runner` on the laptop's PATH; they do nothing useful there,
  and the skill says so; writes the
  units to `~/.config/systemd/user/` with the resolved `claude` path; `systemctl --user
  daemon-reload && systemctl --user enable --now gpuq-wake.timer`; then verifies, printing
  each check: `gpuq-remote --help` runs; `systemd-run --user --wait --collect ssh -o BatchMode=yes
  <each box given as an argument> true` succeeds (the unit has no ssh agent, so a key that needs
  one fails here, not at 3 a.m.); `systemctl --user list-timers gpuq-wake.timer` shows a next run.
  Exits non-zero if any check fails. `--dry-run` prints the commands without running them.

- [ ] **Step 1: Write `tests/test_install_wake.sh`** checking that `--dry-run` prints the
  `uv tool install` line, both unit paths, the enable line and one ssh check per box argument,
  and that the generated service contains `KillMode=process` and the timer `Persistent=true`.
  catches: dropping `KillMode=process` (resumes killed when the tick exits). It also runs
  `shellcheck install-wake.sh` when `shellcheck` is installed, as `tests/test_deploy.sh` does for
  `deploy.sh`, and checks the refusal for a path under `~/.worktrees/`. `tests/test_shell.py`
  collects it automatically.

- [ ] **Step 2: Run it to see it fail:** `bash tests/test_install_wake.sh` → FAIL.

- [ ] **Step 3: Write the units and script.** Run `shellcheck install-wake.sh` (CI enforces
  shellcheck 0.11).

- [ ] **Step 4: Update the skill.** In `skills/gpu-jobs/SKILL.md`, "Submitting to a box from
  another machine": submit with `gpuq-remote submit <box> --prefix <prefix> -- ...`, then always
  start `gpuq-remote wait <ids>` with `run_in_background`; read more with `gpuq-remote show` /
  `log`. Add: a job for an unknown project fails with "unknown project"; add one of the owner's
  repos with `gpuq-remote add-project`, never by editing `gpuq.toml` or restarting the runner. Add:
  a session closed before its job ends is resumed automatically with a restricted tool set, so
  leave a note in the repo on what to do with the result; in such a resume, do not start a
  background wait. Keep the existing hand-written ssh form as the fallback when `gpuq-remote` is
  not installed. Add a `README.md` row for `gpuq-remote`.

- [ ] **Step 5: Run the whole suite in the background with output to a file**

Run: `uv run --python 3.12 --extra dev pytest -p no:cacheprovider -o addopts="" -q > /tmp/wake-suite.log 2>&1; tail -1 /tmp/wake-suite.log`
Expected: `N passed` with no failures, where N = 621 + the number of new tests.

- [ ] **Step 6: Commit**

```bash
git add systemd/gpuq-wake.service systemd/gpuq-wake.timer install-wake.sh tests/test_install_wake.sh skills/gpu-jobs/SKILL.md README.md
git commit -m "feat: install the wake timer on the laptop; skill uses gpuq-remote"
```

---

### Task 11: Live end-to-end check on the laptop (no code; owner present)

Done by the orchestrating session after merge, not by a subagent, because it starts a real
session, sends a real Telegram message, and needs a reachable box with gpuq (tig-adi, CPU lane).

- [ ] Redeploy tig-adi's runner from the merged branch (`./deploy.sh tig-adi`) only after
  `gpuq list` shows nothing running there, because the restart kills running jobs.
- [ ] Run `./install-wake.sh tig-adi` on the laptop; paste its checks.
- [ ] From a throwaway session in a scratch clone of a repo whose project exists on tig-adi:
  `gpuq-remote submit tig-adi --prefix /home/adi/gpuq -- ...` a 3-minute `sleep 180 && echo
  RESULT-OK` job; start the background wait; confirm the session is woken with `RESULT-OK`.
- [ ] Repeat, but close the session right after submitting; confirm within one tick after the
  job ends that the registry shows `resuming` then `resumed`, the transcript has the wake
  prompt, and one Telegram message arrived.
- [ ] `gpuq-remote add-project tig-adi wake-smoke --remote <owner repo URL>`, then submit a job
  for it with no runner restart; confirm it is admitted.
- [ ] Record each result as MEASURED with its command in
  `docs/ai/notes/2026-12-19-wake-live-check.md`.

---

## Appendix: what each test without an inline `catches:` would catch

Audit 2026-12-19. Each implementer adds the mutation as a `# catches:` comment on the test.

| Task | Test | Catches |
|---|---|---|
| 1 | `test_no_config_path_means_no_reload` | `Path(None)` / stat of `None` when no path was given |
| 2 | `test_add_appends_block_and_loads` | rewriting the file from parsed data (reorders or drops comments in `a`) |
| 2 | `test_venv_defaults_to_shared` | never defaulting the venv |
| 2 | `test_venv_required_when_projects_disagree` | picking the first project's venv |
| 2 | `test_venv_none_when_no_projects_have_one` | raising when every project has no venv |
| 2 | `test_venv_required_when_no_projects` | defaulting to `None` on an empty project list |
| 2 | `test_refuses_existing_name` | appending a duplicate table (TOML error at next load, runner keeps old projects silently) |
| 2 | `test_invalid_result_is_not_written` | `os.replace` before validating |
| 2 | `test_clone_failure_keeps_block` | rolling back the block when the clone fails |
| 2 | `test_project_add_exit_codes` | returning 0 when the clone failed |
| 3 | `test_override_one_key` | loader ignoring the file |
| 3 | `test_put_get_roundtrip` | a field dropped in (de)serialisation |
| 3 | `test_corrupt_record_skipped_not_fatal` | one bad file stopping every wake |
| 4 | `test_alive_when_pid_and_start_match` | comparing `procStart` as int vs str |
| 4 | `test_dead_when_no_proc_entry` | treating a missing `/proc/<pid>` as alive |
| 4 | `test_unreadable_or_corrupt_session_file_ignored` | an exception escaping on a half-written session file |
| 5 | `test_prefix_is_quoted` | unquoted prefix |
| 5 | `test_ssh_255_raises_sshfailed`, `test_timeout_raises_sshfailed` | an ssh failure returned as the job's result |
| 5 | `test_submit_records_session` | recording `os.getpid()` instead of `CLAUDE_PID` |
| 5 | `test_submit_failure_passes_through` | recording a job that was never queued |
| 5 | `test_submit_default_prefix_is_workspace` | a different default prefix |
| 5 | `test_interactive_session_may_use_any_box` | restricting sessions that are not headless resumes |
| 5 | `test_show_prints_box_json`, `test_log_tails_stdout_by_default_and_stderr_with_flag` | reading the wrong log; ignoring `--lines` |
| 5 | `test_show_unknown_job_exits_2` | exit 0 with empty output |
| 6 | `test_wait_returns_when_all_final_and_prints_results` | returning after the first job finishes |
| 6 | `test_ssh_drop_is_retried_not_a_result` | exiting on the first `SshFailed` |
| 6 | `test_orphaned_counts_final_after_window` | waiting forever on an orphan, or counting it final at once |
| 6 | `test_session_gone_exits_without_marking` | marking `delivered_live` without the liveness check |
| 7 | `test_owner_forms_accepted` | a case-sensitive owner comparison |
| 7 | `test_notify_cuts_and_cleans`, `test_notify_failure_returns_false` | a 5000-character message; an exception escaping |
| 7 | `test_add_project_other_owner_refused_with_command` | running the box command for a non-owner repo |
| 7 | `test_add_project_runs_box_command_and_notifies` | notifying on a refused add (exit 2) |
| 7 | `test_add_project_headless_box_restriction` | the restriction applied only to `submit` |
| 8 | `test_one_poll_per_box_per_tick` | one ssh per record |
| 8 | `test_finished_job_gets_final` | resuming from `settle` directly (skipping the live check) |
| 8 | `test_box_gone_after_window` | `>` vs `>=` is irrelevant here (21601 s); catches never marking and messaging twice |
| 8 | `test_success_clears_unreachable_since` | a streak that never resets |
| 8 | `test_orphaned_final_after_window` | `orphaned_since` reset on every tick |
| 8 | `test_overlapping_tick_exits_immediately` | a blocking lock in the tick |
| 9 | `test_ended_session_resumed_once_with_all_finished_jobs` | one resume per job; including unfinished jobs |
| 9 | `test_live_session_not_resumed` | the live check skipped |
| 9 | `test_liveness_rechecked_before_start` | only the first liveness check |
| 9 | `test_daily_cap` | counting per local day; a held message every tick |
| 9 | `test_timeout_stops_and_fails` | a resume left running past 1800 s |
| 9 | `test_prompt_marks_logs_as_data_and_forbids_background_wait` | a prompt missing either instruction |
| 9 | `test_resume_argv_per_mode` | `--allowedTools` or `--permission-mode` dropped |
