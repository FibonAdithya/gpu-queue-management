# Job output and cache directories Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every gpuq job gets a per-job output directory that outlives the job (`GPUQ_JOB_OUT`) and a per-project cache directory shared by the project's jobs (`GPUQ_CACHE_DIR`), and `gpuq show` prints the output directory.

**Architecture:** Both paths are derived from the queue root, as siblings of it: `<queue_root>/../out/<job id>/` and `<queue_root>/../cache/<project>/`. With the usual layout (`<prefix>/queue`) that is `<prefix>/out/<job id>/` and `<prefix>/cache/<project>/`, as the design says. One small module computes both, the runner creates them and passes them in the job's env, and `gpuq show` prints the first. Nothing removes either directory.

**Tech Stack:** Python 3.11+ standard library, pytest.

**Spec:** `research-assistant/docs/ai/specs/2026-12-21-gpu-box-sharing-design.md`, section 6 "gpuq additions" (this repo implements only section 6). The research-assistant side reads `job_out` from `gpuq show` (its section 5).

**Branch:** `feat/box-job-dirs` in worktree `~/.worktrees/gpuq-box-job-dirs`, based on `origin/main` at `7f6a3b5`.

**Test environment:** the repo has no Makefile. Set up once with `uv venv && uv pip install -e '.[dev]'` in the worktree, then run tests as `.venv/bin/python -m pytest -o addopts=""`. `pyproject.toml` already sets `addopts = "-q"`, so adding `-q` again hides the pass/fail summary line.

**Baseline (MEASURED 2026-12-21 at `7f6a3b5`):** `.venv/bin/python -m pytest --tb=no -o addopts=""` gives `1 failed, 942 passed`. The failure is `tests/test_shell.py::test_shell_script_passes[test_bootstrap.sh]`, because the laptop's `python3` is 3.10 and `bootstrap.sh` refuses anything below 3.11. It is unrelated to this plan. "All tests pass" below means that one failure and no other.

## Global Constraints

- Python floor 3.11 (`config.py` imports `tomllib`); standard library only.
- The env var names are exactly `GPUQ_JOB_OUT` and `GPUQ_CACHE_DIR`.
- `GPUQ_JOB_OUT` is not removed when the job ends, whatever its outcome. `GPUQ_CACHE_DIR` is never cleaned by gpuq.
- No new config key: both directories follow from `queue_root`.
- `gpuq show` adds one key, `job_out`, to its JSON; every existing key is unchanged.

## Review Focus

1. A project name or job id that is not one path component (`..`, contains `/`, empty) must never become a directory outside `out/` or `cache/`: the runner fails that job with a clear message rather than creating the directory. Tested in Task 1 (`test_job_dirs_refuse_names_that_leave_the_directory`, `test_bad_project_name_fails_the_job_without_creating_dirs`).
2. A job that fails or times out must keep its output directory, so a kept checkpoint from a crashed run can still be copied off. Tested in Task 1 (`test_job_out_survives_a_failed_job`).
3. Two jobs of the same project run at once (CPU lane, `cpu_slots = 2`) and both see the same cache directory; neither creation races into an error. Tested in Task 1 (`test_two_concurrent_jobs_share_the_cache_dir`).
4. A re-run with the same job id (gpuq ids are unique, but a hand-made `--id` can repeat after the first job ended) reuses the existing output directory instead of failing on `mkdir`. Tested in Task 1 (`test_job_out_exists_already_is_reused`).
5. `gpuq show` for a job whose output directory was never created (pending, or submitted before this change) still prints the path and exits 0. Tested in Task 2 (`test_show_prints_job_out_for_a_pending_job`).

---

### Task 1: Derive, create and pass the two directories

**Files:**
- Create: `src/gpuqueue/jobdirs.py`
- Modify: `src/gpuqueue/runner.py` (`Runner._launch`, where `job_env` is built, around line 844 at `7f6a3b5`)
- Modify: `skills/gpu-jobs/SKILL.md` (the "Nothing else survives" paragraph, line 237)
- Test: `tests/test_jobdirs.py` (new), `tests/test_runner.py`

**Interfaces:**
- Produces:
  - `jobdirs.job_out_dir(queue_root: Path, job_id: str) -> Path`: returns `queue_root.parent / "out" / job_id`. Raises `ValueError` if `job_id` is empty, `.` or `..`, or contains `/` or `\0`.
  - `jobdirs.cache_dir(queue_root: Path, project: str) -> Path`: returns `queue_root.parent / "cache" / project`, with the same refusal rule for `project`.
  - The job's env gains `GPUQ_JOB_OUT=<job_out_dir>` and `GPUQ_CACHE_DIR=<cache_dir>`, both absolute (`queue_root` is made absolute first with `Path.absolute()`), and both directories exist before the command starts.

- [ ] **Step 1: Write the failing tests**

In `tests/test_jobdirs.py`:

```python
from pathlib import Path
import pytest
from gpuqueue.jobdirs import job_out_dir, cache_dir

def test_job_out_dir_is_a_sibling_of_the_queue_root():
    assert job_out_dir(Path("/workspace/queue"), "j1") == Path("/workspace/out/j1")

def test_cache_dir_is_per_project():
    assert cache_dir(Path("/home/adi/gpuq/queue"), "wgan-synthetic") == Path("/home/adi/gpuq/cache/wgan-synthetic")

@pytest.mark.parametrize("bad", ["", ".", "..", "a/b", "../x", "a\0b"])
def test_job_dirs_refuse_names_that_leave_the_directory(bad):
    with pytest.raises(ValueError):
        job_out_dir(Path("/q/queue"), bad)
    with pytest.raises(ValueError):
        cache_dir(Path("/q/queue"), bad)
```

In `tests/test_runner.py`, using the existing `env` fixture (queue root `tmp_path / "queue"`, project `p`) and `submit`/`drain` helpers:

```python
def test_job_gets_job_out_and_cache_dir(env, tmp_path):
    r, sha = env
    submit(r, sha, "j1", ["sh", "-c",
        'echo x > "$GPUQ_JOB_OUT/f" && test -d "$GPUQ_CACHE_DIR" && echo "$GPUQ_CACHE_DIR"'])
    drain(r)
    assert (r.queue.root / "done" / "j1.json").exists()
    assert (tmp_path / "out" / "j1" / "f").read_text() == "x\n"
    out, _ = r.queue.log_paths("j1")
    assert out.read_text().strip() == str(tmp_path / "cache" / "p")

def test_job_out_survives_a_failed_job(env, tmp_path):
    r, sha = env
    submit(r, sha, "j1", ["sh", "-c", 'echo x > "$GPUQ_JOB_OUT/f"; exit 3'])
    drain(r)
    assert (r.queue.root / "failed" / "j1.json").exists()
    assert (tmp_path / "out" / "j1" / "f").exists()

def test_job_out_exists_already_is_reused(env, tmp_path):
    r, sha = env
    (tmp_path / "out" / "j1").mkdir(parents=True)
    (tmp_path / "out" / "j1" / "old").write_text("o")
    submit(r, sha, "j1", ["sh", "-c", 'test -f "$GPUQ_JOB_OUT/old"'])
    drain(r)
    assert (r.queue.root / "done" / "j1.json").exists()

def test_two_concurrent_jobs_share_the_cache_dir(env, tmp_path):
    r, sha = env
    # Each job waits (bounded) for the other's file, so the test does not
    # depend on how long j2's checkout takes after j1 has started.
    wait_both = ('touch "$GPUQ_CACHE_DIR/$GPUQ_JOB_ID"; i=0; '
                 'while [ $i -lt 200 ]; do '
                 '[ -f "$GPUQ_CACHE_DIR/j1" ] && [ -f "$GPUQ_CACHE_DIR/j2" ] && exit 0; '
                 'sleep 0.1; i=$((i+1)); done; exit 1')
    for j in ("j1", "j2"):
        submit(r, sha, j, ["sh", "-c", wait_both])
    drain(r)
    assert (r.queue.root / "done" / "j1.json").exists()
    assert (r.queue.root / "done" / "j2.json").exists()

def test_bad_project_name_fails_the_job_without_creating_dirs(env, filed, tmp_path):
    import dataclasses
    r, sha = env
    _enable(r)
    # A hand-edited `[project.".."]` block: config.py accepts the key, and
    # sets ProjectConfig.name to it.
    r.cfg.projects[".."] = dataclasses.replace(r.cfg.projects["p"], name="..")
    r.queue.submit(JobSpec.from_dict(dict(id="j1", lane="cpu", project="..", commit=sha, branch="main",
                                          cmd=["true"], artifacts=[], timeout_s=30, vram_mb=None)))
    drain(r)
    failed = json.loads((r.queue.root / "failed" / "j1.json").read_text())
    assert failed["error"].startswith("job directories:")
    assert not (tmp_path / "cache").exists()
    assert not (tmp_path / "out").exists()
    assert not r.queue.work_dir("j1").exists()
    assert filed == []   # the caller's mistake, not a gpuq bug

```


Mutations these catch:
- Dropping either env var fails `test_job_gets_job_out_and_cache_dir`, because the `sh` redirect or `test -d` fails.
- Removing the `mkdir` fails the same test.
- Deleting the output directory at job end fails `test_job_out_survives_a_failed_job`.
- `mkdir(exist_ok=False)` fails `test_job_out_exists_already_is_reused`.
- Dropping the name check fails both refusal tests (the runner one through the `error` and `not (tmp_path / "cache").exists()` assertions: without the check, `cache/..` resolves to `tmp_path`, `mkdir` succeeds, and the job ends in `done/`).
- Creating `out/<id>` before validating the project name fails `test_bad_project_name_…` on `not (tmp_path / "out").exists()`.
- Skipping the worktree removal on that path fails it on `work_dir("j1")`; filing a bug for the `ValueError` fails it on `filed == []`.
- A per-job cache directory (keyed on the job id) fails `test_two_concurrent_jobs_share_the_cache_dir`, because neither job sees the other's file.
- No runner test covers `.absolute()`: a relative `queue_root` already breaks the runner, because `git_ops.add_worktree` passes the relative worktree path to `git worktree add` with `cwd=checkout`. `deploy.sh` always writes an absolute root. Task 2's `show` test covers `.absolute()` on the CLI side.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/python -m pytest -o addopts="" tests/test_jobdirs.py tests/test_runner.py -k "job_out or cache_dir or job_dirs or bad_project" -v`
Expected: FAIL. `test_jobdirs.py` fails with `ModuleNotFoundError: gpuqueue.jobdirs`, and the runner tests fail because the job exits non-zero.

- [ ] **Step 3: Implement `job_out_dir` and `cache_dir` in `src/gpuqueue/jobdirs.py`, and use them in `Runner._launch`**

In `_launch`:
- After `_prepare_workdir`, compute both paths from `self.queue.root.absolute()`, using `spec.id` and `spec.project` (in a loaded config `spec.project` is the `[project.*]` key and equals `project.name`).
- Compute both before creating either, so a bad project name leaves no `out/<id>`.
- Create them with `mkdir(parents=True, exist_ok=True)`.
- Add them to `job_env` next to `GPUQ_JOB_ID`.

If computing or creating the paths raises `ValueError` or `OSError`, handle it like a `StartFailed`: release the claim (`self._exit_claim(claim_cm)`), remove the worktree (`self._remove_worktree_at(project, workdir)`), and fail the job with `self._fail_running(spec, f"job directories: {e}")`. Do not call `_report_bug` for a `ValueError`, because a bad name is the caller's fault, not gpuq's. Call `self._report_bug(e, "jobdirs", spec)` for an `OSError`, as the checkout and execute paths do for their failures.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest -o addopts="" tests/test_jobdirs.py tests/test_runner.py -v`
Expected: PASS, all tests including the existing ones.

- [ ] **Step 5: Run the full suite**

Run: `.venv/bin/python -m pytest --tb=short -o addopts=""`
Expected: only the baseline `test_bootstrap.sh` failure, and 13 more passed than the baseline (`test_jobdirs.py`: 2 tests plus 6 parametrized refusal cases; `test_runner.py`: 5 tests), so `1 failed, 955 passed` (ESTIMATE until run).

- [ ] **Step 6: Commit**

```bash
git add src/gpuqueue/jobdirs.py src/gpuqueue/runner.py tests/test_jobdirs.py tests/test_runner.py
git commit -m "feat: GPUQ_JOB_OUT and GPUQ_CACHE_DIR for every job"
```

### Task 2: `gpuq show` prints `job_out`

**Files:**
- Modify: `src/gpuqueue/cli_gpuq.py` (`_cmd_show`)
- Modify: `skills/gpu-jobs/SKILL.md` (the "Nothing else survives" paragraph, line 237), `docs/design.md` (the `$QUEUE_ROOT/` tree near line 89 and the "Box destroyed" row near line 315)
- Test: `tests/test_cli_gpuq.py`

**Interfaces:**
- Consumes: `jobdirs.job_out_dir` (Task 1).
- Produces: `gpuq show <id>` JSON has `"job_out": "<absolute path>"`, equal to `str(job_out_dir(<queue root>.absolute(), id))`. research-assistant's `ra box-keep` reads this key.

- [ ] **Step 1: Write the failing tests**

```python
def test_show_prints_job_out(root, capsys):
    main(["submit", "--project", "p", "--commit", "abc", "--branch", "main", "--id", "j1", "--", "true"])
    capsys.readouterr()
    assert main(["show", "j1"]) == 0
    assert json.loads(capsys.readouterr().out)["job_out"] == str(root.parent / "out" / "j1")

def test_show_prints_job_out_for_a_pending_job(root, capsys):
    main(["submit", "--project", "p", "--commit", "abc", "--branch", "main", "--id", "j2", "--", "true"])
    capsys.readouterr()
    assert main(["show", "j2"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["state"] == "pending" and d["job_out"].endswith("/out/j2")
    assert not (root.parent / "out" / "j2").exists()

def test_show_job_out_is_absolute_for_a_relative_queue_root(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QUEUE_ROOT", "queue")
    main(["submit", "--project", "p", "--commit", "abc", "--branch", "main", "--id", "j3", "--", "true"])
    capsys.readouterr()
    assert main(["show", "j3"]) == 0
    assert json.loads(capsys.readouterr().out)["job_out"] == str(tmp_path / "out" / "j3")
```

Mutations these catch:
- Removing the key fails both tests with a `KeyError`.
- Creating the directory inside `show` fails the second test.
- Deriving the path from the wrong root fails the first test.
- Dropping `.absolute()` fails the third.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/python -m pytest -o addopts="" tests/test_cli_gpuq.py -k job_out -v`
Expected: FAIL with `KeyError: 'job_out'`.

- [ ] **Step 3: Add `"job_out": str(job_out_dir(q.root.absolute(), args.id))` to the dict `_cmd_show` prints**

No `ValueError` handling: `show` reaches this line only after `q.find(args.id)` found a spec file, and every stored id passed `JobSpec.validate` (`_SAFE_ID`, which no refused name matches). An id like `..` makes `find` look for `pending/...json` and print "no such job" first.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest -o addopts="" tests/test_cli_gpuq.py -v`
Expected: PASS.

- [ ] **Step 5: Update the skill and the design doc**

The skill describes `gpuq show` printing `job_out`, so it lands with this task rather than Task 1.

In `skills/gpu-jobs/SKILL.md`, replace "Nothing else survives. The job's worktree is removed when it finishes, …" with a paragraph that keeps the warning about the worktree and adds the two directories:
- `$GPUQ_JOB_OUT` is the job's own directory. It is kept after the job ends, whatever the outcome, and `gpuq show` prints it as `job_out`. Write large outputs there, such as checkpoints, instead of declaring them as artifacts.
- `$GPUQ_CACHE_DIR` is shared by every job of the project on the box, and nothing cleans it. Use it for downloaded data and weights, and write to a temporary name and rename, so that two jobs never read a half-written file.
- Both directories stay until the box is destroyed.

In `docs/design.md`, show `out/<id>/` and `cache/<project>/` beside `$QUEUE_ROOT/` in the layout, and make the "Box destroyed" row say they are lost with it.

- [ ] **Step 6: Run the full suite and commit**

Run: `.venv/bin/python -m pytest --tb=short -o addopts=""`
Expected: only the baseline `test_bootstrap.sh` failure; 3 more passed than after Task 1.

```bash
git add src/gpuqueue/cli_gpuq.py tests/test_cli_gpuq.py skills/gpu-jobs/SKILL.md docs/design.md
git commit -m "feat: gpuq show prints job_out"
```
