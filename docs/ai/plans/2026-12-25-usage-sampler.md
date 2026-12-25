# Usage Sampler Implementation Plan (gpuq, part 1 of 2)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The gpuq runner records machine usage every 15 s, and a start, an end and a usage summary for every job run.

**Architecture:** `usage_read.py` reads `/proc`, cgroup files and `nvidia-smi`. `usage.py` holds a `Recorder` that owns every file under `<queue root>/usage/` and a `Sampler` thread that drives it. The runner's main loop calls the recorder with plain values at launch, settle and shutdown.

**Tech Stack:** Python 3.11+ standard library, pytest, bash.

**Spec:** research-assistant `docs/ai/specs/2026-12-25-machine-usage-design.md` (branch `feat/machine-usage`, worktree `~/.worktrees/ra-machine-usage`), Part 1. Part 2 is that repo's `docs/ai/plans/2026-12-25-machine-usage-board.md`, which reads the files defined here.

## Global Constraints

- Standard library only; Python >= 3.11.
- A sampling fault must never stop, delay or fail a job. No recorder call may raise into the runner.
- Missing data is null, never 0.
- `usage_interval_s = 15` (0 turns sampling off) and `usage_keep_days = 14`, in `[queue]`; a config without them gets the defaults. `--once` starts no sampler.
- `nvidia-smi` timeout is 5 s. A box without the binary records `[]` and never calls it again.
- Do not add fields to `JobSpec`: an older gpuq rejects them.
- The sampler thread never touches queue files or `JobSpec` objects, takes no queue or claim lock, and is started by `cli_runner`, not `Runner`. `test_the_runner_spawns_no_threads` stays unchanged and passing.
- The recorder's lock is never held while reading `/proc` or running `nvidia-smi`.

## File formats (part 2 depends on these exactly)

RAM is in bytes, VRAM in MiB, CPU in cores, times in UTC epoch seconds (float).

- `box.json`: `{"v":1,"id":<uuid4 hex>,"host":str,"cores":float,"ram":int,"gpus":[{"uuid":str,"name":str,"vram_mb":int}]}`
- `samples-YYYYMMDD.jsonl`: `{"t":float,"cpu":float|null,"ram":int|null,"gpu":[{"util":float|null,"vram":int|null}],"jobs":[{"run":str,"cpu":float|null,"ram":int|null}]}`
- `runs.jsonl` start line: `{"ev":"start","run","job","project","lane","t0"}`
- `runs.jsonl` end line: `{"ev":"end","run","job","project","lane","t0","t1","outcome","exit","n","cpu_avg","cpu_peak","ram_avg","ram_peak","gpu_n","gpu_alone_n","util_avg","util_peak","vram_avg","vram_peak"}`. `outcome` is `done|failed|requeued|stopped|interrupted`. `gpu_n` counts samples in which the job held the card, and `gpu_alone_n` those in which it was the only holder. The util and vram figures cover only the latter.
- `active.json`: `{"t":float,"runs":[<end-line fields without "ev", with outcome and exit null and t1 = last sample time or t0>]}`
- `run` is `"<job id>@<int(t0 * 1000)>"`.

## Review Focus

- A process name containing `) ` or a newline in `/proc/<pid>/stat`: the job's figures are still right (Task 1).
- `nvidia-smi` prints `[N/A]` or `[Not Supported]` for utilisation: null, and VRAM is kept (Task 1).
- The clock steps backwards between samples: no negative or huge CPU value, because intervals use the monotonic clock (Task 2).
- A truncated or garbage `active.json` or `box.json` after a power cut: the runner starts, and a bad `box.json` is replaced by a new identity (Task 2).
- `usage/` cannot be created (read-only or full disk): jobs run normally and one error is logged (Tasks 2 and 3).

---

### Task 1: Readings

**Files:** Create `src/gpuqueue/usage_read.py`; Test `tests/test_usage_read.py`

**Interfaces — Produces:**

```python
@dataclass(frozen=True)
class Machine:
    cpu_s: float | None      # cumulative CPU seconds used by the machine or container
    cores: float | None
    ram: int | None
    ram_total: int | None

def read_machine(proc: str = "/proc", cgroup: str = "/sys/fs/cgroup") -> Machine
def read_trees(pids: Iterable[int], proc: str = "/proc") -> dict[int, tuple[float, int]]
    # root pid -> (cumulative CPU seconds, resident bytes); a pid with no live process is absent
def read_gpus(run=subprocess.run) -> list[dict] | None
    # [{"uuid","name","vram_mb","util","vram"}]; [] when nvidia-smi is not installed; None on any other failure
```

- [ ] **Step 1: Write the failing tests.** Build fixture trees under `tmp_path`. Helper `stat(pid, comm, ppid, session, ut, st, cut, cst, rss)` writes `<proc>/<pid>/stat` with the kernel's field order (ppid is field 4, session 6, utime to cstime 14 to 17, rss 24).

```python
TICK = os.sysconf("SC_CLK_TCK"); PAGE = os.sysconf("SC_PAGE_SIZE")

def test_host_reads_proc(tmp_path):           # no cpu.max file
    # /proc/stat "cpu  100 10 50 800 40 5 5 10 7 0" + two "cpuN" lines; MemTotal 1000 kB, MemAvailable 400 kB
    m = read_machine(proc, cg)
    assert m.cpu_s == pytest.approx((100+10+50+5+5) / TICK)   # not idle, iowait, steal or guest
    assert (m.cores, m.ram, m.ram_total) == (2.0, 600*1024, 1000*1024)

def test_container_limits_win(tmp_path):      # same /proc, plus cgroup files
    # cpu.max "576000 100000"; cpu.stat usage_usec 2500000; memory.max 16125001728;
    # memory.current 10217910272; memory.stat inactive_file 5000000000
    m = read_machine(proc, cg)
    assert (m.cpu_s, m.cores, m.ram, m.ram_total) == (2.5, 5.76, 5217910272, 16125001728)

def test_limit_of_max_falls_back_to_host_totals(tmp_path):    # cpu.max "max 100000", memory.max "max"
    m = read_machine(proc, cg); assert (m.cores, m.ram_total) == (2.0, 1000*1024)

def test_unreadable_files_are_none(tmp_path):
    assert read_machine(str(tmp_path/"no"), str(tmp_path/"no")) == Machine(None, None, None, None)

def test_tree_sums_children_reaped_children_and_session_members(tmp_path):
    # 10 = root (session 10), 11 = child of 10, 12 = reparented to 1 but session 10, 13 = unrelated;
    # 11's comm is "a) b (c\n"
    # root ut..cst = 100,0,50,0; 11 = 200,0,0,0; 12 = 0,25,0,0; 13 = 999,0,0,0; rss 1,2,3,9 pages
    assert read_trees([10, 77], proc) == {10: (pytest.approx(375 / TICK), 6 * PAGE)}

def test_gpus():
    # stdout "GPU-ab, GTX 1080, 8192, 81, 957\nGPU-cd, X, 100, [N/A], [Not Supported]\n"
    assert read_gpus(run) == [
        {"uuid": "GPU-ab", "name": "GTX 1080", "vram_mb": 8192, "util": 81.0, "vram": 957},
        {"uuid": "GPU-cd", "name": "X", "vram_mb": 100, "util": None, "vram": None}]
    assert seen_kwargs["timeout"] == 5

def test_gpus_missing_binary_is_empty_and_other_failures_are_none():
    # FileNotFoundError -> []; TimeoutExpired -> None; returncode 9 -> None
```

- [ ] **Step 2:** `python -m pytest tests/test_usage_read.py -q`. Expected: import error.
- [ ] **Step 3: Implement.** Query `--query-gpu=uuid,name,memory.total,utilization.gpu,memory.used --format=csv,noheader,nounits`. The machine is a limited container exactly when `<cgroup>/cpu.max` exists. Read `/proc` once per `read_trees` call. A process belongs to a root when it descends from it or its session id equals the root pid (`start_job` uses `start_new_session=True`). Split `stat` after the last `)`.
- [ ] **Step 4:** Same command. Expected: PASS.
- [ ] **Step 5:** Commit `feat: read machine, job-tree and GPU usage`.

### Task 2: Recorder and sampler

**Files:** Create `src/gpuqueue/usage.py`; Test `tests/test_usage.py`

**Interfaces — Consumes:** Task 1. **Produces:**

```python
class Recorder:
    def __init__(self, root: Path, keep_days: int = 14, holders: Callable[[], list[int | None]] = list,
                 clock=time.time, mono=time.monotonic, machine=read_machine, trees=read_trees, gpus=read_gpus)
        # root = <queue root>/usage. holders() gives the usage_pid of each live claim on card 0.
        # Does no I/O.
    def open(self) -> None            # mkdir, box.json, close leftover runs as "interrupted"
    def run_started(self, job: str, project: str, lane: str, pid: int) -> None
    def run_ended(self, job: str, outcome: str, exit_code: int | None, at: float | None = None) -> None
    def sample(self) -> None
class Sampler(threading.Thread):      # daemon=True
    def __init__(self, recorder: Recorder, interval_s: float)
    def stop(self) -> None            # sets an Event; run() waits on it between samples
class NullRecorder                    # same three run/sample methods, all no-ops
```

- [ ] **Step 1: Write the failing tests**, with injected fakes for the clock and every reader:

```python
def test_first_sample_has_no_machine_cpu_then_uses_the_interval():
    # cpu_s 100 at mono 0, 130 at mono 15; wall clock steps back an hour between them
    assert [s["cpu"] for s in samples()] == [None, 2.0]
def test_counter_going_backwards_is_null_for_the_machine_and_zero_for_a_job(): ...
def test_run_summary():
    # job tree cpu_s 15, 60 at 15 s and 30 s after start; rss 100, 300; run_ended("j","done",0,at=t0+40)
    assert (e["n"], e["cpu_avg"], e["cpu_peak"], e["ram_avg"], e["ram_peak"]) == (2, 2.0, 3.0, 200, 300)
    assert (e["t1"], e["outcome"], e["exit"]) == (t0 + 40, "done", 0)
def test_gpu_credit_only_when_alone():
    # holders per sample: [pid], [pid, None], [999]; util 80, 90, 100; vram 500, 900, 950
    assert (e["gpu_n"], e["gpu_alone_n"], e["util_avg"], e["vram_peak"]) == (2, 1, 80.0, 500)
def test_cpu_job_beside_a_gpu_job_has_no_gpu_figures():
    assert (e["gpu_n"], e["gpu_alone_n"], e["util_avg"]) == (0, 0, None)
def test_short_run_has_zero_samples_and_null_usage():
    assert e["n"] == 0 and e["cpu_avg"] is None
def test_dead_job_pid_is_not_counted_as_a_sample():
    # trees() omits the pid: n stays unchanged
def test_active_json_tracks_open_runs_from_the_start(): ...    # present before any sample, gone after run_ended
def test_leftover_runs_are_closed_as_interrupted_once():
    # new Recorder over the same root, open() twice: one end line, outcome "interrupted", t1 = active.json's "t"
def test_requeued_job_gives_two_run_ids(): ...
def test_box_id_is_kept_across_restarts_and_replaced_when_unreadable(): ...
def test_old_samples_are_pruned_and_nothing_else():
    # keep_days=14: samples-<15 days ago> goes; <14 days ago>, "samples-notes.jsonl", "runs.jsonl", "keep.txt" stay
def test_no_binary_is_asked_once_but_a_failure_is_retried():   # gpus returns [] / returns None
def test_nothing_raises_on_an_unwritable_root(caplog):
    # root is a path under a regular file: open, run_started, sample, run_ended return; one ERROR record in total
def test_a_raising_reader_does_not_end_the_thread(): ...       # Sampler, interval 0.01, reader raises then works
def test_run_started_does_not_wait_for_a_slow_reader():
    # gpus() blocks on an Event in another thread; run_started returns within 1 s
```

- [ ] **Step 2:** `python -m pytest tests/test_usage.py -q`. Expected: import error.
- [ ] **Step 3: Implement.** `sample()` copies the open pids under the lock, releases it, reads, then takes it again to update totals and write; a run that ended meanwhile is skipped. CPU per sample is the counter change over monotonic time; a job's first interval starts at `run_started` with a counter of 0. `active.json` and `box.json` are written to a `.part` file and renamed. Append each JSONL line with one `os.write` on an `O_APPEND` descriptor. A file that does not end in a newline gets one first. Every public method catches `Exception`. The first failure is logged as one ERROR, and later ones are silent, whatever their message, until a whole `sample()` succeeds. A job is credited with the first entry of `gpus()`, because gpuq manages card 0 only. Prune on the first sample of each UTC day.
- [ ] **Step 4:** Same command. Expected: PASS.
- [ ] **Step 5:** Commit `feat: record samples and job runs under <queue>/usage`.

### Task 3: Wire into the runner

**Files:** Modify `src/gpuqueue/config.py`, `src/gpuqueue/runner.py` (`__init__`, `shutdown`, `_launch`, `_settle`), `src/gpuqueue/cli_runner.py`, `gpuq.example.toml`; Test `tests/test_config.py`, `tests/test_runner.py`, `tests/test_cli_runner.py`

**Interfaces — Consumes:** Task 2. **Produces:** `RunnerConfig.usage_interval_s: float = 15.0`, `RunnerConfig.usage_keep_days: int = 14`; `Runner.recorder` (a `NullRecorder()` until `cli_runner` replaces it); `Runner.card_holders() -> list[int | None]`.

- [ ] **Step 1: Write the failing tests**

```python
# test_config.py
def test_usage_defaults_and_values(): ...       # absent -> 15.0, 14; 0 is accepted and kept as 0.0
def test_usage_rejects_bad_values(): ...        # interval -1, "nan"; keep_days 0 -> ConfigError naming the key
# test_runner.py — r.recorder is a list-appending fake
def test_recorder_sees_a_done_and_a_failed_job(env):
    # calls: ("start","j1","p","cpu",<pid>), ("end","j1","done",0), then j2 with "failed", 3
def test_a_missing_artifact_ends_as_failed(env): ...
def test_the_end_time_is_when_the_job_exited(env, monkeypatch):
    # _collect_artifacts sleeps 0.5 s; `at` is before it began
def test_a_cotenant_requeue_ends_as_requeued(env, monkeypatch):  # _hit_by_a_convicted_co_tenant -> True
def test_shutdown_ends_runs_as_stopped(env): ...
def test_a_failed_checkout_records_nothing(env): ...
def test_card_holders_reports_live_claims_and_is_empty_without_a_card(env): ...
# test_cli_runner.py — with a stubbed Sampler
def test_sampler_starts_after_open_and_stops_with_the_runner(): ...
def test_once_and_interval_zero_start_no_sampler(): ...
```

- [ ] **Step 2:** `python -m pytest tests/test_config.py tests/test_runner.py tests/test_cli_runner.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** Call `run_started` after `ledger.set_usage_pid`, so a sample cannot see the claim before it names the job. Take the exit time on `_settle`'s first line. Call `run_ended` straight after `queue.requeue` or `queue.finish`, and in `shutdown` after `kill_job`. `card_holders` uses only an already cached `self._card_key` (never starting `nvidia-smi`), then `ledger.live_records(ledger.records_for(key, dir))`, with `dir` resolved as `_take_card` does. With the interval at 0, the `NullRecorder` stays. Document both keys in `gpuq.example.toml`.
- [ ] **Step 4:** `python -m pytest -q`. Expected: all PASS, including the unchanged `test_the_runner_spawns_no_threads`.
- [ ] **Step 5:** Commit `feat: the runner records job runs and samples usage`.

### Task 4: Refuse to restart over running jobs, and docs

**Files:** Modify `bootstrap.sh`, `docs/deploying.md`, `docs/design.md`, `README.md`; Test `tests/test_bootstrap.sh`

- [ ] **Step 1: Write the failing checks** in `tests/test_bootstrap.sh`, using `--init systemd` with the existing fake `systemctl` first on `PATH`, and a prefix whose `queue/running/j.json` holds `{"runner_pid": <pid>}`:
  - live pid (`$$`): exit status 3, output contains `1 job is running`, no `env.sh` written, and `pip` not run
  - the same with `--restart-running-jobs`: exit 0
  - dead pid, `null` pid, or an unparsable file: exit 0
  - live pid with `--dry-run`, and live pid with `--init none` (which restarts nothing): exit 0
- [ ] **Step 2:** `bash tests/test_bootstrap.sh`. Expected: the new checks FAIL.
- [ ] **Step 3: Implement.** Check after the interpreter is chosen and before anything is installed or written. Use `$PYTHON` to count the files whose `runner_pid` is alive. The message says a restart would kill the jobs, and names the flag.
- [ ] **Step 4: Docs.** `deploying.md`: update a box when `gpuq list` shows nothing pending or running, because the runner admits the next job in the tick that collects the last one; what exit 3 means. `design.md`: the `usage/` files, the no-lock rule, and why GPU use is credited only to a lone holder. `README.md`: the two config keys.
- [ ] **Step 5:** `python -m pytest -q`. Expected: all PASS (`test_shell.py` runs the shell tests).
- [ ] **Step 6:** Commit `feat: bootstrap refuses to restart the runner over running jobs`.

### Task 5: PR and rollout

- [ ] **Step 1:** Mutation-check the new tests, push, open the PR, and wait for CI and review bots (`review-pr` skill). The owner approves the merge.
- [ ] **Step 2:** For tig-adi (`--prefix` as in its Boxes row) and then tig-gpu-vast: confirm that `gpuq list` shows nothing pending or running, then run `./deploy.sh <box>`. If the queue is busy, leave it and set a reminder.
- [ ] **Step 3:** On each box, compare the newest sample with `nvidia-smi`, `/proc` or the cgroup files read at the same moment. Submit a 60 s CPU job that keeps 2 cores busy. Expected: an end line with `outcome` `done`, `n` of 3 or more, and `cpu_avg` near 2.
