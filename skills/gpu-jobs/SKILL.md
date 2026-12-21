---
name: gpu-jobs
description: Use when running training, evaluation or any GPU work on this box, and when a long CPU job would otherwise block you - submit it to the queue instead of running it directly, then either wait for it or go do something else. Covers boxes with no GPU at all, setting up the queue on a box that does not have it yet, and submitting to a remote box over ssh and reading the result back. Also use when you have anything to report about the queue itself - a bug, a measurement, or a proposal about how it behaves.
---

# Running work on a shared GPU box

This box has one GPU and several people or agents who want it. Running a
training script directly will either fail on an OOM half an hour in, or make
someone else's run mysteriously slow. Submit it instead.

## Submit

    gpuq submit --project <name> --commit "$(git rev-parse HEAD)" \
      --branch "$(git rev-parse --abbrev-ref HEAD)" \
      --lane gpu --artifact runs/v0/summary.json \
      -- python -m src.train --config configs/v0.yaml

It prints a job id and returns at once. Then choose:

**You need the result now:**

    id=$(gpuq submit … )
    gpuq wait "$id"        # 0 done, 1 failed, 124 you gave up waiting

**You have other work to do:** do it, then come back and `gpuq wait "$id"`
whenever you like. If the job already finished, `wait` returns immediately —
there is no penalty for waiting late, and no need to decide up front.

Several datasets to process? Submit them all, then wait on them one at a time.
The runner will already have been working through them.

## Where results go

This holds however you submitted, with `gpuq`, `gpuq-remote` or by hand over
ssh. Results come back three ways:

- Declared with `--artifact`, when the project's config on the box has
  `commit_artifacts`. The runner commits those files, and pushes them if
  the project has `push` or a results repository. You read them from git.
  In a results repository they are at `<project>/<job-id>/<path>`.
- The job's stdout and stderr. `gpuq show $id` (or `gpuq-remote show`)
  prints the paths of both logs, and they stay on the box after the job
  ends. For a small result, print it and read the log.
- Files the job writes under `$GPUQ_JOB_OUT`. This is the job's own
  directory, and it is kept after the job ends, whether the job succeeded,
  failed or timed out. `gpuq show $id` prints its path as `job_out`. Write
  large outputs there, such as checkpoints, rather than declaring them as
  artifacts, and copy off what you need. A job that runs again under the
  same id (a requeue after its runner died or after a co-tenant's OOM, or a
  reused `--id`) gets the same directory with the earlier attempt's files
  still in it, so do not assume it starts empty.

The job's worktree is removed when it finishes, so do not write results
into it, and do not look in the directories beside it, which belong to
other agents' jobs.

`$GPUQ_CACHE_DIR` is shared by every job of the same project on the box,
and gpuq never cleans it, so use it for downloaded data and weights that
later jobs can reuse. Two jobs of the project can run at once, so write a
file there under a temporary name and rename it into place when it is
complete. That way no job reads a half-written file.

Both directories stay until the box is destroyed. Nothing else survives
the job.

## Which lane

- `--lane gpu` — training, anything that calls CUDA. Declare `--vram-mb` and
  it shares the card; without it, it takes the whole card alone. If your code
  takes its own exclusive lock on the card, do not declare it — see below.
- `--lane cpu` — data fetching, profiling, analysis. Several at once.

Putting CPU work in the GPU lane blocks everyone else's training for no
reason. Putting GPU work in the CPU lane means several jobs hit the card at
once, which is the failure this queue exists to prevent.

## On a box with no GPU

The queue runs on CPU-only boxes too. Everything above applies, with these
differences:

- Use `--lane cpu` for every job. It is also the default. A `--lane gpu`
  job is not run on the CPU: it fails with `no usable GPU`.
- Leave out `--vram-mb`. It has no meaning in the CPU lane.
- `gpu-claim` has nothing to claim and exits non-zero. You do not need it.

Several agents can use the box at once without coordinating with each
other:

- Each job runs in its own worktree of the commit it pinned, so two jobs
  never see each other's files, even two jobs from the same repository at
  different commits.
- The runner starts at most `[queue].cpu_slots` jobs at a time (4 unless
  the box's config says otherwise) and the rest wait. Submit everything
  you have. Do not hold work back to be polite, and do not start anything
  directly to get around a full queue.
- If two agents might submit the same piece of work, give it a
  `--dedupe-key`. A second submit with the same key while the first is
  pending or running returns the first job's id and queues nothing.

A job is killed when it runs longer than `--timeout-s`, which defaults to
3600 seconds. Set it for anything that takes more than an hour.

## A box without gpuq

Not every box has the queue installed. Before you run anything on a box,
check that it has one. The prefix is `/workspace` unless the box's row in
the Boxes table of gpu-queue-management `docs/deploying.md` says otherwise
(tig-adi uses `/home/adi/gpuq`):

    ssh $BOX 'test -f /workspace/env.sh && . /workspace/env.sh && gpuq list >/dev/null && echo ok'

If that does not print `ok`, set gpuq up before you start the work. Do not
run the work directly over ssh in the meantime, and do not install gpuq by
hand. From a checkout of gpu-queue-management on the machine you ssh from
(`~/gpu-queue-management` on the laptop), on `main` and pulled:

    ./deploy.sh $BOX        # probe, install, verify; safe to re-run

- Exit 0: installed and verified. Add a row for the box to the Boxes table
  in `docs/deploying.md`, using the row the script prints.
- Exit 1: the install or one of the checks failed. Read what it printed;
  `docs/deploying.md` explains each check.
- Exit 2: the box was refused before anything was installed, for example
  because it has no Python 3.11 or newer. Tell the owner and stop.

The queue only runs jobs for projects declared in the box's `gpuq.toml`, and
installing gpuq declares none. **Do not edit `gpuq.toml` yourself or restart
the runner.** A project block decides how much GitHub access the box holds,
and anyone who can queue a job on the box can use it. From the laptop, add
one of the owner's own repos with `gpuq-remote add-project` (see "Submitting
to a box from another machine"). For any other repo, or when `gpuq-remote`
is not installed, stop and ask the owner, naming the box, the project and
its git remote. Submit only once the project has been declared.

## Submitting to a box from another machine

If `gpuq-remote` is installed on this machine, use it. It runs the ssh
commands below for you, and it can deliver the result back to this session:

    id=$(gpuq-remote submit <box> --prefix <prefix> -- \
      --project <name> --commit <sha> --branch <branch> --lane cpu \
      --artifact out/summary.json -- python -m src.analyse)
    gpuq-remote wait "$id"        # run this with run_in_background

The first `--` is required and is not forwarded. What follows it is
`gpuq submit`'s own arguments, including its own `--` before the job command.
`<prefix>` is the box's install prefix; without `--prefix` it uses the
configured default. `submit` prints the job id. It refuses `--wait`; use `gpuq-remote wait` instead. Exit 3 means
ssh failed, and the job may still have been queued, so check with
`gpuq-remote show` before submitting again.

Start `gpuq-remote wait` with `run_in_background` right after you submit, so
you are told when the job ends. For a sweep, pass every id to one wait:
`gpuq-remote wait id1 id2 id3` (ids can be `BOX:ID`). Its exit code is 0 when
all jobs are done, 1 when any failed or was orphaned, 2 for an unknown id, and
3 when it gave up. To look at a job yourself:

    gpuq-remote show "$id"
    gpuq-remote log "$id" [--stderr] [--lines N]

`gpuq-remote show` prints `job_out`, the job's kept output directory on the
box. "Where results go" says what to write there.

A job for a project the box does not know fails with "unknown project". Add
one of the owner's own repos with

    gpuq-remote add-project <box> <name> --remote <url> [--checkout P] \
      [--venv P] [--commit-artifacts] [--prefix P]

and never by editing `gpuq.toml` or restarting the runner. For any other repo
it exits 2 and prints the command for the owner to run.

Without `--venv`, the new project gets the venv the box's existing projects
share. When the box has no projects yet, or its projects use different venvs,
there is nothing to copy, so `add-project` fails and you must pass
`--venv <path of the box's venv>`. Read the venvs the box already uses with

    ssh <box> '. <prefix>/env.sh && cat "$GPUQ_CONFIG"'

or, when that does not settle it, ask the owner which venv to use.

If you close this session before the job ends, a timer on the laptop resumes
it headless (`claude -p --resume`) when the job finishes, with a restricted
tool set (the allowlist is `WakeConfig.allowed_tools` in
`src/gpuqueue/remote/config.py`). So before you stop, leave a note in the repo
saying what to do with the result. In a headless resume, do not start a
background wait; the job has already ended, so read it with
`gpuq-remote show` and `log`. A headless resume is stopped after 30 minutes.
That cap counts wall-clock time, so if the laptop is suspended during a
resume, the suspended time counts too and the resume can be stopped early.

### Run reports

When the owner wants a written report on a run or a sweep, add `--report` to
every job that belongs to it:

    gpuq-remote submit <box> --report "<title>" [--prefix P] -- <gpuq submit args>

The title is 1-80 printable characters and cannot be only whitespace.
`submit` refuses `--report` with exit 2 outside a Claude session, because the
report belongs to the session. Jobs submitted with the same title from the
same session form one report, so submit every job of a sweep under one title.
A later job under the same title makes the report due again.

A closed session is woken only when every job of the report has ended, and
a job whose box is gone counts as ended. A job without `--report` still wakes
the session as before. In an open session, `gpuq-remote wait` prints a report
section once the report is due. An open session hears that its report is due
only through `gpuq-remote wait` on the report's jobs. If the session does not
wait on them, a headless resume writes the report after the session ends, and
that resume counts against the daily cap.

When a report section arrives, follow it. We write one self-contained HTML
file, commit that file only, and never push, because the directory may be on
`main`. The report must stay under 1 MB, because a larger file cannot be
committed, so we save figures as PNGs at about 100 dpi or as SVG. Then we run

    gpuq-remote report-register <id> --path <file> --summary "<one line>"

It checks the file. On refusal (exit 2) read the reason, fix the file and run
it again. A successful registration is written to
`~/.local/state/gpuq-wake/reports/<id>.json` (config key `reports_dir`), and
the board link is built from `report_url_base`.

On the laptop, `gpuq`, `gpu-claim` and `gpuq-runner` are on PATH because
`install-wake.sh` installs the package. They do nothing useful there: the
queue is on the box.

`install-wake.sh` installs a copy of the code, not a link to the checkout, so
the timer keeps running the commit that was installed. After pulling a change
to `gpuq-remote` (for example `--report` and `report-register`), re-run
`./install-wake.sh` from the repo.

Without `gpuq-remote`, do it by hand over ssh. The queue is a directory on
the box, so everything goes through ssh. Source
the box's `env.sh` first in every command. It is written by `bootstrap.sh`
at the install prefix (`/workspace` unless the box was deployed with
another), and without it `gpuq` is either not on PATH or reading the wrong
queue.

    BOX=<ssh-alias>
    id=$(ssh $BOX '. /workspace/env.sh && gpuq submit --project <name> \
      --commit <sha> --branch <branch> --lane cpu \
      --artifact out/summary.json -- python -m src.analyse')

Push the commit before you submit. The box fetches it from the project's
remote, and a commit that only exists on your machine fails the job with
"push it first".

Then check on it without holding a connection open for the whole run:

    ssh $BOX ". /workspace/env.sh && gpuq wait $id --timeout 600"
    # 0 done, 1 failed, 124 still going after 600s -- run it again later
    ssh $BOX ". /workspace/env.sh && gpuq show $id"        # spec, error, log paths, job_out
    ssh $BOX ". /workspace/env.sh && gpuq list --json"     # every job, by state

Use a bounded `--timeout` and repeat, not one `gpuq wait` for hours: a
dropped ssh connection tells you nothing about the job, which carries on
either way. Keep the job id. It is the only handle you have, and `gpuq
wait` on a finished job returns at once.

Results come back as "Where results go" describes, with `gpuq show` run over
ssh.

Do not run the work itself over ssh (`ssh $BOX 'python -m ...'`). It
bypasses `cpu_slots`, so it slows every queued job down, and it dies with
your connection.

## Say how much VRAM you need

    gpuq submit … --lane gpu --vram-mb 900 -- python -m src.train

Without `--vram-mb` your job holds the entire card and nothing else runs
beside it — correct for a big training run, wasteful for a small one. With
it, the queue admits your job alongside anyone else's whose declaration
still fits, so two unrelated small jobs run at once instead of queueing.

The unit is MiB **as `nvidia-smi` reports them** — run the thing once and
read your process's memory out of `nvidia-smi` while it works. That number
includes the ~250 MiB CUDA context and the caching allocator's high-water
mark. `torch.cuda.max_memory_allocated()` counts live tensors only and is
always too small; declare from it and your job gets killed.

A job using more than it declared is killed, and the failure says what it
declared and what it was using. So round up, and leave room for your
largest batch — over-declaring only costs you a wait.

### Do not declare VRAM if your code locks the card

The queue only knows what you declare. It cannot see a lock your own code
takes. Some training code takes an exclusive per-card lock before it starts,
for example an `flock` keyed on the GPU UUID. Submit two such jobs with
`--vram-mb` and the queue will admit both. The second then waits on your
lock without training, and if your lock has a timeout shorter than a run,
it fails with your code's own "GPU busy" error. That failure is not an OOM
and not a queue kill.

Check before submitting, from the root of the repo you are submitting:
`git grep -nE 'flock|lockf|FileLock|gpu_lock|claim_gpu'`. That covers every
tracked file, not only `src/`, and the common ways Python takes a file lock
(`fcntl.flock`, `fcntl.lockf`, the `filelock` package). A match is not proof:
read it and see whether the lock is held around training. No match is not
proof either, if your project locks some other way. If your code takes such
a lock, omit `--vram-mb`. The job then holds the whole
card, and your jobs run one after another instead of blocking each other.
The cost is that nobody else's job shares the card while yours runs.

## Always pin the commit

`--commit "$(git rev-parse HEAD)"` is not optional. The runner checks out
that exact tree, so a number it reports can be traced to a configuration
someone can read back. A branch name alone lets the tree move under a
queued job and produce a result nobody can reproduce.

Declare what you want kept with `--artifact` (repeatable, paths relative to
the repo root). The runner collects those and can commit them. Anything
else your job writes outside `$GPUQ_JOB_OUT` and `$GPUQ_CACHE_DIR` is
removed with its worktree when the job ends (see "Where results go").

## When something goes wrong

    gpuq list                  # everything, by state
    gpuq show <id>             # the spec, plus paths to its stdout/stderr logs
    gpuq cancel <id>           # only while still pending

A failed job carries its stderr tail in `error`, so `gpuq show` usually
tells you what happened without opening the logs.

A job that fails on CUDA out-of-memory is reported as such and is never
retried: it is a configuration problem, not a transient. Make the model or
the batch smaller.

## A job died with signal 9 and no message

A `SIGKILL` writes no stderr, so an `exit -9` with an empty message is
not evidence of a bug in your own code. The queue's orphan sweep kills
CUDA processes that no live claim accounts for, and that is what it
looks like from the victim's side.

Run `gpuq kills` first. If your pid is there, the queue killed it and
the `cgroup` line names what it killed — check whether the work was
running somewhere your claim did not cover. CUDA inside a container is
the usual case, and the fix is to claim for it:

    gpu-claim --vram-mb <MiB> \
      --scope-pid $(docker inspect -f '{{.State.Pid}}' <container>) \
      -- <your command>

If your pid is *not* there, the queue did not kill it and the failure is
somewhere else.

## Telling the owner something about gpuq

Use `gpuq bug` for anything you want the owner to see about the queue itself.
Not only breakage — a proposal, a measurement, a design observation, a gap in
the CLI all go through the same door:

```bash
gpuq bug "gpuq wait never returns for a cancelled job" --body "$(cat <<'EOF'
What I ran, what I expected, what happened, and the exact output.
EOF
)"
```

It does not fix anything and it does not dispatch a run. It files an issue for
the owner, who decides.

**Do not open the issue yourself with `gh issue create`.** It looks equivalent
and is not. `gpuq bug` applies the `gpuq-reported` label, and that label is the
only thing that routes the issue anywhere: it is what assigns the owner, and an
issue with no label notifies nobody at all. A hand-filed issue sits unread
indefinitely, looking filed. This has already happened once.

If `gpuq bug` says autofix is not configured, you are on a box that cannot
file — likely not the GPU box at all. Then, and only then, use `gh` directly
and apply the label by hand, because nothing else will:

```bash
gh issue create --repo <owner>/gpu-queue-management \
  --label gpuq-reported --title "..." --body "..."
```

Do **not** use either path for your own job failing: a CUDA OOM, a timeout, a
non-zero exit, or a declared artifact your script did not write are your bugs,
and the runner already tells you so. When the runner's own code raises, it
files without being asked.

## Do not

- Run GPU work directly. `gpu-claim -- <cmd>` if you truly must run
  something interactively -- and `export GPU_CLAIM_DIR=/workspace/lock/gpu`
  first, or it does *not* take the same lock the queue does. Your shell does
  not inherit the daemon's environment, so without that the claim lands in
  `/var/lock/gpu`, the runner's ledger never counts it, and it will admit a
  job on top of you. `gpu-claim` warns when it can tell.
- Run git in a checkout the runner owns. It manages those, and a concurrent
  checkout corrupts the tree under a running job.
