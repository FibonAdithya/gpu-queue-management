# gpu-queue-management

Host-level GPU arbitration and job queueing for shared single-GPU boxes.

One machine, one card, several people or agents who all want to train
something. This provides the two pieces that makes that workable: an advisory
lock so nothing accidentally shares the card, and a queue so work waits its
turn without anyone sitting on an ssh session.

It is deliberately small and deliberately boring. The queue is a directory
tree. The lock is `flock`. There is no database and no network service.

## Why it is not inside the project that uses it

A lock is only correct if every participant derives the same key and uses the
same path. Vendored copies drift, and two copies that disagree hold *different*
locks for the *same* card — isolation that looks correct and is not. One shared
installation makes that impossible rather than merely unlikely.

The queue generalizes for the same reason: the runner executes job specs and
knows nothing about any particular model or dataset, so a second project on the
same box should get scheduling without reimplementing it.

## Components

| | |
|---|---|
| `gpu-claim` | Advisory lock keyed on the GPU UUID, with a preflight that refuses to start on an unledgered CUDA process. Wraps any command. |
| `gpuq` | Submit, list, inspect and cancel jobs. |
| `gpuq-runner` | Daemon kept alive by supervisor or systemd. Admits CPU jobs concurrently and GPU jobs against their declared VRAM, reaps dead claims, commits artifacts. |
| `deploy.sh` | Takes a named ssh box to a *verified* installation: probes it, chooses the interpreter, runs `bootstrap.sh` there, then establishes what the box actually enforces. |
| `bootstrap.sh` | Takes a bare box to a working runner, idempotently. Runs on the box; `deploy.sh` is what calls it. |
| `gpuq-remote` | Laptop side. Submits jobs to a box over ssh, `wait` reports results to an open Claude session, and a timer (`wake-tick`) resumes ended sessions headless. `submit --report "<title>"` groups jobs into a run report: the session is woken once every job of the report has ended, writes the report, and registers it with `report-register <id> --path <file> --summary "<line>"` (registrations go to `~/.local/state/gpuq-wake/reports/`, links use `report_url_base`). |
| `install-wake.sh` | Installs a copy of this checkout's `gpuq-remote` (not editable; it prints the commit and warns when that is not `origin/main` or the tree is dirty) and the systemd user timer on the laptop, then checks that ssh works without an agent. Re-run it after pulling a change to `gpuq-remote`. |
| `bugreport.py` / `bugfiler.py` | When gpuq's own code raises, file a GitHub issue carrying the traceback and a dedup signature so a headless Claude Code run can open a PR against it. Off unless configured; see `docs/specs/2026-08-05-autofix-design.md`. |

## Status

Implemented. To put it on your own GPU box, run `./deploy.sh <ssh-alias>` — it
assumes nothing about the host beyond that alias. `docs/deploying.md` is what
it is doing and why. See `docs/design.md` for
the architecture and `docs/plans/` for the implementation plan.

Needs Python 3.11+ (stdlib `tomllib`). If the box's `python3` is older,
point `bootstrap.sh` at the right one with `PYTHON=/path/to/python3.11`.
The interpreter does not need pip: without it, `bootstrap.sh` installs
into a venv it creates under the prefix.

The runner records what the box and each job used under `<queue root>/usage`;
`docs/design.md` describes the files. Two keys under `[queue]` in
`gpuq.toml` control it, and a config without them gets these values:

    usage_interval_s = 15   # seconds between readings; 0 turns recording off
    usage_keep_days = 14    # days of readings kept; the list of runs is never deleted

A box with no GPU works as a CPU job queue. `deploy.sh` verifies it as
such, and `skills/gpu-jobs/SKILL.md` covers submitting to it over ssh.

A GPU job may declare what it needs, and jobs are admitted while their
declarations fit the card:

    gpuq submit --lane gpu --vram-mb 512 ...

Declare nothing and you get the whole card, as before. Declarations are in
MiB as `nvidia-smi` reports them, and a job using more than it declared is
killed and told so. See `docs/specs/2026-08-10-vram-admission-design.md`.
