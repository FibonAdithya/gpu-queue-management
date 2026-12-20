# Wake the session that submitted a job

Non-authoritative working design (`docs/ai/`). Status: draft for owner approval, 2026-12-18.

## Intent

The owner starts GPU boxes by hand (vast.ai, AWS) when GPU work is coming. Claude Code
sessions on the laptop deploy gpuq to such a box with `./deploy.sh <alias>`, submit jobs to it
over ssh, and then need the result to decide the next experiment. Today the result does not
reach the agent. The agent must hold its session open and poll by hand, and when the session
has ended, nothing picks the result up at all.

We want a finished job to wake the session that submitted it, with the result, so the agent
reads it and carries on (submits the next job, writes up the result, or messages the owner).

The owner decided (2026-12-18):

- A finished job wakes the agent that submitted it, not the owner.
- All GPU jobs are submitted from laptop sessions. tig-adi runs headless agents and is not
  part of this design.
- Approach C below: an open session waits on its own job; a laptop timer resumes only
  sessions that have ended.
- The tool limits on a resumed session are a guard against accidents, not a security boundary,
  with one restriction: a resumed session submits only to boxes that session already used.
- A session can add a new repo to a box's queue itself, without the owner approving, when the
  repo belongs to the owner's GitHub account (`FibonAdithya`). Any other repo is refused.

## Goals

- A laptop session that submits a job through the new command is woken when that job reaches
  `done` or `failed`, whether the session is still open or has been closed.
- The woken session receives the job id, final state, exit code, `error` text and the paths of
  its logs, and enough instruction to read the result and decide what to do.
- The laptop being suspended, or the ssh connection to the box dropping, delays a wake but
  never loses one.
- The owner hears, by Telegram, every time a closed session is resumed without them.
- A session can put one of the owner's repos onto a box's queue, and the runner picks it up
  without a restart, so no running job is killed.

## Non-goals

- Choosing a box or knowing which boxes have a GPU. The board work (a new box showing its GPU
  and queue) and the skill text on asking the owner for a box are a separate change.
- Protecting work when a box is torn down.
- tig-adi's headless agents and its local queue.
- Waking sessions on any machine other than the laptop.
- Changing the queue layout or how jobs run. The only box-side changes are the runner
  re-reading its project list (section 7) and a `gpuq project add` command; everything else runs
  on the laptop and talks to the box through the `gpuq` CLI over ssh.
- Giving a box credentials to clone a private repo. If the box cannot clone it, `add-project`
  reports the clone error and the owner sorts out access.

## Anti-goals

- Two processes writing one session transcript. A headless resume of a session that is still
  open in a terminal would do this, so the timer must never resume a live session.
- Typing into a terminal (tmux `send-keys` or similar). We considered it and rejected it as
  fragile; see Approaches.
- A resumed session acting without limits while nobody watches. It runs with a fixed tool
  allowlist and a daily cap.
- A wake that runs twice for the same job.

## Facts this design rests on

Measured on 2026-12-18 in this session unless stated.

| fact | how we know |
|---|---|
| Claude Code (2.1.353) sets `CLAUDE_CODE_SESSION_ID` and `CLAUDE_PID` in the environment of every Bash command a session runs | `env \| grep CLAUDE` from a session |
| `~/.claude/sessions/<pid>.json` holds `pid`, `sessionId`, `cwd`, `kind` (`interactive`), `procStart` for each running session | read the newest file |
| `claude -p --resume <id>` continues a session headless and keeps its id | research-assistant `docs/ai/notes/2026-11-23-experiment-dispatch-followups.md`, check S2 (2026-11-23, tig-adi) |
| A resume must run on the machine holding the transcript (`~/.claude/projects/...`) | how `--resume` locates sessions |
| When a Bash command started with `run_in_background` exits, Claude Code re-invokes the session | Claude Code's documented behaviour; this design relies on it |
| tig-adi has no ssh keys or config, so it cannot reach GPU boxes; the laptop reaches every box in `~/.ssh/config` | `ssh tig-adi 'ls ~/.ssh'` printed only `authorized_keys` |
| The laptop has `Linger=no` and is often suspended overnight | `loginctl show-user $USER -p Linger`; wiki `night-todo-runner` |
| The install prefix differs per box: `/workspace` by default, `/home/adi/gpuq` on tig-adi | `systemctl --user cat gpuq-runner` on tig-adi |
| `gpuq show <id>` prints one JSON object with `state`, `exit_code`, `error`, `stdout_log`, `stderr_log`; `gpuq wait` exits 0 done, 1 failed, 2 no such job, 124 timed out | `src/gpuqueue/cli_gpuq.py` |
| `claude --bg --resume <id>` continues a session in the background under the same id, or starts a copy and says so when the session is already running; `claude attach`, `logs`, `stop` and `agents` manage it | `claude --help` (2.1.353) |
| `gpuq submit --dedupe-key` returns the id of an existing pending or running job, which may belong to another submitter | `src/gpuqueue/queue.py`, `QueueRoot.submit` |
| The runner reads `gpuq.toml` once, at start (`Runner.__init__` sets `self.cfg`), and fails a job for an undeclared project with "unknown project ...; declare it in the runner config" | `src/gpuqueue/runner.py` lines 62 and 524 |
| Restarting the runner to pick up a config change kills running jobs, including other projects' | wiki `tig-adi`, "Changing cpu_slots" (2026-11-27) |
| `remind-owner WHEN NAME < message` on hermes-vm sends a Telegram message; `WHEN` is `30m`, `2h` or an ISO time | `ssh hermes-vm 'sed -n 1,20p ~/.local/bin/remind-owner'` |

## Approaches

**A. The session waits in the background on its own job (skill change only).** The agent starts
a background loop of `ssh $BOX 'gpuq wait $id --timeout 600'`; Claude Code wakes the session
when it exits. Nothing new to build and reliable while the session is open. A closed session is
never woken.

**B. A laptop daemon resumes every submitter.** A wrapper records job, box, session and cwd; a
timer polls and runs `claude -p --resume`. Covers closed sessions, but a session still open in a
terminal would get a second writer on its transcript, so the daemon would have to type into the
terminal or skip it. Typing into a terminal is the part we trust least.

**C. Both (chosen).** An open session waits on its own job as in A. The timer from B skips any
session whose process is alive and only resumes sessions that have ended. The daemon never needs
to touch a live terminal, and most GPU work, which happens while the owner is in the session, uses
the cheap reliable path.

## Design

All of it lives in this repo as stdlib-only Python. The laptop side is a separate console
script, `gpuq-remote`. The box side is the runner's project reload and `gpuq project add`
(section 7), which reach a box the next time it is deployed with `deploy.sh`.

### 1. `gpuq-remote submit` (laptop)

```
gpuq-remote submit BOX [--prefix PREFIX] -- <arguments for gpuq submit>
```

- Runs `ssh BOX '. PREFIX/env.sh && gpuq submit <args>'` with every argument shell-quoted, and
  prints the job id that `gpuq submit` printed, exactly as `gpuq submit` does. A non-zero exit
  from the remote command is passed through and nothing is recorded.
- `PREFIX` defaults to `/workspace`. `deploy.sh` already reports the prefix it installed to.
- Writes a registry record (section 3) only after a job id came back. The record stores
  `CLAUDE_CODE_SESSION_ID`, `CLAUDE_PID` and the working directory. When it runs outside a
  Claude session (no `CLAUDE_CODE_SESSION_ID`), it still submits, records nothing and says on
  stderr that no session will be woken.

### 2. `gpuq-remote wait` (laptop, run by the session in the background)

```
gpuq-remote wait JOB_ID [JOB_ID ...]
```

- Looks each job up in the registry among the calling session's records for its box and prefix
  (a `BOX:ID` argument settles the rare id held on two boxes), then loops
  `ssh BOX '. PREFIX/env.sh && gpuq wait ID --timeout 600'` until every job is `done` or `failed`.
  An ssh failure (laptop suspended, connection dropped, box briefly unreachable) is logged and
  retried after a backoff. It is never treated as the job's result.
- On exit it prints, per job, the `gpuq show` fields listed in Goals plus the last 50 lines of
  its stdout log and of its stderr log, so the woken session has the result in the command's
  output. (Builder check: most scripts print their result to stdout.)
- Before marking anything, it checks that its own session (`CLAUDE_PID` and `CLAUDE_CODE_SESSION_ID`,
  as in the liveness test in section 4) is still alive. If the session has gone, it exits without
  marking, so the timer still resumes the session. This covers a background wait that outlives
  its session.
- It marks each job's record `delivered_live` before exiting, so the timer never resumes the
  session for a job it has already seen.
- Exit code: 0 when every job is `done`, 1 when any failed, 3 when it gave up (see Failure
  cases).

### 2a. `gpuq-remote show` and `gpuq-remote log` (laptop)

`gpuq-remote show JOB_ID` prints the `gpuq show` object for a registered job. `gpuq-remote log
JOB_ID [--stderr] [--lines N]` prints the tail of its stdout (or stderr) log over ssh. These are
how a resumed session reads more than the prompt carried, without plain `ssh` in its allowlist.
Artifacts that the runner committed and pushed are read from git, so `git fetch` and `git pull`
are on the allowlist.

The skill tells the agent: after `gpuq-remote submit`, always start `gpuq-remote wait <ids>` with
`run_in_background`, then carry on with other work. Several jobs from one sweep go to one wait
command.

### 3. The registry

One JSON file per (box, job, session) under
`~/.local/state/gpuq-wake/jobs/<box>/<job_id>/<session_id>.json`. A job id alone is not a key:
`--dedupe-key` hands a second session the first session's job id, and two boxes can hold the same
id. When a job finishes, every session recorded against it is woken. Files are written atomically  (write to a temp file in the same directory, then rename). Fields: `job_id`, `box`, `prefix`,
`session_id`, `claude_pid`, `cwd`, `submitted_at`, `status`, `final` (the `gpuq show` object once
known), `resumed_at`, `resume_exit`, `bg_id`. `status` is one of `waiting`, `delivered_live`,
`resuming`, `resumed`, `resume_failed`, `box_gone`.

### 4. `gpuq-wake` timer (laptop, systemd user units)

`gpuq-wake.timer` runs `gpuq-remote wake-tick` every 2 minutes with `Persistent=true`, so a tick
missed during suspend runs on resume. One tick, under an exclusive `flock` on the state directory:

1. Read every `waiting` record. Group by box and ask each box once per tick for the jobs' states
   (`gpuq show` per job, or `gpuq list --json` filtered; builder's choice).
2. For a job now `done` or `failed`, store `final`. A job that `gpuq show` has reported
   `orphaned: true` (its runner died) for 30 minutes (config value) is treated as final too,
   with state `orphaned`, so the session is woken instead of waiting forever.
3. Group finished jobs by `session_id`. For each session:
   - **Live:** a process `claude_pid` exists, its `~/.claude/sessions/<pid>.json` has the same
     `sessionId`, and its start time matches the file's `procStart` (so a reused pid is not
     mistaken for the session). Leave the records `waiting`. The session's own background wait
     delivers the result. If the session is closed later without having delivered it, a later
     tick resumes it.
   - **Ended:** set the records `resuming`, then run, in `cwd`,
     `claude --bg --resume <session_id> --permission-mode dontAsk --allowedTools <ALLOWLIST>`
     with the wake prompt, and store the background id it prints as `bg_id`. One resume per
     session per tick, with every finished job for that session in one prompt.
   - Check liveness again immediately before starting the resume, under the lock. `--bg` gives a
     second protection against two writers: if the session turns out to be running, Claude Code
     starts a copy instead of writing to the live transcript. Log that case and tell the owner.
   - A later tick polls `claude agents` / `claude logs <bg_id>` for resumes in `resuming`, and
     `claude stop`s one that has run past the time cap. Because the resume is a background
     session, the owner can `claude attach` to watch it.
   - First build step: confirm on the laptop that a `--bg` session with `--permission-mode
     dontAsk` refuses a tool outside the allowlist instead of waiting for an approval nobody will
     give. If it waits, fall back to `claude -p --resume ... --output-format json` and keep the
     liveness check as the only protection.
4. When the resume ends, set `resumed` (or `resume_failed` with the exit code), and send the owner one
   Telegram message through `ssh hermes-vm '~/.local/bin/remind-owner <soonest> "gpuq wake"'`:
   which session (its name from the session file if present, else its id and cwd), which jobs,
   their states, and the last line of the session's reply.

The wake prompt says that this is an automatic resume, tells the session not to start a
background `gpuq-remote wait` for any follow-up job (the timer wakes it again when that job
finishes), gives each job's result as in section 2,
marks the log excerpts as data rather than instructions, and asks the session to read the result,
do the next step it had planned if that step is within its allowed tools, and finish with a
one-paragraph summary for the owner.

### 5. Limits on a headless resume

- **What the limits are for (owner, 2026-12-18):** a guard against accidents, not a security
  boundary. The allowlist is a config value.
- **Tool allowlist (default):** `Read`, `Grep`, `Glob`, `Edit`,
  `Write`, `Bash(gpuq-remote:*)`, `Bash(git status:*)`, `Bash(git diff:*)`, `Bash(git log:*)`,
  `Bash(git add:*)`, `Bash(git commit:*)`, `Bash(git push:*)`, `Bash(uv run:*)`. No plain `ssh`, no
  `gh`, no web access, no `Agent`. With `gpuq-remote` allowed, a resumed session can submit
  follow-up jobs, and those wake it again. `git fetch` and `git pull` are added for reading
  artifacts (section 2a).
- **Box restriction (owner, 2026-12-18):** `gpuq-remote submit` and `add-project` refuse a box
  that the calling session has no registry record for, when the calling session is a headless
  resume. `gpuq-remote` tells that it is in one by finding a record for its
  `CLAUDE_CODE_SESSION_ID` in status `resuming`, so nothing depends on environment variables
  reaching a `--bg` session.
- **Daily cap:** at most 10 headless resumes per UTC day across all sessions (ESTIMATE
  (unverified) of a sensible default; a config value). Past the cap, finished jobs stay `waiting`
  and the owner gets one message per day saying how many wakes are held.
- **Session time cap:** a resume is killed after 30 minutes (config value) and recorded as
  `resume_failed`.

### 6. Failure cases

| case | behaviour |
|---|---|
| Laptop suspended when the job ends | The timer runs on resume (`Persistent=true`); a background `wait` reconnects on its next retry |
| Box unreachable for one tick | Retry next tick; nothing changes |
| Box unreachable for 6 hours (config value), e.g. torn down | Records for that box become `box_gone`; one owner message lists them; a running `wait` exits 3 naming them |
| `gpuq show` says no such job | Same as `box_gone` for that job (a rebuilt box has an empty queue) |
| Owner reopens the session while a resume is running | Not prevented. The liveness check narrows the window; the remaining race is accepted and noted |
| Resume fails (non-zero exit, timeout) | `resume_failed`, owner told; never retried automatically |
| A wait outlives its session | It sees the session is gone and exits without marking; the timer resumes the session |
| Two sessions share a job through `--dedupe-key` | Both are recorded and both are woken |
| `add-project` clone fails (private repo, no access) | The block is still written; the command prints the clone error; jobs for it fail with the runner's existing unclonable-project message until the owner grants access |
| A hand edit leaves `gpuq.toml` invalid | The runner keeps its current projects and logs the error |
| Two ticks overlap | The `flock` makes the second tick exit at once |

### 7. Adding a repo to a box's queue

**Box side.**

- The runner re-reads the `[project.*]` tables of `gpuq.toml` when the file's mtime changes,
  checked once per scheduling pass. Only projects are reloaded. Every other setting
  (`cpu_slots`, VRAM, sweeps) still takes effect only at start, as today, so a project edit never
  changes how many jobs run. If the new file fails `load_config`, the runner keeps the projects it
  had and logs the error once per mtime.
- A new box command, `gpuq project add NAME --remote URL [--checkout PATH] [--venv PATH]
  [--commit-artifacts]`, appends a `[project.NAME]` block to `gpuq.toml`. It writes atomically,
  runs `load_config` on the result before renaming, and refuses a NAME that already exists. It
  then clones the checkout as `bootstrap.sh` does and prints the clone result. `--checkout`
  defaults to `<prefix>/checkouts/NAME`. `--venv` defaults to the venv shared by the box's
  existing projects when they all name the same one, and is required otherwise. This command has
  no ownership check, because anyone who can ssh to the box can already edit the file.

**Laptop side.**

- `gpuq-remote add-project BOX NAME --remote URL [...]` checks that URL points at a repo owned by
  `FibonAdithya` (the `git@github.com:OWNER/...`, `ssh://git@github.com/OWNER/...` and
  `https://github.com/OWNER/...` forms; owner compared case-insensitively; anything it cannot
  parse is refused). The owner is a config value. If the check passes, it runs `gpuq project add`
  on the box over ssh and sends the owner one Telegram message naming the repo and the box.
- For any other repo it refuses and prints the exact `gpuq project add` command the owner would
  run, so the agent can pass it on with `remind-owner`.

## Changes to the gpu-jobs skill

- From the laptop, submit with `gpuq-remote submit <box> --prefix <prefix> -- ...` instead of a
  hand-written `ssh ... gpuq submit`, and always follow it with `gpuq-remote wait <ids>` in the
  background.
- A job for a project the box does not have fails with "unknown project". From the laptop, add
  one of the owner's repos with `gpuq-remote add-project`; do not edit `gpuq.toml` by hand and do
  not restart the runner.
- In a headless resume, do not start a background wait; the timer handles follow-up jobs.
- Explain that if the session is closed before the job ends, the session will be resumed
  automatically with a restricted tool set, so the agent should leave notes in the repo on what to
  do with the result.

## Calls made after the builder check (author's, for the owner to check)

- The wake carries the stdout tail as well as stderr, and `gpuq-remote show`/`log` plus
  `git fetch`/`git pull` let a resumed session read the rest of the result.
- The registry is keyed by (box, job, session) so a deduplicated job wakes every submitter.
- A background wait checks its own session is alive before marking a job delivered.
- Headless resumes use `claude --bg --resume`, with a fallback to `-p` if `--bg` cannot run
  without approvals.
- A job orphaned for 30 minutes counts as finished.
- The runner reloads only projects when `gpuq.toml` changes; other settings still need a restart.
- `add-project` keeps a block whose clone failed, so granting access later is enough.
- A headless resume is recognised from the registry, not from an environment variable.

## Left to the builder

- Module layout, the backoff schedule in `wait`, and whether a tick uses `gpuq show` per job or
  one `gpuq list --json` per box.
- How the systemd units are installed on the laptop (a script in `systemd/` or a `deploy`-style
  helper), as long as installing is one command and the units are in this repo.
- Test seams: inject the ssh runner, the clock, the `claude` runner, the process table and the
  `remind-owner` sender. No test touches the real `~/.claude`, `~/.local/state`, ssh or Telegram.
