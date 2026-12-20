# Live check of the gpuq wake timer (plan Task 11)

Run on 2026-12-20, 17:29–17:39 UTC. We ran it from the laptop against tig-adi, at `main` `1a3bdf8`
(the merge of PR #31). Every result below is MEASURED in that run, and the command that produced
it is given with it.

## Result

Every step we could check from the laptop passed. The one check we did not make is whether the
Telegram message for each wake arrived, which plan Task 11 asks for: the notify command returned
success each time, but nobody looked at Telegram. An open session got its result from a background
`gpuq-remote wait`. A closed session was resumed by the timer, submitted a follow-up job from
inside the resume, and was resumed again when that job finished, keeping its session id both
times. `gpuq-remote add-project` added a project to tig-adi, and the runner admitted a job for it
without a restart.

| claim | value | MEASURED / ESTIMATED | command or file | when |
|---|---|---|---|---|
| tig-adi had no pending or running job before the redeploy | none | MEASURED | `gpuq list \| grep -v '^done\|^failed'` on tig-adi | 17:29 |
| redeploy puts tig-adi on the merge commit and restarts the runner | `1a3bdf8`, runner active since 17:30:12, MainPID 3431983 | MEASURED | `./deploy.sh tig-adi --prefix /home/adi/gpuq --ref main`, then `systemctl --user show gpuq-runner` | 17:30 |
| `install-wake.sh` checks | 4/4 `ok` (gpuq-remote runs, ssh to tig-adi and to hermes-vm without an agent, timer has a next run), exit 0 | MEASURED | `./install-wake.sh tig-adi` | 17:31 |
| open session: background wait delivers the result | stdout block `RESULT-OK`, `wait` exit 0, record `delivered_live` | MEASURED | `gpuq-remote wait wake-live-open-1` in this session | 17:34 |
| closed session: first wake | record `waiting` → `resuming` → `resumed`, resume exit 0, `notified` true | MEASURED | records under `~/.local/state/gpuq-wake/jobs/tig-adi/wake-live-closed-1/` | 17:34–17:36 |
| a follow-up job submitted inside the headless resume is recorded and wakes the session again | `wake-live-followup-1` `resumed`, resume exit 0, `notified` true | MEASURED | records under `.../wake-live-followup-1/` | 17:36–17:38 |
| both wakes resume the same session id | `65db02a8-…` in both records and in the resume's JSON output | MEASURED | `~/.local/state/gpuq-wake/resumes/<sid>.json` | 17:38 |
| the transcript holds both wake prompts as user turns | 2, at 17:34:18Z and 17:36:14Z | MEASURED | count of `type: user` lines containing the wake prompt in `~/.claude/projects/…wake-closed/<sid>.jsonl` | 17:39 |
| the daily cap counter counts both resumes | `"started": 2` | MEASURED | `~/.local/state/gpuq-wake/caps.json` | 17:38 |
| resumes keep running after the oneshot tick unit stops | journal: `Unit process 1764122 (claude) remains running after unit stopped` | MEASURED | `journalctl --user -u gpuq-wake.service` | 17:34 |
| `add-project` adds a project and clones it without a runner restart | `added wake-smoke`, checkout at `0764333`, runner still MainPID 3431983 | MEASURED | `gpuq-remote add-project tig-adi wake-smoke --remote https://github.com/FibonAdithya/wgan-synthetic.git --venv /home/adi/gpuq/venvs/wgan-synthetic --prefix /home/adi/gpuq` | 17:33 |
| the runner admits a job for the new project | `wake-smoke-1` `done`, stdout `SMOKE-OK` | MEASURED | `gpuq submit --project wake-smoke …` on tig-adi | 17:33 |
| owner notifications | notify command returned success for both wakes and for `add-project` | MEASURED | `notified: true` in both records; `add-project` printed no "could not notify" | 17:38 |
| the Telegram messages arrived | not checked from here | ESTIMATED (unverified) | owner's Telegram | — |

## How we ran it

All jobs used project `wgan-synthetic` at `0764333` on the CPU lane, because its repo is public
and it makes no artifact commits, so a test job has no side effects. We could not use `ra-smoke`,
because its GitHub repo no longer exists.

- **Open session.** This session submitted `wake-live-open-1` (`sleep 180; echo RESULT-OK`) and
  ran `gpuq-remote wait wake-live-open-1` in the background.
- **Closed session.** We started a throwaway headless session in a scratch directory with
  `claude -p --permission-mode dontAsk --allowedTools 'Bash(gpuq-remote:*)'`. Its prompt told it
  to submit `wake-live-closed-1` (`sleep 120; echo RESULT-OK`) and stop. The prompt also gave
  it a plan for later: on `RESULT-OK`, submit `wake-live-followup-1` (`sleep 60; echo
  FOLLOWUP-OK`), and on that result only summarise. The session exited at once, so the timer
  had to resume it for each job. The first resume submitted the follow-up and did not start a
  `wait`, as the wake prompt asks. The second resume summarised both results and submitted
  nothing.
- **Add a project.** We backed up tig-adi's config to `gpuq.toml.bak-wake-smoke-20261220`, ran
  `gpuq-remote add-project`, then submitted `wake-smoke-1` (`echo SMOKE-OK`) to the new project.

## Things we noticed

- `deploy.sh` at `1a3bdf8` reports `gpuq list nonzero FAIL` for tig-adi, although `gpuq list`
  exits 0 there. Its verify step exports `GPUQ_CONFIG` but not `QUEUE_ROOT`, so `gpuq list`
  falls back to `/workspace/queue` and gets permission denied. A change on
  `feat/cpu-only-boxes`, not yet committed on 2026-12-20, adds the missing export.
- The journal also shows a `hermes-wiki` process left in the wake unit's cgroup after a tick.
  It is the `SessionEnd` hook in `~/.claude/settings.json` (`hermes-wiki session-end`, 10 s
  timeout), which the resumed session runs as it exits. `KillMode=process` leaves it running, as
  it does the resume.
- `[project.wake-smoke]` stays in tig-adi's `gpuq.toml`, because gpuq has no `project remove`.
  To remove it, restore the backup or delete the block. The runner picks up either change on its
  next tick.
