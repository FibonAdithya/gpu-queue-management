resume_mode = "print"

# How `claude --bg --resume` behaves headless (Task 0)

Non-authoritative working note (`docs/ai/`). All results MEASURED on the laptop on 2026-12-19,
Claude Code 2.1.353, in a throwaway directory under a trusted path, deleted afterwards.

## Result

Steps 2 and 3 of the plan's check both passed, so by the plan's rule the mode would be `bg`.
We chose `print` instead, because three further measurements show that `--bg` sends later wakes
to a copy of the session rather than to the session itself, which is the failure the spec's
anti-goals are about. The spec allows `print` as its fallback; its condition was "`--bg` cannot
run without approvals", and the reason here is different, so the owner should check this call.

## What we ran and saw

| check | command | result |
|---|---|---|
| prompt after `--allowedTools` | `claude --bg --resume U --permission-mode dontAsk --allowedTools Read "Run ..."` | refused, exit 1: `"Run the shell command: ..." was read as a value of --allowedTools, not as a prompt · put a prompt before --allowedTools, or after -- on its own` |
| untrusted directory | same with `--` before the prompt, cwd under the scratchpad | refused, exit 1: `Workspace not trusted. Run claude in <dir> once and accept the trust prompt, then retry.` |
| Step 2: forbidden tool | same, cwd under a trusted path | exit 0 (`backgrounded · 26b4c2ed`). After 60 s the `Bash` call was denied (`Permission to use Bash has been denied because Claude Code is running in don't ask mode`), the file was not created, the session replied and went idle. Pass. |
| Step 3: survives its unit | `systemd-run --user --wait --collect -p KillMode=process claude --bg --resume U ... -- "Reply AGAIN."` | unit ran 463 ms, exit 0; the session is hosted by Claude Code's background daemon, not by the unit. Pass. |
| finished `--bg` session | `claude agents --json --all` | stays alive with `"status": "idle"`; `"state"` was `"blocked"` (task refused) or `"done"`. It keeps `~/.claude/sessions/<pid>.json` with `"kind": "bg"` |
| resume while an earlier `--bg` resume is idle | Step 3's command | started a copy with a new session id (`66a0f4a1-...`); the original session was not continued |
| resume a stopped former `--bg` session with flags | `claude stop 26b4c2ed` then `claude --bg --resume U --permission-mode dontAsk --allowedTools Read -- "Reply THIRD."` | `note: background session 26b4c2ed keeps its own saved options, so the flags you passed started a copy as e363ecd5. Without flags, the same command continues 26b4c2ed itself.` |
| `-p` resume of that same session | `echo "<prompt>" \| claude -p --resume U --permission-mode dontAsk --allowedTools Read --output-format json` | exit 0; JSON with `session_id` equal to U, `is_error: false`, `subtype: "success"`, `result` (the reply), and `permission_denials` listing the refused `Bash` call; the reply is in U's transcript |

`claude stop <id>` prints `stopped <id>` and exits 0, also for an already stopped session.
`claude logs <id>` prints raw terminal output (escape codes), not usable for parsing.
`claude agents` without `--json` refuses to run without a terminal.

## Why `bg` would misdeliver

- A `--bg` session does not exit after its turn. Its session file stays, so the liveness test in
  spec §4 would report it live, and no later wake would resume it until something stops it.
- If it is still idle when the next wake comes, `--bg --resume` starts a copy.
- After it is stopped, `--bg --resume` with our flags still starts a copy, because the session
  keeps its saved options. Resuming without flags would reuse the options saved at the first
  wake, so a change to `allowed_tools` would never reach that session.

Each copy has a new session id, so the wake would land in a transcript the owner does not know
about, and the registry's session id would no longer match the session that acted.

## Consequences for the build

- Task 9 uses `print` mode as the plan specifies it: prompt on stdin, `--output-format json`,
  started with `start_new_session=True`, stdout to `<state_dir>/resumes/<sid>.json`. Finished
  means the process is gone; exit 0 when the file parses with `"is_error": false`; the reply is
  `result`.
- `--allowedTools` is variadic. We pass it one comma-joined value, as the CLI's own error advises,
  so no later argument can be read as a tool.
- `-p` does not ask about workspace trust, so `print` mode also works in a directory the owner
  never opened interactively.
- The cost: the owner cannot `claude attach` to a running wake. They can read it with
  `claude --resume <session_id>` after it ends.
