#!/usr/bin/env bash
# install-wake.sh — install the gpuq wake timer on this laptop.
#
# Installs this checkout as the `gpuq-remote` tool, writes the systemd user
# units, enables the timer, then checks that the pieces work the way the
# timer will use them (no ssh agent, a minimal PATH).
#
# Usage: ./install-wake.sh [--dry-run] [BOX ...]
#   BOX        an ssh alias gpuq-remote submits to; each gets an ssh check
#   --dry-run  print the commands and unit files; change nothing
set -euo pipefail

here="$(cd "${BASH_SOURCE[0]%/*}" && pwd)"
physical="$(cd "$here" && pwd -P)"
dry=0
boxes=()
for arg in "$@"; do
  case "$arg" in
    --dry-run) dry=1 ;;
    -h|--help) sed -n '2,10p' "${BASH_SOURCE[0]}"; exit 0 ;;
    -*) echo "install-wake.sh: unknown option $arg" >&2; exit 2 ;;
    *) boxes+=("$arg") ;;
  esac
done

# An editable install points at this directory, so it breaks when the
# directory is removed, as worktrees are.
for dir in "$here" "$physical"; do
  case "$dir" in
    "$HOME"/.worktrees/*|"$HOME"/.local/state/*)
      echo "install-wake.sh: $dir is a worktree path that goes away; an editable" >&2
      echo "install from it breaks when the worktree is removed. Run it from a" >&2
      echo "normal checkout of the repo instead." >&2
      exit 2 ;;
  esac
done

claude_bin="$(command -v claude || true)"
if [ -z "$claude_bin" ]; then
  echo "install-wake.sh: 'claude' is not on PATH; the timer could not resume sessions." >&2
  exit 1
fi
claude_dir="${claude_bin%/*}"

unit_dir="$HOME/.config/systemd/user"
render() { local t; t="$(<"$1")"; printf '%s\n' "${t//@CLAUDE_DIR@/$claude_dir}"; }

run() {
  echo "+ $*"
  if [ "$dry" = 0 ]; then "$@"; fi
}

service_text="$(render "$here/systemd/gpuq-wake.service")"
timer_text="$(render "$here/systemd/gpuq-wake.timer")"

run uv tool install --python 3.12 --force --editable "$here"

for name in gpuq-wake.service gpuq-wake.timer; do
  echo "+ write $unit_dir/$name"
  if [ "$dry" = 1 ]; then
    if [ "$name" = gpuq-wake.service ]; then printf '%s\n' "$service_text"
    else printf '%s\n' "$timer_text"; fi
  fi
done
if [ "$dry" = 0 ]; then
  mkdir -p "$unit_dir"
  printf '%s\n' "$service_text" > "$unit_dir/gpuq-wake.service"
  printf '%s\n' "$timer_text" > "$unit_dir/gpuq-wake.timer"
fi

run systemctl --user daemon-reload
run systemctl --user enable --now gpuq-wake.timer

failed=0
verify() {
  local label="$1"; shift
  echo "+ $*"
  if [ "$dry" = 1 ]; then return 0; fi
  if "$@" >/dev/null 2>&1; then echo "ok   - $label"
  else echo "FAIL - $label"; failed=1; fi
}
verify "gpuq-remote runs" gpuq-remote --help
# systemd-run has no ssh agent, as the timer's service has none, so a key
# that needs one fails here and not at 3 a.m.
for box in "${boxes[@]}"; do
  verify "ssh to $box without an agent" \
    systemd-run --user --wait --collect ssh -o BatchMode=yes "$box" true
done
echo "+ systemctl --user list-timers gpuq-wake.timer"
if [ "$dry" = 0 ]; then
  timers="$(systemctl --user list-timers gpuq-wake.timer 2>&1 || true)"
  if grep -q 'gpuq-wake.timer' <<<"$timers"; then
    echo "ok   - timer has a next run"
  else echo "FAIL - timer has a next run"; failed=1; fi
fi
exit "$failed"
