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

here="$(cd "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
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
uv_bin="$(command -v uv || true)"
if [ -z "$uv_bin" ]; then
  echo "install-wake.sh: 'uv' is not on PATH; it is needed to install gpuq-remote." >&2
  exit 1
fi

unit_dir="$HOME/.config/systemd/user"
# The unit's PATH: directories of claude, uv and gpuq-remote, without
# repeats, then the system directories. Before `uv tool install` runs,
# gpuq-remote may not exist (always the case under --dry-run), so it is
# assumed to land in ~/.local/bin, where uv puts tool executables.
path_dirs() {
  local seen=":" d out="" remote_bin
  remote_bin="$(command -v gpuq-remote || true)"
  for d in "${claude_bin%/*}" "${uv_bin%/*}" "${remote_bin:+${remote_bin%/*}}" "$HOME/.local/bin"; do
    [ -n "$d" ] || continue
    case "$seen" in *":$d:"*) continue ;; esac
    seen="$seen$d:"
    out="${out:+$out:}$d"
  done
  printf '%s' "$out"
}
# Replace @PATH_DIRS@ by splitting on it, so characters in the directories
# (such as & under bash 5.2 pattern replacement) are copied literally.
render() {
  local t before after
  t="$(<"$1")"
  before="${t%%@PATH_DIRS@*}"
  after="${t#*@PATH_DIRS@}"
  if [ "$before" = "$t" ]; then printf '%s\n' "$t"
  else printf '%s%s%s\n' "$before" "$(path_dirs)" "$after"; fi
}

run() {
  echo "+ $*"
  if [ "$dry" = 0 ]; then "$@"; fi
}

run uv tool install --python 3.12 --force --editable "$here"

service_text="$(render "$here/systemd/gpuq-wake.service")"
timer_text="$(render "$here/systemd/gpuq-wake.timer")"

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
