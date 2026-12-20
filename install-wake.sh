#!/usr/bin/env bash
# install-wake.sh — install the gpuq wake timer on this laptop.
#
# Installs a copy of this checkout's code as the `gpuq-remote` tool, writes
# the systemd user units, enables the timer, then checks that the pieces work
# the way the timer will use them (no ssh agent, a minimal PATH). The install
# is not editable, so the timer keeps running the commit installed here until
# this script is run again; re-run it after pulling a change to gpuq-remote.
#
# Usage: ./install-wake.sh [--dry-run] [BOX ...]
#   BOX        an ssh alias gpuq-remote submits to; each gets an ssh check
#   --dry-run  print the commands and unit files; change nothing
set -euo pipefail

# The script's directory, in plain bash: nothing outside bash runs before
# the claude and uv checks below, so a PATH without coreutils still reaches
# their messages (bash 5.3 also makes `cd ""` an error, which a missing
# `dirname` would produce). A bare `bash install-wake.sh` has no slash.
src="${BASH_SOURCE[0]}"
case "$src" in */*) src_dir="${src%/*}" ;; *) src_dir=. ;; esac
here="$(cd -- "${src_dir:-/}" && pwd)"
dry=0
boxes=()
for arg in "$@"; do
  case "$arg" in
    --dry-run) dry=1 ;;
    -h|--help) sed -n '2,12p' "${BASH_SOURCE[0]}"; exit 0 ;;
    -*) echo "install-wake.sh: unknown option $arg" >&2; exit 2 ;;
    *) boxes+=("$arg") ;;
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
# The unit's PATH: directories of claude, uv and ~/.local/bin (where
# `uv tool install` puts gpuq-remote and where ExecStart points), without
# repeats, then the system directories. Not `command -v gpuq-remote`: that
# can find a project venv's copy earlier on PATH.
path_dirs() {
  local seen=":" d out=""
  for d in "${claude_bin%/*}" "${uv_bin%/*}" "$HOME/.local/bin"; do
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

# Say which commit gets installed, and warn when it is not the reviewed one:
# a non-editable install copies the tree as it is now, uncommitted changes
# included.
if commit="$(git -C "$here" rev-parse --short HEAD 2>/dev/null)"; then
  echo "installing gpuq-remote from $here at commit $commit"
  if [ -n "$(git -C "$here" status --porcelain 2>/dev/null)" ]; then
    echo "install-wake.sh: warning: $here has uncommitted changes; they are installed too" >&2
  fi
  if main="$(git -C "$here" rev-parse --verify -q origin/main 2>/dev/null)" &&
     [ "$main" != "$(git -C "$here" rev-parse HEAD)" ]; then
    echo "install-wake.sh: warning: commit $commit is not origin/main ($(git -C "$here" rev-parse --short origin/main))" >&2
  fi
else
  echo "install-wake.sh: warning: $here is not a git checkout; cannot say which commit is installed" >&2
fi

run uv tool install --force --python 3.12 "$here"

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
# The owner is notified over ssh to this host (the default notify_cmd in
# src/gpuqueue/remote/config.py); without it, a stuck or failed resume
# reaches nobody.
notify_host=hermes-vm
verify "ssh to $notify_host (owner notifications) without an agent" \
  systemd-run --user --wait --collect ssh -o BatchMode=yes "$notify_host" true
echo "+ systemctl --user list-timers gpuq-wake.timer"
if [ "$dry" = 0 ]; then
  timers="$(systemctl --user list-timers gpuq-wake.timer 2>&1 || true)"
  if grep -q 'gpuq-wake.timer' <<<"$timers"; then
    echo "ok   - timer has a next run"
  else echo "FAIL - timer has a next run"; failed=1; fi
fi
exit "$failed"
