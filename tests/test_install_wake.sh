#!/usr/bin/env bash
# tests/test_install_wake.sh — run with: bash tests/test_install_wake.sh
#
# install-wake.sh changes the laptop (uv tool, systemd user units), so every
# check here uses --dry-run with HOME pointed at a temp directory, a fake
# `claude` on PATH and nothing written outside $tmp.
set -uo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
fails=0
# catches: every check below; a check that errors counts as a failure.
check() { if eval "$2"; then echo "ok   - $1"; else echo "FAIL - $1"; fails=$((fails+1)); fi; }

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/home/.local/bin" "$tmp/fakebin"
printf '#!/bin/sh\nexit 0\n' > "$tmp/home/.local/bin/claude"
chmod +x "$tmp/home/.local/bin/claude"
# uv and claude in different directories, to check the PATH line has both.
mkdir -p "$tmp/uvdir"
printf '#!/bin/sh\nexit 0\n' > "$tmp/uvdir/uv"
chmod +x "$tmp/uvdir/uv"
export HOME="$tmp/home"
# Not the inherited PATH: under `uv run` it holds a venv with its own gpuq-remote.
export PATH="$tmp/home/.local/bin:$tmp/uvdir:/usr/bin:/bin"

script="$repo/install-wake.sh"
out="$tmp/dry.out"
bash "$script" --dry-run tig-adi box2 > "$out" 2>&1
rc=$?

check "install-wake.sh exists and is executable" "[ -x '$script' ]"
# catches: a --dry-run that exits non-zero
check "--dry-run exits 0" "[ $rc -eq 0 ]"
# catches: dropping the editable install, or installing the wrong directory
check "dry-run prints the uv tool install line" \
  "grep -qF 'uv tool install --python 3.12 --force --editable $repo' '$out'"
# catches: writing the units to the wrong directory
check "dry-run names both unit paths" \
  "grep -qF '$HOME/.config/systemd/user/gpuq-wake.service' '$out' &&
   grep -qF '$HOME/.config/systemd/user/gpuq-wake.timer' '$out'"
# catches: enabling the service instead of the timer, or not enabling at all
check "dry-run prints the enable line" \
  "grep -qF 'systemctl --user enable --now gpuq-wake.timer' '$out'"
# catches: checking ssh for only the first box, or not at all
check "dry-run prints one ssh check per box" \
  "grep -qF 'systemd-run --user --wait --collect ssh -o BatchMode=yes tig-adi true' '$out' &&
   grep -qF 'systemd-run --user --wait --collect ssh -o BatchMode=yes box2 true' '$out'"
check "dry-run prints the other two checks" \
  "grep -qF 'gpuq-remote --help' '$out' &&
   grep -qF 'systemctl --user list-timers gpuq-wake.timer' '$out'"
# catches: a --dry-run that writes the units
check "dry-run writes nothing under HOME's systemd dir" \
  "[ ! -e '$HOME/.config/systemd/user' ]"
# catches: dropping KillMode=process (resumes killed when the tick exits)
check "service has KillMode=process" "grep -qx 'KillMode=process' '$out'"
# catches: dropping Persistent=true (a tick missed during suspend never runs)
check "timer has Persistent=true" "grep -qx 'Persistent=true' '$out'"
# catches: OnUnitActiveSec instead of OnCalendar, which Persistent ignores
check "timer uses OnCalendar=*:0/2" "grep -qx 'OnCalendar=\*:0/2' '$out'"
# catches: a unit PATH without uv or gpuq-remote's directory, so a resumed
# session cannot run the allowlisted `uv run` or `gpuq-remote`
check "service PATH has the claude, uv and ~/.local/bin directories, once each" \
  "grep -qxF 'Environment=PATH=$HOME/.local/bin:$tmp/uvdir:/usr/local/bin:/usr/bin:/bin' '$out'"
check "service runs gpuq-remote wake-tick" \
  "grep -qxF 'ExecStart=%h/.local/bin/gpuq-remote wake-tick' '$out'"

# catches: installing without claude on PATH
nobin="$tmp/nobin"; mkdir -p "$nobin"
ln -s "$(command -v bash)" "$nobin/bash"
check "missing claude fails with a message" \
  "! env PATH='$nobin' HOME='$tmp/empty' '$nobin/bash' '$script' --dry-run >'$tmp/nc.out' 2>&1 &&
   grep -qi 'claude' '$tmp/nc.out'"

# catches: locating the script by stripping the last path component, which
# fails for a bare `bash install-wake.sh`
mkdir -p "$tmp/copy/systemd"
cp "$repo"/systemd/gpuq-wake.* "$tmp/copy/systemd/"
cp "$script" "$tmp/copy/install-wake.sh"
(cd "$tmp/copy" && bash install-wake.sh --dry-run) > "$tmp/bare.out" 2>&1
check "runs by bare name from its own directory" \
  "grep -qF 'uv tool install --python 3.12 --force --editable $tmp/copy' '$tmp/bare.out'"
# catches: installing without uv
check "missing uv fails with a message" \
  "! env PATH='$tmp/home/.local/bin:$nobin' '$nobin/bash' '$script' --dry-run >'$tmp/nu.out' 2>&1 &&
   grep -q \"'uv'\" '$tmp/nu.out'"

# catches: allowing an editable install from a path that disappears with the worktree
mkdir -p "$HOME/.worktrees" "$HOME/.local/state/x"
ln -s "$repo" "$HOME/.worktrees/x"
bash "$HOME/.worktrees/x/install-wake.sh" --dry-run > "$tmp/wt.out" 2>&1; wt=$?
check "refuses (exit 2) under ~/.worktrees/" "[ $wt -eq 2 ]"
check "refusal says why" "grep -qi 'worktree' '$tmp/wt.out'"
ln -s "$repo" "$HOME/.local/state/x/r"
bash "$HOME/.local/state/x/r/install-wake.sh" --dry-run > "$tmp/st.out" 2>&1; st=$?
check "refuses (exit 2) under ~/.local/state/" "[ $st -eq 2 ]"

check "shellcheck-clean (skipped if absent)" \
  "! command -v shellcheck >/dev/null || shellcheck '$script' '$repo/tests/test_install_wake.sh'"

echo
if [ "$fails" -eq 0 ]; then echo "all passed"; else echo "$fails failed"; exit 1; fi
