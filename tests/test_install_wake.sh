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
# catches: an editable install (the timer would run whatever the checkout has
# checked out), or installing the wrong directory
check "dry-run prints the non-editable uv tool install line" \
  "grep -qxF '+ uv tool install --force --python 3.12 $repo' '$out'"
# catches: not saying which commit is installed
check "dry-run prints the commit it installs" \
  "grep -qF 'installing gpuq-remote from $repo at commit $(git -C "$repo" rev-parse --short HEAD)' '$out'"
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
# catches: no check that the owner can be notified, or one with an agent/prompt
check "dry-run prints the notify-host ssh check" \
  "grep -qxF '+ systemd-run --user --wait --collect ssh -o BatchMode=yes hermes-vm true' '$out'"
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

# catches: taking the unit PATH's gpuq-remote directory from `command -v
# gpuq-remote`, which finds a project venv's copy when one is earlier on PATH
mkdir -p "$tmp/venv/bin"
printf '#!/bin/sh\nexit 0\n' > "$tmp/venv/bin/gpuq-remote"
chmod +x "$tmp/venv/bin/gpuq-remote"
env PATH="$tmp/venv/bin:$PATH" bash "$script" --dry-run > "$tmp/venv.out" 2>&1
check "a venv gpuq-remote earlier on PATH stays out of the unit PATH" \
  "grep -qxF 'Environment=PATH=$HOME/.local/bin:$tmp/uvdir:/usr/local/bin:/usr/bin:/bin' '$tmp/venv.out' &&
   ! grep -qF '$tmp/venv' '$tmp/venv.out'"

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
  "grep -qxF '+ uv tool install --force --python 3.12 $tmp/copy' '$tmp/bare.out'"
# catches: failing (set -e) when the directory is not a git checkout
check "outside a git checkout it warns and still installs" \
  "grep -qF 'not a git checkout' '$tmp/bare.out'"
# catches: installing without uv
check "missing uv fails with a message" \
  "! env PATH='$tmp/home/.local/bin:$nobin' '$nobin/bash' '$script' --dry-run >'$tmp/nu.out' 2>&1 &&
   grep -q \"'uv'\" '$tmp/nu.out'"

# A git copy whose origin/main is an older commit, to check the warnings.
g="$tmp/gitcopy"
mkdir -p "$g/systemd"
cp "$repo"/systemd/gpuq-wake.* "$g/systemd/"
cp "$script" "$g/install-wake.sh"
gc() { git -C "$g" -c user.name=t -c user.email=t@example.invalid -c commit.gpgsign=false "$@" >/dev/null 2>&1; }
gc init -q
gc add install-wake.sh systemd
gc commit -q --no-verify -m one
gc update-ref refs/remotes/origin/main HEAD
bash "$g/install-wake.sh" --dry-run > "$tmp/g1.out" 2>&1; g1=$?
# catches: warning about a clean checkout at origin/main
check "clean checkout at origin/main: exit 0, no warning" \
  "[ $g1 -eq 0 ] && ! grep -q 'warning' '$tmp/g1.out'"
echo x >> "$g/install-wake.sh"
gc commit -q --no-verify -am two
echo dirty > "$g/untracked.txt"
bash "$g/install-wake.sh" --dry-run > "$tmp/g2.out" 2>&1; g2=$?
# catches: failing instead of warning, or no warning when HEAD is not origin/main
check "HEAD ahead of origin/main: exit 0 and a warning" \
  "[ $g2 -eq 0 ] && grep -qF 'is not origin/main' '$tmp/g2.out'"
# catches: no warning for a dirty tree, whose changes the copy includes
check "dirty tree: a warning" "grep -qF 'uncommitted changes' '$tmp/g2.out'"
gc update-ref -d refs/remotes/origin/main
bash "$g/install-wake.sh" --dry-run > "$tmp/g3.out" 2>&1; g3=$?
# catches: failing or warning when there is no origin/main at all
check "no origin/main: exit 0, no origin warning" \
  "[ $g3 -eq 0 ] && ! grep -q 'origin/main' '$tmp/g3.out'"

check "shellcheck-clean (skipped if absent)" \
  "! command -v shellcheck >/dev/null || shellcheck '$script' '$repo/tests/test_install_wake.sh'"

echo
if [ "$fails" -eq 0 ]; then echo "all passed"; else echo "$fails failed"; exit 1; fi
