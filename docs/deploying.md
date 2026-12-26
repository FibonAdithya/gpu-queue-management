# Deploying to a remote GPU box

A running document. It covers taking this repo to *any* remote box — with a
GPU, or without one as a [CPU job queue](#a-box-with-no-gpu) —
nothing here is specific to one host. Add a row to [Boxes](#boxes) when you
deploy somewhere new, and add to [Gotchas](#gotchas) when something bites you.

Host identity lives in exactly one place: an ssh alias. Everything below is
written against `$BOX`, so pointing this at a different machine is a one-line
change.

```bash
export BOX=my-gpu-box     # an alias in ~/.ssh/config
```

## 0. The short version

`./deploy.sh` does steps 1, 2, 3 and 5 in one pass, and is safe to re-run:

```bash
./deploy.sh $BOX                 # probe, install, verify, report
./deploy.sh $BOX --probe-only    # read the box, change nothing
./deploy.sh $BOX --verify-only   # re-check an existing install
```

It reads the box, picks the interpreter itself, runs `bootstrap.sh` there,
then establishes what the box actually gives you and prints a verdict plus a
row for [Boxes](#boxes). Exit status is 0 verified, 1 a check failed, 2 the
box was refused before anything was installed.

Step 4 is deliberately not automated: declaring a project decides how much
GitHub access the box holds, and anyone who can queue a job can use it. That
is a decision, not a step.

The rest of this document is what `deploy.sh` is doing and why. Read it when
a check comes back WARN, when you are deploying somewhere unusual, or when
you want to do it by hand.

## 1. Check the box before installing

`./deploy.sh $BOX --probe-only` runs this and interprets the answers. By
hand, it answers every question the design depends on and changes nothing:

```bash
ssh $BOX 'bash -s' <<'EOF'
echo "== interpreters =="
for p in python python3 python3.11 python3.12 python3.13; do
  command -v $p >/dev/null 2>&1 && echo "$p -> $($p -V 2>&1)"
done
ls -d /venv/* 2>/dev/null    # image-provided environments, if any
echo "== GPU =="
nvidia-smi -L || echo "NO nvidia-smi"
nvidia-smi --query-gpu=uuid --format=csv,noheader
echo "== can it enumerate CUDA processes? =="
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader
echo "== does it report a total? (capacity discovery) =="
nvidia-smi --query-gpu=memory.total --format=csv,noheader
echo "== pip, or the means to get it =="
python3 -c 'import pip' && echo pip; python3 -c 'import ensurepip' && echo ensurepip
echo "== supervisor / systemd / git =="
command -v supervisord supervisorctl; ls -d /etc/supervisor/conf.d
ls -d /run/systemd/system && command -v systemctl; git --version
echo "== workspace =="
ls -d /workspace && touch /workspace/.probe && rm /workspace/.probe && echo writable
EOF
```

What the answers mean:

| Check | Requirement | If it fails |
|---|---|---|
| A Python **3.11+** | stdlib `tomllib`; there is no `tomli` fallback | Use another interpreter on the box (step 3), or install one |
| pip in that Python | How the runner is installed | Not a refusal. `bootstrap.sh` creates `$GPUQ_PREFIX/venv` and installs there; see [No pip](#an-interpreter-with-no-pip) |
| `nvidia-smi -L` | GPU identity comes from here — torch is never imported | Without it the GPU lane refuses every job, by design. The CPU lane is unaffected; see [A box with no GPU](#a-box-with-no-gpu) |
| `--query-compute-apps` | Decides whether preflight is a real guard | See [Preflight](#preflight-is-only-as-good-as-nvidia-smi) below |
| `--query-gpu=memory.total` | Capacity discovery for the GPU lane | Must print like `8188 MiB`. See [Capacity discovery](#capacity-discovery-fails-quietly) below |
| supervisor, or a running systemd | How the runner is kept alive | With neither, `./bootstrap.sh --init none` and run `gpuq-runner` yourself |
| `/workspace` writable | Default prefix for queue, locks, checkouts | Set `GPUQ_PREFIX` to somewhere writable |

### Capacity discovery fails quietly

Confirm on the box, once, before believing the GPU lane shares anything:

```bash
gpu-claim --status                       # should print an empty ledger, not an error
python3 -c 'from gpuqueue.gpuid import total_vram_mb; print(total_vram_mb())'
```

The second command must print the card's total in MiB. If it prints `None`,
`gpuq` cannot size the card, and **every GPU job is admitted exclusively** —
the lane behaves exactly as it did before declarations existed. Nothing
errors and nothing warns at submit time; jobs simply queue behind each other
while `gpuq list` looks entirely healthy. That is the one failure in this
feature that is invisible from the outside, which is why it is worth one
command up front.

`total_vram_mb` parses `nvidia-smi --query-gpu=memory.total`, expecting a
line like `8188 MiB`. A driver that words it differently returns `None` by
the same path as a missing binary. Set `[queue].gpu_vram_mb` explicitly to
override, and prefer a number the driver will actually hand out rather than
the nameplate total.

### Preflight is only as good as nvidia-smi

`--query-compute-apps` behaves four ways, and the difference matters:

- **Lists processes, with pids you can find in `/proc`** → preflight is a real
  guard and so is everything built on it. It will refuse to start when a
  stranger holds the card, naming the pid.
- **Lists processes, with pids you cannot find in `/proc`** → the driver is
  reporting the *host's* pid namespace into your container. Preflight still
  refuses a busy card, but every other pid-keyed mechanism silently stops
  working — including on your own jobs. See
  [Host pids](#nvidia-smi-may-report-pids-from-the-hosts-namespace) below;
  this one is worth the two commands it takes to rule out.
- **Empty, exit 0** → the card is idle. Verify it can *actually* see processes,
  because a container that cannot will also look like this. Start a CUDA
  process and re-run the query. If your own process does not appear, treat it
  as the `[Not Supported]` case.
- **`[Not Supported]` or missing** → preflight degrades to a warning and the
  advisory lock is all you have. Everything still works; accidental contention
  just fails later and less legibly.

### nvidia-smi may report pids from the host's namespace

An unprivileged container can be shown compute apps it cannot address. The
check is two commands, and the answer is unambiguous:

```bash
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader
# 3006382, 614 MiB, [Not Found]        <-- a pid, and a name it could not resolve
ls -d /proc/3006382                     # No such file or directory
```

`[Not Found]` as the process name beside a live allocation is the tell: the
driver can see the process, and your `/proc` cannot. Measured on `tig-gpu`
(2026-09-16), where one CUDA process was pid **2245** inside the container
and pid **3006382** to `nvidia-smi`.

Every pid-keyed mechanism in gpuq compares those two numbers, because
`ledger.attribute` charges an `nvidia-smi` pid to the claim record whose
`usage_pid` tree contains it. Across a namespace boundary the two sets never
intersect, so *every* CUDA process on the box reads as unledgered — a
stranger's and your own alike. Three consequences, in descending order of how
much they cost you:

- **VRAM sharing stops working, and this is the one that bites.** As soon as
  any claim's CUDA work is actually on the card, the holder's own process
  reads as an unledgered stranger, and preflight refuses the *next* claim.
  Measured: with a `--vram-mb 1000` claim held on a 12288 MiB card,
  a second `gpu-claim --vram-mb 1000` — 1 of 2 job slots, 1000 of 11776
  MiB — exited **69**, naming the first holder's own pid. The GPU lane
  degrades to one job at a time. Jobs *queue* rather than fail, since the
  runner defers on `PreflightFailed` rather than failing the spec, so this
  costs throughput and not correctness.
- **The orphan sweep is inert.** Every CUDA process is a victim, and every
  SIGTERM gets ESRCH against a pid that does not exist locally. `_signal`
  swallows ESRCH by design, so nothing is killed, nothing is escalated, and
  nothing is logged. Measured: an unclaimed CUDA process survived 140s —
  more than two 60s sweep intervals — with `gpuq kills` reporting
  `no kills recorded` and not one line in the runner log. Note that the
  silence is total: there is no symptom to notice in passing.
- **`enforce_vram` is inert**, by the same missing attribution — a job's
  usage is never charged to it, so it is never convicted.

None of this touches what the advisory lock itself guarantees. `flock` and the
ledger are keyed on the GPU UUID, not on pids, so exclusive claims still
serialize correctly and two jobs still never overlap. What you lose is the
capacity layer on top: treat such a box as one-GPU-job-at-a-time and do not
rely on `gpu_max_jobs`, `--vram-mb` admission, or orphan protection.

Setting `gpu_max_jobs = 1` makes that explicit rather than emergent. It
changes no behaviour — preflight is already enforcing it — but it stops
`gpuq` describing a capacity the box cannot deliver.

## 2. Get the code onto the box

`deploy.sh` does this, cloning over HTTPS at the current branch. Note that it
deploys **the branch, not your local HEAD** — the box clones from origin and
cannot check out a commit you have not pushed; it warns when the two differ.

By hand, either is fine. Neither publishes anything.

```bash
# from a clone (the box needs read access to the remote)
ssh $BOX 'git clone <this-repo-url> /workspace/gpu-queue-management'

# or push the working tree straight over ssh
rsync -az --exclude .venv --exclude __pycache__ --exclude .pytest_cache \
  --exclude '*.egg-info' ./ $BOX:/workspace/gpu-queue-management/
```

If you rsync, git may complain about `dubious ownership` because file uids came
from your machine:

```bash
ssh $BOX 'chown -R root:root /workspace/gpu-queue-management &&
          git config --global --add safe.directory /workspace/gpu-queue-management'
```

## 3. Choose the interpreter, then bootstrap

**Do not assume `python3` is the right one.** Many ML images ship a separate
environment holding torch, and that is usually where the runner belongs — this
package has no dependencies, so installing into it cannot conflict with the ML
stack.

This is the choice `deploy.sh` makes for you: among interpreters that are
3.11+, one with pip beats one without, then one holding torch wins, and ties
break to the highest version. `--python` overrides it.

```bash
ssh $BOX 'cd /workspace/gpu-queue-management &&
          PYTHON=/venv/main/bin/python ./bootstrap.sh --dry-run'   # look first
ssh $BOX 'cd /workspace/gpu-queue-management &&
          PYTHON=/venv/main/bin/python ./bootstrap.sh'
```

`bootstrap.sh` is idempotent — rerun it as often as you like. It honours:

| Variable | Default | |
|---|---|---|
| `PYTHON` | `python3` | Interpreter the runner is installed into. Must be 3.11+ |
| `GPUQ_PREFIX` | `/workspace` | Everything else derives from this |
| `QUEUE_ROOT` | `$GPUQ_PREFIX/queue` | |
| `GPU_CLAIM_DIR` | `$GPUQ_PREFIX/lock/gpu` | Must be identical for **every** participant on the box, or you have two locks for one card. An interactive shell does not inherit the daemon's -- see below |
| `GPUQ_CONFIG` | `$GPUQ_PREFIX/gpuq.toml` | Written once, never overwritten |
| `GPUQ_SKILLS_DIR` | `~/.claude/skills` | Where the agent skill is installed |
| `SUPERVISOR_CONF_DIR` | `/etc/supervisor/conf.d` | |
| `SYSTEMD_UNIT_DIR` | `/etc/systemd/system` as root, else `~/.config/systemd/user` | |
| `GPUQ_VENV` | `$GPUQ_PREFIX/venv` | Only used when `PYTHON` has no pip |
| `GET_PIP_URL` | `https://bootstrap.pypa.io/get-pip.py` | Only fetched when `PYTHON` has neither pip nor `ensurepip`. Point it at a mirror on a box that cannot reach pypa.io |

Flags: `--dry-run`, and `--init supervisor|systemd|none`. `--no-supervisor`
is the older spelling of `--init none` and still works.
`--restart-running-jobs` is described under
[Updating a box](#updating-a-box).

It also writes `$GPUQ_PREFIX/env.sh`, which exports `PATH`, `QUEUE_ROOT`,
`GPU_CLAIM_DIR` and `GPUQ_CONFIG` as this install uses them. Source it in
any shell or ssh command that runs `gpuq` or `gpu-claim`:
`ssh $BOX '. /workspace/env.sh && gpuq list'`. It is rewritten on every run.

### An interpreter with no pip

Debian and Ubuntu ship `python3` without pip, and without `ensurepip`
unless `python3-venv` is installed, so `python3 -m venv` fails on the same
boxes. `bootstrap.sh` handles both and never modifies the interpreter it
was given:

1. `PYTHON` has pip: install into it, as before.
2. No pip, but `ensurepip`: create `$GPUQ_VENV` and install into that.
3. Neither: create `$GPUQ_VENV` with `--without-pip`, fetch `get-pip.py`
   from `GET_PIP_URL` and run it with the venv's interpreter.

In cases 2 and 3 the runner lives in the venv, and the last line but one of
bootstrap's output says so (`runner python: …`). `deploy.sh` reads that
line and verifies against the venv. If the fetch in case 3 fails,
bootstrap stops and names the package to install instead.

The venv holds gpuq and nothing else. Jobs get their own interpreter from
the project's `venv` key (step 4), not from this one.

### supervisor or systemd

Left to choose, `bootstrap.sh` uses supervisor wherever `supervisorctl`
exists, and systemd only when supervisor is absent and systemd is the
running init (`/run/systemd/system` exists — a `systemctl` binary alone is
not enough, container images ship one with no manager behind it). With
neither it installs the supervisor program file and does not start it.
`deploy.sh` makes the same choice from its probe and passes it as `--init`.

Under systemd, root gets a system unit. Anyone else gets a user unit, which
stops at logout unless lingering is on; bootstrap prints the command:

```bash
sudo loginctl enable-linger $USER
```

`deploy.sh` checks this in verify: a user unit with lingering off gets a
`lingering off WARN` row under `runner RUNNING`, because the unit is active
only for as long as the ssh session that asked.

Day to day, where the supervisor instructions in this document say
`supervisorctl status|restart gpuq-runner`, use
`systemctl status|restart gpuq-runner` (add `--user` for a user unit). The
runner log is at `$QUEUE_ROOT/logs/runner.log` under both. systemd does not
rotate it.

Do not move a box from one manager to the other by rerunning bootstrap
with a different `--init`. Stop and remove the old unit first, or two
runners work one queue.

**The first run always reports a failed clone.** It writes a config full of
example placeholders and tells you to edit it, so there is nothing real to
clone yet. It is not fatal and everything else still installs.

### Updating a box

Updating a box restarts the runner, and a restart kills every running job.
The job loses the work it has done. The new runner requeues it once, and
fails it instead if it has already been requeued.

So update a box when `gpuq list` shows nothing pending or running. Waiting
for the running jobs alone is not enough: the runner admits the next job in
the same tick in which it collects the last one, so with a job pending the
box is never idle.

`bootstrap.sh` exits 3 when a job in `running/`, under `$QUEUE_ROOT` or
under `[queue].root` in `$GPUQ_CONFIG`, has a live
runner and a restart would follow (any `--init` but `none`, without
`--dry-run`). It stops before it installs or writes anything, and leaves the
runner alone. Through `deploy.sh` this shows as `bootstrap PROBLEM` followed
by the message, and exit status 1. `deploy.sh` has by then already checked
out the new code on the box. The install is editable, so `gpuq` and
`gpu-claim` run the new code while the runner keeps the old, until you
rerun the deploy.

To restart anyway and lose the running jobs, run this on the box, with the
same `PYTHON` and `GPUQ_PREFIX` as before:

```bash
PYTHON=/venv/main/bin/python GPUQ_PREFIX=/workspace ./bootstrap.sh --restart-running-jobs
```

`bootstrap.sh` checks once, before installing. A job admitted while it
installs is still killed, which is the other reason to wait for an empty
pending list.

### Upgrading past the VRAM ledger

Upgrade the whole installation in one pass — `bootstrap.sh` does this, and
it is why the README argues for one shared installation and never a
vendored copy. A runner from before the ledger reads `<key>.lock.json` and
cannot see `<key>.lock.d/`, so it treats a new `gpu-claim` holder's trainer
as an orphan and kills it. The reverse direction is safe: new code reads an
old holder's file as an exclusive claim, and a pre-ledger `gpu-claim`
holding `flock` for its whole run is reported as such rather than hung on.

## 4. Declare your projects

Edit `$GPUQ_CONFIG` on the box, then rerun `bootstrap.sh` to clone them:

```toml
[queue]
root = "/workspace/queue"
cpu_slots = 4          # not the core count; see docs/design.md
claim_dir = "/workspace/lock/gpu"
# gpu_vram_mb = 8188   # default: ask the card
gpu_vram_reserve_mb = 512
gpu_max_jobs = 2
enforce_vram = true

[project.myproject]
remote   = "git@github.com:me/myproject.git"
checkout = "/workspace/checkouts/myproject"
venv     = "/venv/main"      # jobs get this on PATH
commit_artifacts = true
```

The four GPU-capacity keys, all under `[queue]`:

| Key | Default | |
|---|---|---|
| `gpu_vram_mb` | what `nvidia-smi` reports | Capacity override, for boxes where the query is unavailable or reports more than the driver will hand out. |
| `gpu_vram_reserve_mb` | `512` | Held back from admission. Two jobs that each fit exactly still fragment the same heap; this is the only lever against that. |
| `gpu_max_jobs` | `2` | A latency budget, not a safety one. VRAM alone would admit sixteen 500 MiB jobs onto an 8 GB card, all time-slicing and each slower than if it had waited. 2 is what has been measured (15% → 62% utilization); raise it on a box that has measured more. |
| `enforce_vram` | `true` | Kill a job using more than it declared. Off does not make over-use safe — it makes it unattributable. Write it unquoted: `"false"` in quotes is a config error, not `false`. |

The first three are read by `gpu-claim` as well as by the runner, because the
two of them share one ledger and a capacity they disagree about is a card
they will double-book. `gpu_max_jobs` is in that set because the cap is
enforced in the ledger, against every holder of the card — a limit only the
runner applied to its own jobs would leave four hand-run `gpu-claim`s
time-slicing on an 8 GB card, which is the contention it exists to bound.

`gpu-claim` finds this file at `$GPUQ_CONFIG`, or `/workspace/gpuq.toml`;
where it finds neither it sizes the card from `nvidia-smi`, holds back the
default 512 MiB and caps at the default 2 jobs, which is what a box with no
runner deployed wants. So if you override any of the three on a box where
people also run `gpu-claim` by hand, make sure `GPUQ_CONFIG` is exported in
their environment too — otherwise they will admit against the nameplate total
while the runner admits against yours.

**`gpuq-runner --config` does not move `gpu-claim`.** A standalone claim has
no way to know what flags the daemon was started with, so it reads
`$GPUQ_CONFIG`/`/workspace/gpuq.toml` regardless. Starting the runner on some
other path reopens exactly the divergence above: declare `gpu_vram_mb = 7000`
in `/etc/gpuq-alt.toml`, pass it with `--config`, and the runner admits
against 6488 MiB while `gpu-claim` sizes from `nvidia-smi`'s 8188 and admits
against 7676 — 1188 MiB of over-admission into one ledger. The runner warns
about this at startup; export `GPUQ_CONFIG` to the same path to clear it.

**These three keys are read once, at startup.** The runner caches the card's
total for the life of the daemon, where `gpu-claim` re-reads the file on every
invocation. Raising `gpu_vram_reserve_mb` after an OOM without restarting the
runner therefore splits the two views again — `gpu-claim` immediately admits
against `total - 2048` while the runner keeps admitting against `total - 512`.
Restart the runner after editing any of them.

`gpu_vram_mb` describes the card the runner manages, which is always card 0.
`gpu-claim --gpu-index 1` sizes card 1 from `nvidia-smi` regardless, and
applies the reserve.

### Telling submitters how to size `--vram-mb`

A declaration is measured the way it is enforced: `nvidia-smi`'s per-pid used
memory, in MiB. That number includes the ~250 MiB CUDA context and PyTorch's
caching allocator high-water mark, not live tensor bytes. **A declaration
sized from `torch.cuda.max_memory_allocated()` will be too small**, and the
watchdog will kill the job for exceeding a figure its author thought was
generous. Tell people to read the number off `nvidia-smi` during a run, and
to round up.

### The claim directory must be on a local filesystem

The ledger's correctness rests on `flock` over `$GPU_CLAIM_DIR` and on
`os.replace` being atomic within it. Both hold on a local filesystem. On NFS
they are unverified here — `flock` is emulated via POSIX locks on Linux
clients and its behaviour across a server restart is not something gpuq has
been tested against. Keep the claim directory on local disk; there is no
reason for it to be shared, since it describes one box's card.

### An interactive shell does not inherit the daemon's `GPU_CLAIM_DIR`

This is the one divergence that needs no misconfiguration to appear, and it
used to be silent.

`GPU_CLAIM_DIR` is resolved by whichever process reads it. The runner gets it
from its supervisor unit; an `ssh` shell gets nothing, so a hand-run
`gpu-claim` writes into the built-in default `/var/lock/gpu` while the daemon
reads `/workspace/lock/gpu`. `[queue].claim_dir` and the daemon agree
perfectly the whole time -- it is the person at the keyboard who diverges.

The orphan sweep now exempts a claim under **either** the reaper's
`$GPU_CLAIM_DIR` or `/var/lock/gpu`, so this no longer gets your trainer
SIGKILLed, and it releases stale records from both, so a dead claim of
yours in either one stops holding the card within a poll. A record the
daemon is refused permission to remove -- another user's, in a
world-writable directory -- is named in the runner log once, with its
path and the kernel's own reason, because clearing it needs the person
who owns it. `gpu-claim --reap` sweeps that same set by hand, the
`[queue].claim_dir` the daemon reads included, so it reaches a record
your own shell's `$GPU_CLAIM_DIR` cannot name.

What it still costs you is accounting: the runner's ledger does not
count a claim it cannot see, so `gpu_max_jobs` and the VRAM budget will
admit a job straight on top of yours. `gpu-claim` says so when it can
tell -- it compares where it is about to write against
`[queue].claim_dir` in `$GPUQ_CONFIG`.

So export it in any shell that will run `gpu-claim`:

```sh
export GPU_CLAIM_DIR=/workspace/lock/gpu
```

Sourcing `$GPUQ_PREFIX/env.sh`, which `bootstrap.sh` writes, does this and
puts `gpuq` on PATH as well.

If a job dies with `exit -9`, an empty stderr and no message of its own, check
the runner log: an orphan-sweep kill now names the pids it killed and the
claim directories it exempted from.

Set `venv` even if the runner already lives there. It is what puts `python` on
a job's PATH — and on many images there is **no bare `python`**, only `python3`,
so a job that says `-- python train.py` fails without it.

A private `remote` needs a deploy key on the box.

### Where results go, and what key that needs

`commit_artifacts` writes a job's declared artifacts into a git repository.
Which one decides how much access the box needs — and *anyone who can queue a
job on the box can use that access*, because the box's ssh access is the
security boundary (`docs/design.md`, "Not in scope").

| Arrangement | Config | Key on the box | Survives the box being destroyed? |
|---|---|---|---|
| Local only | `commit_artifacts = true` | read-only | **No.** Pull results before teardown |
| Push to the code repo | `+ push = true` | **write, to your code repo** | Yes |
| **Split** | `+ results_remote`/`results_checkout` | read-only for code, write for results only | Yes |

The split is the one worth the extra moving part. The code repo key stays
read-only, and the writable key reaches nothing but a results repository:

```toml
[project.myproject]
remote   = "git@github.com:you/myproject.git"          # read-only deploy key
checkout = "/workspace/checkouts/myproject"
venv     = "/venv/main"
commit_artifacts = true

results_remote   = "git@github.com:you/myproject-results.git"   # write key
results_checkout = "/workspace/checkouts/myproject-results"
results_branch   = "main"
```

Artifacts land at **`<project>/<job-id>/<declared path>`** in the results repo.
A results repo aggregates many runs and often several projects; committing at
the bare declared path means each run silently overwrites the last, and
"results survive the box" would be true only of the most recent one. A results
repo is always pushed — durability is the entire reason it exists — so `push`
is not consulted in this mode and your code repo is never pushed to.

GitHub allows one deploy key per repository, so this needs two keys. On the box:

```bash
ssh-keygen -t ed25519 -f ~/.ssh/code_ro   -N "" -C "gpuq code read-only"
ssh-keygen -t ed25519 -f ~/.ssh/results_rw -N "" -C "gpuq results write"
cat >> ~/.ssh/config <<'CONF'
Host github-code
  HostName github.com
  IdentityFile ~/.ssh/code_ro
  IdentitiesOnly yes
Host github-results
  HostName github.com
  IdentityFile ~/.ssh/results_rw
  IdentitiesOnly yes
CONF
```

Add `code_ro.pub` to the code repo's deploy keys **without** write access, and
`results_rw.pub` to the results repo **with** write access. Then use the host
aliases in the config so each repo gets the right key:

```toml
remote         = "git@github-code:you/myproject.git"
results_remote = "git@github-results:you/myproject-results.git"
```

Verify the read-only key really is read-only — a deploy key added with write
access by accident defeats the whole arrangement:

```bash
ssh $BOX 'cd /workspace/checkouts/myproject && git push --dry-run origin HEAD'
# expect: ERROR: Write access to repository not granted
```

### Letting gpuq file bugs against itself

Optional, and off unless you add `[autofix]` to the config. When gpuq's own
code raises — a bad worktree, a `git_ops` failure — the runner files a GitHub
issue carrying the traceback, and a workflow opens a PR against it. Caller
faults never file: an OOM, a timeout, a plain `exit N`, or a declared
artifact your job did not produce are your problem, not the queue's.

Three things to set up, once:

1. **A fine-grained PAT**, on github.com → Settings → Developer settings →
   Fine-grained tokens. Scope it to this repository alone, and give it
   `Issues: Read and write` and nothing else. Explicitly **not** `Contents` —
   anyone who can queue a job on this box can use this key, the same
   argument made for the results key above. Unlike that key, though, the
   issue body this one files is also the fixer's prompt, and the `JobSpec`
   inside it is caller-supplied and unfiltered — so the worst case here is
   not just issue spam, but issue spam plus a prompt an attacker could try
   to steer. What bounds that is outside this token entirely: branch
   protection on `main`, so nothing the fixer writes lands unreviewed, and
   your own read of the PR before you merge it. This token itself still
   cannot push — confirm that below — but "cannot push" is not the same
   claim as "worst case is issue spam"; treat the PR the same way you would
   treat one from any other outside contributor.

   **This repository is public**, so this is no longer a conditional
   warning: every issue autofix files here is world-readable, immediately
   and permanently. The issue body embeds the failing job's `JobSpec`,
   which includes its `cmd` verbatim. A `JobSpec` has no environment field,
   so nothing is copied out of the box's environment by construction — but
   a job submitted with a secret in its command line publishes that secret
   to everyone. Pass credentials through the environment, never as an
   argument.

   The job's stderr is *not* published, which is worth knowing because it
   is the likelier leak: `_describe_failure` writes up to 4 KB of it into
   `spec.error`, and the issue body dumps the whole `JobSpec`. The two
   paths are mutually exclusive by construction — `_describe_failure` runs
   only when `spec.error is None` on a caller fault, and caller faults
   never file — so a trainer that prints an API key to stderr does not
   publish it. Do not rely on that for `cmd`, which is published.

   If that trade is wrong for your jobs, `[autofix].repo` takes any
   `owner/name` and does not have to be the repository the code lives in:
   point it at a private one and the evidence stays private. The catch is
   that the issue is what triggers the workflow, so `autofix.yml` has to
   live in that repository too.

   Confirm it cannot push:

   ```bash
   GH_TOKEN=<the-pat> gh api -X PUT \
     repos/<owner>/gpu-queue-management/contents/probe.txt \
     -f message=probe -f content=eA== 2>&1 | head -3
   # expect: HTTP 403 — Resource not accessible by personal access token
   ```

2. **Export it where supervisord can see it**, so the runner inherits it.
   It is deliberately not written into `supervisor/gpuq-runner.conf` itself:
   that file is world-readable and lands in `/etc`, and `%(ENV_X)s`
   references there fail supervisord's config *parse* — not just the
   substitution — if the variable is unset anywhere in supervisord's own
   environment, which would stop the runner starting on every box that has
   never heard of autofix. Exporting it one level up avoids both problems:

   ```bash
   echo 'export GPUQ_GITHUB_TOKEN=<the-pat>' >> /etc/default/supervisor
   supervisorctl restart gpuq-runner
   ```

   Under systemd, keep the token in a file only its owner can read and
   name that file from a drop-in. A bootstrap re-run overwrites the unit
   and leaves drop-ins alone. Not `Environment=` in the drop-in itself:
   that file is world-readable, and so is `systemctl show`.

   ```bash
   install -m 600 /dev/null /etc/gpuq-runner.env
   echo 'GPUQ_GITHUB_TOKEN=<the-pat>' > /etc/gpuq-runner.env
   systemctl edit gpuq-runner        # add --user for a user unit
   #   [Service]
   #   EnvironmentFile=/etc/gpuq-runner.env
   systemctl restart gpuq-runner
   ```

   The name matters, and `GPUQ_GITHUB_TOKEN` being unset means *no
   credentials* rather than "whatever else this box is logged in as". `gh`
   reads `GH_TOKEN` and `GITHUB_TOKEN` on its own and falls back to
   `gh auth login`'s stored credentials after that, so a box where anyone
   had ever run `gh auth login` would otherwise file issues as that person,
   with that person's permissions — and the 403 you just confirmed would be
   describing a token that is not the one in use. gpuq strips both variables
   from `gh`'s environment when `token_env` is unset; an unconfigured box
   logs a warning and runs jobs exactly as before.

3. **The OAuth token for the Action**, from `claude setup-token` on your own
   machine, stored as the repository secret `CLAUDE_CODE_OAUTH_TOKEN`. It
   draws on your Max subscription. It lives only as a repo secret and never
   goes near the box.

The runner creates the labels it needs (`gpuq-auto`, `gpuq-reported`,
`throttled`, `fix-me`) the first time it files.

A bug filed past the daily dispatch cap carries **both** `gpuq-auto` and
`throttled`, so it still turns up in a `label:gpuq-auto` triage query even
though no run happened for it. That second label is also why the workflow
will not pick it up just because you add `fix-me`: the gate skips anything
labelled `throttled` regardless of what else is on the issue. To dispatch a
throttled bug by hand, **remove `throttled` first, then add `fix-me`** — in
that order, since adding `fix-me` while `throttled` is still present does
nothing.

**The off switch** is a repository variable, not a commit: set
`GPUQ_AUTOFIX` to `off` (also accepted: `false`, `no`, `disabled`, `0`, any
case) under Settings → Secrets and variables → Actions → Variables. Filing
continues; dispatching stops. It can be flipped from the GitHub mobile web
UI. Leaving the variable unset is the default state of every repo and keeps
autofix on, exactly as before this variable was ever set.

**Branch protection on `main`** is what makes this safe to leave on. The
Action opens PRs; you merge them.

What is actually configured, so you can check this paragraph rather than
trust it: a pull request is required (zero approvals, so a solo maintainer
is not locked out of their own repository), `test (3.11)` and `test (3.12)`
must pass, and force-pushes and deletions are refused. Admins are exempt —
that is an escape hatch for you, not for the Action, whose token is not an
admin and is not exempt.

```bash
gh api repos/<owner>/gpu-queue-management/branches/main/protection \
  --jq '{pr_required: (.required_pull_request_reviews != null),
         checks: .required_status_checks.contexts,
         force_push: .allow_force_pushes.enabled}'
# expect: pr_required true, both test contexts, force_push false
```

Note that this setting is unavailable on a private repository on a free
plan — GitHub 403s it with "Upgrade to GitHub Pro or make this repository
public". Enabling it here is why this repository is public. If you fork
this into a private repo on a free plan, **this control does not exist for
you**, and the paragraph above is false until you either pay for it or
accept that nothing enforces the review.

## 5. Verify

`./deploy.sh $BOX --verify-only` runs these and reports a verdict. It also
settles the pid-namespace question above, which needs a live CUDA process:
it reads one already on the card, and allocates a small probe only when the
card is idle, so it is safe to run against a box someone is using. The probe
is built with `nvcc`, or torch, or failing both a bare context opened
through the driver's `libcuda.so.1`, so a box with only a driver is still
measured. If no probe could run, the verdict says sharing is *unverified*
rather than that it works.

By hand:

```bash
ssh $BOX 'export PATH=/venv/main/bin:$PATH GPU_CLAIM_DIR=/workspace/lock/gpu
  supervisorctl status gpuq-runner           # or: systemctl is-active gpuq-runner
  gpu-claim -- nvidia-smi -L                 # holds the lock around a command
  gpu-claim --status                         # who holds the card right now
  gpuq list'
```

Then a real job, end to end:

```bash
ssh $BOX 'export PATH=/venv/main/bin:$PATH QUEUE_ROOT=/workspace/queue
  cd /workspace/checkouts/myproject
  gpuq submit --project myproject --commit "$(git rev-parse HEAD)" --branch main \
    --lane gpu --artifact runs/summary.json --wait --poll 2 -- python train.py'
```

Worth confirming once per box, since these are the properties the design rests on:

- **Two GPU jobs never overlap.** Submit two; check the runner log timestamps.
- **Preflight refuses a busy card.** Start a CUDA process *outside* the queue,
  then `gpu-claim -- true` — expect exit 69 naming the pid.
- **UUID agreement**, if the box has torch. Both spellings must normalize to one
  lock file, or two tools will take two locks on one card:
  ```bash
  python -c "import torch;from gpuqueue.gpuid import normalize_gpu_uuid,gpu_key;
  print(normalize_gpu_uuid(str(torch.cuda.get_device_properties(0).uuid)) == gpu_key())"
  ```

### A box with no GPU

A box without `nvidia-smi` is a CPU job queue. `deploy.sh` checks that the
runner is up and that `gpuq list` answers, reports the GPU checks as n/a,
and exits 0 with the verdict `usable, no GPU lane`. The claim round-trip is
skipped because `gpu-claim` cannot derive a key with no card and refuses by
design; that is not a fault on such a box.

Everything else is the same: declare projects (step 4), and `cpu_slots`
bounds how many jobs run at once. A job submitted with `--lane gpu` fails
with `no usable GPU`. The agent skill has a section on using such a box,
including from another machine over ssh.

End to end, once a project is declared:

```bash
ssh $BOX '. /workspace/env.sh && cd /workspace/checkouts/myproject &&
  gpuq submit --project myproject --commit "$(git rev-parse HEAD)" --branch main \
    --lane cpu --wait --poll 2 -- python -c "print(1)"'
```

## Gotchas

Things that have actually bitten, and what they look like:

- **`gpuq-runner: ERROR (no such file)`** — supervisord runs with its own PATH,
  which will not contain a venv's bin directory. The shipped program file
  invokes an absolute interpreter (`@PYTHON@ -m gpuqueue.cli_runner`) for this
  reason. If you hand-edit it to a bare console-script name, this is the only
  symptom you get.
- **No bare `python`.** Modern images often ship only `python3`. Affects job
  `cmd`s (fix with `venv` in the project config) — `bootstrap.sh` itself already
  uses `$PYTHON` throughout.
- **`dubious ownership`** after rsync — see step 2.
- **A job outlives a killed runner.** Jobs run in their own session so the
  runner can kill a whole process group, which also means they survive it. While
  such an orphan is *alive*, nothing enforces its `timeout_s` — the watchdog died
  with the runner, and the reaper deliberately will not touch a job whose pid is
  alive. Once it exits, the reaper requeues the job once and normal service
  resumes. Preflight is what stops a new job colliding with it in the meantime.
- **Rebuilding a box loses `$QUEUE_ROOT`.** Only committed artifacts survive.
  That is the design's position, not an oversight.
- **A claim that refuses the card to itself.** `gpu-claim` exits 69 naming a pid
  you cannot find in `/proc`, and the allocation it names is your *own* running
  job. The box is reporting host pids through `nvidia-smi`; see
  [Host pids](#nvidia-smi-may-report-pids-from-the-hosts-namespace). The
  giveaway is `[Not Found]` where the process name should be. Nothing is
  misconfigured and there is no config that fixes it — the box is
  one-GPU-job-at-a-time.

## Boxes

Record deployments here so the next person knows what to expect. The first row
is an example of the useful level of detail; the rest are real.

| Alias | Hardware | Interpreter | Notes |
|---|---|---|---|
| `<your-box>` | e.g. RTX 4060, 8 GB | e.g. `/venv/main/bin/python` 3.12, torch 2.x | Hosted unprivileged container, root. `nvidia-smi` enumerates compute apps, so preflight is a real guard — record this either way, it is the difference between a guard and a warning. Verified `<date>` |
| `tig-gpu` | RTX 3060 Ti, 8192 MiB | `/venv/main/bin/python` 3.12.14, no torch (system `python3` is 3.12.3) | vast.ai unprivileged container, Ubuntu 24.04, root; CUDA 12.8 toolkit with `nvcc`; no volume (`workspace_is_volume: false`), so `/workspace` does **not** survive a recycle. `nvidia-smi` reports **host pids** (a probe's local pid 1790 was listed as 203731, `[Not Found]`, absent from `/proc`, measured) — preflight refuses a busy card (exit 69, measured), while the orphan sweep and `enforce_vram` are inert and VRAM sharing degrades to one GPU job at a time. See [Host pids](#nvidia-smi-may-report-pids-from-the-hosts-namespace). Replaced the RTX 3060 container on 2026-09-16. Verified 2026-09-16 at 9d48f99 |

The one field worth being precise about is whether `nvidia-smi` could enumerate
compute apps, because it varies by image and decides whether preflight actually
protects you. See [Preflight](#preflight-is-only-as-good-as-nvidia-smi).
