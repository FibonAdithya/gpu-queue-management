import shlex
import subprocess

import pytest

from gpuqueue.remote.ssh import Box, SshFailed


def cp(rc=0, out="", err=""):
    return subprocess.CompletedProcess([], rc, out, err)


class Run:
    def __init__(self, *results):
        self.results = list(results)
        self.calls = []

    def __call__(self, argv, **kw):
        self.calls.append((argv, kw))
        r = self.results.pop(0)
        if isinstance(r, BaseException):
            raise r
        return r


def test_remote_command_quotes_every_argument():
    # catches: unquoted join of the forwarded args
    run = Run(cp())
    payload = "print('a b'); $(rm -rf /)"
    args = ["submit", "--", "python", "-c", payload]
    Box("h", "/workspace", run=run).gpuq(args)
    argv, _ = run.calls[0]
    assert argv[:5] == ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
    assert argv[5:7] == ["h", "--"]
    remote = argv[7]
    assert remote.endswith(shlex.join(args))
    assert shlex.split(remote)[-1] == payload


def test_prefix_is_quoted():
    # catches: unquoted prefix
    run = Run(cp())
    Box("h", "/home/a b/gpuq", run=run).gpuq(["list"])
    remote = run.calls[0][0][7]
    assert remote.startswith(". '/home/a b/gpuq/env.sh' && gpuq ")


def test_ssh_255_raises_sshfailed():
    # catches: an ssh failure returned as the job's result
    with pytest.raises(SshFailed):
        Box("h", "/w", run=Run(cp(255, err="no route"))).gpuq(["list"])


def test_timeout_raises_sshfailed():
    # catches: an ssh failure returned as the job's result
    run = Run(subprocess.TimeoutExpired("ssh", 60))
    with pytest.raises(SshFailed):
        Box("h", "/w", run=run).gpuq(["list"])


def test_timeout_is_passed_to_run():
    # catches: no timeout on ssh
    run = Run(cp())
    Box("h", "/w", run=run, timeout_s=7).gpuq(["list"])
    assert run.calls[0][1]["timeout"] == 7


def test_show_none_on_exit_1_and_dict_on_0():
    # catches: treating "no such job" as an error or a result
    assert Box("h", "/w", run=Run(cp(1, err="gpuq: no such job: x"))).show("x") is None
    assert Box("h", "/w", run=Run(cp(0, '{"state": "done"}'))).show("x") == {"state": "done"}


def test_list_jobs_parses_json():
    # catches: not passing --json
    run = Run(cp(0, '[{"id": "a"}]'))
    assert Box("h", "/w", run=run).list_jobs() == [{"id": "a"}]
    assert shlex.split(run.calls[0][0][7])[-2:] == ["list", "--json"]


def test_tail_quotes_path_and_bypasses_gpuq():
    # catches: unquoted log path; tail run through gpuq
    run = Run(cp(0, "x\n"))
    Box("h", "/w", run=run).tail("/q/a b; rm", 5)
    remote = run.calls[0][0][7]
    assert remote == "tail -n 5 -- '/q/a b; rm'"


def test_tail_with_invalid_utf8_is_decoded_leniently():
    # catches: strict decoding, which raises UnicodeDecodeError and loses the whole tail
    import sys

    def run(argv, **kw):
        return subprocess.run(
            [sys.executable, "-c",
             "import sys; sys.stdout.buffer.write(b'ok\\xff\\xfe end\\n')"], **kw)

    r = Box("b", "/p", run=run).tail("/log", 5)
    assert "ok" in r.stdout and "end" in r.stdout and "\ufffd" in r.stdout
