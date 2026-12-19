"""Run gpuq on a box over ssh."""
from __future__ import annotations

import json
import shlex
import subprocess


class SshFailed(Exception):
    """ssh itself failed (exit 255) or timed out; says nothing about the job."""


class Box:
    def __init__(self, alias: str, prefix: str, run=subprocess.run, timeout_s: int = 60):
        self.alias = alias
        self.prefix = prefix
        self._run = run
        self.timeout_s = timeout_s

    def _ssh(self, remote: str) -> subprocess.CompletedProcess:
        argv = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                self.alias, "--", remote]
        try:
            r = self._run(argv, capture_output=True, text=True, errors="replace",
                         timeout=self.timeout_s)
        except subprocess.TimeoutExpired as e:
            raise SshFailed(f"ssh to {self.alias} timed out after {self.timeout_s}s") from e
        if r.returncode == 255:
            raise SshFailed(f"ssh to {self.alias} failed: {(r.stderr or '').strip()}")
        return r

    def gpuq(self, args: list[str]) -> subprocess.CompletedProcess:
        env = shlex.quote(f"{self.prefix}/env.sh")
        return self._ssh(f". {env} && gpuq {shlex.join(args)}")

    def tail(self, path: str, lines: int) -> subprocess.CompletedProcess:
        return self._ssh(f"tail -n {int(lines)} -- {shlex.quote(path)}")

    def list_jobs(self) -> list[dict]:
        r = self.gpuq(["list", "--json"])
        if r.returncode != 0:
            raise SshFailed(f"gpuq list on {self.alias} exited {r.returncode}: "
                            f"{(r.stderr or '').strip()}")
        return json.loads(r.stdout)

    def show(self, job_id: str) -> dict | None:
        r = self.gpuq(["show", job_id])
        if r.returncode == 1:
            return None
        if r.returncode != 0:
            raise SshFailed(f"gpuq show on {self.alias} exited {r.returncode}: "
                            f"{(r.stderr or '').strip()}")
        return json.loads(r.stdout)
