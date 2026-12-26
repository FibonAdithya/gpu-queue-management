import os
import subprocess
from types import SimpleNamespace

import pytest

from gpuqueue.usage_read import Machine, read_gpus, read_machine, read_trees

TICK = os.sysconf("SC_CLK_TCK")
PAGE = os.sysconf("SC_PAGE_SIZE")


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text if isinstance(text, bytes) else text.encode())


def host(tmp_path, **cgroup_files):
    """A two-core /proc, and a cgroup directory holding only what is given."""
    proc, cg = tmp_path / "proc", tmp_path / "cg"
    write(proc / "stat", "cpu  100 10 50 800 40 5 5 10 7 0\n"
                         "cpu0 50 5 25 400 20 2 2 5 3 0\n"
                         "cpu1 50 5 25 400 20 3 3 5 4 0\n"
                         "intr 12345\n")
    write(proc / "meminfo", "MemTotal:        1000 kB\n"
                            "MemFree:          100 kB\n"
                            "MemAvailable:     400 kB\n")
    cg.mkdir()
    for name, text in cgroup_files.items():
        write(cg / name.replace("_", ".", 1), text)
    return str(proc), str(cg)


def stat(proc, pid, comm, ppid, session, ut=0, st=0, cut=0, cst=0, rss=0,
         state="S"):
    fields = ["0"] * 50            # fields 3..52 of proc(5)
    for number, value in {3: state, 4: ppid, 6: session, 14: ut, 15: st,
                          16: cut, 17: cst, 24: rss}.items():
        fields[number - 3] = str(value)
    comm = comm if isinstance(comm, bytes) else comm.encode()
    write(proc / str(pid) / "stat",
          b"%d (%s) %s\n" % (pid, comm, " ".join(fields).encode()))


def test_host_reads_proc(tmp_path):
    m = read_machine(*host(tmp_path))
    # not idle, iowait, steal or guest
    assert m.cpu_s == pytest.approx((100 + 10 + 50 + 5 + 5) / TICK)
    assert (m.cores, m.ram, m.ram_total) == (2.0, 600 * 1024, 1000 * 1024)


def test_container_limits_win(tmp_path):
    proc, cg = host(
        tmp_path,
        cpu_max="576000 100000\n",
        cpu_stat="usage_usec 2500000\nuser_usec 2000000\n",
        memory_max="16125001728\n",
        memory_current="10217910272\n",
        memory_stat="anon 1\ninactive_file 5000000000\nactive_file 7\n")
    m = read_machine(proc, cg)
    assert (m.cpu_s, m.cores, m.ram, m.ram_total) == (
        2.5, 5.76, 5217910272, 16125001728)


def test_limit_of_max_falls_back_to_host_totals(tmp_path):
    proc, cg = host(
        tmp_path,
        cpu_max="max 100000\n",
        cpu_stat="usage_usec 2500000\n",
        memory_max="max\n",
        memory_current="3000\n",
        memory_stat="inactive_file 1000\n")
    m = read_machine(proc, cg)
    assert (m.cores, m.ram_total) == (2.0, 1000 * 1024)
    assert (m.cpu_s, m.ram) == (2.5, 2000)   # usage is still the container's


def test_container_with_unreadable_usage_does_not_report_the_hosts(tmp_path):
    m = read_machine(*host(tmp_path, cpu_max="200000 100000\n"))
    assert m == Machine(None, 2.0, None, None)


def test_unreadable_files_are_none(tmp_path):
    missing = str(tmp_path / "no")
    assert read_machine(missing, missing) == Machine(None, None, None, None)


def test_garbled_files_are_none(tmp_path):
    proc, cg = tmp_path / "proc", tmp_path / "cg"
    write(proc / "stat", "cpu  x y z\n")
    write(proc / "meminfo", "MemTotal: lots\n")
    assert read_machine(str(proc), str(cg)) == Machine(None, None, None, None)


def test_tree_sums_children_reaped_children_and_session_members(tmp_path):
    stat(tmp_path, 10, "root", 1, 10, ut=100, cut=50, rss=1)
    stat(tmp_path, 11, "a) b (c\n", 10, 11, ut=200, rss=2)    # child only
    stat(tmp_path, 12, "orphan", 1, 10, st=25, rss=3)         # session only
    stat(tmp_path, 13, "other", 1, 13, ut=999, rss=9)
    assert read_trees([10, 77], str(tmp_path)) == {
        10: (pytest.approx(375 / TICK), 6 * PAGE)}


def test_tree_follows_grandchildren_and_counts_reaped_system_time(tmp_path):
    stat(tmp_path, 20, "root", 1, 20, cst=4, rss=1)
    stat(tmp_path, 21, b"\xff\xfe", 20, 21, ut=1, rss=1)      # not UTF-8
    stat(tmp_path, 22, "grandchild", 21, 22, ut=2, rss=1)
    assert read_trees([20, 21], str(tmp_path)) == {
        20: (pytest.approx(7 / TICK), 3 * PAGE),
        21: (pytest.approx(3 / TICK), 2 * PAGE)}


def test_tree_skips_processes_that_vanish_and_survives_a_ppid_loop(tmp_path):
    stat(tmp_path, 30, "root", 1, 30, ut=5, rss=1)
    (tmp_path / "31").mkdir()                        # exited after listing
    write(tmp_path / "32" / "stat", "32 (cut off) S 30")
    stat(tmp_path, 33, "loop", 34, 33, ut=1000)      # pid reuse mid-scan
    stat(tmp_path, 34, "loop", 33, 34, ut=1000)
    write(tmp_path / "meminfo", "not a process")
    assert read_trees([30], str(tmp_path)) == {
        30: (pytest.approx(5 / TICK), PAGE)}


def test_tree_with_only_zombies_is_absent(tmp_path):
    stat(tmp_path, 40, "done", 1, 40, ut=5, state="Z")
    stat(tmp_path, 50, "root", 1, 50, rss=1)
    stat(tmp_path, 51, "unreaped", 50, 50, ut=7, state="Z")
    assert read_trees([40, 50], str(tmp_path)) == {
        50: (pytest.approx(7 / TICK), PAGE)}


def test_tree_of_unreadable_proc_is_empty(tmp_path):
    assert read_trees([1], str(tmp_path / "no")) == {}


def smi(stdout="", returncode=0, seen=None):
    def run(cmd, **kwargs):
        if seen is not None:
            seen.update(kwargs, cmd=cmd)
        return SimpleNamespace(stdout=stdout, returncode=returncode)
    return run


def test_gpus():
    seen = {}
    run = smi("GPU-ab, GTX 1080, 8192, 81, 957\n"
              "GPU-cd, X, 100, [N/A], [Not Supported]\n", seen=seen)
    assert read_gpus(run) == [
        {"uuid": "GPU-ab", "name": "GTX 1080", "vram_mb": 8192,
         "util": 81.0, "vram": 957},
        {"uuid": "GPU-cd", "name": "X", "vram_mb": 100,
         "util": None, "vram": None}]
    assert seen["timeout"] == 5
    assert seen["cmd"] == [
        "nvidia-smi",
        "--query-gpu=uuid,name,memory.total,utilization.gpu,memory.used",
        "--format=csv,noheader,nounits"]


@pytest.mark.parametrize("error, expected", [
    (FileNotFoundError("nvidia-smi"), []),
    (subprocess.TimeoutExpired("nvidia-smi", 5), None),
    (PermissionError("nvidia-smi"), None),
])
def test_gpus_missing_binary_is_empty_and_other_errors_are_none(error,
                                                                expected):
    def run(cmd, **kwargs):
        raise error
    assert read_gpus(run) == expected


def test_gpus_failed_exit_or_unparsable_output_is_none():
    assert read_gpus(smi("GPU-ab, X, 1, 2, 3\n", returncode=9)) is None
    assert read_gpus(smi("No devices were found\n")) is None
