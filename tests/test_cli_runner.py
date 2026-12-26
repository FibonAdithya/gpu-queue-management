"""The runner entry point, and the one thing it has to say at startup."""
import logging

import pytest

from gpuqueue import cli_runner


class _StubRunner:
    """`main` only needs something with tick/stop; the Runner itself has
    its own tests and would want a real queue root and a card."""

    last = None

    def __init__(self, cfg, config_path=None):
        self.cfg = cfg
        self.config_path = config_path
        type(self).last = self
        self.ticks = 0
        self.recorder = None
        self.events = []

    def tick(self):
        self.ticks += 1

    def stop(self):
        pass

    def run_forever(self):
        self.events.append("run")

    def card_holders(self):
        return []


@pytest.fixture(autouse=True)
def stub_runner(monkeypatch):
    monkeypatch.setattr(cli_runner, "Runner", _StubRunner)


def _config(tmp_path, name="gpuq.toml"):
    p = tmp_path / name
    p.write_text(f'[queue]\nroot = "{tmp_path / "q"}"\n')
    return p


def test_warns_when_gpu_claim_will_read_a_different_config(
        tmp_path, monkeypatch, caplog):
    """`--config` moves the runner's capacity keys without moving
    `gpu-claim`'s. The two share one `<key>.lock.d`, so they then admit
    against different totals into the same ledger -- the double-booking
    `vram_policy` exists to close, reopened by a flag."""
    monkeypatch.delenv("GPUQ_CONFIG", raising=False)
    p = _config(tmp_path, "alt.toml")
    with caplog.at_level(logging.WARNING):
        assert cli_runner.main(["--config", str(p), "--once"]) == 0
    assert "GPUQ_CONFIG" in caplog.text
    assert str(p) in caplog.text


def test_no_warning_when_the_environment_already_agrees(
        tmp_path, monkeypatch, caplog):
    p = _config(tmp_path)
    monkeypatch.setenv("GPUQ_CONFIG", str(p))
    with caplog.at_level(logging.WARNING):
        assert cli_runner.main(["--config", str(p), "--once"]) == 0
    assert "GPUQ_CONFIG" not in caplog.text


def test_no_warning_without_the_flag(tmp_path, monkeypatch, caplog):
    p = _config(tmp_path)
    monkeypatch.setenv("GPUQ_CONFIG", str(p))
    with caplog.at_level(logging.WARNING):
        assert cli_runner.main(["--once"]) == 0
    assert "GPUQ_CONFIG" not in caplog.text


def _config_with_claim_dir(tmp_path, where):
    p = tmp_path / "gpuq.toml"
    p.write_text(f'[queue]\nroot = "{tmp_path / "q"}"\n'
                 f'claim_dir = "{where}"\n')
    return p


def test_warns_when_gpu_claim_will_read_a_different_ledger(
        tmp_path, monkeypatch, caplog):
    """The divergence that does not need a flag: `bootstrap.sh` derives
    GPU_CLAIM_DIR from `$GPUQ_PREFIX`, but `gpuq.example.toml` hardcodes
    `claim_dir`. A non-default prefix plus the example config copied
    verbatim gives one card two ledgers, and each admits against a total
    the other's holders are missing from."""
    p = _config_with_claim_dir(tmp_path, "/workspace/lock/gpu")
    monkeypatch.setenv("GPUQ_CONFIG", str(p))
    monkeypatch.setenv("GPU_CLAIM_DIR", str(tmp_path / "data" / "lock" / "gpu"))
    with caplog.at_level(logging.WARNING):
        assert cli_runner.main(["--config", str(p), "--once"]) == 0
    assert "GPU_CLAIM_DIR" in caplog.text
    assert "/workspace/lock/gpu" in caplog.text


def test_no_ledger_warning_when_the_two_agree(tmp_path, monkeypatch, caplog):
    d = tmp_path / "lock" / "gpu"
    p = _config_with_claim_dir(tmp_path, d)
    monkeypatch.setenv("GPUQ_CONFIG", str(p))
    monkeypatch.setenv("GPU_CLAIM_DIR", str(d))
    with caplog.at_level(logging.WARNING):
        assert cli_runner.main(["--config", str(p), "--once"]) == 0
    assert "GPU_CLAIM_DIR" not in caplog.text


def test_no_ledger_warning_when_claim_dir_is_unset(tmp_path, monkeypatch,
                                                   caplog):
    """Unset means the runner reads `claim_dir()` too, so there is nothing
    to diverge from -- whatever GPU_CLAIM_DIR happens to say."""
    p = _config(tmp_path)
    monkeypatch.setenv("GPUQ_CONFIG", str(p))
    monkeypatch.setenv("GPU_CLAIM_DIR", str(tmp_path / "anywhere"))
    with caplog.at_level(logging.WARNING):
        assert cli_runner.main(["--config", str(p), "--once"]) == 0
    assert "GPU_CLAIM_DIR" not in caplog.text


def test_a_bad_config_still_exits_two(tmp_path, monkeypatch):
    monkeypatch.delenv("GPUQ_CONFIG", raising=False)
    p = tmp_path / "bad.toml"
    p.write_text("[queue]\n")          # no root
    assert cli_runner.main(["--config", str(p), "--once"]) == 2


def test_main_gives_the_runner_the_config_path_it_loaded(tmp_path, monkeypatch):
    # catches: Runner built without config_path, so new projects never reload
    monkeypatch.delenv("GPUQ_CONFIG", raising=False)
    p = _config(tmp_path, "alt.toml")
    assert cli_runner.main(["--config", str(p), "--once"]) == 0
    assert _StubRunner.last.config_path == p


@pytest.fixture
def usage_stubs(monkeypatch):
    """Recorder and Sampler stubs that log into the runner's event list."""
    made = {}

    class _Recorder:
        def __init__(self, root, keep_days, holders):
            made["recorder"] = self
            self.args = (root, keep_days, holders)

        def open(self):
            _StubRunner.last.events.append("open")

    class _Sampler:
        def __init__(self, recorder, interval_s):
            made["sampler"] = (recorder, interval_s)

        def start(self):
            # The runner already reports to the recorder being sampled.
            assert _StubRunner.last.recorder is made["recorder"]
            _StubRunner.last.events.append("start")

        def stop(self):
            _StubRunner.last.events.append("stop")

        def join(self, timeout=None):
            made["timeout"] = timeout
            _StubRunner.last.events.append("join")

    monkeypatch.setattr(cli_runner, "Recorder", _Recorder)
    monkeypatch.setattr(cli_runner, "Sampler", _Sampler)
    return made


def _usage_config(tmp_path, monkeypatch, extra=""):
    p = _config(tmp_path)
    p.write_text(p.read_text() + extra)
    monkeypatch.setenv("GPUQ_CONFIG", str(p))
    return p


def test_sampler_starts_after_open_and_stops_with_the_runner(
        tmp_path, monkeypatch, usage_stubs):
    _usage_config(tmp_path, monkeypatch,
                  "usage_interval_s = 7\nusage_keep_days = 3\n")
    assert cli_runner.main([]) == 0
    runner = _StubRunner.last
    assert runner.events == ["open", "start", "run", "stop", "join"]
    assert usage_stubs["recorder"].args == (
        tmp_path / "q" / "usage", 3, runner.card_holders)
    assert usage_stubs["sampler"] == (usage_stubs["recorder"], 7.0)
    assert usage_stubs["timeout"] <= 6


@pytest.mark.parametrize("args, extra", [
    (["--once"], ""),
    ([], "usage_interval_s = 0\n"),
])
def test_once_and_interval_zero_start_no_sampler(
        tmp_path, monkeypatch, usage_stubs, args, extra):
    _usage_config(tmp_path, monkeypatch, extra)
    assert cli_runner.main(args) == 0
    assert usage_stubs == {}
    assert _StubRunner.last.recorder is None
    assert _StubRunner.last.events == ([] if args else ["run"])


def test_a_sampler_that_cannot_start_does_not_stop_the_runner(
        tmp_path, monkeypatch, usage_stubs, caplog):
    def no_thread(self):
        raise RuntimeError("can't start new thread")

    # No join either: joining a thread that never started raises.
    monkeypatch.setattr(cli_runner.Sampler, "start", no_thread)
    _usage_config(tmp_path, monkeypatch)
    with caplog.at_level(logging.ERROR):
        assert cli_runner.main([]) == 0
    runner = _StubRunner.last
    assert runner.events == ["open", "run"]
    # Run starts and ends are still recorded.
    assert runner.recorder is usage_stubs["recorder"]
    assert [r.levelno for r in caplog.records] == [logging.ERROR]


def test_a_recorder_that_cannot_be_built_does_not_stop_the_runner(
        tmp_path, monkeypatch, usage_stubs, caplog):
    def broken(*args, **kwargs):
        raise OSError("no recorder")

    monkeypatch.setattr(cli_runner, "Recorder", broken)
    _usage_config(tmp_path, monkeypatch)
    with caplog.at_level(logging.ERROR):
        assert cli_runner.main([]) == 0
    assert _StubRunner.last.events == ["run"]
    assert _StubRunner.last.recorder is None
    assert usage_stubs == {}
    assert [r.levelno for r in caplog.records] == [logging.ERROR]


def test_a_crashing_runner_still_stops_the_sampler(
        tmp_path, monkeypatch, usage_stubs):
    def crash(self):
        raise KeyError("boom")

    monkeypatch.setattr(_StubRunner, "run_forever", crash)
    _usage_config(tmp_path, monkeypatch)
    with pytest.raises(KeyError, match="boom"):
        cli_runner.main([])
    assert _StubRunner.last.events == ["open", "start", "stop", "join"]
