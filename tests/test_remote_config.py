from pathlib import Path

import pytest

from gpuqueue.config import ConfigError
from gpuqueue.remote.config import WakeConfig, load_wake_config


def test_defaults_match_spec(tmp_path):
    # catches: a changed default
    cfg = load_wake_config(tmp_path / "missing.toml")
    assert cfg.daily_cap == 10
    assert cfg.resume_timeout_s == 1800
    assert cfg.box_gone_after_s == 21600
    assert cfg.orphan_final_after_s == 1800
    assert cfg.owner == "FibonAdithya"
    assert cfg.resume_mode == "print"
    assert cfg.wait_poll_s == 30 and cfg.ssh_timeout_s == 60
    assert cfg.log_tail_lines == 50 and cfg.log_tail_bytes == 8192
    # catches: ssh without BatchMode, which waits on a password or host-key prompt that the
    # timer's service cannot answer
    assert cfg.notify_cmd == ["ssh", "-o", "BatchMode=yes", "hermes-vm",
                              "~/.local/bin/remind-owner"]
    assert cfg.notify_when == "1m" and cfg.default_prefix == "/workspace"
    assert cfg.claude_bin == "claude" and cfg.proc_root == Path("/proc")
    assert cfg.state_dir == Path.home() / ".local/state/gpuq-wake"
    assert cfg.sessions_dir == Path.home() / ".claude/sessions"
    assert len(cfg.allowed_tools) == 15
    assert cfg.allowed_tools[:6] == ["Read", "Grep", "Glob", "Edit", "Write", "Bash(gpuq-remote:*)"]
    assert cfg.allowed_tools[-1] == "Bash(uv run:*)"


def test_unknown_key_refused(tmp_path):
    # catches: a loader that ignores unknown keys
    p = tmp_path / "c.toml"
    p.write_text("daily_capp = 3\n")
    with pytest.raises(ConfigError):
        load_wake_config(p)


def test_override_one_key(tmp_path):
    # catches: loader ignoring the file
    p = tmp_path / "c.toml"
    p.write_text("daily_cap = 3\n")
    cfg = load_wake_config(p)
    assert cfg.daily_cap == 3
    assert cfg.resume_timeout_s == 1800


def test_zero_is_a_value(tmp_path):
    # catches: `or default` fallback replacing 0
    p = tmp_path / "c.toml"
    p.write_text("daily_cap = 0\n")
    assert load_wake_config(p).daily_cap == 0


def test_path_values_are_expanded_paths(tmp_path):
    # catches: paths kept as str or with ~ unexpanded
    p = tmp_path / "c.toml"
    p.write_text('state_dir = "~/x"\nsessions_dir = "/s"\n')
    cfg = load_wake_config(p)
    assert cfg.state_dir == Path.home() / "x"
    assert cfg.sessions_dir == Path("/s")


def test_resume_mode_bg_refused(tmp_path):
    # catches: accepting "bg" (not implemented)
    p = tmp_path / "c.toml"
    p.write_text('resume_mode = "bg"\n')
    with pytest.raises(ConfigError, match="2026-12-19-bg-resume-check.md"):
        load_wake_config(p)


def test_malformed_toml_is_config_error(tmp_path):
    # catches: a raw TOMLDecodeError escaping
    p = tmp_path / "c.toml"
    p.write_text("daily_cap = = 3\n")
    with pytest.raises(ConfigError):
        load_wake_config(p)


def test_allowed_tools_default_not_shared():
    # catches: a shared mutable default list
    a, b = WakeConfig(), WakeConfig()
    a.allowed_tools.append("x")
    assert "x" not in b.allowed_tools


def test_reports_dir_defaults_under_state_dir(tmp_path):
    assert WakeConfig(state_dir=tmp_path / "s").reports_dir == tmp_path / "s" / "reports"
    assert WakeConfig(state_dir=tmp_path, reports_dir=tmp_path / "r").reports_dir == tmp_path / "r"
    assert WakeConfig().report_url_base == "http://127.0.0.1:8765/reports/"
    p = tmp_path / "c.toml"
    p.write_text('reports_dir = "~/r"\nreport_url_base = "http://x/"\n')
    cfg = load_wake_config(p)
    assert cfg.reports_dir == Path("~/r").expanduser() and cfg.report_url_base == "http://x/"
    p.write_text("reports_dir = 3\n")
    with pytest.raises(ConfigError):
        load_wake_config(p)
    p.write_text(f'state_dir = "{tmp_path}/st"\n')
    assert load_wake_config(p).reports_dir == tmp_path / "st" / "reports"
