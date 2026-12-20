import threading
from pathlib import Path

import pytest

from gpuqueue import projects
from gpuqueue.config import ConfigError, load_config
from gpuqueue.git_ops import GitError
from gpuqueue.projects import ProjectExists, add_project

URL = "git@github.com:me/new.git"


def write_cfg(tmp_path, venvs=("/venv/main",), header="# keep me\n"):
    parts = [header, '[queue]\nroot = "/q"\n']
    for i, v in enumerate(venvs):
        name = "abcdef"[i]
        parts.append(f'\n# comment in {name}\n[project.{name}]\n'
                     f'remote = "r{i}"\ncheckout = "/c/{name}"\n')
        if v is not None:
            parts.append(f'venv = "{v}"\n')
    p = tmp_path / "gpuq.toml"
    p.write_text("".join(parts))
    return p


def fake_clone(calls):
    def clone(project):
        calls.append(project)
    return clone


def test_add_appends_block_and_loads(tmp_path):
    # catches: rewriting the file from parsed data (reorders or drops comments in `a`)
    p = write_cfg(tmp_path)
    before = p.read_text()
    res = add_project(p, "b", URL, clone=fake_clone([]))
    assert load_config(p).projects["b"].remote == URL
    assert p.read_text().startswith(before)
    assert res.clone_error is None


def test_checkout_defaults_beside_config(tmp_path):
    # catches: defaulting to /workspace
    p = write_cfg(tmp_path)
    res = add_project(p, "b", URL, clone=fake_clone([]))
    assert res.project.checkout == p.parent / "checkouts" / "b"
    assert load_config(p).projects["b"].checkout == p.parent / "checkouts" / "b"


def test_venv_defaults_to_shared(tmp_path):
    # catches: never defaulting the venv
    p = write_cfg(tmp_path, venvs=("/venv/main", "/venv/main"))
    res = add_project(p, "z", URL, clone=fake_clone([]))
    assert str(res.project.venv) == "/venv/main"


def test_venv_required_when_projects_disagree(tmp_path):
    # catches: picking the first project's venv
    p = write_cfg(tmp_path, venvs=("/venv/x", "/venv/y"))
    before = p.read_text()
    with pytest.raises(ValueError, match="--venv"):
        add_project(p, "z", URL, clone=fake_clone([]))
    assert p.read_text() == before


def test_venv_none_when_no_projects_have_one(tmp_path):
    # catches: raising when every project has no venv
    p = write_cfg(tmp_path, venvs=(None, None))
    res = add_project(p, "z", URL, clone=fake_clone([]))
    assert res.project.venv is None


def test_venv_required_when_no_projects(tmp_path):
    # catches: defaulting to None on an empty project list
    p = write_cfg(tmp_path, venvs=())
    before = p.read_text()
    with pytest.raises(ValueError, match="--venv"):
        add_project(p, "z", URL, clone=fake_clone([]))
    assert p.read_text() == before
    res = add_project(p, "z", URL, venv=tmp_path / "v", clone=fake_clone([]))
    assert res.project.venv == tmp_path / "v"


def test_commit_artifacts_written(tmp_path):
    # catches: dropping commit_artifacts from the block
    p = write_cfg(tmp_path)
    add_project(p, "b", URL, commit_artifacts=True, clone=fake_clone([]))
    assert load_config(p).projects["b"].commit_artifacts is True


def test_refuses_existing_name(tmp_path):
    # catches: appending a duplicate table (TOML error at next load)
    p = write_cfg(tmp_path)
    before = p.read_text()
    with pytest.raises(ProjectExists):
        add_project(p, "a", URL, clone=fake_clone([]))
    assert p.read_text() == before


@pytest.mark.parametrize("name", ["a.b", "a b", "", "a\nb", "x" * 65, 'a"b'])
def test_refuses_bad_name(tmp_path, name):
    # catches: TOML injection through the table name
    p = write_cfg(tmp_path)
    before = p.read_text()
    with pytest.raises(ValueError):
        add_project(p, name, URL, clone=fake_clone([]))
    assert p.read_text() == before


@pytest.mark.parametrize("bad", ['x"\npush = true\nx = "', 'x"y', "x\ny", "x\x01y", "x\x7fy", "x\\y", "x\ry"])
@pytest.mark.parametrize("field", ["remote", "checkout", "venv"])
def test_refuses_unsafe_name_and_values(tmp_path, bad, field):
    # catches: TOML injection through a value
    p = write_cfg(tmp_path)
    before = p.read_text()
    kw = {"remote": URL, "checkout": tmp_path / "c", "venv": tmp_path / "v"}
    kw[field] = bad if field == "remote" else tmp_path / bad
    with pytest.raises(ValueError):
        add_project(p, "b", clone=fake_clone([]), **kw)
    assert p.read_text() == before


def test_invalid_result_is_not_written(tmp_path):
    # catches: os.replace before validating
    p = write_cfg(tmp_path)
    before = p.read_text()
    with pytest.raises(ConfigError):
        add_project(p, "b", "", clone=fake_clone([]))
    assert p.read_text() == before
    assert sorted(x.name for x in tmp_path.iterdir() if x.name != "gpuq.toml.lock") == ["gpuq.toml"]


def test_clone_failure_keeps_block(tmp_path):
    # catches: rolling back the block when the clone fails
    p = write_cfg(tmp_path)

    def boom(project):
        raise GitError("denied")

    res = add_project(p, "b", URL, clone=boom)
    assert res.clone_error == "denied"
    assert "b" in load_config(p).projects


def test_clone_none_uses_module_global(tmp_path, monkeypatch):
    # catches: binding ensure_checkout as a default at definition time
    p = write_cfg(tmp_path)
    calls = []
    monkeypatch.setattr(projects, "ensure_checkout", fake_clone(calls))
    add_project(p, "b", URL)
    assert [c.name for c in calls] == ["b"]


def test_concurrent_adds_both_land(tmp_path):
    # catches: missing lock
    p = write_cfg(tmp_path)
    barrier = threading.Barrier(2)
    errors = []

    def go(name):
        try:
            barrier.wait()
            add_project(p, name, URL, clone=fake_clone([]))
        except Exception as e:  # pragma: no cover
            errors.append(e)

    ts = [threading.Thread(target=go, args=(n,)) for n in ("b", "c")]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert errors == []
    assert {"a", "b", "c"} <= set(load_config(p).projects)


def test_relative_paths_are_written_absolute(tmp_path, monkeypatch):
    # catches: writing relative checkout/venv, which the runner resolves against its own cwd
    p = write_cfg(tmp_path)
    monkeypatch.chdir(tmp_path)
    res = add_project(Path("gpuq.toml"), "b", URL,
                      checkout=Path("rel/co"),
                      venv=Path("rel/v"), clone=fake_clone([]))
    got = load_config(p).projects["b"]
    assert got.checkout == tmp_path / "rel" / "co" and got.checkout.is_absolute()
    assert got.venv == tmp_path / "rel" / "v"
    assert res.project.checkout == got.checkout


def test_clone_oserror_is_clone_error(tmp_path):
    # catches: catching only GitError around the clone
    p = write_cfg(tmp_path)

    def nogit(project):
        raise FileNotFoundError("git not found")

    res = add_project(p, "b", URL, clone=nogit)
    assert "git not found" in res.clone_error
    assert "b" in load_config(p).projects


def test_tilde_paths_are_expanded(tmp_path, monkeypatch):
    # catches: os.path.abspath without expanduser, which turns a literal `~/x` (as it
    # arrives over ssh, unexpanded by any shell) into <cwd>/~/x
    home = tmp_path / "home"
    home.mkdir()
    write_cfg(home)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    res = add_project(Path("~/gpuq.toml"), "b", URL, checkout=Path("~/co/b"),
                      venv=Path("~/v"), clone=fake_clone([]))
    assert (res.project.checkout, res.project.venv) == (home / "co" / "b", home / "v")
    assert load_config(home / "gpuq.toml").projects["b"].checkout == home / "co" / "b"
    assert not (tmp_path / "~").exists()
