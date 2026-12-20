import pytest

from gpuqueue.remote.owner import is_owner_repo, repo_owner

O = "FibonAdithya"


@pytest.mark.parametrize("url", [
    "git@github.com:FibonAdithya/r", "git@github.com:FibonAdithya/r.git",
    "ssh://git@github.com/FibonAdithya/r", "ssh://git@github.com/FibonAdithya/r.git",
    "https://github.com/FibonAdithya/r", "https://github.com/FibonAdithya/r.git",
    "https://github.com/fibonadithya/r.git", "git@github.com:FIBONADITHYA/r",
])
def test_owner_forms_accepted(url):
    # catches: a case-sensitive owner comparison; a form not parsed
    assert repo_owner(url) is not None
    assert is_owner_repo(url, O)


@pytest.mark.parametrize("url", [
    "git@github.com:FibonAdithyaX/r.git", "https://github.com/FibonAdithya.evil/r",
    "https://evil.com/FibonAdithya/r", "https://github.com.evil.com/FibonAdithya/r",
    "https://user@github.com/FibonAdithya/r", "file:///FibonAdithya/r", "",
    "https://github.com/FibonAdithya/..", "https://github.com/FibonAdithya/.",
    "https://github.com/FibonAdithya/..git", "git@github.com:FibonAdithya/.git",
])
def test_owner_check_refuses_lookalikes(url):
    # catches: `.`/`..` as a repo; a prefix match on the owner; a host suffix/substring match; userinfo accepted
    assert not is_owner_repo(url, O)
