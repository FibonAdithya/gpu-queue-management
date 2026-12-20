"""Decide whether a git remote URL names a repo owned by a given GitHub user."""
from __future__ import annotations

import re

_REPO = r"(?P<owner>[A-Za-z0-9-]{1,39})/(?P<repo>[A-Za-z0-9._-]{1,100}?)(?:\.git)?"
_FORMS = [re.compile(p) for p in (
    r"git@github\.com:" + _REPO,
    r"ssh://git@github\.com/" + _REPO,
    r"https://github\.com/" + _REPO,
)]


def repo_owner(url: str) -> str | None:
    """The owner segment of exactly the three GitHub URL forms; None for anything else."""
    for pat in _FORMS:
        m = pat.fullmatch(url)
        if m:
            repo = m.group("repo")
            repo = repo[:-4] if repo.endswith(".git") else repo
            if repo in ("", ".", ".."):
                return None
            return m.group("owner")
    return None


def is_owner_repo(url: str, owner: str) -> bool:
    found = repo_owner(url)
    return found is not None and found.casefold() == owner.casefold()
