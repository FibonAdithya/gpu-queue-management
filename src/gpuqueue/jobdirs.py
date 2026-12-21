"""Where a job's kept output and its project's cache live on the box.

Both sit beside the queue root, not inside it: with the usual layout
(`<prefix>/queue`) they are `<prefix>/out/<job id>/` and
`<prefix>/cache/<project>/`. Nothing in gpuq removes either. The output
directory outlives the job whatever its outcome, so a checkpoint from a
crashed run can still be copied off; the cache is shared by every job of
the project, so data and weights are downloaded once per box.
"""
from __future__ import annotations

from pathlib import Path


def _component(kind: str, name: str) -> str:
    # The name becomes one directory under `out/` or `cache/`. Anything that
    # is not a single path component (`..`, `a/b`) would put it somewhere
    # else, so refuse it rather than create that directory.
    if (not name or name in (".", "..") or "/" in name or "\0" in name):
        raise ValueError(f"{kind} {name!r} is not a single path component")
    return name


def job_out_dir(queue_root: Path, job_id: str) -> Path:
    """The job's own output directory, `GPUQ_JOB_OUT`."""
    return Path(queue_root).parent / "out" / _component("job id", job_id)


def cache_dir(queue_root: Path, project: str) -> Path:
    """The project's cache directory on this box, `GPUQ_CACHE_DIR`."""
    return Path(queue_root).parent / "cache" / _component("project", project)
