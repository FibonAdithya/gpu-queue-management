from pathlib import Path
import pytest
from gpuqueue.jobdirs import job_out_dir, cache_dir

def test_job_out_dir_is_a_sibling_of_the_queue_root():
    assert job_out_dir(Path("/workspace/queue"), "j1") == Path("/workspace/out/j1")

def test_cache_dir_is_per_project():
    assert cache_dir(Path("/home/adi/gpuq/queue"), "wgan-synthetic") == Path("/home/adi/gpuq/cache/wgan-synthetic")

@pytest.mark.parametrize("bad", ["", ".", "..", "a/b", "../x", "a\0b"])
def test_job_dirs_refuse_names_that_leave_the_directory(bad):
    with pytest.raises(ValueError):
        job_out_dir(Path("/q/queue"), bad)
    with pytest.raises(ValueError):
        cache_dir(Path("/q/queue"), bad)
