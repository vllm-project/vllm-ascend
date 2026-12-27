import contextlib
from pathlib import Path

import pytest

from tests.e2e.conftest import cleanup_model_cache, pytest_collection_modifyitems

__all__ = [
    "cleanup_model_cache",
    "ensure_dockerenv_file",
    "pytest_collection_modifyitems",
]

CONTAINER_KEYWORDS = ("kubepods", "containerd", "docker", "crio", "lxc")
DOCKERENV_FILE = Path("/.dockerenv")


def running_in_container() -> bool:
    """Tell whether the current process runs inside a container."""
    with contextlib.suppress(OSError):
        cgroup = Path("/proc/1/cgroup").read_text()
        if any(keyword in cgroup for keyword in CONTAINER_KEYWORDS):
            return True
    try:
        mountinfo = Path("/proc/self/mountinfo").read_text().splitlines()
        root_mount = next(line.split() for line in mountinfo if line.split()[4] == "/")
    except (OSError, StopIteration):
        return False
    return root_mount[root_mount.index("-") + 1] == "overlay"


@pytest.fixture(scope="session", autouse=True)
def ensure_dockerenv_file():
    """Create ``/.dockerenv`` in containers that were not started by Docker.

    Without ``/.dockerenv``, the memcache KV pool workers deadlock during
    initialization: a helper process forked during pool setup never exits, and
    the worker waits for it forever. Containers created by containerd or
    Kubernetes do not have this file. See also
    https://github.com/vllm-project/vllm-ascend/issues/27342.
    """
    if not DOCKERENV_FILE.exists() and running_in_container():
        DOCKERENV_FILE.touch()
