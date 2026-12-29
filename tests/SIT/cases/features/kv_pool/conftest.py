# SPDX-License-Identifier: Apache-2.0
"""Container setup for KV pool SIT cases."""

import contextlib
from pathlib import Path

import pytest

DOCKERENV_FILE = Path("/.dockerenv")
CONTAINER_KEYWORDS = ("kubepods", "containerd", "docker", "crio", "lxc")


def _running_in_container() -> bool:
    with contextlib.suppress(OSError):
        cgroup = Path("/proc/1/cgroup").read_bytes()
        if any(keyword.encode() in cgroup for keyword in CONTAINER_KEYWORDS):
            return True

    # A private cgroup namespace can report only "0::/" on cgroup v2.
    with contextlib.suppress(OSError):
        for line in Path("/proc/self/mountinfo").read_bytes().splitlines():
            mount, _, filesystem = line.partition(b" - ")
            if mount.split()[4:5] == [b"/"] and filesystem.startswith(b"overlay "):
                return True
    return False


@pytest.fixture(scope="session", autouse=True)
def ensure_dockerenv_file() -> None:
    """Mark containerd environments before starting KV pool workers."""
    # TODO: Remove this marker once memcache can initialize without Docker
    # detection. Otherwise its helper can hang (vllm-project/vllm-ascend#27342).
    if DOCKERENV_FILE.exists() or not _running_in_container():
        return
    try:
        DOCKERENV_FILE.touch(exist_ok=False)
    except FileExistsError:
        # Another pytest worker created the marker concurrently.
        return
    except OSError as exc:
        pytest.fail(f"Cannot create {DOCKERENV_FILE} for KV pool initialization: {exc}")
