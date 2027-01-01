"""Prepare container detection for Memcache and Mooncake KV pools."""

import contextlib
from pathlib import Path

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


def ensure_dockerenv_file() -> None:
    # TODO(https://github.com/vllm-project/vllm-ascend/issues/27342): Remove the marker workaround
    # once DCMI can detect containers without forking a helper that can deadlock in HIXL initialization.
    if DOCKERENV_FILE.exists() or not _running_in_container():
        return
    try:
        DOCKERENV_FILE.touch(exist_ok=False)
    except FileExistsError:
        # Another pytest worker created the marker concurrently.
        return
    except OSError as exc:
        raise RuntimeError(f"Cannot create {DOCKERENV_FILE} for KV pool initialization") from exc
    else:
        print(f"[kv_pool] Created {DOCKERENV_FILE} for container detection", flush=True)
