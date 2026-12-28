#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Derive an OpenMP thread budget from the process's cgroup CPU quota.

When a container is limited by ``--cpus`` (or a Kubernetes CPU limit),
``os.cpu_count()`` and ``/proc/self/status`` ``Cpus_allowed_list`` still report
the host's CPU topology. OpenMP / PyTorch therefore spawn one thread per host
core, causing severe preemption when the actual CPU quota is much smaller.

This module records the cgroup-derived budget and applies it to an already
loaded PyTorch runtime in the current process. It deliberately does **not**
publish ``OMP_NUM_THREADS``: vLLM Core's ``set_multiprocessing_worker_envs``
already computes ``startup_omp_num_threads(num_local_procs)`` from affinity and
cgroup quota, divides it across local workers, and marks the value with
``VLLM_OMP_NUM_THREADS_SET_BY_VLLM`` so workers can drop it for steady-state
serving. Publishing ``OMP_NUM_THREADS`` here would look like an explicit user
override to Core and bypass that per-worker budget.

This module only uses the Python standard library so it can run at plugin
import time, before ``torch`` (or ``vllm``) initializes the OpenMP runtime.
"""

from __future__ import annotations

import os
import sys

OMP_NUM_THREADS = "OMP_NUM_THREADS"
_CGROUP_V2_ROOT = "/sys/fs/cgroup"
_CGROUP_V1_ROOT = "/sys/fs/cgroup/cpu"
_PROC_SELF_CGROUP = "/proc/self/cgroup"


class OmpConfigState:
    # Thread count chosen by this module, if any. Distinguishes an auto-configured
    # value from an OMP_NUM_THREADS explicitly provided by the user.
    auto_configured_threads: int | None = None


def cgroup_cpu_limit() -> float | None:
    """Return the effective CPU quota (in cores) of this process's cgroup.

    Resolves the process's own cgroup path from ``/proc/self/cgroup`` and walks
    up the hierarchy, taking the tightest configured quota. Supports cgroup v2
    ``cpu.max`` and cgroup v1 ``cpu.cfs_quota_us`` / ``cpu.cfs_period_us``.

    Returns ``None`` on non-Linux platforms, when the cgroup files are
    unavailable, or when no positive quota is configured (unlimited).
    """
    if sys.platform != "linux":
        return None
    try:
        with open(_PROC_SELF_CGROUP) as f:
            entries = [line.strip().split(":", 2) for line in f]
    except OSError:
        return None

    limit: float | None = None

    def tighten(quota: float | None) -> None:
        nonlocal limit
        if quota is not None:
            limit = quota if limit is None else min(limit, quota)

    def walk(base: str, rel_path: str, read_quota) -> None:
        path = rel_path.strip("/")
        while True:
            cg_dir = os.path.join(base, path) if path else base
            tighten(read_quota(cg_dir))
            if not path:
                break
            path = path.rsplit("/", 1)[0] if "/" in path else ""

    def read_v2(cg_dir: str) -> float | None:
        try:
            with open(os.path.join(cg_dir, "cpu.max")) as f:
                quota_str, period_str = f.read().split()
            if quota_str == "max":
                return None
            quota, period = int(quota_str), int(period_str)
            return quota / period if quota > 0 and period > 0 else None
        except (OSError, ValueError):
            return None

    def read_v1(cg_dir: str) -> float | None:
        try:
            with open(os.path.join(cg_dir, "cpu.cfs_quota_us")) as f:
                quota = int(f.read())
            if quota <= 0:
                return None
            with open(os.path.join(cg_dir, "cpu.cfs_period_us")) as f:
                period = int(f.read())
            return quota / period if period > 0 else None
        except (OSError, ValueError):
            return None

    for entry in entries:
        if len(entry) != 3:
            continue
        _, controllers, rel_path = entry
        if controllers == "":  # cgroup v2
            walk(_CGROUP_V2_ROOT, rel_path, read_v2)
        elif "cpu" in controllers.split(","):  # cgroup v1
            for mount in dict.fromkeys((f"{_CGROUP_V2_ROOT}/{controllers}", _CGROUP_V1_ROOT)):
                walk(mount, rel_path, read_v1)
    return limit


def configure_omp_threads_from_cgroup() -> int | None:
    """Record the cgroup-derived thread budget without publishing ``OMP_NUM_THREADS``.

    Returns ``None`` when ``OMP_NUM_THREADS`` is already set (by the user or by
    vLLM Core) or when no usable CPU quota can be read. Otherwise records the
    floor of the effective quota (at least 1) for ``apply_auto_omp_threads_to_torch``
    and returns it.
    """
    if os.environ.get(OMP_NUM_THREADS, "").strip():
        return None
    limit = cgroup_cpu_limit()
    if limit is None:
        return None
    threads = max(1, int(limit))
    OmpConfigState.auto_configured_threads = threads
    return threads


def auto_configured_omp_threads() -> int | None:
    """Return the thread count auto-configured by this module, if any."""
    return OmpConfigState.auto_configured_threads


def apply_auto_omp_threads_to_torch() -> None:
    """Sync the cgroup-derived thread budget to an already-loaded torch.

    ``import vllm`` loads ``torch`` before out-of-tree plugins are discovered,
    so libgomp has already read ``OMP_NUM_THREADS`` by the time this plugin
    runs. Calling ``torch.set_num_threads`` makes the quota effective in the
    current process. If ``OMP_NUM_THREADS`` is set by the user or by vLLM Core
    (which accounts for all local workers), its value takes precedence and
    torch is left untouched.
    """
    threads = OmpConfigState.auto_configured_threads
    if threads is None or "torch" not in sys.modules:
        return
    if os.environ.get(OMP_NUM_THREADS, "").strip():
        return
    import torch

    torch.set_num_threads(threads)
