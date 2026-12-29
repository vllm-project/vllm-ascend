# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NOVA-KV scheduling from rank-local geometry, shared by warmup and runtime."""

from functools import lru_cache

import torch

from ._jit import worker_device

PIPELINE_GROUPS = (3, 6)
_VECTORS_PER_CUBE = 2


def pipeline_rows(groups: int) -> tuple[int, int]:
    """Number of active rows per AIV and offset of the second AIV's input.

    The Cube expects two fixed-width half tiles. With GQA3, use Q[0:2]
    and Q[1:3] so each AIV can issue a dense copy. Only the middle row is
    redundant. GQA6 retains the disjoint Q[0:3] and Q[3:6] fragments.
    """
    if groups not in PIPELINE_GROUPS:
        raise ValueError("NOVA-KV pipelined attention requires GQA3 or GQA6")
    return (groups + 1) // 2, groups // 2


def resident_lanes(device: torch.device, heads: int, groups: int, batch_invariant: bool) -> int:
    """Maximum simultaneous Cube/AIV pairs per local KV head on this worker."""
    if device.type != "npu" or groups not in PIPELINE_GROUPS or batch_invariant:
        return 0
    props = torch.npu.get_device_properties(device)
    cubes = int(getattr(props, "cube_core_num", 0) or 0)
    vectors = int(getattr(props, "vector_core_num", 0) or 0)
    # Every mixed block uses one Cube and both of its AIVs. Leave any
    # remainder idle rather than allocating a partial team or another wave.
    if vectors > 0:
        cubes = min(cubes, vectors // _VECTORS_PER_CUBE)
    return max(0, cubes) // heads


@lru_cache(maxsize=16)
def _vector_cores(device: torch.device) -> int:
    """Cache device properties on each worker, including during graph capture."""
    if device.type == "npu":
        props = torch.npu.get_device_properties(device)
        vectors = int(getattr(props, "vector_core_num", 0) or 0)
        if vectors > 0:
            return vectors
        return max(1, int(getattr(props, "cube_core_num", 0) or 0) * _VECTORS_PER_CUBE)
    return 1


def projection_rows(tokens: int, heads: int, groups: int, dim: int, device: torch.device) -> int:
    """Share a 32-column weight tile only while preserving a full wave of work."""
    cores = _vector_cores(worker_device(device))
    tasks = tokens * heads * groups * (dim // 32)
    for rows in (6, 3, 2):
        if groups % rows == 0 and tasks >= rows * cores:
            return rows
    return 1
