# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import AbstractContextManager, nullcontext

from vllm.compilation.cudagraph_pool import _outside_cumem
from vllm.config import VllmConfig

from vllm_ascend.platform import graph_offload_requested


def capture_pool(pool: tuple[int, int], vllm_config: VllmConfig) -> AbstractContextManager[tuple[int, int]]:
    """Select the same sleep-managed pool for FULL graphs and both PIECEWISE wrappers."""
    # Profiling graphs must stay in their throwaway pool, including nested captures.
    if _outside_cumem.get() or not graph_offload_requested(vllm_config):
        return nullcontext(pool)

    # Only workers using graph offload need the native allocator.
    from vllm_ascend.device_allocator.camem import CaMemAllocator

    return CaMemAllocator.get_instance().cudagraph_pool()
