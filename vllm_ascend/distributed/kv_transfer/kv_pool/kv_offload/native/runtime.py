# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend NPU implementation of vLLM's CPU offload DeviceRuntime."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from vllm.logger import logger
from vllm.v1.kv_offload.cpu.engines.base import CopyEngine
from vllm.v1.kv_offload.cpu.engines.factory import CopyEngineFactory
from vllm.v1.kv_offload.cpu.engines.torch import TorchEngineConfig
from vllm.v1.kv_offload.cpu.platforms.base import (
    DeviceRuntime,
    RuntimeCapabilities,
)

from vllm_ascend.cpu_binding import register_pinned_host_memory

# Direction codes shared with csrc/torch_binding.cpp::swap_blocks_batch.
DIRECTION_H2D = 0
DIRECTION_D2H = 1


class NPURuntime(DeviceRuntime):
    """Platform services for Huawei Ascend NPUs in vLLM's CPU offload worker."""

    # Keep async_init disabled until ACLGraph capture relaxation is verified
    # against concurrent background aclrtHostRegisterV2 calls.
    capabilities = RuntimeCapabilities(
        cpu_offload=True,
        shared_region=True,
        async_init=False,
    )

    def create_copy_engine(
        self,
        *,
        device_to_cpu: bool,
        host_memory_is_pinned: bool,
        page_sizes: Sequence[int],
    ) -> CopyEngine:
        del host_memory_is_pinned, page_sizes
        direction = DIRECTION_D2H if device_to_cpu else DIRECTION_H2D

        def copy_fn(
            src: torch.Tensor,
            dst: torch.Tensor,
            sizes: torch.Tensor,
            *,
            is_src_access_order_any: bool = False,
        ) -> None:
            del is_src_access_order_any
            torch.ops._C_ascend.swap_blocks_batch(src, dst, sizes, direction)

        return CopyEngineFactory.create(
            "torch",
            config=TorchEngineConfig(
                device_module=torch.npu,
                copy_fn=copy_fn,
                ptr_dtype=torch.int64,
            ),
            device_to_cpu=device_to_cpu,
        )

    def register_host(self, ptr: int, num_bytes: int) -> bool:
        if not ptr or num_bytes <= 0:
            return False
        try:
            supported = bool(torch.ops._C_ascend.supports_eccpu_offload())
        except Exception:
            logger.warning(
                "KV offload host registration capability check failed; keeping region pageable",
                exc_info=True,
            )
            return False
        if not supported:
            logger.warning(
                "KV offload host registration requires aclrtMemcpyBatchAsync and "
                "aclrtHostRegisterV2; keeping region pageable"
            )
            return False
        try:
            registered = bool(torch.ops._C_ascend.register_pinned_host_ptr(ptr, num_bytes))
        except Exception:
            logger.warning(
                "register_pinned_host_ptr failed for ptr=%#x size=%d; keeping region pageable",
                ptr,
                num_bytes,
                exc_info=True,
            )
            return False
        if not registered:
            logger.warning(
                "aclrtHostRegisterV2 failed for ptr=%#x size=%d; transfers will use pageable memory",
                ptr,
                num_bytes,
            )
            return False
        # Prevent a later process-wide NUMA migratepages from moving pinned host memory.
        register_pinned_host_memory()
        return True

    def unregister_host(self, ptr: int) -> None:
        if not ptr:
            return
        # Ensure all in-flight NPU DMA referencing this range completes before unpinning.
        torch.npu.synchronize()
        try:
            ok = bool(torch.ops._C_ascend.unregister_pinned_host_ptr(ptr))
        except Exception:
            logger.warning(
                "unregister_pinned_host_ptr failed for ptr=%#x",
                ptr,
                exc_info=True,
            )
            return
        if not ok:
            logger.warning("aclrtHostUnregister failed for ptr=%#x", ptr)
