# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# SPDX-License-Identifier: Apache-2.0
"""NPU worker for vLLM's mmap-backed CPU encoder-cache connector."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.distributed.ec_transfer.ec_connector.cpu.worker import (
    ECCPUTransferDirection,
    ECCPUWorker,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.worker.descriptor_buffers import DescriptorBuffers

from vllm_ascend.cpu_binding import register_host_offload_memory

if TYPE_CHECKING:
    from vllm.config import VllmConfig


_DIRECTION_H2D = 0
_DIRECTION_D2H = 1


def _supports_eccpu_offload() -> bool:
    return bool(torch.ops._C_ascend.supports_eccpu_offload())


def _register_pinned_host_mmap(blocks: torch.Tensor) -> None:
    torch.ops._C_ascend.register_pinned_host_mmap(blocks)


def _unregister_pinned_host_mmap(blocks: torch.Tensor) -> None:
    torch.ops._C_ascend.unregister_pinned_host_mmap(blocks)


def _swap_blocks_batch(
    src_ptrs: torch.Tensor,
    dst_ptrs: torch.Tensor,
    sizes: torch.Tensor,
    direction: int,
) -> None:
    torch.ops._C_ascend.swap_blocks_batch(src_ptrs, dst_ptrs, sizes, direction)


class AscendECCPUWorker(ECCPUWorker):
    """Use pinned shared mmap and CANN batched DMA for encoder caches.

    Shared-region lifecycle, scheduling and cache bookkeeping stay upstream;
    only host registration, NPU event creation and CANN DMA are replaced.
    """

    def __init__(self, vllm_config: VllmConfig) -> None:
        self._mmap_pinned = False
        try:
            super().__init__(vllm_config)
        except Exception:
            try:
                self._shutdown_transfer_backend()
            finally:
                region = getattr(self, "_region", None)
                if region is not None:
                    region.cleanup()
            raise

    def _pin_shared_region(self) -> None:
        if not _supports_eccpu_offload():
            raise RuntimeError(
                "Ascend ECCPUConnector requires both "
                "aclrtMemcpyBatchAsync and "
                "aclrtHostRegisterV2(ACL_HOST_REG_PINNED). Rebuild "
                "vllm-ascend against a CANN stack that provides both APIs."
            )
        _register_pinned_host_mmap(self._region.blocks)
        self._mmap_pinned = True
        # The EC shared mmap is pinned now: a later process-wide migratepages
        # must leave it alone (see cpu_binding.bind_memory).
        register_host_offload_memory()

    def _acquire_event(self, *, enable_timing: bool = True) -> torch.npu.Event:
        pool = self._event_pool if enable_timing else self._sync_event_pool
        return pool.pop() if pool else torch.npu.Event(enable_timing=enable_timing)

    def _submit_transfer(
        self,
        bufs: DescriptorBuffers,
        count: int,
        direction: ECCPUTransferDirection,
    ) -> None:
        cann_direction = _DIRECTION_H2D if direction == ECCPUTransferDirection.HOST_TO_DEVICE else _DIRECTION_D2H
        _swap_blocks_batch(
            bufs.src_ptrs[:count],
            bufs.dst_ptrs[:count],
            bufs.sizes[:count],
            cann_direction,
        )

    def _shutdown_transfer_backend(self) -> None:
        if not self._mmap_pinned:
            return
        torch.npu.synchronize()
        _unregister_pinned_host_mmap(self._region.blocks)
        self._mmap_pinned = False
