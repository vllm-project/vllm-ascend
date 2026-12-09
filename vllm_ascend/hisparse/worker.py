# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend worker ownership, selected by the external connector factory."""

from __future__ import annotations

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import worker as _core
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_ascend.hisparse.backend import initialize_worker_dma
from vllm_ascend.hisparse.host_pool import AscendHiSparseOffloadManager, uses_memfabric_pd
from vllm_ascend.utils import vllm_version_is


class AscendHiSparseConnectorWorker(_core.HiSparseConnectorWorker):
    def initialize(
        self,
        cache_handles,
        cache_layer_names,
        max_num_reqs,
        host_num_blocks,
        device,
        pinned_host_pools,
        *,
        shared_host_region=None,
        is_host_writer=True,
        host_leader_rank=0,
    ):
        pool = cache_handles[0].runtime.host_pool
        manager = None
        if shared_host_region is not None or uses_memfabric_pd(pool.vllm_config.kv_transfer_config):
            manager = AscendHiSparseOffloadManager.from_host_pool(pool)
            is_host_writer = manager.is_host_writer
        host_leader_kwargs = {} if vllm_version_is("0.34.0") else {"host_leader_rank": host_leader_rank}
        super().initialize(
            cache_handles,
            cache_layer_names,
            max_num_reqs,
            host_num_blocks,
            device,
            pinned_host_pools,
            shared_host_region=None,
            is_host_writer=is_host_writer,
            **host_leader_kwargs,
        )
        self._global_hot_pool = getattr(cache_handles[0].runtime, "_ascend_global_hot_pool", None)
        hot_rows = getattr(self.vllm_config.attention_config.hisparse_config, "global_hot_pool_rows", None)
        if hot_rows is not None and self._global_hot_pool is None:
            raise RuntimeError("Global HiSparse Hot workspace was not initialized")
        if self._global_hot_pool is not None:
            host_rows = cache_handles[0].runtime.host_cache.size(0)
            if any(
                getattr(handle.runtime, "_ascend_global_hot_pool", None) is not self._global_hot_pool
                or handle.runtime.host_cache.size(0) != host_rows
                for handle in cache_handles
            ):
                raise ValueError("Global HiSparse Hot requires a shared pool and uniform source row namespace")
            self._global_hot_pool.reset()
        self.cache_layer_names = tuple(cache_layer_names)
        self.shared_host_region = manager.shared_region if manager is not None else None
        self._host_write_sync = (
            torch.zeros(1, dtype=torch.int32, device=device) if self.shared_host_region is not None else None
        )

    def _init_dma(self):
        super()._init_dma()
        initialize_worker_dma(self)

    def _restore_pages(self, transfers):
        mapping = None
        if self.shared_host_region is not None and not self.is_host_writer:
            mapping = self.shared_host_region.base_tensor._hisparse_registration
        with self.backend.host_to_device_dma(mapping):
            super()._restore_pages(transfers)

    def invalidate_blocks(self, block_ids, request_state_indices):
        pool = getattr(self, "_global_hot_pool", None)
        if pool is not None and block_ids:
            runtime = self.cache_handles[0].runtime
            recycled = async_tensor_h2d(block_ids, runtime.device, torch.int64)
            pool.invalidate(recycled, runtime.host_cache.size(0), self.kernel_block_size)
            return
        owner = getattr(self, "_ascend_recycled_invalidator", None)
        if owner is None or not owner.try_call(self, block_ids, request_state_indices):
            return super().invalidate_blocks(block_ids, request_state_indices)

    def reset_hot_state(self) -> None:
        pool = getattr(self, "_global_hot_pool", None)
        if pool is not None:
            pool.reset()
        super().reset_hot_state()

    def _finish_previous_step(self) -> None:
        super()._finish_previous_step()
        if self.shared_host_region is not None:
            # All ranks must observe TP0's completed local Host writes before reading Source.
            torch.accelerator.current_stream().wait_event(self.host_write_event)
            _core.get_tp_group().broadcast(self._host_write_sync, src=0)
