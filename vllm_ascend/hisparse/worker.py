# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend worker ownership, selected by the external connector factory."""

from __future__ import annotations

import numpy as np
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import worker as _core

from vllm_ascend.hisparse.backend import initialize_worker_dma
from vllm_ascend.hisparse.host_pool import AscendHiSparseOffloadManager, uses_memfabric_pd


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
    ):
        pool = cache_handles[0].runtime.host_pool
        manager = None
        if shared_host_region is not None or uses_memfabric_pd(pool.vllm_config.kv_transfer_config):
            manager = AscendHiSparseOffloadManager.from_host_pool(pool)
            is_host_writer = manager.is_host_writer
        super().initialize(
            cache_handles,
            cache_layer_names,
            max_num_reqs,
            host_num_blocks,
            device,
            pinned_host_pools,
            shared_host_region=None,
            is_host_writer=is_host_writer,
        )
        self.cache_layer_names = tuple(cache_layer_names)
        self.shared_host_region = manager.shared_region if manager is not None else None
        self._host_write_sync = (
            torch.zeros(1, dtype=torch.int32, device=device) if self.shared_host_region is not None else None
        )

    def _init_dma(self):
        super()._init_dma()
        initialize_worker_dma(self)

    def _enqueue_row_dma(self, layer_indices, ready_event=None):
        if not layer_indices or not self._row_mirror_num_rows or not self.is_host_writer:
            return
        if len(layer_indices) == 1:
            return super()._enqueue_row_dma(layer_indices, ready_event=ready_event)

        geometry = []
        for layer in layer_indices:
            source = self.resident_caches[layer]
            destination = self.host_caches[layer]
            element_size = source.element_size()
            geometry.append(
                (
                    self.cache_handles[layer].runtime.resident_source_index,
                    source.data_ptr(),
                    source.shape[0],
                    source.stride(0) * element_size,
                    source.shape[-1] * element_size,
                    destination.data_ptr(),
                    destination.shape[0],
                )
            )
        source_indices, source_ptrs, source_pages, page_strides, row_bytes, destination_ptrs, destination_rows = (
            np.asarray(geometry, dtype=np.int64).T
        )

        source_starts = self._row_mirror_source_starts
        if np.any(source_indices < 0) or np.any(source_indices >= source_starts.shape[1]):
            return super()._enqueue_row_dma(layer_indices, ready_event=ready_event)

        # Core's descriptor order visits every layer for each contiguous row span.
        blocks, offsets = np.divmod(source_starts[:, source_indices], self.kernel_block_size)
        rows = self._row_mirror_counts[:, None]
        destinations = self._row_mirror_destination_starts[:, None]
        if (
            np.any(blocks < 0)
            or np.any(blocks >= source_pages)
            or np.any(offsets + rows > self.kernel_block_size)
            or np.any(destinations < 0)
            or np.any(destinations + rows > destination_rows)
        ):
            return super()._enqueue_row_dma(layer_indices, ready_event=ready_event)

        count = blocks.size
        descriptors = self._acquire_dma_descriptors(count)
        descriptors.src_np[:count] = (source_ptrs + blocks * page_strides + offsets * row_bytes).ravel()
        descriptors.dst_np[:count] = (destination_ptrs + destinations * row_bytes).ravel()
        descriptors.sizes_np[:count] = (rows * row_bytes).ravel()
        self._submit_dma_descriptors(descriptors, count, ready_event=ready_event)

    def _restore_pages(self, transfers):
        mapping = None
        if self.shared_host_region is not None and not self.is_host_writer:
            mapping = self.shared_host_region.base_tensor._hisparse_registration
        with self.backend.host_to_device_dma(mapping):
            super()._restore_pages(transfers)

    def invalidate_blocks(self, block_ids, request_state_indices):
        owner = getattr(self, "_ascend_recycled_invalidator", None)
        if owner is None or not owner.try_call(self, block_ids, request_state_indices):
            return super().invalidate_blocks(block_ids, request_state_indices)

    def _finish_previous_step(self) -> None:
        super()._finish_previous_step()
        if self.shared_host_region is not None:
            # All ranks must observe TP0's completed local Host writes before reading Source.
            torch.accelerator.current_stream().wait_event(self.host_write_event)
            _core.get_tp_group().broadcast(self._host_write_sync, src=0)
