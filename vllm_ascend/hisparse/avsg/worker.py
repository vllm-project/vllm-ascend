# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HiSparse worker-side host/hot state and data movement."""

from __future__ import annotations

import torch
from vllm.config import VllmConfig
from vllm.distributed.parallel_state import get_tensor_model_parallel_rank, get_tp_group
from vllm.v1.hisparse.backend import get_hisparse_backend
from vllm.v1.hisparse.runtime import drop_hisparse_host_pool, release_pinned_state
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.utils import copy_kv_cache_blocks_inplace

from .runner import configure_direct, set_owners, validate_batch


class AVSGConnectorWorker:
    """Own the per-worker AVSG hot pool and shared Host bindings."""

    def __init__(self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig) -> None:
        self.backend = get_hisparse_backend()
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self._initialized = False

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        if self._initialized:
            raise RuntimeError("AVSG worker is already initialized")
        forward_context = self.vllm_config.compilation_config.static_forward_context
        (source_id,) = self.kv_cache_config.host_group_ids
        cache_layer_names = self.kv_cache_config.kv_cache_groups[source_id].layer_names
        impls = [forward_context[name].impl for name in cache_layer_names]
        handles = [impl.avsg_layer for impl in impls]
        pool = handles[0].host_pool
        if pool is None or any(h.host_pool is not pool for h in handles):
            raise ValueError("AVSG requires one registered Host pool per worker")
        self.pool = pool
        self.impls = impls
        try:
            for impl in impls:
                if impl.avsg_hot is None:
                    impl.avsg_hot = impl.avsg_layer.allocate_hot(self.vllm_config.cache_config.block_size)
            states = handles[0].request_state_indices
            if (states is None or states.numel() != self.vllm_config.scheduler_config.max_num_seqs
                    or any(h.request_state_indices is not states for h in handles)):
                raise ValueError("AVSG requires one shared request-state mapping")
            self.request_state_indices = states
            self._group_leaders = [(name, h) for name, h in zip(cache_layer_names, handles, strict=True)
                                   if h.is_group_leader]
            self.host_num_blocks = self.kv_cache_config.hisparse_host_num_blocks
            self.host_caches = tuple(h.avsg_host_rows for h in handles)
            self.is_host_writer = pool.shared_region is None or get_tensor_model_parallel_rank() == 0
            self._completed_host_copy_dst_ids = []
            self.runtime = configure_direct(handles, impls, self.vllm_config)
            self._initialized = True
        except Exception:
            self._release()
            raise

    def set_request_state_indices(self, indices: torch.Tensor) -> None:
        if indices.numel() > self.request_state_indices.numel():
            raise ValueError(
                "HiSparse request-state mapping exceeds max_num_seqs: "
                f"{indices.numel()} > {self.request_state_indices.numel()}."
            )
        if self.backend.is_current_stream_capturing():
            return
        # Attention indexes persistent request state by input-batch row. Refresh
        # that indirection after every batch compaction or reorder.
        self.request_state_indices.fill_(-1)
        self.request_state_indices[: indices.numel()].copy_(indices)

    def start_step(
        self,
        metadata,
        request_state_indices: torch.Tensor | None,
        request_ids: list[str] | None = None,
        num_tokens: int = 0,
    ) -> None:
        if metadata.command and metadata.command.page_transfers:
            raise RuntimeError("AVSG direct worker received an unexpected resident transfer")
        if self.pool.shared_region is not None and not num_tokens:
            get_tp_group().barrier()
        self._copy_host_blocks(metadata.host_block_copies)
        if request_state_indices is not None:
            self.set_request_state_indices(request_state_indices)
        set_owners(self.runtime, request_ids)

    def prepare_forward(self, attn_metadata) -> None:
        if attn_metadata is None:
            if self.runtime.owners:
                raise ValueError("AVSG decode requires target metadata before graph replay")
            return
        for name, handle in self._group_leaders:
            if not handle.draft_layer:
                validate_batch(handle, attn_metadata.get(name))

    def _copy_host_blocks(
        self,
        host_block_copies,
    ) -> None:
        if not host_block_copies:
            return
        self._completed_host_copy_dst_ids.extend(
            copy.dst_block_id for copy in host_block_copies
        )
        if self.is_host_writer:
            # TP0's target and draft can both write Host before this CPU copy.
            torch.accelerator.current_stream().synchronize()
            copy_kv_cache_blocks_inplace(
                self.host_caches,
                self.host_num_blocks,
                host_block_copies,
            )
        if self.pool.shared_region is not None:
            get_tp_group().barrier()

    def reset_hot_state(self) -> None:
        for _, runtime in self._group_leaders:
            runtime.avsg_epoch.add_(1)

    def get_kv_connector_stats(self):
        # Native swap counters do not describe AVSG Plan/Copy.
        return None

    def finish_forward(self) -> None:
        pass

    def take_completed_host_copies(self) -> list[int]:
        """Drain host copies this worker has enqueued for this step."""
        completed = self._completed_host_copy_dst_ids
        self._completed_host_copy_dst_ids = []
        return completed

    def take_transfer_updates(self) -> tuple[list[int], list[int]]:
        return [], []

    def _release(self):
        if self.impls and self.impls[0].avsg_layer.runtime is not None:
            self.impls[0].avsg_layer.runtime.clear()
        for impl in self.impls:
            h = impl.avsg_layer
            h.unbind_cache()
            impl.avsg_hot = None
        self.runtime = self.request_state_indices = None
        self.host_caches = self.impls = self._group_leaders = ()
        release_pinned_state(self.pool.pinned, self.pool.shared_region)
        drop_hisparse_host_pool(self.vllm_config)
        self.pool = None
        self._initialized = False

    def shutdown(self) -> None:
        if self._initialized:
            torch.accelerator.synchronize()
            self._release()
