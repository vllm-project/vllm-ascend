# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HiSparse worker-side host/hot state and data movement."""

from __future__ import annotations

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import HiSparseConnectorWorker
from vllm.distributed.parallel_state import get_tp_group
from vllm.v1.hisparse.runtime import get_hisparse_host_pool

from .runner import configure_direct, set_owners, validate_batch


class AVSGConnectorWorker(HiSparseConnectorWorker):
    """Own the per-worker AVSG hot pool and shared Host bindings."""

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        pool = get_hisparse_host_pool(self.vllm_config, self.kv_cache_config)
        (source_group,) = self.kv_cache_config.host_group_ids
        names = self.kv_cache_config.kv_cache_groups[source_group].layer_names
        context = self.vllm_config.compilation_config.static_forward_context
        impls = [context[name].impl for name in names]
        handles = [impl.avsg_layer for impl in impls]
        with self._register_host_pool(pool, handles):
            states = handles[0].request_state_indices
            if (states is None or states.numel() != self.vllm_config.scheduler_config.max_num_seqs
                    or any(h.request_state_indices is not states for h in handles)):
                raise ValueError("AVSG requires one shared request-state mapping")
            self.request_state_indices = states
            self._group_leaders = [(name, h) for name, h in zip(names, handles, strict=True) if h.is_group_leader]
            self._pending_invalid_block_ids = []
            self.host_caches = tuple(h.avsg_host_rows for h in handles)
            self._completed_host_copy_dst_ids = []
            self.runtime = configure_direct(handles, impls, self.vllm_config)
            self._initialized = True

    def start_step(
        self,
        metadata,
        request_state_indices: torch.Tensor | None,
        request_ids: list[str] | None = None,
        num_tokens: int = 0,
    ) -> None:
        if metadata.command and metadata.command.page_transfers:
            raise RuntimeError("AVSG direct worker received an unexpected resident transfer")
        if self.shared_host_region is not None and not num_tokens:
            get_tp_group().barrier()
        if metadata.host_block_copies:
            # Both target and draft publish on the compute stream before Host copies.
            self._copy_host_blocks(metadata.host_block_copies, torch.accelerator.current_stream())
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

    def reset_hot_state(self) -> None:
        for _, runtime in self._group_leaders:
            runtime.avsg_epoch.add_(1)

    def get_kv_connector_stats(self):
        # Native swap counters do not describe AVSG Plan/Copy.
        return None

    def finish_forward(self) -> None:
        pass

    def take_transfer_updates(self) -> tuple[list[int], list[int]]:
        return [], []

    def _release_caches(self) -> None:
        for handle in self.cache_handles:
            handle.binding = None  # Drop device views before unregistering Host memory.
        super()._release_caches()
        self.runtime = self.request_state_indices = self.shared_host_region = None
        self.host_caches = self.cache_handles = self._group_leaders = ()
        self.pinned_host_pools = []

    def shutdown(self) -> None:
        if self._initialized:
            torch.accelerator.synchronize()
            self._release_caches()
