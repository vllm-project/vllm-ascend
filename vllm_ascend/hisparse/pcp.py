# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Separate PCP query rows from rank-major HiSparse KV writes.

C8 PCP prefill and request-sharded decode, including full graphs.
Core retains residency scheduling, DMA and the Host write completion fence.
"""

from dataclasses import replace

import torch
import vllm.v1.worker.ubatching as ubatching
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.v1.core.single_type_kv_cache_manager import HiSparseHotManager
from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector

from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.35.0"):
    from vllm.v1.core.single_type_kv_cache_manager import HiSparseResidentManager as HiSparseDeviceManager
else:
    from vllm.v1.core.single_type_kv_cache_manager import HiSparseDeviceManager


def prepare_pcp_query_metadata(metadata, states, local_states, world_size):
    """Keep graph inputs at fixed addresses across capture and real steps."""
    states.fill_(-1)
    states[: local_states.numel()].copy_(local_states)
    count = metadata.num_input_tokens * world_size
    # Keep the fixed backing address, but expose only this batch's request rows.
    metadata.hisparse_request_state_indices = states[: local_states.numel()]
    metadata.hisparse_num_write_tokens = count
    # Gathered slots already mark padding with -1; scatter needs no row counter.
    metadata.hisparse_num_valid_write_rows = None


def get_pcp_write_request_ids(global_batch, gather_indices, write_mask):
    rows = torch.bucketize(gather_indices.contiguous(), global_batch.query_start_loc[1:].contiguous(), right=True).to(
        torch.int32
    )
    rows.masked_fill_(~write_mask, -1)
    return rows


def prepare_pcp_query_states(cache, metadata):
    """Bind local query states before the leader prefetches its followers."""
    states = getattr(metadata, "hisparse_request_state_indices", None)
    if states is not None:
        for member in cache.index_group_caches:
            member.runtime.request_state_indices = states
            host_mirror_required = metadata.pcp_has_global_prefill or member.runtime.eager_host_mirror
            if vllm_version_is("0.35.0"):
                member.host_mirror_required = host_mirror_required
            else:
                ubatch = ubatching.dbo_current_ubatch_context()  # type: ignore[attr-defined]
                key = None if ubatch is None else ubatch.id
                forward_state = member._forwards[key]  # type: ignore[attr-defined]
                member._forwards[key] = replace(  # type: ignore[attr-defined]
                    forward_state,
                    host_mirror_required=host_mirror_required,
                )


def hisparse_write_target(cache, metadata, num_input_rows, num_slot_rows):
    """Gathered writes include padding and must not use Core's decode row cap."""
    count = getattr(metadata, "hisparse_num_write_tokens", None)
    if count is None:
        return cache.write_target(num_input_rows, num_slot_rows)
    assert cache.view is not None and cache.slot_mapping is not None
    count = min(num_input_rows, num_slot_rows, count)
    return cache.view.cache, cache.slot_mapping[:count], count


def prepare_pcp_mirror_staging(worker):
    """Size pinned Host slot staging for gathered rows before graph capture."""
    config = worker.vllm_config
    capacity = (
        config.scheduler_config.max_num_batched_tokens * config.parallel_config.prefill_context_parallel_size
        + config.scheduler_config.max_num_seqs * (config.num_lookahead_tokens + 1)
    )
    staging = worker._slot_mapping_staging
    if staging is not None and staging.slots.numel() < capacity:
        staging.slots = torch.empty(capacity, dtype=staging.slots.dtype, pin_memory=True)


class PCPHiSparseConnector(ActiveKVConnector):
    """Use canonical requests for Core and gathered slots for Resident/Host DMA."""

    def __init__(self, connector, manager, block_tables, host_group_id, *, hisparse_worker):
        self.__dict__.update(connector.__dict__)
        self._hisparse_worker = hisparse_worker
        self._pcp_manager = manager
        self._pcp_group_metadata = []
        self._pcp_write_request_ids = None
        self._global_block_tables = block_tables
        groups = hisparse_worker.kv_cache_config.kv_cache_groups
        resident_groups = [i for i, group in enumerate(groups) if issubclass(group.manager_cls, HiSparseDeviceManager)]
        hot_groups = [
            i
            for i, group in enumerate(groups)
            if issubclass(group.manager_cls, HiSparseHotManager)
            for _ in group.layer_names
        ]
        self._pcp_bindings = []
        for cache, hot_group in zip(hisparse_worker.cache_handles, hot_groups, strict=True):
            group_index = (
                cache.runtime.resident_source_index if vllm_version_is("0.35.0") else cache.runtime.device_group_index
            )
            self._pcp_bindings.append((cache, resident_groups[group_index], hot_group))
        self._pcp_host_group_id = host_group_id
        # Bind before graph capture, which bypasses connector.pre_forward.
        slots = manager._gathered_kv_slot_mappings
        tables = manager._local_block_tables
        assert slots is not None and tables is not None
        for cache, group_id, hot_group_id in self._pcp_bindings:
            self._bind_cache_layout(cache, group_id, hot_group_id, slots, tables)

    def _bind_cache_layout(self, cache, group_id, hot_group_id, slots, tables):
        cache.slot_mapping = slots[group_id]
        cache.mirror_slot_mapping = slots[self._pcp_host_group_id]
        # Resident keeps its persistent state table; Source/Hot use query rows.
        if vllm_version_is("0.35.0"):
            cache.source_block_table = tables[self._pcp_host_group_id]
        else:
            cache.host_block_table = tables[self._pcp_host_group_id]
        cache.runtime.hot_block_table = tables[hot_group_id]

    def prepare_draft_prefill(self):
        slots = self._pcp_manager._gathered_kv_slot_mappings
        tables = self._pcp_manager._local_block_tables
        for cache, group_id, hot_group_id in self._pcp_bindings:
            if cache.draft_layer:
                self._bind_cache_layout(cache, group_id, hot_group_id, slots, tables)

    def prepare_draft_decode(self):
        """Later draft steps are replicated; use global rows without KV gather."""
        states = self._hisparse_worker.request_state_indices
        block_tables = self._global_block_tables
        for cache, group_id, hot_group_id in self._pcp_bindings:
            if cache.draft_layer:
                self._bind_cache_layout(
                    cache, group_id, hot_group_id, block_tables.slot_mappings, block_tables.input_block_tables
                )
                cache.runtime.request_state_indices = states

    def _build_load_kwargs(self, scheduler_output, input_batch, attn_metadata):
        self._pcp_group_metadata = []
        self._pcp_write_request_ids = None
        if input_batch is None:
            return super()._build_load_kwargs(scheduler_output, input_batch, attn_metadata)
        if attn_metadata is None and is_forward_context_available():
            attn_metadata = get_forward_context().attn_metadata
        manager = self._pcp_manager
        global_batch = manager.global_batch
        write_request_ids = None
        if manager.shard_decode_requests or global_batch.is_prefilling_np.any():
            write_request_ids = get_pcp_write_request_ids(
                global_batch, manager._padded_gather_idx, manager._gathered_kv_write_mask
            )
        count = write_request_ids.numel() if write_request_ids is not None else input_batch.num_tokens_after_padding
        self._pcp_write_request_ids = write_request_ids
        metadata_by_layer = attn_metadata or {}
        self._pcp_group_metadata = [
            (cache, metadata)
            for name, cache in self._hisparse_worker._group_leaders
            if (metadata := metadata_by_layer.get(name)) is not None
        ]
        # Keep Core's lifecycle canonical and snapshot all gathered slots.
        load_kwargs = super()._build_load_kwargs(scheduler_output, global_batch, attn_metadata)
        load_kwargs["num_tokens"] = count
        return load_kwargs

    def _start_load_kv(self):
        # Empty kwargs mark a no_forward step without a batch. Run Core's lifecycle and skip PCP query binding.
        runs_forward = bool(self._pending_load_kwargs)
        super()._start_load_kv()
        if not runs_forward:
            return
        self.prepare_draft_prefill()
        # FULL replay also needs the resolver bound to local query states.
        for cache, metadata in self._pcp_group_metadata:
            prepare_pcp_query_states(cache, metadata)

    def prepare_host_mirror(self):
        for leader, metadata in self._pcp_group_metadata:
            for cache in leader.index_group_caches:
                req_id_per_token = (
                    metadata.req_id_per_token if self._pcp_write_request_ids is None else self._pcp_write_request_ids
                )
                host_mirror_required = metadata.pcp_has_global_prefill or cache.runtime.eager_host_mirror
                if vllm_version_is("0.35.0"):
                    cache.num_actual_tokens = metadata.hisparse_num_write_tokens
                    cache.req_id_per_token = req_id_per_token
                    cache.host_mirror_required = host_mirror_required
                else:
                    ubatch = ubatching.dbo_current_ubatch_context()  # type: ignore[attr-defined]
                    key = None if ubatch is None else ubatch.id
                    forward_state = cache._forwards[key]  # type: ignore[attr-defined]
                    cache._forwards[key] = replace(  # type: ignore[attr-defined]
                        forward_state,
                        num_actual_tokens=metadata.hisparse_num_write_tokens,
                        req_id_per_token=req_id_per_token,
                        host_mirror_required=host_mirror_required,
                    )

    def finish_forward(self):
        if not self._disabled:
            self.prepare_host_mirror()
        return super().finish_forward()


def adapt_pcp_hisparse_connector(runner):
    connector = runner.kv_connector
    if runner.pcp_manager is None:
        return connector

    from vllm_ascend.hisparse.connector import HiSparseConnector

    # Taking over ActiveKVConnector state must not discard a subclass's lifecycle.
    if type(connector) is not ActiveKVConnector:
        raise ValueError(f"HiSparse PCP requires ActiveKVConnector, got {type(connector).__name__}.")
    inner = connector.kv_connector
    if type(inner) is HiSparseConnector:
        source = inner
    else:
        from vllm_ascend.distributed.kv_transfer.ascend_multi_connector import AscendMultiConnector

        if type(inner) is not AscendMultiConnector:
            raise ValueError(f"Unsupported HiSparse PCP connector: {type(inner).__name__}.")
        source = inner.get_hisparse_child()
    worker = source.connector_worker
    prepare_pcp_mirror_staging(worker)
    # Core disables shared Host pools under PCP (vllm/v1/hisparse/runtime.py:300)
    # and selects exactly one host-resident group (vllm/v1/hisparse/layout.py:317).
    (host_group_id,) = runner.kv_cache_config.host_group_ids
    adapted = PCPHiSparseConnector(
        connector, runner.pcp_manager, runner.block_tables, host_group_id, hisparse_worker=worker
    )
    if runner.speculator is not None:
        runner.speculator.hisparse_pcp_connector = adapted
    return adapted
