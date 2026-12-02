# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Adapt Mooncake transfers to HiSparse Host Source and NPU Indexer groups."""

import ctypes
import logging
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import replace
from functools import partial
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from vllm.config import ModelConfig, VllmConfig
from vllm.logger import logger
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheSpec

from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakePullConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakePPTransferMetadata,
    MooncakeTPTransferMetadata,
    MooncakeTransferMetadata,
    MooncakeTransferMetadataGroups,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import (
    MooncakePullRecvingThread,
    _MemFabricPullWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_worker import (
    LayerTransferBatch,
    LayerTransferRequest,
    MooncakePushConnectorWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.transport import _MemFabricTransport
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import (
    as_kv_cache_tensors,
)
from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import batch_transfer_sync_read
from vllm_ascend.distributed.kv_transfer.utils.utils import as_uint64_transfer_array, concat_uint64_chunks
from vllm_ascend.hisparse.binding import get_hisparse_indexer_specs, write_hisparse_indexer_c8
from vllm_ascend.utils import get_kv_cache_tensor_layers

WriteAddresses = tuple[list[int], list[int], list[int]]

_INDEXER_STAGING_BYTES = 32 * 1024 * 1024
# Two batches of index tensors plus the per-page slot offset fit in 4 MiB for C8 K128/block128.
_INDEXER_STAGING_INDEX_BYTES = 4 * 1024 * 1024


def get_indexer_staging_reserve_bytes(specs: Iterable[KVCacheSpec]) -> int:
    """Reserve the shared staging buffer and its index tensors."""
    if any(isinstance(spec, AscendSFAIndexerCacheSpec) and spec.cache_sparse_li_c8 for spec in specs):
        return _INDEXER_STAGING_BYTES + _INDEXER_STAGING_INDEX_BYTES
    return 0


class _HiSparsePullThread(MooncakePullRecvingThread):
    _indexer_staging: torch.Tensor | None = None
    _indexer_staging_stream: Any
    _indexer_staging_lock: threading.Lock
    _indexer_destinations: dict[str, tuple[torch.Tensor, torch.Tensor]]

    def _execute_tp_transfer_bucket(
        self,
        remote_pp_rank,
        remote_pcp_rank,
        remote_tp_rank,
        remote_pcp_size,
        remote_tp_size,
        remote_dcp_size,
        remote_metadata,
        transfer_entries_by_spec,
    ) -> None:
        direct = transfer_entries_by_spec
        staging = self._indexer_staging
        staged = []
        session_id = ""
        if staging is not None and self.pcp_size == 1:
            peer = remote_metadata.metadata_by_pcp_rank[remote_pcp_rank].metadata_by_tp_rank[remote_tp_rank]
            session_id = f"{peer.local_ip}:{peer.te_rpc_port}"
            direct = {}
            for spec_index, layers in transfer_entries_by_spec.items():
                plan, direct_layers = self._plan_indexer_reads(peer, remote_metadata, layers)
                staged.extend(plan)
                if direct_layers:
                    direct[spec_index] = direct_layers
        super()._execute_tp_transfer_bucket(
            remote_pp_rank,
            remote_pcp_rank,
            remote_tp_rank,
            remote_pcp_size,
            remote_tp_size,
            remote_dcp_size,
            remote_metadata,
            direct,
        )
        if not staged or staging is None:
            return

        ranges = 0
        with self._indexer_staging_lock:
            for _, caches, remote_bases, page_sizes, pairs in staged:
                ranges += self._pull_indexer_entry(session_id, staging, caches, remote_bases, page_sizes, pairs)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "HiSparse Indexer staged READ for requests %s used %d ranges on TP rank %d",
                sorted({request_id for request_id, *_ in staged}),
                ranges,
                self.tp_rank,
            )

    def _plan_indexer_reads(self, peer, remote_metadata, layers):
        plan = []
        direct = {}
        sorted_pairs: dict[tuple[int, int, int], list[tuple[int, int]] | None] = {}
        for layer_pair, entries in layers.items():
            local_index, remote_index = layer_pair
            caches = self._indexer_destinations.get(self.layer_names[local_index])
            remote_bases = peer.kv_caches_base_addr[remote_index]
            page_sizes = remote_metadata.block_lens[remote_index]
            if (
                caches is None
                or len(remote_bases) != 2
                or page_sizes != self.block_lens[local_index]
                or page_sizes != remote_metadata.block_strides[remote_index]
                or page_sizes == self.block_strides[local_index]
            ):
                return [], layers
            layer_plan = []
            direct_entries = []
            local_capacity = caches[0].shape[0]
            for entry in entries:
                request_id, local_blocks, remote_blocks = entry
                # Mooncake reuses the same block lists for layers sharing a mapping.
                cache_key = (id(local_blocks), id(remote_blocks), local_capacity)
                if cache_key not in sorted_pairs:
                    if (
                        len(local_blocks) != len(remote_blocks)
                        or len(set(local_blocks)) != len(local_blocks)
                        or any(not 0 <= block < local_capacity for block in local_blocks)
                        or any(block < 0 for block in remote_blocks)
                    ):
                        return [], layers
                    pairs = sorted(zip(remote_blocks, local_blocks, strict=True))
                    sorted_pairs[cache_key] = (
                        pairs if any(right[0] == left[0] + 1 for left, right in zip(pairs, pairs[1:])) else None
                    )
                cached_pairs = sorted_pairs[cache_key]
                if cached_pairs is None:
                    direct_entries.append(entry)
                else:
                    layer_plan.append((request_id, caches, remote_bases, page_sizes, cached_pairs))

            if direct_entries and layer_plan:
                # Splitting reads must preserve the order of writes to shared pages.
                direct_blocks = {block for _, blocks, _ in direct_entries for block in blocks}
                if not direct_blocks.isdisjoint(block for *_, pairs in layer_plan for _, block in pairs):
                    direct[layer_pair] = entries
                    continue
            if direct_entries:
                direct[layer_pair] = direct_entries
            plan.extend(layer_plan)
        return plan, direct

    def _pull_indexer_entry(self, session_id, staging, caches, remote_bases, page_sizes, pairs):
        key, scale = caches
        page_bytes = sum(page_sizes)
        capacity = staging.numel() // page_bytes
        key_bytes = capacity * page_sizes[0]
        staging_key = staging[:key_bytes].view(key.dtype).view(capacity, *key.shape[1:])
        staging_scale = staging[key_bytes : capacity * page_bytes].view(scale.dtype).view(capacity, *scale.shape[1:])
        block_size = key.shape[1]
        stream = self._indexer_staging_stream
        range_count = 0
        for offset in range(0, len(pairs), capacity):
            remote_blocks, local_blocks = zip(*pairs[offset : offset + capacity], strict=True)
            count = len(local_blocks)
            block_ranges = self._prepare_block_transfer_ranges(list(range(count)), list(remote_blocks), coalesce=True)
            local_chunks: list[npt.NDArray[np.uint64]] = []
            remote_chunks: list[npt.NDArray[np.uint64]] = []
            length_chunks: list[npt.NDArray[np.uint64]] = []
            for buffer, remote_base, size in zip((staging_key, staging_scale), remote_bases, page_sizes, strict=True):
                self._append_block_transfer_addresses(
                    block_ranges,
                    buffer.data_ptr(),
                    remote_base,
                    size,
                    size,
                    size,
                    local_chunks,
                    remote_chunks,
                    length_chunks,
                )
            lengths = concat_uint64_chunks(length_chunks)
            if (
                batch_transfer_sync_read(
                    self.engine,
                    session_id,
                    concat_uint64_chunks(local_chunks),
                    concat_uint64_chunks(remote_chunks),
                    lengths,
                )
                < 0
            ):
                raise RuntimeError(f"HiSparse Indexer staged read failed for session {session_id}")
            try:
                with torch.npu.stream(stream):
                    pages = torch.tensor(local_blocks, dtype=torch.int64, device=key.device)
                    tokens = torch.arange(block_size, device=key.device)
                    slots = (pages[:, None] * block_size + tokens).flatten()
                    write_hisparse_indexer_c8(key, scale, staging_key[:count], staging_scale[:count], slots)
            finally:
                # The next READ may reuse the same registered addresses.
                stream.synchronize()
            range_count += lengths.size
        return range_count

    def _append_spec_transfer_addresses(
        self,
        spec_index,
        remote_pcp_rank,
        remote_tp_rank,
        remote_pcp_size,
        remote_tp_size,
        remote_dcp_size,
        transfer_entries_by_layer,
        remote_metadata,
        src_list,
        dst_list,
        length_list,
    ) -> Callable[[], None] | None:
        if self.pcp_size != 1:
            raise ValueError("HiSparse Pull requires D PCP=1")
        host_layers = {
            pair: entries
            for pair, entries in transfer_entries_by_layer.items()
            if self.kv_cache_config.kv_cache_groups[self.group_indices[pair[0]]].host_resident
        }
        ordinary = {pair: entries for pair, entries in transfer_entries_by_layer.items() if pair not in host_layers}
        if ordinary:
            super()._append_spec_transfer_addresses(
                spec_index,
                remote_pcp_rank,
                remote_tp_rank,
                remote_pcp_size,
                remote_tp_size,
                remote_dcp_size,
                ordinary,
                remote_metadata,
                src_list,
                dst_list,
                length_list,
            )
        if not host_layers:
            return None

        pages_to_reorder: dict[int, tuple[int, int, int]] = {}
        spec = self.kv_cache_specs[spec_index]
        peer = remote_metadata.metadata_by_pcp_rank[remote_pcp_rank].metadata_by_tp_rank[remote_tp_rank]
        for (local_index, remote_index), entries in host_layers.items():
            self._append_host_layer_reads(
                spec,
                local_index,
                remote_index,
                peer.kv_caches_base_addr[remote_index],
                remote_metadata,
                entries,
                local_chunks=src_list,
                remote_chunks=dst_list,
                length_chunks=length_list,
                pages_to_reorder=pages_to_reorder,
            )
        return partial(self._reorder_host_pages, pages_to_reorder) if pages_to_reorder else None

    def _append_host_layer_reads(
        self,
        spec,
        local_index,
        remote_index,
        remote_bases,
        remote_metadata,
        entries,
        *,
        local_chunks,
        remote_chunks,
        length_chunks,
        pages_to_reorder,
    ):
        row_bytes, components = self._host_pull_components(
            spec, local_index, remote_index, remote_bases, remote_metadata
        )
        local_base = self.kv_caches_base_addr[local_index][0]
        local_stride = self.block_strides[local_index][0]
        page_bytes = spec.block_size * row_bytes
        can_coalesce = len(components) == 1 and local_stride == components[0][1] == page_bytes
        local_dsts: list[int] = []
        remote_srcs: list[int] = []
        lengths: list[int] = []
        for _, local_blocks, remote_blocks in entries:
            if can_coalesce:
                if len(local_blocks) != len(remote_blocks):
                    raise ValueError("HiSparse Pull requires matching local and remote block counts")
                if not local_blocks:
                    continue
                remote_base, remote_stride, _, _ = components[0]
                self._append_block_transfer_addresses(
                    self._prepare_host_block_transfer_ranges(local_blocks, remote_blocks),
                    local_base,
                    remote_base,
                    local_stride,
                    remote_stride,
                    page_bytes,
                    local_chunks,
                    remote_chunks,
                    length_chunks,
                )
                continue
            for local_block, remote_block in zip(local_blocks, remote_blocks, strict=True):
                local_page = local_base + local_block * local_stride
                if self._append_host_page_reads(
                    local_page, remote_block, components, spec.block_size, row_bytes, local_dsts, remote_srcs, lengths
                ):
                    pages_to_reorder[local_page] = (spec.block_size, row_bytes, components[0][2])
        if lengths:
            local_chunks.append(as_uint64_transfer_array(local_dsts))
            remote_chunks.append(as_uint64_transfer_array(remote_srcs))
            length_chunks.append(as_uint64_transfer_array(lengths))

    @staticmethod
    def _prepare_host_block_transfer_ranges(local_blocks, remote_blocks):
        local = np.asarray(local_blocks, dtype=np.int64)
        remote = np.asarray(remote_blocks, dtype=np.int64)
        local_steps, remote_steps = np.diff(local), np.diff(remote)
        joins = (local_steps == remote_steps) & (np.abs(local_steps) == 1)
        # Adjacent legal steps in opposite directions would revisit a page.
        turns = joins[1:] & joins[:-1] & (local_steps[1:] != local_steps[:-1])
        joins[1:] &= ~turns
        starts = np.concatenate(([0], np.flatnonzero(~joins) + 1))
        stops = np.concatenate((starts[1:], [local.size]))
        low_ends = np.where(local[starts] <= local[stops - 1], starts, stops - 1)
        return local[low_ends].astype(np.uint64), remote[low_ends].astype(np.uint64), (stops - starts).astype(np.uint64)

    @staticmethod
    def _append_host_page_reads(
        local_page, remote_block, components, tokens_per_page, row_bytes, local_dsts, remote_srcs, lengths
    ):
        remote_pages = [
            (base + remote_block * stride, token_bytes, row_offset)
            for base, stride, token_bytes, row_offset in components
        ]
        # MemFabric READ accepts local destinations before remote sources.
        if len(remote_pages) == 1:
            remote_page, _, _ = remote_pages[0]
            local_dsts.append(local_page)
            remote_srcs.append(remote_page)
            lengths.append(tokens_per_page * row_bytes)
            return
        offset = 0
        for remote_page, token_bytes, _ in remote_pages:
            component_bytes = tokens_per_page * token_bytes
            local_dsts.append(local_page + offset)
            remote_srcs.append(remote_page)
            lengths.append(component_bytes)
            offset += component_bytes
        return True

    @staticmethod
    def _reorder_host_pages(pages: dict[int, tuple[int, int, int]]) -> None:
        scratch = np.empty(max(tokens * row_bytes for tokens, row_bytes, _ in pages.values()), dtype=np.uint8)
        for local_page, (tokens, row_bytes, first_component_bytes) in pages.items():
            page_bytes = tokens * row_bytes
            page = np.frombuffer((ctypes.c_uint8 * page_bytes).from_address(local_page), dtype=np.uint8)
            source = scratch[:page_bytes]
            source[:] = page
            rows = page.reshape(tokens, row_bytes)
            rows[:, :first_component_bytes] = source[: tokens * first_component_bytes].reshape(
                tokens, first_component_bytes
            )
            rows[:, first_component_bytes:] = source[tokens * first_component_bytes :].reshape(
                tokens, row_bytes - first_component_bytes
            )

    def _host_pull_components(self, spec, local_index, remote_index, bases, remote_metadata):
        """Describe P's MLA components and their offsets within a D Host row."""
        if len(self.kv_caches_base_addr[local_index]) != 1 or len(bases) not in (1, 2):
            raise ValueError("HiSparse Pull requires one Host Source and one or two P components")

        return _mla_components(
            spec.block_size,
            bases,
            remote_metadata,
            remote_index,
            self.block_lens[local_index][0],
            spec,
            getattr(self, "model_config", None),
        )


def _mla_components(
    tokens: int,
    bases: Sequence[int],
    source: MooncakeTransferMetadata | MooncakePPTransferMetadata,
    index: int,
    page_bytes: int,
    spec: AttentionSpec,
    model_config: ModelConfig | None,
) -> tuple[int, list[tuple[int, int, int, int]]]:
    sizes = source.block_lens[index]
    strides = source.block_strides[index]
    if len(bases) == 1 and len(source.block_shapes[index][0]) == 1:
        # Component-major MLA is advertised as one flat slot.
        if model_config is None:
            raise ValueError("HiSparse requires a model configuration to unpack a flat MLA slot")
        hf = model_config.hf_text_config
        latent_bytes = tokens * hf.kv_lora_rank * spec.dtype.itemsize
        rope_bytes = tokens * hf.qk_rope_head_dim * spec.dtype.itemsize
        if latent_bytes + rope_bytes > sizes[0]:
            raise ValueError("P MLA slot is smaller than its NoPE/RoPE payload")
        bases = [bases[0], bases[0] + latent_bytes]
        sizes = [latent_bytes, rope_bytes]
        strides = [strides[0], strides[0]]

    total_bytes = sum(sizes)
    if total_bytes != page_bytes:
        raise ValueError(
            f"HiSparse MLA component sizes {sizes} total {total_bytes} bytes, "
            f"but the Host Source page size is {page_bytes} bytes"
        )
    if any(size % tokens for size in sizes):
        raise ValueError(f"HiSparse MLA component sizes {sizes} must each be divisible by {tokens} tokens per page")

    row_offset = 0
    components = []
    for base, stride, size in zip(bases, strides, sizes, strict=True):
        token_bytes = size // tokens
        components.append((base, stride, token_bytes, row_offset))
        row_offset += token_bytes
    return row_offset, components


class _HiSparseDestinationCaches(MooncakeBaseConnectorWorker):
    _indexer_staging: torch.Tensor | None = None
    _stage_indexer_reads = False

    def _register_transfer_buffers(self, ptrs: list[int], lengths: list[int]) -> None:
        # URMA is communication-based: both P sources and D Host/Indexer destinations need MRs.
        regions: dict[int, int] = {}
        for ptr, length in zip(ptrs, lengths, strict=True):
            for base, size in getattr(self, "_host_pool_regions", {}).items():
                if base <= ptr < base + size:
                    if ptr + length > base + size:
                        raise ValueError("HiSparse transfer region exceeds its Host pool")
                    # Register the owner once instead of overlapping per-layer Source views.
                    ptr, length = base, size
                    break
            regions[ptr] = max(regions.get(ptr, 0), length)
        if self._indexer_staging is not None:
            regions[self._indexer_staging.data_ptr()] = self._indexer_staging.nbytes
        super()._register_transfer_buffers(list(regions), list(regions.values()))

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor | list[torch.Tensor]]) -> None:
        config = self.kv_cache_config
        transfer_group_ids = set(config.transfer_group_ids)
        if config.hisparse_shared_host_pool and self.tp_rank != 0:
            # TP rank 0 imports the shared Host allocation for all local ranks.
            transfer_group_ids.difference_update(config.host_group_ids)
        excluded_layers = {
            name
            for group_id, group in enumerate(config.kv_cache_groups)
            if group_id not in transfer_group_ids
            for name in group.layer_names
        }
        caches = {name: cache for name, cache in kv_caches.items() if name not in excluded_layers}
        if self.kv_transfer_config.is_kv_consumer:
            self._prepare_destination_caches(caches, transfer_group_ids)

        # Keep group IDs and allocation geometry intact while narrowing the
        # layer list seen by the ordinary Mooncake registration flow.
        tensors = []
        for tensor in config.kv_cache_tensors:
            layers = [name for name in get_kv_cache_tensor_layers(tensor) if name not in excluded_layers]
            if not layers:
                continue
            logical_blocks = config.num_blocks_of(tensor)
            for name in layers:
                for cache in as_kv_cache_tensors(caches.get(name)):
                    if cache.shape[0] % logical_blocks:
                        raise ValueError(
                            f"KV cache layer {name!r} has {cache.shape[0]} physical blocks "
                            f"for {logical_blocks} logical blocks."
                        )
            tensors.append(replace(tensor, layers=layers))

        self.kv_cache_config = replace(config, kv_cache_tensors=tensors)
        try:
            super().register_kv_caches(caches)
        finally:
            self.kv_cache_config = config

    def _prepare_destination_caches(
        self, caches: dict[str, torch.Tensor | list[torch.Tensor]], transfer_group_ids: set[int]
    ) -> None:
        config = self.kv_cache_config
        context = self.vllm_config.compilation_config.static_forward_context
        host_group_ids = transfer_group_ids.intersection(config.host_group_ids)
        source_parts = [
            cache
            for group_id in host_group_ids
            for name in config.kv_cache_groups[group_id].layer_names
            for cache in as_kv_cache_tensors(caches[name])
        ]
        if host_group_ids and (not source_parts or any(cache.device.type != "cpu" for cache in source_parts)):
            raise ValueError("HiSparse PD Source must consist of Host tensors")
        self._host_pool_regions = {
            cache.untyped_storage().data_ptr(): cache.untyped_storage().nbytes() for cache in source_parts
        }
        self._indexer_destinations: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        indexer_specs = get_hisparse_indexer_specs(config) if self._stage_indexer_reads else {}
        for group_id in transfer_group_ids:
            group = config.kv_cache_groups[group_id]
            if group.role == "hisparse_indexer":
                for name in group.layer_names:
                    parts = as_kv_cache_tensors(caches[name])
                    stride = getattr(context[name], "hisparse_block_stride", 1)
                    if stride > 1:
                        parts = tuple(cache[::stride] for cache in parts)
                        caches[name] = list(parts)
                    spec = indexer_specs.get(name)
                    if spec is None or not spec.cache_sparse_li_c8 or len(parts) != 2:
                        continue
                    key, scale = parts
                    if key.device.type != "npu":
                        continue
                    # HiSparse's C8 binding already validates K/scale shapes and alignment.
                    if self._indexer_staging is None:
                        self._indexer_staging = key.new_empty((_INDEXER_STAGING_BYTES,), dtype=torch.uint8)
                    self._indexer_destinations[name] = (key, scale)

    def _set_host_handshake_layout(self) -> None:
        metadata = self.xfer_handshake_metadata
        assert isinstance(metadata, MooncakeTransferMetadata)
        config = self.kv_cache_config
        host_groups = set(config.host_group_ids)
        host_blocks = config.hisparse_host_num_blocks
        assert host_blocks is not None
        scales = list(metadata.block_size_scales)
        for index, (group_id, name) in enumerate(zip(metadata.group_indices, metadata.layer_names, strict=True)):
            if group_id in host_groups:
                parts = as_kv_cache_tensors(self.kv_caches[name])
                scales[index] = [cache.shape[0] // host_blocks for cache in parts[: len(scales[index])]]
        host_layers = tuple(sorted(name for i in host_groups for name in config.kv_cache_groups[i].layer_names))
        self.xfer_handshake_metadata = replace(
            metadata,
            block_size_scales=scales,
            hisparse_host_layers=host_layers,
            hisparse_shared_host=config.hisparse_shared_host_pool,
        )


class _HiSparsePDWorker(_HiSparseDestinationCaches, _MemFabricPullWorker):
    _stage_indexer_reads = True
    receiving_thread_cls = _HiSparsePullThread

    def _create_recving_thread(self, ready_event: threading.Event) -> MooncakePullRecvingThread:
        self._set_host_handshake_layout()
        thread = super()._create_recving_thread(ready_event)
        if isinstance(thread, _HiSparsePullThread) and self._indexer_staging is not None:
            thread._indexer_staging = self._indexer_staging
            thread._indexer_destinations = self._indexer_destinations
            thread._indexer_staging_lock = threading.Lock()
            thread._indexer_staging_stream = torch.npu.Stream(device=self._indexer_staging.device)
        return thread


class _MemFabricPushWorker(_MemFabricTransport, MooncakePushConnectorWorker):
    """Send restored and newly computed P pages while AscendStore holds the layer slot."""

    def _get_remote_metadata(self, params: dict[str, Any]) -> MooncakeTransferMetadataGroups:
        remote = super()._get_remote_metadata(params)
        if any(pp.hisparse_host_layers for pp in remote.metadata_by_pp_rank.values()):
            if (
                self.tp_size != remote.tp_size
                or self.pcp_size != 1
                or remote.pcp_size != 1
                or self.dcp_size != 1
                or remote.dcp_size != 1
                or self.pp_size != 1
                or remote.pp_size != 1
            ):
                raise ValueError("Layerwise HiSparse Push requires equal TP and PP=PCP=DCP=1 on both endpoints")
            layers = set(remote.metadata_by_pp_rank[0].layer_names)
            if layers != set(self._layer_indices):
                raise ValueError("P and D layerwise HiSparse transfer layers differ")
        return remote

    def _build_attention_transfer_arrays(
        self,
        batch: LayerTransferBatch,
        local_index: int,
        remote_index: int,
        pp: MooncakePPTransferMetadata,
        worker: MooncakeTPTransferMetadata,
        spec: AttentionSpec,
    ) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint64], npt.NDArray[np.uint64]]:
        host_layer = batch.layer_name in pp.hisparse_host_layers
        if not pp.hisparse_host_layers or (not host_layer and not isinstance(spec, AscendSFAIndexerCacheSpec)):
            return super()._build_attention_transfer_arrays(batch, local_index, remote_index, pp, worker, spec)

        local = self.transfer_metadata
        remote_bases = worker.kv_caches_base_addr[remote_index]
        tokens = local.layer_block_sizes[local_index] // local.block_size_scales[local_index][0]
        if isinstance(spec, AscendSFAIndexerCacheSpec) and not host_layer:
            src, dst, sizes = self._indexer_write_addresses(
                batch.requests, tokens, spec, local_index, pp, remote_index, remote_bases
            )
        else:
            local_bases = local.kv_caches_base_addr[local_index]
            if len(local_bases) not in (1, 2) or len(remote_bases) != 1:
                raise ValueError("HiSparse Push requires one Host Source and one or two P components")
            row_bytes, components = _mla_components(
                tokens,
                local_bases,
                local,
                local_index,
                pp.block_lens[remote_index][0],
                spec,
                self.vllm_config.model_config,
            )
            src, dst, sizes = self._host_write_addresses(
                batch.requests, tokens, components, row_bytes, remote_bases[0], pp.block_strides[remote_index][0]
            )
        return np.asarray(src, dtype=np.uint64), np.asarray(dst, dtype=np.uint64), np.asarray(sizes, dtype=np.uint64)

    @staticmethod
    def _host_write_addresses(
        requests: Sequence[LayerTransferRequest],
        tokens: int,
        components: Sequence[tuple[int, int, int, int]],
        row_bytes: int,
        host_base: int,
        host_stride: int,
    ) -> WriteAddresses:
        """Write only the valid part of each page directly into token-major Host Source."""
        addresses: WriteAddresses = ([], [], [])
        sources, destinations, lengths = addresses
        for req in requests:
            if len(components) == 1:
                base, stride, _, _ = components[0]
                _append_page_writes(req, tokens, (base, stride), (host_base, host_stride), (row_bytes,), addresses)
                continue
            for local_id, remote_id, start, stop in _push_pages(req, tokens):
                host_page = host_base + remote_id * host_stride
                for base, stride, width, offset in components:
                    source_page = base + local_id * stride
                    for row in range(start, stop):
                        sources.append(source_page + row * width)
                        destinations.append(host_page + row * row_bytes + offset)
                        lengths.append(width)
        return addresses

    def _indexer_write_addresses(
        self,
        requests: Sequence[LayerTransferRequest],
        tokens: int,
        spec: AscendSFAIndexerCacheSpec,
        local_index: int,
        pp: MooncakePPTransferMetadata,
        remote_index: int,
        remote_bases: Sequence[int],
    ) -> WriteAddresses:
        widths = [spec.num_kv_heads * spec.head_size * spec.dtype.itemsize]
        if spec.scale_dim:
            widths.append(spec.num_kv_heads * spec.scale_dim * spec.scale_dtype.itemsize)
        sizes = [tokens * width for width in widths]

        def planes(
            metadata: MooncakeTransferMetadata | MooncakePPTransferMetadata, index: int, pointers: Sequence[int]
        ) -> list[tuple[int, int]]:
            regions = list(zip(pointers, metadata.block_strides[index], strict=True))
            if metadata.block_lens[index] == sizes and len(regions) == len(sizes):
                return regions
            if len(regions) == 1 and metadata.block_lens[index] == [sum(sizes)] and len(sizes) == 2:
                base, stride = regions[0]
                return [(base, stride), (base + sizes[0], stride)]
            raise ValueError("HiSparse Push Indexer component sizes differ from the cache spec")

        local = self.transfer_metadata
        local_bases = local.kv_caches_base_addr[local_index]
        sources = planes(local, local_index, local_bases)
        destinations = planes(pp, remote_index, remote_bases)
        if len(local_bases) == len(remote_bases) == 1:
            transfers = [(sources[0], destinations[0], widths)]
        else:
            transfers = [(s, d, [w]) for s, d, w in zip(sources, destinations, widths, strict=True)]
        addresses: WriteAddresses = ([], [], [])
        for req in requests:
            for source, destination, row_widths in transfers:
                _append_page_writes(req, tokens, source, destination, row_widths, addresses)
        return addresses


def _push_pages(req: LayerTransferRequest, tokens: int) -> Iterator[tuple[int, int, int, int]]:
    page_start = req.start_token // tokens * tokens
    for local_id, remote_id in zip(req.local_block_ids, req.remote_block_ids, strict=True):
        yield local_id, remote_id, max(0, req.start_token - page_start), min(tokens, req.end_token - page_start)
        page_start += tokens


def _full_push_ranges(
    local_ids: Sequence[int],
    remote_ids: Sequence[int],
    source: tuple[int, int],
    destination: tuple[int, int],
    page_bytes: int,
) -> WriteAddresses:
    """Vectorize whole-page descriptors, including descending physical allocations."""
    src_base, src_stride = source
    dst_base, dst_stride = destination
    local = np.fromiter(local_ids, dtype=np.uint64)
    remote = np.fromiter(remote_ids, dtype=np.uint64)
    if src_stride == dst_stride == page_bytes:
        p_step, d_step = np.diff(local.view(np.int64)), np.diff(remote.view(np.int64))
        join = (p_step == d_step) & (np.abs(p_step) == 1)
        join[1:] &= (p_step[1:] == p_step[:-1]) | ~join[:-1]
        starts = np.concatenate(([0], np.flatnonzero(~join) + 1))
        stops = np.concatenate((starts[1:], [len(local)]))
        low = np.where(local[starts] <= local[stops - 1], starts, stops - 1)
        local, remote = local[low], remote[low]
        sizes = (stops - starts) * page_bytes
    else:
        sizes = np.full(len(local), page_bytes, dtype=np.int64)
    sources = np.uint64(src_base) + local * np.uint64(src_stride)
    destinations = np.uint64(dst_base) + remote * np.uint64(dst_stride)
    return sources.tolist(), destinations.tolist(), sizes.tolist()


def _append_page_writes(
    req: LayerTransferRequest,
    tokens: int,
    source: tuple[int, int],
    destination: tuple[int, int],
    widths: Sequence[int],
    addresses: WriteAddresses,
) -> None:
    """Join valid bytes within one request and one registered region on each peer."""
    sources, destinations, lengths = addresses
    first = len(lengths)

    def append(src: int, dst: int, size: int) -> None:
        if len(lengths) > first and sources[-1] + lengths[-1] == src and destinations[-1] + lengths[-1] == dst:
            lengths[-1] += size
        elif len(lengths) > first and src + size == sources[-1] and dst + size == destinations[-1]:
            sources[-1], destinations[-1] = src, dst
            lengths[-1] += size
        else:
            sources.append(src)
            destinations.append(dst)
            lengths.append(size)

    def append_page(index: int, start: int, stop: int) -> None:
        src = source[0] + req.local_block_ids[index] * source[1]
        dst = destination[0] + req.remote_block_ids[index] * destination[1]
        # One packed Indexer slot is [all keys][all scales]. Clip each plane
        # separately on a partial page and send the whole slot on a full page.
        for width in (sum(widths),) if (start, stop) == (0, tokens) else widths:
            append(src + start * width, dst + start * width, (stop - start) * width)
            src += tokens * width
            dst += tokens * width

    count = len(req.local_block_ids)
    if count != len(req.remote_block_ids):
        raise ValueError("HiSparse Push requires matching local and remote block counts")
    if not count:
        return
    head = req.start_token % tokens
    tail = (req.end_token - 1) % tokens + 1
    if count == 1:
        append_page(0, head, tail)
        return
    if head:
        append_page(0, head, tokens)
    full = slice(int(head > 0), count - int(tail < tokens))
    if full.stop - full.start == 1:
        append_page(full.start, 0, tokens)
    elif full.stop > full.start:
        src, dst, size = _full_push_ranges(
            req.local_block_ids[full], req.remote_block_ids[full], source, destination, tokens * sum(widths)
        )
        append(src[0], dst[0], size[0])
        sources.extend(src[1:])
        destinations.extend(dst[1:])
        lengths.extend(size[1:])
    if tail < tokens:
        append_page(-1, 0, tail)


class _HiSparsePushWorker(_HiSparseDestinationCaches, _MemFabricPushWorker):
    """Publish only the D Host Source owner and each rank's NPU Indexer."""

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor | list[torch.Tensor]]) -> None:
        validate_hisparse_pd_config(self.kv_transfer_config, self.kv_cache_config)
        super().register_kv_caches(kv_caches)
        self._set_host_handshake_layout()


def validate_hisparse_pd_config(transfer, kv_cache_config: KVCacheConfig) -> None:
    """Validate the ordinary P -> HiSparse D layout before creating the Worker."""
    if transfer.is_kv_consumer:
        if kv_cache_config.hisparse_host_num_blocks is None:
            raise ValueError("Mooncake memfabric consumer requires HiSparse Host Source")
        transferable = [group for group in kv_cache_config.kv_cache_groups if group.enable_kv_transfer]
        if len(transferable) != 2 or not transferable[0].host_resident or transferable[1].role != "hisparse_indexer":
            raise ValueError("Mooncake memfabric requires Host Source and NPU Indexer transfer groups")
    elif kv_cache_config.hisparse_host_num_blocks is not None:
        raise ValueError("Mooncake memfabric producer must use ordinary Prefill KV")


class _HiSparseMooncakePullConnector(MooncakePullConnector):
    """Use the HiSparse Worker for MemFabric Pull."""

    def _create_worker(self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig) -> _HiSparsePDWorker:
        transfer = vllm_config.kv_transfer_config
        assert transfer is not None
        validate_hisparse_pd_config(transfer, kv_cache_config)
        return _HiSparsePDWorker(vllm_config, str(self.engine_id), kv_cache_config)
