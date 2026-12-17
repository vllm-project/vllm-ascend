# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Adapt Mooncake transfers to HiSparse Host Source and NPU Indexer groups."""

import ctypes
import math
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from functools import partial
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from typing_extensions import override
from vllm.config import ModelConfig, VllmConfig
from vllm.utils.math_utils import round_up
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, MambaSpec

from vllm_ascend.core.kv_cache_compat import (
    LegacyMambaSpec,
    UniformTypeKVCacheSpecs,
    get_group_layer_layouts,
)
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
from vllm_ascend.distributed.kv_transfer.utils.utils import as_uint64_transfer_array
from vllm_ascend.utils import get_kv_cache_tensor_layers

WriteAddresses = tuple[list[int], list[int], list[int]]


def _is_mamba_transfer_group(group: Any) -> bool:
    """Return whether a device-resident transfer group holds only Mamba/KDA states."""
    if getattr(group, "host_resident", False):
        return False
    spec = getattr(group, "kv_cache_spec", None)
    if spec is None:
        distinct = getattr(group, "distinct_specs", None)
        if distinct:
            return all(isinstance(s, (MambaSpec, LegacyMambaSpec)) for s in distinct)
        return False
    if isinstance(spec, UniformTypeKVCacheSpecs):
        return bool(spec.kv_cache_specs) and all(
            isinstance(s, (MambaSpec, LegacyMambaSpec)) for s in spec.kv_cache_specs.values()
        )
    return isinstance(spec, (MambaSpec, LegacyMambaSpec))


def _unpack_raw_mamba_cache(raw: torch.Tensor, spec: MambaSpec, layer: Any | None) -> list[torch.Tensor]:
    """Unpack a HiSparse raw ``[B, 1, 1, C]`` Mamba/KDA page view into per-state views."""
    # Multiple KDA layers can share storage at different byte offsets. Build
    # zero-copy views from this layer's page, never just the storage pointer.
    pages = raw.squeeze(dim=(1, 2)) if raw.ndim == 4 else raw
    if pages.ndim != 2 or pages.element_size() != 1 or pages.stride(1) != 1:
        raise ValueError("HiSparse KDA requires byte-addressable pages with contiguous payloads")
    state_alignment = getattr(layer, "state_alignment", None) or getattr(
        spec, "component_alignment", getattr(spec, "state_alignment", 1)
    )
    states: list[torch.Tensor] = []
    offset = 0
    for shape, dtype in zip(spec.shapes, spec.dtypes, strict=True):
        nbytes = math.prod(shape) * dtype.itemsize
        if offset + nbytes > pages.shape[1]:
            raise ValueError("HiSparse KDA state exceeds its physical page")
        state = pages[:, offset : offset + nbytes].view(dtype)
        states.append(state.view(pages.shape[0], *shape))
        offset += round_up(nbytes, state_alignment)
    return states


def _contiguous_page_ranges(
    local_ids: Sequence[int] | npt.NDArray[np.uint64],
    remote_ids: Sequence[int] | npt.NDArray[np.uint64],
):
    """Return the lowest page IDs and page count for each run of matching full pages."""
    local = np.asarray(local_ids, dtype=np.uint64)
    remote = np.asarray(remote_ids, dtype=np.uint64)
    local_steps, remote_steps = np.diff(local.view(np.int64)), np.diff(remote.view(np.int64))
    joins = (local_steps == remote_steps) & (np.abs(local_steps) == 1)
    # Adjacent legal steps in opposite directions would revisit a page.
    turns = joins[1:] & joins[:-1] & (local_steps[1:] != local_steps[:-1])
    joins[1:] &= ~turns
    starts = np.concatenate(([0], np.flatnonzero(~joins) + 1))
    stops = np.concatenate((starts[1:], [local.size]))
    low = np.where(local[starts] <= local[stops - 1], starts, stops - 1)
    return local[low], remote[low], (stops - starts).astype(np.uint64)


class _HiSparsePullThread(MooncakePullRecvingThread):
    def _check_p_dcp_d_hisparse_constraint(
        self,
        remote_metadata: MooncakeTransferMetadataGroups,
        layer_pairs_by_pp_rank: dict[int, list[tuple[int, int]]],
    ) -> None:
        """Ensure local kernel block size == remote kernel block size == Host Source page size."""
        for remote_pp_rank, layer_pairs in layer_pairs_by_pp_rank.items():
            pp_metadata: MooncakePPTransferMetadata = remote_metadata.metadata_by_pp_rank[remote_pp_rank]
            for local_index, remote_index in layer_pairs:
                kv_cache_group = self.kv_cache_config.kv_cache_groups[self.group_indices[local_index]]
                if not kv_cache_group.host_resident:
                    continue
                local_scale: int = self.block_size_scales[local_index][0]
                if local_scale != 1:
                    raise ValueError(
                        "HiSparse DCP Pull requires local kernel block size == Host Source page size "
                        f"(local_scale must be 1, got {local_scale})"
                    )
                host_source_page_size: int = self.kv_cache_specs[self.spec_indices[local_index]].block_size
                remote_layer_block_size: int = pp_metadata.layer_block_sizes[remote_index]
                remote_scale: int = pp_metadata.block_size_scales[remote_index][0]
                # check remote_layer_block_size // remote_scale == host_source_page_size
                if remote_scale <= 0 or remote_layer_block_size != host_source_page_size * remote_scale:
                    raise ValueError(
                        "HiSparse DCP Pull requires remote kernel block size "
                        "(remote_layer_block_size / remote_scale) == Host Source page size "
                        f"(remote_layer_block_size={remote_layer_block_size}, remote_scale={remote_scale}, "
                        f"host_source_page_size={host_source_page_size})"
                    )

    @override
    def _build_remote_transfer_layout(
        self,
        remote_metadata: MooncakeTransferMetadataGroups,
    ) -> tuple[
        dict[int, dict[tuple[int, int], list[list[int]]]],
        dict[int, list[tuple[int, int]]],
    ]:
        if self.pcp_size != 1:
            raise ValueError("HiSparse Pull requires D PCP=1")
        if remote_metadata.dcp_size > 1 and self.dcp_size != 1:
            raise ValueError("HiSparse Pull from a DCP producer requires D DCP=1")

        layout = super()._build_remote_transfer_layout(remote_metadata)
        if remote_metadata.dcp_size > 1:
            _, layer_pairs_by_pp_rank = layout
            self._check_p_dcp_d_hisparse_constraint(remote_metadata, layer_pairs_by_pp_rank)
        return layout

    @override
    def _append_spec_transfer_addresses(
        self,
        spec_index: int,
        remote_pcp_rank: int,
        remote_tp_rank: int,
        remote_pcp_size: int,
        remote_tp_size: int,
        remote_dcp_size: int,
        transfer_entries_by_layer: dict[tuple[int, int], list[tuple[str, list[int], list[int]]]],
        remote_metadata: MooncakePPTransferMetadata,
        src_list: list[npt.NDArray[np.uint64]],
        dst_list: list[npt.NDArray[np.uint64]],
        length_list: list[npt.NDArray[np.uint64]],
    ) -> Callable[[], None] | None:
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
        remote_metadata: "MooncakePPTransferMetadata",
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
                    _contiguous_page_ranges(local_blocks, remote_blocks),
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
        scratch: npt.NDArray[np.uint8] = np.empty(
            max(tokens * row_bytes for tokens, row_bytes, _ in pages.values()), dtype=np.uint8
        )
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

    def _host_pull_components(
        self, spec, local_index, remote_index, bases, remote_metadata: "MooncakePPTransferMetadata"
    ):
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
        for group_id in transfer_group_ids:
            group = config.kv_cache_groups[group_id]
            if group.role == "hisparse_indexer":
                for name in group.layer_names:
                    stride = getattr(context[name], "hisparse_block_stride", 1)
                    if stride > 1:
                        caches[name] = [cache[::stride] for cache in as_kv_cache_tensors(caches[name])]
            elif _is_mamba_transfer_group(group):
                layer_specs = get_group_layer_layouts(group)
                for name in group.layer_names:
                    cache = caches[name]
                    if isinstance(cache, torch.Tensor):
                        caches[name] = _unpack_raw_mamba_cache(cache, layer_specs[name], context.get(name))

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
    receiving_thread_cls = _HiSparsePullThread

    def _create_recving_thread(self, ready_event: threading.Event) -> MooncakePullRecvingThread:
        self._set_host_handshake_layout()
        return super()._create_recving_thread(ready_event)


class _MemFabricPushWorker(_MemFabricTransport, MooncakePushConnectorWorker):
    """Send restored and newly computed P pages while AscendStore holds the layer slot."""

    def _check_p_dcp_d_hisparse_push_constraint(self, remote_pp: MooncakePPTransferMetadata) -> None:
        """Ensure P DCP kernel block size == D HiSparse Host Source page size."""
        local = getattr(self, "transfer_metadata", None)
        if local is None:
            return
        for layer_name in self._layer_indices:
            if layer_name not in remote_pp.hisparse_host_layers:
                continue
            local_index = self._layer_indices[layer_name]
            remote_index = remote_pp.layer_name_to_index[layer_name]
            remote_scale = remote_pp.block_size_scales[remote_index][0]
            if remote_scale != 1:
                raise ValueError(
                    "HiSparse DCP Push requires D Host Source scale == 1 "
                    f"(got remote_scale={remote_scale} for layer {layer_name!r})"
                )
            host_source_page_size = remote_pp.layer_block_sizes[remote_index]
            local_scale = local.block_size_scales[local_index][0]
            local_layer_block_size = local.layer_block_sizes[local_index]
            if local_scale <= 0 or local_layer_block_size != host_source_page_size * local_scale:
                raise ValueError(
                    "HiSparse DCP Push requires local kernel block size "
                    "(local_layer_block_size / local_scale) == Host Source page size "
                    f"(local_layer_block_size={local_layer_block_size}, local_scale={local_scale}, "
                    f"host_source_page_size={host_source_page_size})"
                )

    def _get_remote_metadata(self, params: dict[str, Any]) -> MooncakeTransferMetadataGroups:
        remote = super()._get_remote_metadata(params)
        if any(pp.hisparse_host_layers for pp in remote.metadata_by_pp_rank.values()):
            if remote.dcp_size != 1 or remote.pp_size != 1 or remote.pcp_size != 1:
                raise ValueError("Layerwise HiSparse Push requires D DCP=1 and a single D PP/PCP stage")
            # The base Push worker selects an owning P replica for each D cache
            # and resolves its destination by global layer name. A P pipeline
            # stage contributes only the transfer layers registered on that stage.
            remote_pp = remote.metadata_by_pp_rank[0]
            layers = set(remote_pp.layer_names)
            local_layers = set(self._layer_indices)
            if not local_layers.issubset(layers) or (self.pp_size == 1 and layers != local_layers):
                raise ValueError("P and D layerwise HiSparse transfer layers differ")
            if self.dcp_size > 1:
                self._check_p_dcp_d_hisparse_push_constraint(remote_pp)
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
    owned_indices = getattr(req, "owned_block_indices", None)
    if owned_indices is not None:
        for local_id, remote_id, global_idx in zip(
            req.local_block_ids, req.remote_block_ids, owned_indices, strict=True
        ):
            page_start = int(global_idx) * tokens
            yield (
                int(local_id),
                int(remote_id),
                max(0, req.start_token - page_start),
                min(tokens, req.end_token - page_start),
            )
        return
    page_start = req.start_token // tokens * tokens
    for local_id, remote_id in zip(req.local_block_ids, req.remote_block_ids, strict=True):
        yield (
            int(local_id),
            int(remote_id),
            max(0, req.start_token - page_start),
            min(tokens, req.end_token - page_start),
        )
        page_start += tokens


def _full_push_ranges(
    local_ids: npt.NDArray[np.uint64],
    remote_ids: npt.NDArray[np.uint64],
    source: tuple[int, int],
    destination: tuple[int, int],
    page_bytes: int,
) -> WriteAddresses:
    """Vectorize whole-page descriptors, including descending physical allocations."""
    src_base, src_stride = source
    dst_base, dst_stride = destination
    if src_stride == dst_stride == page_bytes:
        local, remote, counts = _contiguous_page_ranges(local_ids, remote_ids)
        sizes = counts * page_bytes
    else:
        local, remote = local_ids, remote_ids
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
        src = source[0] + int(req.local_block_ids[index]) * source[1]
        dst = destination[0] + int(req.remote_block_ids[index]) * destination[1]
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
    owned_indices = getattr(req, "owned_block_indices", None)
    if owned_indices is not None:
        if len(owned_indices) != count:
            raise ValueError("HiSparse Push owned_block_indices length must match block counts")
        first_global = req.start_token // tokens
        last_global = (req.end_token - 1) // tokens
        head = (req.start_token % tokens) if int(owned_indices[0]) == first_global else 0
        tail = ((req.end_token - 1) % tokens + 1) if int(owned_indices[-1]) == last_global else tokens
    else:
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
        if (
            len(transferable) < 2
            or not transferable[0].host_resident
            or transferable[1].role != "hisparse_indexer"
            or not all(_is_mamba_transfer_group(group) for group in transferable[2:])
        ):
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
