# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Adapt Mooncake transfers to HiSparse Host Source and NPU Indexer groups."""

import ctypes
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from vllm.config import ModelConfig, VllmConfig
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, MambaSpec

from vllm_ascend.core.kv_cache_compat import CircularBufferSpec, get_group_layer_layouts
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
from vllm_ascend.models.qwen4_exp.c8_formats import QSAKVCacheFormat, qsa_c8_key_scale_bytes, qsa_c8_row_width
from vllm_ascend.models.qwen4_exp.cache_config import is_qsa_hisparse_enabled
from vllm_ascend.utils import get_kv_cache_tensor_layers

WriteAddresses = tuple[list[int], list[int], list[int]]
_HostPageLayout = tuple[int, int, int, tuple[tuple[int, int], ...]]


@dataclass(frozen=True)
class _QSAC8Layer:
    kv_format: QSAKVCacheFormat
    head_dim: int
    num_kv_heads: int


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
    def __init__(self, *, qsa: bool, qsa_c8_layers: dict[int, _QSAC8Layer] | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self._qsa = qsa
        self._qsa_c8_layers = qsa_c8_layers or {}

    def _get_layer_remote_tp_rank_groups(
        self,
        local_layer_index,
        remote_layer_index,
        spec,
        remote_metadata,
        remote_pcp_size,
        remote_tp_size,
        remote_dcp_size,
    ):
        if local_layer_index in self._qsa_c8_layers:
            self._validate_qsa_c8_pull_topology(remote_pcp_size, remote_tp_size, remote_dcp_size)
            # The opaque Host descriptor is a byte row, not a native head view.
            return [[self.tp_rank]]
        return super()._get_layer_remote_tp_rank_groups(
            local_layer_index,
            remote_layer_index,
            spec,
            remote_metadata,
            remote_pcp_size,
            remote_tp_size,
            remote_dcp_size,
        )

    def _validate_qsa_c8_pull_topology(self, remote_pcp_size, remote_tp_size, remote_dcp_size):
        if self.pcp_size != 1 or remote_pcp_size != 1 or remote_tp_size != self.tp_size:
            raise ValueError("QSA HiSparse Pull requires matching P/D TP and PCP=1")
        if self.dcp_size != 1 or remote_dcp_size != 1:
            raise ValueError("QSA C8 HiSparse Pull requires P/D DCP=1")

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
        if self.pcp_size != 1 or remote_dcp_size != 1:
            raise ValueError("HiSparse Pull requires D PCP=1 and P DCP=1")
        if self._qsa and (remote_pcp_size != 1 or remote_tp_size != self.tp_size):
            raise ValueError("QSA HiSparse Pull requires matching P/D TP and P PCP=1")
        host_layers = {
            pair: entries
            for pair, entries in transfer_entries_by_layer.items()
            if self.kv_cache_config.kv_cache_groups[self.group_indices[pair[0]]].host_resident
        }
        if any(local_index in self._qsa_c8_layers for local_index, _ in host_layers):
            self._validate_qsa_c8_pull_topology(remote_pcp_size, remote_tp_size, remote_dcp_size)
            if self.tp_rank != remote_tp_rank:
                raise ValueError("QSA C8 HiSparse Pull requires the matching producer TP rank")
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

        pages_to_reorder: dict[int, _HostPageLayout] = {}
        spec = self.kv_cache_specs[spec_index]
        peer = remote_metadata.metadata_by_pcp_rank[remote_pcp_rank].metadata_by_tp_rank[remote_tp_rank]
        # The READ API takes local destinations before remote sources.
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
        c8 = self._qsa_c8_layers.get(local_index)
        if c8 is None:
            tokens = spec.block_size
            kv_heads = spec.num_kv_heads if self._qsa else 1
            row_bytes, components = self._host_pull_components(
                spec, local_index, remote_index, remote_bases, remote_metadata
            )
        else:
            tokens, row_bytes, components = self._qsa_c8_host_pull_components(
                c8, local_index, remote_index, remote_bases, remote_metadata
            )
            kv_heads = c8.num_kv_heads
            local_pages = self.kv_cache_config.hisparse_host_num_blocks * self.block_size_scales[local_index][0]
            remote_pages = remote_metadata.num_blocks * remote_metadata.block_size_scales[remote_index][0]
        local_base = self.kv_caches_base_addr[local_index][0]
        local_stride = self.block_strides[local_index][0]
        page_bytes = tokens * row_bytes
        can_coalesce = len(components) == 1 and local_stride == components[0][1] == page_bytes
        local_dsts: list[int] = []
        remote_srcs: list[int] = []
        lengths: list[int] = []
        for _, local_blocks, remote_blocks in entries:
            if c8 is not None and (
                any(not 0 <= block < local_pages for block in local_blocks)
                or any(not 0 <= block < remote_pages for block in remote_blocks)
            ):
                raise ValueError("QSA C8 HiSparse Pull block ID is outside the advertised page pool")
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
                local_dst = local_page
                for remote_base, remote_stride, token_bytes, _ in components:
                    component_bytes = tokens * token_bytes
                    local_dsts.append(local_dst)
                    remote_srcs.append(remote_base + remote_block * remote_stride)
                    lengths.append(component_bytes)
                    local_dst += component_bytes
                if len(components) > 1:
                    pages_to_reorder[local_page] = (
                        tokens,
                        row_bytes,
                        kv_heads,
                        tuple((size, offset) for _, _, size, offset in components),
                    )
        if lengths:
            local_chunks.append(as_uint64_transfer_array(local_dsts))
            remote_chunks.append(as_uint64_transfer_array(remote_srcs))
            length_chunks.append(as_uint64_transfer_array(lengths))

    @staticmethod
    def _reorder_host_pages(pages: dict[int, _HostPageLayout]) -> None:
        # Reorder once after the READ has written all components into each page.
        # A retry must refill the page before reordering it again.
        scratch = np.empty(max(tokens * row_bytes for tokens, row_bytes, _, _ in pages.values()), dtype=np.uint8)
        for local_page, (tokens, row_bytes, kv_heads, components) in pages.items():
            page_bytes = tokens * row_bytes
            page = np.frombuffer((ctypes.c_uint8 * page_bytes).from_address(local_page), dtype=np.uint8)
            payload_bytes = tokens * sum(size for size, _ in components)
            scratch[:payload_bytes] = page[:payload_bytes]
            # READ leaves head-major components. Keep per-head component order in each row.
            rows = page.reshape(tokens, kv_heads, -1)
            cursor = 0
            for size, offset in components:
                end = cursor + tokens * size
                head_start = offset // kv_heads
                head_end = head_start + size // kv_heads
                rows[..., head_start:head_end] = scratch[cursor:end].reshape(kv_heads, tokens, -1).transpose(1, 0, 2)
                cursor = end
            rows[..., payload_bytes // (tokens * kv_heads) :] = 0

    def _qsa_c8_host_pull_components(self, c8, local_index, remote_index, bases, remote_metadata):
        """Convert the producer's native QSA C8 planes to rank-local Host rows."""
        if c8.num_kv_heads != 1 or len(self.kv_caches_base_addr[local_index]) != 1:
            raise ValueError("QSA C8 HiSparse Pull requires one Host Source tensor and one KV head per TP rank")

        local_size = self.layer_block_sizes[local_index]
        local_scale = self.block_size_scales[local_index][0]
        remote_size = remote_metadata.layer_block_sizes[remote_index]
        remote_scales = remote_metadata.block_size_scales[remote_index]
        if (
            local_scale <= 0
            or local_size % local_scale
            or not remote_scales
            or remote_scales[0] <= 0
            or remote_size % remote_scales[0]
            or any(scale != remote_scales[0] for scale in remote_scales)
        ):
            raise ValueError("QSA C8 HiSparse Pull requires integral, matching component page geometry")
        tokens = local_size // local_scale
        if tokens != 128 or tokens != remote_size // remote_scales[0]:
            raise ValueError("QSA C8 HiSparse Pull requires matching 128-token physical K/V pages")

        dim = c8.head_dim
        k_scale_bytes = qsa_c8_key_scale_bytes(c8.kv_format, dim)
        row_bytes = qsa_c8_row_width(c8.kv_format, 1, dim)
        if (
            self.block_lens[local_index] != [tokens * row_bytes]
            or self.block_strides[local_index][0] < tokens * row_bytes
        ):
            raise ValueError("QSA C8 HiSparse Pull Host page does not match the packed C8 row layout")

        kv_shape = (1, tokens, dim)
        expected_shapes = [kv_shape, kv_shape]
        expected_lens = [tokens * dim, tokens * dim, tokens * k_scale_bytes]
        if c8.kv_format is QSAKVCacheFormat.INT8_C8:
            expected_shapes.append((1, tokens))  # FP32 dynamic K scales.
        else:
            expected_shapes.extend(((1, tokens, k_scale_bytes), (1, 2, dim * 2)))
            expected_lens.append(4 * dim)  # Static E8M0 V scale, already loaded on D.

        shapes = remote_metadata.block_shapes[remote_index]
        sizes = remote_metadata.block_lens[remote_index]
        strides = remote_metadata.block_strides[remote_index]
        if (
            len(bases) != len(expected_shapes)
            or len(remote_scales) != len(bases)
            or len(strides) != len(bases)
            or any(base <= 0 for base in bases)
            or [tuple(shape) for shape in shapes] != expected_shapes
            or list(sizes) != expected_lens
            or any(stride < size for stride, size in zip(strides, sizes, strict=True))
        ):
            raise ValueError("QSA C8 HiSparse Pull producer components do not match the target format")

        # A5's fourth plane is the static checkpoint V scale, not a per-token payload.
        row_component_bytes = (dim, dim, k_scale_bytes)
        row_offsets = (0, dim, 2 * dim)
        return (
            tokens,
            row_bytes,
            [
                (base, stride, size, offset)
                for base, stride, size, offset in zip(
                    bases[:3], strides[:3], row_component_bytes, row_offsets, strict=True
                )
            ],
        )

    def _host_pull_components(self, spec, local_index, remote_index, bases, remote_metadata):
        """Describe the producer components and their offsets within a D Host row."""
        if len(self.kv_caches_base_addr[local_index]) != 1 or len(bases) not in (1, 2):
            raise ValueError("HiSparse Pull requires one Host Source and one or two P components")

        page_bytes = self.block_lens[local_index][0]
        if self._qsa:
            tokens = spec.block_size
            shape = (spec.num_kv_heads, tokens, spec.head_size)
            row_bytes = spec.num_kv_heads * spec.head_size * spec.dtype.itemsize
            component_page_bytes = tokens * row_bytes
            strides = remote_metadata.block_strides[remote_index]
            if (
                len(bases) != 2
                or list(remote_metadata.block_shapes[remote_index]) != [shape, shape]
                or list(remote_metadata.block_lens[remote_index]) != [component_page_bytes] * 2
                or page_bytes != 2 * component_page_bytes
            ):
                raise ValueError("QSA HiSparse Pull requires matching K and V pages")
            return 2 * row_bytes, [
                (base, stride, row_bytes, i * row_bytes)
                for i, (base, stride) in enumerate(zip(bases, strides, strict=True))
            ]

        return _mla_components(
            spec.block_size,
            bases,
            remote_metadata,
            remote_index,
            page_bytes,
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
    _qsa = False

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
        for group_id in transfer_group_ids - host_group_ids:
            group = config.kv_cache_groups[group_id]
            if self._qsa:
                # The bound views carry recurrent components and the compressed
                # indexer's kernel block remapping. Host keeps its allocator view.
                for name in group.layer_names:
                    kv_cache = getattr(context.get(name), "kv_cache", None)
                    parts = as_kv_cache_tensors(kv_cache) if kv_cache is not None else ()
                    if not parts or any(part.numel() == 0 for part in parts):
                        raise RuntimeError(f"QSA HiSparse P/D requires bound KV views for layer {name!r}")
                    if (
                        name.endswith(".indexer.compressed_key_cache")
                        and len(parts) == 1
                        and parts[0].dtype == torch.uint8
                    ):
                        # P publishes FP8 key and FP32 scale separately. Advertise
                        # compatible zero-copy views without changing the D indexer binding.
                        from vllm_ascend.models.qwen4_exp.lightning_indexer import indexer_cache_views

                        keys, scales = indexer_cache_views(parts[0])
                        parts = (keys, scales.unsqueeze(-1))
                    caches[name] = parts
            elif group.role == "hisparse_indexer":
                for name in group.layer_names:
                    stride = getattr(context[name], "hisparse_block_stride", 1)
                    if stride > 1:
                        caches[name] = [cache[::stride] for cache in as_kv_cache_tensors(caches[name])]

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
    def __init__(self, vllm_config: VllmConfig, engine_id: str, kv_cache_config: KVCacheConfig, *, qsa: bool) -> None:
        self._qsa = qsa
        super().__init__(vllm_config, engine_id, kv_cache_config)

    def _create_recving_thread(self, ready_event: threading.Event) -> MooncakePullRecvingThread:
        self._set_host_handshake_layout()
        if not self._qsa:
            return self._build_recving_thread(_HiSparsePullThread, ready_event, qsa=False)

        metadata = self.xfer_handshake_metadata
        assert isinstance(metadata, MooncakeTransferMetadata)
        context = self.vllm_config.compilation_config.static_forward_context
        source_layers = set(metadata.hisparse_host_layers)
        c8_layers = {}
        for index, name in enumerate(metadata.layer_names):
            if name not in source_layers:
                continue
            layer = context[name]
            kv_format = getattr(layer, "qsa_kv_format", QSAKVCacheFormat.BF16)
            if kv_format is not QSAKVCacheFormat.BF16:
                c8_layers[index] = _QSAC8Layer(kv_format, layer.head_dim, layer.num_kv_heads)

        return self._build_recving_thread(_HiSparsePullThread, ready_event, qsa=True, qsa_c8_layers=c8_layers)


class _MemFabricPushWorker(_MemFabricTransport, MooncakePushConnectorWorker):
    """Send restored and newly computed P pages while AscendStore holds the layer slot."""

    def _get_remote_metadata(self, params: dict[str, Any]) -> MooncakeTransferMetadataGroups:
        remote = super()._get_remote_metadata(params)
        if any(pp.hisparse_host_layers for pp in remote.metadata_by_pp_rank.values()):
            if self.dcp_size != 1 or remote.dcp_size != 1 or remote.pp_size != 1 or remote.pcp_size != 1:
                raise ValueError("Layerwise HiSparse Push requires DCP=1 and a single D PP/PCP stage")
            # The base Push worker selects an owning P replica for each D cache
            # and resolves its destination by global layer name. A P pipeline
            # stage contributes only the transfer layers registered on that stage.
            layers = set(remote.metadata_by_pp_rank[0].layer_names)
            local_layers = set(self._layer_indices)
            if not local_layers.issubset(layers) or (self.pp_size == 1 and layers != local_layers):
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


def validate_hisparse_pd_config(transfer, kv_cache_config: KVCacheConfig, *, qsa: bool = False) -> None:
    """Validate the producer or consumer cache layout before creating its worker."""
    if not transfer.is_kv_consumer:
        if kv_cache_config.hisparse_host_num_blocks is not None:
            raise ValueError("Mooncake memfabric producer must use ordinary Prefill KV")
        return

    if kv_cache_config.hisparse_host_num_blocks is None:
        raise ValueError("Mooncake memfabric consumer requires HiSparse Host Source")
    transferable = [group for group in kv_cache_config.kv_cache_groups if group.enable_kv_transfer]
    if (
        len(transferable) < 2
        or not transferable[0].host_resident
        or transferable[1].role != "hisparse_indexer"
        or (not qsa and len(transferable) != 2)
    ):
        raise ValueError("Mooncake memfabric requires Host Source and NPU Indexer transfer groups")
    if not qsa:
        return

    if kv_cache_config.hisparse_shared_host_pool:
        raise ValueError("QSA HiSparse Pull requires a rank-local Host Source")
    state_specs = [spec for group in transferable[2:] for spec in get_group_layer_layouts(group).values()]
    has_ring = any(isinstance(spec, CircularBufferSpec) for spec in state_specs)
    has_gdn = any(isinstance(spec, MambaSpec) and len(spec.shapes) == 2 for spec in state_specs)
    if not (has_ring and has_gdn):
        raise ValueError("QSA HiSparse Pull requires raw-key ring and GDN state transfer")


class _HiSparseMooncakePullConnector(MooncakePullConnector):
    """Use the HiSparse Worker for MemFabric Pull."""

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig) -> str | None:
        if is_qsa_hisparse_enabled(vllm_config):
            # Decode receives both components into token-major Host rows.
            return None
        return super().get_required_kvcache_layout(vllm_config)

    def _create_worker(self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig) -> _HiSparsePDWorker:
        qsa = is_qsa_hisparse_enabled(vllm_config)
        validate_hisparse_pd_config(self.kv_transfer_config, kv_cache_config, qsa=qsa)
        return _HiSparsePDWorker(vllm_config, str(self.engine_id), kv_cache_config, qsa=qsa)
