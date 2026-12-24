# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Adapt Mooncake transfers to HiSparse Host Source and NPU Indexer groups."""

import ctypes
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from functools import partial
from typing import Any, NamedTuple, TypeGuard, cast

import numpy as np
import numpy.typing as npt
import torch
from typing_extensions import override
from vllm.config import ModelConfig, VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.hisparse.binding import _largest_exact_kernel_block_size
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheSpec, MambaSpec, MLAAttentionSpec

from vllm_ascend.core.kv_cache_compat import CircularBufferSpec, FullAttentionSpec, get_group_layer_layouts
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakePullConnector, MooncakePushConnector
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
from vllm_ascend.models.qwen4_exp.c8_formats import (
    INT8_C8_SCALE_BYTES,
    QSAKVCacheFormat,
    qsa_c8_key_scale_bytes,
    qsa_c8_row_width,
)
from vllm_ascend.models.qwen4_exp.cache_config import is_qsa_hisparse_enabled
from vllm_ascend.utils import get_kv_cache_tensor_layers


class _BlockRegion(NamedTuple):
    base_addr: int
    block_stride_bytes: int

    def block_addr(self, block_id: int | np.uint64) -> int:
        return self.base_addr + int(block_id) * self.block_stride_bytes

    def block_addrs(self, block_ids: npt.NDArray[np.uint64]) -> npt.NDArray[np.uint64]:
        return np.uint64(self.base_addr) + block_ids * np.uint64(self.block_stride_bytes)


class _MLAComponent(NamedTuple):
    region: _BlockRegion  # P-side component base address and block stride.
    bytes_per_token: int  # Component size per token on both P and D.
    host_row_offset_bytes: int  # Byte offset within a D-side Host Source row.


class _MLAComponentLayout(Enum):
    # Each token's NoPE and RoPE are adjacent.
    # (base addr)      [NoPE0, RoPE0, NoPE1, RoPE1, NoPE2, RoPE2, ...]
    TOKEN_FUSED = auto()

    # (NoPE base addr) [NoPE0, NoPE1, NoPE2, ...]
    # (RoPE base addr) [RoPE0, RoPE1, RoPE2, ...]
    COMPONENT_MAJOR = auto()


def _mla_component_layout(components: Sequence[_MLAComponent]) -> _MLAComponentLayout:
    match len(components):
        case 1:
            return _MLAComponentLayout.TOKEN_FUSED
        case 2:
            return _MLAComponentLayout.COMPONENT_MAJOR
        case _:
            raise ValueError("HiSparse MLA requires one or two components")


@dataclass(slots=True)
class _WriteAddresses:
    """Accumulate the source address, destination address and byte count of each Push write."""

    src_addrs: list[int] = field(default_factory=list, init=False)
    dst_addrs: list[int] = field(default_factory=list, init=False)
    lengths: list[int] = field(default_factory=list, init=False)

    def _append_or_merge_into_last(self, src_addr: int, dst_addr: int, length: int, min_merge_index: int) -> None:
        if len(self.lengths) > min_merge_index:  # Only merge writes within the same request and region.
            previous_src = self.src_addrs[-1]
            previous_dst = self.dst_addrs[-1]
            previous_length = self.lengths[-1]
            # previous + current
            if previous_src + previous_length == src_addr and previous_dst + previous_length == dst_addr:
                self.lengths[-1] += length
                return
            # current + previous
            if src_addr + length == previous_src and dst_addr + length == previous_dst:
                self.src_addrs[-1], self.dst_addrs[-1] = src_addr, dst_addr
                self.lengths[-1] += length
                return

        self.src_addrs.append(src_addr)
        self.dst_addrs.append(dst_addr)
        self.lengths.append(length)

    def append_page_writes(
        self,
        req: LayerTransferRequest,
        kernel_block_size: int,
        source: _BlockRegion,
        destination: _BlockRegion,
        component_bytes_per_token: Sequence[int],
    ) -> None:
        """Append page writes for token-fused MLA or the Indexer.

        For token-fused MLA, ``component_bytes_per_token`` is ``(row_bytes,)``.

        Indexer's possible ``component_bytes_per_token``:
        - ``(key_bytes_per_token,)`` for Key only.
        - ``(scale_bytes_per_token,)`` for Scale only.
        - ``(key_bytes_per_token, scale_bytes_per_token)`` for packed Key/Scale.
        """
        min_merge_index = len(self.lengths)

        def append_page(index: int, start_row: int, stop_row: int) -> None:
            src_block_addr: int = source.block_addr(int(req.local_block_ids[index]))
            dst_block_addr: int = destination.block_addr(int(req.remote_block_ids[index]))
            if start_row == 0 and stop_row == kernel_block_size:
                page_bytes = kernel_block_size * sum(component_bytes_per_token)
                self._append_or_merge_into_last(src_block_addr, dst_block_addr, page_bytes, min_merge_index)
                return

            component_offset_bytes = 0
            for bytes_per_token in component_bytes_per_token:
                offset_bytes = component_offset_bytes + start_row * bytes_per_token
                self._append_or_merge_into_last(
                    src_block_addr + offset_bytes,
                    dst_block_addr + offset_bytes,
                    (stop_row - start_row) * bytes_per_token,
                    min_merge_index,
                )
                component_offset_bytes += kernel_block_size * bytes_per_token

        def append_vectorized_pages(first_page_index: int, page_stop_index: int) -> None:
            """Vectorize multiple full pages and coalesce contiguous pages."""
            local_block_ids, remote_block_ids = req.local_block_ids, req.remote_block_ids
            if first_page_index or page_stop_index < len(local_block_ids):
                local_block_ids = local_block_ids[first_page_index:page_stop_index]
                remote_block_ids = remote_block_ids[first_page_index:page_stop_index]
            page_bytes = kernel_block_size * sum(component_bytes_per_token)
            if source.block_stride_bytes == destination.block_stride_bytes == page_bytes:
                local_start_block_ids, remote_start_block_ids, counts = _contiguous_page_ranges(
                    local_block_ids, remote_block_ids
                )
                sizes = counts * page_bytes
            else:
                local_start_block_ids, remote_start_block_ids = local_block_ids, remote_block_ids
                sizes = np.full(len(local_block_ids), page_bytes, dtype=np.int64)

            src_block_addrs: npt.NDArray[np.uint64] = source.block_addrs(local_start_block_ids)
            dst_block_addrs: npt.NDArray[np.uint64] = destination.block_addrs(remote_start_block_ids)
            # Only the first range can merge with the preceding write.
            self._append_or_merge_into_last(
                int(src_block_addrs[0]), int(dst_block_addrs[0]), int(sizes[0]), min_merge_index
            )
            if len(sizes) > 1:
                self.src_addrs.extend(src_block_addrs[1:].tolist())
                self.dst_addrs.extend(dst_block_addrs[1:].tolist())
                self.lengths.extend(sizes[1:].tolist())

        _append_push_pages(req, kernel_block_size, append_page, append_vectorized_pages)

    def append_component_major_mla_page_writes(
        self,
        req: LayerTransferRequest,
        kernel_block_size: int,
        components: Sequence[_MLAComponent],
        row_bytes: int,
        host_region: _BlockRegion,
    ) -> None:
        """Write component-major NoPE and RoPE into token-fused Host Source rows."""
        src_addrs, dst_addrs, lengths = self.src_addrs, self.dst_addrs, self.lengths

        def append_page(index: int, start_row: int, stop_row: int) -> None:
            local_block_id = int(req.local_block_ids[index])
            host_page_addr: int = host_region.block_addr(int(req.remote_block_ids[index]))
            for component in components:
                src_block_addr = component.region.block_addr(local_block_id)
                dst_component_addr = host_page_addr + component.host_row_offset_bytes
                # Hoist attribute lookup out of the hot loop.
                component_bytes_per_token = component.bytes_per_token
                for row in range(start_row, stop_row):
                    src_addrs.append(src_block_addr + row * component_bytes_per_token)
                    dst_addrs.append(dst_component_addr + row * row_bytes)
                    lengths.append(component_bytes_per_token)

        def append_full_pages(first_page_index: int, page_stop_index: int) -> None:
            for index in range(first_page_index, page_stop_index):
                append_page(index, 0, kernel_block_size)

        _append_push_pages(req, kernel_block_size, append_page, append_full_pages)


def _append_push_pages(
    req: LayerTransferRequest,
    kernel_block_size: int,
    append_page: Callable[[int, int, int], None],
    append_full_pages: Callable[[int, int], None],
) -> None:
    """Write the first, full-middle, and last pages.

    Example: ``kernel_block_size=4``, ``[1, 15)``
    - the first partial page: ``[1, 4)``
    - full-middle-pages: ``[4, 12)``
    - the last partial page ``[12, 15)``
    """
    page_count = len(req.local_block_ids)
    if page_count != len(req.remote_block_ids):
        raise ValueError("HiSparse Push requires matching local and remote block counts")
    if not page_count:
        return

    first_page_start_row = req.start_token % kernel_block_size
    last_page_stop_row = (req.end_token - 1) % kernel_block_size + 1
    if page_count == 1:
        append_page(0, first_page_start_row, last_page_stop_row)
        return

    first_full_page_index = 0
    # 1. Append the partial first page.
    if first_page_start_row:
        append_page(0, first_page_start_row, kernel_block_size)
        first_full_page_index = 1

    has_partial_last_page = last_page_stop_row < kernel_block_size
    # 2. Append the full pages.
    full_page_stop_index = page_count - 1 if has_partial_last_page else page_count
    full_page_count = full_page_stop_index - first_full_page_index
    if full_page_count == 1:
        append_page(first_full_page_index, 0, kernel_block_size)
    elif full_page_count > 1:
        append_full_pages(first_full_page_index, full_page_stop_index)

    # 3. Append the partial last page.
    if has_partial_last_page:
        append_page(page_count - 1, 0, last_page_stop_row)


def _is_compressed_indexer(spec: KVCacheSpec) -> TypeGuard[MLAAttentionSpec]:
    return (
        isinstance(spec, MLAAttentionSpec)
        and not isinstance(spec, AscendSFAIndexerCacheSpec)
        and spec.tokens_per_state > 1
    )


def _packed_indexer_addresses(
    page_ids: Sequence[int] | npt.NDArray[np.uint64],
    base: int,
    layout: MooncakePPTransferMetadata | MooncakePullRecvingThread,
    layer: int,
    page_bytes: int,
    plane: int = 0,
    component: tuple[int, int] | None = None,
) -> npt.NDArray[np.uint64]:
    """Mooncake expands D block IDs into P pages. Only pages in the same block are contiguous."""
    stride = layout.block_strides[layer][plane]
    block_bytes = layout.block_lens[layer][plane]
    if page_bytes <= 0:
        raise ValueError("QSA Indexer pages cannot be empty")
    pages, remainder = divmod(block_bytes, page_bytes)
    if remainder or not pages or layout.block_size_scales[layer][plane] % pages or stride < block_bytes:
        raise ValueError("QSA Indexer blocks must contain whole Prefill pages")
    blocks, offsets = np.divmod(as_uint64_transfer_array(page_ids), np.uint64(pages))
    # A packed plane contains all pages of one component before the next.
    offset, width = component or (0, page_bytes)
    return _BlockRegion(base, stride).block_addrs(blocks) + offset * pages + offsets * width


class _HostPageLayout(NamedTuple):
    page_bytes: int
    tokens: int
    kv_heads: int
    component_widths: tuple[int, ...]  # Bytes per token per head, excluding trailing padding.


def _contiguous_page_ranges(
    local_ids: Sequence[int] | npt.NDArray[np.uint64],
    remote_ids: Sequence[int] | npt.NDArray[np.uint64],
):
    """Return the lowest page IDs and page count for each run of matching full pages.

    Examples:
    - ``local_ids=[1, 2, 3]``, ``remote_ids=[10, 11, 12]`` -> ``([1], [10], [3])``
    - ``local_ids=[5, 4, 3]``, ``remote_ids=[12, 11, 10]`` -> ``([3], [10], [3])``
    """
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
    _qsa_c8_formats: dict[int, QSAKVCacheFormat] | None = None

    def _check_host_page_sizes(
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
                block_size = self.kv_cache_specs[self.spec_indices[local_index]].block_size
                c8 = self._qsa_c8_formats is not None and local_index in self._qsa_c8_formats
                if c8 and (local_scale <= 0 or block_size % local_scale):
                    raise ValueError("QSA C8 HiSparse Pull requires whole Host pages per local block")
                if not c8 and local_scale != 1:
                    raise ValueError(
                        "HiSparse Pull requires local kernel block size == Host Source page size "
                        f"(local_scale must be 1, got {local_scale})"
                    )
                host_source_page_size = block_size // local_scale
                remote_layer_block_size: int = pp_metadata.layer_block_sizes[remote_index]
                # K and V share one page ID, so each component must span the same tokens.
                scales = pp_metadata.block_size_scales[remote_index]
                if not scales or any(
                    scale <= 0 or remote_layer_block_size != host_source_page_size * scale for scale in scales
                ):
                    raise ValueError(
                        "HiSparse Pull requires remote kernel block size "
                        "(remote_layer_block_size / remote_scale) == Host Source page size "
                        f"(remote_layer_block_size={remote_layer_block_size}, remote_scales={scales}, "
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
            self._check_host_page_sizes(remote_metadata, layer_pairs_by_pp_rank)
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
        spec = self.kv_cache_specs[spec_index]
        peer = remote_metadata.metadata_by_pcp_rank[remote_pcp_rank].metadata_by_tp_rank[remote_tp_rank]
        host_layers = {}
        ordinary = {}
        for pair, entries in transfer_entries_by_layer.items():
            local_index, remote_index = pair
            group = self.kv_cache_config.kv_cache_groups[self.group_indices[local_index]]
            if group.host_resident:
                if self._qsa_c8_formats and local_index in self._qsa_c8_formats and remote_tp_rank != self.tp_rank:
                    raise ValueError("QSA C8 HiSparse Pull requires the matching producer TP rank")
                host_layers[pair] = entries
            elif _is_compressed_indexer(spec) and self.block_size_scales[local_index][0] > 1:
                local_bases = self.kv_caches_base_addr[local_index]
                remote_bases = peer.kv_caches_base_addr[remote_index]
                for plane, (base, source) in enumerate(zip(local_bases, remote_bases, strict=True)):
                    size = remote_metadata.block_lens[remote_index][plane]
                    region = _BlockRegion(source, remote_metadata.block_strides[remote_index][plane])
                    parts = [(0, size)]
                    if spec.dtype == torch.int8 and self.block_lens[local_index][plane] > size:
                        # A3 stores all codes before the FP16 scales of the whole packet.
                        # A5 already advertises independent code and scale planes.
                        states, remainder = divmod(size, spec.head_size)
                        if remainder or not states or spec.head_size <= INT8_C8_SCALE_BYTES:
                            raise ValueError("Invalid QSA INT8 Indexer page")
                        key_bytes = states * (spec.head_size - INT8_C8_SCALE_BYTES)
                        parts = [(0, key_bytes), (key_bytes, states * torch.float16.itemsize)]
                    # Mooncake READ takes local destinations before remote sources.
                    for _, local_ids, remote_ids in entries:
                        src = region.block_addrs(as_uint64_transfer_array(remote_ids))
                        for offset, length in parts:
                            dst = _packed_indexer_addresses(
                                local_ids, base, self, local_index, size, plane, (offset, length)
                            )
                            src_list.append(dst)
                            dst_list.append(src + offset)
                            length_list.append(np.full(len(local_ids), length, dtype=np.uint64))
            else:
                ordinary[pair] = entries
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
        kv_format = self._qsa_c8_formats.get(local_index) if self._qsa_c8_formats else None
        tokens = spec.block_size
        if kv_format is not None:
            local_scale = self.block_size_scales[local_index][0]
            tokens //= local_scale
            row_bytes, components = self._qsa_c8_host_pull_components(
                kv_format, spec, tokens, local_index, remote_index, remote_bases, remote_metadata
            )
            component_layout = _MLAComponentLayout.COMPONENT_MAJOR
            host_blocks = self.kv_cache_config.hisparse_host_num_blocks
            assert host_blocks is not None
            local_pages = host_blocks * local_scale
            remote_pages = remote_metadata.num_blocks * remote_metadata.block_size_scales[remote_index][0]
        else:
            row_bytes, components = self._host_pull_components(
                spec, local_index, remote_index, remote_bases, remote_metadata
            )
            component_layout = _mla_component_layout(components)
        local_base = self.kv_caches_base_addr[local_index][0]
        local_stride = self.block_strides[local_index][0]
        page_bytes = tokens * row_bytes
        can_coalesce = (
            component_layout is _MLAComponentLayout.TOKEN_FUSED
            and local_stride == components[0].region.block_stride_bytes == page_bytes
        )
        if can_coalesce:
            remote_region = components[0].region
            for _, local_blocks, remote_blocks in entries:
                if len(local_blocks) != len(remote_blocks):
                    raise ValueError("HiSparse Pull requires matching local and remote block counts")
                if not local_blocks:
                    continue
                self._append_block_transfer_addresses(
                    _contiguous_page_ranges(local_blocks, remote_blocks),
                    local_base,
                    remote_region.base_addr,
                    local_stride,
                    remote_region.block_stride_bytes,
                    page_bytes,
                    local_chunks,
                    remote_chunks,
                    length_chunks,
                )
            return

        local_dsts: list[int] = []
        remote_srcs: list[int] = []
        lengths: list[int] = []
        match component_layout:
            case _MLAComponentLayout.TOKEN_FUSED:
                remote_region = components[0].region
                for _, local_blocks, remote_blocks in entries:
                    for local_block, remote_block in zip(local_blocks, remote_blocks, strict=True):
                        local_dsts.append(local_base + local_block * local_stride)
                        remote_srcs.append(remote_region.block_addr(remote_block))
                        lengths.append(page_bytes)
            case _MLAComponentLayout.COMPONENT_MAJOR:
                heads = spec.num_kv_heads
                reorder_params = _HostPageLayout(
                    page_bytes, tokens, heads, tuple(c.bytes_per_token // heads for c in components)
                )
                source_by_block: dict[int, int] = {}
                for request_id, local_blocks, remote_blocks in entries:
                    if len(local_blocks) != len(remote_blocks):
                        raise ValueError(
                            f"HiSparse block count mismatch for {request_id!r}, {self.layer_names[local_index]!r}: "
                            f"local={len(local_blocks)}, remote={len(remote_blocks)}"
                        )
                    for local_block, remote_block in zip(local_blocks, remote_blocks, strict=True):
                        if kv_format is not None and not (
                            0 <= local_block < local_pages and 0 <= remote_block < remote_pages
                        ):
                            raise ValueError("QSA C8 HiSparse Pull block ID is outside the advertised page pool")
                        if local_block in source_by_block:
                            if source_by_block[local_block] != remote_block:
                                raise ValueError(f"HiSparse Host block {local_block} has conflicting sources")
                            continue
                        source_by_block[local_block] = remote_block
                        local_page = local_base + local_block * local_stride
                        offset = 0
                        for component in components:
                            component_bytes = tokens * component.bytes_per_token
                            local_dsts.append(local_page + offset)
                            remote_srcs.append(component.region.block_addr(remote_block))
                            lengths.append(component_bytes)
                            offset += component_bytes
                        pages_to_reorder[local_page] = reorder_params
        if lengths:
            local_chunks.append(as_uint64_transfer_array(local_dsts))
            remote_chunks.append(as_uint64_transfer_array(remote_srcs))
            length_chunks.append(as_uint64_transfer_array(lengths))

    @staticmethod
    def _reorder_host_pages(pages: dict[int, _HostPageLayout]) -> None:
        if not pages:
            return
        # Run exactly once, after the READ has filled every component of the page.
        scratch: npt.NDArray[np.uint8] = np.empty(max(layout.page_bytes for layout in pages.values()), dtype=np.uint8)
        for local_page, layout in pages.items():
            page = np.frombuffer((ctypes.c_uint8 * layout.page_bytes).from_address(local_page), dtype=np.uint8)
            rows = page.reshape(layout.tokens, layout.kv_heads, -1)
            count = layout.tokens * layout.kv_heads
            payload_bytes = count * sum(layout.component_widths)
            scratch[:payload_bytes] = page[:payload_bytes]
            # P stores one head-major plane per component. D consumes token-major
            # rows with adjacent per-head components, including dynamic K scales.
            start = 0
            for width in layout.component_widths:
                end = start + width
                plane = scratch[start * count : end * count].reshape(layout.kv_heads, layout.tokens, width)
                rows[..., start:end] = plane.swapaxes(0, 1)
                start = end
            rows[..., start:] = 0

    def _qsa_c8_host_pull_components(
        self,
        kv_format: QSAKVCacheFormat,
        spec: AttentionSpec,
        tokens: int,
        local_index: int,
        remote_index: int,
        bases: Sequence[int],
        remote_metadata: MooncakePPTransferMetadata,
    ) -> tuple[int, list[_MLAComponent]]:
        """Convert the producer's native QSA C8 planes to rank-local Host rows."""
        if spec.num_kv_heads != 1 or len(self.kv_caches_base_addr[local_index]) != 1:
            raise ValueError("QSA C8 HiSparse Pull requires one Host Source tensor and one KV head per TP rank")

        remote_scales = remote_metadata.block_size_scales[remote_index]
        if tokens != 128:
            raise ValueError("QSA C8 HiSparse Pull requires 128-token physical K/V pages")
        dim = spec.head_size
        k_scale_bytes = qsa_c8_key_scale_bytes(kv_format, dim)
        row_bytes = qsa_c8_row_width(kv_format, 1, dim)
        if (
            self.block_lens[local_index] != [tokens * row_bytes]
            or self.block_strides[local_index][0] < tokens * row_bytes
        ):
            raise ValueError("QSA C8 HiSparse Pull Host page does not match the packed C8 row layout")

        kv_shape = (1, tokens, dim)
        expected_shapes: list[tuple[int, ...]] = [kv_shape, kv_shape]
        expected_lens = [tokens * dim, tokens * dim, tokens * k_scale_bytes]
        if kv_format is QSAKVCacheFormat.INT8_C8:
            # Current P advertises FP32 K scales as HND with a singleton last axis.
            # Older producers omitted the final axis and have the same byte layout.
            expected_shapes.append((1, tokens, 1))
        else:
            expected_shapes.extend(((1, tokens, k_scale_bytes), (1, 2, dim * 2)))
            expected_lens.append(4 * dim)  # Static E8M0 V scale, already loaded on D.

        shapes = [tuple(shape) for shape in remote_metadata.block_shapes[remote_index]]
        if kv_format is QSAKVCacheFormat.INT8_C8 and shapes[2:] == [(1, tokens)]:
            shapes[2] = (1, tokens, 1)
        sizes = remote_metadata.block_lens[remote_index]
        strides = remote_metadata.block_strides[remote_index]
        if (
            len(bases) != len(expected_shapes)
            or len(remote_scales) != len(bases)
            or len(strides) != len(bases)
            or any(base <= 0 for base in bases)
            or shapes != expected_shapes
            or list(sizes) != expected_lens
            or any(stride < size for stride, size in zip(strides, sizes, strict=True))
        ):
            raise ValueError("QSA C8 HiSparse Pull producer components do not match the target format")

        # A5's fourth plane is the static checkpoint V scale, not a per-token payload.
        row_component_bytes = (dim, dim, k_scale_bytes)
        row_offsets = (0, dim, 2 * dim)
        return (
            row_bytes,
            [
                _MLAComponent(_BlockRegion(base, stride), size, offset)
                for base, stride, size, offset in zip(
                    bases[:3], strides[:3], row_component_bytes, row_offsets, strict=True
                )
            ],
        )

    def _host_pull_components(
        self, spec, local_index, remote_index, bases, remote_metadata: "MooncakePPTransferMetadata"
    ) -> tuple[int, list[_MLAComponent]]:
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


class _QSAHiSparsePullThread(_HiSparsePullThread):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        context = self.vllm_config.compilation_config.static_forward_context
        self._qsa_c8_formats = {}
        host_layers = set(self.local_metadata.hisparse_host_layers)
        for index, name in enumerate(self.layer_names):
            if name in host_layers:
                kv_format = getattr(context.get(name), "qsa_kv_format", QSAKVCacheFormat.BF16)
                if kv_format is not QSAKVCacheFormat.BF16:
                    self._qsa_c8_formats[index] = kv_format

    @override
    def _submit_transfer_group(self, remote_engine_id, remote_metadata, requests, selection_index_offset=0):
        # Check all PP stages before Mooncake truncates the two page lists
        # to their common length. One Indexer block can span several READ pages.
        try:
            layouts = set()
            for rank, pairs in self.remote_layer_index_pairs[remote_engine_id].items():
                peer = remote_metadata.metadata_by_pp_rank[rank]
                for local, remote in pairs:
                    group_id = self.group_indices[local]
                    group = self.kv_cache_config.kv_cache_groups[group_id]
                    if group.host_resident or group.role == "hisparse_indexer":
                        local_scale = self.block_size_scales[local][0]
                        page_size = self.layer_block_sizes[local] // local_scale
                        remote_scale = peer.block_size_scales[remote][0]
                        layouts.add((group_id, peer.group_indices[remote], page_size, local_scale, remote_scale))
            for local, remote, page_size, local_scale, remote_scale in layouts:
                for request_id, req in requests.items():
                    required = cdiv(min(req.local_num_prompt_tokens, req.remote_num_prompt_tokens), page_size)
                    cached = req.num_computed_tokens // page_size
                    local_end = cached + len(req.local_block_ids[local]) * local_scale
                    remote_end = len(req.remote_block_ids[remote]) * remote_scale
                    if min(local_end, remote_end) < required:
                        raise ValueError(f"HiSparse block tables do not cover request {request_id!r}, group {local}")
        except Exception as exc:
            return {}, exc
        return super()._submit_transfer_group(remote_engine_id, remote_metadata, requests, selection_index_offset)

    @override
    def _build_remote_transfer_layout(self, remote_metadata: MooncakeTransferMetadataGroups):
        if remote_metadata.pcp_size != 1 or remote_metadata.dcp_size != 1:
            raise ValueError("QSA HiSparse Pull requires P PCP=1 and DCP=1")
        if self._qsa_c8_formats and (self.dcp_size != 1 or remote_metadata.tp_size != self.tp_size):
            raise ValueError("QSA C8 HiSparse Pull requires matching P/D TP and D DCP=1")
        small, large = sorted((self.tp_size, remote_metadata.tp_size))
        if small <= 0 or large % small:
            raise ValueError("QSA HiSparse Pull requires an integer P/D TP ratio")
        if small != large and self.num_key_value_heads and small % self.num_key_value_heads:
            raise ValueError("QSA HiSparse Pull requires one KV head per rank for unequal TP")
        layout = super()._build_remote_transfer_layout(remote_metadata)
        _, layer_pairs_by_pp_rank = layout
        self._check_host_page_sizes(remote_metadata, layer_pairs_by_pp_rank)
        return layout

    @override
    def _host_pull_components(
        self,
        spec: AttentionSpec,
        local_index: int,
        remote_index: int,
        bases: Sequence[int],
        remote_metadata: MooncakePPTransferMetadata,
    ) -> tuple[int, list[_MLAComponent]]:
        """Read separate head-major K and V pages into one token-major Host page."""
        page_bytes = self.block_lens[local_index][0]
        host_stride = self.block_strides[local_index][0]
        name = self.layer_names[local_index]
        shape = (spec.num_kv_heads, spec.block_size, spec.head_size)
        head_bytes = spec.head_size * spec.dtype.itemsize
        row_bytes = spec.num_kv_heads * head_bytes
        component_bytes = spec.block_size * row_bytes
        shapes = remote_metadata.block_shapes[remote_index]
        sizes = remote_metadata.block_lens[remote_index]
        strides = remote_metadata.block_strides[remote_index]
        if (
            len(bases) != 2
            or list(shapes) != [shape, shape]
            or list(sizes) != [component_bytes] * 2
            or page_bytes != 2 * component_bytes
        ):
            raise ValueError(
                f"QSA page mismatch for {name!r}: expected K and V each "
                f"shape={shape}, bytes={component_bytes}, Host bytes={2 * component_bytes}. "
                f"Got {len(bases)} components, shapes={shapes}, bytes={sizes}, Host bytes={page_bytes}"
            )
        if host_stride < page_bytes or any(stride < component_bytes for stride in strides):
            raise ValueError(
                f"QSA page stride too small for {name!r}: Host stride={host_stride}, bytes={page_bytes}, "
                f"K/V strides={strides}, bytes per component={component_bytes}"
            )
        return super()._host_pull_components(spec, local_index, remote_index, bases, remote_metadata)


def _mla_components(
    kernel_block_size: int,
    bases: Sequence[int],
    source: MooncakeTransferMetadata | MooncakePPTransferMetadata,
    index: int,
    page_bytes: int,
    spec: AttentionSpec,
    model_config: ModelConfig | None,
) -> tuple[int, list[_MLAComponent]]:
    sizes = source.block_lens[index]
    strides = source.block_strides[index]
    if len(bases) == 1 and len(source.block_shapes[index][0]) == 1:
        # Component-major MLA is advertised as one flat slot.
        if model_config is None:
            raise ValueError("HiSparse requires a model configuration to unpack a flat MLA slot")
        hf = model_config.hf_text_config
        latent_bytes = kernel_block_size * hf.kv_lora_rank * spec.dtype.itemsize
        rope_bytes = kernel_block_size * hf.qk_rope_head_dim * spec.dtype.itemsize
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
    if any(size % kernel_block_size for size in sizes):
        raise ValueError(
            f"HiSparse MLA component sizes {sizes} must each be divisible by {kernel_block_size} tokens per page"
        )

    row_offset = 0
    components = []
    for base, stride, size in zip(bases, strides, sizes, strict=True):
        token_bytes = size // kernel_block_size
        components.append(_MLAComponent(_BlockRegion(base, stride), token_bytes, row_offset))
        row_offset += token_bytes
    return row_offset, components


class _HiSparseDestinationCaches(MooncakeBaseConnectorWorker):
    _qsa: bool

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
        device_groups = (config.kv_cache_groups[i] for i in transfer_group_ids - host_group_ids)
        if self._qsa:
            self._bind_qsa_destination_caches(caches, source_parts, device_groups, context)
        else:
            self._bind_indexer_caches(caches, device_groups, context)
        self._host_pool_regions = {
            cache.untyped_storage().data_ptr(): cache.untyped_storage().nbytes() for cache in source_parts
        }

    @override
    def _get_shared_page_metadata(
        self, caches: tuple[torch.Tensor, ...]
    ) -> tuple[int, int, int, tuple[int, ...], int] | None:
        # QSA FP8 P has separate code and scale banks. D must advertise both
        # components even though the bound QLI packet owns a single storage.
        if (
            self._qsa
            and len(caches) == 2
            and caches[0].dtype == torch.float8_e4m3fn
            and caches[1].dtype == torch.float32
        ):
            return None
        return super()._get_shared_page_metadata(caches)

    @staticmethod
    def _bind_indexer_caches(caches, device_groups, context) -> None:
        for group in device_groups:
            if group.role != "hisparse_indexer":
                continue
            for name in group.layer_names:
                stride = getattr(context[name], "hisparse_block_stride", 1)
                if stride > 1:
                    caches[name] = [cache[::stride] for cache in as_kv_cache_tensors(caches[name])]

    @staticmethod
    def _bind_qsa_destination_caches(caches, source_parts, device_groups, context) -> None:
        # Host keeps the allocator view [block, head, token, K | V], but
        # P/D transfer and the resolver require contiguous token-major bytes per page.
        if any(not page[0].transpose(0, 1).is_contiguous() for page in source_parts):
            raise ValueError("QSA HiSparse P/D requires contiguous token-major Host pages")

        for group in device_groups:
            for name in group.layer_names:
                # Validate the Indexer binding too, but keep its manager view for the original block stride.
                kv_cache = getattr(context.get(name), "kv_cache", None)
                parts = as_kv_cache_tensors(kv_cache) if kv_cache is not None else ()
                if not parts or any(part.numel() == 0 for part in parts):
                    raise RuntimeError(f"QSA HiSparse P/D requires bound KV views for layer {name!r}")
                if group.role != "hisparse_indexer":
                    caches[name] = parts
                elif len(parts) == 1 and parts[0].dtype == torch.uint8:
                    # Expose the two wire planes without mutating the QLI binding.
                    from vllm_ascend.models.qwen4_exp.lightning_indexer import indexer_cache_views

                    keys, scales = indexer_cache_views(parts[0])
                    caches[name] = (keys, scales.unsqueeze(-1))

    def _set_host_handshake_layout(self) -> None:
        metadata = self.xfer_handshake_metadata
        assert isinstance(metadata, MooncakeTransferMetadata)
        config = self.kv_cache_config
        host_groups = set(config.host_group_ids)
        host_blocks = config.hisparse_host_num_blocks
        assert host_blocks is not None
        scales = list(metadata.block_size_scales)
        indexer_page_size = None
        for index, (group_id, name) in enumerate(zip(metadata.group_indices, metadata.layer_names, strict=True)):
            if self._qsa and config.kv_cache_groups[group_id].role == "hisparse_indexer":
                if indexer_page_size is None:
                    # Repeat Core's page selection before packing. One Indexer page
                    # can span several Host pages, even with the same P/D block size.
                    specs = get_group_layer_layouts(config.kv_cache_groups[group_id])
                    context = self.vllm_config.compilation_config.static_forward_context
                    indexer_page_size = _largest_exact_kernel_block_size(
                        config.kv_cache_groups[config.host_group_ids[0]].block_size,
                        [context[layer].get_attn_backend() for layer in specs],
                        [cast(MLAAttentionSpec, spec) for spec in specs.values()],
                    )
                scale, remainder = divmod(metadata.layer_block_sizes[index], indexer_page_size)
                if remainder or not scale or len(scales[index]) not in (1, 2):
                    raise ValueError("Expected QSA Indexer blocks packed from whole Indexer pages")
                scales[index] = [scale] * len(scales[index])
            elif group_id in host_groups:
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

    def __init__(
        self, vllm_config: VllmConfig, engine_id: str, kv_cache_config: KVCacheConfig, *, is_qsa: bool = False
    ) -> None:
        self._qsa = is_qsa
        if is_qsa:
            self.receiving_thread_cls = _QSAHiSparsePullThread
        super().__init__(vllm_config, engine_id, kv_cache_config)

    def _create_recving_thread(self, ready_event: threading.Event) -> MooncakePullRecvingThread:
        self._set_host_handshake_layout()
        return super()._create_recving_thread(ready_event)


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
        packed_indexer = not host_layer and _is_compressed_indexer(spec) and pp.block_size_scales[remote_index][0] > 1
        if not pp.hisparse_host_layers or (
            not host_layer and not packed_indexer and not isinstance(spec, AscendSFAIndexerCacheSpec)
        ):
            return super()._build_attention_transfer_arrays(batch, local_index, remote_index, pp, worker, spec)

        local = self.transfer_metadata
        remote_bases = worker.kv_caches_base_addr[remote_index]
        if packed_indexer:
            if any(len(req.local_block_ids) != len(req.remote_block_ids) for req in batch.requests):
                raise ValueError("QSA Indexer page counts differ")
            size = local.block_lens[local_index][0]
            local_ids = np.concatenate([req.local_block_ids for req in batch.requests])
            remote_ids = np.concatenate([req.remote_block_ids for req in batch.requests])
            source = _BlockRegion(local.kv_caches_base_addr[local_index][0], local.block_strides[local_index][0])
            src = source.block_addrs(local_ids)
            dst = _packed_indexer_addresses(remote_ids, remote_bases[0], pp, remote_index, size)
            return src, dst, np.full(src.shape, size, dtype=np.uint64)

        kernel_block_size = local.layer_block_sizes[local_index] // local.block_size_scales[local_index][0]
        if isinstance(spec, AscendSFAIndexerCacheSpec) and not host_layer:
            addresses = self._indexer_write_addresses(
                batch.requests, kernel_block_size, spec, local_index, pp, remote_index, remote_bases
            )
        else:
            local_bases = local.kv_caches_base_addr[local_index]
            if len(local_bases) not in (1, 2) or len(remote_bases) != 1:
                raise ValueError("HiSparse Push requires one Host Source and one or two P components")
            # With one local KV head, QSA K/V and MLA latent/RoPE have the same two-plane layout.
            if isinstance(spec, FullAttentionSpec) and (spec.num_kv_heads != 1 or len(local_bases) != 2):
                raise ValueError("QSA HiSparse Push requires separate K and V planes with one KV head per rank")
            row_bytes, components = _mla_components(
                kernel_block_size,
                local_bases,
                local,
                local_index,
                pp.block_lens[remote_index][0],
                spec,
                self.vllm_config.model_config,
            )
            addresses = self._host_write_addresses(
                batch.requests,
                kernel_block_size,
                components,
                row_bytes,
                _BlockRegion(remote_bases[0], pp.block_strides[remote_index][0]),
            )
        return (
            np.asarray(addresses.src_addrs, dtype=np.uint64),
            np.asarray(addresses.dst_addrs, dtype=np.uint64),
            np.asarray(addresses.lengths, dtype=np.uint64),
        )

    @staticmethod
    def _host_write_addresses(
        requests: Sequence[LayerTransferRequest],
        kernel_block_size: int,
        components: Sequence[_MLAComponent],
        row_bytes: int,
        host_region: _BlockRegion,
    ) -> _WriteAddresses:
        """Write only the valid rows of each page into the token-fused Host Source."""
        addresses = _WriteAddresses()
        match _mla_component_layout(components):
            case _MLAComponentLayout.TOKEN_FUSED:
                source = components[0].region
                mla_component_bytes_per_token = (row_bytes,)
                for req in requests:
                    addresses.append_page_writes(
                        req, kernel_block_size, source, host_region, mla_component_bytes_per_token
                    )
            case _MLAComponentLayout.COMPONENT_MAJOR:
                for req in requests:
                    addresses.append_component_major_mla_page_writes(
                        req, kernel_block_size, components, row_bytes, host_region
                    )
        return addresses

    @staticmethod
    def _indexer_component_bytes_per_token(spec: AscendSFAIndexerCacheSpec) -> tuple[int] | tuple[int, int]:
        key_bytes_per_token = spec.num_kv_heads * spec.head_size * spec.dtype.itemsize
        if not spec.scale_dim:
            return (key_bytes_per_token,)
        scale_bytes_per_token = spec.num_kv_heads * spec.scale_dim * spec.scale_dtype.itemsize
        return key_bytes_per_token, scale_bytes_per_token

    def _indexer_write_addresses(
        self,
        requests: Sequence[LayerTransferRequest],
        kernel_block_size: int,
        spec: AscendSFAIndexerCacheSpec,
        local_index: int,
        pp: MooncakePPTransferMetadata,
        remote_index: int,
        remote_bases: Sequence[int],
    ) -> _WriteAddresses:
        """
        Consider 3 kinds of Indexer layouts:
        - Key-Only: [Key0, Key1, Key2, Key3]
        - Packed Key-Scale: [Key0, Key1, Key2, Key3, Scale0, Scale1, Scale2, Scale3]
        - Split Key-Scale:
            key base addr [Key0, Key1, Key2, Key3]
            scale base addr [Scale0, Scale1, Scale2, Scale3]
        """
        local_bases = self.transfer_metadata.kv_caches_base_addr[local_index]
        indexer_component_bytes_per_token = self._indexer_component_bytes_per_token(spec)
        component_block_bytes = [
            kernel_block_size * bytes_per_token for bytes_per_token in indexer_component_bytes_per_token
        ]
        packed_block_bytes = sum(component_block_bytes)

        single_region_transfer = len(local_bases) == len(remote_bases) == 1
        if single_region_transfer:  # Both Prefill and Decode's Indexers have only one base address.
            # Case 1: Prefill Key-Only -> Decode Key-Only
            # Case 2: Prefill Packed Key-Scale -> Decode Packed Key-Scale
            bytes_per_token_by_region: list[tuple[int, ...]] = [indexer_component_bytes_per_token]
        else:  # At least one Key-Scale.
            # Case 3: Prefill Packed Key-Scale -> Decode Split Key-Scale
            # Case 4: Prefill Split Key-Scale -> Decode Packed Key-Scale
            # Case 5: Prefill Split Key-Scale -> Decode Split Key-Scale
            if len(indexer_component_bytes_per_token) != 2:
                raise ValueError("HiSparse Push Indexer component sizes differ from the cache spec")
            key_bytes_per_token, scale_bytes_per_token = indexer_component_bytes_per_token
            bytes_per_token_by_region = [(key_bytes_per_token,), (scale_bytes_per_token,)]

        def component_regions(
            metadata: MooncakeTransferMetadata | MooncakePPTransferMetadata, index: int, bases: Sequence[int]
        ) -> tuple[_BlockRegion, ...]:
            """Return one region or separate Key and Scale regions, in transfer order."""
            block_lens = metadata.block_lens[index]
            strides = metadata.block_strides[index]
            if len(bases) == len(strides) == len(block_lens) == 1 and block_lens[0] == packed_block_bytes:
                region = _BlockRegion(bases[0], strides[0])
                if single_region_transfer:
                    return (region,)
                # Packed Key-Scale facing a split peer. Scale follows all Key rows and shares the block stride.
                key_block_bytes, _ = component_block_bytes
                return region, _BlockRegion(region.base_addr + key_block_bytes, region.block_stride_bytes)

            if len(bases) == len(strides) == 2 and block_lens == component_block_bytes:
                # Split Key-Scale. Each component has its own base and stride.
                return _BlockRegion(bases[0], strides[0]), _BlockRegion(bases[1], strides[1])
            raise ValueError("HiSparse Push Indexer component sizes differ from the cache spec")

        source_regions = component_regions(self.transfer_metadata, local_index, local_bases)
        destination_regions = component_regions(pp, remote_index, remote_bases)
        transfers = list(zip(source_regions, destination_regions, bytes_per_token_by_region, strict=True))

        addresses = _WriteAddresses()
        for req in requests:
            for source, destination, component_bytes_per_token in transfers:
                addresses.append_page_writes(req, kernel_block_size, source, destination, component_bytes_per_token)
        return addresses


class _HiSparsePushWorker(_HiSparseDestinationCaches, _MemFabricPushWorker):
    """Publish the D Host Source and the device caches required by each rank."""

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor | list[torch.Tensor]]) -> None:
        self._qsa = is_qsa_hisparse_enabled(self.vllm_config)
        validate_hisparse_pd_config(self.kv_transfer_config, self.kv_cache_config, qsa=self._qsa)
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
    if qsa:
        _validate_qsa_state_transfer(kv_cache_config)


def _validate_qsa_state_transfer(kv_cache_config: KVCacheConfig) -> None:
    # The handshake only sees registered layers, so check every state owner before filtering.
    has_ring = has_gdn = False
    for group in kv_cache_config.kv_cache_groups:
        for name, spec in get_group_layer_layouts(group).items():
            if isinstance(spec, CircularBufferSpec):
                has_ring = True
            elif isinstance(spec, MambaSpec) and (
                len(spec.shapes) == 2
                or (len(spec.shapes) == 3 and spec.mamba_type == MambaAttentionBackendEnum.GDN_ATTN)
            ):
                # RecoverSSM's replay plane stays on D. Mooncake registers conv and checkpoint.
                has_gdn = True
            else:
                continue
            if not group.enable_kv_transfer:
                raise ValueError(f"QSA HiSparse P/D requires state transfer for layer {name!r}")
    if not (has_ring and has_gdn):
        raise ValueError("QSA HiSparse P/D requires raw-key ring and GDN state transfer")


class _HiSparseMooncakePushConnector(MooncakePushConnector):
    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig) -> str | None:
        # HiSparse owns the Decode layout. Push writes token-major Host rows directly.
        return None


class _HiSparseMooncakePullConnector(MooncakePullConnector):
    """Use the HiSparse Worker for MemFabric Pull."""

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig) -> str | None:
        if is_qsa_hisparse_enabled(vllm_config):
            # Decode receives both components into token-major Host rows.
            return None
        return super().get_required_kvcache_layout(vllm_config)

    def _create_worker(self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig) -> _HiSparsePDWorker:
        qsa = kv_cache_config.hisparse_host_num_blocks is not None and is_qsa_hisparse_enabled(vllm_config)
        validate_hisparse_pd_config(vllm_config.kv_transfer_config, kv_cache_config, qsa=qsa)
        return _HiSparsePDWorker(vllm_config, str(self.engine_id), kv_cache_config, is_qsa=qsa)
