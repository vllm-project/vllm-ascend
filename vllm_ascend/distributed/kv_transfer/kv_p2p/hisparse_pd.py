# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Adapt Mooncake transfers to HiSparse Host Source and NPU Indexer groups."""

import ctypes
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from functools import partial
from typing import Any, NamedTuple, cast

import numpy as np
import numpy.typing as npt
import torch
from typing_extensions import override
from vllm.config import ModelConfig, VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager, MambaManager, SlidingWindowManager
from vllm.v1.hisparse.binding import _largest_exact_kernel_block_size
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
)

from vllm_ascend.core.kv_cache_interface import (
    AscendIndexerKPoolSpec,
    AscendIndexerKPoolTailSpec,
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
)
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
    get_spec_dcp_rank,
)
from vllm_ascend.distributed.kv_transfer.utils.utils import as_uint64_transfer_array
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.hisparse.indexer_pool import IndexerManager
from vllm_ascend.hisparse.utils import is_pooled_hisparse_indexer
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
    host_row_offset_bytes: int  # Component byte offset within each D-side KV head's row.
    num_heads: int = 1  # Independent head-major planes within this component.
    token_major: bool = False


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


class _PushDcpStripe(NamedTuple):
    """Static Prefill DCP stripe geometry; defaults to unsharded (single-stripe) ownership."""

    dcp_size: int = 1
    dcp_rank: int = 0
    cp_kv_cache_interleave_size: int = 1

    def page_row_bounds(self, req: LayerTransferRequest, kernel_block_size: int) -> tuple[int, int]:
        """Clip each boundary page only when this rank owns the corresponding global stripe."""
        owns_first = (
            self.dcp_size == 1 or (req.start_token // self.cp_kv_cache_interleave_size) % self.dcp_size == self.dcp_rank
        )
        owns_last = (
            self.dcp_size == 1
            or ((req.end_token - 1) // self.cp_kv_cache_interleave_size) % self.dcp_size == self.dcp_rank
        )
        first_page_start_row = req.start_token % kernel_block_size if owns_first else 0
        last_page_stop_row = (req.end_token - 1) % kernel_block_size + 1 if owns_last else kernel_block_size
        return first_page_start_row, last_page_stop_row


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
        dcp_stripe: _PushDcpStripe,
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

        _append_push_pages(req, kernel_block_size, append_page, append_vectorized_pages, dcp_stripe)

    def append_component_major_mla_page_writes(
        self,
        req: LayerTransferRequest,
        kernel_block_size: int,
        components: Sequence[_MLAComponent],
        row_bytes: int,
        host_region: _BlockRegion,
        dcp_stripe: _PushDcpStripe,
    ) -> None:
        """Write head-major components into token-major destination rows."""
        src_addrs, dst_addrs, lengths = self.src_addrs, self.dst_addrs, self.lengths

        def append_page(index: int, start_row: int, stop_row: int) -> None:
            local_block_id = int(req.local_block_ids[index])
            host_page_addr: int = host_region.block_addr(int(req.remote_block_ids[index]))
            for component in components:
                src_block_addr = component.region.block_addr(local_block_id)
                head_bytes = component.bytes_per_token // component.num_heads
                host_head_bytes = row_bytes // component.num_heads
                for head in range(component.num_heads):
                    src_head_addr = src_block_addr + head * kernel_block_size * head_bytes
                    dst_head_addr = host_page_addr + head * host_head_bytes + component.host_row_offset_bytes
                    for row in range(start_row, stop_row):
                        src_addrs.append(
                            src_block_addr + row * component.bytes_per_token + head * head_bytes
                            if component.token_major
                            else src_head_addr + row * head_bytes
                        )
                        dst_addrs.append(dst_head_addr + row * row_bytes)
                        lengths.append(head_bytes)

        def append_full_pages(first_page_index: int, page_stop_index: int) -> None:
            for index in range(first_page_index, page_stop_index):
                append_page(index, 0, kernel_block_size)

        _append_push_pages(req, kernel_block_size, append_page, append_full_pages, dcp_stripe)


def _append_push_pages(
    req: LayerTransferRequest,
    kernel_block_size: int,
    append_page: Callable[[int, int, int], None],
    append_full_pages: Callable[[int, int], None],
    dcp_stripe: _PushDcpStripe,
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

    first_page_start_row, last_page_stop_row = dcp_stripe.page_row_bounds(req, kernel_block_size)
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


def _is_compressed_indexer(spec: KVCacheSpec) -> bool:
    return (
        isinstance(spec, MLAAttentionSpec)
        and not isinstance(spec, AscendSFAIndexerCacheSpec)
        and spec.tokens_per_state > 1
    )


def _indexer_page_stride(pages_per_block: int, manager_strides: Sequence[int], page_bytes: int) -> int:
    stride, remainder = divmod(manager_strides[0], page_bytes)
    if remainder or stride < pages_per_block or any(s != manager_strides[0] for s in manager_strides):
        raise ValueError("HiSparse Indexer manager page does not contain whole K/scale pages")
    return stride


def _physical_indexer_pages(page_ids: np.ndarray, pages_per_block: int, stride: int) -> np.ndarray:
    """Map expanded C8 kernel IDs across gaps between Decode manager blocks."""
    return page_ids // pages_per_block * stride + page_ids % pages_per_block


class _HiSparseCacheKind(Enum):
    SFA = auto()
    QSA = auto()
    POOLED = auto()


def _is_pooled_hisparse_config(kv_cache_config: KVCacheConfig) -> bool:
    return any(
        is_pooled_hisparse_indexer(spec)
        for group in kv_cache_config.kv_cache_groups
        if group.role == "hisparse_indexer"
        for spec in group.kv_cache_specs.values()
    )


def _resolve_hisparse_cache_kind(kv_cache_config: KVCacheConfig, *, is_qsa: bool = False) -> _HiSparseCacheKind:
    if is_qsa:
        return _HiSparseCacheKind.QSA
    if _is_pooled_hisparse_config(kv_cache_config):
        return _HiSparseCacheKind.POOLED
    return _HiSparseCacheKind.SFA


def _packed_indexer_component_bytes(
    spec: KVCacheSpec,
    kernel_block_size: int,
    fallback_page_bytes: int,
) -> tuple[int, ...]:
    """Return per-kernel-page byte lengths for compressed Indexer components."""
    if not isinstance(spec, AscendIndexerKPoolSpec) or not spec.scale_dim:
        return (fallback_page_bytes,)
    if kernel_block_size % spec.tokens_per_state:
        raise ValueError("Packed Indexer kernel block size must be divisible by tokens_per_state")
    states = kernel_block_size // spec.tokens_per_state
    key_bytes = states * spec.num_kv_heads * spec.head_size * spec.dtype.itemsize
    scale_bytes = states * spec.num_kv_heads * spec.scale_dim * spec.scale_dtype.itemsize
    return key_bytes, scale_bytes


def _packed_indexer_component_addresses(
    page_ids: Sequence[int] | npt.NDArray[np.uint64],
    base: int,
    layout: MooncakePPTransferMetadata | MooncakePullRecvingThread,
    layer: int,
    component_bytes: Sequence[int],
) -> list[npt.NDArray[np.uint64]]:
    """Mooncake expands D block IDs into P pages. Only pages in the same block are contiguous.

    Within each packed block holding ``pages`` kernel pages, components are laid
    out component-major: ``[pages * comp_0][pages * comp_1]...``.
    """
    stride = layout.block_strides[layer][0]
    block_bytes = layout.block_lens[layer][0]
    page_bytes = sum(component_bytes)
    pages, remainder = divmod(block_bytes, page_bytes)
    if remainder or not pages or layout.block_size_scales[layer][0] % pages or stride < block_bytes:
        raise ValueError("Packed Indexer blocks must contain whole Prefill pages")
    blocks, offsets = np.divmod(as_uint64_transfer_array(page_ids), np.uint64(pages))
    block_base = _BlockRegion(base, stride).block_addrs(blocks)
    addresses: list[npt.NDArray[np.uint64]] = []
    component_offset = 0
    for size in component_bytes:
        addresses.append(block_base + np.uint64(component_offset) + offsets * np.uint64(size))
        component_offset += pages * size
    return addresses


def _packed_indexer_source_regions(
    bases: Sequence[int],
    layout: MooncakeTransferMetadata | MooncakePPTransferMetadata,
    layer: int,
    component_bytes: Sequence[int],
) -> list[_BlockRegion]:
    """Return per-component source regions for one Prefill compressed Indexer layer."""
    strides = layout.block_strides[layer]
    block_lens = layout.block_lens[layer]
    packed_bytes = sum(component_bytes)
    if len(bases) == len(strides) == len(block_lens) == 1 and block_lens[0] == packed_bytes:
        regions: list[_BlockRegion] = []
        offset = 0
        for size in component_bytes:
            regions.append(_BlockRegion(bases[0] + offset, strides[0]))
            offset += size
        return regions
    if len(bases) == len(strides) == len(block_lens) == len(component_bytes) and list(block_lens) == list(
        component_bytes
    ):
        return [_BlockRegion(base, stride) for base, stride in zip(bases, strides, strict=True)]
    raise ValueError("Packed Indexer Prefill component sizes differ from the cache spec")


def _needs_packed_indexer_transfer(
    spec: KVCacheSpec,
    dst_layout: MooncakePPTransferMetadata | MooncakePullRecvingThread,
    dst_layer: int,
    src_bases: Sequence[int],
) -> bool:
    return _is_compressed_indexer(spec) and (dst_layout.block_size_scales[dst_layer][0] > 1 or len(src_bases) > 1)


def _packed_indexer_transfer_chunks(
    spec: KVCacheSpec,
    kernel_block_size: int,
    src_bases: Sequence[int],
    src_layout: MooncakeTransferMetadata | MooncakePPTransferMetadata,
    src_layer: int,
    dst_base: int,
    dst_layout: MooncakePPTransferMetadata | MooncakePullRecvingThread,
    dst_layer: int,
    page_pairs: Sequence[tuple[Sequence[int] | npt.NDArray[np.uint64], Sequence[int] | npt.NDArray[np.uint64]]],
) -> tuple[list[npt.NDArray[np.uint64]], list[npt.NDArray[np.uint64]], list[npt.NDArray[np.uint64]]]:
    """Return per-component (src_addrs, dst_addrs, lengths) chunks from Prefill to Decode."""
    component_bytes = _packed_indexer_component_bytes(spec, kernel_block_size, src_layout.block_lens[src_layer][0])
    sources = _packed_indexer_source_regions(src_bases, src_layout, src_layer, component_bytes)
    src_chunks: list[npt.NDArray[np.uint64]] = []
    dst_chunks: list[npt.NDArray[np.uint64]] = []
    len_chunks: list[npt.NDArray[np.uint64]] = []
    for src_ids, dst_ids in page_pairs:
        src_page_ids = as_uint64_transfer_array(src_ids)
        dst_addrs = _packed_indexer_component_addresses(dst_ids, dst_base, dst_layout, dst_layer, component_bytes)
        for source, dst, size in zip(sources, dst_addrs, component_bytes, strict=True):
            src_chunks.append(source.block_addrs(src_page_ids))
            dst_chunks.append(dst)
            len_chunks.append(np.full(len(src_page_ids), size, dtype=np.uint64))
    return src_chunks, dst_chunks, len_chunks


class _HostPageLayout(NamedTuple):
    page_bytes: int
    tokens: int
    kv_heads: int
    first_component_bytes: int  # Per token and head, for K or the MLA latent.
    token_major: bool = False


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


def _is_packed_c8_window(group: KVCacheGroup) -> bool:
    return issubclass(group.manager_cls, SlidingWindowManager) and all(
        isinstance(spec, AscendMLAAttentionSpec)
        and spec.uses_packed_sfa_main_cache
        and spec.head_size == C8_ROW_BYTES
        and spec.dtype in (torch.int8, torch.float8_e4m3fn)
        for spec in group.kv_cache_specs.values()
    )


class _HiSparsePullThread(MooncakePullRecvingThread):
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
                if local_scale != 1:
                    raise ValueError(
                        "HiSparse Pull requires local kernel block size == Host Source page size "
                        f"(local_scale must be 1, got {local_scale})"
                    )
                host_source_page_size = kv_cache_group.block_size
                remote_layer_block_size: int = pp_metadata.layer_block_sizes[remote_index]
                # K and V share one page ID, so each component must span the same tokens.
                scales = pp_metadata.block_size_scales[remote_index]
                if any(scale <= 0 or remote_layer_block_size != host_source_page_size * scale for scale in scales):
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
                host_layers[pair] = entries
            elif (
                isinstance(spec, AscendSFAIndexerCacheSpec)
                and spec.cache_sparse_li_c8
                and self.block_size_scales[local_index][0] > 1
            ):
                # K and scale have separate bases but advance together by one packed page.
                sizes = self.block_lens[local_index]
                if sizes != remote_metadata.block_lens[remote_index]:
                    raise ValueError("HiSparse Pull Indexer component sizes differ between P and D")
                page_bytes = sum(sizes)
                pages_per_block = self.block_size_scales[local_index][0]
                stride = _indexer_page_stride(pages_per_block, self.block_strides[local_index], page_bytes)
                for _, local_ids, remote_ids in entries:
                    pages = _physical_indexer_pages(as_uint64_transfer_array(local_ids), pages_per_block, stride)
                    remote_pages = as_uint64_transfer_array(remote_ids)
                    for base, remote_base, remote_stride, size in zip(
                        self.kv_caches_base_addr[local_index],
                        peer.kv_caches_base_addr[remote_index],
                        remote_metadata.block_strides[remote_index],
                        sizes,
                        strict=True,
                    ):
                        src_list.append(_BlockRegion(base, page_bytes).block_addrs(pages))
                        dst_list.append(_BlockRegion(remote_base, remote_stride).block_addrs(remote_pages))
                        length_list.append(np.full(len(pages), size, dtype=np.uint64))
            elif _needs_packed_indexer_transfer(spec, self, local_index, peer.kv_caches_base_addr[remote_index]):
                kernel_block_size = self.layer_block_sizes[local_index] // self.block_size_scales[local_index][0]
                p_srcs, d_dsts, lengths = _packed_indexer_transfer_chunks(
                    spec,
                    kernel_block_size,
                    peer.kv_caches_base_addr[remote_index],
                    remote_metadata,
                    remote_index,
                    self.kv_caches_base_addr[local_index][0],
                    self,
                    local_index,
                    [(remote_ids, local_ids) for _, local_ids, remote_ids in entries],
                )
                # Mooncake READ takes local destinations before remote sources.
                src_list.extend(d_dsts)
                dst_list.extend(p_srcs)
                length_list.extend(lengths)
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
        row_bytes, components = self._host_pull_components(
            spec, local_index, remote_index, remote_bases, remote_metadata
        )
        component_layout = _mla_component_layout(components)
        local_base = self.kv_caches_base_addr[local_index][0]
        local_stride = self.block_strides[local_index][0]
        page_bytes = spec.block_size * row_bytes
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
                    page_bytes,
                    spec.block_size,
                    heads,
                    components[0].bytes_per_token // heads,
                    components[0].token_major,
                )
                source_by_block: dict[int, int] = {}
                for request_id, local_blocks, remote_blocks in entries:
                    if len(local_blocks) != len(remote_blocks):
                        raise ValueError(
                            f"HiSparse block count mismatch for {request_id!r}, {self.layer_names[local_index]!r}: "
                            f"local={len(local_blocks)}, remote={len(remote_blocks)}"
                        )
                    for local_block, remote_block in zip(local_blocks, remote_blocks, strict=True):
                        if local_block in source_by_block:
                            if source_by_block[local_block] != remote_block:
                                raise ValueError(f"HiSparse Host block {local_block} has conflicting sources")
                            continue
                        source_by_block[local_block] = remote_block
                        local_page = local_base + local_block * local_stride
                        offset = 0
                        for component in components:
                            component_bytes = spec.block_size * component.bytes_per_token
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
        # Reorder once after the READ has written all components into each page.
        # A retry must refill the page before reordering it again.
        scratch: npt.NDArray[np.uint8] = np.empty(max(layout.page_bytes for layout in pages.values()), dtype=np.uint8)
        for local_page, layout in pages.items():
            page = np.frombuffer((ctypes.c_uint8 * layout.page_bytes).from_address(local_page), dtype=np.uint8)
            source = scratch[: layout.page_bytes]
            source[:] = page
            # The READ places whole components back to back in the page.
            # QSA pairs K with V per head. MLA pairs latent with RoPE for one head.
            rows = page.reshape(layout.tokens, layout.kv_heads, -1)
            width = layout.first_component_bytes
            split = layout.tokens * layout.kv_heads * width
            shape = (layout.tokens, layout.kv_heads, -1) if layout.token_major else (layout.kv_heads, layout.tokens, -1)
            key, value = source[:split].reshape(shape), source[split:].reshape(shape)
            rows[..., :width] = key if layout.token_major else key.swapaxes(0, 1)
            rows[..., width:] = value if layout.token_major else value.swapaxes(0, 1)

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
        nhd = self.layer_names[local_index] in getattr(remote_metadata, "nhd_layers", ())
        shape = (
            (spec.block_size, spec.num_kv_heads, spec.head_size)
            if nhd
            else (spec.num_kv_heads, spec.block_size, spec.head_size)
        )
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

    heads = spec.num_kv_heads
    if heads <= 0 or any(size % (kernel_block_size * heads) for size in sizes):
        raise ValueError("HiSparse components must contain whole rows for every KV head")
    row_offset = 0
    components = []
    token_major = bool(getattr(source, "nhd_layers", ())) and source.layer_names[index] in source.nhd_layers
    for base, stride, size in zip(bases, strides, sizes, strict=True):
        token_bytes = size // kernel_block_size
        components.append(_MLAComponent(_BlockRegion(base, stride), token_bytes, row_offset, heads, token_major))
        row_offset += token_bytes // heads
    return row_offset * heads, components


class _HiSparseDestinationCaches(MooncakeBaseConnectorWorker):
    _cache_kind: _HiSparseCacheKind = _HiSparseCacheKind.SFA

    @staticmethod
    def _get_transfer_block_layout(
        spec: KVCacheSpec,
        cache: torch.Tensor,
        kv_cache_layout: str | None = None,
        *,
        tp_size: int | None = None,
        is_circular: bool = False,
    ) -> tuple[tuple[int, ...], bool]:
        shape = tuple(cache.shape[1:])
        if (
            isinstance(spec, AttentionSpec)
            and not isinstance(spec, MLAAttentionSpec)
            and not is_circular
            and spec.num_kv_heads > 1
            and len(shape) == 3
            # Host retains its allocator's HND logical view over token-major bytes.
            # Ordinary NPU pages use Mooncake's shared NHD registration path.
            and cache.device.type == "cpu"
            and shape[0] == spec.num_kv_heads
            and cache[0].transpose(0, 1).is_contiguous()
        ):
            if cache.stride(0) < cache[0].numel():
                raise ValueError("HiSparse attention pages must not overlap")
            return shape, False
        return MooncakeBaseConnectorWorker._get_transfer_block_layout(
            spec, cache, kv_cache_layout, tp_size=tp_size, is_circular=is_circular
        )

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
        self._indexer_pages_per_block: dict[str, int] = {}
        source_parts = [
            cache
            for group_id in host_group_ids
            for name in config.kv_cache_groups[group_id].layer_names
            for cache in as_kv_cache_tensors(caches[name])
        ]
        if host_group_ids and (not source_parts or any(cache.device.type != "cpu" for cache in source_parts)):
            raise ValueError("HiSparse PD Source must consist of Host tensors")
        device_groups = (config.kv_cache_groups[i] for i in transfer_group_ids - host_group_ids)
        match self._cache_kind:
            case _HiSparseCacheKind.QSA:
                self._bind_qsa_destination_caches(caches, source_parts, device_groups, context)
            case _HiSparseCacheKind.POOLED:
                self._bind_pooled_destination_caches(caches, device_groups, context)
            case _HiSparseCacheKind.SFA:
                self._bind_sfa_destination_caches(caches, device_groups, context)
        self._host_pool_regions = {
            cache.untyped_storage().data_ptr(): cache.untyped_storage().nbytes() for cache in source_parts
        }

    def _bind_indexer_caches(self, caches, device_groups, context) -> None:
        for group in device_groups:
            if group.role != "hisparse_indexer" and not _is_packed_c8_window(group):
                continue
            for name in group.layer_names:
                stride = getattr(context[name], "hisparse_block_stride", 1)
                if stride > 1:
                    parts = as_kv_cache_tensors(caches[name])
                    if group.role == "hisparse_indexer":
                        manager_size = getattr(context[name], "hisparse_manager_block_size", parts[0].shape[1])
                        self._indexer_pages_per_block[name] = manager_size // parts[0].shape[1]
                    caches[name] = [cache[::stride] for cache in parts]

    def _bind_sfa_destination_caches(self, caches, device_groups, context) -> None:
        groups = list(device_groups)
        self._bind_indexer_caches(caches, groups, context)
        for group in groups:
            if group.role == "hisparse_indexer" or _is_packed_c8_window(group):
                continue
            for name, spec in group.kv_cache_specs.items():
                if isinstance(spec, MambaSpec) and isinstance(caches[name], torch.Tensor):
                    # KDA shares a strided slab. Register the same per-state views as the model.
                    caches[name] = spec.split_states(caches[name])

    @staticmethod
    def _bind_pooled_destination_caches(caches, device_groups, context) -> None:
        for group in device_groups:
            if group.role == "hisparse_indexer":
                continue
            for name in group.layer_names:
                kv_cache = getattr(context.get(name), "kv_cache", None)
                parts = as_kv_cache_tensors(kv_cache) if kv_cache is not None else ()
                if not parts or any(part.numel() == 0 for part in parts):
                    raise RuntimeError(f"Pooled HiSparse P/D requires bound KV views for layer {name!r}")
                caches[name] = parts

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
            if (
                self._cache_kind in (_HiSparseCacheKind.QSA, _HiSparseCacheKind.POOLED)
                and config.kv_cache_groups[group_id].role == "hisparse_indexer"
            ):
                if indexer_page_size is None:
                    # Repeat Core's page selection before packing. One Indexer page
                    # can span several Host pages, even with the same P/D block size.
                    specs = config.kv_cache_groups[group_id].kv_cache_specs
                    context = self.vllm_config.compilation_config.static_forward_context
                    indexer_page_size = _largest_exact_kernel_block_size(
                        config.kv_cache_groups[config.host_group_ids[0]].block_size,
                        [context[layer].get_attn_backend() for layer in specs],
                        [cast(MLAAttentionSpec, spec) for spec in specs.values()],
                    )
                scale, remainder = divmod(metadata.layer_block_sizes[index], indexer_page_size)
                if remainder or not scale or len(scales[index]) != 1:
                    raise ValueError("Expected packed Indexer blocks composed of whole Indexer pages")
                scales[index] = [scale]
            elif _is_packed_indexer_group(config.kv_cache_groups[group_id]):
                # Packed Indexer groups expose num_blocks * blocks_per_slab logical
                # pages indexed 1:1 by logical block IDs with uniform page_stride.
                scales[index] = [1] * len(scales[index])
            elif group_id in host_groups:
                parts = as_kv_cache_tensors(self.kv_caches[name])
                scales[index] = [cache.shape[0] // host_blocks for cache in parts[: len(scales[index])]]
            elif name in getattr(self, "_indexer_pages_per_block", {}):
                scales[index] = [self._indexer_pages_per_block[name]] * len(scales[index])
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
        self,
        vllm_config: VllmConfig,
        engine_id: str,
        kv_cache_config: KVCacheConfig,
        *,
        cache_kind: _HiSparseCacheKind,
    ) -> None:
        self._cache_kind = cache_kind
        if self._cache_kind is _HiSparseCacheKind.QSA:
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
            if remote.dcp_size != 1 or remote.pp_size != 1 or remote.pcp_size != 1:
                raise ValueError("Layerwise HiSparse Push requires DCP=1, PP=1 and PCP=1 on Decode")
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
        packed_indexer = not host_layer and _needs_packed_indexer_transfer(
            spec, pp, remote_index, self.transfer_metadata.kv_caches_base_addr[local_index]
        )
        if not pp.hisparse_host_layers or (
            not host_layer and not packed_indexer and not isinstance(spec, AscendSFAIndexerCacheSpec)
        ):
            return super()._build_attention_transfer_arrays(batch, local_index, remote_index, pp, worker, spec)

        local = self.transfer_metadata
        remote_bases = worker.kv_caches_base_addr[remote_index]
        if packed_indexer:
            if any(len(req.local_block_ids) != len(req.remote_block_ids) for req in batch.requests):
                raise ValueError("Packed Indexer page counts differ")
            kernel_block_size = local.layer_block_sizes[local_index] // local.block_size_scales[local_index][0]
            local_ids = np.concatenate([req.local_block_ids for req in batch.requests])
            remote_ids = np.concatenate([req.remote_block_ids for req in batch.requests])
            src_chunks, dst_chunks, len_chunks = _packed_indexer_transfer_chunks(
                spec,
                kernel_block_size,
                local.kv_caches_base_addr[local_index],
                local,
                local_index,
                remote_bases[0],
                pp,
                remote_index,
                [(local_ids, remote_ids)],
            )
            if len(src_chunks) == 1:
                return src_chunks[0], dst_chunks[0], len_chunks[0]
            return np.concatenate(src_chunks), np.concatenate(dst_chunks), np.concatenate(len_chunks)

        kernel_block_size = local.layer_block_sizes[local_index] // local.block_size_scales[local_index][0]
        local_dcp_size, _ = self._get_layer_dcp_sizes(batch.layer_name, batch.remote_metadata, batch.remote_rank)
        dcp_stripe = _PushDcpStripe(
            local_dcp_size,
            get_spec_dcp_rank(spec, self.dcp_rank, self.tp_rank),
            local.cp_kv_cache_interleave_size,
        )
        if isinstance(spec, AscendSFAIndexerCacheSpec) and not host_layer:
            addresses = self._indexer_write_addresses(
                batch.requests, kernel_block_size, spec, local_index, pp, remote_index, remote_bases, dcp_stripe
            )
        else:
            local_bases = local.kv_caches_base_addr[local_index]
            if len(local_bases) not in (1, 2) or len(remote_bases) != 1:
                raise ValueError("HiSparse Push requires one Host Source and one or two P components")
            # Separate GQA K/V planes use the same component contract as MLA;
            # the component descriptor retains the head stride for Host rows.
            if not isinstance(spec, MLAAttentionSpec) and len(local_bases) != 2:
                raise ValueError("HiSparse Push requires separate K and V planes for full attention")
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
                dcp_stripe,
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
        dcp_stripe: _PushDcpStripe,
    ) -> _WriteAddresses:
        """Write only the valid rows of each page into the token-fused Host Source."""
        addresses = _WriteAddresses()
        match _mla_component_layout(components):
            case _MLAComponentLayout.TOKEN_FUSED:
                source = components[0].region
                mla_component_bytes_per_token = (row_bytes,)
                for req in requests:
                    addresses.append_page_writes(
                        req, kernel_block_size, source, host_region, mla_component_bytes_per_token, dcp_stripe
                    )
            case _MLAComponentLayout.COMPONENT_MAJOR:
                for req in requests:
                    addresses.append_component_major_mla_page_writes(
                        req, kernel_block_size, components, row_bytes, host_region, dcp_stripe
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
        dcp_stripe: _PushDcpStripe,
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
        remote_scale = pp.block_size_scales[remote_index][0]
        if remote_scale > 1:
            stride = _indexer_page_stride(remote_scale, pp.block_strides[remote_index], packed_block_bytes)
            requests = tuple(
                replace(
                    req,
                    remote_block_ids=_physical_indexer_pages(req.remote_block_ids, remote_scale, stride),
                )
                for req in requests
            )
            destination_regions = tuple(
                _BlockRegion(region.base_addr, packed_block_bytes) for region in destination_regions
            )
        transfers = list(zip(source_regions, destination_regions, bytes_per_token_by_region, strict=True))

        addresses = _WriteAddresses()
        for req in requests:
            for source, destination, component_bytes_per_token in transfers:
                addresses.append_page_writes(
                    req, kernel_block_size, source, destination, component_bytes_per_token, dcp_stripe
                )
        return addresses


class _HiSparsePushWorker(_HiSparseDestinationCaches, _MemFabricPushWorker):
    """Publish the D Host Source and the device caches required by each rank."""

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor | list[torch.Tensor]]) -> None:
        is_qsa = is_qsa_hisparse_enabled(self.vllm_config)
        self._cache_kind = validate_hisparse_pd_config(self.kv_transfer_config, self.kv_cache_config, qsa=is_qsa)
        super().register_kv_caches(kv_caches)
        self._set_host_handshake_layout()


def validate_hisparse_pd_config(transfer, kv_cache_config: KVCacheConfig, *, qsa: bool = False) -> _HiSparseCacheKind:
    """Validate the producer or consumer cache layout before creating its worker."""
    if not transfer.is_kv_consumer:
        if kv_cache_config.hisparse_host_num_blocks is not None:
            raise ValueError("Mooncake memfabric producer must use ordinary Prefill KV")
        return _HiSparseCacheKind.SFA

    if kv_cache_config.hisparse_host_num_blocks is None:
        raise ValueError("Mooncake memfabric consumer requires HiSparse Host Source")
    transferable = [group for group in kv_cache_config.kv_cache_groups if group.enable_kv_transfer]
    cache_kind = _resolve_hisparse_cache_kind(kv_cache_config, is_qsa=qsa)
    if len(transferable) < 2 or not transferable[0].host_resident or transferable[1].role != "hisparse_indexer":
        raise ValueError("Mooncake memfabric requires Host Source and NPU Indexer transfer groups")
    if cache_kind is _HiSparseCacheKind.QSA:
        _validate_qsa_state_transfer(kv_cache_config)
    elif cache_kind is _HiSparseCacheKind.POOLED:
        _validate_pooled_state_transfer(kv_cache_config)
    else:
        # Layerwise Push sends the final KDA checkpoint through Mooncake's Mamba path.
        # Pull only understands packed C8 windows and single-page Indexer layout after Indexer.
        push = bool((getattr(transfer, "kv_connector_extra_config", None) or {}).get("use_layerwise", False))
        if _is_packed_indexer_group(transferable[1]) and not push:
            raise ValueError("Packed HiSparse Indexer PD transfer requires layerwise Push")
        for group in transferable[2:]:
            if group.host_resident:
                raise ValueError("Mooncake memfabric supports only device transfer groups after Indexer")
            if _is_packed_c8_window(group):
                continue
            if (
                push
                and issubclass(group.manager_cls, MambaManager)
                and group.kv_cache_specs
                and all(isinstance(spec, MambaSpec) for spec in group.kv_cache_specs.values())
            ):
                continue
            if not push:
                raise ValueError("Mooncake memfabric supports only packed C8 window transfer groups after Indexer")
            raise ValueError(
                "Only device packed C8 window or Mamba state transfer groups may follow the Indexer in HiSparse Push"
            )
        if push and any(
            not group.enable_kv_transfer and issubclass(group.manager_cls, MambaManager)
            for group in kv_cache_config.kv_cache_groups
        ):
            raise ValueError("HiSparse Push requires state transfer for every recurrent layer")
    return cache_kind


def _is_packed_indexer_group(group) -> bool:
    manager_cls = getattr(group, "manager_cls", None)
    return isinstance(manager_cls, type) and issubclass(manager_cls, IndexerManager)


def _validate_pooled_state_transfer(kv_cache_config: KVCacheConfig) -> None:
    for group in kv_cache_config.kv_cache_groups:
        if group.host_resident or group.role == "hisparse_indexer":
            continue
        for name, spec in group.kv_cache_specs.items():
            if isinstance(spec, (AscendIndexerKPoolTailSpec, MambaSpec)):
                if not group.enable_kv_transfer:
                    raise ValueError(f"Pooled HiSparse P/D requires state transfer for layer {name!r}")
            elif group.enable_kv_transfer:
                raise ValueError(f"Unsupported Pooled HiSparse P/D transfer layer {name!r} ({type(spec).__name__})")


def _validate_qsa_state_transfer(kv_cache_config: KVCacheConfig) -> None:
    # The handshake only sees registered layers, so check every state owner before filtering.
    has_ring = has_gdn = False
    for group in kv_cache_config.kv_cache_groups:
        for name, spec in group.kv_cache_specs.items():
            if issubclass(group.manager_cls, CircularBufferManager):
                has_ring = True
            elif issubclass(group.manager_cls, MambaManager) and isinstance(spec, MambaSpec) and len(spec.shapes) == 2:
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
        cache_kind = validate_hisparse_pd_config(vllm_config.kv_transfer_config, kv_cache_config, qsa=qsa)
        return _HiSparsePDWorker(vllm_config, str(self.engine_id), kv_cache_config, cache_kind=cache_kind)
