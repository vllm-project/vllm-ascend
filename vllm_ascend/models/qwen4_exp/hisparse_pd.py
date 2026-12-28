# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Qwen QSA page layouts and transfer checks for disaggregated HiSparse Decode."""

import ctypes
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
import torch
from typing_extensions import override
from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager, FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, MambaSpec, MLAAttentionSpec

from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_pd import (
    _BlockRegion,
    _HiSparsePullThread,
    _is_compressed_indexer,
    _MLAComponent,
    _packed_indexer_addresses,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakePPTransferMetadata,
    MooncakeTransferMetadataGroups,
    ReqMeta,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullRecvingThread
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import as_kv_cache_tensors
from vllm_ascend.distributed.kv_transfer.utils.utils import as_uint64_transfer_array
from vllm_ascend.models.qwen4_exp.c8_formats import (
    INT8_C8_SCALE_BYTES,
    QSAKVCacheFormat,
    qsa_c8_key_scale_bytes,
    qsa_c8_row_width,
    qsa_mx_format,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import (
    GBSA_PAGE_SIZE,
    MX_SCALE_PACK_SIZE,
    MX_V_SCALE_TILES,
    MXFP4_VALUES_PER_BYTE,
    MXFP8_HEAD_DIM,
)


def validate_qsa_state_transfer(kv_cache_config: KVCacheConfig) -> None:
    # The handshake only sees registered layers, so check every state owner before filtering.
    has_ring = has_gdn = False
    for group in kv_cache_config.kv_cache_groups:
        for name, spec in group.kv_cache_specs.items():
            if issubclass(group.manager_cls, CircularBufferManager):
                has_ring = True
            elif (
                issubclass(group.manager_cls, MambaManager)
                and isinstance(spec, MambaSpec)
                and (
                    len(spec.shapes) == 2
                    or (len(spec.shapes) == 3 and spec.mamba_type == MambaAttentionBackendEnum.GDN_ATTN)
                )
            ):
                # RecoverSSM's replay plane stays on D. Mooncake registers conv and checkpoint.
                has_gdn = True
            else:
                continue
            if not group.enable_kv_transfer:
                raise ValueError(f"QSA HiSparse P/D requires state transfer for layer {name!r}")
    if not (has_ring and has_gdn):
        raise ValueError("QSA HiSparse P/D requires raw-key ring and GDN state transfer")


def bind_qsa_destinations(caches, source_parts, device_groups, context) -> None:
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


def is_split_indexer(caches: tuple[torch.Tensor, ...]) -> bool:
    # P advertises separate code and scale banks even when the D packet shares one storage.
    return len(caches) == 2 and (
        (caches[0].dtype == torch.float8_e4m3fn and caches[1].dtype == torch.float32)
        or (caches[0].dtype == torch.uint8 and caches[1].dtype == torch.float8_e8m0fnu)
    )


class _QSADestination(NamedTuple):
    group_id: int
    pages: _BlockRegion
    capacity: int
    packing: int


class DirectQSAPages:
    """Own the rank-local registration and map layer names to negotiated wire IDs."""

    def __init__(self, vllm_config, config: KVCacheConfig, context: dict[str, Any]) -> None:
        from vllm.v1.hisparse.layout import HISPARSE_DEVICE_SUFFIX

        from vllm_ascend.models.qwen4_exp.hisparse_resident import resident_qsa_pages
        from vllm_ascend.models.qwen4_exp.hisparse_scheduler import QSADeviceManager

        if vllm_config.cache_config.enable_prefix_caching or config.hisparse_shared_host_pool:
            raise ValueError("Direct QSA Pull requires rank-private full-resident pages without APC")
        fmt = qsa_mx_format(vllm_config.cache_config.cache_dtype)
        if fmt is None:
            raise ValueError("Direct QSA Pull requires MXFP4 or MXFP8")
        packing = fmt.resident_packing
        device_groups = [
            (i, g) for i, g in enumerate(config.kv_cache_groups) if issubclass(g.manager_cls, QSADeviceManager)
        ]
        host_layers = {name for i in config.host_group_ids for name in config.kv_cache_groups[i].layer_names}
        owners: dict[int, int] = {}
        dests: dict[str, _QSADestination] = {}
        for index, (i, group) in enumerate(device_groups):
            for cache_name in group.layer_names:
                name = cache_name.removesuffix(HISPARSE_DEVICE_SUFFIX)
                layer = context[name]
                cache = layer.hisparse_cache
                if (
                    layer.qsa_kv_format is not fmt
                    or not getattr(layer, "_resident_qsa_limit", None)
                    or getattr(layer, "_qsa_cold_range", None)
                    or cache.runtime.device_group_index != index
                    or name in dests
                ):
                    raise ValueError(f"Incompatible full-resident QSA Pull destination {name!r}")
                pages = resident_qsa_pages(layer, cache.view.cache)
                if pages.size(0) != packing * config.num_blocks:
                    raise ValueError(f"Invalid QSA GBSA page count for {name!r}")
                owner = pages.untyped_storage()
                owners[owner.data_ptr()] = owner.nbytes()
                dests[name] = _QSADestination(
                    i, _BlockRegion(pages.data_ptr(), pages.stride(0)), pages.size(0), packing
                )
        if not dests or dests.keys() != host_layers:
            raise ValueError("Direct QSA Pull requires a device landing page for every Host layer")
        self.owners = owners
        self.destinations = dests
        logger.info("HiSparse direct %s device Pull active for %d layers", fmt.value, len(dests))

    def registration_regions(self, ptrs: list[int], lengths: list[int], host_regions: dict[int, int]) -> dict[int, int]:
        # The private slab may also back the Indexer and recurrent state.
        # Register each owner once and skip the unused Host destinations.
        regions = self.owners.copy()
        for ptr, length in zip(ptrs, lengths, strict=True):
            for base, size in host_regions.items():
                if base <= ptr < base + size:
                    if ptr + length > base + size:
                        raise ValueError("HiSparse transfer region exceeds its Host pool")
                    break
            else:
                if any(base <= ptr and ptr + length <= base + size for base, size in regions.items()):
                    continue
                if any(ptr < base + size and base < ptr + length for base, size in regions.items()):
                    raise ValueError("Overlapping QSA Pull device registration regions")
                regions[ptr] = max(regions.get(ptr, 0), length)
        return regions

    def bind(self, thread: MooncakePullRecvingThread) -> None:
        if not isinstance(thread, QSAHiSparsePullThread):
            raise RuntimeError("Direct QSA Pull requires a registered QSA receiver")
        native = {thread.layer_names[i]: i for i in thread._qsa_native_pages}
        if native.keys() != self.destinations.keys() or len(native) != len(thread._qsa_native_pages):
            raise RuntimeError("Direct QSA Pull did not bind every native layer")
        thread._direct_layers = {index: self.destinations[name] for name, index in native.items()}


def _packed_indexer_ranges(
    local: npt.NDArray[np.uint64], remote: npt.NDArray[np.uint64], size: int
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint64], npt.NDArray[np.uint64]]:
    """Merge consecutive reads within one request and one registered plane.

    The D packet can have padding and gaps between manager blocks. Compare
    physical addresses at both ends and never bridge an unrelated KV page.
    """
    if local.size != remote.size:
        raise ValueError("QSA Indexer Pull requires matching local and remote page counts")
    if local.size > 1:
        split = (np.diff(local) != size) | (np.diff(remote) != size)
        if not split.all():
            starts = np.r_[0, np.flatnonzero(split) + 1]
            lengths = np.diff(starts, append=local.size).astype(np.uint64) * np.uint64(size)
            return local[starts], remote[starts], lengths
    return local, remote, np.full(local.size, size, dtype=np.uint64)


def _native_qsa_reads(
    source_by_block: dict[int, int],
    local: _BlockRegion,
    components: Sequence[_MLAComponent],
    tokens: int,
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint64], npt.NDArray[np.uint64]]:
    """Vectorize validated page pairs, preserving page-major transfer order."""
    # The two payload planes can share a READ only when both endpoints
    # interleave K and V. Scale banks remain independently registered.
    key, value = components[:2]
    payload_bytes = (key.bytes_per_token + value.bytes_per_token) * tokens
    if (
        key.region.block_stride_bytes == value.region.block_stride_bytes >= payload_bytes
        and key.region.base_addr + tokens * key.bytes_per_token == value.region.base_addr
    ):
        payload = key._replace(bytes_per_token=key.bytes_per_token + value.bytes_per_token)
        components = (payload, *components[2:])
    bases = np.array([c.region.base_addr for c in components], dtype=np.uint64)
    strides = np.array([c.region.block_stride_bytes for c in components], dtype=np.uint64)
    sizes = np.array([c.bytes_per_token * tokens for c in components], dtype=np.uint64)
    local_ids = np.fromiter(source_by_block, dtype=np.uint64, count=len(source_by_block))
    remote_ids = np.fromiter(source_by_block.values(), dtype=np.uint64, count=len(source_by_block))
    dst = local.block_addrs(local_ids)[:, None] + (np.cumsum(sizes) - sizes)
    src = bases + remote_ids[:, None] * strides
    return dst.ravel(), src.ravel(), np.tile(sizes, local_ids.size)


class _PackedPage(NamedTuple):
    page_bytes: int
    tokens: int
    components: Sequence[_MLAComponent]


def _pack_c8_rows(pages: dict[int, _PackedPage]) -> None:
    # P can mix NHD data and HND scales. D packs all heads of K before
    # all heads of V, then dynamic K scales and padding per token.
    scratch = np.empty(max(layout.page_bytes for layout in pages.values()), dtype=np.uint8)
    for address, layout in pages.items():
        page = np.frombuffer((ctypes.c_uint8 * layout.page_bytes).from_address(address), dtype=np.uint8)
        rows = page.reshape(layout.tokens, -1)
        scratch[: layout.page_bytes] = page
        start = 0
        for component in layout.components:
            end = start + component.bytes_per_token
            target = rows[:, start:end].reshape(layout.tokens, component.num_heads, -1)
            if not component.token_major:
                target = target.swapaxes(0, 1)
            target[:] = scratch[start * layout.tokens : end * layout.tokens].reshape(target.shape)
            start = end
        rows[:, start:] = 0


class QSAHiSparsePullThread(_HiSparsePullThread):
    _quantized_qsa: dict[int, QSAKVCacheFormat] | None = None
    _qsa_native_pages: frozenset[int] = frozenset()
    _direct_layers: dict[int, _QSADestination] | None = None
    _compact_draft_layers: frozenset[int] = frozenset()

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        context = self.vllm_config.compilation_config.static_forward_context
        self._quantized_qsa = {}
        native_pages = set()
        host_layers = set(self.local_metadata.hisparse_host_layers)
        for index, name in enumerate(self.layer_names):
            if name not in host_layers:
                continue
            layer = context.get(name)
            kv_format = getattr(layer, "qsa_kv_format", QSAKVCacheFormat.BF16)
            if kv_format is QSAKVCacheFormat.BF16:
                continue
            self._quantized_qsa[index] = kv_format
            # MultiConnector gives Mooncake its own child config.
            # The bound layer retains the actual HiSparse page contract.
            if getattr(layer, "_resident_qsa_limit", None) is not None:
                native_pages.add(index)
        self._qsa_native_pages = frozenset(native_pages)
        if native_pages:
            self._compact_draft_layers = frozenset(
                i for i, name in enumerate(self.layer_names) if getattr(context.get(name), "is_mtp_qsa", False)
            )

    @override
    def _build_transfer_block_buckets(
        self,
        remote_metadata,
        layer_pairs,
        tp_rank_groups_by_layer,
        remote_pcp_size,
        remote_dcp_size,
        requests,
        transfer_block_ids_by_spec,
        selection_index_offset=0,
    ):
        buckets, ids = super()._build_transfer_block_buckets(
            remote_metadata,
            layer_pairs,
            tp_rank_groups_by_layer,
            remote_pcp_size,
            remote_dcp_size,
            requests,
            transfer_block_ids_by_spec,
            selection_index_offset,
        )
        if not self._qsa_native_pages:
            return buckets, ids
        # A packed manager block may contain unused draft or indexer pages.
        # Clip only this consumer's buckets, keeping Mooncake's TP/PP selection.
        pages = {}
        for specs in buckets.values():
            for layers in specs.values():
                for (local, _), entries in layers.items():
                    group = self.kv_cache_config.kv_cache_groups[self.group_indices[local]]
                    if not (
                        group.host_resident or group.role == "hisparse_indexer" or local in self._compact_draft_layers
                    ):
                        continue
                    dest = self._direct_layers.get(local) if self._direct_layers else None
                    page_size = self.layer_block_sizes[local] // self.block_size_scales[local][0]
                    for i, (rid, logical, remote) in enumerate(entries):
                        req = requests[rid]
                        n = cdiv(req.remote_num_prompt_tokens, page_size) - req.num_computed_tokens // page_size
                        if len(logical) < n or len(remote) < n:
                            raise ValueError(f"Incomplete QSA page mapping for {rid!r}")
                        if dest is not None:
                            key = rid, dest.group_id
                            if key not in pages:
                                blocks = req.local_full_block_ids[dest.group_id][: cdiv(n, dest.packing)]
                                pages[key] = self._expand_block_ids(blocks, dest.packing)[:n]
                            logical = pages[key]
                        # Mooncake shares the expanded tables across layers of a spec.
                        # Keep that sharing for full-length direct pulls.
                        if len(remote) != n or len(logical) != n:
                            entries[i] = rid, logical[:n], remote[:n]
                        elif dest is not None:
                            entries[i] = rid, logical, remote
        return buckets, ids

    def _check_direct_blocks(self, requests: dict[str, ReqMeta]) -> None:
        assert self._direct_layers
        # Validate every destination before any PP stage can write.
        # These groups own private, non-cacheable blocks on D.
        groups = {target.group_id: target.packing for target in self._direct_layers.values()}
        # The auxiliary groups share a device BlockPool with the
        # Indexer, state and draft. Host block IDs live in a separate pool.
        used = {
            block
            for req in requests.values()
            for i, ids in enumerate(req.local_full_block_ids)
            if i not in groups and not self.kv_cache_config.kv_cache_groups[i].host_resident
            for block in ids
        }
        for request_id, req in requests.items():
            if req.num_computed_tokens:
                raise ValueError("Direct QSA Pull cannot reuse a Host prefix")
            for group_id, packing in groups.items():
                n = cdiv(req.remote_num_prompt_tokens, packing * GBSA_PAGE_SIZE)
                blocks = req.local_block_ids[group_id][:n]
                if len(blocks) != n or len(set(blocks)) != n or not used.isdisjoint(blocks):
                    raise ValueError(f"Missing or aliased direct QSA blocks for {request_id!r}")
                self._check_native_blocks(request_id, req, group_id, 0, blocks, (), 0)
                used.update(blocks)

    @override
    def _submit_transfer_group(self, remote_engine_id, remote_metadata, requests, selection_index_offset=0):
        # Check all PP stages before Mooncake truncates the two page lists
        # to their common length. Both Indexer and MTP blocks can span several pages.
        try:
            if self._qsa_native_pages:
                # P's GDN checkpoint must end exactly where D resumes. Even
                # a repeated prompt needs fresh request-private ring state.
                for request_id, req in requests.items():
                    if not (
                        0 <= req.num_computed_tokens < req.remote_num_prompt_tokens <= req.local_num_prompt_tokens
                        and req.num_computed_tokens + req.num_external_tokens == req.remote_num_prompt_tokens
                    ):
                        raise ValueError(f"Native QSA Pull prompt coverage mismatch for request {request_id!r}")
            if self._direct_layers:
                self._check_direct_blocks(requests)
            self._check_transfer_blocks(remote_engine_id, remote_metadata, requests)
        except Exception as exc:
            return {}, exc
        return super()._submit_transfer_group(remote_engine_id, remote_metadata, requests, selection_index_offset)

    def _check_transfer_blocks(
        self, remote_engine_id: str, remote_metadata: MooncakeTransferMetadataGroups, requests: dict[str, ReqMeta]
    ) -> None:
        layouts = set()
        states = set()
        for rank, pairs in self.remote_layer_index_pairs[remote_engine_id].items():
            peer = remote_metadata.metadata_by_pp_rank[rank]
            for local, remote in pairs:
                group_id = self.group_indices[local]
                group = self.kv_cache_config.kv_cache_groups[group_id]
                peer_group = peer.group_indices[remote]
                if group.host_resident or group.role == "hisparse_indexer" or local in self._compact_draft_layers:
                    local_scale = self.block_size_scales[local][0]
                    page_size = self.layer_block_sizes[local] // local_scale
                    remote_scale = peer.block_size_scales[remote][0]
                    layouts.add((group_id, peer_group, page_size, local_scale, remote_scale, peer.num_blocks))
                elif self._qsa_native_pages:
                    params = group.manager_config.params
                    if issubclass(group.manager_cls, CircularBufferManager):
                        states.add((group_id, peer_group, None, peer.num_blocks))
                    elif isinstance(params, MambaManager.Params):
                        states.add((group_id, peer_group, params.num_speculative_blocks, peer.num_blocks))
        for local, remote, page_size, local_scale, remote_scale, remote_limit in layouts:
            for request_id, req in requests.items():
                required = cdiv(min(req.local_num_prompt_tokens, req.remote_num_prompt_tokens), page_size)
                cached = req.num_computed_tokens // page_size
                local_end = cached + len(req.local_block_ids[local]) * local_scale
                remote_end = len(req.remote_block_ids[remote]) * remote_scale
                if min(local_end, remote_end) < required:
                    raise ValueError(f"HiSparse block tables do not cover request {request_id!r}, group {local}")
                if self._qsa_native_pages:
                    # P can start within a packed block. D must start at a
                    # fresh manager block, even for a multi-page Indexer/MTP.
                    start, offset = divmod(req.num_computed_tokens, page_size * local_scale)
                    if offset:
                        raise ValueError(f"Unaligned QSA Pull prefix for request {request_id!r}, group {local}")
                    local_ids = req.local_block_ids[local][: cdiv(required - cached, local_scale)]
                    remote_ids = req.remote_block_ids[remote][cached // remote_scale : cdiv(required, remote_scale)]
                    self._check_native_blocks(request_id, req, local, start, local_ids, remote_ids, remote_limit)
        for local, remote, scratch, remote_limit in states:
            for request_id, req in requests.items():
                # Raw keys use one ring. GDN publishes the last checkpoint
                # after stripping P's scratch, regardless of P/D block sizes.
                dst, src = req.local_block_ids[local], req.remote_block_ids[remote]
                tail = (scratch or 0) + 1
                if len(dst) < tail or not src or (scratch is None and (len(dst) != 1 or len(src) != 1)):
                    raise ValueError(f"Invalid QSA Pull state table for request {request_id!r}, group {local}")
                start = len(req.local_full_block_ids[local]) - tail
                self._check_native_blocks(request_id, req, local, start, [dst[-tail]], [src[-1]], remote_limit)

    def _check_native_blocks(
        self,
        request_id: str,
        req: ReqMeta,
        group: int,
        start: int,
        local_ids: Sequence[int],
        remote_ids: Sequence[int],
        remote_limit: int,
    ) -> None:
        # BlockPool reserves manager ID 0. Check before expanding pages or
        # scheduling any READ, including reads on a different producer stage.
        local_limit = (
            self.kv_cache_config.hisparse_host_num_blocks
            if self.kv_cache_config.kv_cache_groups[group].host_resident
            else self.local_metadata.num_blocks
        )
        assert local_limit is not None
        if any(not 0 < i < local_limit for i in local_ids) or any(not 0 < i < remote_limit for i in remote_ids):
            raise ValueError(f"Invalid QSA Pull block ID for request {request_id!r}, group {group}")
        # The scheduler sends both the unhashed destinations and the full
        # table. Never let a mismatched suffix write through a shared hit.
        full = req.local_full_block_ids[group]
        if (
            start < 0
            or full[start : start + len(local_ids)] != local_ids
            or (start and not set(local_ids).isdisjoint(full[:start]))
        ):
            raise ValueError(f"Unsafe QSA Pull destination for request {request_id!r}, group {group}")

    @override
    def _build_remote_transfer_layout(self, remote_metadata: MooncakeTransferMetadataGroups):
        if remote_metadata.pcp_size != 1 or remote_metadata.dcp_size != 1:
            raise ValueError("QSA HiSparse Pull requires P PCP=1 and DCP=1")
        if self._quantized_qsa and (self.dcp_size != 1 or remote_metadata.tp_size != self.tp_size):
            raise ValueError("Quantized QSA HiSparse Pull requires matching P/D TP and D DCP=1")
        small, large = sorted((self.tp_size, remote_metadata.tp_size))
        if small <= 0 or large % small:
            raise ValueError("QSA HiSparse Pull requires an integer P/D TP ratio")
        if small != large and self.num_key_value_heads and small % self.num_key_value_heads:
            raise ValueError("QSA HiSparse Pull requires one KV head per rank for unequal TP")
        layout = super()._build_remote_transfer_layout(remote_metadata)
        _, layer_pairs_by_pp_rank = layout
        self._check_host_page_sizes(remote_metadata, layer_pairs_by_pp_rank)
        for rank, pairs in layer_pairs_by_pp_rank.items():
            peer = remote_metadata.metadata_by_pp_rank[rank]
            for local, remote in pairs:
                spec = self.kv_cache_specs[self.spec_indices[local]]
                if _is_compressed_indexer(spec) and spec.dtype in (torch.uint8, torch.int8):
                    self._check_qsa_indexer_pages(spec, local, remote, peer)
                if local in self._compact_draft_layers:
                    self._check_compact_draft_pages(local, remote, peer)
        return layout

    def _check_qsa_indexer_pages(
        self,
        spec: MLAAttentionSpec,
        local: int,
        remote: int,
        peer: MooncakePPTransferMetadata,
    ) -> None:
        # Both A5 formats use four scale bytes per state (FP32 or four E8M0).
        # A mismatched FP8 code plane can look like two valid packed C4 pages
        # and make the code and scale addresses refer to different D blocks.
        local_scale = self.block_size_scales[local][0]
        states, remainder = divmod(spec.block_size, local_scale * spec.tokens_per_state)
        scale_bytes = torch.float32.itemsize
        sizes = (
            [states * spec.head_size]
            if spec.dtype == torch.int8
            else [states * (spec.head_size - scale_bytes), states * scale_bytes]
        )
        remote_scales = peer.block_size_scales[remote]
        strides = peer.block_strides[remote]
        if (
            remainder
            or not states
            or list(peer.block_lens[remote]) != sizes
            or len(remote_scales) != len(sizes)
            or remote_scales[0] <= 0
            or any(scale != remote_scales[0] for scale in remote_scales)
            or peer.layer_block_sizes[remote] != states * spec.tokens_per_state * remote_scales[0]
            or len(strides) != len(sizes)
            or any(stride < size for stride, size in zip(strides, sizes, strict=True))
        ):
            raise ValueError("QSA HiSparse Pull Indexer producer components do not match the target format")

    def _check_compact_draft_pages(self, local: int, remote: int, peer: MooncakePPTransferMetadata) -> None:
        # P and D use independent manager block sizes. Mooncake expands each
        # block ID with its first plane's scale, so K and V must agree on each
        # endpoint. Their byte strides may differ, including D's slot padding.
        spec = self.kv_cache_specs[self.spec_indices[local]]
        group = self.kv_cache_config.kv_cache_groups[self.group_indices[local]]
        if (
            not issubclass(group.manager_cls, FullAttentionManager)
            or not isinstance(spec, AttentionSpec)
            or isinstance(spec, MLAAttentionSpec)
            or spec.dtype != torch.bfloat16
        ):
            raise ValueError("QSA HiSparse Pull requires dense BF16 MTP pages")
        shape = (spec.num_kv_heads, GBSA_PAGE_SIZE, spec.head_size)
        size = spec.num_kv_heads * GBSA_PAGE_SIZE * spec.head_size * spec.dtype.itemsize
        for layout, index in ((self.local_metadata, local), (peer, remote)):
            count, remainder = divmod(layout.layer_block_sizes[index], GBSA_PAGE_SIZE)
            if (
                remainder
                or count <= 0
                or list(layout.block_size_scales[index]) != [count, count]
                or [tuple(s) for s in layout.block_shapes[index]] != [shape, shape]
                or list(layout.block_lens[index]) != [size, size]
                or len(layout.block_strides[index]) != 2
                or any(stride < size for stride in layout.block_strides[index])
            ):
                raise ValueError(f"QSA HiSparse Pull requires matching BF16 MTP pages for {self.layer_names[local]!r}")

    @override
    def _host_pull_components(
        self,
        spec: AttentionSpec,
        local_index: int,
        remote_index: int,
        bases: Sequence[int],
        remote_metadata: MooncakePPTransferMetadata,
    ) -> tuple[int, list[_MLAComponent]]:
        """Read separate HND or NHD K and V pages into one token-major Host page."""
        page_bytes = self.block_lens[local_index][0]
        host_stride = self.block_strides[local_index][0]
        name = self.layer_names[local_index]
        shape = (
            (spec.block_size, spec.num_kv_heads, spec.head_size)
            if name in getattr(remote_metadata, "nhd_layers", ())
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

    @override
    def _host_source_page_size(self, local_index: int) -> int:
        if not self._quantized_qsa or local_index not in self._quantized_qsa:
            return super()._host_source_page_size(local_index)
        block_size = self.kv_cache_config.kv_cache_groups[self.group_indices[local_index]].block_size
        scale = self.block_size_scales[local_index][0]
        if scale <= 0 or block_size % scale:
            raise ValueError("Quantized QSA HiSparse Pull requires whole Host pages per local block")
        return block_size // scale

    def _quantized_qsa_components(
        self,
        kv_format: QSAKVCacheFormat,
        spec: AttentionSpec,
        tokens: int,
        local_index: int,
        remote_index: int,
        bases: Sequence[int],
        remote_metadata: MooncakePPTransferMetadata,
    ) -> tuple[int, list[_MLAComponent]]:
        """Describe the producer planes needed by the rank-local QSA Host layout."""
        if len(self.kv_caches_base_addr[local_index]) != 1:
            raise ValueError("Quantized QSA HiSparse Pull requires one Host Source tensor")

        remote_scales = remote_metadata.block_size_scales[remote_index]
        if tokens != GBSA_PAGE_SIZE:
            raise ValueError(f"Quantized QSA HiSparse Pull requires {GBSA_PAGE_SIZE}-token physical K/V pages")
        heads, dim = spec.num_kv_heads, spec.head_size
        native = local_index in self._qsa_native_pages
        if native and heads != 1:
            # Only a single KV head lets us copy HND planes directly into NHD pages.
            raise ValueError("Native QSA Pull requires one KV head per rank for byte-equivalent HND and NHD pages")
        if native and (not kv_format.is_mx or dim != MXFP8_HEAD_DIM):
            raise ValueError(f"Native QSA HiSparse Pull requires MXFP8 or MXFP4 pages with head size {MXFP8_HEAD_DIM}")
        if kv_format is QSAKVCacheFormat.MXFP4_C4 and not native:
            raise ValueError("MXFP4 HiSparse Pull requires native QSA pages")
        k_scale_bytes = qsa_c8_key_scale_bytes(kv_format, dim)
        row_bytes = qsa_c8_row_width(kv_format, heads, dim)
        if (
            self.block_lens[local_index] != [tokens * row_bytes]
            or self.block_strides[local_index][0] < tokens * row_bytes
        ):
            raise ValueError("Quantized QSA HiSparse Pull Host page does not match the packed row layout")

        kv_width = dim // MXFP4_VALUES_PER_BYTE if kv_format is QSAKVCacheFormat.MXFP4_C4 else dim
        nhd = self.layer_names[local_index] in getattr(remote_metadata, "nhd_layers", ())
        axes = (tokens, heads) if nhd else (heads, tokens)
        kv_shape = (*axes, kv_width)
        expected_shapes: list[tuple[int, ...]] = [kv_shape, kv_shape]
        # Only native MX pages consume the V-scale bank. The token-major
        # resolver uses calibrated V scales from the layer instead.
        widths = [heads * kv_width, heads * kv_width, heads * k_scale_bytes]
        expected_lens = [tokens * width for width in widths]
        if kv_format is QSAKVCacheFormat.INT8_C8:
            # Current P advertises FP32 K scales as HND with a singleton last axis.
            # Older producers omitted the final axis and have the same byte layout.
            expected_shapes.append((heads, tokens, 1))
        else:
            v_axes = (MX_V_SCALE_TILES, heads) if nhd else (heads, MX_V_SCALE_TILES)
            expected_shapes.extend(((*axes, k_scale_bytes), (*v_axes, dim * MX_SCALE_PACK_SIZE)))
            v_scale_bytes = heads * MX_V_SCALE_TILES * dim * MX_SCALE_PACK_SIZE
            expected_lens.append(v_scale_bytes)
            if native:
                widths.append(v_scale_bytes // tokens)

        shapes = [tuple(shape) for shape in remote_metadata.block_shapes[remote_index]]
        if kv_format is QSAKVCacheFormat.INT8_C8 and shapes[2:] == [(heads, tokens)]:
            shapes[-1] = expected_shapes[-1]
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
            raise ValueError("Quantized QSA HiSparse Pull producer components do not match the target format")

        components = []
        offset = 0
        for plane, width in enumerate(widths):
            # INT8 keeps FP32 K scales in HND even when K/V are token-major.
            token_major = nhd and (kv_format.is_mx or plane < 2)
            region = _BlockRegion(bases[plane], strides[plane])
            components.append(_MLAComponent(region, width, offset, heads, token_major))
            offset += width // heads
        return row_bytes, components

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
        packed: dict[int, _PackedPage] = {}
        ordinary = {}
        for pair, entries in transfer_entries_by_layer.items():
            local_index, remote_index = pair
            if self._quantized_qsa and local_index in self._quantized_qsa:
                if remote_tp_rank != self.tp_rank:
                    raise ValueError("Quantized QSA HiSparse Pull requires the matching producer TP rank")
                if not isinstance(spec, AttentionSpec):
                    raise ValueError("Quantized QSA Pull requires an attention layer")
                self._append_quantized_reads(
                    self._quantized_qsa[local_index],
                    spec,
                    local_index,
                    remote_index,
                    peer.kv_caches_base_addr[remote_index],
                    remote_metadata,
                    entries,
                    src_list,
                    dst_list,
                    length_list,
                    packed,
                )
            elif _is_compressed_indexer(spec) and (
                spec.dtype == torch.uint8 or self.block_size_scales[local_index][0] > 1
            ):
                self._append_indexer_reads(
                    spec,
                    local_index,
                    remote_index,
                    peer.kv_caches_base_addr[remote_index],
                    remote_metadata,
                    entries,
                    src_list,
                    dst_list,
                    length_list,
                )
            else:
                ordinary[pair] = entries
        finish = None
        if ordinary:
            finish = super()._append_spec_transfer_addresses(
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
        if not packed:
            return finish

        def finish_rows() -> None:
            if finish is not None:
                finish()
            _pack_c8_rows(packed)

        return finish_rows

    def _append_indexer_reads(
        self, spec, local_index, remote_index, remote_bases, remote_metadata, entries, src_list, dst_list, length_list
    ) -> None:
        local_bases = self.kv_caches_base_addr[local_index]
        sizes = remote_metadata.block_lens[remote_index]
        # Core keeps other layers between manager blocks and distributes
        # any padding evenly across the kernel pages within each block.
        packet = len(local_bases) == 1
        pitch = spec.page_size_bytes // self.block_size_scales[local_index][0] if packet else None
        if packet and spec.dtype == torch.uint8:
            # P exposes two planes. QLI stores K followed by scales in each D page.
            local_bases = [local_bases[0], local_bases[0] + sizes[0]]
        for plane, (base, source, size) in enumerate(zip(local_bases, remote_bases, sizes, strict=True)):
            region = _BlockRegion(source, remote_metadata.block_strides[remote_index][plane])
            page_bytes = sum(sizes) if packet else size
            length = size
            if spec.dtype == torch.int8:
                # Both endpoints pack K and FP16 scales contiguously. Leave the
                # unused half of the FP32 scale reservation at the end untouched.
                states, remainder = divmod(size, spec.head_size)
                if remainder or not states or spec.head_size <= INT8_C8_SCALE_BYTES:
                    raise ValueError("Invalid QSA INT8 Indexer page")
                length = states * (spec.head_size - INT8_C8_SCALE_BYTES + torch.float16.itemsize)
            # Mooncake READ takes local destinations before remote sources.
            for _, local_ids, remote_ids in entries:
                src = region.block_addrs(as_uint64_transfer_array(remote_ids))
                dst = _packed_indexer_addresses(
                    local_ids, base, self, local_index, page_bytes, 0 if packet else plane, pitch
                )
                if self._qsa_native_pages:
                    dst, src, lengths = _packed_indexer_ranges(dst, src, length)
                else:
                    lengths = np.full(len(local_ids), length, dtype=np.uint64)
                src_list.append(dst)
                dst_list.append(src)
                length_list.append(lengths)

    def _append_quantized_reads(
        self,
        fmt,
        spec,
        local_index,
        remote_index,
        remote_bases,
        remote_metadata,
        entries,
        local_chunks,
        remote_chunks,
        length_chunks,
        packed,
    ) -> None:
        tokens = self._host_source_page_size(local_index)
        row_bytes, components = self._quantized_qsa_components(
            fmt, spec, tokens, local_index, remote_index, remote_bases, remote_metadata
        )
        host_blocks = self.kv_cache_config.hisparse_host_num_blocks
        assert host_blocks is not None
        local_pages = host_blocks * self.block_size_scales[local_index][0]
        remote_pages = remote_metadata.num_blocks * remote_metadata.block_size_scales[remote_index][0]
        local = _BlockRegion(self.kv_caches_base_addr[local_index][0], self.block_strides[local_index][0])
        if self._direct_layers:
            target = self._direct_layers[local_index]
            local, local_pages = target.pages, target.capacity
        pairs: dict[int, int] = {}
        for request_id, local_blocks, remote_blocks in entries:
            if len(local_blocks) != len(remote_blocks):
                raise ValueError(f"HiSparse block count mismatch for {request_id!r}, {self.layer_names[local_index]!r}")
            for dst, src in zip(local_blocks, remote_blocks, strict=True):
                if not (0 <= dst < local_pages and 0 <= src < remote_pages):
                    raise ValueError("Quantized QSA HiSparse Pull block ID is outside the advertised page pool")
                if pairs.setdefault(dst, src) != src:
                    raise ValueError(f"HiSparse Host block {dst} has conflicting sources")
        if not pairs:
            return
        if local_index in self._qsa_native_pages:
            destinations, sources, sizes = _native_qsa_reads(pairs, local, components, tokens)
            local_chunks.append(destinations)
            remote_chunks.append(sources)
            length_chunks.append(sizes)
            return
        layout = _PackedPage(tokens * row_bytes, tokens, components)
        local_dsts, remote_srcs, lengths = [], [], []
        for dst, src in pairs.items():
            page = local.block_addr(dst)
            for component in components:
                local_dsts.append(page + tokens * component.num_heads * component.host_row_offset_bytes)
                remote_srcs.append(component.region.block_addr(src))
                lengths.append(tokens * component.bytes_per_token)
            packed[page] = layout
        local_chunks.append(as_uint64_transfer_array(local_dsts))
        remote_chunks.append(as_uint64_transfer_array(remote_srcs))
        length_chunks.append(as_uint64_transfer_array(lengths))
