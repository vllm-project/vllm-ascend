# SPDX-License-Identifier: Apache-2.0
"""Map two unsharded V2 block tables through their common logical row interval."""

from collections.abc import Sequence
from typing import NamedTuple

from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheGroup

from .metadata import MooncakePPTransferMetadata, MooncakeTransferMetadata, ReqMeta


class PageSpan(NamedTuple):
    src_block: int
    src_offset: int
    dst_block: int
    dst_offset: int
    rows: int


# Whole pages keep V2's list of (request, local IDs, remote IDs). Row mappings
# are indexed by request within the same per-layer rank bucket.
LayerEntries = list[tuple[str, list[int], list[int]]] | dict[str, list[PageSpan]]
SpanCache = dict[tuple[int, int, int, int, int], list[PageSpan]]


def map_blocks(
    local: MooncakeTransferMetadata,
    peer: MooncakePPTransferMetadata,
    pair: tuple[int, int],
    request: ReqMeta,
    groups: Sequence[KVCacheGroup],
    cache: SpanCache,
) -> list[PageSpan]:
    """Reuse the same spans for layers sharing the request's page tables."""
    li, ri = pair
    info = local.kv_page_info[local.layer_names[li]]
    lg, rg = local.group_indices[li], peer.group_indices[ri]
    key = (lg, rg, local.block_shapes[li][0][0], peer.block_shapes[ri][0][0], info.tokens_per_row)
    if key not in cache:
        cache[key] = map_page_spans(
            local, peer, pair, request, windowed=issubclass(groups[lg].manager_cls, SlidingWindowManager)
        )
    return cache[key]


def map_page_spans(
    local: MooncakeTransferMetadata,
    peer: MooncakePPTransferMetadata,
    pair: tuple[int, int],
    request: ReqMeta,
    *,
    windowed: bool,
) -> list[PageSpan]:
    """Intersect prefix hits, sliding-window suffixes and the completed P rows.

    Page strides are deliberately absent. A span addresses logical rows in
    each component and the transfer code applies that component's byte stride.
    """
    li, ri = pair
    lg, rg = local.group_indices[li], peer.group_indices[ri]
    if not 0 <= lg < len(request.local_full_block_ids) or not 0 <= rg < len(request.remote_block_ids):
        raise ValueError("No KV block table for the negotiated groups")
    dst, src = request.local_block_ids[lg], request.remote_block_ids[rg]
    if not dst:
        return []
    ratio = local.kv_page_info[local.layer_names[li]].tokens_per_row
    dl, sl = local.block_shapes[li][0][0], peer.block_shapes[ri][0][0]
    prompt = request.remote_num_prompt_tokens
    dst_start = (len(request.local_full_block_ids[lg]) - len(dst)) * dl
    published = (prompt + sl * ratio - 1) // (sl * ratio)
    src_start = max(0, published - len(src)) * sl if windowed else 0
    if dst_start < 0 or prompt < request.num_computed_tokens + request.num_external_tokens or not src:
        raise ValueError("Invalid KV page table or missing producer pages")
    # Only completed compression groups have a materialized row.
    stop = (request.num_computed_tokens + request.num_external_tokens) // ratio
    start = max(dst_start, src_start, request.num_computed_tokens // ratio)
    if stop > src_start + len(src) * sl or stop > dst_start + len(dst) * dl:
        raise ValueError("KV page tables do not cover the requested rows")
    if start >= stop and stop > request.num_computed_tokens // ratio:
        raise ValueError("No overlapping KV pages")
    spans = []
    while start < stop:
        si, so = divmod(start - src_start, sl)
        di, do = divmod(start - dst_start, dl)
        count = min(sl - so, dl - do, stop - start)
        if not 0 <= src[si] < peer.num_blocks or not 0 <= dst[di] < local.num_blocks:
            raise ValueError("KV physical page ID is out of bounds")
        # Sliding windows use page zero for nonresident padding on either peer.
        if not windowed or (src[si] and dst[di]):
            spans.append(PageSpan(src[si], so, dst[di], do, count))
        start += count
    return spans
