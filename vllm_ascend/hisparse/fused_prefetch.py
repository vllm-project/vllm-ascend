# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eligibility and buffer ownership for the local GLM follower prefetch."""

import math
from dataclasses import dataclass

import torch

from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

_GROUP_SIZE = 4
_MAX_DECODE_REQUESTS = 32
# The packed QSFA tiling and compact prefetch count buffer both support 1024 rows.
_MAX_DECODE_ROWS = 1024
_TOPK = 2048
# The 950 MIX kernel assigns four 1:2 AIC/AIV groups to H2D.
PREFETCH_CUBE_GROUPS = 4


def model_supported(config) -> bool:
    architectures = getattr(config, "architectures", None)
    return getattr(config, "model_type", None) == "glm_moe_dsa" and (
        not architectures or "GlmMoeDsaForCausalLM" in architectures
    )


def decode_supported(metadata, query: torch.Tensor, logical: torch.Tensor, *, max_query_len: int) -> bool:
    rows = metadata.num_decode_tokens
    # MTP verification appends query rows per request. On FULL graph capture,
    # the bucket can include padding that the resolver masks on replay.
    row_limit = min(_MAX_DECODE_ROWS, _MAX_DECODE_REQUESTS * max_query_len)
    return (
        metadata.num_prefills == 0
        and 1 <= metadata.num_decodes <= min(rows, _MAX_DECODE_REQUESTS)
        and 1 <= metadata.max_query_len <= max_query_len
        and 1 <= rows <= row_limit
        and query.dtype == torch.bfloat16
        and query.ndim == 3
        and query.size(0) >= rows
        and 1 <= query.size(1) <= 64
        and query.size(2) == 512
        and logical.ndim == 2
        and logical.shape[0] >= rows
        and logical.shape[1] == _TOPK
    )


def disjoint_pages(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Prove disjointness of strided page lanes, including interleaved HMA allocations."""
    if left.device != right.device:
        return False
    spans = []
    for tensor in (left, right):
        if (
            tensor.ndim != 3
            or min(tensor.shape) <= 0
            or tensor.stride(2) != 1
            or tensor.stride(1) != tensor.size(2)
            or tensor.stride(0) < tensor.size(1) * tensor.size(2)
        ):
            return False
        stride = tensor.stride(0) * tensor.element_size()
        page = tensor.size(1) * tensor.size(2) * tensor.element_size()
        start = tensor.data_ptr()
        spans.append((start, start + (tensor.size(0) - 1) * stride + page, stride, page))
    (a, a_end, a_stride, a_page), (b, b_end, b_stride, b_page) = spans
    if a_end <= b or b_end <= a:
        return True
    period = math.gcd(a_stride, b_stride)
    offset = (b - a) % period
    return a_page <= offset and offset + b_page <= period


def same_view(left: torch.Tensor, right: torch.Tensor) -> bool:
    return (
        left.device == right.device
        and left.dtype == right.dtype
        and left.shape == right.shape
        and left.stride() == right.stride()
        and left.data_ptr() == right.data_ptr()
    )


def group_supported(group) -> bool:
    handles = group.caches
    if len(handles) != _GROUP_SIZE or any(cache.draft_layer for cache in handles):
        return False
    runtime_group = handles[0].runtime.index_group
    if [cache.runtime for cache in handles] != [runtime_group.leader, *runtime_group.followers]:
        return False
    for reader, target in zip(handles, handles[1:]):
        hot = target.runtime.hot.cache
        if (
            hot.dtype != torch.float8_e4m3fn
            or hot.ndim != 3
            or hot.size(2) != C8_ROW_BYTES
            or not disjoint_pages(reader.runtime.hot.cache, hot)
            or (reader.view is None and reader.block_table is not None)
            or (reader.view is not None and not disjoint_pages(reader.view.cache, hot))
        ):
            return False
    return True


def compact_plan(physical: torch.Tensor, shared):
    """Match the actual slice returned by Core, including its native decode row offset."""
    parent = shared.physical_topk_indices
    if physical.ndim != 2 or parent.ndim != 2 or parent.stride(0) <= 0:
        return None
    first, remainder = divmod(physical.storage_offset() - parent.storage_offset(), parent.stride(0))
    stop = first + physical.size(0)
    if remainder or first < 0 or stop > parent.size(0) or not same_view(physical, parent[first:stop]):
        return None
    return (
        shared.swap_host_physical_rows[first:stop],
        shared.swap_device_physical_rows[first:stop],
        shared.swap_counts[first:stop],
    )


@dataclass
class CompletedPrefetch:
    """Views actually passed to a submitted fused kernel, scoped to one follower."""

    tensors: tuple[torch.Tensor, ...]
    stream: torch.Stream

    def wait(self) -> None:
        consumer = torch.accelerator.current_stream()
        if consumer != self.stream:
            consumer.wait_stream(self.stream)

    def matches(self, tensors: tuple[torch.Tensor, ...]) -> bool:
        return len(self.tensors) == len(tensors) and all(same_view(a, b) for a, b in zip(self.tensors, tensors))
