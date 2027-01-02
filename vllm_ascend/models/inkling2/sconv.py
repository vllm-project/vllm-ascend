# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import torch
from torch.nn import functional as F
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.models.inkling.nvidia.sconv_swa_attn import InklingConvState, InklingSconvBackend
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backend import AttentionMetadata, AttentionMetadataBuilder
from vllm.v1.kv_cache_interface import AttentionSpec, compute_layer_kv_cache_shape_bytes
from vllm.v1.kv_cache_layout import KVCacheLayout


@dataclass
class ConvMetadata(AttentionMetadata):
    block_table: torch.Tensor
    slot_mapping: torch.Tensor


class ConvMetadataBuilder(AttentionMetadataBuilder[ConvMetadata]):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        return ConvMetadata(common_attn_metadata.block_table_tensor, common_attn_metadata.slot_mapping)


class AscendInklingSconvBackend(InklingSconvBackend):
    @staticmethod
    def get_builder_cls():
        return ConvMetadataBuilder

    @staticmethod
    def get_runtime_shapes_and_dtypes(
        spec: AttentionSpec,
        num_blocks: int,
        layout: KVCacheLayout = KVCacheLayout.LBNHC,
        kernel_block_size: int | None = None,
    ) -> tuple[tuple[tuple[int, ...], ...], tuple[torch.dtype, ...]]:
        # The four streams share one [block, head, token, channel] view.
        del layout
        blocks, heads, tokens, content_bytes = compute_layer_kv_cache_shape_bytes(spec, num_blocks, kernel_block_size)
        return ((blocks, heads, tokens, content_bytes // get_dtype_size(spec.dtype)),), (spec.dtype,)


class AscendInklingConvState(InklingConvState):
    binds_materialized_kv_cache = True

    def get_attn_backend(self):
        return AscendInklingSconvBackend

    def bind_kv_cache(self, kv_cache: torch.Tensor | tuple[torch.Tensor, ...]) -> None:
        if isinstance(kv_cache, tuple) and len(kv_cache) == 1:
            kv_cache = kv_cache[0]
        self.kv_cache = kv_cache


# Same order as InklingConvState.stream_ranges.
STREAMS = ("attn.k_sconv", "attn.v_sconv", "attention_output", "moe_output")


def batch_write_indices(mappings, num_tokens):
    unique = list(dict.fromkeys(mappings))
    slots = torch.stack([mapping[:num_tokens] for mapping in unique])
    valid = slots >= 0
    groups, rows = torch.where(valid)
    counts = valid.sum(dim=1).tolist()
    active = rows.split(counts)
    targets = slots[groups, rows].split(counts)
    filtered = dict(zip(unique, zip(active, targets, strict=True), strict=True))

    @cache
    def indices(mapping, block_size):
        active, slots = filtered[mapping]
        return active, slots // block_size, slots % block_size

    return indices


def request_read_indices(request, offset):
    """Share page lookups only within this request and forward pass."""

    @cache
    def indices(table, block_size, first):
        pos = torch.arange(first, offset, device=table.device)
        return table[request, pos // block_size], pos % block_size

    return indices


@dataclass
class Batch:
    requests: list[tuple[slice, int, Callable]]
    write_indices: Callable
    seq_idx: torch.Tensor | None = None
    query_start: torch.Tensor | None = None


@eager_break_during_capture
def prepare_batch(names, positions, use_paged_conv):
    # Keep page indices on the live forward context. A captured graph can
    # replay with different request boundaries and physical pages each step.
    ctx = get_forward_context()
    meta = ctx.attn_metadata
    md = meta.get(names[0]) if meta else None
    if md is None:
        ctx.additional_kwargs["inkling2_batch"] = None
        return  # Memory profiling has no bound caches.

    requests = []
    start = 0
    for request, end in enumerate(md.actual_seq_lengths_q):
        end = min(end, md.num_actual_tokens)
        if end > start:
            offset = md.seq_lens_list[request] - (end - start)
            requests.append((slice(start, end), offset, request_read_indices(request, offset)))
            start = end

    mappings = [meta[name].slot_mapping for name in names]
    batch = Batch(requests, batch_write_indices(mappings, md.num_actual_tokens))
    if use_paged_conv:
        boundaries = md.query_start_loc
        rows = torch.arange(len(positions), device=positions.device, dtype=boundaries.dtype)
        seq_idx = torch.searchsorted(boundaries[1:], rows, right=True)
        batch.query_start = boundaries[seq_idx]
        batch.seq_idx = seq_idx.masked_fill_(rows >= md.num_actual_tokens, -1).int()
    ctx.additional_kwargs["inkling2_batch"] = batch


@dataclass
class VisitCache:
    owner: Attention
    state: AscendInklingConvState
    positions: torch.Tensor

    def conv(self, x, weight, name, dynamic=None):
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        self._conv_into(x, weight, name, dynamic, out)
        return out

    @eager_break_during_capture
    def _conv_into(self, x, weight, name, dynamic, out):
        ctx = get_forward_context()
        batch = ctx.additional_kwargs["inkling2_batch"]
        state = self.state
        begin, width = state.stream_ranges[STREAMS.index(name)]
        if batch is None:
            out.copy_(short_conv(x, weight, width, dynamic))
            return

        md = ctx.attn_metadata[state.prefix]
        if batch.seq_idx is not None:
            from vllm_ascend.ops.triton.inkling2_short_conv import paged_short_conv

            paged_short_conv(
                x,
                weight,
                state.kv_cache,
                self.positions,
                md.block_table,
                batch.seq_idx,
                md.slot_mapping,
                batch.query_start,
                begin,
                width,
                out,
                dynamic,
            )
            return

        # The fallback only gathers this stream's W-1 preceding rows.
        target = state.kv_cache[..., begin : begin + width]
        taps = state.sliding_window
        out.zero_()
        for rows, offset, read_indices in batch.requests:
            prefix = None
            if offset and taps > 1:
                blocks, cols = read_indices(md.block_table, state.cache_block_size, max(0, offset - taps + 1))
                prefix = target[blocks, :, cols].flatten(1)
            delta = dynamic[rows] if dynamic is not None else None
            out[rows].copy_(short_conv(x[rows], weight, width, delta, prefix))

        active, blocks, cols = batch.write_indices(md.slot_mapping, state.cache_block_size)
        target[blocks, :, cols] = x.view(len(x), state.num_kv_heads, width)[active]


def short_conv(x, weight, width, dynamic=None, prefix=None):
    """Convolve one request in native tap order without expanding a [T, W, C] history."""
    taps = weight.shape[0 if dynamic is not None else 1]
    if prefix is None:
        prefix = x.new_zeros(taps - 1, x.shape[-1])
    elif len(prefix) < taps - 1:
        prefix = F.pad(prefix, (0, 0, taps - 1 - len(prefix), 0))
    history = torch.cat((prefix, x)).float()
    total = x.float()
    weight = weight.float()
    if dynamic is None:
        for i in range(taps):
            total = total + history[i : i + len(x)] * weight[:, i]
        return (total / math.sqrt(taps + 1)).to(x.dtype)

    dynamic = dynamic.view(len(x), -1, taps)
    for lag in range(taps):
        tap = weight[lag] + dynamic[:, :, lag].float().repeat_interleave(width, -1)
        start = taps - 1 - lag
        total = total + tap * history[start : start + len(x)]
    return (total / math.sqrt(2 * taps + 1)).to(x.dtype)


def kv_conv(x, source, weights, prefix, cache):
    if prefix + ".weight" in weights:
        return cache.conv(x, weights[prefix + ".weight"][:, 0], prefix)
    dynamic = F.linear(source, weights[prefix + ".weight_proj"])
    return cache.conv(x, weights[prefix + ".static_w"], prefix, dynamic)
