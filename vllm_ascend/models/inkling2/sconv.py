# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from dataclasses import dataclass
from functools import cache

import torch
from torch.nn import functional as F
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.forward_context import get_forward_context
from vllm.models.inkling.nvidia.sconv_swa_attn import InklingConvState, InklingSconvBackend
from vllm.v1.attention.backend import AttentionMetadata, AttentionMetadataBuilder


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
    supports_unified_kv_cache = True
    # The four streams share one upstream [block, head, token, channel] view.
    uses_upstream_cache_view = True

    @staticmethod
    def get_builder_cls():
        return ConvMetadataBuilder


class AscendInklingConvState(InklingConvState):
    def get_attn_backend(self):
        return AscendInklingSconvBackend


# Same order as InklingConvState.stream_ranges.
STREAMS = ("attn.k_sconv", "attn.v_sconv", "attention_output", "moe_output")


def request_write_indices(mappings, start, end):
    unique = list(dict.fromkeys(mappings))
    slots = torch.stack([mapping[start:end] for mapping in unique])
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


class SplitVisitCache(dict):
    """Attention and short convolution each address their own manager's pages."""

    def __init__(self, owner, md, state, conv_md, read_indices, indices, offset, *, prefix=None):
        super().__init__()
        self.state = state
        self.attention = owner.kv_cache if md is not None else None
        self.attention_prefix = None
        if md is None:
            return
        if owner.impl.use_bnsd_kv_cache:
            # Keep token-major views so reads and writes use the same slot arithmetic.
            self.attention = tuple(tensor.transpose(1, 2) for tensor in self.attention)
        key = self.attention[0]
        self.kv_indices = indices(md.slot_mapping, key.shape[1])
        self.conv_indices = indices(conv_md.slot_mapping, state.cache_block_size)
        if offset:
            window = owner.sliding_window
            first = max(0, offset - window + 1) if window is not None else 0
            self.attention_prefix = (md.block_tables, read_indices, first)
            if prefix is None:
                self.load_attention_prefix()

            taps = state.sliding_window - 1
            count = min(offset, taps)
            if count:
                blocks, offsets = read_indices(conv_md.block_table, state.cache_block_size, offset - count)
                previous = state.kv_cache[blocks, :, offsets]
                if prefix is not None:
                    prefix[-count:].copy_(previous)
                    return
                for name, (begin, width) in zip(STREAMS, state.stream_ranges, strict=True):
                    rows = previous[..., begin : begin + width].flatten(1)
                    self[name] = rows if count == taps else F.pad(rows, (0, 0, taps - count, 0))

    def load_attention_prefix(self):
        if self.attention_prefix is not None:
            table, read_indices, first = self.attention_prefix
            key, value = self.attention
            blocks, offsets = read_indices(table, key.shape[1], first)
            self["key"] = key[blocks, offsets]
            self["value"] = value[blocks, offsets]

    def release_attention_prefix(self):
        """Drop temporary gathered K/V after the attention output is materialized."""
        self.pop("key", None)
        self.pop("value", None)
        self.attention_prefix = None

    def write_kv(self, k, v):
        if self.attention is not None:
            active, blocks, offsets = self.kv_indices
            for cache, rows in zip(self.attention, (k, v), strict=True):
                cache[blocks, offsets] = rows[active]

    def write_conv(self, name, x):
        if self.attention is not None:
            active, blocks, offsets = self.conv_indices
            begin, width = self.state.stream_ranges[STREAMS.index(name)]
            cache = self.state.kv_cache[..., begin : begin + width]
            rows = x.reshape(len(x), self.state.num_kv_heads, width)
            cache[blocks, :, offsets] = rows[active]


class GraphVisitCache:
    """Gather live prefixes into stable buffers before replaying convolution."""

    def __init__(self, owner, state, requests, indices):
        self.owner, self.state = owner, state
        self.requests, self.indices = requests, indices
        self.caches = []
        self.streams = {}
        self.prefix = state.kv_cache.new_empty(
            (len(indices), state.sliding_window - 1, state.num_kv_heads, state.kv_cache.shape[-1])
        )
        self._load(self.prefix)

    @eager_break_during_capture
    def _load(self, prefix):
        meta = get_forward_context().attn_metadata
        self.caches.clear()
        prefix.zero_()
        for row, (req, rows, offset, read_indices, indices) in enumerate(self.requests):
            cache = SplitVisitCache(
                self.owner,
                meta[self.owner.layer_name],
                self.state,
                meta[self.state.prefix],
                read_indices,
                indices,
                offset,
                prefix=prefix[row],
            )
            self.caches.append((rows, offset, cache))

    def history(self, name, x):
        begin, width = self.state.stream_ranges[STREAMS.index(name)]
        self.streams[name] = x.view(len(x), self.state.num_kv_heads, width)
        history = self.prefix[..., begin : begin + width].reshape(-1, x.shape[-1])
        return torch.cat((x, history))[self.indices].float()

    def commit(self):
        # Pack in the upstream stream order, leaving page padding untouched.
        self._write(torch.cat([self.streams[name] for name in STREAMS], dim=-1))
        self.streams.clear()
        self.prefix = None

    @eager_break_during_capture
    def _write(self, values):
        target = self.state.kv_cache[..., : values.shape[-1]]
        for rows, _, cache in self.caches:
            active, blocks, offsets = cache.conv_indices
            target[blocks, :, offsets] = values[rows][active]
        self.caches.clear()


def short_conv(x, taps):
    seq = x.shape[0]
    taps = taps[:, 0].float()
    count = taps.shape[1]
    history = F.pad(x.float(), (0, 0, count - 1, 0))
    total = x.float()
    for lag in range(count):
        total = total + history[lag : lag + seq] * taps[:, lag]
    return (total / math.sqrt(count + 1)).to(x.dtype)


def conv_history(x, cache, name, width):
    cache.write_conv(name, x)
    previous = cache.get(name)
    if previous is None:
        previous = x.new_zeros(width - 1, x.shape[-1])
    return torch.cat((previous, x))


def static_conv(x, weights, cache, name):
    if isinstance(cache, GraphVisitCache):
        history = cache.history(name, x)
        total = x.float()
        for lag in reversed(range(weights.shape[-1])):
            total = total + history[:, lag] * weights[:, 0, -1 - lag].float()
        return (total / math.sqrt(weights.shape[-1] + 1)).to(x.dtype)
    history = conv_history(x, cache, name, weights.shape[-1])
    return short_conv(history, weights)[-len(x) :]


def kv_conv(x, source, weights, prefix, head_dim, cache):
    if prefix + ".weight" in weights:
        return static_conv(x, weights[prefix + ".weight"], cache, prefix)
    static = weights[prefix + ".static_w"].float()
    width = static.shape[0]
    dynamic = F.linear(source, weights[prefix + ".weight_proj"]).reshape(len(x), -1, width)
    graph = isinstance(cache, GraphVisitCache)
    history = cache.history(prefix, x) if graph else conv_history(x, cache, prefix, width).float()
    total = x.float()
    for lag in range(width):
        taps = static[lag] + dynamic[:, :, lag].float().repeat_interleave(head_dim, -1)
        previous = history[:, lag] if graph else history[width - 1 - lag : width - 1 - lag + len(x)]
        total = total + taps * previous
    return (total / math.sqrt(2 * width + 1)).bfloat16()
