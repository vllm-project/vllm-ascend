# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.models.inkling.nvidia.sconv_swa_attn import InklingConvState, InklingSconvBackend
from vllm.v1.attention.backend import AttentionCGSupport, AttentionMetadata, AttentionMetadataBuilder


@dataclass
class ConvMetadata(AttentionMetadata):
    block_table: torch.Tensor
    slot_mapping: torch.Tensor


class ConvMetadataBuilder(AttentionMetadataBuilder[ConvMetadata]):
    @classmethod
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
        from vllm.triton_utils import HAS_TRITON

        from vllm_ascend.device.device_config import is_950

        model = vllm_config.model_config
        cfg = model.hf_text_config
        if (
            HAS_TRITON
            and is_950()
            and cfg.head_dim == cfg.swa_head_dim == 128
            and model.dtype == torch.bfloat16
            and model.quantization == "inkling2"
            and vllm_config.scheduler_config.max_num_seqs <= 16
            and vllm_config.speculative_config is None
        ):
            return AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
        return AttentionCGSupport.NEVER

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
    return RequestPages(zip(unique, zip(active, targets, strict=True), strict=True))


class RequestPages(dict):
    """Reuse physical indices only within this request and forward pass."""

    def __init__(self, mappings):
        super().__init__(mappings)
        self.reads = {}
        self.writes = {}

    def write(self, mapping, size):
        key = (mapping, size)
        if key not in self.writes:
            rows, slots = self[mapping]
            self.writes[key] = rows, slots // size, slots % size
        return self.writes[key]

    def read(self, table, request, size, first, end):
        key = (table, request, size, first, end)
        if key not in self.reads:
            pos = torch.arange(first, end, device=table.device)
            self.reads[key] = table[request, pos // size], pos % size
        return self.reads[key]


@dataclass
class PagedVisitCache:
    owner: Attention
    state: AscendInklingConvState
    positions: torch.Tensor
    requests: torch.Tensor
    starts: torch.Tensor
    full_decode: bool = False

    def conv(self, x, weight, name, dynamic=None):
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        self._conv_into(x, weight, name, dynamic, out)
        return out

    @eager_break_during_capture
    def _conv_into(self, x, weight, name, dynamic, out):
        from vllm_ascend.ops.triton.inkling2_short_conv import paged_short_conv

        state = self.state
        offset, width = state.stream_ranges[STREAMS.index(name)]
        md = get_forward_context().attn_metadata[state.prefix]
        paged_short_conv(
            x,
            weight,
            state.kv_cache,
            self.positions,
            md.block_table,
            self.requests,
            md.slot_mapping[: len(x)],
            self.starts,
            offset,
            width,
            out=out,
            dynamic=dynamic,
        )


class SplitVisitCache(dict):
    """Attention and short convolution each address their own manager's pages."""

    def __init__(self, owner, md, state, conv_md, request, indices, offset, *, prefix=None):
        super().__init__()
        self.state = state
        self.attention = owner.kv_cache if md is not None else None
        if md is None:
            return
        if owner.impl.use_bnsd_kv_cache:
            # Keep token-major views so reads and writes use the same slot arithmetic.
            self.attention = tuple(tensor.transpose(1, 2) for tensor in self.attention)
        key, value = self.attention
        self.kv_indices = indices.write(md.slot_mapping, key.shape[1])
        self.conv_indices = indices.write(conv_md.slot_mapping, state.cache_block_size)
        if offset:
            window = owner.sliding_window
            first = max(0, offset - window + 1) if window is not None else 0
            blocks, cols = indices.read(md.block_tables, request, key.shape[1], first, offset)
            for name, tensor in (("key", key), ("value", value)):
                self[name] = tensor[blocks, cols]

            taps = state.sliding_window - 1
            count = min(offset, taps)
            if count:
                blocks, cols = indices.read(
                    conv_md.block_table, request, state.cache_block_size, offset - count, offset
                )
                previous = state.kv_cache[blocks, :, cols]
                if prefix is not None:
                    prefix[-count:].copy_(previous)
                    return
                for name, (begin, width) in zip(STREAMS, state.stream_ranges, strict=True):
                    rows = previous[..., begin : begin + width].flatten(1)
                    self[name] = F.pad(rows, (0, 0, taps - count, 0))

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

    def __init__(self, owner, state, requests, indices, positions):
        self.owner, self.state = owner, state
        self.requests, self.indices, self.positions = requests, indices, positions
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
        for row, (req, rows, offset, indices) in enumerate(self.requests):
            cache = SplitVisitCache(
                self.owner,
                meta[self.owner.layer_name],
                self.state,
                meta[self.state.prefix],
                req,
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
    if isinstance(cache, PagedVisitCache):
        return cache.conv(x, weights[:, 0], name)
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
    if isinstance(cache, PagedVisitCache):
        return cache.conv(x, static, prefix, dynamic.flatten(1))
    graph = isinstance(cache, GraphVisitCache)
    history = cache.history(prefix, x) if graph else conv_history(x, cache, prefix, width).float()
    total = x.float()
    for lag in range(width):
        taps = static[lag] + dynamic[:, :, lag].float().repeat_interleave(head_dim, -1)
        previous = history[:, lag] if graph else history[width - 1 - lag : width - 1 - lag + len(x)]
        total = total + taps * previous
    return (total / math.sqrt(2 * width + 1)).bfloat16()
