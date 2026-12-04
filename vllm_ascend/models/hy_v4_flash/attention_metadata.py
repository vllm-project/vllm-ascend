# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batch metadata shared by HY4 Flash attention and IndexPool."""

from bisect import bisect_right
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import NamedTuple

import torch
from vllm.forward_context import get_forward_context, is_forward_context_available


@dataclass
class FlashAttentionMetadata:
    query_start_loc: tuple[int, ...]
    seq_lens: tuple[int, ...]
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    precise_decode_reqs: tuple[bool, ...] = ()
    decode_seq_lens: torch.Tensor | None = None
    prefill_reqs: tuple[bool, ...] = ()
    query_start_loc_device: torch.Tensor | None = None


def get_flash_attention_metadata(layer_name: str | None = None) -> FlashAttentionMetadata | None:
    if not is_forward_context_available():
        return None
    metadata = get_forward_context().attn_metadata
    if not isinstance(metadata, dict):
        return None
    batch = metadata.get(layer_name) if layer_name is not None else next(iter(metadata.values()), None)
    return batch if isinstance(batch, FlashAttentionMetadata) else None


_metadata_batch_fields: ContextVar[dict | None] = ContextVar("hy4_metadata_batch_fields", default=None)


@contextmanager
def flash_metadata_batch():
    """Share immutable request fields only during one synchronous metadata build.

    Cache groups retain independent metadata objects and device/cache views.
    Retained tensor references prevent identity reuse; resetting in finally
    prevents reuse across requests, batches, capture, failures, or workers.
    """
    token = _metadata_batch_fields.set({})
    try:
        yield
    finally:
        _metadata_batch_fields.reset(token)


def flash_request_fields(meta, precise_decode):
    is_prefilling = getattr(meta, "is_prefilling", None)
    sources = (meta.query_start_loc_cpu, meta.seq_lens_cpu, is_prefilling)
    cache = _metadata_batch_fields.get()
    key = (meta.num_reqs, precise_decode, *(id(source) for source in sources))
    if cache is not None and key in cache:
        return cache[key][1]
    query_starts = tuple(meta.query_start_loc_cpu[: meta.num_reqs + 1].tolist())
    seq_lens = tuple(meta.seq_lens_cpu[: meta.num_reqs].tolist())
    prefill_reqs = tuple(is_prefilling[: meta.num_reqs].tolist()) if is_prefilling is not None else ()
    precise_decode_reqs = tuple(not prefill for prefill in prefill_reqs) if precise_decode else ()
    fields = (query_starts, seq_lens, precise_decode_reqs, prefill_reqs)
    if cache is not None:
        cache[key] = (sources, fields)
    return fields


class PackedC8KV(NamedTuple):
    """Stable-packed BF16 [query, candidate, 576] KV with its invalid mask."""

    values: torch.Tensor
    mask: torch.Tensor


@dataclass(frozen=True, eq=False)
class FIALengthProvider:
    # Each captured call owns a provider, including repeated calls in one layer.
    layer_name: str
    row_start: int
    rows: int
    capacity: int
    window: int | None
    ratio: int = 4
    budget: int = 511
    graph_queries: int | None = None

    def resolve(self, context):
        meta = context[self.layer_name] if isinstance(context, dict) else context
        lengths = []
        for row in range(self.row_start, self.row_start + self.rows):
            if self.graph_queries is not None:
                request, offset = divmod(row, self.graph_queries)
                count = self.graph_queries
            else:
                request = bisect_right(meta.query_start_loc, row) - 1
                offset = row - meta.query_start_loc[request]
                count = meta.query_start_loc[request + 1] - meta.query_start_loc[request]
            if request >= len(meta.seq_lens):
                # Padded graph requests use a zero KV row and are zeroed at output.
                lengths.append(1)
                continue
            visible = meta.seq_lens[request] - count + offset
            if self.window is not None:
                length = min(visible + 1, self.window)
            elif visible // self.ratio > self.budget:
                length = self.budget * self.ratio + visible % self.ratio + 1
            else:
                length = visible + 1
            lengths.append(max(1, min(length, self.capacity)))
        return {"actual_seq_kvlen": lengths}
