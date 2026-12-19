# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend


def uses_device_seq_lens(source: Any) -> bool:
    """A backend or its configured builder can opt into device Q and KV lengths for decode."""
    return getattr(source, "uses_device_seq_lens", False) is True


def active_draft_request_count(speculator: Any) -> int:
    """Return the request count prepared for the draft replay in flight.

    Falls back to the live batch when no proposal published a count, so eager
    and non-replay paths keep reading the batch they are about to build for.
    """
    num_reqs = getattr(speculator, "_draft_metadata_num_reqs", None)
    if num_reqs is None:
        num_reqs = speculator.input_batch.num_reqs
    return num_reqs


@contextmanager
def draft_metadata_request_count(speculator: Any, num_reqs: int, *, reset_fia_lengths: bool = True) -> Iterator[None]:
    """Publish the prepared request count for the draft replay in flight.

    ``reset_fia_lengths`` keeps the per-proposal host-length cache that DFlash and
    DSpark fill through ``prepare_draft_fia_lengths()``. Replay paths that only
    need the count pass ``False``, so they do not allocate an unused cache.
    """
    previous_count = getattr(speculator, "_draft_metadata_num_reqs", None)
    speculator._draft_metadata_num_reqs = num_reqs
    previous_lengths = None
    if reset_fia_lengths:
        previous_lengths = getattr(speculator, "_proposal_host_lengths", None)
        speculator._proposal_host_lengths = {}
    try:
        yield
    finally:
        speculator._draft_metadata_num_reqs = previous_count
        if reset_fia_lengths:
            speculator._proposal_host_lengths = previous_lengths


def prepare_draft_fia_lengths(
    speculator: Any, num_reqs: int, num_reqs_padded: int, *, window_step: int | None = None
) -> tuple[torch.Tensor, list[int] | None]:
    """Prepare rejection-adjusted KV lengths and, for a capped window, the valid Q prefix."""
    cache = getattr(speculator, "_proposal_host_lengths", None)
    key = (num_reqs, num_reqs_padded, window_step)
    if cache is not None and key in cache:
        return cache[key]

    kv_lens = torch.zeros(num_reqs_padded, dtype=torch.int32, device="cpu")
    live = kv_lens[:num_reqs]
    valid_queries = None
    if window_step is None:
        live.copy_(speculator.input_buffers.seq_lens[:num_reqs])
    else:
        # The clipped KV length alone cannot distinguish live query rows from padding.
        stride = speculator.num_speculative_steps
        live.copy_(speculator.sample_pos[: num_reqs * stride : stride])
        live.add_(window_step - 1)
        valid_queries = [max(0, window_step - max(0, end - speculator.max_model_len)) for end in live.tolist()]
        live.clamp_(max=speculator.max_model_len)

    result = kv_lens, valid_queries
    if cache is not None:
        cache[key] = result
    return result


def update_draft_attn_metadata(speculator: Any, attn_metadata: dict[str, Any], num_reqs_padded: int) -> dict[str, Any]:
    """Match padded Q lengths and align KV rows only for the FIA backend."""
    query_lens_list = None
    for layer_name, metadata in attn_metadata.items():
        if metadata is None:
            continue
        backend = speculator.attn_backends.get(layer_name)
        if uses_device_seq_lens(backend) or getattr(metadata, "external_flashmla", None) is not None:
            continue
        if query_lens_list is None:
            query_lens_list = [(i + 1) * speculator.num_query_per_req for i in range(num_reqs_padded)]
        if backend is AscendAttentionBackend:
            # FIA keeps its query and KV rows on the outer metadata. Uniform Q
            # covers the padded tail, so discard the builder's extra KV row.
            metadata.seq_lens_list = metadata.seq_lens_list[:num_reqs_padded]
            metadata.seq_lens = metadata.seq_lens[:num_reqs_padded]
            metadata.seq_lens_cpu = metadata.seq_lens_cpu[:num_reqs_padded]
            if metadata.block_tables is not None:
                metadata.block_tables = metadata.block_tables[:num_reqs_padded]
        else:
            decode = getattr(metadata, "decode", None)
            if decode is not None:
                metadata = decode
        metadata.actual_seq_lengths_q = query_lens_list
    return attn_metadata
