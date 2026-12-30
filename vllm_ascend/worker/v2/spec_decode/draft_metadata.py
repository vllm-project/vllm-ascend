# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from typing import Any

import torch

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend


def prepare_draft_fia_lengths(
    speculator: Any, num_reqs: int, num_reqs_padded: int, *, window_step: int | None = None
) -> tuple[torch.Tensor, list[int] | None]:
    """Prepare rejection-adjusted KV lengths and, for a capped window, the valid Q prefix."""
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

    return kv_lens, valid_queries


def update_draft_attn_metadata(
    speculator: Any, attn_metadata: dict[str, Any], num_reqs_padded: int, *, query_len: int | None = None
) -> dict[str, Any]:
    """Match padded Q lengths and align KV rows only for the FIA backend."""
    if query_len is None:
        query_len = speculator.num_query_per_req
    query_lens_list = [(i + 1) * query_len for i in range(num_reqs_padded)]
    for layer_name, metadata in attn_metadata.items():
        if metadata is None:
            continue
        if getattr(metadata, "external_flashmla", None) is not None:
            continue
        if speculator.attn_backends.get(layer_name) is AscendAttentionBackend:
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
