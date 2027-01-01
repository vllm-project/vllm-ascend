# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""Mistral Large 4 prefill over replicated sparse KV."""

import torch
from vllm.distributed import get_tp_group

from vllm_ascend.device.device_op import DeviceOperator


def _use_token_parallel_qsfa(tokens: int, heads: int, tp_size: int) -> bool:
    # Two exchanges only amortize on large chunks. With 32 local heads the
    # native kernel remains competitive longer than with 8 or 16 heads.
    return (4096 if heads == 32 else 2048) <= tokens <= 8192 and tokens % tp_size == 0


def _local_lengths(
    query_lens: torch.Tensor, kv_lens: torch.Tensor, start: int, rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Clip cumulative query ends to this rank, preserving the original block-table row order."""
    lengths = torch.diff(query_lens, prepend=query_lens.new_zeros(1))
    # Remove only this request's trailing query rows, never its cached prefix.
    trailing = (query_lens - start - rows).clamp_min(0)
    return (query_lens - start).clamp(0, rows), kv_lens - torch.minimum(trailing, lengths)


def token_parallel_prefill(
    impl, q_nope, q_pe, kv_cache, indices, metadata, query_lens, kv_lens, *, block_table=None
) -> torch.Tensor | None:
    """Return None to keep the default SFA path for ineligible batches."""
    tokens, heads, latent = q_nope.shape
    segments = query_lens.numel()
    multi = not metadata.pcp_partitioned and segments > 1
    if (
        (metadata.pcp_partitioned and (segments != 2 or metadata.max_query_len * 2 != tokens))
        or (not multi and (metadata.num_prefills != segments or metadata.num_decode_tokens != 0))
        or metadata.num_actual_tokens != tokens
    ):
        return None

    group = get_tp_group()
    size, rank = group.world_size, group.rank_in_group
    if not _use_token_parallel_qsfa(tokens, heads, size):
        return None

    def exchange(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        torch.distributed.all_to_all_single(out, x, group=group.device_group)
        return out

    # Send contiguous rows to each rank and collect every head for those rows.
    rows = tokens // size
    if multi:
        query_lens, kv_lens = _local_lengths(query_lens, kv_lens, rank * rows, rows)
    elif segments == 2:
        # PCP pairs the front and back chunks. Each has its own causal end.
        segment, offset = divmod(rank, size // 2)
        table = metadata.block_table if block_table is None else block_table
        block_table = table.narrow(0, segment, 1)
        kv_lens = kv_lens.narrow(0, segment, 1) - (size // 2 - offset - 1) * rows
        query_lens = query_lens[-1:] // size
    else:
        query_lens = query_lens // size
        kv_lens = kv_lens - (size - rank - 1) * rows
    query = torch.cat((q_nope, q_pe), dim=-1)
    received = exchange(query).view(size, rows, heads, -1)
    local_query = received.transpose(0, 1).reshape(rows, size * heads, -1)
    # The causal endpoint is the last local row, including any cached prefix.
    output = DeviceOperator.execute_sparse_flash_attention_process(
        impl,
        local_query,
        None,  # RoPE lanes are already included in the exchanged query.
        kv_cache,
        indices.narrow(0, rank * rows, rows),
        metadata,
        query_lens,
        kv_lens,
        block_table=block_table,
    )
    assert isinstance(output, torch.Tensor)
    by_head = output.view(rows, size, heads, latent).transpose(0, 1).contiguous()
    return exchange(by_head).view(tokens, heads, latent)
