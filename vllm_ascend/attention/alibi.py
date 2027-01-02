# SPDX-License-Identifier: Apache-2.0
"""Causal square-root ALiBi for the Ascend GQA attention backend."""

from typing import TYPE_CHECKING

import torch
import torch_npu
from torch.nn.utils.rnn import pad_sequence

if TYPE_CHECKING:
    from vllm_ascend.attention.attention_v1 import AscendMetadata


# A tile of this size uses 64 MiB for FP32 slopes times distances and
# 32 MiB for the BF16 pse_shift. Each query row still sees its entire KV.
_MAX_PSE_ELEMENTS = 16 * 1024**2


def _to_bnsd(tokens: torch.Tensor, lengths: list[int]) -> torch.Tensor:
    if min(lengths) == max(lengths):
        batch = tokens.unflatten(0, (len(lengths), lengths[0]))
    else:
        batch = pad_sequence(tokens.split(lengths), batch_first=True)
    return batch.transpose(1, 2).contiguous()


def forward_alibi_sqrt(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    metadata: "AscendMetadata",
    *,
    slopes: torch.Tensor,
    scale: float,
    num_kv_heads: int,
    block_table: torch.Tensor | None,
    block_size: int,
) -> torch.Tensor:
    """Pack real TND tokens for FIA and scatter valid rows back to the caller."""
    if query.dtype != torch.bfloat16:
        raise NotImplementedError("Square-root ALiBi requires BF16 queries.")

    # The runner can append a synthetic request for graph or TP padding.
    ends = metadata.actual_seq_lengths_q
    count = ends.index(metadata.num_actual_tokens) + 1
    offsets = [0, *ends[:count]]
    q_lens = [end - start for start, end in zip(offsets, offsets[1:])]
    paged = block_table is not None
    kv_lens = metadata.seq_lens_list[:count] if paged else q_lens
    if len(kv_lens) != count or min(q_lens) <= 0 or any(k < q for k, q in zip(kv_lens, q_lens)):
        raise ValueError("Square-root ALiBi requires 0 < query length <= KV length per request.")

    # The runner already maintains both vectors on device.
    starts = metadata.query_start_loc_gpu[: count + 1]
    prefixes = (metadata.seq_lens_gpu[:count] - (starts[1:] - starts[:-1])).float()
    negative_slopes = -slopes.view(1, -1, 1, 1)
    num_heads = query.size(1)
    alignment = block_size if paged else 1
    max_width = (max(kv_lens) + alignment - 1) // alignment * alignment
    group_size = max(1, _MAX_PSE_ELEMENTS // (num_heads * max(q_lens) * max_width))

    for first in range(0, count, group_size):
        last = min(first + group_size, count)
        tokens = slice(offsets[first], offsets[last])
        lengths = q_lens[first:last]
        kv_lengths = kv_lens[first:last]
        q = _to_bnsd(query[tokens], lengths)
        if block_table is None:
            k, v = _to_bnsd(key[tokens], lengths), _to_bnsd(value[tokens], lengths)
            width = k.size(2)
            cache_args = {}
        else:
            k, v = key, value
            pages = (max(kv_lengths) + block_size - 1) // block_size
            width = pages * block_size
            cache_args = {"block_table": block_table[first:last, :pages].contiguous(), "block_size": block_size}

        prefix = prefixes[first:last, None, None]
        columns = torch.arange(width, dtype=torch.float32, device=query.device)
        tile_size = max(1, _MAX_PSE_ELEMENTS // (q.size(0) * num_heads * width))
        for start in range(0, q.size(2), tile_size):
            end = min(start + tile_size, q.size(2))
            rows = torch.arange(start, end, dtype=torch.float32, device=query.device)
            distance = prefix + rows[:, None] - columns
            # Only a single final query can attend to every valid key.
            mask = None if start == q.size(2) - 1 else (distance < 0).unsqueeze(1)
            bias = (negative_slopes * distance.clamp_min_(0).sqrt_().unsqueeze(1)).to(query.dtype)
            # With pse_shift, variable actual_seq_lengths can misalign GQA
            # rows. Give FIA the physical Q width and discard padded rows.
            result, _ = torch_npu.npu_fused_infer_attention_score(
                q[:, :, start:end].contiguous(),
                k,
                v,
                input_layout="BNSD",
                num_heads=num_heads,
                num_key_value_heads=num_kv_heads,
                scale=scale,
                actual_seq_lengths_kv=kv_lengths,
                sparse_mode=0,
                atten_mask=mask,
                pse_shift=bias,
                **cache_args,
            )
            del bias
            result = result.transpose(1, 2)
            if q.size(0) == 1:
                output[tokens][start:end].copy_(result[0])
            # The group size bound ensures a multi-request batch fits in one tile.
            elif min(lengths) == max(lengths):
                output[tokens].copy_(result.flatten(0, 1))
            else:
                output[tokens].copy_(torch.cat([row[:n] for row, n in zip(result, lengths)]))
    return output
