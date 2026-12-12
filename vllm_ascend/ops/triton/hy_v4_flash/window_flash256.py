# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch_npu

from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.ops.triton.hy_v4_flash.attention_ops import ACL_FORMAT_ND, _band_mask
from vllm_ascend.ops.triton.hy_v4_flash.cache import read_c8_banded


def attend_expanded_window(q_nope, q_rope, cache, meta, weight, sink, scale, *, projection_weights=None):
    """Prefill-only MLA using the checkpoint's 256-wide per-head projections."""
    if (
        not meta.prefill_reqs
        or not all(meta.prefill_reqs)
        or meta.query_start_loc[0] != 0
        or not 512 <= q_nope.shape[0] <= 12288
        or q_nope.device.type != "npu"
        or q_nope.dtype != torch.bfloat16
        or q_rope.dtype != torch.bfloat16
        or cache.dtype != torch.uint8
        or cache.shape[-1] < C8_ROW_BYTES
        or cache.shape[-1] % 4
        or cache.storage_offset() % 4
        or not cache.is_contiguous()
        or not meta.block_table.is_contiguous()
        or meta.block_table.dtype not in (torch.int32, torch.int64)
        or weight.dtype != torch.bfloat16
        or weight.shape != (64 * (192 + 256), 512)
    ):
        return None

    from cann_ops_transformer.ops import flash_attn, flash_attn_metadata

    stream = torch.npu.current_stream(q_nope.device)
    cached = meta.expanded_window_plan
    if cached is None or cached[0] != stream.npu_stream:
        q_lengths, kv_ends, spans = [], [0], []
        for start, end, seq_len in zip(meta.query_start_loc, meta.query_start_loc[1:], meta.seq_lens):
            q_len = end - start
            prefix = seq_len - q_len
            if q_len <= 0 or prefix < 0 or seq_len > meta.block_table.shape[1] * 64:
                return None
            page_start = max(0, (prefix - 511) // 64)
            kv_len = seq_len - page_start * 64
            q_lengths.append(q_len)
            spans.append((page_start, kv_len))
            kv_ends.append(kv_ends[-1] + kv_len)
        # Bound expanded K/V workspace for many simultaneously scheduled requests.
        if not spans or kv_ends[-1] > 15360:
            return None
        kv_lengths = [length for _, length in spans]
        attrs = dict(
            cu_seqlens_q=torch.tensor(meta.query_start_loc, dtype=torch.int32, device=q_nope.device),
            cu_seqlens_kv=torch.tensor(kv_ends, dtype=torch.int32, device=q_nope.device),
            seqused_q=torch.tensor(q_lengths, dtype=torch.int32, device=q_nope.device),
            seqused_kv=torch.tensor(kv_lengths, dtype=torch.int32, device=q_nope.device),
            max_seqlen_q=max(q_lengths),
            max_seqlen_kv=max(kv_lengths),
            mask_mode=4,
            win_left=511,
            win_right=0,
            layout_q="TND",
            layout_kv="TND",
            layout_out="TND",
        )
        plan = flash_attn_metadata(64, 64, 256, head_dim_v=256, **attrs)
        cached = (stream.npu_stream, spans, attrs, plan)
        meta.expanded_window_plan = cached
    _, spans, attrs, plan = cached

    rows = [
        read_c8_banded(cache, meta.block_table[request, first_page:], 64, kv_len)[0]
        for request, (first_page, kv_len) in enumerate(spans)
    ]
    packed = rows[0] if len(rows) == 1 else torch.cat(rows)
    latent, k_rope = packed.split((512, 64), dim=-1)
    latent = latent.contiguous()
    if projection_weights is None:
        if torch_npu.get_npu_format(weight) != ACL_FORMAT_ND:
            weight = torch_npu.npu_format_cast(weight, ACL_FORMAT_ND)
        projected = torch.nn.functional.linear(latent, weight).view(-1, 64, 448)
        k_nope, value = projected.split((192, 256), dim=-1)
        key = torch.cat((k_nope, k_rope.unsqueeze(1).expand(-1, 64, -1)), dim=-1)
    else:
        key_weight, value_weight = projection_weights
        key = torch.nn.functional.linear(latent, key_weight).view(-1, 64, 256)
        value = torch.nn.functional.linear(latent, value_weight).view(-1, 64, 256)
        key[..., 192:].copy_(k_rope.unsqueeze(1))
    query = torch.cat((q_nope, q_rope), dim=-1)
    output, _ = flash_attn(
        query,
        key,
        value.contiguous(),
        sinks=sink,
        attn_mask=_band_mask(q_nope.device, stream.npu_stream).view(torch.int8),
        metadata=plan,
        softmax_scale=scale,
        return_softmax_lse=False,
        **attrs,
    )
    return output
