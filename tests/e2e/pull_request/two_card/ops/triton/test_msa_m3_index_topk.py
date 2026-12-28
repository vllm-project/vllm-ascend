# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Regression tests for -inf softmax and zero-weight merge guards in msa_m3_index_topk."""

from __future__ import annotations

import pytest
import torch
import torch_npu
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.msa.msa_m3_index_topk import (
    SPARSE_BLOCK_SIZE,
    minimax_m3_sparse_attn,
    minimax_m3_sparse_attn_decode,
)

pytestmark = [
    pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
        reason="Requires Ascend A2/A3/A5",
    ),
    pytest.mark.skipif(not HAS_TRITON, reason="Triton is not available"),
]

# Prefill _gqa_sparse_fwd_kernel requires BLOCK_SIZE_QH = next_pow2(gqa) >= 16.
GQA_GROUP_SIZE = 16
HEAD_DIM = 128
SM_SCALE = HEAD_DIM**-0.5
PREFILL_TOPK = 4
# Decode uses TARGET_GRID=256: 32 tokens * 2 KV heads -> 4 chunks of 2 blocks
# each when max_topk=8, exercising intra-chunk [out-of-range, valid] loops.
DECODE_NUM_REQS = 8
DECODE_QUERY_LEN = 4
DECODE_KV_HEADS = 2
DECODE_TOPK = 8


def _tolerances(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.bfloat16:
        return 2**-6, 2**-6
    return 2e-3, 2e-3


def _reference_sparse_attn(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_idx: torch.Tensor,
    block_table: torch.Tensor,
    q_to_req: list[int],
    valid_key_limits: list[int],
    num_kv_heads: int,
    sm_scale: float,
) -> torch.Tensor:
    """Independent CPU FP32 reference for sparse GQA over selected KV blocks."""
    total_q, num_heads, head_dim = q.shape
    gqa = num_heads // num_kv_heads
    q_f32 = q.float()
    kv_f32 = kv_cache.float()
    out = torch.zeros((total_q, num_heads, head_dim), dtype=torch.float32)

    for tok in range(total_q):
        req = q_to_req[tok]
        limit = valid_key_limits[tok]
        if limit <= 0:
            continue
        for kh in range(num_kv_heads):
            blocks = [int(blk) for blk in topk_idx[kh, tok].tolist() if blk >= 0]
            if not blocks:
                continue
            k_parts: list[torch.Tensor] = []
            v_parts: list[torch.Tensor] = []
            mask_parts: list[torch.Tensor] = []
            for blk in blocks:
                page = int(block_table[req, blk].item())
                pos = torch.arange(blk * SPARSE_BLOCK_SIZE, (blk + 1) * SPARSE_BLOCK_SIZE)
                k_parts.append(kv_f32[page, 0, :, kh, :])
                v_parts.append(kv_f32[page, 1, :, kh, :])
                mask_parts.append(pos < limit)
            valid_mask = torch.cat(mask_parts, dim=0)
            if not valid_mask.any():
                continue
            k_all = torch.cat(k_parts, dim=0)
            v_all = torch.cat(v_parts, dim=0)
            h_start = kh * gqa
            scores = (q_f32[tok, h_start : h_start + gqa] @ k_all.T) * sm_scale
            scores = scores.masked_fill(~valid_mask.unsqueeze(0), float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            out[tok, h_start : h_start + gqa] = probs @ v_all
    return out


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_sparse_attn_prefill_guards_all_masked_rows(dtype: torch.dtype) -> None:
    """Verify _gqa_sparse_fwd_kernel on empty, all-masked, unsorted, and active rows."""
    generator = torch.Generator().manual_seed(28553)
    num_kv_heads = 1
    num_heads = num_kv_heads * GQA_GROUP_SIZE
    q_cpu = (torch.randn((4, num_heads, HEAD_DIM), generator=generator) * 0.4).to(dtype)
    kv_cpu = (torch.randn((4, 2, SPARSE_BLOCK_SIZE, num_kv_heads, HEAD_DIM), generator=generator) * 0.4).to(dtype)
    block_table_cpu = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    cu_seqlens_cpu = torch.tensor([0, 3, 4], dtype=torch.int32)
    seq_lens_cpu = torch.tensor([256, 256], dtype=torch.int32)
    prefix_lens_cpu = torch.tensor([0, 130], dtype=torch.int32)
    # Token 0 (q_abs=0): empty top-k; Token 1 (q_abs=1): single future block (all masked);
    # Token 2 (q_abs=2): unsorted [future blk 1, valid blk 0]; Token 3 (q_abs=130): active [0, 1].
    topk_cpu = torch.tensor(
        [[[-1, -1, -1, -1], [1, -1, -1, -1], [1, 0, -1, -1], [0, 1, -1, -1]]],
        dtype=torch.int32,
    )
    assert topk_cpu.shape == (num_kv_heads, 4, PREFILL_TOPK)

    expected = _reference_sparse_attn(
        q_cpu,
        kv_cpu,
        topk_cpu,
        block_table_cpu,
        q_to_req=[0, 0, 0, 1],
        valid_key_limits=[1, 2, 3, 131],
        num_kv_heads=num_kv_heads,
        sm_scale=SM_SCALE,
    )

    output = torch.full_like(q_cpu, float("nan"), device="npu")
    minimax_m3_sparse_attn(
        q_cpu.npu(),
        kv_cpu.npu(),
        topk_cpu.npu(),
        block_table_cpu.npu(),
        cu_seqlens_cpu.npu(),
        seq_lens_cpu.npu(),
        prefix_lens_cpu.npu(),
        max_query_len=3,
        num_kv_heads=num_kv_heads,
        sm_scale=SM_SCALE,
        output=output,
    )
    torch_npu.npu.synchronize()
    actual = output.cpu().float()

    rtol, atol = _tolerances(dtype)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual[:2], torch.zeros_like(actual[:2]), rtol=0, atol=0)
    assert expected[2:].abs().max().item() > 0.0
    torch.testing.assert_close(actual[2:], expected[2:], rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_sparse_attn_decode_guards_empty_and_out_of_range_blocks(dtype: torch.dtype) -> None:
    """Verify _gqa_sparse_decode_kernel and _merge_topk_attn_out_kernel guards."""
    generator = torch.Generator().manual_seed(28813)
    total_q = DECODE_NUM_REQS * DECODE_QUERY_LEN
    num_heads = DECODE_KV_HEADS * GQA_GROUP_SIZE
    q_cpu = (torch.randn((total_q, num_heads, HEAD_DIM), generator=generator) * 0.4).to(dtype)
    kv_cpu = (torch.randn((4, 2, SPARSE_BLOCK_SIZE, DECODE_KV_HEADS, HEAD_DIM), generator=generator) * 0.4).to(dtype)
    block_table_cpu = torch.arange(4, dtype=torch.int32).unsqueeze(0).repeat(DECODE_NUM_REQS, 1).contiguous()
    seq_lens_list = [0, 0, 200, 200, 200, 200, 200, 200]
    seq_lens_cpu = torch.tensor(seq_lens_list, dtype=torch.int32)

    # Req 0: all -1 (all chunks empty -> merge zero-weight guard).
    # Req 1: stale block 0 with seq_len=0 (in-loop -inf + merge zero-weight guard).
    # Req 2: chunk 0 sees [out-of-range blk 3, valid blk 0] in one loop.
    # Req 3: chunk 0 is all out-of-range [3, 2], chunk 1 is valid [0, 1].
    # Reqs 4..7: normal active blocks [0, 1].
    req_patterns = [
        [-1, -1, -1, -1, -1, -1, -1, -1],
        [0, -1, -1, -1, -1, -1, -1, -1],
        [3, 0, -1, -1, -1, -1, -1, -1],
        [3, 2, 0, 1, -1, -1, -1, -1],
        *([[0, 1, -1, -1, -1, -1, -1, -1]] * (DECODE_NUM_REQS - 4)),
    ]
    rows = [pattern for pattern in req_patterns for _ in range(DECODE_QUERY_LEN)]
    topk_cpu = torch.tensor([rows for _ in range(DECODE_KV_HEADS)], dtype=torch.int32)
    assert topk_cpu.shape == (DECODE_KV_HEADS, total_q, DECODE_TOPK)

    q_to_req = [tok // DECODE_QUERY_LEN for tok in range(total_q)]
    valid_key_limits = [
        max(seq_lens_list[tok // DECODE_QUERY_LEN] - DECODE_QUERY_LEN + (tok % DECODE_QUERY_LEN) + 1, 0)
        for tok in range(total_q)
    ]
    expected = _reference_sparse_attn(
        q_cpu,
        kv_cpu,
        topk_cpu,
        block_table_cpu,
        q_to_req=q_to_req,
        valid_key_limits=valid_key_limits,
        num_kv_heads=DECODE_KV_HEADS,
        sm_scale=SM_SCALE,
    )

    output = torch.full_like(q_cpu, float("nan"), device="npu")
    minimax_m3_sparse_attn_decode(
        q_cpu.npu(),
        kv_cpu.npu(),
        topk_cpu.npu(),
        block_table_cpu.npu(),
        seq_lens_cpu.npu(),
        num_kv_heads=DECODE_KV_HEADS,
        sm_scale=SM_SCALE,
        output=output,
        decode_query_len=DECODE_QUERY_LEN,
    )
    torch_npu.npu.synchronize()
    actual = output.cpu().float()

    rtol, atol = _tolerances(dtype)
    empty_tokens = 2 * DECODE_QUERY_LEN
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual[:empty_tokens], torch.zeros_like(actual[:empty_tokens]), rtol=0, atol=0)
    assert expected[empty_tokens:].abs().max().item() > 0.0
    torch.testing.assert_close(actual[empty_tokens:], expected[empty_tokens:], rtol=rtol, atol=atol)
