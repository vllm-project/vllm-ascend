# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from unittest.mock import patch

import pytest
import torch

from vllm_ascend.ops.triton.msa import minimax_qknorm_rope_cache as op
from vllm_ascend.ops.triton.msa.minimax_qknorm_rope_cache import (
    _supports_tiled_kv,
    minimax_qknorm_rope_cache,
)
from vllm_ascend.ops.triton.msa.msa_m3_compact_a8c4_cache import compact_a8c4_cache_views


def test_tiled_kv_page_strides():
    index = torch.empty(3, 128, 128, dtype=torch.bfloat16)
    k, v = torch.empty(3, 2, 128, 1, 128, dtype=torch.bfloat16).unbind(1)
    assert _supports_tiled_kv(k, v, index, None)
    assert _supports_tiled_kv(k.contiguous(), v.contiguous(), index, None)
    assert not _supports_tiled_kv(k, v.contiguous(), index, None)
    assert not _supports_tiled_kv(k[:, ::2], v[:, ::2], index[:, :64].contiguous(), None)
    large = torch.empty(2**16, 2, 128, 1, 128, device="meta", dtype=torch.bfloat16)
    large_index = torch.empty(2**16, 128, 128, device="meta", dtype=torch.bfloat16)
    assert not _supports_tiled_kv(*large.unbind(1), large_index, None)


@pytest.mark.parametrize("query_fp8", [False, True])
@pytest.mark.parametrize("index_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_empty_query_output_precision_is_independent_of_index_cache(query_fp8, index_dtype):
    packed = torch.empty(0, 20 * 128, dtype=torch.bfloat16)
    weight = torch.zeros(128, dtype=packed.dtype)
    cache = torch.empty(1, 128, 1, 128, dtype=torch.float8_e4m3fn)
    index = torch.empty(1, 128, 128, dtype=index_dtype)
    slots = torch.empty(0, dtype=torch.int64)
    query, index_query = minimax_qknorm_rope_cache(
        packed,
        torch.empty(1, 64, dtype=packed.dtype),
        slots,
        weight,
        weight,
        weight,
        weight,
        cache,
        cache.clone(),
        index,
        slots,
        slots,
        0,
        16,
        1,
        1,
        1e-6,
        query_fp8=query_fp8,
    )
    assert query.shape == (0, 2048)
    assert query.dtype == (torch.float8_e4m3fn if query_fp8 else torch.bfloat16)
    assert index_query.shape == (0, 128) and index_query.dtype == index_dtype


def test_fp8_query_rejects_bf16_main_cache():
    packed = torch.empty(0, 20 * 128, dtype=torch.bfloat16)
    weight = torch.zeros(128, dtype=packed.dtype)
    cache = torch.empty(1, 128, 1, 128, dtype=packed.dtype)
    index = torch.empty(1, 128, 128, dtype=packed.dtype)
    slots = torch.empty(0, dtype=torch.int64)
    with pytest.raises(AssertionError):
        minimax_qknorm_rope_cache(
            packed,
            torch.empty(1, 64, dtype=packed.dtype),
            slots,
            weight,
            weight,
            weight,
            weight,
            cache,
            cache.clone(),
            index,
            slots,
            slots,
            0,
            16,
            1,
            1,
            1e-6,
            query_fp8=True,
        )


@pytest.mark.parametrize("heads,prefill", [(2, True), (4, False)])
@pytest.mark.parametrize("head_major", [False, True])
def test_tiled_mxfp4_uses_compact_page_order(heads, prefill, head_major):
    # The allocator shape is identical for both layouts. Only the views distinguish them.
    key, value = torch.empty(2, 2, 128, heads, 80, dtype=torch.float8_e4m3fn)
    (pk, sk), (pv, sv) = compact_a8c4_cache_views((key, value))
    order = (heads, 128) if head_major else (128, heads)
    planes = tuple(t.view(2, *order, t.shape[-1]) for t in (pk, pv, sk, sv))
    q_heads = 16 * heads
    packed = torch.empty(3, (q_heads + 3 * heads + 1) * 128, dtype=torch.bfloat16)
    weights = [packed.new_zeros(128) for _ in range(4)]
    positions = torch.arange(3)
    slots = torch.tensor([127, 128])
    index = torch.empty(2, 128, 64, dtype=torch.uint8)
    scales = (index.new_empty(3, heads, 4), index.new_empty(2, 128, 2, 2))
    with (
        patch.object(op, "init_device_properties_triton"),
        patch.object(op, "get_vectorcore_num", return_value=56),
        patch.object(op, "_minimax_qknorm_rope_cache_tiled_kernel") as tiled,
    ):
        q, iq = minimax_qknorm_rope_cache(
            packed,
            packed.new_empty(3, 64),
            positions,
            *weights,
            key,
            value,
            index,
            slots,
            slots,
            2,
            q_heads,
            heads,
            heads,
            1e-6,
            query_fp8=not prefill,
            has_prefill=prefill,
            compact_a8c4=True,
            a8c4_cache=planes,
            mxfp4_scales=scales,
        )
    assert q.shape == (3, q_heads * 128) and q.dtype == (torch.bfloat16 if prefill else torch.float8_e4m3fn)
    assert iq.shape == (3, heads * 64) and iq.dtype == torch.uint8
    launch = tiled.__getitem__.return_value
    launch.assert_called_once()
    assert launch.call_args.args[-1] is head_major  # HEAD_MAJOR controls both code and scale offsets.
