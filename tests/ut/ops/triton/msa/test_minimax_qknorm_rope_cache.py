# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import pytest
import torch

from vllm_ascend.ops.triton.msa.minimax_qknorm_rope_cache import (
    _supports_tiled_kv,
    minimax_qknorm_rope_cache,
)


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
