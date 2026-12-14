# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.ops.triton.msa.minimax_qknorm_rope_cache import minimax_qknorm_rope_cache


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


def test_prefill_only_dispatches_full_packed_pages(monkeypatch):
    import importlib

    module = importlib.import_module(minimax_qknorm_rope_cache.__module__)
    monkeypatch.setattr(module, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(module, "get_vectorcore_num", lambda: 40)
    calls = []
    for name in ("_q16", "_small_heads", "_bf16_prefill_q", "_bf16_prefill_kv", "_minimax_qknorm_rope_cache_kernel"):
        op = MagicMock()
        op.__getitem__.return_value.side_effect = lambda *args, op=name, **kwargs: calls.append(op)
        monkeypatch.setattr(module, name, op)

    n, pages = 16384, 256
    with torch.device("meta"):
        packed = torch.empty(n, 2560, dtype=torch.bfloat16)
        cs = torch.empty(131072, 64, dtype=packed.dtype)
        slots = torch.arange(n)
        w = torch.empty(128, dtype=packed.dtype)
        kv = torch.empty_strided((pages, 128, 1, 128), (33280, 128, 128, 1), dtype=torch.int8)
        ik = torch.empty(pages, 128, 128, dtype=torch.int8)
        ks = torch.empty_strided((pages, 1, 128), (8320, 128, 1))
        scales = dict(k_scale=ks, v_scale=torch.ones(1, 128), index_scale=torch.ones(pages, 128, 1))
    args = (cs, slots, w, w, w, w, kv, kv, ik, slots, slots)
    minimax_qknorm_rope_cache(packed, *args, n, 16, 1, 1, 1e-6, **scales, c8_prefill=True)
    assert calls == ["_q16", "_small_heads"]
    calls.clear()
    minimax_qknorm_rope_cache(packed, *args, n - 1, 16, 1, 1, 1e-6, **scales, c8_prefill=True)
    minimax_qknorm_rope_cache(packed, *args, n, 16, 1, 1, 1e-6, **scales)
    minimax_qknorm_rope_cache(
        packed[:, :2304], *args, n, 16, 1, 1, 1e-6, index_packed=packed[:, 2304:], **scales, c8_prefill=True
    )
    assert calls == ["_minimax_qknorm_rope_cache_kernel"] * 3

    with torch.device("meta"):
        kv = torch.empty(pages, 128, 1, 128, dtype=packed.dtype)
        ik = torch.empty(pages, 128, 128, dtype=packed.dtype)
    args = (cs, slots, w, w, w, w, kv, kv, ik, slots, slots)
    calls.clear()
    minimax_qknorm_rope_cache(packed, *args, n, 16, 1, 1, 1e-6, bf16_prefill=True)
    assert calls == ["_bf16_prefill_q", "_bf16_prefill_kv"]
    calls.clear()
    minimax_qknorm_rope_cache(packed, *args, n, 16, 1, 1, 1e-6)
    minimax_qknorm_rope_cache(packed, *args, n - 1, 16, 1, 1, 1e-6, bf16_prefill=True)
    args = (*args[:6], kv[::2], kv[::2], ik, slots, slots)
    minimax_qknorm_rope_cache(packed, *args, n, 16, 1, 1, 1e-6, bf16_prefill=True)
    assert calls == ["_minimax_qknorm_rope_cache_kernel"] * 3
