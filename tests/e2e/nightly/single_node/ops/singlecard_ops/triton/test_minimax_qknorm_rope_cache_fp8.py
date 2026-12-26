# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""FP8 main-query differential checks; these tests require an idle Ascend A5."""

import pytest
import torch
import torch_npu  # noqa: F401

from tests.e2e.pull_request.one_card.test_minimax_qknorm_rope_cache import (
    isolated_fused_kernel,  # noqa: F401
    jit_variant_count,
    make_compile_case,
)
from vllm_ascend.ops.triton.msa.minimax_qknorm_rope_cache import minimax_qknorm_rope_cache
from vllm_ascend.ops.triton.msa.msa_m3_compact_a8c4_cache import compact_a8c4_cache_views


def require_fp8_device():
    if not any(tag in torch.npu.get_device_name(0).lower() for tag in ("950", "910_95")):
        pytest.skip("FP8 query output requires A5")


def make_fp8_case(tokens=136, q_heads=16, blocks=4, layout="dense", index_fp8=True, saturation=False):
    blocks = max(blocks, (tokens + 127) // 128)
    args, kwargs = make_compile_case(
        tokens=tokens, actual=max(0, tokens - 3), blocks=blocks, layout=layout, q_heads=q_heads
    )
    if tokens > 1024:
        rope_rows = tokens * (2 if layout == "positions" else 1)
        args[1] = torch.randn((rope_rows, 64), dtype=args[1].dtype, device=args[1].device)
    for position in (7, 8):
        args[position] = args[position].to(torch.float8_e4m3fn)
    if index_fp8:
        args[9] = args[9].to(torch.float8_e4m3fn)
    args[10][::7] = -1
    args[11] = args[10].flip(0)
    if saturation:
        args[3].fill_(400)
        args[1][:, :32] = 1
        args[1][:, 32:] = 0
    return args, kwargs


def assert_same_bytes(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.equal(actual.cpu().contiguous().view(torch.uint8), expected.cpu().contiguous().view(torch.uint8))


@pytest.mark.parametrize(
    "tokens,split,kv_heads,index_heads,prefill,compact,padding,q_heads",
    [
        # A partially filled wide prefill tile and decode schedules that widen Q or KV.
        (1793, False, 1, 1, True, False, 3, 16),
        (112, False, 4, 4, False, True, 1, 64),
        (96, False, 1, 1, False, True, 1, 16),
        (192, False, 1, 1, False, False, 3, 16),
        (4096, False, 1, 1, True, False, 0, 16),
        (4127, True, 1, 1, True, False, 3, 16),
        (8192, False, 1, 1, True, False, 0, 16),
        (16384, False, 1, 1, True, False, 0, 16),
        (32768, False, 1, 1, True, False, 0, 16),
        (32769, True, 1, 1, True, False, 0, 16),
        (88, False, 4, 4, False, True, 0, 64),
        (64, False, 4, 4, False, True, 0, 64),
        (64, False, 4, 4, False, False, 0, 64),
        (88, True, 4, 4, False, False, 3, 64),
        (65, True, 4, 4, False, True, 2, 64),
        (67, False, 2, 2, False, True, 3, 32),
        (64, True, 2, 4, False, False, 3, 32),
        (64, False, 1, 1, False, True, 3, 16),
        (64, False, 1, 4, False, False, 3, 16),
        (129, True, 4, 4, True, True, 0, 64),
        (200, False, 4, 4, True, True, 3, 64),
        (135, False, 2, 2, True, True, 2, 32),
        (129, False, 2, 2, True, False, 3, 32),
        (128, False, 1, 1, True, False, 0, 16),
        (4096, False, 1, 4, True, False, 0, 16),
        (55, True, 1, 4, False, True, 3, 16),
        (273, False, 1, 4, False, True, 1, 16),
        (319, False, 1, 4, False, False, 7, 16),
        (37, False, 1, 1, False, True, 1, 8),
        (88, True, 1, 4, False, False, 3, 8),
        (65, True, 1, 2, False, True, 1, 8),
    ],
)
@torch.inference_mode()
def test_mxfp4_index_tile_matches_native_quant_and_scatter(
    tokens, split, kv_heads, index_heads, prefill, compact, padding, q_heads
):
    from vllm_ascend.models.minimax_m3.ops.msa_m3_mxfp4 import pack_mxfp4_query_and_insert_cache

    require_fp8_device()
    torch.manual_seed(193)
    pages = (tokens + 255) // 128
    slots = torch.randperm(pages * 128, dtype=torch.int32)[:tokens]
    if kv_heads > 1 and not prefill and not split:
        # Cross a page in the first tile, then mix consecutive runs and holes.
        slots = torch.arange(127, 127 + tokens, dtype=torch.int32)
        slots[9::13] = -1
    actual = tokens - padding
    index_slots = slots.flip(0)
    if not prefill:
        index_slots[::7] = -1
    index_slots = index_slots.npu()

    def bf(*shape):
        return torch.randn(shape, dtype=torch.bfloat16).npu()

    def sentinel(*shape):
        return torch.full(shape, 165, device="npu", dtype=torch.uint8)

    main_width = (q_heads + 2 * kv_heads) * 128
    index_width = (index_heads + 1) * 128
    k, v = (sentinel(pages, 128, kv_heads, 80 if compact else 128).view(torch.float8_e4m3fn) for _ in range(2))
    keys, scales = sentinel(pages, 128, 64), sentinel(pages, 128, 2, 2)
    expected_cache = keys.clone(), scales.clone()
    args = [
        bf(tokens, main_width if split else main_width + index_width),
        bf(tokens, 64),
        torch.arange(tokens).npu(),
        *(bf(128) for _ in range(4)),
        k,
        v,
        None,
        slots.npu(),
        index_slots,
        actual,
        q_heads,
        kv_heads,
        index_heads,
        1e-6,
    ]
    extra: dict = dict(
        index_packed=bf(tokens, index_width) if split else None,
        query_fp8=not prefill or kv_heads == 1,
        has_prefill=prefill,
        compact_a8c4=compact,
    )
    if compact:
        (pk, sk), (pv, sv) = compact_a8c4_cache_views((k, v))
        extra["a8c4_cache"] = (pk, pv, sk, sv)
    scratch = bf(tokens * (index_heads + 1), 128)
    q_rows = tokens * index_heads
    ref, _ = minimax_qknorm_rope_cache(
        *args, index_query_out=scratch[:q_rows].view(tokens, -1), index_key_out=scratch[q_rows:], **extra
    )
    ref_q, ref_s = pack_mxfp4_query_and_insert_cache(expected_cache, scratch, index_heads, index_slots[:actual])
    ref_k, ref_v = k.clone(), v.clone()
    k.view(torch.uint8).fill_(165)
    v.view(torch.uint8).fill_(165)
    args[9] = keys
    qscale = sentinel(tokens, index_heads, 4)
    q, iq = minimax_qknorm_rope_cache(*args, mxfp4_scales=(qscale, scales), **extra)
    for result, expected in zip(
        (q, k, v, iq.view(tokens, index_heads, 64)[:actual], qscale[:actual], keys, scales),
        (ref, ref_k, ref_v, ref_q, ref_s, *expected_cache),
    ):
        assert_same_bytes(result, expected)


@pytest.mark.parametrize(
    "tokens,q_heads,layout,index_fp8,saturation",
    [
        (0, 16, "dense", True, False),
        (1, 8, "dense", False, False),
        (8, 16, "packed", True, False),
        (128, 16, "dense", True, False),
        (136, 16, "input", True, False),
        (200, 16, "index_input", False, False),
        (256, 8, "positions", True, False),
        (136, 16, "input", True, True),
        (8000, 16, "dense", True, False),
        (8192, 8, "dense", True, False),
    ],
)
@torch.inference_mode()
def test_fp8_query_matches_native_bf16_clamp_cast(tokens, q_heads, layout, index_fp8, saturation):
    require_fp8_device()
    torch.manual_seed(20261204)
    args, kwargs = make_fp8_case(tokens, q_heads, layout=layout, index_fp8=index_fp8, saturation=saturation)
    baseline_q, baseline_iq = minimax_qknorm_rope_cache(*args, **kwargs)
    expected = baseline_q.clamp(-448, 448).to(torch.float8_e4m3fn)
    saved_iq = baseline_iq.clone()
    saved_caches = [cache.clone() for cache in args[7:10]]
    query, index_query = minimax_qknorm_rope_cache(*args, query_fp8=True, **kwargs)
    torch.npu.synchronize()
    assert_same_bytes(query, expected)
    assert_same_bytes(index_query, saved_iq)
    for cache, saved in zip(args[7:10], saved_caches):
        assert_same_bytes(cache, saved)
    if saturation:
        assert (query.float().abs() == 448).any().item()


@pytest.mark.parametrize("q_heads", [8, 16])
@pytest.mark.parametrize("layout", ["dense", "packed"])
@torch.inference_mode()
def test_fp8_query_maps_nan_to_positive_zero_and_saturates_infinities(q_heads, layout):
    require_fp8_device()
    args, kwargs = make_fp8_case(tokens=128, q_heads=q_heads, layout=layout)
    head_dim = args[3].numel()
    rotary_dim = args[1].shape[-1]
    main_q = args[0][:, : q_heads * head_dim].view(-1, q_heads, head_dim)
    main_q.fill_(1)
    # Inject after the norm reduction and outside RoPE so +/-Inf survive to
    # query conversion, rather than becoming NaN during RMS normalization.
    special = [float("nan"), float("inf"), float("-inf"), 512, -512]
    args[3][rotary_dim : rotary_dim + len(special)] = torch.tensor(special, device="npu", dtype=args[3].dtype)
    zero_dim = rotary_dim + len(special)
    main_q[:, :, zero_dim] = 0.0
    main_q[:, :, zero_dim + 1] = -0.0
    baseline_q, baseline_iq = minimax_qknorm_rope_cache(*args, **kwargs)
    clamped = baseline_q.cpu().clamp(-448, 448)
    expected = clamped.masked_fill(clamped.isnan(), 0.0).to(torch.float8_e4m3fn)
    baseline_heads = baseline_q.cpu().view(-1, q_heads, head_dim)
    # Assert the fixture actually reaches the NaN/Inf conversion boundaries.
    assert torch.isnan(baseline_heads[:, :, rotary_dim]).all()
    assert torch.isposinf(baseline_heads[:, :, rotary_dim + 1]).all()
    assert torch.isneginf(baseline_heads[:, :, rotary_dim + 2]).all()
    expected_heads = expected.float().view(-1, q_heads, head_dim)
    assert (expected_heads[:, :, rotary_dim + 1 : rotary_dim + 5 : 2] == 448).all()
    assert (expected_heads[:, :, rotary_dim + 2 : rotary_dim + 5 : 2] == -448).all()
    assert not torch.signbit(expected_heads[:, :, zero_dim]).any()
    assert torch.signbit(expected_heads[:, :, zero_dim + 1]).all()
    saved_iq = baseline_iq.clone()
    saved_caches = [cache.clone() for cache in args[7:10]]
    query, index_query = minimax_qknorm_rope_cache(*args, query_fp8=True, **kwargs)
    torch.npu.synchronize()
    assert_same_bytes(query, expected)
    assert_same_bytes(index_query, saved_iq)
    for cache, saved in zip(args[7:10], saved_caches):
        assert_same_bytes(cache, saved)


@torch.inference_mode()
def test_fp8_query_graph_replay_reads_changed_inputs():
    require_fp8_device()
    args, kwargs = make_fp8_case(tokens=136)
    minimax_qknorm_rope_cache(*args, query_fp8=True, **kwargs)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        query, index_query = minimax_qknorm_rope_cache(*args, query_fp8=True, **kwargs)
    args[0].mul_(0.75)
    args[2].add_(7)
    graph.replay()
    torch.npu.synchronize()
    actual_query, actual_index = query.clone(), index_query.clone()
    baseline_q, baseline_iq = minimax_qknorm_rope_cache(*args, **kwargs)
    assert_same_bytes(actual_query, baseline_q.clamp(-448, 448).to(torch.float8_e4m3fn))
    assert_same_bytes(actual_index, baseline_iq)


@torch.inference_mode()
def test_query_precision_variants_reuse_runtime_request_sizes(request):
    require_fp8_device()
    kernel, compile_spy = request.getfixturevalue("isolated_fused_kernel")
    for query_fp8 in (False, True):
        args, kwargs = make_fp8_case(tokens=128)
        minimax_qknorm_rope_cache(*args, query_fp8=query_fp8, **kwargs)
    torch.npu.synchronize()
    assert jit_variant_count(kernel) == compile_spy.call_count == 2
    for tokens, actual in ((136, 133), (200, 200), (8, 0)):
        args, kwargs = make_fp8_case(tokens=tokens)
        args[12] = actual
        for query_fp8 in (True, False):
            minimax_qknorm_rope_cache(*args, query_fp8=query_fp8, **kwargs)
    torch.npu.synchronize()
    assert jit_variant_count(kernel) == compile_spy.call_count == 2


@pytest.mark.parametrize("head_major", [False, True])
@torch.inference_mode()
def test_mxfp4_decode_replay_preserves_masked_rows(head_major):
    """Cross a C4 page boundary, then change both slot maps in the captured graph."""
    from vllm_ascend.ops.triton.msa import minimax_qknorm_rope_cache as fused_module

    require_fp8_device()
    tokens, actual = 65, 63
    # Four local KV heads, 64 main Q heads, four index Q heads and one index K.
    packed = torch.ones((tokens, (64 + 8 + 5) * 128), dtype=torch.bfloat16, device="npu")
    weight = packed.new_zeros(128)
    table = packed.new_zeros((1, 64))
    table[:, :32] = 1
    positions = torch.zeros(tokens, dtype=torch.int64, device="npu")
    # Both maps end before the projection. The first tile straddles slots 127 and 128.
    slots = torch.arange(127, 127 + actual, dtype=torch.int32, device="npu")
    index_slots = torch.arange(actual, dtype=torch.int64, device="npu")

    def sentinel(*shape):
        return torch.full(shape, 165, dtype=torch.uint8, device="npu")

    k, v = (sentinel(2, 128, 4, 80).view(torch.float8_e4m3fn) for _ in range(2))
    ik, ks, qs = sentinel(2, 128, 64), sentinel(2, 128, 2, 2), sentinel(tokens, 4, 4)
    (pk, sk), (pv, sv) = compact_a8c4_cache_views((k, v))
    # Exercise both orders independently of the default page allocator.
    shape = (4, 128) if head_major else (128, 4)
    planes = tuple(t.view(2, *shape, t.shape[-1]) for t in (pk, pv, sk, sv))

    def launch(active):
        return minimax_qknorm_rope_cache(
            packed,
            table,
            positions,
            weight,
            weight,
            weight,
            weight,
            k,
            v,
            ik,
            slots,
            index_slots,
            active,
            64,
            4,
            4,
            1e-6,
            query_fp8=True,
            compact_a8c4=True,
            a8c4_cache=planes,
            mxfp4_scales=(qs, ks),
        )

    kernel = fused_module._minimax_qknorm_rope_cache_tiled_kernel
    launch(actual)
    variants = jit_variant_count(kernel)
    launch(0)
    launch(1)
    assert variants > 0 and jit_variant_count(kernel) == variants
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        q, iq = launch(actual)

    buffers = (k.view(torch.uint8), v.view(torch.uint8), ik, ks)
    for buf in buffers:
        buf.fill_(165)
    expected = [buf.cpu().clone() for buf in buffers]
    for sign in (1, -1):
        if sign < 0:
            packed.neg_()
            slots[::2] = -1
            index_slots[1::2] = -1
        graph.replay()
        torch.npu.synchronize()

        # Identity rotation and zero weights leave +/-1 after BF16 rounding.
        # C4 represents 6 * BF16(1/6), MXFP4 represents 4 * 2^-2 (E8M0 byte 125).
        c4, mx = (0x77, 0x66) if sign > 0 else (0xFF, 0xEE)
        main = slots.cpu()
        main = main[main >= 0].long()
        index = index_slots.cpu()
        index = index[index >= 0]
        for cache in expected[:2]:
            data, scales = cache.flatten(1).split([128 * 4 * 64, 128 * 4 * 16], dim=1)
            codes = data.view(2, *shape, 64)
            factors = scales.view(torch.bfloat16).view(2, *shape, 8)
            if head_major:
                codes, factors = codes.transpose(1, 2), factors.transpose(1, 2)
            codes[main // 128, main % 128] = c4
            factors[main // 128, main % 128] = 1 / 6
        expected[2].view(-1, 64)[index] = mx
        expected[3].view(-1, 4)[index] = 125
        for got, reference in zip(buffers, expected):
            assert_same_bytes(got, reference)
        assert (q.cpu().float() == sign).all()
        assert (iq.cpu() == mx).all()
        assert (qs.cpu() == 125).all()
