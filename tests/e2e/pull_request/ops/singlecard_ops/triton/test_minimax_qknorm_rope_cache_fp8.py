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
    "tokens,split", [(4096, False), (4127, True), (8192, False), (16384, False), (32768, False), (32769, True)]
)
@torch.inference_mode()
def test_mxfp4_index_tile_matches_native_quant_and_scatter(tokens, split):
    from vllm_ascend.models.minimax_m3.ops.msa_m3_mxfp4 import pack_mxfp4_query_and_insert_cache

    require_fp8_device()
    torch.manual_seed(193)
    pages = (tokens + 255) // 128
    slots = torch.randperm(pages * 128, dtype=torch.int32)[:tokens]
    index_slots = slots.flip(0).npu()

    def bf(*shape):
        return torch.randn(shape, dtype=torch.bfloat16).npu()

    def sentinel(*shape):
        return torch.full(shape, 165, device="npu", dtype=torch.uint8)

    k, v = (sentinel(pages, 128, 1, 128).view(torch.float8_e4m3fn) for _ in range(2))
    keys, scales = sentinel(pages, 128, 64), sentinel(pages, 128, 2, 2)
    expected_cache = keys.clone(), scales.clone()
    args = [
        bf(tokens, 2304 if split else 2560),
        bf(tokens, 64),
        torch.arange(tokens).npu(),
        *(bf(128) for _ in range(4)),
        k,
        v,
        None,
        slots.npu(),
        index_slots,
        tokens,
        16,
        1,
        1,
        1e-6,
    ]
    extra = dict(index_packed=bf(tokens, 256) if split else None, query_fp8=True, has_prefill=True)
    scratch = bf(2 * tokens, 128)
    ref, _ = minimax_qknorm_rope_cache(*args, index_query_out=scratch[:tokens], index_key_out=scratch[tokens:], **extra)
    ref_q, ref_s = pack_mxfp4_query_and_insert_cache(expected_cache, scratch, 1, index_slots)
    ref_k, ref_v = k.clone(), v.clone()
    k.view(torch.uint8).fill_(165)
    v.view(torch.uint8).fill_(165)
    args[9] = keys
    qscale = sentinel(tokens, 1, 4)
    q, iq = minimax_qknorm_rope_cache(*args, mxfp4_scales=(qscale, scales), **extra)
    for actual, expected in zip(
        (q, k, v, iq.view(tokens, 1, 64), qscale, keys, scales), (ref, ref_k, ref_v, ref_q, ref_s, *expected_cache)
    ):
        assert_same_bytes(actual, expected)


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


@pytest.mark.parametrize("heads,tokens,prefill", [(2, 135, True), (4, 88, False)])
@torch.inference_mode()
def test_tiled_mxfp4_replay_updates_independent_slots(heads, tokens, prefill):
    """Check both replays against BF16 materialization and native MXFP4 insertion."""
    from vllm_ascend.models.minimax_m3.ops.msa_m3_mxfp4 import pack_mxfp4_query_and_insert_cache

    require_fp8_device()
    torch.manual_seed(193)
    actual = tokens - 2
    q_heads = 16 * heads
    packed = torch.randn(tokens, (q_heads + 3 * heads + 1) * 128, device="npu", dtype=torch.bfloat16)
    weights = [packed.new_empty(128).normal_() for _ in range(4)]
    rope = packed.new_empty(tokens, 64).normal_()
    positions = torch.arange(tokens, device="npu")
    slots = torch.arange(127, 127 + actual, device="npu", dtype=torch.int32)
    index_slots = slots.long().flip(0)
    # Each K/V page includes the codes and its BF16 scale region.
    caches = torch.full((2, 3, 128, heads, 80), 165, device="npu", dtype=torch.uint8)
    keys = torch.full((3, 128, 64), 165, device="npu", dtype=torch.uint8)
    scales = keys.new_full((3, 128, 2, 2), 165)
    expected = caches.clone(), keys.clone(), scales.clone()
    qs = keys.new_empty(tokens, heads, 4)
    scratch = packed.new_empty(tokens * (heads + 1), 128)

    def run(main, index, **kw):
        k, v = main.view(torch.float8_e4m3fn).unbind()
        (pk, sk), (pv, sv) = compact_a8c4_cache_views((k, v))
        return minimax_qknorm_rope_cache(
            packed,
            rope,
            positions,
            *weights,
            k,
            v,
            index,
            slots,
            index_slots,
            actual,
            q_heads,
            heads,
            heads,
            1e-6,
            query_fp8=not prefill,
            has_prefill=prefill,
            compact_a8c4=True,
            a8c4_cache=(pk, pv, sk, sv),
            **kw,
        )

    run(caches, keys, mxfp4_scales=(qs, scales))
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        q, iq = run(caches, keys, mxfp4_scales=(qs, scales))
    for buf in (caches, keys, scales):
        buf.fill_(165)
    for second in (False, True):
        if second:
            # Keep the first writes in place. Mask different rows of each map.
            packed.copy_(torch.randn_like(packed))
            slots[::2] = -1
            index_slots[1::3] = -1
            slots[3] = 7
            index_slots[0] = 11
        graph.replay()
        torch.npu.synchronize()
        ref, _ = run(
            expected[0],
            None,
            index_query_out=scratch[: tokens * heads].view(tokens, -1),
            index_key_out=scratch[tokens * heads :],
        )
        ref_iq, ref_qs = pack_mxfp4_query_and_insert_cache(expected[1:], scratch, heads, index_slots)
        assert_same_bytes(q, ref)
        assert_same_bytes(iq.view(tokens, heads, 64)[:actual], ref_iq)
        assert_same_bytes(qs[:actual], ref_qs)
        for got, want in zip((caches, keys, scales), expected, strict=True):
            assert_same_bytes(got, want)
