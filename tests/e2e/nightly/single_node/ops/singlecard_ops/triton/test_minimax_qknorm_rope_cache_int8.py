# SPDX-License-Identifier: Apache-2.0
"""INT8 (C8) parity tests for minimax_qknorm_rope_cache.

Reference chain, mirroring the separate C8 prepare/insert path:
1. a BF16-mode call of the same kernel provides the post-RoPE index/K rows
   (the separate path also quantizes the post-RoPE BF16 tensor);
2. a CPU amax * (1/127) + round-to-nearest-even chain provides the expected
   (scale, int8) pair; the static per-channel V table is divided out first
   for the main-cache V entries.

Scales, untouched slots, and all other outputs are compared exactly.
INT8 codes use exact round-to-nearest-even comparison.
"""

import gc

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.msa.minimax_qknorm_rope_cache import minimax_qknorm_rope_cache

EPS = 1e-6
MAXPOS = 2048

# Real shapes reachable by MiniMax-M3.1-Flash (tp_size = 1): 64 Q heads,
# 4 KV heads, 4 index heads, head_dim 128, rotary_dim 64. The smaller rows
# cover minimal head counts and odd token boundaries.
TEST_CASES = [
    # (num_tokens, num_q_heads, num_kv_heads, num_index_heads)
    (33, 1, 1, 1),
    (128, 8, 2, 2),
    (512, 64, 4, 4),
    (2048, 64, 4, 4),
]


def _run(
    num_tokens,
    nq,
    nkv,
    nih,
    index_dtype,
    kv_dtype=torch.bfloat16,
    index_scale=None,
    k_scale=None,
    v_scale=None,
    query_scales=None,
):
    """One kernel call with fixed, reproducible inputs.

    Uses separate index projections (index_packed), the production caller
    form for W8A8 QKV with BF16 index weights. Token 7 is a zero-amplitude
    index row; the last tokens carry negative (padding) index slots.
    """
    head_dim, rotary_dim = 128, 64
    num_blocks, block_size = 64, 128
    g = torch.Generator().manual_seed(0)
    packed = torch.randn(num_tokens, (nq + 2 * nkv) * head_dim, generator=g).bfloat16()
    idx_packed = torch.randn(num_tokens, (nih + 1) * head_dim, generator=g).bfloat16()
    idx_packed[7, :] = 0
    w = torch.randn(head_dim, generator=g).bfloat16()
    cos_sin = torch.randn(MAXPOS, rotary_dim, generator=g).float()
    pos = torch.randint(0, MAXPOS, (num_tokens,), generator=g)

    n_valid = max(num_tokens - 5, 1)
    slots = torch.full((num_tokens,), -1, dtype=torch.int64)
    slots[:n_valid] = torch.randperm(num_blocks * block_size, generator=g)[:n_valid]
    islots = torch.full((num_tokens,), -1, dtype=torch.int64)
    islots[:n_valid] = torch.randperm(num_blocks * block_size, generator=g)[:n_valid]

    dev = lambda t: t.to("npu")
    kc = torch.zeros(num_blocks, block_size, nkv, head_dim, dtype=kv_dtype, device="npu")
    vc = torch.zeros(num_blocks, block_size, nkv, head_dim, dtype=kv_dtype, device="npu")
    ic = torch.zeros(num_blocks, block_size, head_dim, dtype=index_dtype, device="npu")
    q, iq = minimax_qknorm_rope_cache(
        dev(packed if query_scales is None else torch.cat([packed, idx_packed], dim=1)),
        dev(cos_sin),
        dev(pos),
        dev(w),
        dev(w),
        dev(w),
        dev(w),
        kc,
        vc,
        ic,
        dev(slots),
        dev(islots),
        num_tokens,
        nq,
        nkv,
        nih,
        EPS,
        index_packed=dev(idx_packed) if query_scales is None else None,
        query_scales=query_scales,
        index_scale=index_scale,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    torch.npu.synchronize()
    return q, iq, kc, vc, ic, islots, slots, n_valid


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Requires Ascend A2/A3",
)
@pytest.mark.parametrize("num_tokens,nq,nkv,nih", TEST_CASES)
def test_minimax_qknorm_rope_cache_int8_index(num_tokens, nq, nkv, nih):
    head_dim = 128
    num_blocks, block_size = 64, 128

    # BF16-mode call: golden post-RoPE index rows and untouched-path outputs.
    q0, iq0, kc0, vc0, ic0, islots, _, _ = _run(num_tokens, nq, nkv, nih, torch.bfloat16)

    # INT8-mode call: int8 index cache plus a ones-initialized FP32 ledger,
    # matching the C8 cache-spec companion allocation.
    ledger = torch.ones(num_blocks * block_size, 1, dtype=torch.float32, device="npu")
    q1, iq1, kc1, vc1, ic8, _, _, _ = _run(num_tokens, nq, nkv, nih, torch.int8, index_scale=ledger)

    # 1) INT8 mode must not disturb any non-index output (constexpr pruning).
    assert torch.equal(q1, q0)
    assert torch.equal(iq1, iq0)
    assert torch.equal(kc1, kc0)
    assert torch.equal(vc1, vc0)

    # 2) Reference quantization from the golden BF16 rows.
    valid = islots >= 0
    slots = islots[valid]
    rows = ic0.view(-1, head_dim)[slots]
    x32 = rows.to(torch.float32)  # same FP32->BF16->FP32 round trip as the kernel
    amax = x32.abs().amax(dim=-1, keepdim=True)
    ref_s = torch.where(amax > 0, amax * (1.0 / 127.0), torch.ones_like(amax))
    ref_q = torch.round(x32 / ref_s).clamp_(min=-127, max=127).to(torch.int8)
    got_q = ic8.view(-1, head_dim)[slots]
    got_s = ledger.view(-1)[slots]

    # Scales are exact.
    assert torch.equal(got_s, ref_s.squeeze(1))
    # Zero-amplitude rows keep scale == 1.0.
    zrow = rows.abs().amax(dim=-1) == 0
    if bool(zrow.any()):
        assert bool((got_s[zrow] == 1.0).all())

    torch.testing.assert_close(got_q, ref_q, rtol=0, atol=0)

    # 3) Untouched slots: cache stays zero, ledger stays at its 1.0 init.
    mask = torch.ones(num_blocks * block_size, dtype=torch.bool)
    mask[slots] = False
    assert int(ic8.view(-1, head_dim)[mask].abs().sum()) == 0
    assert bool((ledger.view(-1)[mask] == 1.0).all())

    gc.collect()
    torch.npu.empty_cache()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Requires Ascend A2/A3",
)
@pytest.mark.parametrize("num_tokens,nq,nkv,nih", TEST_CASES)
def test_minimax_qknorm_rope_cache_int8_main_kv(num_tokens, nq, nkv, nih):
    head_dim = 128
    num_blocks, block_size = 64, 128

    # BF16-mode call: golden post-RoPE K rows and untouched-path outputs.
    q0, iq0, kc0, vc0, ic0, _, slots, _ = _run(num_tokens, nq, nkv, nih, torch.bfloat16)

    # INT8-mode call: int8 main K/V caches, the GBSA [page, head, token]
    # K-scale ledger (ones-initialized, matching the eager scatter fallback),
    # and a fixed static per-channel V table.
    g2 = torch.Generator().manual_seed(1)
    k_scale = torch.ones(num_blocks, nkv, block_size, dtype=torch.float32, device="npu")
    v_scale = (torch.rand(nkv, head_dim, generator=g2) * 0.01 + 0.001).to("npu")
    q1, iq1, kc8, vc8, ic1, _, _, _ = _run(
        num_tokens,
        nq,
        nkv,
        nih,
        torch.bfloat16,
        kv_dtype=torch.int8,
        k_scale=k_scale,
        v_scale=v_scale,
    )

    # 1) INT8 mode must not disturb any non-KV output (constexpr pruning).
    assert torch.equal(q1, q0)
    assert torch.equal(iq1, iq0)
    assert torch.equal(ic1, ic0)

    # 2) Reference quantization from the golden BF16 rows.
    valid = slots >= 0
    sl = slots[valid]
    krows = kc0.view(-1, nkv, head_dim)[sl]
    x32 = krows.to(torch.float32)  # same FP32->BF16->FP32 round trip as the kernel
    amax = x32.abs().amax(dim=-1, keepdim=True)
    ref_s = torch.where(amax > 0, amax * (1.0 / 127.0), torch.ones_like(amax))
    ref_k = torch.round(x32 / ref_s).clamp_(min=-127, max=127).to(torch.int8)
    got_k = kc8.view(-1, nkv, head_dim)[sl]
    torch.testing.assert_close(got_k, ref_k, rtol=0, atol=0)

    # V: divide out the static per-channel table before the same rounding.
    # Both writers divide in FP32 (bf16/fp32 promotion) against the unrounded
    # table, symmetric with the GBSA reader that restores int8 * FP32 table —
    # a BF16 detour would round 3.125 / 0.046875 as 66.5 -> 66 instead of the
    # FP32 66.666 -> 67 and bias dequantized V once calibrated scales dock.
    vrows = vc0.view(-1, nkv, head_dim)[sl].to(torch.float32)
    ref_v = torch.round(vrows / v_scale.unsqueeze(0)).clamp_(min=-127, max=127).to(torch.int8)
    got_v = vc8.view(-1, nkv, head_dim)[sl]
    torch.testing.assert_close(got_v, ref_v, rtol=0, atol=0)

    # 3) K-scale ledger lands at the [page, head, token] address of each slot.
    page, off = sl // block_size, sl % block_size
    got_s = k_scale[page, :, off]
    assert torch.equal(got_s, ref_s.squeeze(-1))
    # Zero-amplitude rows keep scale == 1.0.
    zrow = krows.abs().amax(dim=-1) == 0
    if bool(zrow.any()):
        assert bool((got_s[zrow] == 1.0).all())

    # 4) Untouched slots: caches stay zero, ledger stays at its 1.0 init.
    mask = torch.ones(num_blocks * block_size, dtype=torch.bool)
    mask[sl] = False
    assert int(kc8.view(-1, nkv, head_dim)[mask].abs().sum()) == 0
    assert int(vc8.view(-1, nkv, head_dim)[mask].abs().sum()) == 0
    untouched = torch.nonzero(mask).flatten()
    if untouched.numel():
        up, uo = untouched // block_size, untouched % block_size
        assert bool((k_scale[up, :, uo] == 1.0).all())

    gc.collect()
    torch.npu.empty_cache()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Requires Ascend A2/A3",
)
def test_minimax_qknorm_rope_cache_int8_v_divides_in_fp32():
    """Both V writers must divide in FP32 against the unrounded table.

    Review example: v = 3.125, scale = 0.046875. The exact quotient is
    66.666..., which FP32 rounds to 67. A BF16 detour (table downcast or
    quotient on the BF16 grid) lands on 66.5 and rounds to 66. GBSA restores
    V as int8 * the unrounded FP32 table, so quantizing against anything but
    the unrounded table biases dequantized V; the eager writer and the fused
    kernel share one static per-channel table and must agree element-for-
    element.
    """
    head_dim, rotary_dim = 128, 64
    num_blocks, block_size = 64, 128
    num_tokens, nq, nkv, nih = 33, 1, 1, 1

    g = torch.Generator().manual_seed(0)
    packed = torch.randn(num_tokens, (nq + 2 * nkv) * head_dim, generator=g).bfloat16()
    # V is copied verbatim from the packed row (no norm, no RoPE), so an
    # exact BF16 3.125 in the V lanes reaches the quantizer untouched.
    packed[:, (nq + nkv) * head_dim :] = 3.125
    idx_packed = torch.randn(num_tokens, (nih + 1) * head_dim, generator=g).bfloat16()
    w = torch.randn(head_dim, generator=g).bfloat16()
    cos_sin = torch.randn(MAXPOS, rotary_dim, generator=g).float()
    pos = torch.randint(0, MAXPOS, (num_tokens,), generator=g)
    slots = torch.arange(num_tokens, dtype=torch.int64)

    dev = lambda t: t.to("npu")
    kc = torch.zeros(num_blocks, block_size, nkv, head_dim, dtype=torch.int8, device="npu")
    vc = torch.zeros(num_blocks, block_size, nkv, head_dim, dtype=torch.int8, device="npu")
    ic = torch.zeros(num_blocks, block_size, head_dim, dtype=torch.bfloat16, device="npu")
    k_scale = torch.ones(num_blocks, nkv, block_size, dtype=torch.float32, device="npu")
    v_scale = torch.full((nkv, head_dim), 0.046875, dtype=torch.float32, device="npu")

    minimax_qknorm_rope_cache(
        dev(packed),
        dev(cos_sin),
        dev(pos),
        dev(w),
        dev(w),
        dev(w),
        dev(w),
        kc,
        vc,
        ic,
        dev(slots),
        dev(slots),
        num_tokens,
        nq,
        nkv,
        nih,
        EPS,
        index_packed=dev(idx_packed),
        k_scale=k_scale,
        v_scale=v_scale,
    )
    torch.npu.synchronize()

    got = vc.view(-1, nkv, head_dim)[:num_tokens]
    # Eager reference: BF16 value / BF16-cast table, round in BF16.
    # FP32 reference: exact quotient 66.666... rounds to 67; a BF16 detour
    # would produce 66.
    expected = (
        torch.round(torch.full_like(got, 3.125, dtype=torch.float32) / v_scale.to(torch.float32))
        .clamp_(min=-127, max=127)
        .to(torch.int8)
    )
    assert torch.equal(got, expected), (
        "fused V quantization must divide in FP32 against the unrounded table "
        f"(expected all {expected.flatten()[0].item()}, got {got.flatten()[0].item()} for the review pair)"
    )


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="A3 Indexer CP decode")
@pytest.mark.parametrize("n", [8, 127, 128, 256, 320, 384])
def test_packed_int8_query_scales(n):
    import torch_npu

    scales = tuple(torch.empty((n, h), device="npu", dtype=torch.float32) for h in (16, 4))
    args = (n, 16, 1, 4, torch.int8, torch.int8)

    def run(buffers):
        return _run(
            *args,
            index_scale=torch.ones((64, 128), device="npu"),
            k_scale=torch.ones((64, 1, 128), device="npu"),
            v_scale=torch.ones((1, 128), device="npu"),
            query_scales=buffers,
        )

    ref, actual = run(None), run(scales)
    for i in range(2):
        q, scale = torch_npu.npu_dynamic_quant(ref[i].view(-1, 128))
        if i == 1:
            scale = torch.where(scale > 0, scale, 1.0)
        torch.testing.assert_close(actual[i], q.view_as(actual[i]), rtol=0, atol=0)
        torch.testing.assert_close(scales[i], scale.view_as(scales[i]), rtol=1e-6, atol=0)
    for i in range(2, 5):
        torch.testing.assert_close(actual[i], ref[i], rtol=0, atol=0)


@pytest.mark.parametrize("c8", [False, True])
@pytest.mark.parametrize("scattered", [False, True])
def test_prefill_tile(c8, scattered):
    n = 4096
    pages = n // 128
    gen = torch.Generator().manual_seed(7)

    def rand(*shape):
        return torch.randn(*shape, generator=gen).bfloat16().npu()

    packed = rand(n, 20 * 128)
    original = packed.clone()
    cache = rand(n, 64)
    weights = [rand(128) for _ in range(4)]
    positions = torch.arange(n, device="npu", dtype=torch.int64)
    slots = positions
    if scattered:
        positions = positions.flip(0)
        slots = torch.randperm(n, generator=gen, dtype=torch.int32).npu()
        slots[::17] = -1

    def run(fast):
        dtype = torch.int8 if c8 else torch.bfloat16

        def alloc(shape, stride, dt):
            return torch.empty_strided(shape, stride, dtype=dt, device="npu").zero_()

        stride = 33280 if c8 else 16384
        key, value = [alloc((pages, 128, 1, 128), (stride, 128, 128, 1), dtype) for _ in range(2)]
        index = torch.zeros((pages, 128, 128), dtype=dtype, device="npu")
        scales = {}
        if c8:
            scales = dict(
                k_scale=alloc((pages, 1, 128), (8320, 128, 1), torch.float32),
                index_scale=torch.zeros((pages, 128), device="npu"),
                v_scale=torch.full((1, 128), 0.02, device="npu"),
            )
        q, iq = minimax_qknorm_rope_cache(
            packed,
            cache,
            positions,
            *weights,
            key,
            value,
            index,
            slots,
            slots,
            n,
            16,
            1,
            1,
            EPS,
            c8_prefill=fast and c8,
            bf16_prefill=fast and not c8,
            **scales,
        )
        return (q, iq, key, value, index, *scales.values())

    for actual, golden in zip(run(True), run(False)):
        if not actual.is_floating_point():
            torch.testing.assert_close(actual.cpu(), golden.cpu(), atol=0, rtol=0)
            continue
        rtol, atol, limit = (2**-6, 2**-6, 1.0) if actual.dtype == torch.bfloat16 else (2**-10, 2**-16, 0.01)
        ref = golden.float().cpu()
        err = (actual.float().cpu() - ref).abs()
        assert err.max() <= limit
        assert (err <= atol + rtol * ref.abs()).float().mean() >= 0.99
    torch.testing.assert_close(packed, original, atol=0, rtol=0)
