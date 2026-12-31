# SPDX-License-Identifier: Apache-2.0
"""INT8 (C8) parity tests for minimax_qknorm_rope_cache.

Reference chain, mirroring the separate C8 prepare/insert path:
1. a BF16-mode call of the same kernel provides the post-RoPE index/K rows
   (the separate path also quantizes the post-RoPE BF16 tensor);
2. a CPU amax * (1/127) + round-to-nearest-even chain provides the expected
   (scale, int8) pair; the static per-channel V table is divided out first
   for the main-cache V entries.

Scales, untouched slots, and all other outputs are compared exactly.
int8 entries are compared exactly except for a near-tie tolerance: |dq| <= 1
is accepted only when the fp64 quotient sits within 2^-16 of a .5 boundary.
The kernel rounds quotients with tl.div_rn (IEEE-correctly-rounded division)
and nearbyint (half-to-even); the tolerance is retained because A5 vector
division can still miss an FP32 rounding boundary even with div_rn, and the
pre-div_rn kernels observed one flipped exact tie in 64,896 elements. The
(int8 value, scale) pair stays self-consistent, which is the contract the
scoring operators require.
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
        dev(islots),
        num_tokens,
        nq,
        nkv,
        nih,
        EPS,
        index_packed=dev(idx_packed),
        index_scale=index_scale,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    torch.npu.synchronize()
    return q, iq, kc, vc, ic, islots, slots, n_valid


def _assert_int8_near_tie(got_q, ref_q, rows, ref_s):
    """Exact int8 comparison with the documented near-tie tolerance."""
    dq = (got_q.to(torch.int16) - ref_q.to(torch.int16)).abs()
    bad = dq > 0
    assert not bool(bad.any()) or int(dq.max()) <= 1
    if bool(bad.any()):
        r64 = rows.double() / ref_s.double()
        frac64 = r64 - torch.floor(r64)
        near_tie = (frac64 - 0.5).abs() <= (2.0**-16)
        assert not bool((bad & ~near_tie).any()), "non-tie int8 mismatch"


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

    _assert_int8_near_tie(got_q, ref_q, rows, ref_s)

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
    _assert_int8_near_tie(got_k, ref_k, krows, ref_s)

    # V: divide out the static per-channel table before the same rounding.
    # Both writers divide in FP32 (bf16/fp32 promotion) against the unrounded
    # table, symmetric with the GBSA reader that restores int8 * FP32 table —
    # a BF16 detour would round 3.125 / 0.046875 as 66.5 -> 66 instead of the
    # FP32 66.666 -> 67 and bias dequantized V once calibrated scales dock.
    vrows = vc0.view(-1, nkv, head_dim)[sl].to(torch.float32)
    ref_v = torch.round(vrows / v_scale.unsqueeze(0)).clamp_(min=-127, max=127).to(torch.int8)
    got_v = vc8.view(-1, nkv, head_dim)[sl]
    _assert_int8_near_tie(got_v, ref_v, vrows, v_scale.unsqueeze(0).expand_as(vrows))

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


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="A3 tiled prepare")
@pytest.mark.parametrize("dtype,minimum,tile", [(torch.int8, 1280, 16), (torch.bfloat16, 3584, 32)])
@pytest.mark.parametrize(
    "case",
    [
        "below",
        "at",
        "above",
        "partial",
        "cross_page",
        "invalid",
        "decode_short",
        "decode_at",
        "decode_cp",
        "decode_pad",
        "decode_tail",
    ],
)
def test_a3_tiled_prepare(dtype, minimum, tile, case, monkeypatch):
    _check_a3_tiled_prepare(dtype, minimum, tile, case, monkeypatch, packed_bf16=False)


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="A3 tiled prepare")
@pytest.mark.parametrize("case", ["at", "cross_page", "invalid", "decode_cp", "decode_pad"])
def test_a3_tiled_prepare_packed_bf16(case, monkeypatch):
    _check_a3_tiled_prepare(torch.bfloat16, 3584, 32, case, monkeypatch, packed_bf16=True)


def _check_a3_tiled_prepare(dtype, minimum, tile, case, monkeypatch, *, packed_bf16):
    """Check the actual dispatch and all outputs against the original kernel."""
    from vllm_ascend.ops.triton.msa import minimax_qknorm_rope_cache as op

    decode = case.startswith("decode")
    q_heads, index_heads = (16, 4) if decode else (16, 1)
    tokens = {
        "below": minimum - tile,
        "at": minimum,
        "above": minimum + tile,
        "partial": minimum + 1,
        "cross_page": 13312,
        "invalid": 16384,
        "decode_short": 24,
        "decode_at": 32,
        "decode_cp": 256,
        "decode_pad": 88,
        "decode_tail": 87,
    }[case]
    rng = torch.Generator().manual_seed(7)

    def rand(*shape):
        return torch.randn(*shape, generator=rng).bfloat16().npu()

    packed = rand(tokens, (q_heads + 2 + index_heads + 1) * 128)
    original = packed.clone()
    cos_sin = rand(tokens, 64)
    weights = [rand(128) for _ in range(4)]
    positions = torch.arange(tokens, device="npu")
    slots = positions.clone()
    index_slots = positions.to(torch.int32)
    if case == "cross_page":
        slots = slots.roll(3)
        positions = positions.flip(0)
    elif case == "invalid":
        slots[::17] = -1
        index_slots = torch.randperm(tokens, generator=rng, dtype=torch.int32).npu()
        index_slots[::19] = -1
    actual_tokens = tokens
    if decode:
        positions = positions.flip(0)
        slots = slots.int().roll(3)
        index_slots = index_slots.long().roll(5)
        index_slots[8:32] = -1
        slots[32:36] = -1
        index_slots[36::9] = -1
        if case == "decode_pad":
            actual_tokens -= 3
            slots, index_slots = slots[:actual_tokens], index_slots[:actual_tokens]
    pages = (tokens + 127) // 128

    def launch(tiled):
        index = torch.zeros((pages, 128, 128), device="npu", dtype=dtype)
        scales = {}
        if dtype == torch.int8:
            # Physical C8 page: K, V, then one FP32 K scale per token.
            page = torch.zeros((pages, 128 * (128 + 128 + 4)), device="npu", dtype=dtype)
            k, v, scale = page.split([128 * 128, 128 * 128, 128 * 4], dim=1)
            key, value = k.view(pages, 128, 1, 128), v.view(pages, 128, 1, 128)
            scales = dict(
                k_scale=scale.view(torch.float32).view(pages, 1, 128),
                v_scale=torch.full((1, 128), 0.02, device="npu"),
                index_scale=torch.zeros((pages, 1, 128), device="npu"),
            )
        elif packed_bf16:
            key, value = torch.zeros((pages, 2, 128, 1, 128), device="npu", dtype=dtype).unbind(1)
        else:
            key, value = torch.zeros((2, pages, 128, 1, 128), device="npu", dtype=dtype).unbind()
        q, iq = minimax_qknorm_rope_cache(
            packed,
            cos_sin,
            positions,
            *weights,
            key,
            value,
            index,
            slots,
            index_slots,
            actual_tokens,
            q_heads,
            1,
            index_heads,
            EPS,
            has_prefill=not decode,
            tile_prefill=tiled and not decode,
            tile_decode=tiled and decode,
            **scales,
        )
        return q, iq, key, value, index, *scales.values()

    baseline = launch(False)
    launches = []
    kernel = op._minimax_qknorm_rope_cache_kernel
    run = kernel.run

    def record(*args, **kwargs):
        launches.append(kwargs["ROWS"])
        return run(*args, **kwargs)

    monkeypatch.setattr(kernel, "run", record)
    for actual, expected in zip(launch(True), baseline, strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    expected_tile = 4 if decode else tile
    if case in ("below", "partial", "decode_short", "decode_tail"):
        expected_tile = 1
    assert launches == [expected_tile]
    torch.testing.assert_close(packed, original, atol=0, rtol=0)
