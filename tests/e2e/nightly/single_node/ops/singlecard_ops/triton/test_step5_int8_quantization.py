# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A3 Step5 INT8 producers against CPU math and native DynamicQuant.

Norm/RoPE and summary aggregation use independent CPU math. Quantization
uses CANN DynamicQuant as its exact oracle for in-range scales:
CPU FP32 division can differ at half-way boundaries from Ascend lowering.
Query integers/scales are exact. Uniform-weight summaries are exact;
nonuniform-weight summaries allow at most one integer code and require 99%
exact codes, plus the BF16-stage tolerance for scales. Cache guards, scale
padding, untouched regions, metadata and ring writes are always exact.
"""

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.step5.ops.generic_block_sparse_attention import (
    gbsa_expected_counts,
    gbsa_sparse_attention,
    gbsa_sparse_attention_metadata,
)
from vllm_ascend.models.step5.ops.indexer_region_score import indexer_score_topk
from vllm_ascend.models.step5.summary_cache import bind_int8_summary_cache
from vllm_ascend.ops.triton.step5.indexer_qkz_norm_rope import fused_indexer_qkz_norm_rope
from vllm_ascend.ops.triton.step5.quantization import quantize_step5_indexer_query
from vllm_ascend.ops.triton.step5.summary_update import (
    build_prefill_groups,
    update_decode,
    update_prefill,
    update_verify,
)

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="Requires Ascend A3")

PROXY = 256
REGION = 8
PAGE_TOKENS = 128
REGIONS_PER_PAGE = PAGE_TOKENS // REGION
REGION_BYTES = PROXY + 32
CAPACITY = 16


def _quantize_reference(values):
    vector = values.ndim == 1
    source = values.unsqueeze(0) if vector else values
    quantized, scale = torch_npu.npu_dynamic_quant(source.contiguous().npu(), dst_type=torch.int8)
    quantized, scale = quantized.cpu(), scale.cpu().half()
    return (quantized[0], scale[0]) if vector else (quantized, scale)


def test_empty_query():
    codes, scales = quantize_step5_indexer_query(torch.empty((0, 4, PROXY), dtype=torch.bfloat16, device="npu"))
    assert codes.shape == (0, 4, PROXY) and codes.dtype == torch.int8
    assert scales.shape == (0, 4) and scales.dtype == torch.float16


@pytest.mark.parametrize("shape", [(1, 1, PROXY), (1, 17, PROXY), (129, 4, PROXY)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_query_dynamic_quant(shape, dtype):
    generator = torch.Generator().manual_seed(27)
    # Noncontiguous final-dimensional view exercises the wrapper copy.
    backing = torch.randn((*shape[:-1], 2 * PROXY), generator=generator).to(dtype)
    query = backing[..., ::2]
    query.reshape(-1, PROXY)[0].zero_()
    expected, expected_scale = _quantize_reference(query)
    actual, actual_scale = quantize_step5_indexer_query(backing.npu()[..., ::2])
    assert actual.dtype == torch.int8 and actual_scale.dtype == torch.float16
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_scale.cpu(), expected_scale, rtol=0, atol=0)


def test_query_rejects_fp32():
    with pytest.raises(TypeError, match="BF16 or FP16"):
        quantize_step5_indexer_query(torch.zeros((1, 1, PROXY), dtype=torch.float32))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_query_scale_limits(dtype):
    # Independent codes at the FP16 scale floor, including a partial final block.
    query = torch.zeros((1, 17, PROXY), dtype=dtype)
    codes = torch.zeros_like(query, dtype=torch.int8)
    scales = torch.zeros((1, 17), dtype=torch.float16)
    query[0, 1, :2] = torch.tensor([127.0, -1.0]) * 2**-24
    query[0, 16, :2] = torch.tensor([2.0**-19, -(2.0**-20)])
    codes[0, 1, :2] = torch.tensor([127, -1])
    codes[0, 16, :2] = torch.tensor([32, -16])
    scales[0, [1, 16]] = 2**-24
    if dtype == torch.bfloat16:
        # The unbounded reciprocal overflows FP32 even though this input is finite.
        query[0, 2, 0] = 2**-125
        scales[0, 2] = 2**-24
        query[0, 3, :2] = torch.tensor([1.0, -1.0]) * torch.finfo(dtype).max
        codes[0, 3, :2] = torch.tensor([127, -127])
        scales[0, 3] = 65504.0
    actual, actual_scales = quantize_step5_indexer_query(query.npu())
    torch.testing.assert_close(actual.cpu(), codes, rtol=0, atol=0)
    torch.testing.assert_close(actual_scales.cpu(), scales, rtol=0, atol=0)


@pytest.mark.parametrize(
    "competitor,peak,detail,expected_codes,expected_scale",
    [
        (32768.0, 2.0**24, 65536.0, (127, 1), 65504.0),
        (0.0, 0.0, 2.0**-19, (0, 32), 2.0**-24),
    ],
)
def test_extreme_summary_scale_topk(competitor, peak, detail, expected_codes, expected_scale):
    # Close two regions with constant keys and uniform weights. Only the second
    # coordinate contributes to the score. Clipping the stored scale alone
    # loses this coordinate in the large row and selects the wrong region.
    keys = torch.zeros((2, PROXY), dtype=torch.bfloat16)
    keys[:, :2] = torch.tensor([[0.0, competitor], [peak, detail]])
    ring = torch.zeros((2, CAPACITY, 2 * PROXY), dtype=keys.dtype)
    ring[:, :, :PROXY] = keys[:, None, :]
    slots = torch.tensor([REGION - 1, 2 * REGION - 1], dtype=torch.int64).npu()
    bases = torch.tensor([0, CAPACITY], dtype=torch.int64).npu()
    backing = torch.zeros((1, REGIONS_PER_PAGE, REGION_BYTES), dtype=torch.uint8, device="npu")
    mean = backing[..., :PROXY].view(torch.int8)
    scales = backing[..., PROXY:].view(torch.float16)[..., :1]
    update_decode(
        keys.npu(),
        torch.zeros_like(keys).npu(),
        slots,
        slots,
        bases,
        mean,
        ring.flatten(0, 1).npu(),
        CAPACITY,
        mean_scale=scales,
    )
    assert mean[0, 1, :2].cpu().tolist() == list(expected_codes)
    assert scales[0, 1, 0].cpu().item() == expected_scale

    query = torch.zeros((1, 1, PROXY), dtype=keys.dtype)
    query[0, 0, 1] = 1.0
    q, q_scale = quantize_step5_indexer_query(query.npu())
    ids = indexer_score_topk(
        q.unsqueeze(1),
        q_scale.unsqueeze(1).float(),
        mean.unsqueeze(2),
        block_table=torch.tensor([[0]], dtype=torch.int32).npu(),
        cu_seq_lens=torch.tensor([0, 1], dtype=torch.int32).npu(),
        actual_kv_lengths=torch.tensor([2 * REGION + 1], dtype=torch.int32).npu(),
        max_region_len=REGIONS_PER_PAGE,
        topk=1,
        summary_scale=scales,
    )
    assert ids.cpu().tolist() == [[1]]


def test_query_rounding_uses_fp32_factor_and_ties_to_even():
    query = torch.zeros((1, 17, PROXY), dtype=torch.bfloat16)
    query[0, 0, -1] = 3.8125
    query[0, 0, :2] = torch.tensor([1.90625, -1.90625])
    query[0, 1, -1] = 127.0
    query[0, 1, :8] = torch.tensor([0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, -3.5])
    # Regression: scalar and row-vector division lowering differed here on
    # A3. Native arithmetic may produce +/-63 although exact-real RNE is 64.
    query[0, 2, 0] = 4.3125
    query[0, 2, 1:3] = torch.tensor([2.15625, -2.15625])
    expected, expected_scale = _quantize_reference(query)
    rounded_scale_division = (
        torch.round(query[0, 0].float() / expected_scale[0, 0].float()).clamp(-127, 127).to(torch.int8)
    )
    assert not torch.equal(expected[0, 0], rounded_scale_division), "Fixture must expose early FP16 scale rounding"
    # The max=127 row has exact unit scale: FP64 supplies an independent
    # ties-to-even oracle without CPU/NPU FP32 reciprocal-rounding ambiguity.
    mathematical = torch.round(query[0, 1].double()).to(torch.int8)
    torch.testing.assert_close(expected[0, 1], mathematical, rtol=0, atol=0)
    actual, scales = quantize_step5_indexer_query(query.npu())
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(scales.cpu(), expected_scale, rtol=0, atol=0)


def _bf16_norm_rope_reference(q, k, z, qw, kw, kb, cache, positions, heads):
    tokens = q.shape[0]
    dtype = q.dtype
    qf = q.reshape(tokens, heads, PROXY).float()
    qn = (qf * torch.rsqrt(qf.square().mean(-1, keepdim=True) + 1e-6) * (qw.float() + 1)).to(dtype)
    kf = k.reshape(tokens, 1, PROXY).float()
    centered = kf - kf.mean(-1, keepdim=True)
    kn = (centered * torch.rsqrt(centered.square().mean(-1, keepdim=True) + 1e-6) * kw.float() + kb.float()).to(dtype)
    angles = cache[positions.long()].float()

    def rope(values):
        result = values.float()
        real, imaginary = result[..., :16].clone(), result[..., 16:32].clone()
        cos, sin = angles[:, None, :16], angles[:, None, 16:32]
        result[..., :16] = real * cos - imaginary * sin
        result[..., 16:32] = real * sin + imaginary * cos
        return result.to(dtype).reshape(tokens, -1)

    return rope(qn), rope(kn), z


def _rope_cache(dtype):
    inv_freq = 1 / (1e7 ** (torch.arange(0, 32, 2).float() / 32))
    angles = torch.arange(64).float()[:, None] * inv_freq[None, :]
    return torch.cat((angles.cos(), angles.sin()), dim=-1).to(dtype)


@pytest.mark.parametrize("heads", [1, 4, 16])
@pytest.mark.parametrize("position_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_indexer_input_precision_output_before_int8(heads, position_dtype, dtype):
    generator = torch.Generator().manual_seed(31)
    tokens = 17
    packed = torch.randn((tokens, (heads + 2) * PROXY + 16), generator=generator).to(dtype)
    qw = (torch.randn(PROXY, generator=generator) * 0.1).to(dtype)
    kw = (torch.randn(PROXY, generator=generator) * 0.1 + 1).to(dtype)
    kb = (torch.randn(PROXY, generator=generator) * 0.1).to(dtype)
    cache = _rope_cache(dtype)
    positions = torch.arange(7, 7 + tokens, dtype=position_dtype)

    def split(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            value[:, : heads * PROXY],
            value[:, heads * PROXY : (heads + 1) * PROXY],
            value[:, (heads + 1) * PROXY : (heads + 2) * PROXY],
        )

    expected = _bf16_norm_rope_reference(*split(packed), qw, kw, kb, cache, positions, heads)
    positions_npu = positions.npu()
    actual = fused_indexer_qkz_norm_rope(
        *split(packed.npu()),
        qw.npu(),
        kw.npu(),
        cache.npu(),
        positions_npu,
        kb.npu(),
        head_dim=PROXY,
        num_q_heads=heads,
        num_k_heads=1,
        rotary_dim=32,
        q_output_dtype=dtype,
    )
    for value, reference in zip(actual[:2], expected[:2]):
        assert value.dtype == dtype
        difference = (value.cpu().float() - reference.float()).abs()
        tolerance = 2**-6 if dtype == torch.bfloat16 else 2**-9
        maximum = 1.0 if dtype == torch.bfloat16 else 0.1
        assert (difference <= tolerance + tolerance * reference.float().abs()).float().mean() >= 0.99
        assert difference.max() <= maximum
    torch.testing.assert_close(actual[2].cpu(), expected[2], rtol=0, atol=0)
    torch.testing.assert_close(positions_npu.cpu(), positions, rtol=0, atol=0)


def _make_verify_attention(positions, table, starts, lengths):
    """Schedule the two-token GBSA step once outside capture, as the metadata builder does."""
    heads, dim = 8, 192
    cu_q = starts.long()
    counts = gbsa_expected_counts(positions, groups=1, region_size=REGION, topk=1)
    metadata = gbsa_sparse_attention_metadata(
        counts,
        num_heads=heads,
        num_kv_groups=1,
        head_dim=dim,
        region_size=REGION,
        topk=1,
        cu_seqlens_q=cu_q,
        seqused_kv=lengths,
        max_query_len=2,
        max_pages=1,
        page_size=PAGE_TOKENS,
    )
    # Equal logits make GBSA average the selected eight values and one zero at position 16.
    query = torch.zeros((2, heads, dim), dtype=torch.bfloat16, device="npu")
    keys = query.new_zeros((1, PAGE_TOKENS, 1, dim))
    values = torch.zeros_like(keys)
    values[:, :REGION] = -1
    values[:, REGION : 2 * REGION] = 1

    def attend(ids):
        return gbsa_sparse_attention(
            query,
            keys,
            values,
            ids,
            positions,
            table,
            cu_q,
            lengths,
            metadata,
            num_kv_groups=1,
            region_size=REGION,
            softmax_scale=dim**-0.5,
        )

    return attend


@torch.inference_mode()
def test_step5_int8_verify_graph_replays_summary_and_attention():
    """Position 15 closes region 1, which first competes with region 0 at position 16."""
    dtype = torch.bfloat16
    positions = torch.tensor([15, 16], dtype=torch.int64, device="npu")
    starts = torch.tensor([0, 2], dtype=torch.int32, device="npu")
    lengths = torch.tensor([17], dtype=torch.int32, device="npu")
    table = torch.tensor([[0]], dtype=torch.int32, device="npu")
    bases = torch.zeros_like(positions)
    attend = _make_verify_attention(positions, table, starts, lengths)
    backing = torch.zeros((1, 1, REGIONS_PER_PAGE, REGION_BYTES), dtype=torch.uint8, device="npu")
    summary = bind_int8_summary_cache(backing)
    summary.mean[0, 0, 32:34] = 1
    summary.scale[0, 0] = 1
    ring = torch.zeros((CAPACITY, 2 * PROXY), dtype=dtype, device="npu")

    # Four nonzero entries give mean 0 and variance 1. K has a large gain on
    # channel 32 and a tiny bias on 33. Seven zero ring rows divide it by 8.
    raw = torch.zeros((2, 5, PROXY), dtype=dtype, device="npu")
    raw[:, :4, 0] = 8
    raw[:, :4, 1:3] = -8
    zeros = torch.zeros(PROXY, dtype=dtype, device="npu")
    kw, kb = torch.zeros_like(zeros), torch.zeros_like(zeros)
    kw[32], kb[33] = 2.0**24, 2.0**-16
    qkz = raw[:, :4].view(2, 4 * PROXY), raw[:, 4], raw.new_zeros((2, PROXY))
    rope = _rope_cache(dtype).npu()

    def prepare(channel):
        raw[:, :4, 32:34].zero_()
        raw[:, :4, channel] = 8
        if channel == 32:
            raw[:, 4].copy_(raw[:, 0])
        else:
            raw[:, 4].zero_()
        backing[0, 0, 1].fill_(0xA5)  # Each replay must rewrite the full summary row.

    def run():
        q, k, logits = fused_indexer_qkz_norm_rope(
            *qkz,
            zeros,
            kw,
            rope,
            positions,
            kb,
            head_dim=PROXY,
            num_q_heads=4,
            num_k_heads=1,
            rotary_dim=32,
            q_output_dtype=dtype,
        )
        codes, scales = quantize_step5_indexer_query(q.view(2, 4, PROXY))
        update_verify(
            k.unsqueeze(1),
            logits.unsqueeze(1),
            positions,
            starts,
            lengths,
            bases,
            summary.mean,
            ring,
            CAPACITY,
            mean_scale=summary.scale,
        )
        ids = indexer_score_topk(
            codes.unsqueeze(1),
            scales.float().unsqueeze(1) * 0.5,
            summary.mean.unsqueeze(2),
            table,
            starts,
            lengths,
            max_region_len=REGIONS_PER_PAGE,
            topk=1,
            summary_scale=summary.scale,
        )
        return codes, scales, backing, ids, attend(ids)

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    graph = torch.npu.NPUGraph()
    try:
        with torch.npu.stream(stream):
            expected = {}
            for channel, code, scale, winner in ((32, 127, 65504.0, 1), (33, 32, 2**-24, 0)):
                prepare(channel)
                expected[channel] = tuple(t.cpu() for t in run())
                *_, ids, output = expected[channel]
                assert summary.mean[0, 1, channel].cpu().item() == code
                assert summary.scale[0, 1, 0].cpu().item() == scale
                assert ids.tolist() == [[0], [winner]]
                value = 8 / 9 if winner else -8 / 9
                assert (output[1].float() - value).abs().max() < 0.01
            prepare(32)
        torch.npu.synchronize()
        with torch.npu.graph(graph, stream=stream):
            captured = run()
        for channel in (32, 33, 32):
            prepare(channel)
            torch.npu.synchronize()
            graph.replay()
            torch.npu.synchronize()
            torch.testing.assert_close(tuple(t.cpu() for t in captured), expected[channel], rtol=0, atol=0)
    finally:
        torch.npu.synchronize()
        graph.reset()


def _summary_fixture(operation, weighted):
    generator = torch.Generator().manual_seed(47)
    starts = [7, 127, 6, 7, 7] if operation == "decode" else [6, 126, 7, 6, 6]
    length = {"decode": 1, "verify": 3, "prefill": 17}[operation]
    batch = len(starts)
    blocks_per_request = 3
    positions = torch.tensor(
        [position for start in starts for position in range(start, start + length)], dtype=torch.int64
    )
    slots = torch.tensor(
        [
            request * blocks_per_request * PAGE_TOKENS + position
            for request, start in enumerate(starts)
            for position in range(start, start + length)
        ],
        dtype=torch.int64,
    )
    bases = torch.tensor([request * CAPACITY for request in range(batch) for _ in range(length)], dtype=torch.int64)
    slots[3 * length : 4 * length] = -1
    bases[4 * length :] = -1
    query_start = torch.arange(batch + 1, dtype=torch.int32) * length
    seq_lens = torch.tensor([start + length for start in starts], dtype=torch.int32)
    key = (torch.randint(-100, 101, (batch * length, 1, PROXY), generator=generator).float() / 16).bfloat16()
    z = (torch.randn(key.shape, generator=generator) * 0.5).bfloat16() if weighted else torch.zeros_like(key)
    ring = (torch.randint(-100, 101, (batch * CAPACITY, 2 * PROXY), generator=generator).float() / 16).bfloat16()
    ring[:, PROXY:] = (torch.randn((batch * CAPACITY, PROXY), generator=generator) * 0.5).bfloat16() if weighted else 0
    backing = torch.full((batch * blocks_per_request, REGIONS_PER_PAGE + 2, REGION_BYTES), 0xA5, dtype=torch.uint8)
    metadata = torch.full((batch * length, 10), -1, dtype=torch.int64)
    metadata[:, 1] = REGION
    for request, start in enumerate(starts):
        for local_row in range(length):
            row = request * length + local_row
            position = start + local_row
            if local_row and position % REGION:
                continue
            for offset in range(REGION):
                member = row + offset - position % REGION
                if offset >= position % REGION and member < (request + 1) * length and slots[member] >= 0:
                    metadata[row, 2 + offset] = member
                    metadata[row, 1] = min(int(metadata[row, 1]), offset)
                    metadata[row, 0] = max(int(metadata[row, 0]), int(slots[member]) // REGION)
    ring_slots = torch.tensor(
        [
            request * CAPACITY + position % CAPACITY if request < 3 and position >= start + length - CAPACITY else -1
            for request, start in enumerate(starts)
            for position in range(start, start + length)
        ],
        dtype=torch.int64,
    )
    # Inactive requests also have invalid summary slots, matching production's
    # paired summary/ring mapping contract. Decode/verify separately exercise
    # a negative ring base with a nonnegative summary slot.
    if operation == "prefill":
        slots[4 * length :] = -1
        metadata[4 * length :, 0] = -1
        metadata[4 * length :, 1] = REGION
        metadata[4 * length :, 2:] = -1
    return dict(
        starts=starts,
        length=length,
        key=key,
        z=z,
        ring=ring,
        backing=backing,
        positions=positions,
        slots=slots,
        bases=bases,
        query_start=query_start,
        seq_lens=seq_lens,
        metadata=metadata,
        ring_slots=ring_slots,
    )


def _summary_reference(fixture, operation):
    reference = fixture["backing"].clone()
    ring = fixture["ring"].clone()
    touched = []
    key, z = fixture["key"][:, 0], fixture["z"][:, 0]

    def close(slot, keys, zs):
        zs = torch.stack(zs).float()
        keys = torch.stack(keys).float()
        weight = torch.exp(zs - zs.max())
        summary = ((weight * keys).sum(0) / weight.sum(0).clamp_min(1e-20)).bfloat16()
        quantized, scale = _quantize_reference(summary)
        page, region = slot // PAGE_TOKENS, slot % PAGE_TOKENS // REGION
        reference[page, region, :PROXY] = quantized.view(torch.uint8)
        reference[page, region, PROXY:] = 0
        reference[page, region, PROXY : PROXY + 2] = scale.reshape(1).view(torch.uint8)
        touched.append((page, region))

    for request, start in enumerate(fixture["starts"]):
        for local_row in range(fixture["length"]):
            row = request * fixture["length"] + local_row
            slot, base, position = (int(fixture[name][row]) for name in ("slots", "bases", "positions"))
            if slot < 0 or base < 0:
                continue
            if operation == "verify":
                ring[base + position % CAPACITY, :PROXY] = key[row]
                ring[base + position % CAPACITY, PROXY:] = z[row]
            if position % REGION == REGION - 1:
                keys, zs = [], []
                for history in range(position - REGION + 1, position + 1):
                    if operation == "prefill" and history >= start:
                        source = request * fixture["length"] + history - start
                        keys.append(key[source])
                        zs.append(z[source])
                    elif operation == "decode" and history == position:
                        keys.append(key[row])
                        zs.append(z[row])
                    else:
                        keys.append(ring[base + history % CAPACITY, :PROXY])
                        zs.append(ring[base + history % CAPACITY, PROXY:])
                close(slot, keys, zs)
            elif operation == "decode":
                ring[base + position % CAPACITY, :PROXY] = key[row]
                ring[base + position % CAPACITY, PROXY:] = z[row]
    if operation == "prefill":
        for row, slot in enumerate(fixture["ring_slots"].tolist()):
            if slot >= 0:
                ring[slot, :PROXY] = key[row]
                ring[slot, PROXY:] = z[row]
    return reference, ring, touched


@pytest.mark.parametrize("operation", ["decode", "verify", "prefill"])
@pytest.mark.parametrize("scenario", ["zero", "uniform_exact", "native_halfway", "weighted"])
def test_int8_summary_and_padded_scales(operation, scenario):
    weighted = scenario == "weighted"
    fixture = _summary_fixture(operation, weighted)
    if scenario == "zero":
        fixture["key"].zero_()
        fixture["ring"][:, :PROXY].zero_()
    elif scenario == "native_halfway":
        # Constant eight-row means isolate quantization from exp/reduction:
        # the same row must get the same codes from query and all summaries.
        row = torch.zeros(PROXY, dtype=torch.bfloat16)
        row[0] = 4.3125
        row[1:3] = torch.tensor([2.15625, -2.15625])
        fixture["key"].copy_(row.view(1, 1, PROXY))
        fixture["ring"][:, :PROXY].copy_(row)
    expected, expected_ring, touched = _summary_reference(fixture, operation)
    assert touched, "Each scenario must actually close a region"
    device = {name: value.npu() for name, value in fixture.items() if isinstance(value, torch.Tensor)}
    mean = device["backing"][:, :REGIONS_PER_PAGE, :PROXY].view(torch.int8)
    mean_scale = device["backing"][:, :REGIONS_PER_PAGE, PROXY:].view(torch.float16)[..., :1]
    key, z = device["key"], device["z"]
    if operation == "decode":
        update_decode(
            key[:, 0],
            z[:, 0],
            device["slots"],
            device["positions"],
            device["bases"],
            mean,
            device["ring"],
            CAPACITY,
            mean_scale=mean_scale,
        )
    elif operation == "verify":
        update_verify(
            key,
            z,
            device["slots"],
            device["query_start"],
            device["seq_lens"],
            device["bases"],
            mean,
            device["ring"],
            CAPACITY,
            mean_scale=mean_scale,
        )
    else:
        owners = torch.arange(len(fixture["starts"]), dtype=torch.int32, device="npu").repeat_interleave(
            fixture["length"]
        )
        metadata = build_prefill_groups(device["slots"], device["positions"], owners, device["query_start"])
        torch.testing.assert_close(metadata.cpu(), fixture["metadata"], rtol=0, atol=0)
        update_prefill(
            key,
            z,
            metadata,
            device["positions"],
            device["bases"],
            device["ring_slots"],
            mean,
            device["ring"],
            CAPACITY,
            mean_scale=mean_scale,
        )
    actual = device["backing"].cpu()
    if not weighted:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    else:
        guards = torch.ones_like(expected, dtype=torch.bool)
        for page, region in touched:
            a = actual[page, region, :PROXY].view(torch.int8).short()
            b = expected[page, region, :PROXY].view(torch.int8).short()
            assert ((a - b).abs() <= 1).all()
            assert (a == b).float().mean() >= 0.99
            torch.testing.assert_close(
                actual[page, region, PROXY : PROXY + 2].view(torch.float16).float(),
                expected[page, region, PROXY : PROXY + 2].view(torch.float16).float(),
                rtol=2**-6,
                atol=2**-24,
            )
            guards[page, region, : PROXY + 2] = False
        torch.testing.assert_close(actual[guards], expected[guards], rtol=0, atol=0)
    torch.testing.assert_close(device["ring"].cpu(), expected_ring, rtol=0, atol=0)
