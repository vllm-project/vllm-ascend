# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check chunk-relative Engram lookup with NPU-resident pointer tables."""

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.engram_lookup import _engram_host_uva_gather_dequant_kernel
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


@pytest.mark.parametrize("row_offset", [0, 3])
@pytest.mark.parametrize(
    "dtype,output_dtype",
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.int8, torch.bfloat16),
        pytest.param(
            torch.float8_e4m3fn,
            torch.bfloat16,
            marks=pytest.mark.skipif(
                get_ascend_device_type() != AscendDeviceType.A5, reason="Native MXFP8 Engram is qualified on A5 only"
            ),
        ),
        (torch.int8, torch.float32),
    ],
)
def test_engram_chunk_offset(row_offset, dtype, output_dtype):
    quantized = dtype != torch.bfloat16
    mxfp8 = dtype == torch.float8_e4m3fn
    # Four-row chunks make an unaligned slice cross several chunk boundaries.
    # Width and quantization group match DeepSeek V4.1 Engram.
    chunk, width, group, vocab_start, owned_rows = 4, 256, 32, 10, 7
    num_chunks = (row_offset + owned_rows + chunk - 1) // chunk
    chunks = [
        (torch.arange(chunk * width, dtype=torch.int32).reshape(chunk, width) + i * chunk * width)
        .remainder(255)
        .sub(127)
        .to(dtype)
        .npu()
        for i in range(num_chunks)
    ]
    ptrs = torch.tensor([x.data_ptr() for x in chunks], dtype=torch.int64, device="npu")
    scales = [
        (
            torch.arange(chunk * (width // group), dtype=torch.float32).reshape(chunk, -1).remainder(7).add(1).mul(0.5)
            + i
        ).npu()
        for i in range(num_chunks)
    ]
    if mxfp8:
        scales = [torch.full_like(x, 128, dtype=torch.uint8) for x in scales]
    scale_ptrs = torch.tensor([x.data_ptr() for x in scales], dtype=torch.int64, device="npu")
    ids = torch.tensor([[9, 10, 11, 13, 14, 16, 17]], dtype=torch.int64, device="npu")
    out = torch.empty((ids.numel(), width), dtype=output_dtype, device="npu")
    init_device_properties_triton()
    _engram_host_uva_gather_dequant_kernel[(ids.numel(),)](
        ptrs,
        scale_ptrs if quantized else None,
        ids,
        out,
        ids.numel(),
        vocab_start,
        vocab_start + owned_rows,
        ids.stride(0),
        CHUNK=chunk,
        ROW_OFFSET=row_offset,
        WIDTH=width,
        GROUP=group,
        HEAD_START=0,
        LOCAL_HEADS=ids.numel(),
        PAD_HEADS=ids.numel(),
        QUANTIZED=quantized,
        MXFP8=mxfp8,
        num_warps=4,
    )
    rows = [index - vocab_start + row_offset for index in (10, 11, 13, 14, 16)]
    expected_rows = []
    for local in rows:
        chunk_index, row_index = divmod(local, chunk)
        value = chunks[chunk_index][row_index].float()
        if quantized:
            scale = scales[chunk_index][row_index]
            if mxfp8:
                scale = torch.exp2(scale.float() - 127)
            value = value.unflatten(-1, (width // group, group)).mul(scale[:, None]).flatten()
        expected_rows.append(value.bfloat16().cpu())
    zero = torch.zeros(width, dtype=torch.bfloat16)
    expected = torch.stack([zero, *expected_rows, zero])
    torch.testing.assert_close(out.cpu(), expected.to(output_dtype), rtol=0, atol=0)


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="MXFP8 requires Ascend A5")
@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
def test_hot_rows_and_host_misses_on_lookup_stream(id_dtype):
    from vllm_ascend.models.deepseek_v41.engram.hot_rows import EngramHotRows, HotRowShard
    from vllm_ascend.models.deepseek_v41.engram.npu import HostUvaBuffer, gather_dequantize_host_uva

    # 1 and 5 collide. Only 5 is cached. Include empty slots, repeated
    # lookups, an invalid ID colliding with a hit and a non-compact row stride.
    device = torch.device("npu", torch.npu.current_device())
    owner = torch.nn.Module()
    ids = torch.tensor([[3, 1, 5, 2, 9], [5, -1, 9, 7, 9]], dtype=id_dtype, device=device)[:, :4]
    codes = HostUvaBuffer((8, 256), torch.float8_e4m3fn, device, "codes", owner)
    scales = hot = None
    try:
        scales = HostUvaBuffer((8, 8), torch.uint8, device, "scales", owner)
        codes.tensor.copy_(torch.arange(1, 9, dtype=torch.float32)[:, None].expand(8, 256).to(torch.float8_e4m3fn))
        scales.tensor.copy_(torch.arange(124, 132, dtype=torch.uint8)[None, :].expand(8, 8))
        # Simulate the four odd heads of a two-rank group.
        shard = HotRowShard.for_rank((1,) * 8, 2, 1)
        hot = EngramHotRows(4, codes.tensor, scales.tensor, device, shard=shard)
        assert hot.tags.cpu().tolist() == [-1] * 4
        # Exercise the same refill kernel as the worker with known winning IDs.
        from vllm_ascend.models.deepseek_v41.engram.npu import CHUNK_ROWS
        from vllm_ascend.ops.triton.engram_lookup import _engram_refill_hot_rows_kernel

        expected = gather_dequantize_host_uva(codes, scales, ids, local_heads=4)
        torch.npu.synchronize()
        _engram_refill_hot_rows_kernel[(2,)](
            codes.ptrs,
            scales.ptrs,
            torch.tensor([3, 5], device=device, dtype=torch.int32),
            hot.tags,
            hot.codes,
            hot.scales,
            CHUNK=CHUNK_ROWS,
            WIDTH=256,
            SLOTS=4,
            num_warps=4,
        )
        torch.npu.synchronize()
        # Make a cache bypass observable. The registered host table is a
        # private test fixture. No production weights are modified.
        for row in (3, 5):
            codes.tensor.view(torch.uint8)[row].zero_()
            scales.tensor[row].fill_(100)
        stream = torch.npu.Stream()
        main = torch.npu.current_stream()
        stream.wait_stream(main)
        actual = torch.empty_like(expected)
        with torch.npu.stream(stream):
            gather_dequantize_host_uva(codes, scales, ids, local_heads=4, output=actual, hot_rows=hot)
        main.wait_stream(stream)
        assert torch.equal(actual.cpu().view(torch.int16), expected.cpu().view(torch.int16))
        assert torch.count_nonzero(actual[5:7].cpu()) == 0
    finally:
        if hot is not None:
            hot.close()
        if scales is not None:
            scales.close()
        codes.close()


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="MXFP8 requires Ascend A5")
def test_dynamic_hot_rows_follow_shift_on_two_streams():
    import time

    from vllm_ascend.models.deepseek_v41.engram.hot_rows import EngramHotRows, HotRowShard
    from vllm_ascend.models.deepseek_v41.engram.npu import HostUvaBuffer, gather_dequantize_host_uva

    device = torch.device("npu", torch.npu.current_device())
    owner = torch.nn.Module()
    codes = HostUvaBuffer((16, 256), torch.float8_e4m3fn, device, "codes", owner)
    scales = hot = None
    try:
        scales = HostUvaBuffer((16, 8), torch.uint8, device, "scales", owner)
        codes.tensor.copy_(torch.arange(1, 17, dtype=torch.float32)[:, None].expand(16, 256).to(torch.float8_e4m3fn))
        scales.tensor.copy_(torch.arange(119, 135, dtype=torch.uint8)[:, None].expand(16, 8))
        # Rank zero owns the three competing IDs (1, 5 and 9).
        shard = HotRowShard.for_rank((2,) * 8, 2, 0)
        hot = EngramHotRows(4, codes.tensor, scales.tensor, device, shard=shard)
        streams = (torch.npu.current_stream(), torch.npu.Stream())
        for winner, loser in [(5, 1), (9, 5), (1, 9)]:
            ids = torch.tensor(
                [[0, winner, winner, loser, -1, 0], [0, winner, winner, 21, winner, 0]],
                dtype=torch.int64,
                device=device,
            )
            expected = gather_dequantize_host_uva(codes, scales, ids, head_start=1, local_heads=4)
            streams[1].wait_stream(streams[0])
            # A sample finishes asynchronously. A pending vote is allowed to
            # skip a sampling tick, but it must not prevent forward progress.
            for i in range(100):
                # Advance just the budget so a small fixture can trigger slow votes.
                hot.refresh.clock.advance(32768)
                with torch.npu.stream(streams[i % 2]):
                    out = gather_dequantize_host_uva(codes, scales, ids, head_start=1, local_heads=4, hot_rows=hot)
                    assert torch.equal(out.cpu().view(torch.int16), expected.cpu().view(torch.int16))
                    if hot.tags.cpu().tolist() == [-1, winner, -1, -1]:
                        break
                time.sleep(0.002)
            else:
                pytest.fail("Hot row did not follow the new working set")
            assert torch.equal(hot.codes[1].cpu(), codes.tensor[winner].view(torch.uint8))
            assert torch.equal(hot.scales[1].cpu(), scales.tensor[winner])
        assert hot.refresh.policy.occupied == 1
        # Leave queued lookups and samples outstanding during invalidation.
        # Do not synchronize the host between the two streams here.
        queued = []
        for i in range(12):
            with torch.npu.stream(streams[i % 2]):
                queued.append(gather_dequantize_host_uva(codes, scales, ids, head_start=1, local_heads=4, hot_rows=hot))
        hot.close()
        assert all(torch.equal(x.cpu().view(torch.int16), expected.cpu().view(torch.int16)) for x in queued)
        with pytest.raises(RuntimeError, match="invalidated"):
            gather_dequantize_host_uva(codes, scales, ids, head_start=1, local_heads=4, hot_rows=hot)
    finally:
        if hot is not None:
            hot.close()
        if scales is not None:
            scales.close()
        codes.close()
