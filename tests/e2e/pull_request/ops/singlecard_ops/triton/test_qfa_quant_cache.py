# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""A3 QFA fused preparation against native quantization and independent CPU indexing."""

import pytest
import torch
import torch_npu

from tests.e2e.pull_request.ops.singlecard_ops.triton.dcp_test_utils import assert_dcp_close
from vllm_ascend.attention.attention_int8_gqa import (
    qfa_int8_packet_shapes_and_dtypes,
    qfa_int8_page_size_bytes,
)
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.qfa_quant_cache import _tile_rows, qfa_quant_cache
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton
from vllm_ascend.worker.v2.attn_utils import create_cache_component_views


@pytest.mark.parametrize(
    "n,dim,dtype,step",
    [
        (1, 256, torch.bfloat16, 1),
        (16, 256, torch.bfloat16, 1),
        (32, 256, torch.bfloat16, 1),
        (33, 64, torch.float16, 2),
        (129, 512, torch.bfloat16, 1),
        (257, 128, torch.float16, 1),
        (256, 256, torch.bfloat16, 1),
    ],
)
def test_qfa_quant_cache(n, dim, dtype, step):
    _exercise_cache(n, dim, dtype, step, 8, 2, 32, consecutive=False)


@pytest.mark.parametrize("heads,block", [(1, 128), (2, 128), (2, 4096)])
@pytest.mark.parametrize("n", [64, 65])
def test_qfa_consecutive_writes(n, heads, block):
    _exercise_cache(n, 256, torch.bfloat16, 1, 8 * heads, heads, block, consecutive=True)


def _exercise_cache(n, dim, dtype, step, q_heads, heads, block, *, consecutive):
    if not get_current_hardware_profile().supports(HardwareCapability.QFA_FUSED_QUANT_CACHE):
        pytest.skip("A3 QFA preparation")
    init_device_properties_triton()
    generator = torch.Generator().manual_seed(25878)
    packed = torch.randn(n, q_heads + 2 * heads, dim * step, generator=generator, dtype=dtype).npu()
    q, k, v = packed[..., ::step].split((q_heads, heads, heads), dim=1)
    scale = torch.tensor([0.037, 0.0625][:heads], device="npu")
    pitch = qfa_int8_page_size_bytes(heads, block, dim) + 32
    count = max(5, n // block + 3)
    storage = torch.full((count * pitch + 128,), 13, device="npu", dtype=torch.int8)
    raw = storage[64:-64].view(count, pitch)
    shapes, dtypes = qfa_int8_packet_shapes_and_dtypes(count, heads, dim, block)
    cache = create_cache_component_views(raw.flatten(), shapes, dtypes, pitch)
    slots = torch.arange(n) + block - 1
    pages, offsets = (slots // block).npu(), (slots % block).npu()

    previous = storage.cpu()

    def check(result, pg, off):
        nonlocal previous
        valid = (pg >= 0) & (pg < count) & (off >= 0) & (off < block)
        pg, off = pg[valid], off[valid]
        qo, qs = torch_npu.npu_dynamic_quant(q.contiguous(), dst_type=torch.int8)
        ko, ks = torch_npu.npu_dynamic_quant(k.contiguous(), dst_type=torch.int8)
        vo = torch_npu.npu_quantize(v.contiguous(), scale, None, torch.int8, axis=1, div_mode=True)
        expected = previous[64:-64].view(count, pitch)
        size = heads * block * dim
        for payload, start in ((ko, 0), (vo, size + 4 * heads * block)):
            view = expected[:, start : start + size].view(count, heads, dim // 32, block, 32)
            view[pg, :, :, off] = payload.cpu()[valid].reshape(-1, heads, dim // 32, 32)
        q_int8, q_descales = result
        torch.testing.assert_close(q_int8.cpu(), qo.cpu(), rtol=0, atol=0)
        assert q_descales.is_contiguous()
        assert q_descales.shape == qs.T.shape and q_descales.dtype == torch.float32
        assert_dcp_close(q_descales, qs.T)

        # Apply FP32 tolerances only to live K descales. Check all other bytes exactly.
        actual = storage.cpu()
        packet = actual[64:-64].view(count, pitch)
        region = slice(size, size + 4 * heads * block)
        descales = packet[:, region].view(torch.float32).view(count, heads, block)
        if pg.numel():
            live = (pg, slice(None), off)
            assert_dcp_close(descales[live], ks.cpu()[valid])
            expected_descales = expected[:, region].view(torch.float32).view(count, heads, block)
            expected_descales[live] = descales[live]
        torch.testing.assert_close(actual, previous, rtol=0, atol=0)
        previous = actual

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        args = q, k, v, scale, pages, offsets, *cache
        check(qfa_quant_cache(*args), slots // block, slots % block)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            outputs = qfa_quant_cache(*args)

        if consecutive:
            # Keep the same packet across overwrites, page crossings and invalid
            # destinations. Every inactive byte must retain its previous value.
            t = torch.arange(n)
            runs = [
                t + block,
                t + block + n // 2,
                t + 3 * block - n // 2,
                t.flip(0) + block,
                torch.randperm(n, generator=generator) + 3 * block,
                t + 2 * block,
                t + block,
                t + 3 * block,
                t + block,
            ]
            for i, destinations in enumerate(runs):
                packed.copy_(torch.randn(packed.shape, generator=generator, dtype=dtype))
                q[0].zero_()
                pg, off = destinations // block, destinations % block
                if i == 5:
                    pg[1::3], off[2::3] = count, -1
                if i == 6:
                    pg[::2], off[1::2] = -1, block
                pages.copy_(pg)
                offsets.copy_(off)
                graph.replay()
                check(outputs, pg, off)
            return

        def replay(destinations):
            pages.copy_(destinations // block)
            offsets.copy_(destinations % block)
            raw.fill_(13)
            previous.fill_(13)
            graph.replay()
            check(outputs, destinations // block, destinations % block)

        packed.neg_()
        q[0].zero_()
        slots = slots + 1
        if n >= 256:
            # Use the actual KV tile height for both the full and tail variants.
            _, rows = _tile_rows(dim, q.element_size(), block, n, q.shape[1], heads, get_vectorcore_num())
            assert rows >= 4
            replay(slots)
            for i in (1, rows // 2, rows - 1):
                # Move only one row to unused page zero, keeping its offset.
                # Row 1 rejects the run early. Later rows must invalidate a dense prefix.
                scattered = slots.clone()
                scattered[i] -= block
                replay(scattered)
            # Break the second offset while keeping the page unchanged.
            scattered = slots.clone()
            scattered[1:3] = slots[1:3].flip(0)
            replay(scattered)
            # Restore the same tile on the same graph after taking the scatter path.
            replay(slots)
        if n >= 32:
            slots[14], slots[30] = slots[30].clone(), slots[14].clone()
        replay(slots)
        replay(slots.flip(0))
        # Invalid pages and positions must also suppress writes during replay.
        pages[::2] = -1
        offsets[1::2] = block
        raw.fill_(29)
        graph.replay()
        assert torch.equal(raw.cpu(), torch.full((count, pitch), 29, dtype=torch.int8))
