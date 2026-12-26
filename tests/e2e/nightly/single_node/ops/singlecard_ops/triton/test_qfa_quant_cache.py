# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""A3 QFA fused preparation against native quantization and independent CPU indexing."""

import pytest
import torch
import torch_npu

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.dcp_test_utils import assert_dcp_close
from vllm_ascend.attention.attention_int8_gqa import qfa_int8_page_size_bytes, qfa_int8_paged_cache_views
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.qfa_quant_cache import _tile_rows, qfa_quant_cache
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton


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
    if get_ascend_device_type() != AscendDeviceType.A3:
        pytest.skip("A3 QFA preparation")
    init_device_properties_triton()
    block, heads = 32, 2
    generator = torch.Generator().manual_seed(25878)
    packed = torch.randn(n, 12, dim * step, generator=generator, dtype=dtype).npu()
    q, k, v = packed[..., ::step].split((8, heads, heads), dim=1)
    scale = torch.tensor([0.037, 0.0625], device="npu")
    pitch = qfa_int8_page_size_bytes(heads, block, dim) + 32
    count = n // block + 3
    raw = torch.full((count, pitch), 13, device="npu", dtype=torch.int8)
    cache = qfa_int8_paged_cache_views(raw.flatten(), count, heads, dim, block, page_stride_bytes=pitch)
    slots = torch.arange(n) + block - 1
    pages, offsets = (slots // block).npu(), (slots % block).npu()

    def check(result, slots):
        qo, qs = torch_npu.npu_dynamic_quant(q.contiguous(), dst_type=torch.int8)
        ko, ks = torch_npu.npu_dynamic_quant(k.contiguous(), dst_type=torch.int8)
        vo = torch_npu.npu_quantize(v.contiguous(), scale, None, torch.int8, axis=1, div_mode=True)
        expected = torch.full((count, pitch), 13, dtype=torch.int8)
        size = heads * block * dim
        for payload, start in ((ko, 0), (vo, size + 4 * heads * block)):
            view = expected[:, start : start + size].view(count, heads, dim // 32, block, 32)
            view[slots // block, :, :, slots % block] = payload.cpu().reshape(n, heads, dim // 32, 32)
        q_int8, q_descales = result
        torch.testing.assert_close(q_int8.cpu(), qo.cpu(), rtol=0, atol=0)
        assert q_descales.is_contiguous()
        assert q_descales.shape == qs.T.shape and q_descales.dtype == torch.float32
        assert_dcp_close(q_descales, qs.T)

        # Apply FP32 tolerances only to live K descales. Check all other bytes exactly.
        packet = raw.cpu()
        region = slice(size, size + 4 * heads * block)
        descales = packet[:, region].view(torch.float32).view(count, heads, block)
        live = (slots // block, slice(None), slots % block)
        assert_dcp_close(descales[live], ks)
        untouched = expected[:, region].view(torch.float32).view(count, heads, block)
        descales[live] = untouched[live]
        torch.testing.assert_close(packet, expected, rtol=0, atol=0)

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        args = q, k, v, scale, pages, offsets, *cache
        check(qfa_quant_cache(*args), slots)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            outputs = qfa_quant_cache(*args)

        def replay(destinations):
            pages.copy_(destinations // block)
            offsets.copy_(destinations % block)
            raw.fill_(13)
            graph.replay()
            check(outputs, destinations)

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
