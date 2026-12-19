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
