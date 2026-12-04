# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-UVA invalid-row and persistent-output regression on real NPUs."""

import pytest
import torch

from vllm_ascend.models.deepseek_v41.engram import npu
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type


@pytest.mark.parametrize("storage", ["bf16", "int8", "mxfp8"])
@pytest.mark.parametrize("head_start", [0, 21])
@pytest.mark.parametrize("graph", [False, True])
def test_host_uva_invalid_rows(monkeypatch, storage, head_start, graph):
    if storage == "mxfp8" and get_ascend_device_type() != AscendDeviceType.A5:
        pytest.skip("Native MXFP8 lookup requires A5")
    torch.npu.set_device(0)
    # Exercise chunk boundaries with small registered allocations.
    monkeypatch.setattr(npu, "CHUNK_ROWS", 2)
    rows, width, local_heads, pad_heads = 6, 256, 3, 4
    vocab_start = 10 + head_start
    dtype = {"bf16": torch.bfloat16, "int8": torch.int8, "mxfp8": torch.float8_e4m3fn}[storage]
    owner = torch.nn.Module()
    codes = npu.HostUvaBuffer((rows, width), dtype, "npu:0", "codes", owner)
    scales = None
    capture = None
    try:
        values = torch.arange(rows * width).reshape(rows, width).remainder(7).sub(3)
        codes.tensor.copy_(values.to(dtype))
        decoded = values.bfloat16()
        if storage != "bf16":
            scale_dtype = torch.uint8 if storage == "mxfp8" else torch.float32
            scales = npu.HostUvaBuffer((rows, width // 32), scale_dtype, "npu:0", "scales", owner)
            scales.tensor.fill_(128 if storage == "mxfp8" else 2)
            decoded = (values.float() * 2).bfloat16()
        host_ids = torch.full((4, 48), -1, dtype=torch.int64)
        # Both sides of vocab/chunk boundaries, repeated rows, and DEAD_ID.
        selected = torch.tensor([[0, 1, 2], [3, 4, 5], [-1, 6, 7], [2, 2, 0]]) + vocab_start
        selected[2, 0] = -1
        host_ids[:, head_start : head_start + local_heads] = selected
        ids = host_ids.npu()
        output = torch.full((4 * pad_heads, width), 99, device="npu", dtype=torch.bfloat16)

        def run(current_ids=ids, current_output=output):
            return npu.gather_dequantize_host_uva(
                codes,
                scales,
                current_ids,
                head_start=head_start,
                local_heads=local_heads,
                pad_heads=pad_heads,
                output=current_output,
                vocab_start=vocab_start,
                vocab_end=vocab_start + rows,
            )

        empty = run(ids[:0], output[:0])
        assert empty.numel() == 0
        for _ in range(3):
            run()
        torch.npu.synchronize()
        if graph:
            capture = torch.npu.NPUGraph()
            with torch.npu.graph(capture):
                run()
        # Change contents without changing addresses, including all-dead replay.
        for mode in ("mixed", "invalid", "valid", "invalid"):
            selected_ids = host_ids.clone()
            if mode == "invalid":
                selected_ids.fill_(-1)
            elif mode == "valid":
                selected_ids.fill_(vocab_start)
            ids.copy_(selected_ids)
            output.fill_(99)
            if capture is not None:
                capture.replay()
            else:
                run()
            chosen = selected_ids[:, head_start : head_start + local_heads]
            owned = (chosen >= vocab_start) & (chosen < vocab_start + rows)
            expected = torch.full((4, pad_heads, width), 99, dtype=torch.bfloat16)
            expected[:, :local_heads] = torch.where(
                owned.unsqueeze(-1),
                decoded[(chosen - vocab_start).clamp(0, rows - 1)],
                0,
            )
            torch.testing.assert_close(output.cpu().view_as(expected), expected, rtol=0, atol=0)
    finally:
        if capture is not None:
            capture.reset()
        if scales is not None:
            scales.close()
        codes.close()
