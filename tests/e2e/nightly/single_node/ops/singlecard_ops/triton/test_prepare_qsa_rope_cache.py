# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""NPU accuracy and graph-replay tests for the fused QSA RoPE cache gather."""

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.qwen4_exp.prepare_qsa_rope_cache import (
    prepare_qsa_rope_cache_npu,
)

pytestmark = [
    pytest.mark.skipif(not HAS_TRITON, reason="Triton is not available"),
    pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
        reason="Requires Ascend A2/A3/A5",
    ),
]


def _strided_positions(rows: int, cache_rows: int, *, axes: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    values = torch.randint(-7, cache_rows + 9, (axes, rows), dtype=torch.int64, generator=generator)
    values[0, 0] = -5
    values[-1, -1] = cache_rows + 11
    if axes == 1:
        storage = torch.full((2 * rows + 1,), -12345, dtype=torch.int64, device="npu")
        positions = storage[1::2]
        positions.copy_(values[0].to(device="npu"))
    else:
        storage = torch.full((axes, 2 * rows + 5), -12345, dtype=torch.int64, device="npu")
        positions = storage[:, 1 : 2 * rows : 2]
        positions.copy_(values.to(device="npu"))
    return positions


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("axes", [1, 3])
@pytest.mark.parametrize("split_output", [False, True])
@torch.inference_mode()
def test_prepare_qsa_rope_cache_matches_eager(dtype: torch.dtype, axes: int, split_output: bool) -> None:
    torch.manual_seed(2026)
    cache_rows, width, rows = 129, 128, 32
    half_width = width // 2
    # Padded cache rows keep a runtime row stride larger than the row width.
    backing = torch.randn(cache_rows, width + 16, dtype=dtype, device="npu")
    cache = backing[:, :width]
    positions = _strided_positions(rows, cache_rows, axes=axes, seed=axes)
    assert not positions.is_contiguous()
    assert positions.stride(-1) == 2

    output = torch.full((*positions.shape, width), 17, dtype=dtype, device="npu")
    cos_output = (
        torch.full((*positions.shape, half_width), 19, dtype=dtype, device="npu") if split_output else None
    )
    sin_output = (
        torch.full((*positions.shape, half_width), 23, dtype=dtype, device="npu") if split_output else None
    )

    used = prepare_qsa_rope_cache_npu(positions, cache, output, cos_output, sin_output)
    torch.npu.synchronize()

    assert used
    expected = cache[positions.clamp(0, cache_rows - 1)]
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    if split_output:
        assert cos_output is not None and sin_output is not None
        torch.testing.assert_close(cos_output, expected[..., :half_width], rtol=0, atol=0)
        torch.testing.assert_close(sin_output, expected[..., half_width:], rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_prepare_qsa_rope_cache_graph_replay_updates_split_buffers(dtype: torch.dtype) -> None:
    torch.manual_seed(2027)
    cache_rows, width, rows = 129, 128, 16
    half_width = width // 2
    backing = torch.randn(cache_rows, width + 16, dtype=dtype, device="npu")
    cache = backing[:, :width]
    storage = torch.full((3, 2 * rows + 1), -999, dtype=torch.int64, device="npu")
    positions = storage[:, 1::2]
    assert positions.shape == (3, rows)
    assert not positions.is_contiguous()
    assert positions.stride(0) == 2 * rows + 1
    assert positions.stride(1) == 2

    output = torch.full((3, rows, width), 17, dtype=dtype, device="npu")
    cos_output = torch.full((3, rows, half_width), 19, dtype=dtype, device="npu")
    sin_output = torch.full((3, rows, half_width), 23, dtype=dtype, device="npu")
    output_pointers = (output.data_ptr(), cos_output.data_ptr(), sin_output.data_ptr())

    def set_positions(values: torch.Tensor) -> None:
        storage[:, 1::2].copy_(values.to(device="npu"))

    def run_gather() -> bool:
        return prepare_qsa_rope_cache_npu(positions, cache, output, cos_output, sin_output)

    set_positions(torch.arange(3 * rows, dtype=torch.int64).reshape(3, rows) * 2 + 1)
    assert run_gather()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = run_gather()
    assert captured
    assert (output.data_ptr(), cos_output.data_ptr(), sin_output.data_ptr()) == output_pointers

    for step in range(2):
        if step == 0:
            values = torch.arange(3 * rows, dtype=torch.int64).reshape(3, rows) * 2 + 1
        else:
            values = torch.arange(3 * rows, dtype=torch.int64).reshape(3, rows) * 5 - 11
            values[0, 0] = cache_rows + 13
            values[1, 1] = -9
            cache.copy_(torch.randn_like(cache))
        set_positions(values)
        output.fill_(17)
        cos_output.fill_(19)
        sin_output.fill_(23)
        graph.replay()
        torch.npu.synchronize()

        expected = cache[positions.clamp(0, cache_rows - 1)]
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        torch.testing.assert_close(cos_output, expected[..., :half_width], rtol=0, atol=0)
        torch.testing.assert_close(sin_output, expected[..., half_width:], rtol=0, atol=0)
        assert (output.data_ptr(), cos_output.data_ptr(), sin_output.data_ptr()) == output_pointers
