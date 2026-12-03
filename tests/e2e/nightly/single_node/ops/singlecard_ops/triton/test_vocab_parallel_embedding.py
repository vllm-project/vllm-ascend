# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Single-card NPU accuracy tests for fused Triton VocabParallelEmbedding."""

import gc

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
from vllm_ascend.ops.vocab_parallel_embedding import _pytorch_vocab_parallel_embedding

DEVICE = "npu"


@pytest.fixture(scope="module", autouse=True)
def _npu_env():
    init_device_properties_triton()
    yield
    torch.npu.synchronize()
    gc.collect()
    torch.npu.empty_cache()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(
    ("shape", "hidden_size", "org_range", "num_pad", "added_range", "weight_dtype", "input_dtype", "non_contig"),
    [
        ((1,), 2560, (0, 4096), 0, (4096, 4096), torch.bfloat16, torch.int64, False),
        ((32,), 2560, (4096, 8192), 0, (8192, 8192), torch.bfloat16, torch.int32, False),
        ((128,), 4096, (2048, 4096), 64, (8192, 8372), torch.bfloat16, torch.int64, False),
        ((4, 17), 300, (100, 200), 16, (400, 420), torch.float16, torch.int32, True),
        ((64,), 7168, (0, 2048), 0, (2048, 2048), torch.float32, torch.int64, False),
        ((0,), 2560, (0, 1024), 0, (1024, 1024), torch.bfloat16, torch.int64, False),
    ],
)
@torch.inference_mode()
def test_fused_vpe_bit_exact(
    shape, hidden_size, org_range, num_pad, added_range, weight_dtype, input_dtype, non_contig
):
    org_start, org_end = org_range
    added_start, added_end = added_range
    num_rows = (org_end - org_start) + num_pad + (added_end - added_start)
    weight = torch.randn((num_rows, hidden_size), dtype=weight_dtype, device=DEVICE)

    if shape == (0,):
        input_ids = torch.empty(shape, dtype=input_dtype, device=DEVICE)
    else:
        total = 1
        for dim in shape:
            total *= dim
        flat = torch.randint(-5, max(org_end, added_end) + 50, (total,), dtype=input_dtype, device=DEVICE)
        input_ids = flat.view(shape[1], shape[0]).t() if non_contig else flat.view(shape)

    expected = _pytorch_vocab_parallel_embedding(input_ids, weight, org_start, org_end, num_pad, added_start, added_end)
    actual = torch.ops.vllm.ascend_fused_vocab_parallel_embedding(
        input_ids, weight, org_start, org_end, num_pad, added_start, added_end
    )
    assert torch.equal(actual, expected)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@torch.inference_mode()
def test_fused_vpe_unaligned_slice_and_empty_shard():
    weight = torch.randn((1024, 512), dtype=torch.bfloat16, device=DEVICE)
    base_ids = torch.randint(-2, 2048, (33,), dtype=torch.int64, device=DEVICE)
    unaligned_ids = base_ids[1:]  # non-16-byte-aligned slice

    expected = _pytorch_vocab_parallel_embedding(unaligned_ids, weight, 512, 1536, 0, 1536, 1536)
    actual = torch.ops.vllm.ascend_fused_vocab_parallel_embedding(unaligned_ids, weight, 512, 1536, 0, 1536, 1536)
    assert torch.equal(actual, expected)

    empty_shard = torch.empty((0, 512), dtype=torch.bfloat16, device=DEVICE)
    out_empty = torch.ops.vllm.ascend_fused_vocab_parallel_embedding(unaligned_ids, empty_shard, 0, 0, 0, 0, 0)
    assert torch.equal(out_empty, torch.zeros((32, 512), dtype=torch.bfloat16, device=DEVICE))


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@torch.inference_mode()
def test_fused_vpe_torch_compile_fullgraph():
    weight = torch.randn((1024, 256), dtype=torch.bfloat16, device=DEVICE)
    input_ids = torch.randint(-2, 2048, (16,), dtype=torch.int64, device=DEVICE)

    def _fn(inp: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return torch.ops.vllm.ascend_fused_vocab_parallel_embedding(inp, w, 512, 1536, 0, 1536, 1536)

    compiled = torch.compile(_fn, backend="eager", fullgraph=True, dynamic=True)
    actual = compiled(input_ids, weight)
    expected = _pytorch_vocab_parallel_embedding(input_ids, weight, 512, 1536, 0, 1536, 1536)
    assert torch.equal(actual, expected)
