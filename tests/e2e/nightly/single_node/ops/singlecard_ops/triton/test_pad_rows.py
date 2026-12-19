# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ops.triton.pad_rows import pad_rows
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

pytestmark = pytest.mark.skipif(not HAS_TRITON, reason="requires Triton")


@pytest.mark.parametrize(
    "n,w,out_rows,dtype,replay",
    [
        (1, 1024, 2, torch.bfloat16, False),
        (2, 6144, 16, torch.bfloat16, True),
        (2, 6144, 16, torch.float16, True),
        (7, 3584, 16, torch.float16, False),
        (17, 6144, 32, torch.bfloat16, False),
        (3, 1303, 7, torch.float16, True),
        (2, 8192, 8, torch.bfloat16, False),
    ],
)
@torch.inference_mode()
def test_bit_patterns(n, w, out_rows, dtype, replay):
    rng = torch.Generator().manual_seed(314)

    def bits():
        return torch.randint(-32768, 32767, (n, w), generator=rng, dtype=torch.int16).to("npu")

    base = torch.empty(n * w + 1, dtype=dtype, device="npu")
    x = base[1:].view(n, w)
    x.view(torch.int16).copy_(bits())
    reference = torch.nn.functional.pad(x, (0, 0, 0, out_rows - n))
    eager = pad_rows(x, out_rows - n)
    assert torch.equal(eager.view(torch.int16), reference.view(torch.int16))
    if not replay:
        return
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = pad_rows(x, out_rows - n)
    for _ in range(2):
        data = bits()
        x.view(torch.int16).copy_(data)
        graph.replay()
        assert captured.dtype == dtype and captured.is_contiguous() and captured.shape == (out_rows, w)
        assert captured.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
        assert torch.equal(captured[:n].view(torch.int16), data)
        assert torch.count_nonzero(captured[n:].view(torch.int16)) == 0
        assert torch.equal(x.view(torch.int16), data)


@pytest.mark.parametrize("case", ["aligned", "empty", "noncontiguous", "large", "crop", "narrow"])
@torch.inference_mode()
def test_additional_padding_shapes(case):
    rows = {"empty": 0, "large": 33}.get(case, 2)
    width = 512 if case == "narrow" else 2048
    x = (torch.arange(rows * width, device="npu").reshape(rows, width) % 31).to(torch.bfloat16)
    if case == "noncontiguous":
        x = x[:, ::2]
    pad = {"aligned": 0, "crop": -1}.get(case, 1)
    expected = torch.nn.functional.pad(x, (0, 0, 0, pad))
    result = pad_rows(x, pad)
    assert torch.equal(result, expected)


@pytest.mark.parametrize("case", ["negative_view", "NZ", "autocast"])
@torch.inference_mode()
def test_tensor_semantics_preserved(case):
    dtype = torch.float32 if case == "autocast" else torch.float16
    x = torch.arange(2 * 1024, device="npu", dtype=dtype).reshape(2, 1024)
    if case == "negative_view":
        x = torch._neg_view(x)
    expected = torch.nn.functional.pad(x, (0, 0, 0, 2))
    was_enabled = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"enable"
    try:
        if case == "NZ":
            torch.npu.config.allow_internal_format = True
            x = torch_npu.npu_format_cast(x.clone(), ACL_FORMAT_FRACTAL_NZ)
            assert torch_npu.get_npu_format(x) == ACL_FORMAT_FRACTAL_NZ
        with torch.autocast("npu", enabled=case == "autocast"):
            actual = pad_rows(x, 2)
        assert actual.dtype == x.dtype
        assert torch.equal(actual, expected)
    finally:
        if case == "NZ":
            torch.npu.config.allow_internal_format = was_enabled


@pytest.mark.parametrize("dtype", [torch.float32, torch.int8, torch.int32, torch.int64, torch.bool])
@torch.inference_mode()
def test_other_element_types(dtype):
    x = (torch.arange(15, device="npu").reshape(3, 5) % 7).to(dtype)
    expected = torch.nn.functional.pad(x, (0, 0, 0, 2))
    actual = pad_rows(x, 2)
    assert actual.dtype == dtype
    assert torch.equal(actual, expected)


@pytest.mark.parametrize(("shape", "pad"), [((0, 1024), 0), ((3, 0), 2), ((2, 1024), -2)])
@torch.inference_mode()
def test_empty_output(shape, pad):
    x = torch.empty(shape, dtype=torch.bfloat16, device="npu")
    actual = pad_rows(x, pad)
    expected = torch.nn.functional.pad(x.cpu(), (0, 0, 0, pad))
    assert actual.shape == expected.shape
    assert torch.equal(actual.cpu(), expected)
