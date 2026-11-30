# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

import pytest
import torch

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.decode_row_pad import pad_rows_for_reduce_scatter

pytestmark = pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.SMALL_ROW_PAD), reason="requires A3 row padding"
)


@pytest.mark.parametrize(
    "n,w,out_rows", [(1, 1024, 2), (2, 6144, 16), (7, 3584, 16), (17, 6144, 32), (3, 1303, 7), (2, 8192, 8)]
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_fresh_and_replayed_bit_patterns(n, w, out_rows, dtype):
    rng = torch.Generator().manual_seed(314)

    def bits():
        return torch.randint(-32768, 32767, (n, w), generator=rng, dtype=torch.int16).to("npu")

    base = torch.empty(n * w + 1, dtype=dtype, device="npu")
    x = base[1:].view(n, w)
    x.view(torch.int16).copy_(bits())
    reference = torch.nn.functional.pad(x, (0, 0, 0, out_rows - n))
    with patch("vllm_ascend.ops.triton.decode_row_pad.F.pad", side_effect=AssertionError("fallback")):
        eager = pad_rows_for_reduce_scatter(x, out_rows - n)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            captured = pad_rows_for_reduce_scatter(x, out_rows - n)
    assert torch.equal(eager.view(torch.int16), reference.view(torch.int16))
    for _ in range(2):
        data = bits()
        x.view(torch.int16).copy_(data)
        graph.replay()
        assert captured.dtype == dtype and captured.is_contiguous() and captured.shape == (out_rows, w)
        assert captured.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
        assert torch.equal(captured[:n].view(torch.int16), data)
        assert torch.count_nonzero(captured[n:].view(torch.int16)) == 0
        assert torch.equal(x.view(torch.int16), data)


@pytest.mark.parametrize("case", ["aligned", "empty", "float", "noncontiguous", "large", "crop", "narrow"])
@torch.inference_mode()
def test_original_path_outside_supported_rows(case):
    rows = {"empty": 0, "large": 33}.get(case, 2)
    x = torch.ones(
        (rows, 512 if case == "narrow" else 2048),
        device="npu",
        dtype=torch.float32 if case == "float" else torch.bfloat16,
    )
    if case == "noncontiguous":
        x = x[:, ::2]
    pad = {"aligned": 0, "crop": -1}.get(case, 1)
    expected = torch.nn.functional.pad(x, (0, 0, 0, pad))
    with patch("vllm_ascend.ops.triton.decode_row_pad.F.pad", wraps=torch.nn.functional.pad) as fallback:
        result = pad_rows_for_reduce_scatter(x, pad)
        fallback.assert_called_once()
    assert torch.equal(result, expected)
