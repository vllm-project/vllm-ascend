# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import pytest
import torch
import torch_npu
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ops.triton.qwen4_exp.hc import hc_gate_mix, hc_gate_mix_quant

pytestmark = [
    pytest.mark.skipif(not HAS_TRITON, reason="Triton is not available"),
]

HC_COUNT = 4
DTYPE = torch.bfloat16


def _make_input(rows: int, width: int, *, row_strided: bool) -> torch.Tensor:
    if not row_strided:
        return torch.randn((rows, width), device="npu", dtype=DTYPE) * 0.5
    backing = torch.randn((rows, width + 16), device="npu", dtype=DTYPE) * 0.5
    result = backing[:, :width]
    assert result.stride(1) == 1
    if rows > 1:
        assert not result.is_contiguous()
    return result


@pytest.mark.parametrize(
    ("rows", "group_dim", "row_strided"),
    (
        (0, 2048, False),
        (1, 2048, False),
        (2, 2048, False),
        (4, 2048, False),
        (4, 2048, True),
        (33, 2048, False),
        (33, 2048, True),
        (4, 513, False),
        (4, 513, True),
    ),
)
@torch.inference_mode()
def test_hc_gate_mix_quant_matches_unfused_path(rows: int, group_dim: int, row_strided: bool) -> None:
    torch.manual_seed(0)
    width = HC_COUNT * group_dim
    x = _make_input(rows, width, row_strided=row_strided)
    gate = _make_input(rows, width, row_strided=row_strided)

    if rows == 0:
        prepared = hc_gate_mix_quant(x, gate, HC_COUNT)
        torch.npu.synchronize()
        assert prepared.output_dtype == DTYPE
        assert prepared.quantized.shape == (0, group_dim)
        assert prepared.quantized.dtype == torch.int8
        assert prepared.scale is not None
        assert prepared.scale.shape == (0,)
        assert prepared.scale.dtype == torch.float32
        return

    # Row 0: all-zero row (scale must be 0.0 and quantized must be 0, matching
    # torch_npu.npu_dynamic_quant).
    x[0].zero_()
    if rows >= 2:
        # Row 1: exact half-step rounding boundaries. With gate=0, sigmoid(0)=0.5,
        # so mixed = 0.5 * x. Col 0 gives mixed=127.0 -> scale=1.0, and cols 1..8
        # hit +/-0.5, +/-1.5, +/-2.5, +/-3.5 to verify round-to-nearest-even.
        gate[1].zero_()
        x[1].zero_()
        x[1, 0::group_dim] = 254.0
        for col, val in enumerate((1.0, -1.0, 3.0, -3.0, 5.0, -5.0, 7.0, -7.0), start=1):
            x[1, col::group_dim] = val

    prepared = hc_gate_mix_quant(x, gate, HC_COUNT)
    unfused_mixed = hc_gate_mix(x, gate, HC_COUNT)
    ref_int8, ref_scale = torch_npu.npu_dynamic_quant(unfused_mixed)
    torch.npu.synchronize()

    assert prepared.output_dtype == DTYPE
    assert prepared.quantized.dtype == torch.int8
    assert prepared.scale is not None
    assert prepared.scale.dtype == torch.float32
    assert prepared.quantized.shape == (rows, group_dim)
    assert prepared.scale.shape == (rows,)

    # Zero row check: exact parity with npu_dynamic_quant.
    assert prepared.scale[0].item() == 0.0
    assert ref_scale[0].item() == 0.0
    assert torch.all(prepared.quantized[0] == 0)

    # Check per-row FP32 scales and INT8 values separately against unfused path.
    torch.testing.assert_close(prepared.scale, ref_scale, rtol=1e-5, atol=1e-6)
    int8_diff = (prepared.quantized.to(torch.int32) - ref_int8.to(torch.int32)).abs()
    assert int8_diff.max().item() <= 1, f"max INT8 diff {int8_diff.max().item()} exceeds 1 ULP"

    # Any 1-ULP INT8 difference must occur only near half-integer rounding ties.
    diff_mask = int8_diff > 0
    if diff_mask.any():
        safe_scale = torch.where(ref_scale > 0, ref_scale, torch.ones_like(ref_scale)).unsqueeze(-1)
        q_float = unfused_mixed.float() / safe_scale
        dist_to_int = (q_float - q_float.round()).abs()
        assert torch.all(dist_to_int[diff_mask] >= 0.49), (
            f"Non-boundary INT8 mismatch: min dist_to_int={dist_to_int[diff_mask].min().item():.4f}"
        )

    # Rounding boundaries (row 1) must match npu_dynamic_quant exactly
    # (round-to-nearest-even: [127, 0, 0, 2, -2, 2, -2, 4, -4]).
    if rows >= 2:
        torch.testing.assert_close(prepared.quantized[1, :9], ref_int8[1, :9], atol=0, rtol=0)
        assert prepared.quantized[1, :9].tolist() == [127, 0, 0, 2, -2, 2, -2, 4, -4]
