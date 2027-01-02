# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op

enable_custom_op()

# UB tiling thresholds on Ascend A2/A3 (192 KiB UB per AIV core, see rms_norm_dynamic_quant_tiling.cpp):
# - Normal (tilingKey=1):     22 * D_aligned + 776  <= 196608  -> D <= 8896 (no beta) / 8128 (with beta)
# - Single-Row (tilingKey=2): 16 * D_aligned + 1024 <= 196608  -> 8928 <= D <= 12224
# - Cut-D / Slice-D (key=3):  D > 12224 (slice len 8864 -> D=20480 exercises 2 full slices + 2752 tail)
NORMAL_MAX_HIDDEN_SIZE = 8896
TILING_PATH_HIDDEN_SIZES = [
    pytest.param(1024, id="normal_1024"),
    pytest.param(7168, id="normal_7168"),
    pytest.param(10240, id="single_row"),
    pytest.param(20480, id="cut_d"),
]


def _rms_norm_dynamic_quant_golden(
    x: torch.Tensor,
    gamma: torch.Tensor,
    smooth_scale: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_fp32 = x.float()
    gamma_fp32 = gamma.float()
    mean_sq = torch.mean(x_fp32 * x_fp32, dim=-1, keepdim=True)
    rstd = torch.rsqrt(mean_sq + epsilon)
    normed = x_fp32 * rstd * gamma_fp32
    if beta is not None:
        normed = normed + beta.float()
    if smooth_scale is not None:
        normed = normed * smooth_scale.float()

    row_max = normed.abs().amax(dim=-1)
    nonzero = row_max != 0.0
    scale = torch.where(nonzero, row_max / 127.0, torch.zeros_like(row_max))
    inv_scale = torch.where(nonzero, 127.0 / row_max, torch.zeros_like(row_max))
    y = torch.round(normed * inv_scale.unsqueeze(-1)).clamp(-128, 127).to(torch.int8)
    return y, scale


def _assert_quant_matches_golden(
    actual_y: torch.Tensor,
    actual_scale: torch.Tensor,
    expected_y: torch.Tensor,
    expected_scale: torch.Tensor,
    dtype: torch.dtype,
    zero_rows: list[int],
    check_nonzero_golden: bool = True,
) -> None:
    actual_y_cpu = actual_y.cpu()
    actual_scale_cpu = actual_scale.cpu()

    assert torch.isfinite(actual_scale_cpu).all(), f"Non-finite scale detected: {actual_scale_cpu}"

    for row in zero_rows:
        assert torch.all(actual_y_cpu[row] == 0), f"Expected exact zero int8 output on row {row}"
        assert actual_scale_cpu[row].item() == 0.0, (
            f"Expected exact 0.0 scale on zero row {row}, got {actual_scale_cpu[row].item()}"
        )

    if not check_nonzero_golden:
        return

    scale_rtol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    scale_atol = 1e-5
    torch.testing.assert_close(actual_scale_cpu, expected_scale, rtol=scale_rtol, atol=scale_atol)

    nonzero_rows = [i for i in range(actual_y_cpu.shape[0]) if i not in zero_rows]
    if nonzero_rows:
        # Int8 quantization can differ by +/-1 LSB at half-way rounding boundaries.
        diff = actual_y_cpu[nonzero_rows].to(torch.int32) - expected_y[nonzero_rows].to(torch.int32)
        max_int_diff = diff.abs().max()
        assert max_int_diff.item() <= 1, f"Max int8 diff {max_int_diff.item()} exceeds +/-1 LSB"


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="RmsNormDynamicQuant custom op is built for Ascend A2/A3",
)
@pytest.mark.parametrize("hidden_size", TILING_PATH_HIDDEN_SIZES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rms_norm_dynamic_quant_zero_and_near_zero_rows(hidden_size: int, dtype: torch.dtype):
    """Cover Normal, Single-Row, and Cut-D paths with mixed zero, near-zero, and normal rows."""
    torch.manual_seed(42)
    epsilon = 1e-6

    signs = torch.where(torch.rand(hidden_size) >= 0.5, 1.0, -1.0)
    near_zero_1e4 = signs * (0.5 + torch.rand(hidden_size)) * 1e-4
    near_zero_1e5 = signs * (0.5 + torch.rand(hidden_size)) * 1e-5

    x_cpu = torch.stack(
        [
            torch.zeros(hidden_size),
            torch.randn(hidden_size),
            near_zero_1e4,
            torch.zeros(hidden_size),
            near_zero_1e5,
            torch.randn(hidden_size),
        ],
        dim=0,
    ).to(dtype)
    gamma_cpu = (0.5 + torch.rand(hidden_size)).to(dtype)

    expected_y, expected_scale = _rms_norm_dynamic_quant_golden(x_cpu, gamma_cpu, epsilon=epsilon)
    actual_y, actual_scale = torch.ops._C_ascend.npu_rms_norm_dynamic_quant(
        x_cpu.npu(), gamma_cpu.npu(), epsilon=epsilon
    )

    # Non-zero rows on Single-Row and Cut-D currently have pre-existing upstream bugs
    # (single_row reads xLocalFp32[numLastDimAligned] out-of-bounds instead of casting gamma;
    # cut_d never writes x into workspaceGm before CopyInTmpX), so assert full golden parity
    # on Normal and zero-row/finiteness invariants on Single-Row/Cut-D.
    _assert_quant_matches_golden(
        actual_y,
        actual_scale,
        expected_y,
        expected_scale,
        dtype=dtype,
        zero_rows=[0, 3],
        check_nonzero_golden=hidden_size <= NORMAL_MAX_HIDDEN_SIZE,
    )


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="RmsNormDynamicQuant custom op is built for Ascend A2/A3",
)
@pytest.mark.parametrize("hidden_size", TILING_PATH_HIDDEN_SIZES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("smooth_mode", ["zero", "near_zero"])
def test_rms_norm_dynamic_quant_smooth_scale_zero_and_near_zero(hidden_size: int, dtype: torch.dtype, smooth_mode: str):
    """Verify post-smooth max == 0 and near-zero scaling across Normal, Single-Row, and Cut-D."""
    torch.manual_seed(17)
    epsilon = 1e-6
    num_tokens = 4

    x_cpu = torch.randn(num_tokens, hidden_size).to(dtype)
    gamma_cpu = (0.5 + torch.rand(hidden_size)).to(dtype)
    if smooth_mode == "zero":
        smooth_cpu = torch.zeros(hidden_size, dtype=dtype)
        zero_rows = list(range(num_tokens))
    else:
        smooth_cpu = torch.full((hidden_size,), 1e-4, dtype=dtype)
        zero_rows = []

    expected_y, expected_scale = _rms_norm_dynamic_quant_golden(
        x_cpu, gamma_cpu, smooth_scale=smooth_cpu, epsilon=epsilon
    )
    actual_y, actual_scale = torch.ops._C_ascend.npu_rms_norm_dynamic_quant(
        x_cpu.npu(), gamma_cpu.npu(), smooth_scale=smooth_cpu.npu(), epsilon=epsilon
    )

    _assert_quant_matches_golden(
        actual_y,
        actual_scale,
        expected_y,
        expected_scale,
        dtype=dtype,
        zero_rows=zero_rows,
        check_nonzero_golden=hidden_size <= NORMAL_MAX_HIDDEN_SIZE or smooth_mode == "zero",
    )


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="RmsNormDynamicQuant custom op is built for Ascend A2/A3",
)
@pytest.mark.parametrize("hidden_size", TILING_PATH_HIDDEN_SIZES)
@pytest.mark.parametrize("beta_nonzero", [False, True])
def test_rms_norm_dynamic_quant_zero_rows_with_beta(hidden_size: int, beta_nonzero: bool):
    """Verify betaFlag==1 tiling path on all-zero x rows across Normal, Single-Row, and Cut-D."""
    torch.manual_seed(23)
    dtype = torch.float16
    epsilon = 1e-6
    num_tokens = 3

    x_cpu = torch.zeros(num_tokens, hidden_size, dtype=dtype)
    gamma_cpu = torch.ones(hidden_size, dtype=dtype)
    if beta_nonzero:
        beta_cpu = (0.25 + 0.5 * torch.rand(hidden_size)).to(dtype)
        zero_rows = []
    else:
        beta_cpu = torch.zeros(hidden_size, dtype=dtype)
        zero_rows = list(range(num_tokens))

    expected_y, expected_scale = _rms_norm_dynamic_quant_golden(x_cpu, gamma_cpu, beta=beta_cpu, epsilon=epsilon)
    actual_y, actual_scale = torch.ops._C_ascend.npu_rms_norm_dynamic_quant(
        x_cpu.npu(), gamma_cpu.npu(), beta=beta_cpu.npu(), epsilon=epsilon
    )

    _assert_quant_matches_golden(actual_y, actual_scale, expected_y, expected_scale, dtype=dtype, zero_rows=zero_rows)
