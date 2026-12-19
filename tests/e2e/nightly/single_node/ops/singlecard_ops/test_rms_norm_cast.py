# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType

_SKIP_NON_A2_A3 = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="RmsNormCast is configured for Ascend A2/A3",
)


def _tolerances(dtype: torch.dtype) -> tuple[float, float]:
    # Independent FP32 reductions can land on adjacent BF16 values.
    tolerance = 2e-2 if dtype == torch.bfloat16 else 2e-3
    return tolerance, tolerance


def _make_position_dependent_inputs(
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    # Distinct per-row magnitudes across 8-row tile slots plus a monotonic ramp
    # ensure wrong row offsets, tile strides, or reciprocal slots fail loudly.
    slot_scales = torch.tensor(
        [0.25, 4.0, 0.5, 8.0, 0.125, 2.0, 1.0, 16.0],
        device="npu",
        dtype=torch.float32,
    )
    row_idx = torch.arange(num_tokens, device="npu")
    row_scales = slot_scales[row_idx % 8] * torch.linspace(0.75, 1.5, num_tokens, device="npu", dtype=torch.float32)
    col_bias = torch.linspace(-0.75, 0.75, hidden_size, device="npu", dtype=torch.float32)
    base = torch.randn(num_tokens, hidden_size, device="npu", dtype=torch.float32)
    x = ((base + col_bias.unsqueeze(0)) * row_scales.unsqueeze(1)).to(dtype)
    gamma = (0.5 + torch.linspace(0.0, 1.5, hidden_size, device="npu", dtype=torch.float32)).to(dtype)
    return x, gamma


@_SKIP_NON_A2_A3
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("num_tokens", [1, 16, 41, 128, 512])
def test_rms_norm_cast(dtype: torch.dtype, num_tokens: int):
    torch.manual_seed(7)
    hidden_size = 7168
    epsilon = 1e-6
    x = torch.randn(num_tokens, hidden_size, dtype=dtype, device="npu")
    gamma = torch.randn(hidden_size, dtype=dtype, device="npu")

    expected, _ = torch_npu.npu_rms_norm(x, gamma, epsilon)
    actual, actual_fp32 = torch.ops._C_ascend.npu_rms_norm_cast(x, gamma, epsilon)

    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    # Routing must consume the widened, already-rounded RMSNorm result.
    torch.testing.assert_close(actual_fp32, actual.float(), rtol=0, atol=0)


@_SKIP_NON_A2_A3
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("num_tokens", "hidden_size"),
    [
        (17, 63),
        (64, 4096),
        (761, 4096),
        (761, 4095),
        (681, 129),
        (128, 7170),
        (128, 8192),
        (128, 8193),
        (8, 12288),
        (8, 16288),
        (361, 16288),
    ],
)
def test_rms_norm_cast_edge_shapes(
    dtype: torch.dtype,
    num_tokens: int,
    hidden_size: int,
):
    epsilon = 1e-6
    x, gamma = _make_position_dependent_inputs(num_tokens, hidden_size, dtype, seed=19)
    x[0].zero_()
    if hidden_size == 8193 and num_tokens > 1:
        # Isolate row 1's entire energy in the 1-element final chunk (col 8192) so
        # dropping that tail changes rms by ~44x instead of staying within BF16 rtol.
        x[1].zero_()
        x[1, 8192] = 4.0

    expected, _ = torch_npu.npu_rms_norm(x, gamma, epsilon)
    actual, actual_fp32 = torch.ops._C_ascend.npu_rms_norm_cast(x, gamma, epsilon)

    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    torch.testing.assert_close(actual_fp32, actual.float(), rtol=0, atol=0)


@_SKIP_NON_A2_A3
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("num_tokens", "hidden_size"),
    [
        (4, 8192),
        (128, 8192),
        (8, 12288),
    ],
)
def test_rms_norm_cast_multi_stage_reduction_regions(
    dtype: torch.dtype,
    num_tokens: int,
    hidden_size: int,
):
    # Isolate energy in separate 4096-element regions to catch any dropped or
    # misaligned partial sums in two-stage WholeReduceSum or chunked folding.
    epsilon = 1e-6
    base_x, gamma = _make_position_dependent_inputs(num_tokens, hidden_size, dtype, seed=23)
    x = base_x.clone()
    num_regions = hidden_size // 4096
    for region_idx in range(num_regions):
        x[region_idx].zero_()
        start = region_idx * 4096
        end = start + 4096
        x[region_idx, start:end] = base_x[region_idx, start:end]

    expected, _ = torch_npu.npu_rms_norm(x, gamma, epsilon)
    actual, actual_fp32 = torch.ops._C_ascend.npu_rms_norm_cast(x, gamma, epsilon)

    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    torch.testing.assert_close(actual_fp32, actual.float(), rtol=0, atol=0)


@_SKIP_NON_A2_A3
@pytest.mark.parametrize(
    ("num_tokens", "hidden_size", "scale_exp"),
    [
        (1, 4096, 60),  # BF16 key 3 (compact fast reduce)
        (128, 4096, 60),  # BF16 key 4 (double-buffered)
        (128, 8192, 60),  # BF16 key 5 (chunked double-buffered)
        (128, 8192, 63),  # BF16 key 5: 4 * (2^63)^2 = 2^128 overflows if scaled after fold
        (1, 16288, 60),  # BF16 key 3 (compact folded small reduce)
    ],
)
def test_rms_norm_cast_bf16_large_finite(num_tokens: int, hidden_size: int, scale_exp: int):
    # Large finite BF16 inputs whose squares fit in FP32 (up to 2^126) must not
    # overflow to +Inf -> 0.0 during per-chunk folding or full reduction.
    row_idx = torch.arange(num_tokens, device="npu").unsqueeze(1)
    col_idx = torch.arange(hidden_size, device="npu").unsqueeze(0)
    signs = 1.0 - 2.0 * ((row_idx + col_idx) % 2).to(torch.float32)
    x = (signs * (2.0**scale_exp)).to(torch.bfloat16)
    gamma = torch.ones(hidden_size, dtype=torch.bfloat16, device="npu")

    actual, actual_fp32 = torch.ops._C_ascend.npu_rms_norm_cast(x, gamma, 1e-6)

    expected = signs.to(torch.bfloat16)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_fp32, actual.float(), rtol=0, atol=0)


@_SKIP_NON_A2_A3
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("num_tokens", [8, 128])
def test_rms_norm_cast_zero_epsilon(dtype: torch.dtype, num_tokens: int):
    x, gamma = _make_position_dependent_inputs(num_tokens, 128, dtype, seed=31)
    x[0].zero_()

    actual, actual_fp32 = torch.ops._C_ascend.npu_rms_norm_cast(x, gamma, 0.0)
    expected_nonzero, _ = torch_npu.npu_rms_norm(x[1:], gamma, 0.0)

    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(actual[1:], expected_nonzero, rtol=rtol, atol=atol)
    assert torch.isnan(actual[0]).all()
    assert torch.isnan(actual_fp32[0]).all()
    torch.testing.assert_close(actual_fp32, actual.float(), rtol=0, atol=0, equal_nan=True)


@_SKIP_NON_A2_A3
@pytest.mark.parametrize("epsilon", [-1e-6, float("nan"), float("inf"), float("-inf")])
def test_rms_norm_cast_invalid_epsilon(epsilon: float):
    x = torch.randn(4, 128, dtype=torch.bfloat16, device="npu")
    gamma = torch.randn(128, dtype=torch.bfloat16, device="npu")

    with pytest.raises(RuntimeError):
        torch.ops._C_ascend.npu_rms_norm_cast(x, gamma, epsilon)


@_SKIP_NON_A2_A3
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rms_norm_cast_empty_and_ub_boundary(dtype: torch.dtype):
    x_empty_rows = torch.empty((0, 128), dtype=dtype, device="npu")
    gamma_128 = torch.ones(128, dtype=dtype, device="npu")
    with pytest.raises(RuntimeError, match="non-empty"):
        torch.ops._C_ascend.npu_rms_norm_cast(x_empty_rows, gamma_128, 1e-6)

    x_empty_cols = torch.empty((4, 0), dtype=dtype, device="npu")
    gamma_0 = torch.empty((0,), dtype=dtype, device="npu")
    with pytest.raises(RuntimeError, match="non-empty"):
        torch.ops._C_ascend.npu_rms_norm_cast(x_empty_cols, gamma_0, 1e-6)

    # 192 KiB UB boundary: H = 16288 is accepted, H = 16289 is rejected.
    x_max, gamma_max = _make_position_dependent_inputs(2, 16288, dtype, seed=37)
    expected_max, _ = torch_npu.npu_rms_norm(x_max, gamma_max, 1e-6)
    actual_max, actual_max_fp32 = torch.ops._C_ascend.npu_rms_norm_cast(x_max, gamma_max, 1e-6)
    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(actual_max, expected_max, rtol=rtol, atol=atol)
    torch.testing.assert_close(actual_max_fp32, actual_max.float(), rtol=0, atol=0)

    x_over = torch.randn(2, 16289, dtype=dtype, device="npu")
    gamma_over = torch.ones(16289, dtype=dtype, device="npu")
    with pytest.raises(RuntimeError):
        torch.ops._C_ascend.npu_rms_norm_cast(x_over, gamma_over, 1e-6)


@_SKIP_NON_A2_A3
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("num_tokens", "hidden_size"),
    [
        (16, 7168),  # keys 1 / 3 (compact)
        (128, 7168),  # keys 2 / 4 (double-buffered)
        (128, 8192),  # key 2 (FP16) / key 5 (BF16 chunked double-buffered)
    ],
)
def test_rms_norm_cast_npu_graph(
    dtype: torch.dtype,
    num_tokens: int,
    hidden_size: int,
):
    x, gamma = _make_position_dependent_inputs(num_tokens, hidden_size, dtype, seed=11)
    x_replay_1, _ = _make_position_dependent_inputs(num_tokens, hidden_size, dtype, seed=41)
    x_replay_2, _ = _make_position_dependent_inputs(num_tokens, hidden_size, dtype, seed=73)
    x_replay_2 = x_replay_2 * 0.5 - 0.25

    expected_1, _ = torch_npu.npu_rms_norm(x_replay_1, gamma, 1e-6)
    expected_2, _ = torch_npu.npu_rms_norm(x_replay_2, gamma, 1e-6)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(
        graph,
        capture_error_mode="thread_local",
        auto_dispatch_capture=True,
    ):
        actual, actual_fp32 = torch.ops._C_ascend.npu_rms_norm_cast(
            x,
            gamma,
            1e-6,
        )

    rtol, atol = _tolerances(dtype)
    for replay_x, expected in ((x_replay_1, expected_1), (x_replay_2, expected_2)):
        x.copy_(replay_x)
        graph.replay()
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
        torch.testing.assert_close(actual_fp32, actual.float(), rtol=0, atol=0)
