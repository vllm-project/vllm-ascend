# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.rms_norm import rms_norm


def _tolerances(dtype: torch.dtype) -> tuple[float, float]:
    # Independent FP32 reductions can land on adjacent BF16 values.
    tolerance = 2e-2 if dtype == torch.bfloat16 else 2e-3
    return tolerance, tolerance


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="RmsNormCast is configured for Ascend A2/A3",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("num_tokens", [1, 16, 128])
def test_rms_norm_cast(dtype: torch.dtype, num_tokens: int):
    torch.manual_seed(7)
    hidden_size = 7168
    epsilon = 1e-6
    x = torch.randn(num_tokens, hidden_size, dtype=dtype, device="npu")
    gamma = torch.randn(hidden_size, dtype=dtype, device="npu")

    expected, _ = torch_npu.npu_rms_norm(x, gamma, epsilon)
    actual, actual_fp32 = torch.ops._C_ascend.npu_rms_norm_cast(x, gamma, epsilon, 0)

    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    # Routing must consume the widened, already-rounded RMSNorm result.
    torch.testing.assert_close(actual_fp32, actual.float(), rtol=0, atol=0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="RmsNormCast is configured for Ascend A2/A3",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_rms_norm_cast_npu_graph(dtype: torch.dtype):
    torch.manual_seed(11)
    x = torch.randn(16, 7168, dtype=dtype, device="npu")
    gamma = torch.randn(7168, dtype=dtype, device="npu")
    expected, _ = torch_npu.npu_rms_norm(x, gamma, 1e-6)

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
    graph.replay()

    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    torch.testing.assert_close(actual_fp32, actual.float(), rtol=0, atol=0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="RmsNormCast is configured for Ascend A2/A3",
)
@pytest.mark.parametrize("num_tokens", [1, 16, 128])
@pytest.mark.parametrize("rsqrt_mode", [0, 1])
def test_rms_norm_cast_cr_rsqrt(num_tokens: int, rsqrt_mode: int):
    # Correctly-rounded rsqrt is a contract of the FP32 patch path only.
    # FP16/BF16 deliberately keep the upstream Sqrt/Div behaviour.
    torch.manual_seed(23)
    hidden_size, epsilon = 7168, 1e-6
    x = torch.randn(num_tokens, hidden_size, dtype=torch.float32, device="npu")
    gamma = torch.randn(hidden_size, dtype=torch.float32, device="npu")
    actual, actual_fp32 = torch.ops._C_ascend.npu_rms_norm_cast(x, gamma, epsilon, rsqrt_mode, 0, 0)
    x64 = x.double().cpu()
    w64 = gamma.double().cpu()
    variance = x64.pow(2).mean(-1, keepdim=True)
    ref = (x64 * torch.rsqrt(variance + epsilon) * w64).float()
    torch.testing.assert_close(actual.cpu(), ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual_fp32.cpu(), actual.float().cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("path", ["auto", "native"])
def test_low_precision_rms_norm_stays_on_fused_operator(dtype: torch.dtype, path: str):
    torch.manual_seed(41)
    x = torch.randn(16, 5120, dtype=dtype, device="npu")
    gamma = torch.randn(5120, dtype=dtype, device="npu")
    expected, _ = torch_npu.npu_rms_norm(x, gamma, 1e-6)
    with pytest.MonkeyPatch.context() as patch_env:
        patch_env.setenv("VLLM_ASCEND_RMSNORM_PATH", path)
        actual = rms_norm(x, gamma, 1e-6)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="RmsNormCast is configured for Ascend A2/A3",
)
def test_fp32_rms_norm_dispatch_and_kill_switch():
    torch.manual_seed(43)
    x = torch.randn(16, 5120, dtype=torch.float32, device="npu")
    gamma = torch.randn(5120, dtype=torch.float32, device="npu")
    fast, _ = torch.ops._C_ascend.npu_rms_norm_cast(x, gamma, 1e-6, 1, 0, 1)
    with pytest.MonkeyPatch.context() as patch_env:
        patch_env.setenv("VLLM_ASCEND_RMSNORM_PATH", "auto")
        torch.testing.assert_close(rms_norm(x, gamma, 1e-6), fast, rtol=0, atol=0)
        patch_env.setenv("VLLM_ASCEND_RMSNORM_PATH", "native")
        expected, _ = torch_npu.npu_rms_norm(x, gamma, 1e-6)
        torch.testing.assert_close(rms_norm(x, gamma, 1e-6), expected, rtol=0, atol=0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="RmsNormCast is configured for Ascend A2/A3",
)
@pytest.mark.parametrize("hidden", [5120, 7168])
def test_rms_norm_cast_fast_single_output(hidden: int):
    torch.manual_seed(37)
    x = torch.randn(16, hidden, dtype=torch.float32, device="npu")
    gamma = torch.randn(hidden, dtype=torch.float32, device="npu")
    actual, y_fp32 = torch.ops._C_ascend.npu_rms_norm_cast(x, gamma, 1e-6, 1, 0, 0)
    x64, w64 = x.double(), gamma.double()
    var = x64.pow(2).mean(-1, keepdim=True)
    ref = ((x64 * torch.rsqrt(var + 1e-6)) * w64).float()
    torch.testing.assert_close(actual, ref, rtol=1e-5, atol=1e-6)
    # write_y_fp32=0: the pair contract still returns a second tensor, so the
    # kernel must alias it to the computed y instead of leaving it untouched
    # (an unwritten at::empty would expose uninitialized memory).
    torch.testing.assert_close(y_fp32, actual, rtol=0, atol=0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="RmsNormCast is configured for Ascend A2/A3",
)
@pytest.mark.parametrize("hidden", [5120, 65536])
def test_rms_norm_cast_tiled_fp32(hidden: int):
    torch.manual_seed(31)
    x = torch.randn(2, hidden, dtype=torch.float32, device="npu")
    gamma = torch.randn(hidden, dtype=torch.float32, device="npu")
    actual, actual_fp32 = torch.ops._C_ascend.npu_rms_norm_cast(x, gamma, 1e-6, 1, 1)
    if hidden > 8192:
        # Stress path: only finite/output-shape assertions on CI hardware.
        assert torch.isfinite(actual).all()
        assert actual.shape == x.shape
        assert actual_fp32.dtype == torch.float32
    else:
        x64, w64 = x.double(), gamma.double()
        var = x64.pow(2).mean(-1, keepdim=True)
        ref = ((x64 * torch.rsqrt(var + 1e-6)) * w64).float()
        torch.testing.assert_close(actual, ref, rtol=1e-5, atol=1e-6)
    single, single_fp32 = torch.ops._C_ascend.npu_rms_norm_cast(x, gamma, 1e-6, 1, 1, 0)
    torch.testing.assert_close(single_fp32, single, rtol=0, atol=0)
