# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import gc
import math
import random

import numpy as np
import pytest
import torch

from vllm_ascend.device.device_config import check_ascend_device_type, get_ascend_device_type, is_950
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import bootstrap_custom_op_env

EPSILON = 1e-6

seed = 45
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)


def npu_add_rms_norm_bias_golden(input_x1, input_x2, input_gamma, input_beta, kernelType, epsilon=0.000001):
    ori_x_shape = input_x1.shape
    ori_gamma_shape = input_gamma.shape
    xlength = len(ori_x_shape)
    gammaLength = len(ori_gamma_shape)
    torchType32 = torch.float32
    rstdShape = []
    rstdSize = 1
    for i in range(xlength):
        if i < (xlength - gammaLength):
            rstdShape.append(ori_x_shape[i])
            rstdSize = rstdSize * ori_x_shape[i]
        else:
            rstdShape.append(1)

    n = xlength - gammaLength
    gammaSize = np.multiply.reduce(np.array(ori_gamma_shape))
    input_gamma = input_gamma.reshape(gammaSize)
    if input_beta is not None:
        input_beta = input_beta.reshape(gammaSize)
    x1_shape = ori_x_shape[0:n] + input_gamma.shape
    input_x1 = input_x1.reshape(x1_shape)
    input_x2 = input_x2.reshape(x1_shape)

    if kernelType == 1:
        oriType = torch.float16
        xOut = input_x1.to(oriType) + input_x2.to(oriType)
    elif kernelType == 2:
        oriType = torch.bfloat16
        x_fp32 = input_x1.to(torchType32) + input_x2.to(torchType32)
        xOut = x_fp32.to(oriType)
    else:
        oriType = torch.float32
        xOut = input_x1.to(torchType32) + input_x2.to(torchType32)
    x_fp32 = xOut.to(torchType32)
    avgFactor = 1 / gammaSize
    x_2 = torch.pow(x_fp32, 2)
    x_2_mean = x_2 * avgFactor
    tmp_sum = torch.sum(x_2_mean, axis=-1, keepdims=True)
    tmp_add_eps = tmp_sum + epsilon
    std = torch.sqrt(tmp_add_eps)
    rstd = 1 / std
    result_mid = x_fp32 * rstd
    if kernelType == 1:
        result_mid_ori = result_mid.to(oriType)
        y_array = result_mid_ori * input_gamma.to(oriType)
        if input_beta is not None:
            y_array = y_array + input_beta.to(oriType)
    elif kernelType == 2:
        result_mid_ori = result_mid.to(oriType)
        y_array = result_mid_ori.to(torchType32) * input_gamma.to(torchType32)
        if input_beta is not None:
            y_array = y_array + input_beta.to(torchType32)
    else:
        y_array = result_mid.to(torchType32) * input_gamma.to(torchType32)
        if input_beta is not None:
            y_array = y_array + input_beta.to(torchType32)
    rstdOut = rstd.reshape(rstdShape).to(torchType32)
    yOut = y_array.reshape(ori_x_shape).to(oriType)
    xOut = x_fp32.reshape(ori_x_shape).to(oriType)
    return yOut, rstdOut, xOut


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Legacy AddRmsNormBias reference targets A2/A3; A5 has a separate reference",
)
@pytest.mark.parametrize(
    "row,col,dtype,atol,rtol,kernelType",
    [
        (row, col, dtype, atol, rtol, kernel_type)
        for dtype, atol, rtol, kernel_type in (
            (torch.float16, 0.0010986328125, 0.0010986328125, 1),
            (torch.bfloat16, 0.0079345703125, 0.0079345703125, 2),
            (torch.float32, 0.000244140625, 0.000244140625, 3),
        )
        for row, col in ((1, 8), (1000, 15000), (1000, 128), (128, 7168))
    ]
    # Preserve the unaligned, medium-width FP16 reduction without another dtype sweep.
    + [(77, 3000, torch.float16, 0.0010986328125, 0.0010986328125, 1)],
)
def test_quant_fpx_linear(row: int, col: int, dtype, atol, rtol, kernelType):
    shape_x = [row, col]
    shape_gamma = [col]

    dataType = dtype

    input_x1 = np.random.uniform(1, 10, size=tuple(shape_x)).astype(np.float32)
    input_x1_tensor = torch.tensor(input_x1).type(dataType)

    input_x2 = np.random.uniform(1, 10, size=tuple(shape_x)).astype(np.float32)
    input_x2_tensor = torch.tensor(input_x2).type(dataType)

    input_gamma = np.random.uniform(1, 10, size=tuple(shape_gamma)).astype(np.float32)
    input_gamma_tensor = torch.tensor(input_gamma).type(dataType)

    input_beta = np.random.uniform(1, 10, size=tuple(shape_gamma)).astype(np.float32)
    grad_bias = torch.tensor(input_beta).type(dataType)
    y, rstd, x = torch.ops._C_ascend.npu_add_rms_norm_bias(
        input_x1_tensor.npu(), input_x2_tensor.npu(), input_gamma_tensor.npu(), grad_bias.npu(), 1e-6
    )

    y = y.cpu()
    rstd = rstd.cpu()
    x = x.cpu()

    y1, rstd1, x1 = npu_add_rms_norm_bias_golden(
        input_x1_tensor, input_x2_tensor, input_gamma_tensor, grad_bias, kernelType, epsilon=0.000001
    )

    a = y1 > 1
    a1 = y1 <= 1
    b = rstd1 > 1
    b1 = rstd1 <= 1
    c = x1 > 1
    c1 = x1 <= 1
    torch.testing.assert_close(y * a, y1 * a, atol=atol, rtol=100)
    torch.testing.assert_close(y * a1, y1 * a1, rtol=rtol, atol=100)
    torch.testing.assert_close(rstd * b, rstd1 * b, atol=atol, rtol=100)
    torch.testing.assert_close(rstd * b1, rstd1 * b1, rtol=rtol, atol=100)
    torch.testing.assert_close(x * c, x1 * c, atol=atol, rtol=100)
    torch.testing.assert_close(x * c1, x1 * c1, rtol=rtol, atol=100)
    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Legacy AddRmsNormBias reference targets A2/A3; A5 has a separate reference",
)
@pytest.mark.parametrize(
    "shape,dtype,has_beta,atol,rtol,kernelType",
    [
        # MODE_MULTI_N -> MODE_NORMAL fallback with beta (previously overflowed 192 KiB UB);
        # (385, 10240) gives 9 NORMAL iterations/full core + 7-row tail on 48 cores (10 + 5 on 40 cores).
        ((64, 10240), torch.float16, True, 2e-3, 2e-3, 1),
        ((385, 10240), torch.float16, True, 2e-3, 2e-3, 1),
        ((64, 11264), torch.float16, True, 2e-3, 2e-3, 1),
        ((64, 11264), torch.float16, False, 2e-3, 2e-3, 1),
        # MODE_SPLIT_D FP32 with beta: max 2-tile cap (16064 -> 2x8032), first 3-tile unaligned split
        # ((131, 16065) -> 5360/5360/5345 with 9 SplitD ComputeY calls/full core on 48 cores),
        # first old 192 KiB physical crossing (16161), and 16192 (with and without beta).
        ((64, 16064), torch.float32, True, 5e-4, 5e-4, 3),
        ((131, 16065), torch.float32, True, 5e-4, 5e-4, 3),
        ((64, 16161), torch.float32, True, 5e-4, 5e-4, 3),
        ((64, 16192), torch.float32, True, 5e-4, 5e-4, 3),
        ((64, 16192), torch.float32, False, 5e-4, 5e-4, 3),
    ],
)
@torch.inference_mode()
def test_add_rms_norm_bias_a2_a3_tiling_regressions(shape, dtype, has_beta, atol, rtol, kernelType):
    generator = torch.Generator(device="cpu").manual_seed(45)
    col = shape[-1]
    input_x1_tensor = (torch.rand(shape, generator=generator) * 9.0 + 1.0).to(dtype)
    input_x2_tensor = (torch.rand(shape, generator=generator) * 9.0 + 1.0).to(dtype)
    input_gamma_tensor = (torch.rand((col,), generator=generator) * 9.0 + 1.0).to(dtype)
    grad_bias = (torch.rand((col,), generator=generator) * 9.0 + 1.0).to(dtype) if has_beta else None

    y, rstd, x = torch.ops._C_ascend.npu_add_rms_norm_bias(
        input_x1_tensor.npu(),
        input_x2_tensor.npu(),
        input_gamma_tensor.npu(),
        grad_bias.npu() if grad_bias is not None else None,
        EPSILON,
    )
    y_ref, rstd_ref, x_ref = npu_add_rms_norm_bias_golden(
        input_x1_tensor, input_x2_tensor, input_gamma_tensor, grad_bias, kernelType, epsilon=EPSILON
    )

    torch.testing.assert_close(y.cpu(), y_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(rstd.cpu(), rstd_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(x.cpu(), x_ref, atol=atol, rtol=rtol)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Legacy AddRmsNormBias reference targets A2/A3; A5 has a separate reference",
)
@pytest.mark.parametrize("epsilon", [-1.0, float("nan"), float("inf"), float("-inf")])
@torch.inference_mode()
def test_add_rms_norm_bias_a2_a3_rejects_invalid_epsilon(epsilon):
    columns = 256
    generator = torch.Generator(device="cpu").manual_seed(45)
    x1_cpu = (torch.rand((4, columns), generator=generator) * 9.0 + 1.0).to(torch.float16)
    x2_cpu = (torch.rand((4, columns), generator=generator) * 9.0 + 1.0).to(torch.float16)
    gamma_cpu = (torch.rand((columns,), generator=generator) * 9.0 + 1.0).to(torch.float16)
    beta_cpu = (torch.rand((columns,), generator=generator) * 9.0 + 1.0).to(torch.float16)
    x1, x2, gamma, beta = x1_cpu.npu(), x2_cpu.npu(), gamma_cpu.npu(), beta_cpu.npu()

    # Same-shape control: valid epsilon=0.0 must succeed on these exact tensors.
    y_ctrl, rstd_ctrl, x_ctrl = torch.ops._C_ascend.npu_add_rms_norm_bias(x1, x2, gamma, beta, 0.0)
    y_ref, rstd_ref, x_ref = npu_add_rms_norm_bias_golden(x1_cpu, x2_cpu, gamma_cpu, beta_cpu, 1, epsilon=0.0)
    torch.testing.assert_close(y_ctrl.cpu(), y_ref, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(rstd_ctrl.cpu(), rstd_ref, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(x_ctrl.cpu(), x_ref, atol=2e-3, rtol=2e-3)

    with pytest.raises(RuntimeError) as exc_info:
        torch.ops._C_ascend.npu_add_rms_norm_bias(x1, x2, gamma, beta, epsilon)
    assert str(exc_info.value)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Legacy AddRmsNormBias reference targets A2/A3; A5 has a separate reference",
)
@pytest.mark.parametrize("invalid_case", ["beta_shape", "beta_dtype", "unsupported_dtype"])
@torch.inference_mode()
def test_add_rms_norm_bias_a2_a3_rejects_invalid_beta_and_dtype(invalid_case):
    columns = 256
    x1 = torch.ones((4, columns), dtype=torch.float16, device="npu")
    x2 = torch.zeros_like(x1)
    gamma = torch.ones((columns,), dtype=torch.float16, device="npu")
    valid_beta = torch.zeros((columns,), dtype=torch.float16, device="npu")

    # Control: valid matching beta and supported FP16 dtype succeed on this exact shape.
    y_ctrl, _, _ = torch.ops._C_ascend.npu_add_rms_norm_bias(x1, x2, gamma, valid_beta, EPSILON)
    assert y_ctrl.shape == x1.shape

    if invalid_case == "beta_shape":
        bad_beta = torch.zeros((columns - 1,), dtype=torch.float16, device="npu")
        with pytest.raises(RuntimeError) as exc_info:
            torch.ops._C_ascend.npu_add_rms_norm_bias(x1, x2, gamma, bad_beta, EPSILON)
    elif invalid_case == "beta_dtype":
        bad_beta = torch.zeros((columns,), dtype=torch.float32, device="npu")
        with pytest.raises(RuntimeError) as exc_info:
            torch.ops._C_ascend.npu_add_rms_norm_bias(x1, x2, gamma, bad_beta, EPSILON)
    else:
        x1_i32 = torch.ones((4, columns), dtype=torch.int32, device="npu")
        x2_i32 = torch.zeros_like(x1_i32)
        gamma_i32 = torch.ones((columns,), dtype=torch.int32, device="npu")
        with pytest.raises(RuntimeError) as exc_info:
            torch.ops._C_ascend.npu_add_rms_norm_bias(x1_i32, x2_i32, gamma_i32, None, EPSILON)
    assert str(exc_info.value)


@pytest.fixture(scope="module")
def require_a5_custom_operator():
    if not torch.npu.is_available():
        pytest.skip("A5 AddRmsNormBias requires an Ascend 950 device")
    if not is_950():
        pytest.skip("A5 AddRmsNormBias is tested with an Ascend 950 build")
    check_ascend_device_type()
    bootstrap_custom_op_env()
    import vllm_ascend.vllm_ascend_C  # type: ignore[import-untyped]  # noqa: F401

    assert hasattr(torch.ops._C_ascend, "npu_add_rms_norm_bias")
    assert torch._C._dispatch_has_kernel_for_dispatch_key("_C_ascend::npu_add_rms_norm_bias", "PrivateUse1")
    assert torch._C._dispatch_has_kernel_for_dispatch_key("_C_ascend::npu_add_rms_norm_bias", "Meta")


def npu_add_rms_norm_bias_golden_a5(x1, x2, gamma, beta, epsilon=EPSILON):
    # Normalize the FP32 sum before rounding the residual output. Use FP64 for
    # an independent reference, and add beta before the final output cast.
    normalized_dims = tuple(range(x1.ndim - gamma.ndim, x1.ndim))
    residual_fp32 = x1.float() + x2.float()
    residual_fp64 = residual_fp32.double()
    rstd = torch.rsqrt(residual_fp64.square().mean(normalized_dims, keepdim=True) + epsilon)
    y = residual_fp64 * rstd * gamma.double()
    if beta is not None:
        y = y + beta.double()
    return y.to(x1.dtype), rstd.float(), residual_fp32.to(x1.dtype)


@pytest.mark.skipif(
    get_ascend_device_type() != AscendDeviceType.A5,
    reason="AddRmsNormBias A5 reference targets Ascend A5",
)
@pytest.mark.usefixtures("require_a5_custom_operator")
@pytest.mark.e2e_coverage(
    arch="",
    feature="",
    parallel="",
    deploy="",
    hardware="A5",
    quantization="",
    graph_mode="eager",
)
@pytest.mark.parametrize(
    "shape,gamma_shape,has_beta,dtype,atol,rtol",
    [
        (shape, gamma_shape, has_beta, dtype, atol, rtol)
        for shape, gamma_shape in (
            ((3, 7, 33), (7, 33)),
            ((3, 32771), (32771,)),
            ((1024, 6144), (6144,)),
        )
        for has_beta in (False, True)
        for dtype, atol, rtol in (
            (torch.float16, 2e-3, 2e-3),
            (torch.bfloat16, 1e-2, 1e-2),
            (torch.float32, 2e-6, 2e-5),
        )
    ]
    # Keep exact-width no-beta statistics and residual checks in one original case.
    + [((65, 32768), (32768,), False, torch.float16, 2e-3, 2e-3)],
)
@torch.inference_mode()
def test_add_rms_norm_bias_a5(shape, gamma_shape, has_beta, dtype, atol, rtol):
    generator = torch.Generator(device="cpu").manual_seed(45)
    x1 = torch.randn(shape, generator=generator).to(dtype)
    x2 = torch.randn(shape, generator=generator).to(dtype)
    gamma = torch.linspace(-1.25, 1.25, math.prod(gamma_shape)).reshape(gamma_shape).to(dtype)
    beta = torch.linspace(-0.75, 0.5, math.prod(gamma_shape)).reshape(gamma_shape).to(dtype) if has_beta else None

    y_ref, rstd_ref, residual_ref = npu_add_rms_norm_bias_golden_a5(x1, x2, gamma, beta)
    y, rstd, residual = torch.ops._C_ascend.npu_add_rms_norm_bias(
        x1.npu(), x2.npu(), gamma.npu(), beta.npu() if has_beta else None, EPSILON
    )

    torch.testing.assert_close(y.cpu(), y_ref, atol=atol, rtol=rtol)
    # Statistics are always FP32; the residual has no reduction-order error.
    torch.testing.assert_close(rstd.cpu(), rstd_ref, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(residual.cpu(), residual_ref, atol=0, rtol=0)


@pytest.mark.skipif(
    get_ascend_device_type() != AscendDeviceType.A5,
    reason="AddRmsNormBias A5 reference targets Ascend A5",
)
@pytest.mark.usefixtures("require_a5_custom_operator")
@pytest.mark.e2e_coverage(
    arch="",
    feature="",
    parallel="",
    deploy="",
    hardware="A5",
    quantization="",
    graph_mode="eager",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("columns", [256, 32768])
@torch.inference_mode()
def test_a5_beta_is_added_in_fp32_before_output_cast(dtype, columns):
    x1 = torch.tensor((1.0, 2.0), dtype=dtype).repeat(3, columns // 2)
    x2 = torch.zeros_like(x1)
    gamma = torch.ones(columns, dtype=dtype)
    unbiased_y, _, _ = npu_add_rms_norm_bias_golden_a5(x1, x2, gamma, None)
    beta = -unbiased_y[0]
    y_ref, _, _ = npu_add_rms_norm_bias_golden_a5(x1, x2, gamma, beta)
    # Adding beta after rounding would incorrectly produce zero in this case.
    assert torch.count_nonzero((unbiased_y.float() + beta.float()).to(dtype)) == 0
    assert torch.all(y_ref.abs() > 2e-6)

    y, _, _ = torch.ops._C_ascend.npu_add_rms_norm_bias(x1.npu(), x2.npu(), gamma.npu(), beta.npu(), EPSILON)
    torch.testing.assert_close(y.cpu(), y_ref, atol=2e-6, rtol=0)


@pytest.mark.skipif(
    get_ascend_device_type() != AscendDeviceType.A5,
    reason="AddRmsNormBias A5 reference targets Ascend A5",
)
@pytest.mark.usefixtures("require_a5_custom_operator")
@pytest.mark.e2e_coverage(
    arch="",
    feature="",
    parallel="",
    deploy="",
    hardware="A5",
    quantization="",
    graph_mode="eager",
)
@pytest.mark.parametrize("invalid_beta", ["shape", "dtype"])
@torch.inference_mode()
def test_a5_add_rms_norm_bias_rejects_invalid_beta(invalid_beta):
    columns = 256
    x1 = torch.ones((3, columns), dtype=torch.float16, device="npu")
    x2 = torch.zeros_like(x1)
    gamma = torch.ones(columns, dtype=torch.float16, device="npu")
    if invalid_beta == "shape":
        beta = torch.zeros(columns - 1, dtype=torch.float16, device="npu")
    else:
        beta = torch.zeros(columns, dtype=torch.float32, device="npu")
    with pytest.raises(RuntimeError):
        torch.ops._C_ascend.npu_add_rms_norm_bias(x1, x2, gamma, beta, EPSILON)
