# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""CPU unit tests for the RMSNorm operator's start-up gate and dtype routing.

Three operator scenarios are supported, and nothing else:

* ``patched_fp32``    -- float32 input -> FP32 kernel (the gap this patch fills);
* ``patched_fp16``    -- float16/bfloat16 input, switch off -> the historical
                         low-precision kernel, bit-for-bit;
* ``fp16_in_fp32_out`` -- float16 input with
                         ``VLLM_ASCEND_RMS_NORM_COMPUTE_FP32=1`` -> FP32
                         arithmetic, float16 output.

The start-up gate is checked separately: it is the historical device/-
``enable_custom_op()`` check, and ``VLLM_BATCH_INVARIANT=1`` disables custom ops
before ``vllm_ascend.vllm_ascend_C`` is ever imported.
"""

import os
from unittest import mock

import pytest
import torch

from vllm_ascend.ops.rms_norm import (
    ENV_NAME,
    compute_dtype,
    compute_fp32_enabled,
    native_rms_norm,
    reset_configured_for_tests,
    rms_norm,
    rms_norm_cast_pair,
)


@pytest.fixture(autouse=True)
def _clear_env():
    """The switch never leaks between test cases.

    The module caches the resolved switch (it is a start-up decision), so the cache
    has to be dropped around every case that changes the environment.
    """
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop(ENV_NAME, None)
        reset_configured_for_tests()
        yield
        reset_configured_for_tests()


@pytest.mark.parametrize(
    "fp32_compute,dtype,expected",
    [
        # float32 always computes in FP32 -- the switch does not govern it.
        ("0", torch.float32, torch.float32),
        ("1", torch.float32, torch.float32),
        # low precision follows its own dtype by default (historical semantics).
        ("0", torch.float16, torch.float16),
        ("0", torch.bfloat16, torch.bfloat16),
        # the opt-in switch widens half-precision arithmetic to FP32.
        ("1", torch.float16, torch.float32),
        ("1", torch.bfloat16, torch.float32),
    ],
)
def test_compute_dtype_is_selected_automatically(fp32_compute, dtype, expected):
    x = torch.randn(2, 8, dtype=dtype)
    with mock.patch.dict(os.environ, {ENV_NAME: fp32_compute}):
        reset_configured_for_tests()
        assert compute_fp32_enabled() is (fp32_compute == "1")
        assert compute_dtype(x) == expected


def test_the_switch_is_resolved_once_at_startup():
    """A start-up decision must not be re-parsed on every decode step."""
    with mock.patch.dict(os.environ, {ENV_NAME: "1"}):
        reset_configured_for_tests()
        assert compute_fp32_enabled() is True
        os.environ[ENV_NAME] = "0"
        assert compute_fp32_enabled() is True, "the cached value must survive an env change"
    reset_configured_for_tests()
    assert compute_fp32_enabled() is False


def test_fp32_compute_switch_is_off_by_default():
    assert compute_fp32_enabled() is False


@pytest.mark.parametrize("raw", ["", "  "])
def test_empty_switch_value_is_treated_as_unset(raw):
    with mock.patch.dict(os.environ, {ENV_NAME: raw}):
        assert compute_fp32_enabled() is False


@pytest.mark.parametrize("raw", ["true", "yes", "2", "fp32"])
def test_invalid_switch_value_is_rejected(raw):
    with mock.patch.dict(os.environ, {ENV_NAME: raw}), pytest.raises(ValueError, match=ENV_NAME):
        compute_fp32_enabled()


@pytest.mark.parametrize(
    "dtype,fp32_compute,expected_attrs",
    [
        # patched_fp32: the six-argument call, both outputs written, CR rsqrt.
        (torch.float32, "0", (1, 0, 1)),
        (torch.float32, "1", (1, 0, 1)),
        # patched_fp16: the historical three-argument call, no attributes at all.
        (torch.float16, "0", ()),
        (torch.bfloat16, "0", ()),
        # fp16_in_fp32_out: same tensors, FP32 arithmetic in the kernel.
        (torch.float16, "1", (1, 0, 1, 1)),
        (torch.bfloat16, "1", (1, 0, 1, 1)),
    ],
)
def test_dispatch_passes_the_documented_operator_arguments(dtype, fp32_compute, expected_attrs):
    x = torch.randn(2, 8, dtype=dtype)
    weight = torch.ones(8, dtype=dtype)
    outputs = (x, x.float())
    with (
        mock.patch.dict(os.environ, {ENV_NAME: fp32_compute}),
        mock.patch.object(torch.ops._C_ascend, "npu_rms_norm_cast", create=True, return_value=outputs) as op,
    ):
        reset_configured_for_tests()
        assert rms_norm_cast_pair(x, weight, 1e-6) is outputs
    called_x, called_weight, called_eps, *attrs = op.call_args.args
    assert called_x is x and called_weight is weight, "the operator always receives the caller's tensors"
    assert called_eps == 1e-6
    assert attrs == list(expected_attrs)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fp16_in_fp32_out_is_a_kernel_switch_not_a_python_cast(dtype):
    x = torch.randn(16, 5120, dtype=dtype)
    weight = torch.randn(5120, dtype=dtype)
    y = torch.empty_like(x)
    y_fp32 = torch.randn(16, 5120, dtype=torch.float32)
    with (
        mock.patch.dict(os.environ, {ENV_NAME: "1"}),
        mock.patch.object(torch.ops._C_ascend, "npu_rms_norm_cast", create=True, return_value=(y, y_fp32)) as op,
    ):
        reset_configured_for_tests()
        actual, actual_fp32 = rms_norm_cast_pair(x, weight, 1e-6)
    called_x, called_weight, _, rsqrt_mode, tiled, write_y_fp32, compute_fp32 = op.call_args.args
    assert called_x is x and called_weight is weight
    assert (rsqrt_mode, tiled, write_y_fp32, compute_fp32) == (1, 0, 1, 1)
    assert actual is y and actual.dtype == dtype
    assert actual_fp32 is y_fp32


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_missing_custom_op_returns_none_for_every_dtype(dtype):
    """The gate's ``None`` contract is what the caller switches on."""
    x = torch.randn(2, 8, dtype=dtype)
    weight = torch.ones(8, dtype=dtype)
    with mock.patch("vllm_ascend.ops.rms_norm._custom_op", return_value=None):
        assert rms_norm_cast_pair(x, weight, 1e-6) is None


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_public_entry_point_falls_back_to_fused_operator(dtype):
    x = torch.randn(2, 8, dtype=dtype)
    weight = torch.ones(8, dtype=dtype)
    with (
        mock.patch("vllm_ascend.ops.rms_norm.native_rms_norm", return_value=x) as native,
        mock.patch("vllm_ascend.ops.rms_norm._custom_op", return_value=None),
    ):
        assert rms_norm(x, weight, 1e-6) is x
    native.assert_called_once_with(x, weight, 1e-6)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fp32_compute_fallback_preserves_precision_without_custom_op(dtype):
    """Switch on, no custom op: keep FP32 arithmetic around the fused operator."""
    x = torch.randn(2, 8, dtype=dtype)
    weight = torch.ones(8, dtype=dtype)
    fake_npu = mock.MagicMock()
    fake_npu.npu_rms_norm.side_effect = lambda a, w, e: (torch.empty_like(a), torch.empty_like(a))
    with (
        mock.patch.dict(os.environ, {ENV_NAME: "1"}),
        mock.patch("vllm_ascend.ops.rms_norm._custom_op", return_value=None),
        mock.patch.dict("sys.modules", {"torch_npu": fake_npu}),
    ):
        reset_configured_for_tests()
        y = rms_norm(x, weight, 1e-6)
    assert fake_npu.npu_rms_norm.call_args.args[0].dtype == torch.float32
    assert fake_npu.npu_rms_norm.call_args.args[1].dtype == torch.float32
    assert y.dtype == dtype, "the caller's dtype is preserved on the way out"


def test_native_helper_uses_fused_operator_unchanged():
    x = torch.randn(2, 8, dtype=torch.float16)
    weight = torch.ones(2, 8, dtype=torch.float16)
    fake_npu = mock.MagicMock()
    fake_npu.npu_rms_norm.return_value = (x, torch.ones_like(x))
    with mock.patch.dict("sys.modules", {"torch_npu": fake_npu}):
        assert native_rms_norm(x, weight, 1e-6) is x
    fake_npu.npu_rms_norm.assert_called_once_with(x, weight, 1e-6)
