# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""CPU unit tests for the dtype-aware RMSNorm dispatch policy."""

import os
from unittest import mock

import pytest
import torch

from vllm_ascend.ops.rms_norm import (
    ENV_NAME,
    LEGACY_ENV_NAME,
    native_rms_norm,
    rms_norm,
    rms_norm_cast_pair,
    rms_norm_path,
    use_custom_rms_norm,
)


@pytest.mark.parametrize(
    "mode,dtype,expected",
    [
        ("auto", torch.float32, True),
        ("auto", torch.float16, False),
        ("auto", torch.bfloat16, False),
        ("native", torch.float32, False),
        ("custom", torch.bfloat16, True),
        ("fp32", torch.float32, True),
        ("fp16", torch.float16, False),
    ],
)
def test_policy_follows_dtype_and_environment(mode, dtype, expected):
    x = torch.randn(2, 8, dtype=dtype)
    with mock.patch.dict(os.environ, {ENV_NAME: mode, LEGACY_ENV_NAME: ""}):
        assert rms_norm_path() == {"fp32": "custom", "fp16": "native"}.get(mode, mode)
        assert use_custom_rms_norm(x) is expected


def test_legacy_env_name_is_an_alias():
    with mock.patch.dict(os.environ, {ENV_NAME: "", LEGACY_ENV_NAME: "native"}):
        assert rms_norm_path() == "native"


def test_primary_env_wins_over_alias():
    with mock.patch.dict(os.environ, {ENV_NAME: "custom", LEGACY_ENV_NAME: "native"}):
        assert rms_norm_path() == "custom"


def test_invalid_policy_is_rejected():
    with mock.patch.dict(os.environ, {ENV_NAME: "bogus"}), pytest.raises(ValueError, match=ENV_NAME):
        rms_norm_path()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_auto_dispatch_custom_op_arguments(dtype):
    x = torch.randn(2, 8, dtype=dtype)
    weight = torch.ones(8, dtype=dtype)
    outputs = (x, x.float())
    with (
        mock.patch.dict(os.environ, {ENV_NAME: "auto", LEGACY_ENV_NAME: ""}),
        mock.patch.object(torch.ops._C_ascend, "npu_rms_norm_cast", create=True, return_value=outputs) as op,
    ):
        pair = rms_norm_cast_pair(x, weight, 1e-6)
    if dtype == torch.float32:
        assert pair is outputs
        op.assert_called_once_with(x, weight, 1e-6, 1, 0, 0)
    else:
        assert pair is None
        op.assert_not_called()


def test_custom_policy_keeps_low_precision_legacy_mode():
    x = torch.randn(2, 8, dtype=torch.float16)
    weight = torch.ones(8, dtype=torch.float16)
    outputs = (x, x.float())
    with (
        mock.patch.dict(os.environ, {ENV_NAME: "custom"}),
        mock.patch.object(torch.ops._C_ascend, "npu_rms_norm_cast", create=True, return_value=outputs) as op,
    ):
        assert rms_norm_cast_pair(x, weight, 1e-6) is outputs
    op.assert_called_once_with(x, weight, 1e-6, 0)


def test_public_entry_point_falls_back_when_custom_op_missing():
    x = torch.randn(2, 8, dtype=torch.float32)
    weight = torch.ones(8)
    with (
        mock.patch.dict(os.environ, {ENV_NAME: "auto"}),
        mock.patch("vllm_ascend.ops.rms_norm.native_rms_norm", return_value=x) as native,
        mock.patch("vllm_ascend.ops.rms_norm._custom_op", return_value=None),
    ):
        assert rms_norm(x, weight, 1e-6) is x
    native.assert_called_once_with(x, weight, 1e-6)


def test_native_helper_uses_fused_operator():
    x = torch.randn(2, 8, dtype=torch.float16)
    weight = torch.ones(8, dtype=torch.float16)
    fake_npu = mock.MagicMock()
    fake_npu.npu_rms_norm.return_value = (x, torch.ones_like(x))
    with mock.patch.dict("sys.modules", {"torch_npu": fake_npu}):
        assert native_rms_norm(x, weight, 1e-6) is x
    fake_npu.npu_rms_norm.assert_called_once_with(x, weight, 1e-6)
