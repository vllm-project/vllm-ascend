# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.

"""Unit tests for the model-agnostic HiFloat4 quantization interfaces."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch_npu

from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams, build_quant_params
from vllm_ascend.quantization import utils as quant_utils
from vllm_ascend.quantization.quant_parser import QuantTypeMapping
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.quantization.utils import HIFLOAT4_SCALE_DTYPE, HIFLOAT4_X2_DTYPE, hif4_dynamic_quant


@pytest.fixture(autouse=True)
def _clear_hif4_dynamic_quant_cache():
    # ``_load_hif4_dynamic_quant_op`` is lru_cache'd, so every case starts clean.
    quant_utils._load_hif4_dynamic_quant_op.cache_clear()
    yield
    quant_utils._load_hif4_dynamic_quant_op.cache_clear()


def test_hif4_quant_type_values_are_stable():
    assert QuantType.W4A4HIF4.value == 10
    assert QuantType.W4A8HIF4MXFP8.value == 11


def test_hif4_parser_mappings():
    settings = QuantTypeMapping.get_quant_settings()
    assert settings["W4A4_HIF4"] == {
        "act_quant_type": HIFLOAT4_X2_DTYPE,
        "weight_quant_type": HIFLOAT4_X2_DTYPE,
        "scale_dtype": HIFLOAT4_SCALE_DTYPE,
        "per_token_scale_dtype": HIFLOAT4_SCALE_DTYPE,
    }
    assert settings["W4A8_HIFP4_MXFP8"] == {
        "act_quant_type": torch.float8_e4m3fn,
        "weight_quant_type": HIFLOAT4_X2_DTYPE,
        "scale_dtype": HIFLOAT4_SCALE_DTYPE,
        "per_token_scale_dtype": torch_npu.float8_e8m0fnu,
    }


@pytest.mark.parametrize("quant_type", [QuantType.W4A4HIF4, QuantType.W4A8HIF4MXFP8])
def test_hif4_moe_quant_params(quant_type):
    params = MoEQuantParams(quant_type=quant_type)
    assert params.is_quant
    assert params.is_mxfp
    assert not params.dispatch_with_quant
    assert params.get_dst_type is None
    assert params.get_scale_type is None


@pytest.mark.parametrize(
    ("quant_type", "dst_type", "scale_type"),
    [
        (QuantType.W8A8, torch.int8, torch.float32),
        (QuantType.W4A8, torch.int8, torch.float32),
        (QuantType.W8A8MXFP, torch.float8_e4m3fn, torch_npu.float8_e8m0fnu),
        (QuantType.W4A4MXFP, torch_npu.float4_e2m1fn_x2, torch_npu.float8_e8m0fnu),
        (QuantType.W4A8MXFP, torch.float8_e4m3fn, torch_npu.float8_e8m0fnu),
        (QuantType.W8A8FP, torch.float8_e4m3fn, torch.float32),
        (QuantType.W4A16MXFP, None, None),
    ],
)
def test_comm_quant_dtypes_follow_dispatch_with_quant(quant_type, dst_type, scale_type):
    params = MoEQuantParams(quant_type=quant_type)
    assert params.dispatch_with_quant == (dst_type is not None)
    assert params.get_dst_type == dst_type
    assert params.get_scale_type == scale_type


@pytest.mark.parametrize("quant_type", [QuantType.W4A4HIF4, QuantType.W4A8HIF4MXFP8])
def test_build_hif4_quant_params_keeps_mxfp_leaf(quant_type):
    params = build_quant_params(
        quant_type=quant_type,
        comm_quant_mode=None,
        mxfp_act_quant_type=torch.float32,
        mxfp_weight_quant_type=torch.float32,
        mxfp_scale_dtype=torch.float32,
        mxfp_per_token_scale_dtype=torch.float32,
        mxfp_use_bf16=False,
        is_per_channel_weight=False,
    )
    assert params.mxfp is not None
    assert params.mxfp.act_quant_type == torch.float32
    assert params.mxfp.use_bf16 is False


def test_hif4_dynamic_quant_prefers_delivered_op():
    delivered = MagicMock(return_value=("packed", "scale"))
    package = MagicMock()
    package.dynamic_hi_f4_quant = delivered
    input_tensor = torch.zeros(2, 16, dtype=torch.bfloat16)

    with (
        patch.object(quant_utils, "import_module"),
        patch.object(quant_utils.torch.ops, "cann_ops_nn", package, create=True),
    ):
        result = hif4_dynamic_quant(input_tensor, axis=-1)

    assert result == ("packed", "scale")
    delivered.assert_called_once_with(input_tensor, axis=-1)


def test_hif4_dynamic_quant_requires_delivered_package():
    with (
        patch.object(quant_utils, "import_module", side_effect=ImportError("no cann_ops_nn")),
        pytest.raises(RuntimeError, match="dynamic_hi_f4_quant"),
    ):
        hif4_dynamic_quant(torch.zeros(2, 16))


def test_hif4_dynamic_quant_requires_registered_op():
    package = SimpleNamespace(swiglu_hi_f4_quant=MagicMock())
    with (
        patch.object(quant_utils, "import_module"),
        patch.object(quant_utils.torch.ops, "cann_ops_nn", package, create=True),
        pytest.raises(RuntimeError, match="dynamic_hi_f4_quant"),
    ):
        hif4_dynamic_quant(torch.zeros(2, 16))
