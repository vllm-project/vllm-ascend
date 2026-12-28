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
#

"""Unit tests for the model-agnostic HiFloat4 quantization interfaces."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch_npu

from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams, build_quant_params
from vllm_ascend.quantization import quant_parser
from vllm_ascend.quantization import utils as quant_utils
from vllm_ascend.quantization.quant_parser import QuantTypeMapping
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.quantization.utils import (
    get_hif4_scale_dtype,
    get_hif4_x2_dtype,
    hif4_dynamic_quant,
    hif4_swiglu_quant,
)


@pytest.fixture
def hif4_dtypes(monkeypatch):
    # These dtypes are provided by the CANN 9.3.0 torch_npu stack; older builds
    # and CPU-only CI do not expose them, so stub them for the tests.
    monkeypatch.setattr(torch_npu, "hifloat4_x2", torch.uint8, raising=False)
    monkeypatch.setattr(torch_npu, "hifloat4_scale", torch.float32, raising=False)


@pytest.fixture
def cann_ops_nn(monkeypatch):
    # The delivered package registers ``torch.ops.cann_ops_nn`` on import; CPU-only
    # CI does not have it, so stub both the module and the two ops it provides.
    dynamic_hi_f4_quant = MagicMock(return_value=("packed", "scale"))
    swiglu_hi_f4_quant = MagicMock(return_value=("packed", "scale"))
    monkeypatch.setitem(sys.modules, "cann_ops_nn", ModuleType("cann_ops_nn"))
    monkeypatch.setattr(
        torch.ops,
        "cann_ops_nn",
        SimpleNamespace(dynamic_hi_f4_quant=dynamic_hi_f4_quant, swiglu_hi_f4_quant=swiglu_hi_f4_quant),
        raising=False,
    )
    return SimpleNamespace(dynamic_hi_f4_quant=dynamic_hi_f4_quant, swiglu_hi_f4_quant=swiglu_hi_f4_quant)


def test_hif4_parser_mappings(hif4_dtypes):
    settings = QuantTypeMapping.get_quant_settings()
    assert settings["W4A4_HIFP4"] == {
        "act_quant_type": torch.uint8,
        "weight_quant_type": torch.uint8,
        "scale_dtype": torch.float32,
        "per_token_scale_dtype": torch.float32,
    }
    assert settings["W4A8_HIFP4_MXFP8"] == {
        "act_quant_type": torch.float8_e4m3fn,
        "weight_quant_type": torch.uint8,
        "scale_dtype": torch.float32,
        "per_token_scale_dtype": torch_npu.float8_e8m0fnu,
    }


def test_hif4_parser_mapping_is_lazy():
    settings = QuantTypeMapping.get_quant_settings()
    with (
        patch.object(quant_parser, "get_hif4_x2_dtype", return_value=torch.uint8) as x2,
        patch.object(quant_parser, "get_hif4_scale_dtype", return_value=torch.float32) as scale,
    ):
        # Indexing and membership checks stay lazy for non-HiF4 entries and for
        # HiF4 membership; only indexing a HiF4 entry resolves the HiF4 dtypes.
        assert settings["W8A8_MXFP8"]["act_quant_type"] == torch.float8_e4m3fn
        assert "W8A8_MXFP8" in settings
        assert "W4A4_HIFP4" in settings
        assert "W4A8_HIFP4_MXFP8" in settings
        assert "W4A4_HIF4" not in settings
        assert "NOT_A_QUANT_TYPE" not in settings
        x2.assert_not_called()
        scale.assert_not_called()
        assert settings["W4A4_HIFP4"]["act_quant_type"] == torch.uint8
    x2.assert_called_once_with()
    scale.assert_called_once_with()


def test_hif4_dtype_getters_resolve_on_call_without_fallback(hif4_dtypes):
    assert get_hif4_x2_dtype() == torch.uint8
    assert get_hif4_scale_dtype() == torch.float32
    # A torch_npu build without the HiF4 dtypes must raise, not fall back.
    with patch.object(quant_utils, "torch_npu", SimpleNamespace()):
        with pytest.raises(AttributeError):
            get_hif4_x2_dtype()
        with pytest.raises(AttributeError):
            get_hif4_scale_dtype()


def test_hif4_moe_quant_params(hif4_dtypes):
    params = MoEQuantParams(quant_type=QuantType.W4A4HIF4)
    assert params.is_quant
    assert not params.is_mxfp
    assert params.is_hif4
    assert params.is_mxfp_or_hif4
    assert not params.dispatch_with_quant
    assert params.get_dst_type == torch.uint8
    assert params.get_scale_type == torch.float32


def test_w4a8_hif4_type_is_registered_but_has_no_moe_params():
    # W4A8_HIFP4_MXFP8 is a linear scheme; without a MoE method/metadata its
    # MoEQuantParams entry must not claim the shared MXFP MoE leaves.
    params = MoEQuantParams(quant_type=QuantType.W4A8HIF4MXFP8)
    assert params.is_quant
    assert not params.is_mxfp
    assert not params.is_hif4
    assert not params.is_mxfp_or_hif4
    assert not params.dispatch_with_quant


def test_build_hif4_quant_params_keeps_mxfp_leaf():
    params = build_quant_params(
        quant_type=QuantType.W4A4HIF4,
        comm_quant_mode=None,
        mxfp_act_quant_type=torch.float32,
        mxfp_weight_quant_type=torch.float32,
        mxfp_scale_dtype=torch.float32,
        mxfp_per_token_scale_dtype=torch.float32,
        mxfp_use_bf16=False,
        is_per_channel_weight=False,
    )
    assert params.mxfp is not None
    assert not params.is_mxfp
    assert params.is_hif4
    assert params.is_mxfp_or_hif4
    assert params.mxfp.act_quant_type == torch.float32
    assert params.mxfp.use_bf16 is False


def test_hif4_dynamic_quant_uses_delivered_op(cann_ops_nn):
    input_tensor = torch.zeros(2, 16, dtype=torch.bfloat16)

    assert hif4_dynamic_quant(input_tensor, axis=-1) == ("packed", "scale")
    cann_ops_nn.dynamic_hi_f4_quant.assert_called_once_with(input_tensor, axis=-1)


def test_hif4_swiglu_quant_uses_delivered_op(cann_ops_nn):
    input_tensor = torch.zeros(4, 8, dtype=torch.bfloat16)

    assert hif4_swiglu_quant(input_tensor, clamp_limit=1.0e9) == ("packed", "scale")
    cann_ops_nn.swiglu_hi_f4_quant.assert_called_once_with(
        input_tensor,
        activate_dim=-1,
        activate_left=True,
        swiglu_mode=0,
        clamp_limit=1.0e9,
        glu_alpha=1.702,
        glu_bias=1.0,
        axis=-1,
    )
