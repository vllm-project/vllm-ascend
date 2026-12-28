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


@pytest.fixture(autouse=True)
def _clear_hif4_op_caches():
    # The op loaders are lru_cache'd, so every case starts clean.
    quant_utils._load_hif4_dynamic_quant_op.cache_clear()
    quant_utils._load_hif4_swiglu_op.cache_clear()
    yield
    quant_utils._load_hif4_dynamic_quant_op.cache_clear()
    quant_utils._load_hif4_swiglu_op.cache_clear()


def test_hif4_parser_mappings():
    # These dtypes are provided by the CANN 9.3.0 torch_npu stack; older
    # builds and CPU-only CI do not expose them, so stub them for this test.
    with (
        patch.object(torch_npu, "hifloat4_x2", torch.uint8, create=True),
        patch.object(torch_npu, "hifloat4_scale", torch.float32, create=True),
    ):
        settings = QuantTypeMapping.get_quant_settings()
        x2_dtype = get_hif4_x2_dtype()
        scale_dtype = get_hif4_scale_dtype()
        expected_w4a4 = {
            "act_quant_type": x2_dtype,
            "weight_quant_type": x2_dtype,
            "scale_dtype": scale_dtype,
            "per_token_scale_dtype": scale_dtype,
        }
        for quant_type in ("W4A4_HIF4", "W4A4_HIFP4"):
            assert settings[quant_type] == expected_w4a4
        assert settings["W4A8_HIFP4_MXFP8"] == {
            "act_quant_type": torch.float8_e4m3fn,
            "weight_quant_type": x2_dtype,
            "scale_dtype": scale_dtype,
            "per_token_scale_dtype": torch_npu.float8_e8m0fnu,
        }


def test_hif4_parser_mapping_is_lazy():
    settings = QuantTypeMapping.get_quant_settings()
    with (
        patch.object(quant_parser, "get_hif4_x2_dtype", return_value=torch.uint8) as x2,
        patch.object(quant_parser, "get_hif4_scale_dtype", return_value=torch.float32) as scale,
    ):
        assert settings["W8A8_MXFP8"]["act_quant_type"] == torch.float8_e4m3fn
        x2.assert_not_called()
        scale.assert_not_called()
        assert settings["W4A4_HIFP4"]["act_quant_type"] == torch.uint8
        x2.assert_called_once_with()
        scale.assert_called_once_with()


def test_hif4_parser_mapping_membership_is_lazy():
    settings = QuantTypeMapping.get_quant_settings()
    with (
        patch.object(quant_parser, "get_hif4_x2_dtype", side_effect=AssertionError("resolved x2")) as x2,
        patch.object(quant_parser, "get_hif4_scale_dtype", side_effect=AssertionError("resolved scale")) as scale,
    ):
        assert "W8A8_MXFP8" in settings
        assert "W4A4_HIF4" in settings
        assert "W4A4_HIFP4" in settings
        assert "W4A8_HIFP4_MXFP8" in settings
        assert "W4A4_MXFP4" in settings
        assert "NOT_A_QUANT_TYPE" not in settings
    x2.assert_not_called()
    scale.assert_not_called()


def test_hif4_dtype_getters_resolve_on_call_without_fallback():
    with (
        patch.object(torch_npu, "hifloat4_x2", torch.uint8, create=True),
        patch.object(torch_npu, "hifloat4_scale", torch.float32, create=True),
    ):
        assert get_hif4_x2_dtype() == torch.uint8
        assert get_hif4_scale_dtype() == torch.float32
    with patch.object(quant_utils, "torch_npu", SimpleNamespace()):
        with pytest.raises(AttributeError):
            get_hif4_x2_dtype()
        with pytest.raises(AttributeError):
            get_hif4_scale_dtype()


def test_hif4_moe_quant_params():
    params = MoEQuantParams(quant_type=QuantType.W4A4HIF4)
    assert params.is_quant
    assert not params.is_mxfp
    assert params.is_hif4
    assert params.has_mxfp_leaf_params
    assert not params.dispatch_with_quant


def test_hif4_moe_quant_params_report_hif4_dtypes():
    params = MoEQuantParams(quant_type=QuantType.W4A4HIF4)
    with (
        patch.object(torch_npu, "hifloat4_x2", torch.uint8, create=True),
        patch.object(torch_npu, "hifloat4_scale", torch.float32, create=True),
    ):
        assert params.get_dst_type is torch.uint8
        assert params.get_scale_type is torch.float32


def test_w4a8_hif4_type_is_registered_but_has_no_moe_params():
    # W4A8_HIF4_MXFP8 is a linear scheme; without a MoE method/metadata its
    # MoEQuantParams entry must not claim MXFP MoE leaves.
    params = MoEQuantParams(quant_type=QuantType.W4A8HIF4MXFP8)
    assert params.is_quant
    assert not params.is_mxfp
    assert not params.is_hif4
    assert not params.has_mxfp_leaf_params
    assert not params.dispatch_with_quant


def test_build_hif4_quant_params_keeps_mxfp_leaf():
    quant_type = QuantType.W4A4HIF4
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
    assert not params.is_mxfp
    assert params.is_hif4
    assert params.has_mxfp_leaf_params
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


def test_hif4_swiglu_quant_uses_delivered_op():
    delivered = MagicMock(return_value=("packed", "scale"))
    package = MagicMock()
    package.swiglu_hi_f4_quant = delivered
    input_tensor = torch.zeros(4, 8, dtype=torch.bfloat16)

    with (
        patch.object(quant_utils, "import_module"),
        patch.object(quant_utils.torch.ops, "cann_ops_nn", package, create=True),
    ):
        result = hif4_swiglu_quant(input_tensor, clamp_limit=1.0e9)

    assert result == ("packed", "scale")
    delivered.assert_called_once_with(
        input_tensor,
        activate_dim=-1,
        activate_left=True,
        swiglu_mode=0,
        clamp_limit=1.0e9,
        glu_alpha=1.702,
        glu_bias=1.0,
        axis=-1,
    )


def test_hif4_swiglu_quant_requires_delivered_package():
    with (
        patch.object(quant_utils, "import_module", side_effect=ImportError("no cann_ops_nn")),
        pytest.raises(RuntimeError, match="swiglu_hi_f4_quant"),
    ):
        hif4_swiglu_quant(torch.zeros(4, 8), clamp_limit=1.0e9)


def test_hif4_swiglu_quant_requires_registered_op():
    package = SimpleNamespace(dynamic_hi_f4_quant=MagicMock())
    with (
        patch.object(quant_utils, "import_module"),
        patch.object(quant_utils.torch.ops, "cann_ops_nn", package, create=True),
        pytest.raises(RuntimeError, match="swiglu_hi_f4_quant"),
    ):
        hif4_swiglu_quant(torch.zeros(4, 8), clamp_limit=1.0e9)
