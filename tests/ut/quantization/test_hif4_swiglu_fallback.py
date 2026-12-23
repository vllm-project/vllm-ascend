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

"""Unit tests for the delivered-package routing of the HiFloat4 SwiGLU op.

CANN 9.3.0 changed ``aclnnSwigluHiF4QuantGetWorkspaceSize`` (an extra
``int64_t scaleAlg`` argument) while the ``torch_npu`` wrapper in the same image
is still compiled against the pre-9.3.0 prototype, so calling
``torch_npu.npu_swiglu_hi_f4_quant`` there misaligns the arguments and segfaults
inside ``NnopbaseAddOutput``. The fix routes through the delivered
``cann_ops_nn.swiglu_hi_f4_quant`` op, which tracks the installed CANN header,
and keeps ``torch_npu`` as the fallback for packages that do not ship the op
(CANN 9.2.0).
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.quantization import utils as quant_utils
from vllm_ascend.quantization.utils import _load_hif4_swiglu_op


@pytest.fixture(autouse=True)
def _clear_swiglu_cache():
    # ``_load_hif4_swiglu_op`` is lru_cache'd, so every case must start clean.
    _load_hif4_swiglu_op.cache_clear()
    yield
    _load_hif4_swiglu_op.cache_clear()


def _delivered_package_with(op_name, op):
    """Build a fake ``torch.ops.cann_ops_nn`` namespace carrying ``op``."""
    package = MagicMock()
    setattr(package, op_name, op)
    return patch.object(quant_utils.torch.ops, "cann_ops_nn", package, create=True)


def test_delivered_swiglu_op_is_preferred_over_torch_npu():
    delivered = MagicMock(return_value=("packed", "scale"))
    expected_kwargs = {
        "activate_dim": -1,
        "activate_left": True,
        "swiglu_mode": 0,
        "clamp_limit": 1.0e9,
        "glu_alpha": 1.702,
        "glu_bias": 1.0,
        "axis": -1,
    }
    input_tensor = torch.zeros(4, 8, dtype=torch.bfloat16)

    with (
        patch.object(quant_utils, "import_module"),
        _delivered_package_with("swiglu_hi_f4_quant", delivered),
        patch.object(quant_utils.torch_npu, "npu_swiglu_hi_f4_quant", create=True) as torch_npu_op,
    ):
        result = quant_utils.hif4_swiglu_quant(input_tensor, clamp_limit=1.0e9)

    assert result == ("packed", "scale")
    delivered.assert_called_once_with(input_tensor, **expected_kwargs)
    torch_npu_op.assert_not_called()


def test_missing_delivered_op_falls_back_to_torch_npu():
    expected_kwargs = {
        "activate_dim": -1,
        "activate_left": True,
        "swiglu_mode": 0,
        "clamp_limit": 65504.0,
        "glu_alpha": 1.702,
        "glu_bias": 1.0,
        "axis": -1,
    }
    input_tensor = torch.zeros(4, 8, dtype=torch.bfloat16)
    # A package that exists but predates the fused op (CANN 9.2.0).
    legacy_package = MagicMock(spec=["dynamic_hi_f4_quant", "swiglu_group_quant"])

    with (
        patch.object(quant_utils, "import_module"),
        patch.object(quant_utils.torch.ops, "cann_ops_nn", legacy_package, create=True),
        patch.object(
            quant_utils.torch_npu, "npu_swiglu_hi_f4_quant", return_value=("packed", "scale"), create=True
        ) as torch_npu_op,
    ):
        result = quant_utils.hif4_swiglu_quant(input_tensor, clamp_limit=65504.0)

    assert result == ("packed", "scale")
    torch_npu_op.assert_called_once_with(input_tensor, **expected_kwargs)
    assert _load_hif4_swiglu_op() is None


def test_absent_package_falls_back_to_torch_npu():
    input_tensor = torch.zeros(4, 8, dtype=torch.bfloat16)
    with (
        patch.object(quant_utils, "import_module", side_effect=ImportError("no cann_ops_nn")),
        patch.object(
            quant_utils.torch_npu, "npu_swiglu_hi_f4_quant", return_value=("packed", "scale"), create=True
        ) as torch_npu_op,
    ):
        assert _load_hif4_swiglu_op() is None
        result = quant_utils.hif4_swiglu_quant(input_tensor, clamp_limit=1.0e9)

    assert result == ("packed", "scale")
    torch_npu_op.assert_called_once()


def test_package_without_a_registered_namespace_falls_back_to_torch_npu():
    """An importable package that registered no ``torch.ops`` namespace must not raise.

    ``import_module`` succeeding is not proof that ``torch.ops.cann_ops_nn`` exists; the
    namespace lookup itself raises ``AttributeError`` in that configuration, and the
    loader's contract is to fall back rather than to fail at the first token.
    """
    input_tensor = torch.zeros(4, 8, dtype=torch.bfloat16)
    with (
        patch.object(quant_utils, "import_module"),
        patch.object(quant_utils.torch, "ops", SimpleNamespace()),
        patch.object(
            quant_utils.torch_npu, "npu_swiglu_hi_f4_quant", return_value=("packed", "scale"), create=True
        ) as torch_npu_op,
    ):
        assert _load_hif4_swiglu_op() is None
        result = quant_utils.hif4_swiglu_quant(input_tensor, clamp_limit=65504.0)

    assert result == ("packed", "scale")
    torch_npu_op.assert_called_once()
