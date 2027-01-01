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
from unittest.mock import MagicMock, patch

import pytest
import torch

import vllm_ascend.batch_invariant as batch_invariant


class TestBatchInvariantBf16:
    @pytest.mark.parametrize(
        ("dtype", "bias_shape", "alpha", "beta"),
        [(torch.float16, (4,), 1, 1), (torch.bfloat16, (2, 4), 1, 1), (torch.bfloat16, (4,), 2, 0)],
    )
    def test_native_bf16_bias_fallback_preserves_addmm_arguments(self, dtype, bias_shape, alpha, beta):
        bias = torch.zeros(bias_shape, dtype=dtype)
        lhs = torch.zeros((2, 3), dtype=dtype)
        rhs = torch.zeros((3, 4), dtype=dtype)
        with patch.object(batch_invariant, "addmm_batch_invariant", create=True) as triton_addmm:
            result = batch_invariant.addmm_with_native_bf16_bias(bias, lhs, rhs, alpha=alpha, beta=beta)
        triton_addmm.assert_called_once_with(bias, lhs, rhs, alpha=alpha, beta=beta)
        assert result is triton_addmm.return_value

    # Other suites can reimport the module after collection. Patch the instance we call.
    @patch.object(batch_invariant, "HAS_TRITON", True)
    @patch.object(batch_invariant, "HAS_ASCENDC_BATCH_INVARIANT", True)
    @patch.object(batch_invariant, "get_current_hardware_profile")
    @patch.object(batch_invariant, "torch_npu")
    @patch.object(batch_invariant, "torch")
    @pytest.mark.parametrize("supports_native_bias", [False, True])
    def test_registers_bf16_addmm_for_hardware_capability(
        self, mock_torch, mock_torch_npu, profile, supports_native_bias
    ):
        profile.return_value.supports.return_value = supports_native_bias
        # CPU-only imports do not bind the optional Triton operators.
        triton_addmm = MagicMock()
        with patch.multiple(
            batch_invariant,
            addmm_batch_invariant=triton_addmm,
            bmm_batch_invariant=MagicMock(),
            mean_batch_invariant=MagicMock(),
            softmax_batch_invariant=MagicMock(),
            _batch_invariant_LIB=None,
            create=True,
        ):
            batch_invariant.enable_batch_invariant_mode()
        expected_addmm = batch_invariant.addmm_with_native_bf16_bias if supports_native_bias else triton_addmm
        mock_torch.library.Library.return_value.impl.assert_any_call("aten::addmm", expected_addmm, "NPU")
        profile.return_value.supports.assert_called_once_with(
            batch_invariant.HardwareCapability.NATIVE_BATCH_INVARIANT_BF16_LINEAR
        )
