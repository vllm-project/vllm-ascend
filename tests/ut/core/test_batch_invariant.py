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
# type: ignore
import os
from unittest.mock import MagicMock, patch

import pytest
import torch

# Now import the module under test
import vllm_ascend.batch_invariant as batch_invariant


class TestBatchInvariant:
    """Complete test suite for batch_invariant.py"""

    @patch("vllm_ascend.batch_invariant.supports_triton", new=lambda: False)
    @patch("vllm_ascend.batch_invariant.HAS_ASCENDC_BATCH_INVARIANT", True)
    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
    def test_reduce_sum_uses_batch_invariant_operator_for_npu_tensor(self, dtype):
        x = MagicMock(spec=torch.Tensor)
        x.device.type = "npu"
        x.dtype = dtype
        expected = MagicMock(spec=torch.Tensor)

        with patch.object(
            batch_invariant.torch.ops.batch_invariant_ops,
            "npu_reduce_sum_batch_invariant",
            return_value=expected,
            create=True,
        ) as mock_reduce:
            result = batch_invariant.reduce_sum(x, dim=-1, keepdim=True)

        mock_reduce.assert_called_once_with(x, -1, True)
        assert result is expected

    @patch("vllm_ascend.batch_invariant.supports_triton", new=lambda: False)
    @patch("vllm_ascend.batch_invariant.HAS_ASCENDC_BATCH_INVARIANT", True)
    def test_reduce_sum_uses_native_operator_for_cpu_tensor(self):
        x = MagicMock(spec=torch.Tensor)
        x.device.type = "cpu"
        expected = MagicMock(spec=torch.Tensor)

        with patch("vllm_ascend.batch_invariant.torch_sum", return_value=expected) as native_sum:
            result = batch_invariant.reduce_sum(x, dim=-1, keepdim=True)

        native_sum.assert_called_once_with(x, -1, True)
        assert result is expected

    @pytest.mark.parametrize(
        "dtype", [torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64, torch.float64]
    )
    @pytest.mark.parametrize("dim,keepdim", [(-1, False), (0, True), (None, False)])
    def test_reduce_sum_uses_native_operator_for_unsupported_npu_dtype(self, dtype, dim, keepdim):
        x = MagicMock(spec=torch.Tensor)
        x.device.type = "npu"
        x.dtype = dtype
        x.dim.return_value = 2
        expected = MagicMock(spec=torch.Tensor)

        with (
            patch("vllm_ascend.batch_invariant.torch_sum", return_value=expected) as native_sum,
            patch.object(
                batch_invariant.torch.ops.batch_invariant_ops,
                "npu_reduce_sum_batch_invariant",
                create=True,
            ) as custom_sum,
        ):
            result = batch_invariant.reduce_sum(x, dim=dim, keepdim=keepdim)

        native_sum.assert_called_once_with(x, dim, keepdim)
        custom_sum.assert_not_called()
        assert result is expected

    def test_override_envs_for_invariance(self):
        """Test Config and environment variable override"""
        mock_config = MagicMock()
        with (
            patch("vllm_ascend.ascend_config.get_ascend_config", return_value=mock_config),
            patch.dict(os.environ),
        ):
            batch_invariant.override_envs_for_invariance()

            assert mock_config.weight_nz_mode == 0
            assert os.environ["HCCL_DETERMINISTIC"] == "strict"
            assert os.environ["LCCL_DETERMINISTIC"] == "1"

    @patch("vllm_ascend.batch_invariant.torch_npu")
    @patch("vllm_ascend.batch_invariant.supports_triton", new=lambda: False)
    @patch("vllm_ascend.batch_invariant.HAS_ASCENDC_BATCH_INVARIANT", True)
    def test_enable_batch_invariant_mode_ascendc_path(self, mock_torch_npu):
        """Test enable_batch_invariant_mode with AscendC ops available"""
        # batch_invariant.torch is the real global torch module, so every
        # attribute the function mutates must be restored afterwards to avoid
        # leaking mocked registrations into later tests in the same worker.
        mock_library = MagicMock()
        mock_ops = MagicMock()
        with (
            patch.object(batch_invariant.torch.library, "Library", return_value=mock_library) as mock_library_cls,
            patch.object(batch_invariant.torch.ops, "batch_invariant_ops", mock_ops, create=True),
            patch.object(batch_invariant.torch, "sum"),
            patch.object(batch_invariant.torch.Tensor, "sum"),
        ):
            # Call function
            batch_invariant.enable_batch_invariant_mode()

            # Verify library created
            mock_library_cls.assert_called_once_with("aten", "IMPL")

            # Verify operator registrations
            assert mock_library.impl.call_count == 2
            mock_library.impl.assert_any_call("aten::mm", mock_ops.npu_mm_batch_invariant, "NPU")
            mock_library.impl.assert_any_call("aten::matmul", mock_ops.npu_matmul_batch_invariant, "NPU")

            # Verify torch_npu function patching
            expected_fia = mock_ops.npu_fused_infer_attention_score_batch_invariant
            assert mock_torch_npu.npu_fused_infer_attention_score == expected_fia
            assert batch_invariant.torch.sum is batch_invariant.reduce_sum
            assert batch_invariant.torch.Tensor.sum is batch_invariant.reduce_sum

    @patch("vllm_ascend.batch_invariant.torch")
    @patch("vllm_ascend.batch_invariant.torch_npu")
    @patch("vllm_ascend.batch_invariant.supports_triton", new=lambda: False)
    @patch("vllm_ascend.batch_invariant.HAS_ASCENDC_BATCH_INVARIANT", True)
    def test_enable_batch_invariant_mode_rebinds_fia_workspace_query(self, mock_torch_npu, mock_torch):
        """The FIA workspace query must follow the batch-invariant kernel"""
        max_workspace = MagicMock()
        with patch("vllm_ascend.batch_invariant._BI_FIA_MAX_WORKSPACE", max_workspace):
            batch_invariant.enable_batch_invariant_mode()

        assert mock_torch_npu._npu_fused_infer_attention_score_get_max_workspace is max_workspace
        assert mock_torch.sum is batch_invariant.reduce_sum
        assert mock_torch.Tensor.sum is batch_invariant.reduce_sum

    @patch("vllm_ascend.batch_invariant.torch")
    @patch("vllm_ascend.batch_invariant.torch_npu")
    @patch("vllm_ascend.batch_invariant.supports_triton", new=lambda: False)
    @patch("vllm_ascend.batch_invariant.HAS_ASCENDC_BATCH_INVARIANT", True)
    def test_enable_batch_invariant_mode_keeps_workspace_query_without_bi_symbol(self, mock_torch_npu, mock_torch):
        """Older batch_invariant_ops builds have no query; bind a stub that fails loudly"""
        with patch("vllm_ascend.batch_invariant._BI_FIA_MAX_WORKSPACE", None):
            batch_invariant.enable_batch_invariant_mode()

        bound = mock_torch_npu._npu_fused_infer_attention_score_get_max_workspace
        assert bound is batch_invariant._missing_bi_fia_workspace_query
        with pytest.raises(
            RuntimeError, match="_npu_fused_infer_attention_score_batch_invariant_get_max_workspace"
        ) as excinfo:
            bound()
        assert "cudagraph_mm_encoder" in str(excinfo.value)

    @patch("vllm_ascend.batch_invariant.supports_triton", new=lambda: True)
    @patch("vllm_ascend.batch_invariant.HAS_ASCENDC_BATCH_INVARIANT", False)
    @patch("vllm_ascend.batch_invariant.torch_npu")
    def test_enable_batch_invariant_mode_triton_path(self, mock_torch_npu):
        """Test enable_batch_invariant_mode with only Triton available"""
        mock_library = MagicMock()
        kernels = {
            name: MagicMock()
            for name in (
                "addmm_batch_invariant",
                "bmm_batch_invariant",
                "mm_batch_invariant",
                "matmul_batch_invariant",
                "linear_batch_invariant",
                "softmax_batch_invariant",
            )
        }
        with (
            patch.object(batch_invariant.torch.library, "Library", return_value=mock_library),
            patch.object(batch_invariant, "addmm_batch_invariant", kernels["addmm_batch_invariant"], create=True),
            patch.object(batch_invariant, "bmm_batch_invariant", kernels["bmm_batch_invariant"], create=True),
            patch.object(batch_invariant, "mm_batch_invariant", kernels["mm_batch_invariant"], create=True),
            patch.object(batch_invariant, "matmul_batch_invariant", kernels["matmul_batch_invariant"], create=True),
            patch.object(batch_invariant, "linear_batch_invariant", kernels["linear_batch_invariant"], create=True),
            patch.object(batch_invariant, "softmax_batch_invariant", kernels["softmax_batch_invariant"], create=True),
        ):
            # Call function
            batch_invariant.enable_batch_invariant_mode()

            # Verify operator registrations
            assert mock_torch_npu.npu_add_rms_norm is batch_invariant.add_rms_norm
            assert mock_library.impl.call_count == 7
            mock_library.impl.assert_any_call("aten::addmm", kernels["addmm_batch_invariant"], "NPU")
            mock_library.impl.assert_any_call("aten::bmm", kernels["bmm_batch_invariant"], "NPU")
            mock_library.impl.assert_any_call("aten::mm", kernels["mm_batch_invariant"], "NPU")
            mock_library.impl.assert_any_call("aten::matmul", kernels["matmul_batch_invariant"], "NPU")
            mock_library.impl.assert_any_call("aten::linear", kernels["linear_batch_invariant"], "NPU")
            mock_library.impl.assert_any_call("aten::softmax", kernels["softmax_batch_invariant"], "NPU")
            mock_library.impl.assert_any_call("aten::_softmax", kernels["softmax_batch_invariant"], "NPU")

    @patch("vllm_ascend.batch_invariant.supports_triton", new=lambda: False)
    @patch("vllm_ascend.batch_invariant.HAS_ASCENDC_BATCH_INVARIANT", False)
    def test_enable_batch_invariant_mode_no_backend(self):
        """Test enable_batch_invariant_mode with no backends available"""
        mock_library = MagicMock()
        with patch.object(batch_invariant.torch.library, "Library", return_value=mock_library):
            # Call function
            batch_invariant.enable_batch_invariant_mode()

            # Verify no operators registered
            mock_library.impl.assert_not_called()

    @pytest.mark.parametrize(
        "batch_invariant_enabled, has_backend, expected_logger_call",
        [(True, True, "info"), (True, False, "warning"), (False, True, None), (False, False, None)],
    )
    def test_init_batch_invariance(self, batch_invariant_enabled, has_backend, expected_logger_call):
        """Test init_batch_invariance under different conditions"""
        # Mock dependencies
        import vllm.envs as envs

        mock_override = MagicMock()
        mock_enable = MagicMock()
        with (
            patch.object(envs, "VLLM_BATCH_INVARIANT", batch_invariant_enabled),
            patch.object(batch_invariant, "supports_triton", return_value=has_backend),
            patch.object(batch_invariant, "HAS_ASCENDC_BATCH_INVARIANT", has_backend),
            patch.object(batch_invariant, "override_envs_for_invariance", mock_override),
            patch.object(batch_invariant, "enable_batch_invariant_mode", mock_enable),
        ):
            # Call function
            batch_invariant.init_batch_invariance()

            # Verify function calls based on conditions
            if batch_invariant_enabled and has_backend:
                mock_override.assert_called_once()
                mock_enable.assert_called_once()
            else:  # disabled, or enabled without any backend
                mock_override.assert_not_called()
                mock_enable.assert_not_called()

    @patch("vllm_ascend.batch_invariant.torch_npu")
    def test_add_rms_norm(self, mock_torch_npu):
        """Test add_rms_norm function"""
        # Mock dependencies

        # Create mock tensors
        x = MagicMock(spec=torch.Tensor)
        residual = MagicMock(spec=torch.Tensor)
        weight = MagicMock(spec=torch.Tensor)
        eps = 1e-6

        # Set up mock return value for addition
        x_plus_residual = MagicMock(spec=torch.Tensor)
        x.__add__.return_value = x_plus_residual

        # Set up expected outputs from npu_rms_norm
        expected_output = MagicMock(spec=torch.Tensor)
        expected_residual = MagicMock(spec=torch.Tensor)
        mock_torch_npu.npu_rms_norm.return_value = (expected_output, expected_residual)

        # Call the function
        result_x, result_placeholder, result_residual = batch_invariant.add_rms_norm(x, residual, weight, eps)

        # Verify the addition was called
        x.__add__.assert_called_once_with(residual)

        # Verify the npu_rms_norm was called with the correct parameters
        mock_torch_npu.npu_rms_norm.assert_called_once_with(x_plus_residual, weight, eps)

        # Verify the results
        assert result_x is expected_output
        assert result_placeholder is None

    @patch("vllm_ascend.batch_invariant.torch_npu")
    def test_add_rms_norm_consistency(self, mock_torch_npu):
        """Test that add_rms_norm produces the same output as torch_npu.npu_add_rms_norm"""
        # Create mock tensors
        x = MagicMock(spec=torch.Tensor)
        residual = MagicMock(spec=torch.Tensor)
        weight = MagicMock(spec=torch.Tensor)
        eps = 1e-6

        # Set up mock values
        x_plus_residual = MagicMock(spec=torch.Tensor)
        x.__add__.return_value = x_plus_residual

        # Define consistent mock results
        expected_output = MagicMock(spec=torch.Tensor)
        expected_residual = MagicMock(spec=torch.Tensor)

        # Set up mock_npu_rms_norm to return the same results as if it were npu_add_rms_norm
        mock_torch_npu.npu_rms_norm.return_value = (expected_output, expected_residual)
        mock_torch_npu.npu_add_rms_norm.return_value = (expected_output, None, expected_residual)

        # Call add_rms_norm
        add_rms_norm_result = batch_invariant.add_rms_norm(x, residual, weight, eps)

        # Call npu_add_rms_norm directly
        npu_add_rms_norm_result = mock_torch_npu.npu_add_rms_norm(x, residual, weight, eps)

        # Verify both functions return the same results
        assert add_rms_norm_result[0] == npu_add_rms_norm_result[0]

        # Verify the function composition is correct
        x.__add__.assert_called_once_with(residual)
        mock_torch_npu.npu_rms_norm.assert_called_once_with(x_plus_residual, weight, eps)
        mock_torch_npu.npu_add_rms_norm.assert_called_once_with(x, residual, weight, eps)


if __name__ == "__main__":
    pytest.main([__file__])
