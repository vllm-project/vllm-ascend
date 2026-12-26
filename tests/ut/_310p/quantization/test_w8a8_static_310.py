#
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

from unittest.mock import MagicMock, patch

import torch

from tests.ut.base import TestBase
from vllm_ascend._310p.quantization.methods.w8a8_static import AscendW8A8LinearMethod310
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile


class TestAscendW8A8LinearMethod310(TestBase):
    def setUp(self):
        self.method = AscendW8A8LinearMethod310()

    def test_load_fp32_deq_scale(self):
        loader = MagicMock()
        param = torch.empty(2, dtype=torch.int64)
        scales = torch.tensor([3.5762787e-7, 0.014404297], dtype=torch.float32)
        self.method.wrap_deq_scale_loader(loader)(param, scales, "q")
        loaded = loader.call_args.args[1]
        self.assertEqual(loaded.dtype, torch.int64)
        self.assertTrue(torch.equal(loaded.to(torch.int32).view(torch.float32), scales))
        self.assertTrue(torch.all(loaded >> 32 == 0))
        loader.assert_called_once_with(param, loaded, "q")

    def test_load_packed_deq_scale(self):
        loader = MagicMock()
        packed = torch.tensor([0x1234567812345678], dtype=torch.int64)
        self.method.wrap_deq_scale_loader(loader)(None, packed, shard_id=1)
        loader.assert_called_once_with(None, packed, shard_id=1)
        self.assertIs(loader.call_args.args[1], packed)

    def test_get_weight_310(self):
        weight = self.method.get_weight(10, 20)
        self.assertEqual(weight["weight"].dtype, torch.int8)
        self.assertEqual(weight["weight"].shape, (20, 10))

    def test_get_pertensor_param_310(self):
        params = self.method.get_pertensor_param(torch.float16)
        self.assertEqual(params["input_scale"].dtype, torch.float16)
        self.assertEqual(params["input_offset"].dtype, torch.int8)
        self.assertEqual(params["input_scale"].shape, (1,))
        self.assertEqual(params["input_offset"].shape, (1,))

    def test_get_perchannel_param_310(self):
        params = self.method.get_perchannel_param(10, torch.float16)

        self.assertEqual(params["quant_bias"].dtype, torch.int32)
        self.assertEqual(params["deq_scale"].dtype, torch.int64)
        self.assertEqual(params["weight_scale"].dtype, torch.float16)
        self.assertEqual(params["weight_offset"].dtype, torch.float16)

        self.assertEqual(params["quant_bias"].shape, (10,))
        self.assertEqual(params["deq_scale"].shape, (10,))
        self.assertEqual(params["weight_scale"].shape, (10, 1))
        self.assertEqual(params["weight_offset"].shape, (10, 1))

    @patch("torch.ops.vllm.quantize")
    @patch("torch_npu.npu_quant_matmul")
    def test_apply_with_x_not_int8_310(self, mock_npu_quant_matmul, mock_quantize):
        layer = MagicMock()
        layer.aclnn_input_scale = torch.randn(256)
        layer.aclnn_input_scale_reciprocal = 1.0 / layer.aclnn_input_scale
        layer.aclnn_input_offset = torch.randint(-128, 127, (256,), dtype=torch.int8)
        layer.weight = torch.randn(128, 256)
        layer.deq_scale = torch.randn(128)
        layer.quant_bias = torch.randint(-128, 127, (256,))
        layer.params_dtype = torch.float16

        x = torch.randn(32, 128)
        expect_x_output = torch.randint(-128, 127, x.shape, dtype=torch.int8)
        mock_quantize.return_value = expect_x_output

        expected_y_output = torch.randn(32, 256)
        mock_npu_quant_matmul.return_value = expected_y_output

        output = self.method.apply(layer, x, tp_rank=0)

        mock_quantize.assert_called_with(
            x,
            layer.aclnn_input_scale,
            layer.aclnn_input_scale_reciprocal,
            layer.aclnn_input_offset,
        )
        mock_npu_quant_matmul.assert_called_once()
        (args, kwargs) = mock_npu_quant_matmul.call_args

        # positional args
        self.assertTrue(torch.equal(args[0], expect_x_output))
        self.assertTrue(torch.equal(args[1], layer.weight.data))
        self.assertTrue(torch.equal(args[2], layer.deq_scale))

        # kwargs
        self.assertTrue(torch.equal(kwargs["bias"], layer.quant_bias))
        self.assertEqual(kwargs["output_dtype"], layer.params_dtype)

        self.assertTrue(torch.equal(output, expected_y_output))

    @patch("torch.ops.vllm.quantize")
    @patch("torch_npu.npu_quant_matmul")
    def test_apply_with_x_is_int8_310(self, mock_npu_quant_matmul, mock_quantize):
        layer = MagicMock()
        layer.aclnn_input_scale = torch.randn(256)
        layer.aclnn_input_offset = torch.randint(-128, 127, (256,), dtype=torch.int8)
        layer.weight = torch.randn(128, 256)
        layer.deq_scale = torch.randn(128)
        layer.quant_bias = torch.randint(-128, 127, (256,))
        layer.params_dtype = torch.float16

        x = torch.randint(-128, 127, (32, 128), dtype=torch.int8)

        expected_y_output = torch.randn(32, 256)
        mock_npu_quant_matmul.return_value = expected_y_output

        output = self.method.apply(layer, x, tp_rank=0)

        mock_quantize.assert_not_called()
        mock_npu_quant_matmul.assert_called_once()
        (args, kwargs) = mock_npu_quant_matmul.call_args

        self.assertTrue(torch.equal(args[0], x))
        self.assertTrue(torch.equal(args[1], layer.weight.data))
        self.assertTrue(torch.equal(args[2], layer.deq_scale))

        self.assertTrue(torch.equal(kwargs["bias"], layer.quant_bias))
        self.assertEqual(kwargs["output_dtype"], layer.params_dtype)

        self.assertTrue(torch.equal(output, expected_y_output))

    @patch("vllm_ascend.utils.get_current_hardware_profile", return_value=get_hardware_profile(AscendDeviceType._310P))
    @patch("torch_npu.npu_format_cast")
    def test_process_weights_after_loading_calls_nz_format_cast_310p(self, mock_npu_format_cast, _mock_profile):
        mock_npu_format_cast.side_effect = lambda x, fmt: x

        layer = MagicMock()

        # Attributes used by process_weights_after_loading()
        layer.weight = MagicMock()
        layer.input_scale = MagicMock()
        layer.input_offset = MagicMock()
        layer.weight_scale = MagicMock()
        layer.weight_offset = MagicMock()
        layer.w2_weight_offset = MagicMock()

        layer.weight.data = torch.randint(-127, 128, (128, 256), dtype=torch.int8)
        layer.input_scale.data = torch.tensor([0.1], dtype=torch.float16)
        layer.input_offset.data = torch.tensor([0], dtype=torch.int8)

        layer.weight_scale.data = torch.randn(128, 1, dtype=torch.bfloat16)
        layer.weight_offset.data = torch.randn(128, 1, dtype=torch.bfloat16)
        # w2_weight_offset is reshaped to (N, -1); any (N, 1) is fine
        layer.w2_weight_offset.data = torch.randn(128, 1, dtype=torch.bfloat16)

        self.method.process_weights_after_loading(layer)

        mock_npu_format_cast.assert_called_once()

    @patch("vllm_ascend._310p.quantization.methods.w8a8_static.maybe_trans_nz", side_effect=lambda x: x)
    def test_process_weights_preserves_derived_storage_on_reload(self, _mock_trans_nz):
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(torch.ones(3, 4, dtype=torch.int8), requires_grad=False)
        layer.input_scale = torch.nn.Parameter(torch.tensor([0.25], dtype=torch.float16), requires_grad=False)
        layer.input_offset = torch.nn.Parameter(torch.tensor([2], dtype=torch.int8), requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(torch.ones(3, 1, dtype=torch.float16), requires_grad=False)
        layer.weight_offset = torch.nn.Parameter(torch.zeros(3, 1, dtype=torch.float16), requires_grad=False)

        self.method.process_weights_after_loading(layer)

        self.assertIsInstance(layer.aclnn_input_scale, torch.nn.Parameter)
        self.assertIsInstance(layer.aclnn_input_scale_reciprocal, torch.nn.Parameter)
        self.assertNotIsInstance(layer.aclnn_input_offset, torch.nn.Parameter)
        self.assertNotIn("aclnn_input_offset", dict(layer.named_parameters()))
        orig_scale = layer.aclnn_input_scale
        orig_recip = layer.aclnn_input_scale_reciprocal
        orig_scale_ptr = orig_scale.data_ptr()
        orig_recip_ptr = orig_recip.data_ptr()
        orig_offset_ptr = layer.aclnn_input_offset.data_ptr()

        layer.weight.data = torch.ones(3, 4, dtype=torch.int8)
        layer.input_scale.data.fill_(0.5)
        layer.input_offset.data.fill_(5)
        layer.weight_scale.data = torch.ones(3, 1, dtype=torch.float16)
        layer.weight_offset.data = torch.zeros(3, 1, dtype=torch.float16)
        self.method.process_weights_after_loading(layer)

        self.assertIs(layer.aclnn_input_scale, orig_scale)
        self.assertIs(layer.aclnn_input_scale_reciprocal, orig_recip)
        self.assertEqual(layer.aclnn_input_scale.data_ptr(), orig_scale_ptr)
        self.assertEqual(layer.aclnn_input_scale_reciprocal.data_ptr(), orig_recip_ptr)
        self.assertEqual(layer.aclnn_input_offset.data_ptr(), orig_offset_ptr)
        torch.testing.assert_close(layer.aclnn_input_scale.data, torch.full((4,), 0.5, dtype=torch.float16))
        torch.testing.assert_close(layer.aclnn_input_scale_reciprocal.data, torch.full((4,), 2.0, dtype=torch.float16))
        torch.testing.assert_close(layer.aclnn_input_offset, torch.full((4,), 5.0, dtype=torch.float16))
