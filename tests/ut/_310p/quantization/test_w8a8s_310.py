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
from vllm_ascend._310p.quantization.methods.w8a8s import AscendW8A8SLinearMethod310


class TestAscendW8A8SLinearMethod310(TestBase):
    def setUp(self):
        self.method = AscendW8A8SLinearMethod310()

    @patch("torch.ops.vllm.quantize")
    @patch("vllm_ascend._310p.quantization.methods.w8a8s.quant_batch_matmul")
    def test_apply_with_x_not_int8_310(self, mock_quant_batch_matmul, mock_quantize):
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
        mock_quant_batch_matmul.return_value = expected_y_output

        output = self.method.apply(layer, x, tp_rank=0)

        mock_quantize.assert_called_with(
            x, layer.aclnn_input_scale, layer.aclnn_input_scale_reciprocal, layer.aclnn_input_offset
        )
        mock_quant_batch_matmul.assert_called_once()
        (args, kwargs) = mock_quant_batch_matmul.call_args

        # positional args
        self.assertTrue(torch.equal(args[0], expect_x_output))
        self.assertTrue(torch.equal(args[1], layer.weight.data))
        self.assertTrue(torch.equal(args[2], layer.deq_scale))

        # kwargs
        self.assertTrue(torch.equal(kwargs["bias"], layer.quant_bias))
        self.assertFalse(kwargs["transpose_x2"])
        self.assertEqual(kwargs["output_dtype"], layer.params_dtype)

        self.assertTrue(torch.equal(output, expected_y_output))

    @patch("torch.ops.vllm.quantize")
    @patch("vllm_ascend._310p.quantization.methods.w8a8s.quant_batch_matmul")
    def test_apply_with_x_is_int8_310(self, mock_quant_batch_matmul, mock_quantize):
        layer = MagicMock()
        layer.aclnn_input_scale = torch.randn(256)
        layer.aclnn_input_offset = torch.randint(-128, 127, (256,), dtype=torch.int8)
        layer.weight = torch.randn(128, 256)
        layer.deq_scale = torch.randn(128)
        layer.quant_bias = torch.randint(-128, 127, (256,))
        layer.params_dtype = torch.float16

        x = torch.randint(-128, 127, (32, 128), dtype=torch.int8)

        expected_y_output = torch.randn(32, 256)
        mock_quant_batch_matmul.return_value = expected_y_output

        output = self.method.apply(layer, x, tp_rank=0)

        mock_quantize.assert_not_called()
        mock_quant_batch_matmul.assert_called_once()
        (args, kwargs) = mock_quant_batch_matmul.call_args

        self.assertTrue(torch.equal(args[0], x))
        self.assertTrue(torch.equal(args[1], layer.weight.data))
        self.assertTrue(torch.equal(args[2], layer.deq_scale))

        self.assertTrue(torch.equal(kwargs["bias"], layer.quant_bias))
        self.assertFalse(kwargs["transpose_x2"])
        self.assertEqual(kwargs["output_dtype"], layer.params_dtype)

        self.assertTrue(torch.equal(output, expected_y_output))
