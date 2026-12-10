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

from unittest.mock import MagicMock, Mock, patch

import torch

from tests.ut.base import TestBase
from vllm_ascend._310p.quantization.methods.w8a8_dynamic import (
    AscendW8A8DynamicFusedMoEMethod310,
    AscendW8A8DynamicLinearMethod310,
)


class TestAscendW8A8FusedMoEMethod310(TestBase):
    num_experts = 8
    hidden_size = 128
    intermediate_size = 128

    @patch("vllm_ascend._310p.quantization.methods.w8a8_dynamic.get_ep_group")
    def setUp(self, mock_get_ep_group):
        with patch(
            "vllm_ascend._310p.quantization.methods.w8a8_dynamic.get_current_vllm_config"
        ) as mock_get_current_vllm_config:
            mock_vllm_config = Mock()
            mock_vllm_config.quant_config = Mock(quant_description={"group_size": 0})
            mock_vllm_config.scheduler_config = Mock(
                max_num_batched_tokens=2048, max_model_len=2048, enable_chunked_prefill=False
            )
            mock_get_current_vllm_config.return_value = mock_vllm_config
            mock_ep_group = Mock()
            mock_get_ep_group.return_value = mock_ep_group
            mock_ascend_config = Mock()

            mock_ascend_config.enable_chunked_prefill = False

            self.quant_method = AscendW8A8DynamicFusedMoEMethod310()

    def test_get_weight_310(self):
        param_dict = self.quant_method.get_weight(
            self.num_experts, self.intermediate_size, self.hidden_size, torch.float16
        )
        self.assertEqual(param_dict["w13_weight"].dtype, torch.int8)
        self.assertEqual(
            param_dict["w13_weight"].shape, (self.num_experts, 2 * self.intermediate_size, self.hidden_size)
        )
        self.assertEqual(param_dict["w2_weight"].dtype, torch.int8)
        self.assertEqual(param_dict["w2_weight"].shape, (self.num_experts, self.hidden_size, self.intermediate_size))

    def test_get_dynamic_quant_param_310(self):
        param_dict = self.quant_method.get_dynamic_quant_param(
            self.num_experts, self.intermediate_size, self.hidden_size, torch.float16
        )
        self.assertEqual(param_dict["w13_weight_scale"].dtype, torch.float32)
        self.assertEqual(param_dict["w13_weight_scale"].shape, (self.num_experts, 2 * self.intermediate_size, 1))
        self.assertEqual(param_dict["w2_weight_scale"].dtype, torch.float32)
        self.assertEqual(param_dict["w2_weight_scale"].shape, (self.num_experts, self.hidden_size, 1))


class TestAscendW8A8DynamicLinearMethod310(TestBase):
    def setUp(self):
        self.method = AscendW8A8DynamicLinearMethod310()

    def test_get_weight_310(self):
        weight = self.method.get_weight(10, 20)
        self.assertEqual(weight["weight"].dtype, torch.int8)
        self.assertEqual(weight["weight"].shape, (20, 10))

    def test_get_perchannel_param_310(self):
        params = self.method.get_perchannel_param(10, torch.float32)

        self.assertEqual(params["weight_scale"].dtype, torch.float32)
        self.assertEqual(params["weight_offset"].dtype, torch.float32)

        self.assertEqual(params["weight_scale"].shape, (10, 1))
        self.assertEqual(params["weight_offset"].shape, (10, 1))

    @patch("torch_npu.npu_dynamic_quant", create=True)
    @patch("vllm_ascend._310p.quantization.methods.w8a8_dynamic.quant_batch_matmul")
    def test_apply_310(self, mock_quant_batch_matmul, mock_npu_dynamic_quantize):
        layer = MagicMock()
        layer.weight = torch.randint(-127, 128, (128, 256), dtype=torch.int8)
        layer.weight_scale = torch.randn(256, dtype=torch.float32)
        layer.params_dtype = torch.float16

        x = torch.randn(32, 128, dtype=torch.float16)
        expect_x_output = torch.randint(-128, 127, x.shape, dtype=torch.int8)
        expect_pertoken_scale_output = torch.randn(x.shape[0], dtype=torch.float32)
        mock_npu_dynamic_quantize.return_value = expect_x_output, expect_pertoken_scale_output

        dequantized = torch.randn(32, 256, dtype=x.dtype)
        bias = torch.randn(256, dtype=torch.float32)
        mock_quant_batch_matmul.return_value = dequantized

        for token_shape in ((32,), (32, 1), (4, 8)):
            with self.subTest(token_shape=token_shape):
                output = self.method.apply(layer, x.reshape(*token_shape, 128), bias=bias, tp_rank=0)
                expected = (dequantized + bias.to(x.dtype)).reshape(*token_shape, 256)
                torch.testing.assert_close(output, expected)

        torch.testing.assert_close(mock_npu_dynamic_quantize.call_args.args[0], x)
        (args, kwargs) = mock_quant_batch_matmul.call_args

        self.assertTrue(torch.equal(args[0], expect_x_output))
        self.assertTrue(torch.equal(args[1], layer.weight.data))
        self.assertTrue(torch.equal(args[2], layer.weight_scale))

        self.assertTrue(torch.equal(kwargs["pertoken_scale"], expect_pertoken_scale_output))
        self.assertIsNone(kwargs.get("bias"))
        self.assertFalse(kwargs["transpose_x2"])
        self.assertEqual(kwargs["output_dtype"], x.dtype)

    @patch("vllm_ascend._310p.quantization.methods.w8a8_dynamic.maybe_trans_zn", side_effect=lambda x: x.T)
    def test_process_weights_after_loading_uses_zn_kn_layout_310p(self, mock_trans_zn):
        from types import SimpleNamespace

        layer = SimpleNamespace(
            weight=SimpleNamespace(data=torch.randint(-127, 128, (128, 256), dtype=torch.int8)),
            weight_scale=SimpleNamespace(data=torch.randn(128, 1, dtype=torch.bfloat16)),
            weight_offset=SimpleNamespace(data=torch.randn(128, 1, dtype=torch.bfloat16)),
        )

        self.method.process_weights_after_loading(layer)

        mock_trans_zn.assert_called_once()
        self.assertEqual(layer.weight_scale.data.ndim, 1)
        self.assertFalse(hasattr(layer, "weight_fp"))
        self.assertEqual(layer.weight.data.shape, (256, 128))
