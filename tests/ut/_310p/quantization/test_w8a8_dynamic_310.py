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
    @patch("torch_npu.npu_quant_matmul")
    def test_reuse_qsa_activation(self, matmul, quant):
        from vllm_ascend._310p.models.qwen4_exp.qsa_sparse import _input_rows
        from vllm_ascend.models.qwen4_exp.qsa_projection_quant import (
            can_share_qsa_quant_input,
            prepare_qsa_dynamic_quant,
        )
        from vllm_ascend.ops.linear import AscendQKVParallelLinear

        x = torch.randn(5, 128, dtype=torch.float16)
        values = torch.randint(-127, 128, x.shape, dtype=torch.int8)
        scales = torch.arange(1, 6, dtype=torch.float32)
        quant.return_value = values, scales
        main, side = object.__new__(AscendQKVParallelLinear), MagicMock()
        torch.nn.Module.__init__(main)
        main.weight, main.weight_scale = side.weight, side.weight_scale
        main.quant_method = MagicMock(quant_method=self.method)
        self.assertIsNone(self.method.prepare_input_for_overlap(side, x))
        self.assertIsNone(self.method.prepare_input_for_overlap(main, x[0]))
        self.assertTrue(can_share_qsa_quant_input(x, torch.float16))
        self.assertFalse(can_share_qsa_quant_input(x.t(), torch.float16))
        self.assertFalse(can_share_qsa_quant_input(x[:0], torch.float16))
        self.assertFalse(can_share_qsa_quant_input(x, torch.bfloat16))
        prepared = prepare_qsa_dynamic_quant(main, x)
        self.method.apply(main, prepared)
        self.method.apply(side, _input_rows(prepared, slice(2, 4)))
        quant.assert_called_once_with(x)
        self.assertEqual(matmul.call_count, 2)
        args, kwargs = matmul.call_args
        self.assertTrue(torch.equal(args[0], values[2:4]))
        self.assertTrue(torch.equal(kwargs["pertoken_scale"], scales[2:4]))
        self.assertEqual(kwargs["output_dtype"], x.dtype)

    @patch("torch_npu.npu_dynamic_quant", create=True)
    @patch("torch_npu.npu_quant_matmul")
    def test_apply_310(self, mock_npu_quant_matmul, mock_npu_dynamic_quantize):
        layer = MagicMock()
        layer.weight = torch.randint(-127, 128, (256, 128), dtype=torch.int8)
        layer.weight_scale = torch.randn(256, dtype=torch.float32)
        layer.params_dtype = torch.float16

        x = torch.randn(32, 128, dtype=torch.float16)
        expect_x_output = torch.randint(-128, 127, x.shape, dtype=torch.int8)
        expect_pertoken_scale_output = torch.randn(x.shape[0], dtype=torch.float32)
        mock_npu_dynamic_quantize.return_value = expect_x_output, expect_pertoken_scale_output

        expected_y_output = torch.randn(32, 256)
        mock_npu_quant_matmul.return_value = expected_y_output

        output = self.method.apply(layer, x, tp_rank=0)

        mock_npu_dynamic_quantize.assert_called_with(x.contiguous())
        mock_npu_quant_matmul.assert_called_once()
        (args, kwargs) = mock_npu_quant_matmul.call_args

        self.assertTrue(torch.equal(args[0], expect_x_output))
        self.assertTrue(torch.equal(args[1], layer.weight.data))
        self.assertTrue(torch.equal(args[2], layer.weight_scale))

        self.assertTrue(torch.equal(kwargs["pertoken_scale"], expect_pertoken_scale_output))
        self.assertTrue(kwargs["bias"] is None)
        self.assertEqual(kwargs["output_dtype"], x.dtype)

        self.assertTrue(torch.equal(output, expected_y_output))

    @patch("vllm_ascend._310p.quantization.methods.w8a8_dynamic.maybe_trans_nz", side_effect=lambda x: x)
    def test_process_weights_after_loading_uses_nz_kn_layout_310p(self, mock_trans_nz):
        from types import SimpleNamespace

        layer = SimpleNamespace(
            weight=SimpleNamespace(data=torch.randint(-127, 128, (128, 256), dtype=torch.int8)),
            weight_scale=SimpleNamespace(data=torch.randn(128, 1, dtype=torch.bfloat16)),
            weight_offset=SimpleNamespace(data=torch.randn(128, 1, dtype=torch.bfloat16)),
        )

        self.method.process_weights_after_loading(layer)

        mock_trans_nz.assert_called_once()
        self.assertEqual(layer.weight_scale.data.ndim, 1)
        self.assertFalse(hasattr(layer, "weight_fp"))
        self.assertEqual(layer.weight.data.shape, (256, 128))
