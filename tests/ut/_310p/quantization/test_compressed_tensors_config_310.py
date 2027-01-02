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
# This file is a part of the vllm-ascend project.
#

from unittest.mock import MagicMock, patch

from compressed_tensors.quantization import QuantizationType
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

from tests.ut.base import TestBase
from tests.ut.quantization.conftest_quantization import COMPRESSED_TENSORS_W8A8_CONFIG
from vllm_ascend._310p.fused_moe.fused_moe import AscendUnquantizedFusedMoEMethod310
from vllm_ascend._310p.ops.vocab_parallel_embedding import AscendUnquantizedEmbeddingMethod310
from vllm_ascend._310p.quantization.compressed_tensors_config import AscendCompressedTensorsConfig310
from vllm_ascend._310p.quantization.methods.w8a8_dynamic import AscendW8A8DynamicLinearMethod310
from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod
from vllm_ascend.utils import COMPRESSED_TENSORS_METHOD


class TestAscendCompressedTensorsConfig310(TestBase):
    def setUp(self):
        self.config = AscendCompressedTensorsConfig310(
            target_scheme_map={"Linear": {}},
            ignore=["lm_head"],
            quant_format="",
            config={},
        )

    def _make_weight_quant(self, num_bits=8, strategy="channel", dynamic=False, symmetric=True):
        mock = MagicMock()
        mock.num_bits = num_bits
        mock.strategy = strategy
        mock.dynamic = dynamic
        mock.symmetric = symmetric
        mock.group_size = None
        mock.type = QuantizationType.INT
        return mock

    def _make_input_quant(self, num_bits=8, strategy="tensor", dynamic=False, symmetric=True):
        mock = MagicMock()
        mock.num_bits = num_bits
        mock.strategy = strategy
        mock.dynamic = dynamic
        mock.symmetric = symmetric
        return mock

    def test_get_name(self):
        self.assertEqual(self.config.get_name(), COMPRESSED_TENSORS_METHOD)

    def test_from_config_parses_target_scheme_map(self):
        parsed = AscendCompressedTensorsConfig310.from_config(COMPRESSED_TENSORS_W8A8_CONFIG)
        self.assertIsInstance(parsed, AscendCompressedTensorsConfig310)
        self.assertIn("Linear", parsed.target_scheme_map)
        self.assertEqual(parsed.ignore, ["lm_head"])

    def test_create_scheme_static_raises_not_implemented(self):
        # Static W8A8 schemes on 310P expect ModelSlim-specific checkpoint
        # parameters (deq_scale, quant_bias, input_offset) and must not
        # silently accept compressed-tensors checkpoints.
        weight = self._make_weight_quant(num_bits=8, strategy="channel", dynamic=False)
        input_q = self._make_input_quant(num_bits=8, strategy="tensor", dynamic=False)
        with self.assertRaises(NotImplementedError):
            self.config._create_scheme_for_layer_type(weight, input_q, "int-quantized", "linear")

    def test_create_scheme_dynamic_resolves_to_310p_registry(self):
        weight = self._make_weight_quant(num_bits=8, strategy="channel")
        input_q = self._make_input_quant(num_bits=8, strategy="token", dynamic=True)
        scheme = self.config._create_scheme_for_layer_type(weight, input_q, "int-quantized", "linear")
        self.assertIsInstance(scheme, AscendW8A8DynamicLinearMethod310)

    def test_create_scheme_unsupported_quant_type_raises(self):
        # W4A16 is not registered in the 310P-local registry; the lookup acts
        # as the 310P capability gate and must reject the combination.
        weight = MagicMock()
        weight.num_bits = 4
        weight.strategy = "group"
        weight.dynamic = False
        weight.type = QuantizationType.INT
        with self.assertRaises(NotImplementedError):
            self.config._create_scheme_for_layer_type(weight, None, None, "linear")

    def test_get_quant_method_for_embedding(self):
        embedding = MagicMock(spec=VocabParallelEmbedding)

        method = self.config.get_quant_method(embedding, "model.embed_tokens")
        self.assertIsInstance(method, AscendUnquantizedEmbeddingMethod310)

        with (
            patch.object(self.config, "get_scheme_dict", return_value={"weights": MagicMock()}),
            self.assertRaises(NotImplementedError),
        ):
            self.config.get_quant_method(embedding, "model.embed_tokens")

    def test_get_linear_unquantized_method_310(self):
        layer = MagicMock(spec=LinearBase)
        result = self.config.get_quant_method(layer, "lm_head")
        self.assertIsInstance(result, AscendUnquantizedLinearMethod)

    @patch("vllm_ascend._310p.fused_moe.fused_moe.AscendUnquantizedFusedMoEMethod310.__init__")
    def test_get_routed_experts_unquantized_method_310(self, mock_moe_init):
        mock_moe_init.return_value = None
        layer = MagicMock(spec=RoutedExperts)
        layer.moe_config = MagicMock()
        with patch.object(self.config, "_get_moe_scheme", return_value=None):
            result = self.config.get_quant_method(layer, "model.layers.0.mlp.experts")
        self.assertIsInstance(result, AscendUnquantizedFusedMoEMethod310)
        mock_moe_init.assert_called_once_with(layer.moe_config)
