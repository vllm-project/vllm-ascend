#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
#
"""Online INT8 recipe selection and layerwise Linear loading."""

from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.config import set_current_vllm_config
from vllm.config.quantization import QuantizationConfigArgs, QuantSpec, resolve_quantization_config
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8DynamicTokenSym, kInt8StaticChannelSym
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.model_loader.reload.layerwise import finalize_layerwise_processing
from vllm.model_executor.model_loader.weight_utils import get_quant_config

from tests.ut.base import TestBase
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.linear import (
    AscendColumnParallelLinear,
    AscendMergedColumnParallelLinear,
    AscendQKVParallelLinear,
    AscendUnquantizedLinearMethod,
)
from vllm_ascend.quantization.configs import online_config
from vllm_ascend.quantization.configs.online_config import AscendOnlineQuantizationConfig as OnlineConfig
from vllm_ascend.quantization.methods.online.int8 import (
    AscendInt8PerChannelOnlineLinearMethod as OnlineLinear,
)
from vllm_ascend.quantization.methods.online.int8 import (
    AscendInt8PerChannelOnlineMoEMethod as OnlineMoE,
)
from vllm_ascend.quantization.methods.online.int8 import (
    AscendOnlineW8A16LinearMethod as OnlineW8A16Linear,
)

INT8 = "int8_per_channel_static"


def _load(recipe="int8_per_channel", **overrides):
    model = SimpleNamespace(
        model=".",
        revision=None,
        quantization=recipe,
        hf_config=SimpleNamespace(),
        hf_overrides={},
        quantization_config=resolve_quantization_config(recipe, overrides or None),
    )
    return get_quant_config(model, SimpleNamespace(download_dir=None))


@patch.object(online_config, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A2))
class TestOnlineConfig(TestBase):
    def test_loader_resolves_shorthand_and_explicit_w8a8(self):
        dynamic = QuantSpec(weight=kInt8StaticChannelSym, activation=kInt8DynamicTokenSym)
        for recipe, args in (("int8_per_channel", {}), ("online", {"linear": INT8, "moe": dynamic})):
            with self.subTest(recipe=recipe):
                config = _load(recipe, **args)
                self.assertIsInstance(config, OnlineConfig)
                self.assertEqual(config.get_supported_act_dtypes(), [torch.bfloat16])
                for kind, method in ((LinearBase, OnlineLinear), (RoutedExperts, OnlineMoE)):
                    *_, spec, resolved = config.resolve_quant_method_cls(kind, "model.proj")
                    self.assertIs(resolved, method)
                    self.assertEqual(spec.activation, kInt8DynamicTokenSym)
                self.assertIsNone(config.resolve_quant_method_cls(ParallelLMHead, "lm_head"))
        # Registering Ascend recipes must not modify the upstream dispatch table.
        upstream = OnlineQuantizationConfig(QuantizationConfigArgs(moe=INT8))
        self.assertIsNot(upstream.resolve_quant_method_cls(RoutedExperts, "experts")[-1], OnlineMoE)

    def test_shorthand_overrides(self):
        config = _load(ignore=["*.skip"])
        self.assertIsNone(config.resolve_quant_method_cls(LinearBase, "model.skip"))
        self.assertIs(config.resolve_quant_method_cls(RoutedExperts, "experts")[-1], OnlineMoE)
        # Explicit targets, including an empty mapping, replace both global defaults.
        for targets, expected in (({}, None), ({"model.proj": {"weight": INT8}}, OnlineLinear)):
            with self.subTest(targets=targets):
                config = _load(targets=targets)
                self.assertIsNone(config.resolve_quant_method_cls(RoutedExperts, "experts"))
                self.assertIsNone(config.resolve_quant_method_cls(LinearBase, "model.other"))
                resolved = config.resolve_quant_method_cls(LinearBase, "model.proj")
                self.assertIs(resolved[-1] if resolved else None, expected)
        # Explicit activation=None selects online W8A16 for dense Linear while leaving MoE on W8A8.
        config = _load(linear={"weight": INT8, "activation": None})
        *_, linear_spec, linear_method = config.resolve_quant_method_cls(LinearBase, "model.proj")
        self.assertIs(linear_method, OnlineW8A16Linear)
        self.assertIsNone(linear_spec.activation)
        self.assertIs(config.resolve_quant_method_cls(RoutedExperts, "experts")[-1], OnlineMoE)

    def test_unsupported_inputs_and_backends(self):
        with self.assertRaisesRegex(ValueError, "--quantization-config"):
            OnlineConfig()
        with self.assertRaises(TypeError):
            OnlineConfig({"moe": INT8})
        args = QuantizationConfigArgs(moe=INT8)
        with (
            patch.object(online_config.envs, "VLLM_RELOAD_MODE", "direct"),
            self.assertRaisesRegex(NotImplementedError, "direct"),
        ):
            OnlineConfig(args)
        with (
            patch.object(
                online_config, "get_current_hardware_profile", return_value=get_hardware_profile(AscendDeviceType._310P)
            ),
            self.assertRaisesRegex(NotImplementedError, "hardware"),
        ):
            OnlineConfig(args)

    def test_reject_invalid_recipes_before_matching(self):
        weight_only = {"weight": INT8, "activation": None}
        for args, error, message in (
            ({"linear": "fp8_per_tensor_static"}, ValueError, "linear weight=.*int8_per_channel_static"),
            ({"moe": "fp8_per_channel_static"}, ValueError, "moe weight="),
            ({"targets": {"unused": {"weight": "fp8_per_tensor_static"}}}, ValueError, "unused"),
            ({"targets": {"unused": "int8_per_channel_weight_only"}}, ValueError, "shorthand"),
            ({"linear": {"weight": INT8, "activation": INT8}}, NotImplementedError, "activation"),
            ({"moe": weight_only}, NotImplementedError, "moe"),
            ({"moe": {"weight": INT8, "hadamard_size": 32}}, NotImplementedError, "hadamard"),
        ):
            with self.subTest(args=args), self.assertRaisesRegex(error, message):
                OnlineConfig(QuantizationConfigArgs(**args))
        # Older vLLM rejects lm_head in the argument parser, newer vLLM delegates it to Ascend.
        with self.assertRaisesRegex((ValueError, NotImplementedError), "lm_head"):
            OnlineConfig(QuantizationConfigArgs(lm_head=INT8))

    def test_same_weight_dispatches_by_activation_and_layer_kind(self):
        weight_only = QuantSpec(weight=kInt8StaticChannelSym, activation=None)
        self.assertIs(_load().resolve_quant_method_cls(LinearBase, "proj")[-1], OnlineLinear)
        with self.assertRaisesRegex(NotImplementedError, "moe"):
            OnlineConfig(QuantizationConfigArgs(moe=weight_only))
        config = OnlineConfig(QuantizationConfigArgs(targets={"model.*": weight_only}))
        *_, resolved_spec, resolved_method = config.resolve_quant_method_cls(LinearBase, "model.proj")
        self.assertIs(resolved_method, OnlineW8A16Linear)
        self.assertIsNone(resolved_spec.activation)
        with self.assertRaisesRegex(NotImplementedError, "RoutedExperts"):
            config.resolve_quant_method_cls(RoutedExperts, "model.experts")

    def test_target_matching_and_native_fallback(self):
        targets = {
            "model.gate_proj": {"weight": INT8},
            "model.up_proj": {"weight": INT8},
            "model.other": {"activation": INT8},
        }
        config = OnlineConfig(QuantizationConfigArgs(targets=targets))
        config.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
        layer = AscendMergedColumnParallelLinear.__new__(AscendMergedColumnParallelLinear)
        with set_current_vllm_config(SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16))):
            self.assertIsInstance(config.get_quant_method(layer, "model.gate_up_proj"), OnlineLinear)
        self.assertIsInstance(config.get_quant_method(layer, "model.other"), AscendUnquantizedLinearMethod)
        self.assertEqual(config.get_activation_override(LinearBase, "model.other").activation, kInt8StaticChannelSym)
        self.assertEqual(list(config.quantized_layers), ["model.gate_up_proj"])
        experts = RoutedExperts.__new__(RoutedExperts)
        experts.moe_config = object()
        with patch.object(online_config, "AscendUnquantizedFusedMoEMethod") as fallback:
            self.assertIs(config.get_quant_method(experts, "model.experts"), fallback.return_value)
            fallback.assert_called_once_with(moe=experts.moe_config)

    def test_absorbed_projection_stays_dense(self):
        prefix = "model.self_attn.kv_b_proj"
        self.assertIsNone(_load().resolve_quant_method_cls(LinearBase, prefix))
        with self.assertRaisesRegex(ValueError, "absorbed by attention"):
            _load(targets={prefix: {"weight": INT8}}).resolve_quant_method_cls(LinearBase, prefix)

    @staticmethod
    def _linear(cls, *sizes, bias=False, quant_config=None, **kwargs):
        # The layer disables TP even though the global rank is 1. V2 must use the layer's rank.
        with (
            set_current_vllm_config(SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16))),
            patch("vllm.model_executor.parameter.get_tensor_model_parallel_rank", return_value=1),
            patch("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", return_value=2),
        ):
            return cls(
                8,
                *sizes,
                bias=bias,
                params_dtype=torch.bfloat16,
                quant_config=quant_config if quant_config is not None else _load(),
                prefix="model.proj",
                disable_tp=True,
                **kwargs,
            )

    @patch("vllm_ascend.quantization.methods.online.int8.quantize_last_dim_to_int8", side_effect=AssertionError)
    def test_incomplete_linear_fails_before_encoding(self, _encode):
        for cls, sizes, shards in (
            (AscendColumnParallelLinear, (8,), ()),
            (AscendMergedColumnParallelLinear, ([8, 8],), (0,)),
            (AscendMergedColumnParallelLinear, ([8, 8],), (0, 0)),
            (AscendQKVParallelLinear, (4, 2), ("q", "v")),
        ):
            with self.subTest(layer=cls, shards=shards), self.assertRaisesRegex(ValueError, "missing linear"):
                layer = self._linear(cls, *sizes, bias=not shards)
                if not shards:
                    layer.bias.weight_loader(layer.bias, torch.ones(8, dtype=torch.bfloat16))
                for shard in shards:
                    layer.weight.weight_loader(layer.weight, torch.ones(8, 8, dtype=torch.bfloat16), shard)
                finalize_layerwise_processing(layer, SimpleNamespace())

    def test_layerwise_linear_packed_and_split_weights(self):
        # Check the offline schemes' real transposed layouts for both W8A8 and W8A16,
        # including zero-width and padded outputs.
        w8a16_cfg = _load("online", linear={"weight": INT8, "activation": None})
        for label, cfg, nz_target, expected_cls in (
            ("w8a8", _load(), "vllm_ascend.quantization.methods.w8a8.w8a8_dynamic.maybe_trans_nz", OnlineLinear),
            ("w8a16", w8a16_cfg, "vllm_ascend.quantization.methods.wna16.w8a16.maybe_trans_nz", OnlineW8A16Linear),
        ):
            for packed in (False, True):
                with (
                    self.subTest(scheme=label, packed=packed),
                    patch(nz_target, side_effect=lambda w: w),
                ):
                    layer = self._linear(AscendMergedColumnParallelLinear, [8, 0, 8], padding_size=4, quant_config=cfg)
                    self.assertIsInstance(layer.quant_method, expected_cls)
                    weight = torch.ones(16, 8, dtype=torch.bfloat16)
                    weight[:8].zero_()
                    param = layer.weight
                    self.assertTrue(param.is_meta)
                    if packed:
                        param.weight_loader(param, weight)
                    else:
                        param.weight_loader(param, weight[:8], 0)
                        param.weight_loader(param, weight[8:], 2)
                    finalize_layerwise_processing(layer, SimpleNamespace())
                    layer.quant_method.process_weights_after_loading(layer)  # A second call must leave INT8 intact.
                    expected = torch.nn.functional.pad(weight.T, (0, 4))
                    torch.testing.assert_close(layer.weight, (expected * 127).to(torch.int8))
                    torch.testing.assert_close(layer.weight_scale, expected[0] / 127)
                    self.assertFalse(layer.weight_offset.any())
