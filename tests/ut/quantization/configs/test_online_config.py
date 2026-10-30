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
"""Ascend's online quantization config: validation and unquantized fallback."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.config.quantization import QuantizationConfigArgs, QuantSpec, resolve_quantization_config
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
    kInt8DynamicTokenSym,
    kInt8StaticChannelSym,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.model_loader.reload.layerwise import finalize_layerwise_processing
from vllm.model_executor.model_loader.weight_utils import get_quant_config

from tests.ut.base import TestBase
from vllm_ascend.device.hardware_profile import QuantizationBackendFamily
from vllm_ascend.ops.linear import (
    AscendColumnParallelLinear,
    AscendMergedColumnParallelLinear,
    AscendQKVParallelLinear,
    AscendUnquantizedLinearMethod,
)
from vllm_ascend.quantization.configs import online_config
from vllm_ascend.quantization.configs.online_config import AscendOnlineQuantizationConfig
from vllm_ascend.quantization.methods.online.int8 import (
    AscendInt8PerChannelOnlineLinearMethod,
    AscendInt8PerChannelOnlineMoEMethod,
)

MODULE = "vllm_ascend.quantization.configs.online_config"

_STANDARD = SimpleNamespace(quantization_backend_family=QuantizationBackendFamily.STANDARD)
_COMPATIBILITY = SimpleNamespace(quantization_backend_family=QuantizationBackendFamily.COMPATIBILITY)

_VLLM_CONFIG = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16))


def _int8_args(**kwargs) -> QuantizationConfigArgs:
    return QuantizationConfigArgs(
        linear=QuantSpec(weight=kInt8StaticChannelSym),
        moe=QuantSpec(weight=kInt8StaticChannelSym),
        **kwargs,
    )


def _profile(profile):
    return patch(f"{MODULE}.get_current_hardware_profile", return_value=profile)


def _patch_vllm_config():
    """`OnlineLinearBase.__init__` records the model dtype from this helper."""
    return patch(
        "vllm.model_executor.layers.quantization.online.fp8.get_current_vllm_config",
        return_value=_VLLM_CONFIG,
    )


class _LinearLayer(LinearBase):
    """Minimal LinearBase subclass: vLLM resolves targets from the layer type."""

    def __init__(self, prefix: str = "model.layers.0.mlp.down_proj") -> None:
        torch.nn.Module.__init__(self)
        self.prefix = prefix
        self.tp_size = 1
        self.input_size = 64
        self.input_size_per_partition = 64


class TestAscendOnlineConfigInit(TestBase):
    def test_missing_config_is_rejected(self):
        with _profile(_STANDARD), self.assertRaises(ValueError) as raised:
            AscendOnlineQuantizationConfig()

        self.assertIn("--quantization-config", str(raised.exception))

    def test_non_args_config_is_rejected(self):
        with _profile(_STANDARD), self.assertRaises(TypeError):
            AscendOnlineQuantizationConfig({"moe": "int8_per_channel_static"})

    def test_supported_int8_spec_is_accepted(self):
        with _profile(_STANDARD):
            config = AscendOnlineQuantizationConfig(_int8_args())

        self.assertIsInstance(config, OnlineQuantizationConfig)
        self.assertIn(torch.bfloat16, config.get_supported_act_dtypes())
        self.assertNotIn(torch.float16, config.get_supported_act_dtypes())

    def test_non_standard_quantization_backend_is_rejected(self):
        with _profile(_COMPATIBILITY), self.assertRaises(NotImplementedError):
            AscendOnlineQuantizationConfig(_int8_args())

    def test_unsupported_linear_weight_key_is_rejected(self):
        args = QuantizationConfigArgs(linear=QuantSpec(weight=kFp8StaticChannelSym))

        with _profile(_STANDARD), self.assertRaises(ValueError) as raised:
            AscendOnlineQuantizationConfig(args)

        self.assertIn("does not support linear weight=", str(raised.exception))
        self.assertIn("int8_per_channel_static", str(raised.exception))

    def test_unsupported_moe_weight_key_is_rejected(self):
        args = QuantizationConfigArgs(moe=QuantSpec(weight=kFp8StaticChannelSym))

        with _profile(_STANDARD), self.assertRaises(ValueError):
            AscendOnlineQuantizationConfig(args)

    def test_deprecated_fp8_alias_spec_is_rejected(self):
        # `--quantization fp8` on a checkpoint without FP8 metadata resolves to
        # the fp8_per_tensor recipe, which Ascend cannot execute.
        args = QuantizationConfigArgs(
            linear=QuantSpec(weight=kFp8StaticTensorSym),
            moe=QuantSpec(weight=kFp8StaticTensorSym),
        )

        with _profile(_STANDARD), self.assertRaises(ValueError):
            AscendOnlineQuantizationConfig(args)

    def test_target_dict_spec_is_rejected_for_an_unsupported_key(self):
        args = QuantizationConfigArgs(targets={"*mlp.experts*": {"weight": "fp8_per_tensor_static"}})

        with _profile(_STANDARD), self.assertRaises(ValueError) as raised:
            AscendOnlineQuantizationConfig(args)

        self.assertIn("targets[*mlp.experts*]", str(raised.exception))

    def test_target_shorthand_name_is_rejected_for_an_unsupported_recipe(self):
        args = QuantizationConfigArgs(targets={"*mlp*": "int8_per_channel_weight_only"})

        with _profile(_STANDARD), self.assertRaises(ValueError):
            AscendOnlineQuantizationConfig(args)

    def test_activation_only_target_is_accepted(self):
        # No weight key: this overrides the checkpoint method, not an online
        # recipe, so Ascend leaves it alone.
        args = QuantizationConfigArgs(targets={"*mlp*": {"activation": "int8_per_channel_static"}})

        with _profile(_STANDARD):
            AscendOnlineQuantizationConfig(args)

    def test_explicit_activation_on_an_online_spec_is_rejected(self):
        args = QuantizationConfigArgs(linear=QuantSpec(weight=kInt8StaticChannelSym, activation=kInt8StaticChannelSym))

        with _profile(_STANDARD), self.assertRaises(NotImplementedError):
            AscendOnlineQuantizationConfig(args)

    def test_registered_backend_via_upstream_loader(self):
        args = resolve_quantization_config("online", {"linear": "int8_per_channel_static"})
        model = SimpleNamespace(
            quantization="online", quantization_config=args, hf_config=SimpleNamespace(), hf_overrides={}
        )
        with _profile(_STANDARD):
            config = get_quant_config(model, MagicMock())
        self.assertIsInstance(config, AscendOnlineQuantizationConfig)
        # A non-Ascend config keeps vLLM's own MoE method.
        other = OnlineQuantizationConfig(_int8_args())
        self.assertIsNot(
            other.resolve_quant_method_cls(RoutedExperts, "experts")[-1], AscendInt8PerChannelOnlineMoEMethod
        )

    def _load_int8_shorthand(self, overrides=None):
        model = SimpleNamespace(
            model=".",
            revision=None,
            quantization="int8_per_channel",
            quantization_config=resolve_quantization_config("int8_per_channel", overrides),
            hf_config=SimpleNamespace(),
            hf_overrides={},
        )
        with _profile(_STANDARD):
            return get_quant_config(model, MagicMock())

    def test_int8_shorthand_matches_explicit_online_recipe(self):
        config = self._load_int8_shorthand()
        with _profile(_STANDARD):
            explicit = AscendOnlineQuantizationConfig(_int8_args())
        for kind in (LinearBase, RoutedExperts, ParallelLMHead):
            with self.subTest(kind=kind):
                self.assertEqual(
                    config.resolve_quant_method_cls(kind, "model.layer"),
                    explicit.resolve_quant_method_cls(kind, "model.layer"),
                )
        self.assertEqual(config.get_supported_act_dtypes(), [torch.bfloat16])

    def test_int8_shorthand_preserves_ignore_and_validates_overrides(self):
        config = self._load_int8_shorthand({"ignore": ["model.skip"]})
        self.assertIsNone(config.resolve_quant_method_cls(LinearBase, "model.skip"))
        self.assertIs(
            config.resolve_quant_method_cls(RoutedExperts, "experts")[-1], AscendInt8PerChannelOnlineMoEMethod
        )
        with self.assertRaisesRegex(NotImplementedError, "activation"):
            self._load_int8_shorthand({"linear": {"weight": "int8_per_channel_static", "activation": None}})

    def test_int8_shorthand_targets_replace_both_defaults(self):
        target = {"model.proj": {"weight": "int8_per_channel_static"}}
        config = self._load_int8_shorthand({"targets": target})
        self.assertIs(
            config.resolve_quant_method_cls(LinearBase, "model.proj")[-1], AscendInt8PerChannelOnlineLinearMethod
        )
        self.assertIsNone(config.resolve_quant_method_cls(RoutedExperts, "experts"))
        empty = self._load_int8_shorthand({"targets": {}})
        self.assertIsNone(empty.resolve_quant_method_cls(LinearBase, "model.proj"))
        self.assertIsNone(empty.resolve_quant_method_cls(RoutedExperts, "experts"))

    def test_omitted_activation_and_explicit_dynamic_select_w8a8(self):
        args = QuantizationConfigArgs(
            linear="int8_per_channel_static",
            moe=QuantSpec(weight=kInt8StaticChannelSym, activation=kInt8DynamicTokenSym),
        )
        with _profile(_STANDARD):
            config = AscendOnlineQuantizationConfig(args)
        for kind, method in (
            (LinearBase, AscendInt8PerChannelOnlineLinearMethod),
            (RoutedExperts, AscendInt8PerChannelOnlineMoEMethod),
        ):
            resolved = config.resolve_quant_method_cls(kind, "model.layer")
            self.assertIs(resolved[-1], method)
            self.assertEqual(resolved[-2].activation, kInt8DynamicTokenSym)
        self.assertIsNone(config.resolve_quant_method_cls(ParallelLMHead, "lm_head"))

    def test_same_weight_dispatches_by_activation_and_layer_kind(self):
        # A second method in this test only. No new production recipe is enabled.
        class OtherLinear(AscendInt8PerChannelOnlineLinearMethod):
            activation_quant_key = kInt8StaticChannelSym

        weight = kInt8StaticChannelSym
        override = QuantSpec(weight=weight, activation=OtherLinear.activation_quant_key)
        pair = (weight, OtherLinear.activation_quant_key)
        with _profile(_STANDARD), patch.dict(online_config.ONLINE_METHODS, {pair: (OtherLinear, None)}):
            config = AscendOnlineQuantizationConfig(QuantizationConfigArgs(linear=override))
            self.assertIs(config.resolve_quant_method_cls(LinearBase, "proj")[-1], OtherLinear)
            default = AscendOnlineQuantizationConfig(_int8_args())
            self.assertIs(
                default.resolve_quant_method_cls(LinearBase, "proj")[-1], AscendInt8PerChannelOnlineLinearMethod
            )
            with self.assertRaisesRegex(NotImplementedError, "moe"):
                AscendOnlineQuantizationConfig(QuantizationConfigArgs(moe=override))
            targeted = AscendOnlineQuantizationConfig(QuantizationConfigArgs(targets={"model.*": override}))
            self.assertIs(targeted.resolve_quant_method_cls(LinearBase, "model.proj")[-1], OtherLinear)
            with self.assertRaisesRegex(NotImplementedError, "RoutedExperts"):
                targeted.resolve_quant_method_cls(RoutedExperts, "model.experts")

    def test_reject_unsupported_requests_before_matching(self):
        for args, message in (
            ({"linear": {"weight": "int8_per_channel_static", "activation": None}}, "activation"),
            ({"moe": {"weight": "int8_per_channel_static", "activation": None}}, "activation"),
            ({"targets": {"unused": {"weight": "int8_per_channel_static", "activation": None}}}, "unused"),
            ({"moe": {"weight": "int8_per_channel_static", "hadamard_size": 32}}, "hadamard"),
            ({"lm_head": "int8_per_channel_static"}, "lm_head"),
        ):
            if "lm_head" in args and "lm_head" not in QuantizationConfigArgs.__dataclass_fields__:
                with self.assertRaisesRegex(ValueError, "lm_head"):
                    QuantizationConfigArgs(**args)
                continue
            with self.subTest(args=args), _profile(_STANDARD), self.assertRaisesRegex(NotImplementedError, message):
                AscendOnlineQuantizationConfig(QuantizationConfigArgs(**args))

    def test_direct_reload_cannot_use_a_checkpoint_backend(self):
        with (
            _profile(_STANDARD),
            patch(f"{MODULE}.envs.VLLM_RELOAD_MODE", "direct"),
            self.assertRaisesRegex(NotImplementedError, "direct"),
        ):
            AscendOnlineQuantizationConfig(_int8_args())


class TestAscendOnlineConfigMethods(TestBase):
    def _config(self) -> AscendOnlineQuantizationConfig:
        with _profile(_STANDARD):
            return AscendOnlineQuantizationConfig(QuantizationConfigArgs(moe=QuantSpec(weight=kInt8StaticChannelSym)))

    def test_a_skipped_linear_layer_uses_the_ascend_unquantized_method(self):
        layer = MagicMock(spec=LinearBase)

        with patch.object(OnlineQuantizationConfig, "resolve_quant_method_cls", return_value=None):
            method = self._config().get_quant_method(layer, "model.layers.0.mlp.down_proj")

        self.assertIsInstance(method, AscendUnquantizedLinearMethod)

    def test_a_skipped_moe_layer_uses_the_ascend_unquantized_method(self):
        layer = MagicMock(spec=RoutedExperts)
        layer.moe_config = sentinel = object()

        with (
            patch.object(OnlineQuantizationConfig, "resolve_quant_method_cls", return_value=None),
            patch.object(online_config, "AscendUnquantizedFusedMoEMethod") as ascend_moe,
        ):
            method = self._config().get_quant_method(layer, "model.layers.0.mlp.experts")

        ascend_moe.assert_called_once_with(moe=sentinel)
        self.assertIs(method, ascend_moe.return_value)

    def test_targets_use_upstream_fused_mapping_and_coverage(self):
        args = QuantizationConfigArgs(targets={"model.*_proj": {"weight": "int8_per_channel_static"}})
        with _profile(_STANDARD):
            config = AscendOnlineQuantizationConfig(args)
        config.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
        layer = _LinearLayer("model.gate_up_proj")
        with _patch_vllm_config():
            self.assertIsInstance(config.get_quant_method(layer, layer.prefix), AscendInt8PerChannelOnlineLinearMethod)
        self.assertIn(layer.prefix, config.quantized_layers)
        if hasattr(config, "unmatched_selections"):
            self.assertEqual(config.unmatched_selections, [])
        self.assertIsInstance(config.get_quant_method(layer, "model.other"), AscendUnquantizedLinearMethod)

    def test_absorbed_attention_projection_stays_dense(self):
        layer = _LinearLayer("model.layers.0.self_attn.kv_b_proj")
        with _profile(_STANDARD):
            config = AscendOnlineQuantizationConfig(_int8_args())
            self.assertIsInstance(config.get_quant_method(layer, layer.prefix), AscendUnquantizedLinearMethod)
            self.assertFalse(config.quantized_layers)
            target = QuantizationConfigArgs(targets={layer.prefix: {"weight": "int8_per_channel_static"}})
            with self.assertRaisesRegex(ValueError, "absorbed by attention"):
                AscendOnlineQuantizationConfig(target).get_quant_method(layer, layer.prefix)

    def test_v2_loader_uses_layer_rank_before_first_slice(self):
        source = torch.arange(64, dtype=torch.bfloat16).reshape(8, 8)
        with (
            _profile(_STANDARD),
            _patch_vllm_config(),
            patch("vllm.model_executor.parameter.get_tensor_model_parallel_rank", return_value=1),
            patch("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", return_value=2),
            patch.object(AscendInt8PerChannelOnlineLinearMethod, "process_weights_after_loading"),
        ):
            config = AscendOnlineQuantizationConfig(_int8_args())
            layer = AscendColumnParallelLinear(
                8, 8, bias=False, params_dtype=source.dtype, quant_config=config, prefix="model.proj", disable_tp=True
            )
            self.assertTrue(layer.weight.is_meta)
            layer.weight.weight_loader(layer.weight, source)
        self.assertTrue(torch.equal(layer.weight, source))

    @staticmethod
    def _online_linear(cls, *sizes, **kwargs):
        with (
            _profile(_STANDARD),
            _patch_vllm_config(),
            patch("vllm.model_executor.parameter.get_tensor_model_parallel_rank", return_value=0),
            patch("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", return_value=1),
        ):
            return cls(
                8,
                *sizes,
                params_dtype=torch.bfloat16,
                quant_config=AscendOnlineQuantizationConfig(_int8_args()),
                prefix="model.proj",
                disable_tp=True,
                **kwargs,
            )

    def test_incomplete_linear_fails_before_encoding(self):
        for cls, sizes, shards in (
            (AscendColumnParallelLinear, (8,), ()),
            (AscendMergedColumnParallelLinear, ([8, 8],), ()),
            (AscendMergedColumnParallelLinear, ([8, 8],), (0,)),
            (AscendMergedColumnParallelLinear, ([8, 8],), (0, 0)),
            (AscendQKVParallelLinear, (4, 2), ("q", "v")),
        ):
            with (
                self.subTest(layer=cls.__name__, shards=shards),
                patch("vllm_ascend.quantization.methods.online.int8.quantize_last_dim_to_int8") as encode,
            ):
                layer = self._online_linear(cls, *sizes, bias=False)
                with self.assertRaisesRegex(ValueError, "missing linear"):
                    for shard in shards:
                        layer.weight.weight_loader(layer.weight, torch.ones(8, 8, dtype=torch.bfloat16), shard)
                    finalize_layerwise_processing(layer, SimpleNamespace())
                encode.assert_not_called()

    def test_bias_only_does_not_satisfy_weight_loading(self):
        layer = self._online_linear(AscendColumnParallelLinear, 8, bias=True)
        layer.bias.weight_loader(layer.bias, torch.ones(8, dtype=torch.bfloat16))
        with self.assertRaisesRegex(ValueError, "missing linear weight"):
            finalize_layerwise_processing(layer, SimpleNamespace())

    def test_merged_linear_accepts_packed_and_empty_shards_with_padding(self):
        for packed in (False, True):
            with (
                self.subTest(packed=packed),
                patch("vllm_ascend.quantization.methods.w8a8.w8a8_dynamic.maybe_trans_nz", side_effect=lambda w: w),
            ):
                layer = self._online_linear(AscendMergedColumnParallelLinear, [8, 0, 8], bias=False, padding_size=4)
                weight = torch.ones(16, 8, dtype=torch.bfloat16)
                weight[:8].zero_()
                param = layer.weight
                if packed:
                    param.weight_loader(param, weight)
                else:
                    param.weight_loader(param, weight[:8], 0)
                    param.weight_loader(param, weight[8:], 2)
                finalize_layerwise_processing(layer, SimpleNamespace())
                self.assertEqual(layer.weight.dtype, torch.int8)
                self.assertTrue(torch.all(layer.weight[:, :8] == 0))
                self.assertTrue(torch.all(layer.weight[:, 8:16] == 127))
                self.assertTrue(torch.all(layer.weight[:, 16:] == 0))

    def test_ignore_has_the_native_fallback(self):
        with _profile(_STANDARD):
            config = AscendOnlineQuantizationConfig(_int8_args(ignore=["*.down_proj"]))
        layer = _LinearLayer()
        self.assertIsInstance(config.get_quant_method(layer, layer.prefix), AscendUnquantizedLinearMethod)
        self.assertFalse(config.quantized_layers)

    def test_a_matched_layer_is_left_to_upstream(self):
        with _profile(_STANDARD):
            config = AscendOnlineQuantizationConfig(
                QuantizationConfigArgs(linear=QuantSpec(weight=kInt8StaticChannelSym))
            )
        layer = _LinearLayer("model.layers.0.mlp.down_proj")

        with _patch_vllm_config():
            method = config.get_quant_method(layer, "model.layers.0.mlp.down_proj")

        self.assertIsInstance(method, AscendInt8PerChannelOnlineLinearMethod)
        self.assertIn("model.layers.0.mlp.down_proj", config.quantized_layers)


if __name__ == "__main__":
    unittest.main()
