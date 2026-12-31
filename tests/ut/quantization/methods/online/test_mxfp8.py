# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
from unittest.mock import Mock, patch

import torch
from vllm import envs
from vllm.config import set_current_vllm_config
from vllm.config.load import LoadConfig
from vllm.config.quantization import QuantizationConfigArgs, QuantSpec
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Static
from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader
from vllm.model_executor.model_loader.reload import initialize_layerwise_reload, record_metadata_for_reloading
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

from tests.ut.base import TestBase
from tests.ut.quantization.conftest_quantization import create_mock_vllm_config
from vllm_ascend.quantization.configs.online_config import AscendOnlineQuantizationConfig
from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod, AscendLinearMethod
from vllm_ascend.quantization.methods.online import mxfp8
from vllm_ascend.quantization.methods.w8a8 import w8a8_mxfp8


class TestOnlineMxfp8(TestBase):
    def setUp(self):
        spec = QuantSpec(weight=kMxfp8Static)
        self.config = AscendOnlineQuantizationConfig(QuantizationConfigArgs(linear=spec, moe=spec))
        self.layer = ReplicatedLinear.__new__(ReplicatedLinear)
        torch.nn.Module.__init__(self.layer)
        self.layer.params_dtype = torch.bfloat16
        self.layer.quant_config = self.config

    def _get_method(self, mode, layer, prefix):
        with (
            patch.object(envs, "VLLM_RELOAD_MODE", mode),
            patch.object(w8a8_mxfp8, "require_mx_weight_format"),
            set_current_vllm_config(create_mock_vllm_config()),
        ):
            return self.config.get_quant_method(layer, prefix)

    def test_online_registration_preserves_checkpoint_config(self):
        self.assertIs(get_quantization_config("online"), AscendOnlineQuantizationConfig)
        self.assertIsNot(get_quantization_config("mxfp8"), AscendOnlineQuantizationConfig)

    def test_moe_dispatch(self):
        experts = RoutedExperts.__new__(RoutedExperts)
        torch.nn.Module.__init__(experts)
        experts.moe_config = Mock(w13_num_shards=2, has_bias=False)
        for mode, expected in (
            ("direct", AscendFusedMoEMethod),
            ("layerwise", mxfp8.AscendMxfp8OnlineMoEMethod),
            ("auto", mxfp8.AscendMxfp8OnlineMoEMethod),
        ):
            with self.subTest(mode=mode):
                method = self._get_method(mode, experts, "mlp.experts")
                self.assertIs(type(method), expected)
                self.assertIs(method.moe, experts.moe_config)

    def test_layerwise_moe_waits_for_both_weights(self):
        def quantize(weight, *, dst_type, scale_alg):
            self.assertEqual(weight.dtype, torch.bfloat16)
            scales = weight[..., ::32].to(torch.uint8).unflatten(-1, (-1, 2))
            return weight.to(dst_type), scales

        layer = RoutedExperts.__new__(RoutedExperts)
        torch.nn.Module.__init__(layer)
        layer.moe_config = Mock(
            w13_num_shards=2,
            has_bias=False,
            tp_shard_with_padding=False,
            tp_size=1,
            hidden_dim_unpadded=128,
            intermediate_size_per_partition_unpadded=64,
        )
        layer.local_num_experts = 2
        layer.expert_map_manager = Mock(num_fused_shared_experts=0)
        layer.quant_config = self.config
        layer.quant_method = self._get_method("layerwise", layer, "mlp.experts")
        layer.quant_method.create_weights(layer, 2, 128, 64, torch.bfloat16, weight_loader=default_weight_loader)
        record_metadata_for_reloading(layer)
        w13 = torch.full((2, 128, 128), 3, dtype=torch.bfloat16)
        w2 = torch.full((2, 128, 64), 5, dtype=torch.bfloat16)
        with (
            set_current_vllm_config(create_mock_vllm_config()),
            patch.object(w8a8_mxfp8, "use_cann_megamoe", return_value=False),
            patch("vllm_ascend.utils._should_trans_nz", return_value=False),
            patch.object(mxfp8.torch_npu, "npu_dynamic_mx_quant", side_effect=quantize) as quant,
        ):
            layer.w13_weight.weight_loader(layer.w13_weight, w13)
            quant.assert_not_called()
            layer.w2_weight.weight_loader(layer.w2_weight, w2)

        for name, source in (("w13_weight", w13), ("w2_weight", w2)):
            self.assertTrue(torch.equal(getattr(layer, name).float(), source.transpose(1, 2).float()))
            scales = source[..., ::32].to(torch.uint8).unflatten(-1, (-1, 2))
            self.assertTrue(torch.equal(getattr(layer, f"{name}_scale"), scales.transpose(1, 2)))

    def test_layerwise_linear_requantizes_into_original_storage(self):
        def quantize(weight, *, dst_type, scale_alg):
            self.assertEqual(weight.dtype, torch.bfloat16)
            scales = torch.nn.functional.pad(weight[:, ::32].to(torch.uint8), (0, 1), value=255)
            return weight.to(dst_type), scales.reshape(64, 2, 2)

        layer = self.layer
        layer.quant_method = self._get_method("layerwise", layer, "proj")
        self.assertIsInstance(layer.quant_method, mxfp8.AscendMxfp8OnlineLinearMethod)
        layer.skip_weight_nz_conversion = True
        layer.tp_rank, layer.tp_size = 0, 1
        with (
            patch("vllm.model_executor.parameter.get_tensor_model_parallel_rank", return_value=0),
            patch("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", return_value=1),
        ):
            layer.quant_method.create_weights(
                layer, 96, [64], 96, 64, layer.params_dtype, weight_loader=default_weight_loader
            )
        record_metadata_for_reloading(layer)
        config = create_mock_vllm_config()
        config.load_config = LoadConfig(load_format="dummy")
        with (
            set_current_vllm_config(config),
            patch.object(mxfp8.torch_npu, "npu_dynamic_mx_quant", side_effect=quantize),
        ):
            DummyModelLoader(config.load_config).load_weights(layer, config.model_config)
        pointers = layer.weight.data_ptr(), layer.weight_scale.data_ptr()
        for value in (1, 2):
            initialize_layerwise_reload(layer)
            self.assertTrue(layer.weight.is_meta)
            self.assertEqual(layer.weight.dtype, torch.bfloat16)
            source = (torch.arange(64 * 96).reshape(64, 96) % 7 + value).to(torch.bfloat16)
            with patch.object(mxfp8.torch_npu, "npu_dynamic_mx_quant", side_effect=quantize) as quant:
                layer.weight.weight_loader(layer.weight, source)
            quant.assert_called_once()
            self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
            self.assertTrue(torch.equal(layer.weight.float(), source.t().float()))
            # Three groups of 32 elements, with a zero in the final scale pair.
            scales = torch.nn.functional.pad(source[:, ::32].to(torch.uint8), (0, 1))
            self.assertTrue(torch.equal(layer.weight_scale, scales.reshape(64, 2, 2).transpose(0, 1)))
            self.assertEqual((layer.weight.data_ptr(), layer.weight_scale.data_ptr()), pointers)

    def test_direct_linear_loads_weight_and_unpadded_scales(self):
        method = self._get_method("direct", self.layer, "proj")
        self.assertIs(type(method), AscendLinearMethod)
        layer = self.layer
        method.create_weights(layer, 96, [64], 96, 64, layer.params_dtype, weight_loader=default_weight_loader)
        self.assertTrue(layer.quantizes_on_load)
        for value in (1, 2):
            source = torch.full((64, 96), value, dtype=torch.bfloat16)
            expected = source.to(torch.float8_e4m3fn)
            scales = torch.arange(256, dtype=torch.uint8).reshape(64, 2, 2)
            with patch.object(mxfp8.torch_npu, "npu_dynamic_mx_quant", return_value=(expected, scales)) as quant:
                layer.weight.weight_loader(layer.weight, source)
            quant.assert_called_once()
            self.assertTrue(torch.equal(layer.weight.view(torch.uint8), expected.view(torch.uint8)))
            self.assertTrue(torch.equal(layer.weight_scale, scales.flatten(-2)[:, :3]))
