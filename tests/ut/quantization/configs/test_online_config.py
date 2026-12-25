# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
from unittest.mock import patch

import torch
from vllm import envs
from vllm.config.quantization import QuantizationConfigArgs, QuantSpec
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Static
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

from tests.ut.base import TestBase
from tests.ut.quantization.conftest_quantization import create_mock_vllm_config
from vllm_ascend.quantization.configs.online_config import AscendOnlineQuantizationConfig
from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods.w8a8 import w8a8_mxfp8


class TestAscendOnlineQuantizationConfig(TestBase):
    def setUp(self):
        self.config = AscendOnlineQuantizationConfig(QuantizationConfigArgs(linear=QuantSpec(weight=kMxfp8Static)))
        self.layer = ReplicatedLinear.__new__(ReplicatedLinear)
        torch.nn.Module.__init__(self.layer)
        self.layer.params_dtype = torch.bfloat16

    def test_online_registration_preserves_checkpoint_config(self):
        self.assertIs(get_quantization_config("online"), AscendOnlineQuantizationConfig)
        self.assertIsNot(get_quantization_config("mxfp8"), AscendOnlineQuantizationConfig)

    def test_reject_layerwise(self):
        with patch.object(envs, "VLLM_RELOAD_MODE", "layerwise"), self.assertRaisesRegex(NotImplementedError, "direct"):
            self.config.get_quant_method(self.layer, "proj")

    def test_direct_linear_loads_weight_and_unpadded_scales(self):
        config = create_mock_vllm_config()
        with (
            patch.object(envs, "VLLM_RELOAD_MODE", "direct"),
            patch.object(w8a8_mxfp8, "require_mx_weight_format"),
            patch.object(w8a8_mxfp8, "get_current_vllm_config", return_value=config),
            patch("vllm_ascend.quantization.configs.online_config.get_current_vllm_config", return_value=config),
        ):
            method = self.config.get_quant_method(self.layer, "proj")
        self.assertIsInstance(method, AscendLinearMethod)
        layer = self.layer
        method.create_weights(layer, 96, [64], 96, 64, layer.params_dtype, weight_loader=default_weight_loader)
        self.assertTrue(layer.quantizes_on_load)
        for value in (1, 2):
            source = torch.full((64, 96), value, dtype=torch.bfloat16)
            expected = source.to(torch.float8_e4m3fn)
            scales = torch.arange(256, dtype=torch.uint8).reshape(64, 2, 2)
            with patch.object(w8a8_mxfp8.torch_npu, "npu_dynamic_mx_quant", return_value=(expected, scales)) as quant:
                layer.weight.weight_loader(layer.weight, source)
            quant.assert_called_once()
            self.assertTrue(torch.equal(layer.weight.view(torch.uint8), expected.view(torch.uint8)))
            self.assertTrue(torch.equal(layer.weight_scale, scales.flatten(-2)[:, :3]))
