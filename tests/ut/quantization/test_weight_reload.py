# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from types import SimpleNamespace

import torch
from vllm.lora.layers import BaseLayerWithLoRA

from tests.ut.base import TestBase
from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import (
    AscendW8A8MXFP8DynamicFusedMoEMethod,
    AscendW8A8MXFP8DynamicLinearMethod,
)
from vllm_ascend.quantization.weight_reload import require_repacked_mxfp8_weights, validate_quantized_weight_reload


def _linear_model(*, bias=True):
    model = torch.nn.Linear(2, 2)
    model.proj = torch.nn.Linear(2, 2, bias=bias)
    model.proj.weight_scale = torch.nn.Parameter(torch.ones(2, 1))
    model.proj.quant_method = object.__new__(AscendW8A8MXFP8DynamicLinearMethod)
    return model


def _validate(model, *patterns, is_draft=False):
    config = SimpleNamespace(sleep_preserve_parameter_names=list(patterns))
    validate_quantized_weight_reload(model, config, is_draft=is_draft)


class TestQuantizedWeightReload(TestBase):
    def test_direct_mxfp8_preservation(self):
        model = _linear_model()
        model._ckpt_param_names = frozenset(dict(model.named_parameters()))

        for pattern in ("proj.weight", "*.weight_scale"):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, "Direct reload cannot preserve"):
                _validate(model, pattern)
        with self.assertRaisesRegex(ValueError, r"draft\.proj\.weight"):
            _validate(model, "draft.proj.weight*", is_draft=True)

        # Unquantized weights, bias and draft-only rules do not block the target.
        _validate(model, "weight")
        _validate(model, "proj.bias")
        _validate(model, "draft.*")

    def test_direct_lora_checkpoint_names_and_aliases(self):
        model = _linear_model()
        model.proj.tied = model.proj.weight
        model.other = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        model._ckpt_param_names = frozenset(dict(model.named_parameters(remove_duplicate=False)))
        for name in ("proj", "other"):
            wrapper = BaseLayerWithLoRA()
            wrapper.base_layer = getattr(model, name)
            setattr(model, name, wrapper)

        for pattern, is_draft in (("proj.weight*", False), ("proj.tied", False), ("draft.proj.weight_scale", True)):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, "Direct reload cannot preserve"):
                _validate(model, pattern, is_draft=is_draft)
        _validate(model, "draft.proj.weight*")

        rules = ["proj.weight*", "proj.tied"]
        config = SimpleNamespace(sleep_preserve_parameter_names=rules)
        with require_repacked_mxfp8_weights(model, config):
            self.assertEqual(config.sleep_preserve_parameter_names, [])
        self.assertIs(config.sleep_preserve_parameter_names, rules)

        # A mixed glob must keep the BF16 exemption under the name seen by the loader.
        model.proj = model.proj.base_layer
        config.sleep_preserve_parameter_names = ["*.weight*"]
        with require_repacked_mxfp8_weights(model, config):
            self.assertIn("other.weight", config.sleep_preserve_parameter_names)
            self.assertNotIn("proj.weight", config.sleep_preserve_parameter_names)
            self.assertNotIn("proj.weight_scale", config.sleep_preserve_parameter_names)

    def test_layerwise_mxfp8_preservation(self):
        model = _linear_model()
        # Preserving both weights still leaves the bias to be loaded.
        for pattern in ("proj.weight", "proj.weight_scale", "proj.weight*"):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, "Layerwise reload cannot preserve"):
                _validate(model, pattern)
        with self.assertRaisesRegex(ValueError, r"draft\.proj\.weight_scale"):
            _validate(model, "draft.proj.weight_scale", is_draft=True)
        _validate(model, "draft.proj.weight_scale")
        _validate(model, "draft.proj.bias", is_draft=True)
        _validate(model, "proj.*")

        without_bias = _linear_model(bias=False)
        _validate(without_bias)
        _validate(without_bias, "proj.weight*")

    def test_layerwise_mxfp8_moe_preservation(self):
        model = torch.nn.Module()
        model.experts = torch.nn.Module()
        experts = model.experts
        experts.quant_method = object.__new__(AscendFusedMoEMethod)
        experts.quant_method.quant_method = object.__new__(AscendW8A8MXFP8DynamicFusedMoEMethod)
        for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
            experts.register_parameter(name, torch.nn.Parameter(torch.ones(1)))

        with self.assertRaisesRegex(ValueError, "Layerwise reload cannot preserve"):
            _validate(model, "experts.w13_*")
        _validate(model, "experts.*")
