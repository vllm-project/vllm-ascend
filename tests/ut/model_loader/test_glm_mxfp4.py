# SPDX-License-Identifier: Apache-2.0

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from safetensors.torch import save_file
from vllm.config.load import LoadConfig
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.model_executor.model_loader import get_model_loader

from vllm_ascend.model_loader.glm_mxfp4 import adapt_weights
from vllm_ascend.models.config import apply_model_overrides
from vllm_ascend.quantization.configs import GlmMXFP4Config
from vllm_ascend.quantization.glm_mxfp4 import GLM_MXFP4, modelslim_description

PREFIX = "model.language_model.layers.3."
EXPERT = PREFIX + "mlp.experts.0.gate_proj"
SHARED = PREFIX + "mlp.shared_experts.down_proj"
KV = PREFIX + "self_attn.kv_b_proj"


class TestMixedPrecision(unittest.TestCase):
    def test_checkpoint_selection(self):
        select = GlmMXFP4Config.override_quantization_method
        config = {"quant_method": "mxfp4", "fp8_channelwise_layers": [SHARED]}
        glm = SimpleNamespace(model_type="glm_loop")
        self.assertEqual(select(config, None, glm), "glm54_mxfp4")
        self.assertIsNone(select(config, None, SimpleNamespace(model_type="gpt_oss")))
        self.assertIsNone(select({"quant_method": "mxfp4"}, None, glm))
        self.assertIsNone(select(dict(config, quant_method="mxfp8"), None, glm))
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            select(config, "awq", glm)
        with self.assertRaisesRegex(ValueError, "ignored"):
            modelslim_description(dict(config, ignore=None))

    def test_auto_load_real_shards(self):
        metadata = {"quant_method": "mxfp4", "fp8_channelwise_layers": [SHARED, KV]}
        method = GlmMXFP4Config.override_quantization_method(metadata, None, SimpleNamespace(model_type="glm_loop"))
        self.assertIs(get_quantization_config(method), GlmMXFP4Config)
        self.assertEqual(get_quantization_config(method).from_config(metadata).get_name(), "ascend")
        with TemporaryDirectory() as root:
            raw = torch.tensor([[0x31, 0x82]], dtype=torch.uint8)
            fp8 = torch.tensor([[1.0, -2.0]]).to(torch.float8_e4m3fn)
            save_file({KV + ".weight_scale": torch.tensor([[0.5]])}, Path(root) / "a.safetensors")
            save_file({KV + ".weight": fp8, EXPERT + ".weight": raw}, Path(root) / "b.safetensors")
            model = SimpleNamespace(quantization=method, model=root, revision=None)
            config = SimpleNamespace(model_config=model, cache_config=None, load_config=LoadConfig())
            apply_model_overrides(config)
            loader = get_model_loader(config.load_config)
            out = dict(loader.get_all_weights(model, torch.nn.Module()))
            self.assertEqual(set(out), {KV + ".weight", EXPERT + ".weight"})
            torch.testing.assert_close(out[KV + ".weight"], torch.tensor([[0.5, -1.0]], dtype=torch.bfloat16))
            torch.testing.assert_close(out[EXPERT + ".weight"], raw)

    def test_loader_selection(self):
        for quant, load_format, expected in (
            (GLM_MXFP4, "safetensors", GLM_MXFP4),
            (GLM_MXFP4, "hf", GLM_MXFP4),
            (GLM_MXFP4, "dummy", "dummy"),
            ("mxfp4", "auto", "auto"),
            ("mxfp8", "safetensors", "safetensors"),
            (None, "auto", "auto"),
        ):
            with self.subTest(quant=quant, load_format=load_format):
                config = SimpleNamespace(
                    model_config=SimpleNamespace(quantization=quant),
                    cache_config=None,
                    load_config=LoadConfig(load_format=load_format),
                )
                apply_model_overrides(config)
                apply_model_overrides(config)
                self.assertEqual(config.load_config.load_format, expected)
        config = SimpleNamespace(
            model_config=SimpleNamespace(quantization=GLM_MXFP4),
            cache_config=None,
            load_config=LoadConfig(load_format="pt"),
        )
        with self.assertRaisesRegex(ValueError, "requires safetensors"):
            apply_model_overrides(config)

    def test_experts_are_distinct_from_shared_linears(self):
        config = {"quant_method": "mxfp4", "fp8_channelwise_layers": [SHARED, KV], "ignore": ["lm_head"]}
        plan = modelslim_description(config)
        self.assertEqual(plan[SHARED + ".weight"], "W8A8FP8_DYNAMIC")
        self.assertEqual(plan[EXPERT + ".weight"], "W4A8_MXFP")
        self.assertEqual(plan[KV + ".weight"], "FLOAT")
        self.assertEqual(plan["lm_head.weight"], "FLOAT")
        for invalid in ([EXPERT, SHARED], ["lm_head", SHARED], [], [KV]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                modelslim_description(dict(config, fp8_channelwise_layers=invalid))

    def test_bit_preserving_load_and_out_of_order_pairs(self):
        raw = torch.tensor([0, 117, 127, 128, 254], dtype=torch.uint8)
        fp8 = torch.tensor([[1.0, -2.0], [3.0, 4.0]]).to(torch.float8_e4m3fn)
        scale = torch.tensor([[0.25], [2.0]])
        weights = [
            (KV + ".weight_scale", scale),
            (EXPERT + ".weight_scale", raw.view(torch.float8_e8m0fnu)),
            (SHARED + ".weight", fp8),
            (SHARED + ".weight_scale", scale),
            (KV + ".weight", fp8),
        ]
        out = dict(adapt_weights(weights))
        torch.testing.assert_close(out[KV + ".weight"], torch.tensor([[0.25, -0.5], [6.0, 8.0]], dtype=torch.bfloat16))
        self.assertNotIn(KV + ".weight_scale", out)
        self.assertIs(out[SHARED + ".weight"], fp8)
        torch.testing.assert_close(out[EXPERT + ".weight_scale"], raw)

    def test_invalid_shapes_and_incomplete_pairs(self):
        weight = (KV + ".weight", torch.ones(2, 4).to(torch.float8_e4m3fn))
        for invalid in (
            [weight],
            [weight, weight],
            [weight, (KV + ".weight_scale", torch.ones(1, 2))],
            [(EXPERT + ".weight_scale", torch.tensor([0.5]))],
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                list(adapt_weights(invalid))


if __name__ == "__main__":
    unittest.main()
