# SPDX-License-Identifier: Apache-2.0
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from examples.quantization.glm54_mxfp4.glm54_mxfp4.format import adapt_weights, modelslim_description
from examples.quantization.glm54_mxfp4.glm54_mxfp4.plugin import GlmMXFP4Config
from examples.quantization.glm54_mxfp4.glm54_mxfp4.preflight import check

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

    def test_split_shards_and_metadata_only(self):
        config = {
            "model_type": "glm_loop",
            "text_config": {
                "first_k_dense_replace": 3,
                "num_hidden_layers": 4,
                "n_routed_experts": 1,
                "hidden_size": 64,
                "moe_intermediate_size": 32,
            },
            "quantization_config": {"quant_method": "mxfp4", "fp8_channelwise_layers": [SHARED]},
        }
        weights = {SHARED + ".weight": torch.zeros(64, 32, dtype=torch.float8_e4m3fn)}
        scales = {SHARED + ".weight_scale": torch.ones(64, 1)}
        for proj, n, k in (("gate_proj", 32, 64), ("up_proj", 32, 64), ("down_proj", 64, 32)):
            prefix = PREFIX + "mlp.experts.0." + proj
            weights[prefix + ".weight"] = torch.zeros(n, k // 2, dtype=torch.uint8)
            scales[prefix + ".weight_scale"] = torch.full((n, k // 32), 127, dtype=torch.uint8)
        shards = {"a.safetensors": weights, "b.safetensors": scales}
        index = {key: name for name, tensors in shards.items() for key in tensors}
        with TemporaryDirectory() as dest:
            root = Path(dest)
            (root / "config.json").write_text(json.dumps(config))
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
            check(root, metadata_only=True)
            with self.assertRaises(FileNotFoundError):
                check(root, metadata_only=False)
            for name, tensors in shards.items():
                save_file(tensors, root / name)
            check(root, metadata_only=False)
            scales[EXPERT + ".weight_scale"] = torch.ones(32, 1, dtype=torch.uint8)
            save_file(scales, root / "b.safetensors")
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                check(root, metadata_only=False)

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
