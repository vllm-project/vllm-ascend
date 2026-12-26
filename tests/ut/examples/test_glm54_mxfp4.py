# SPDX-License-Identifier: Apache-2.0
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from examples.quantization.glm54_mxfp4.preflight import check

PREFIX = "model.language_model.layers.3."
EXPERT = PREFIX + "mlp.experts.0.gate_proj"
SHARED = PREFIX + "mlp.shared_experts.down_proj"


class TestGlmMXFP4Preflight(unittest.TestCase):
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
