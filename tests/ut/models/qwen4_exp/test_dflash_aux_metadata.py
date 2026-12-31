# SPDX-License-Identifier: Apache-2.0
"""Metadata hypotheses use existing DFlash2 loader/tap contracts unchanged."""

import unittest
from types import SimpleNamespace

from transformers import AutoConfig
from vllm.config.speculative import SpeculativeConfig
from vllm.models.qwen4_exp.common.hyperconnection import resolve_aux_hidden_state_source
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import get_eagle3_aux_layers_from_config


class DFlashAuxMetadataTest(unittest.TestCase):
    def config(self, source=None):
        config = AutoConfig.for_model(
            "qwen3",
            architectures=["DFlash2DraftModel"],
            hidden_size=2048,
            dflash_config={"target_layer_ids": [19, 23, 27, 31, 35], "selector_top_k": 16, "block_size": 8},
        )
        if source is not None:
            config.aux_hidden_state = source
        return config

    def test_both_explicit_hypotheses_preserve_loader_architecture_and_tap_ids(self):
        for source in ("hc_mean", "hc_mix"):
            config = SpeculativeConfig.hf_config_override(self.config(source))
            spec = SimpleNamespace(method="dflash", draft_model_config=SimpleNamespace(hf_config=config))
            self.assertEqual(config.architectures, ["DFlash2DraftModel"])
            self.assertEqual(resolve_aux_hidden_state_source(spec), source)
            self.assertEqual(get_eagle3_aux_layers_from_config(spec), (20, 24, 28, 32, 36))
            self.assertEqual(config.dflash_config["target_layer_ids"], [19, 23, 27, 31, 35])

    def test_missing_training_metadata_is_not_guessed(self):
        spec = SimpleNamespace(method="dflash", draft_model_config=SimpleNamespace(hf_config=self.config()))
        with self.assertRaisesRegex(ValueError, "aux_hidden_state"):
            resolve_aux_hidden_state_source(spec)

    def test_hcmix_shorthand_is_not_a_valid_interface_value(self):
        spec = SimpleNamespace(method="dflash", draft_model_config=SimpleNamespace(hf_config=self.config("hcmix")))
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            resolve_aux_hidden_state_source(spec)


if __name__ == "__main__":
    unittest.main()
