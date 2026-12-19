# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""CPU-safe coverage for QSA checkpoint layout and quant-mode helpers.

Pins the ModelSlim layer-prefix alias resolution (target vs MTP layers),
the recipe lookup across alias candidates and the indexer cache quant-mode
dispatch from the checkpoint dtype and packet width.
"""

import unittest

import torch

from vllm_ascend.models.qwen4_exp import qsa_quantization as qsa

_INDEXER_MXFP4_PACKET_BYTES = 128 // 2 + 128 // 32
_QUANT_BFLOAT16 = torch.tensor([], dtype=torch.bfloat16)


class TestModelSlimLayerPrefixes(unittest.TestCase):
    def test_text_layer_aliases_follow_hf_and_vllm_scopes(self):
        # "model." is the first alias; the other text prefixes follow in the
        # order of _TEXT_PREFIXES (the empty scope contributes no entry).
        self.assertEqual(
            qsa.modelslim_layer_prefixes("model.layers.0.self_attn"),
            (
                "model.layers.0.self_attn",
                "model.language_model.layers.0.self_attn",
                "language_model.model.layers.0.self_attn",
                "language_model.layers.0.self_attn",
            ),
        )

    def test_non_model_scopes_get_the_model_prefix_fallback(self):
        # Scopes that are not a text prefix resolve to (prefix, model.prefix).
        self.assertEqual(
            qsa.modelslim_layer_prefixes("vision.layers.0.proj"),
            ("vision.layers.0.proj", "model.vision.layers.0.proj"),
        )
        # A prefix without the "layers." separator keeps both candidates.
        self.assertEqual(
            qsa.modelslim_layer_prefixes("model.mtp.embed"),
            ("model.mtp.embed", "model.model.mtp.embed"),
        )

    def test_mtp_prefix_drops_the_model_scope(self):
        self.assertEqual(
            qsa.modelslim_layer_prefixes("model.mtp.layers.0.mlp"),
            ("model.mtp.layers.0.mlp", "mtp.layers.0.mlp"),
        )

    def test_alias_order_excludes_the_source_scope(self):
        for scope in qsa._TEXT_PREFIXES:
            with self.subTest(scope=scope):
                prefixes = qsa.modelslim_layer_prefixes(f"{scope}layers.1.attn")
                self.assertEqual(prefixes[0], f"{scope}layers.1.attn")
                # The other three text scopes complete the alias tuple.
                self.assertEqual(len(prefixes), 4)
                self.assertNotIn(f"{scope}layers.1.attn", prefixes[1:])


class TestModelSlimLayerRecipe(unittest.TestCase):
    def test_recipe_falls_back_through_the_alias_chain(self):
        prefix = "model.layers.0.self_attn"
        # Only the second alias carries the entry: the lookup still finds it.
        recipe = {"model.language_model.layers.0.self_attn.q_proj": "entry-b"}
        self.assertEqual(qsa.modelslim_layer_recipe(recipe, prefix, "q_proj"), "entry-b")

    def test_recipe_returns_none_without_any_alias(self):
        self.assertIsNone(
            qsa.modelslim_layer_recipe(
                {"model.layers.0.self_attn.o_proj": "entry"}, "model.layers.0.self_attn", "q_proj"
            )
        )

    def test_first_matching_alias_wins(self):
        prefix = "model.layers.0.self_attn"
        recipe = {
            f"{qsa._TEXT_PREFIXES[1]}layers.0.self_attn.k_proj": "alias-scope",
            f"{qsa._TEXT_PREFIXES[3]}layers.0.self_attn.k_proj": "later-alias",
        }
        self.assertEqual(qsa.modelslim_layer_recipe(recipe, prefix, "k_proj"), "alias-scope")


class TestIndexerQuantMode(unittest.TestCase):
    def test_int8_cache_maps_to_mode_two(self):
        self.assertEqual(qsa.indexer_quant_mode(torch.int8, _INDEXER_MXFP4_PACKET_BYTES), 2)
        # The dtype check wins over the packet width.
        self.assertEqual(qsa.indexer_quant_mode(torch.int8, 64), 2)

    def test_non_byte_caches_are_disabled(self):
        self.assertEqual(qsa.indexer_quant_mode(None, 64), 0)
        self.assertEqual(qsa.indexer_quant_mode(_QUANT_BFLOAT16, 64), 0)

    def test_uint8_packet_width_selects_the_quant_layout(self):
        self.assertEqual(qsa.indexer_quant_mode(torch.uint8, _INDEXER_MXFP4_PACKET_BYTES), 5)
        self.assertEqual(qsa.indexer_quant_mode(torch.uint8, 128 + 4), 1)

    def test_unexpected_packet_width_raises(self):
        with self.assertRaisesRegex(ValueError, "packet width 33"):
            qsa.indexer_quant_mode(torch.uint8, 33)


if __name__ == "__main__":
    unittest.main()