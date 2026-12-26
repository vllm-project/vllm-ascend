# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, KVCacheGroupRole, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.ascend_config import dflash_mxfp8_decode_enabled
from vllm_ascend.core.dflash_decode import compact_decode_groups


class TestDFlashDecode(unittest.TestCase):
    def setUp(self):
        self.config = SimpleNamespace(
            additional_config={"enable_dflash_mxfp8_decode": True},
            model_config=SimpleNamespace(max_model_len=131072),
            max_in_flight_tokens=300,
            speculative_config=SimpleNamespace(method="dflash"),
            kv_transfer_config=SimpleNamespace(
                kv_connector="MooncakeConnectorV2", is_kv_producer=False, is_kv_consumer=True
            ),
            parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
            cache_config=SimpleNamespace(
                cache_dtype="mxfp8",
                enable_prefix_caching=False,
                get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBHNC,
            ),
        )
        target = AttentionSpec(
            block_size=1024,
            num_kv_heads=1,
            head_size=256,
            dtype=torch.float8_e4m3fn,
            state_content_bytes=528,
            page_size_padded=3145728,
        )
        draft = AttentionSpec(
            block_size=1024, num_kv_heads=4, head_size=128, dtype=torch.bfloat16, page_size_padded=3145728
        )
        state = MambaSpec(block_size=1024, shapes=((573440,),), dtypes=(torch.bfloat16,), page_size_padded=3145728)
        full = {
            "target": FullAttentionManager.layer_config(target),
            "draft": replace(FullAttentionManager.layer_config(draft), is_draft=True),
        }
        sw = {
            "window": replace(
                DFlashSlidingWindowManager.layer_config(replace(draft, block_size=128), sliding_window=4096),
                is_draft=True,
            )
        }
        recurrent = {"state": MambaManager.layer_config(state, num_speculative_blocks=5)}
        self.layers = full | sw | recurrent
        self.groups = [KVCacheGroup.from_layers(bucket) for bucket in (full, sw, recurrent)]

    @patch("vllm_ascend.ascend_config.is_950", return_value=True)
    def test_only_opted_in_decode_consumers(self, _device):
        cfg = self.config
        self.assertTrue(dflash_mxfp8_decode_enabled(cfg))
        for obj, key, value in (
            (cfg, "additional_config", {}),
            (cfg, "cache_config", None),
            (cfg, "cache_config", SimpleNamespace(cache_dtype="mxfp8")),
            (cfg, "kv_transfer_config", None),
            (cfg.speculative_config, "method", "mtp"),
            (cfg.kv_transfer_config, "is_kv_producer", True),
            (cfg.cache_config, "enable_prefix_caching", True),
            (cfg.cache_config, "cache_dtype", "auto"),
        ):
            with self.subTest(key=key), patch.object(obj, key, value):
                self.assertFalse(dflash_mxfp8_decode_enabled(cfg))

    def test_derive_pitch_and_preserve_manager_policy(self):
        groups = compact_decode_groups(self.config, self.layers, self.groups)
        self.assertEqual([g.block_size for g in groups], [2560, 640, 640, 1024])
        self.assertEqual({g.page_size_bytes for g in groups}, {1351680})
        self.assertEqual([g.layer_names for g in groups], [["target"], ["draft"], ["window"], ["state"]])
        self.assertIs(groups[-1].manager_config, self.groups[-1].manager_config)
        self.assertEqual(self.groups[0].layer_names, ["target", "draft"])
        # A smaller recurrent state fits four packets per page instead of five.
        state = replace(self.layers["state"].spec, shapes=((500000,),))
        other = [*self.groups[:-1], replace(self.groups[-1], kv_cache_specs={"state": state})]
        planned = compact_decode_groups(self.config, self.layers, other)
        self.assertEqual([g.block_size for g in planned], [2048, 512, 512, 1024])

    def test_smaller_pages_can_cost_more_per_request(self):
        # Both full-attention layers fit a single state-sized page each.
        # Repacking splits them and shortens the draft span to 640 tokens.
        layers = {}
        for name, layer in self.layers.items():
            spec = replace(layer.spec, page_size_padded=1146880)
            if layer.is_draft:
                spec = replace(spec, num_kv_heads=1)
            layers[name] = replace(layer, spec=spec)
        groups = [KVCacheGroup.from_layers({n: layers[n] for n in g.layer_names}) for g in self.groups]
        self.assertIs(compact_decode_groups(self.config, layers, groups), groups)

    def test_fallback_does_not_partially_repack(self):
        for groups in (
            self.groups[:-1],
            [*self.groups[:-1], replace(self.groups[-1], host_resident=True)],
            [replace(self.groups[0], role=KVCacheGroupRole.HISPARSE_INDEXER), *self.groups[1:]],
        ):
            self.assertIs(compact_decode_groups(self.config, self.layers, groups), groups)
        if hasattr(self.groups[0], "unprojected_specs"):
            projected = replace(self.groups[0], unprojected_specs=tuple(self.groups[0].kv_cache_specs.values()))
            groups = [projected, *self.groups[1:]]
            self.assertIs(compact_decode_groups(self.config, self.layers, groups), groups)
        self.config.parallel_config.decode_context_parallel_size = 2
        self.assertIs(compact_decode_groups(self.config, self.layers, self.groups), self.groups)
