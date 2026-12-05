# SPDX-License-Identifier: Apache-2.0
from unittest import TestCase

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.v1_rewrite.config import resolve_config

from .fixtures import engine_config, make_cache


class TestPoolConfig(TestCase):
    def test_disaggregated_tp_uses_peer_role_and_only_splits_dense_whole_blocks(self):
        cache = make_cache()
        config = engine_config("kv_consumer", tp=2, prefill_tp_size=4, decode_tp_size=2, load_async=True)
        resolved = resolve_config(config, cache)
        self.assertEqual(resolved["peer_tp"], 4)
        self.assertTrue(resolved["load_async"])
        self.assertFalse(resolved["enable_lookup"] or resolved["can_store"])
        config.kv_transfer_config.kv_connector_extra_config["use_layerwise"] = True
        with self.assertRaisesRegex(ValueError, "whole-block"):
            resolve_config(config, cache)
        config.kv_transfer_config.kv_role = "kv_producer"
        resolved = resolve_config(config, cache)
        self.assertEqual(resolved["peer_tp"], 2)
        self.assertTrue(resolved["enable_lookup"] and resolved["can_store"])
        self.assertFalse(resolved["load_async"])
        self.assertEqual(resolved["prefetch_layers"], 2)
