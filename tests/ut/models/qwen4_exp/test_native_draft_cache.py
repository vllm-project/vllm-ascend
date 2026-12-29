# SPDX-License-Identifier: Apache-2.0
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, KVCacheLayerConfig

SOURCE = Path(__file__).resolve().parents[4] / "vllm_ascend/models/qwen4_exp/draft_cache.py"
SPEC = importlib.util.spec_from_file_location("qwen4_native_private_drafts", SOURCE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class NativePrivateDraftTest(unittest.TestCase):
    def test_native_group_policies_flags_and_pp_empty_slots(self):
        layout = AttentionSpec(block_size=128, num_kv_heads=2, head_size=128, dtype=torch.bfloat16)
        manager = DFlashSlidingWindowManager.config(
            sliding_window=2048, num_speculative_tokens=7, num_lookahead_tokens=8
        )
        layers = {
            "target.0": FullAttentionManager.layer_config(layout),
            "draft.0": KVCacheLayerConfig(manager, layout, is_draft=True),
            "draft.1": KVCacheLayerConfig(manager, layout, is_draft=True),
        }
        config = SimpleNamespace(
            model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen4_exp")),
            speculative_config=SimpleNamespace(method="dflash"),
        )
        groups = MODULE.get_qwen4_private_draft_groups(
            config, layers, lambda _, values: [KVCacheGroup.from_layers(values)]
        )
        self.assertEqual(groups[1].manager_config, manager)
        self.assertIs(groups[1].kv_cache_specs["draft.0"], layout)
        cache = KVCacheConfig(num_blocks=12, kv_cache_tensors=[], kv_cache_groups=groups)
        self.assertEqual(cache.transfer_group_ids, (0,))
        # PP keeps empty group slots. Projection must preserve the private flag.
        projected = [group.for_layers({"target.0"}) for group in groups]
        self.assertEqual(projected[1].layer_names, [])
        self.assertFalse(projected[1].enable_kv_transfer)
        self.assertEqual(len(projected), len(groups))


if __name__ == "__main__":
    unittest.main()
