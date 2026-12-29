# SPDX-License-Identifier: Apache-2.0
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, KVCacheLayerConfig

SOURCE = Path(__file__).resolve().parents[4] / "vllm_ascend/models/qwen4_exp/draft_cache.py"
SPEC = importlib.util.spec_from_file_location("qwen4_native_private_drafts", SOURCE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class NativeDraftTransferPolicyTest(unittest.TestCase):
    def test_upstream_mtp_default_and_pp2_last_stage_match_both_dp2_consumers(self):
        layout = AttentionSpec(block_size=128, num_kv_heads=2, head_size=128, dtype=torch.bfloat16)
        target_first = "model.layers.0.self_attn"
        target_last = "model.layers.39.self_attn"
        draft_name = "mtp.layers.40.self_attn"
        layers = {
            target_first: FullAttentionManager.layer_config(layout),
            target_last: FullAttentionManager.layer_config(layout),
            draft_name: FullAttentionManager.layer_config(layout),
        }
        from dataclasses import replace

        layers[draft_name] = replace(layers[draft_name], is_draft=True)
        config = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type="qwen4_exp"), supports_kv_cache_grouping=False
            ),
            speculative_config=SimpleNamespace(method="mtp"),
            scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
            attention_config=SimpleNamespace(hisparse_config=None),
            parallel_config=SimpleNamespace(pipeline_parallel_size=2, data_parallel_size=1, data_parallel_index=0),
        )
        native = DefaultKVCacheConfigBuilder()
        original = native.get_kv_cache_groups(config, {draft_name: layers[draft_name]})
        self.assertTrue(original[0].enable_kv_transfer)
        groups = MODULE.get_qwen4_target_and_draft_groups(config, layers, native.get_kv_cache_groups)
        p0 = [group.for_layers({target_first}) for group in groups]
        p1 = [group.for_layers({target_last, draft_name}) for group in groups]
        self.assertEqual(p0[-1].layer_names, [])
        self.assertEqual(p1[-1].layer_names, [draft_name])
        self.assertTrue(p1[-1].enable_kv_transfer)
        for dp_rank in (0, 1):
            with self.subTest(dp_rank=dp_rank):
                d_config = SimpleNamespace(**vars(config))
                d_config.parallel_config = SimpleNamespace(
                    pipeline_parallel_size=1, data_parallel_size=2, data_parallel_index=dp_rank
                )
                d = MODULE.get_qwen4_target_and_draft_groups(d_config, layers, native.get_kv_cache_groups)
                cache = KVCacheConfig(num_blocks=12, kv_cache_tensors=[], kv_cache_groups=d)
                self.assertIn(len(groups) - 1, cache.transfer_group_ids)
                p_names = {name for group in p0 + p1 if group.enable_kv_transfer for name in group.layer_names}
                d_names = {name for group in d if group.enable_kv_transfer for name in group.layer_names}
                self.assertEqual(p_names, d_names)
                self.assertEqual(p1[-1].kv_cache_specs[draft_name], d[-1].kv_cache_specs[draft_name])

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
        groups = MODULE.get_qwen4_target_and_draft_groups(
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
