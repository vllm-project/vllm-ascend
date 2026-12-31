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

    def test_aux_rebuild_native_apc_ownership_and_complete_tail_boundaries(self):
        from dataclasses import replace

        from vllm.v1.core.kv_cache_coordinator import get_kv_cache_coordinator
        from vllm.v1.core.kv_cache_utils import BlockHash

        from vllm_ascend.worker.v2.spec_decode.dflash.aux_consumer import (
            private_context_slots,
            validate_private_aux_groups,
        )

        layout = AttentionSpec(block_size=128, num_kv_heads=1, head_size=1, dtype=torch.bfloat16)
        policy = DFlashSlidingWindowManager.config(
            sliding_window=2048, num_speculative_tokens=7, num_lookahead_tokens=8
        )
        layers = {
            "target.0": FullAttentionManager.layer_config(layout),
            "draft.0": KVCacheLayerConfig(policy, layout, is_draft=True),
        }
        cfg = SimpleNamespace(
            model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen4_exp")),
            speculative_config=SimpleNamespace(method="dflash"),
        )
        aux = SimpleNamespace(enabled=True, schema=lambda: SimpleNamespace(window=2048))
        groups = MODULE.get_qwen4_target_and_draft_groups(
            cfg, layers, lambda _, values: [KVCacheGroup.from_layers(values)], aux_config=aux
        )
        self.assertTrue(groups[0].prefix_cacheable)
        self.assertTrue(groups[0].enable_kv_transfer)
        self.assertFalse(groups[1].prefix_cacheable)
        self.assertFalse(groups[1].enable_kv_transfer)
        self.assertEqual(groups[1].sliding_window_reach, 2048)
        self.assertEqual(policy.params.extra_retained_tokens, 0, "original policy must stay immutable")
        cache = KVCacheConfig(num_blocks=1024, kv_cache_tensors=[], kv_cache_groups=groups, needs_kv_cache_zeroing=True)
        validate_private_aux_groups(cache, {"draft.0"}, 2048)
        with self.assertRaisesRegex(ValueError, "unshared"):
            validate_private_aux_groups(
                replace(cache, kv_cache_groups=[groups[0], replace(groups[1], manager_config=policy)]),
                {"draft.0"},
                2048,
            )
        # Native old-policy negative control: at E % 128 == 127,
        # add_local_computed_blocks pads the first required import page null.
        # This proves the retained-row extension is necessary, not cosmetic.
        from vllm.v1.core.block_pool import BlockPool

        old_group = replace(groups[1], manager_config=policy)
        old = DFlashSlidingWindowManager(
            old_group,
            block_pool=BlockPool(num_gpu_blocks=128, enable_caching=True, hash_block_size=128),
            enable_caching=True,
            kv_cache_group_id=0,
            scheduler_block_size=128,
            max_admission_blocks_per_request=128,
        )
        old.add_local_computed_blocks("old", [], 16255, 0)
        old.allocate_new_blocks("old", 16264, 16256)
        first_column = (16255 - 2048) // 128
        self.assertTrue(old.req_to_blocks["old"][first_column].is_null)
        # The first held-token replay has computed COUNT E, target query at E,
        # and first draft anchor at E+1. Exercise both sides of page boundaries,
        # including the old 2047-retained policy's missing-leading-page case.
        for endpoint in (1, 127, 128, 16128, 16129, 16254, 16255):
            with self.subTest(endpoint=endpoint):
                coord = get_kv_cache_coordinator(
                    cache,
                    max_model_len=32768,
                    max_in_flight_tokens=1024,
                    enable_caching=True,
                    enable_kv_cache_events=False,
                    dcp_world_size=1,
                    scheduler_block_size=128,
                    hash_block_size=128,
                )
                hashes = [BlockHash(i.to_bytes(32, "little")) for i in range((endpoint + 127) // 128)]
                maps = []
                target_pages = []
                for number, request_id in enumerate(("first", "same-prefix")):
                    hits, local, _ = coord.find_longest_cache_hit(
                        hashes, endpoint // 128 * 128, num_request_tokens=endpoint + 1
                    )
                    self.assertFalse(hits[1], "noncacheable draft group must never acquire prefix-hit references")
                    if number and endpoint >= 128:
                        self.assertGreater(local, 0, "target APC must remain effective")
                    coord.allocate_new_computed_blocks(request_id, hits, local, endpoint - local, endpoint + 1)
                    coord.allocate_new_blocks(request_id, endpoint + 9, endpoint + 1)
                    target, draft = coord.single_type_managers
                    request = SimpleNamespace(
                        request_id=request_id,
                        block_hashes=hashes,
                        shared_prefix_boundary=0,
                        num_prompt_tokens=endpoint + 1,
                    )
                    coord.cache_blocks(request, endpoint)
                    draft_blocks = draft.req_to_blocks[request_id]
                    backed = [block for block in draft_blocks if not block.is_null]
                    self.assertTrue(all(block.ref_cnt == 1 and block.block_hash is None for block in backed))
                    recorded = set(draft.take_new_block_ids())
                    self.assertTrue({block.block_id for block in backed} <= recorded)
                    table = torch.tensor([[block.block_id for block in draft_blocks]])
                    speculator = SimpleNamespace(
                        device="cpu",
                        block_tables=SimpleNamespace(block_sizes=[128], input_block_tables=[table]),
                        draft_kv_cache_group_ids=[0],
                        attn_groups=[[SimpleNamespace(kernel_block_stride=1, kernel_block_size=128)]],
                    )
                    mapping = private_context_slots(speculator, 0, endpoint, 2048)[0]
                    self.assertEqual(mapping.numel(), min(endpoint, 2048))
                    self.assertTrue(torch.all(mapping >= 128), "global null block must never be imported into")
                    self.assertEqual(mapping.unique().numel(), mapping.numel())
                    maps.append(mapping)
                    target_pages.append(
                        {block.block_id for block in target.req_to_blocks[request_id] if not block.is_null}
                    )
                self.assertFalse(torch.isin(maps[0], maps[1]).any(), "two live requests must have disjoint draft rows")
                if endpoint >= 128:
                    self.assertTrue(target_pages[0] & target_pages[1], "same target prefix should remain shared")


if __name__ == "__main__":
    unittest.main()
