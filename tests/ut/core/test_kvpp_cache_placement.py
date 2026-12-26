# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest import TestCase
from unittest.mock import patch

import torch
import vllm.envs as vllm_envs
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from tests.ut.kvpp_utils import (
    indexer_name,
    layer_name,
    make_cache_config,
    make_dspark_kvpp_case,
    make_kvpp_config,
    make_kvpp_specs,
    make_layer_cache_configs,
)
from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.core import kv_cache_placement as placement
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder


class TestKVPPLayout(TestCase):
    @patch.object(vllm_envs, "VLLM_KV_CACHE_LAYOUT", None)
    def test_kvpp_filters_block_outermost_layouts_only_when_active(self):
        builder = AscendKVCacheConfigBuilder()
        block_first = [KVCacheLayout.BLHNC, KVCacheLayout.BLNHC, KVCacheLayout.BHLNC]
        layer_first = [KVCacheLayout.LBHNC, KVCacheLayout.LBNHC]
        candidates = block_first + layer_first
        config = make_kvpp_config()
        self.assertEqual(builder.filter_kv_cache_layouts(config, candidates, ()), layer_first)
        with self.assertRaisesRegex(ValueError, "KVPP requires a layer-outermost"):
            builder.filter_kv_cache_layouts(config, block_first, ())

        config.additional_config["enable_kvpp"] = False
        self.assertEqual(builder.filter_kv_cache_layouts(config, candidates, ()), candidates)
        self.assertEqual(builder.filter_kv_cache_layouts(make_kvpp_config(tp=1), candidates, ()), candidates)

    def test_kvpp_rejects_requested_and_preselected_block_outermost_layouts(self):
        config = make_kvpp_config()
        specs = make_kvpp_specs()
        plan = placement.create_kvpp_cache_allocation_plan(config, make_layer_cache_configs(specs), 0)
        cache = make_cache_config(specs)
        for layout in (KVCacheLayout.BLHNC, KVCacheLayout.BLNHC, KVCacheLayout.BHLNC):
            with self.subTest(layout=layout):
                error = f"KVPP does not support block-outermost KV cache layout {layout.name}"
                with (
                    patch.object(vllm_envs, "VLLM_KV_CACHE_LAYOUT", layout.name),
                    self.assertRaisesRegex(ValueError, error),
                ):
                    AscendKVCacheConfigBuilder().filter_kv_cache_layouts(config, [layout, KVCacheLayout.LBNHC], ())
                cache.kv_cache_layout = layout.name
                with self.assertRaisesRegex(ValueError, error):
                    placement.apply_kvpp_kv_cache_plan(cache, plan)

    def test_owner_order_is_stable_across_ranks_and_registration_order(self):
        for tp, pcp, owners in (
            (3, 1, [0, 0, 0, 1, 1, 1, 2, 2]),
            (10, 1, list(range(8))),
            (2, 2, [0, 0, 1, 1, 2, 2, 3, 3]),
            (1, 2, [0] * 4 + [1] * 4),
        ):
            expected = {layer_name(i): owner for i, owner in enumerate(owners, 9)}
            expected[indexer_name(11)] = owners[2]
            for mtp in (False, True):
                with self.subTest(tp=tp, pcp=pcp, mtp=mtp):
                    config, specs = make_kvpp_config(tp, pcp), make_kvpp_specs()
                    if not mtp:
                        del specs[layer_name(17)]
                        config.speculative_config = None
                        placement.register_kvpp_draft_layers(config, None, specs, is_last_pp_rank=True)
                        self.assertEqual(placement.find_draft_layers(config, specs), set())
                    KVPPConfig.from_vllm_config(config).validate(config)
                    plan = placement.create_kvpp_cache_allocation_plan(config, make_layer_cache_configs(specs), 0)
                    reverse = placement.create_kvpp_cache_allocation_plan(
                        config, make_layer_cache_configs(dict(reversed(list(specs.items())))), 1
                    )
                    self.assertEqual(plan.layer_owner_ranks, expected)
                    self.assertEqual(list(plan.layer_owner_ranks.items()), list(reverse.layer_owner_ranks.items()))
                    self.assertEqual(list(plan.layer_bundles.items()), list(reverse.layer_bundles.items()))
                    self.assertEqual(list(plan.layer_bundles), [layer_name(i) for i in range(9, 18 if mtp else 17)])
                    self.assertEqual(plan.layer_bundles[layer_name(11)], (layer_name(11), indexer_name(11)))
                    self.assertEqual(plan.logical_cache_spec, specs)
                    self.assertEqual(reverse.logical_cache_spec, specs)

    def test_physical_budget_counts_whole_blocks_only(self):
        for tp, rank, cost in ((3, 0, 404), (3, 1, 392), (3, 2, 328), (10, 9, 248)):
            plan = placement.create_kvpp_cache_allocation_plan(
                make_kvpp_config(tp), make_layer_cache_configs(make_kvpp_specs()), rank
            )
            for available, blocks in ((0, 0), (cost - 1, 0), (cost, 1), (3 * cost - 1, 2), (3 * cost, 3)):
                with self.subTest(tp=tp, rank=rank, available=available):
                    self.assertEqual(plan.get_num_blocks(available), blocks)

    def test_incompatible_groups_rejected_before_allocation(self):
        for invalid in (
            SlidingWindowManager.layer_config(
                AttentionSpec(block_size=2, num_kv_heads=2, head_size=8, dtype=torch.float16),
                sliding_window=4,
            ),
            FullAttentionManager.layer_config(replace(make_kvpp_specs()[layer_name(17)], block_size=4)),
        ):
            with self.subTest(invalid=invalid):
                configs = make_layer_cache_configs(make_kvpp_specs())
                configs[layer_name(17)] = invalid
                with self.assertRaisesRegex(ValueError, "one full-attention cache group"):
                    placement.create_kvpp_cache_allocation_plan(make_kvpp_config(), configs, 0)

    def test_no_scratch_without_target_layers(self):
        for draft, cost in (("none", 0), ("mtp", 96), ("dspark", 384)):
            with self.subTest(draft=draft):
                if draft == "dspark":
                    config, specs, names = make_dspark_kvpp_case()
                else:
                    config, specs = make_kvpp_config(), make_kvpp_specs()
                    names = (layer_name(17),) if draft == "mtp" else ()
                plan = placement.create_kvpp_cache_allocation_plan(
                    config, make_layer_cache_configs({name: specs[name] for name in names}), 1
                )
                self.assertEqual(plan.layer_owner_ranks, {})
                self.assertEqual(plan.get_num_blocks(3 * cost if cost else 288), 3 if cost else 0)

    def test_dspark_charges_every_rank_for_persistent_drafts(self):
        config, specs, drafts = make_dspark_kvpp_case()
        targets = {name: spec for name, spec in specs.items() if name not in drafts}
        reference = placement.create_kvpp_cache_allocation_plan(config, make_layer_cache_configs(targets), 0)
        for rank, target_cost in enumerate((308, 296, 232)):
            with self.subTest(rank=rank):
                ordered = specs if rank == 0 else dict(reversed(list(specs.items())))
                plan = placement.create_kvpp_cache_allocation_plan(config, make_layer_cache_configs(ordered), rank)
                self.assertEqual(list(plan.layer_owner_ranks.items()), list(reference.layer_owner_ranks.items()))
                self.assertEqual(list(plan.layer_bundles), [*reference.layer_bundles, *drafts])
                for name in drafts:
                    self.assertEqual(plan.layer_bundles[name], (name,))
                    self.assertEqual(plan.logical_cache_spec[name].page_size_bytes, 128)
                cost = target_cost + 3 * 128
                self.assertEqual(plan.get_num_blocks(cost - 1), 0)
                self.assertEqual(plan.get_num_blocks(3 * cost), 3)

    def test_draft_registration_respects_loader_names_and_pipeline_stage(self):
        for method in ("mtp", "dspark"):
            with self.subTest(method=method):
                config, specs, drafts = make_dspark_kvpp_case(
                    draft_names=("draft.layers.9.attn", "draft.layers.103.attn", "draft.cache")
                )
                config.speculative_config.method = method
                del config.model_config.hf_config.num_nextn_predict_layers
                config.compilation_config.static_forward_context = {name: SimpleNamespace() for name in specs}
                with self.assertRaisesRegex(ValueError, "has not been initialized"):
                    placement.find_draft_layers(config, specs)
                runner = SimpleNamespace()
                with self.assertRaisesRegex(ValueError, "loaded proposer"):
                    placement.register_kvpp_draft_layers(config, runner, specs, is_last_pp_rank=True)
                placement.register_kvpp_draft_layers(config, runner, specs, is_last_pp_rank=False)
                self.assertEqual(placement.find_draft_layers(config, specs), set())
                runner.speculator = SimpleNamespace(draft_attn_layer_names=set(drafts) | {"draft.on_another_stage"})
                placement.register_kvpp_draft_layers(config, runner, specs, is_last_pp_rank=True)
                self.assertEqual(placement.find_draft_layers(config, specs), set(drafts))
                self.assertEqual(placement.find_draft_layers(config, [layer_name(16), drafts[-1]]), {drafts[-1]})
                plan = placement.create_kvpp_cache_allocation_plan(config, make_layer_cache_configs(specs), 1)
                self.assertEqual(set(plan.layer_owner_ranks), set(specs) - set(drafts))
                for name in (layer_name(9), *drafts):
                    self.assertEqual(plan.layer_bundles[name], (name,))

    def test_cross_model_alias_rejected_before_marking(self):
        for via_runner in (False, True):
            with self.subTest(via_runner=via_runner):
                config, specs, drafts = make_dspark_kvpp_case()
                alias = "draft.shared.attn"
                runner = SimpleNamespace(speculator=SimpleNamespace(draft_attn_layer_names=set(drafts) | {alias}))
                context = config.compilation_config.static_forward_context
                context[alias] = SimpleNamespace()
                if via_runner:
                    runner.shared_kv_cache_layers = {alias: layer_name(9)}
                else:
                    context[alias].kv_sharing_target_layer_name = layer_name(9)
                placement.register_kvpp_draft_layers(config, runner, specs, is_last_pp_rank=False)
                with self.assertRaisesRegex(ValueError, "sharing target KV caches"):
                    placement.register_kvpp_draft_layers(config, runner, specs, is_last_pp_rank=True)
                self.assertEqual(placement.find_draft_layers(config, specs), set())

    def test_apply_kvpp_kv_cache_plan_builds_single_backing_descriptors(self):
        for kvpp_rank in (0, 1, 2):
            for with_dspark in (False, True):
                with self.subTest(kvpp_rank=kvpp_rank, with_dspark=with_dspark):
                    if with_dspark:
                        config, specs, drafts = make_dspark_kvpp_case(tp=3)
                    else:
                        config = make_kvpp_config(tp=3)
                        specs = make_kvpp_specs()
                        drafts = ()

                    num_blocks = 3
                    cache_config = make_cache_config(specs, num_blocks=num_blocks)
                    original_tensors = list(cache_config.kv_cache_tensors)
                    plan = placement.create_kvpp_cache_allocation_plan(
                        config, make_layer_cache_configs(specs), kvpp_rank=kvpp_rank
                    )
                    worker_config = placement.apply_kvpp_kv_cache_plan(cache_config, plan)

                    self.assertEqual(cache_config.kv_cache_tensors, original_tensors)
                    self.assertIsNone(placement.get_kvpp_allocation_plan(cache_config))
                    self.assertIs(placement.get_kvpp_allocation_plan(worker_config), plan)

                    descriptors = worker_config.kv_cache_tensors
                    self.assertEqual(len(descriptors), len(specs))
                    backing_sizes = {tensor.size for tensor in descriptors}
                    self.assertEqual(len(backing_sizes), 1)
                    backing_size = backing_sizes.pop()
                    self.assertEqual(plan.get_num_blocks(backing_size), num_blocks)
                    self.assertEqual(plan.get_num_blocks(backing_size - 1), num_blocks - 1)

                    by_layer: dict[str, Any] = {}
                    for tensor in descriptors:
                        self.assertEqual(len(tensor.layers), 1)
                        self.assertEqual(tensor.layer_stride, num_blocks * specs[tensor.layers[0]].page_size_bytes)
                        self.assertEqual(tensor.block_stride, specs[tensor.layers[0]].page_size_bytes)
                        self.assertGreaterEqual(tensor.offset, 0)
                        self.assertLessEqual(tensor.offset + num_blocks * tensor.block_stride, backing_size)
                        by_layer[tensor.layers[0]] = tensor

                    persistent_ranges = []
                    foreign_bundle_starts = []
                    for bundle_name, bundle in plan.layer_bundles.items():
                        expected_offset = by_layer[bundle[0]].offset
                        for entry_name in bundle:
                            tensor = by_layer[entry_name]
                            self.assertEqual(tensor.offset, expected_offset)
                            expected_offset += num_blocks * specs[entry_name].page_size_bytes
                        owner = plan.layer_owner_ranks.get(bundle_name)
                        bundle_end = expected_offset
                        if owner is None or owner == kvpp_rank:
                            persistent_ranges.append((by_layer[bundle[0]].offset, bundle_end, bundle_name))
                        else:
                            foreign_bundle_starts.append(by_layer[bundle[0]].offset)

                    persistent_ranges.sort()
                    for (_, prev_end, _), (next_start, _, _) in zip(persistent_ranges, persistent_ranges[1:]):
                        self.assertLessEqual(prev_end, next_start)
                    self.assertLessEqual(len(set(foreign_bundle_starts)), placement.KVPP_SCRATCH_BUFFER_COUNT)
                    if persistent_ranges:
                        self.assertEqual(persistent_ranges[0][0], 0)
                    if persistent_ranges and foreign_bundle_starts:
                        self.assertLessEqual(persistent_ranges[-1][1], min(foreign_bundle_starts))
                    for name in drafts:
                        self.assertNotIn(name, plan.layer_owner_ranks)
