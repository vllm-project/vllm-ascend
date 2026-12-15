# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import torch
from vllm.config import CacheConfig, KVTransferConfig, set_current_vllm_config
from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache
from vllm.model_executor.models.extract_hidden_states import CacheOnlyAttentionLayer
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec

from tests.ut.kvpp_utils import (
    indexer_name,
    layer_name,
    make_attention_cache_case,
    make_dspark_kvpp_case,
    make_kvpp_config,
    make_kvpp_specs,
    make_layer_cache_configs,
)
from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.core import kv_cache_placement as placement


class TestKVPPLayout(TestCase):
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
                    self.assertEqual(plan.tensor_sizes, reverse.tensor_sizes)

    def test_mla_and_indexer_components_cover_one_contiguous_bundle(self):
        for packed, scale_dtype, sizes, layout, total in (
            (False, torch.float16, ((32, 16), (8, 4)), (((0, 96), (96, 48)), ((144, 24), (168, 12))), 180),
            (True, torch.float16, ((32,), (8, 4)), (((0, 96),), ((96, 24), (120, 12))), 132),
            (True, torch.float32, ((32,), (8, 8)), (((0, 96),), ((96, 24), (120, 24))), 144),
        ):
            with self.subTest(packed=packed, scale_dtype=scale_dtype):
                config, specs, layers = make_attention_cache_case(packed)
                config.compilation_config.static_forward_context = layers
                config.model_config.hf_text_config = SimpleNamespace(index_topk=2048)
                main, indexer = layer_name(9), indexer_name(9)
                pair = {main: specs[main], indexer: replace(specs[indexer], scale_dtype=scale_dtype)}
                actual = placement.build_kvpp_buffer_sizes(config, pair)
                self.assertEqual(actual, dict(zip(pair, sizes)))
                offsets, nbytes = placement.build_kvpp_layer_layout(tuple(pair), actual, 3)
                self.assertEqual(offsets, dict(zip(pair, layout)))
                self.assertEqual(nbytes, total)

    def test_mla_dimensions_follow_the_registered_layer_type(self):
        config, specs, layers = make_attention_cache_case(False)
        config.compilation_config.static_forward_context = layers
        config.cache_config = CacheConfig(block_size=16, cache_dtype="bfloat16")
        main = layer_name(9)
        spec = specs[main]
        with set_current_vllm_config(config):
            CacheOnlyAttentionLayer(1, spec.head_size, prefix="hidden")
            DeepseekV32IndexerCache(spec.head_size, spec.dtype, "indexer", config.cache_config)
        for name, expected in ((main, (8, 4)), ("hidden", (12, 12)), ("indexer", None)):
            with self.subTest(name=name):
                if expected is None:
                    with self.assertRaisesRegex(TypeError, "Unsupported KVPP attention layer: indexer"):
                        placement.get_kvpp_attention_kv_dims(config, name, spec)
                else:
                    self.assertEqual(placement.get_kvpp_attention_kv_dims(config, name, spec), expected)

    def test_quantized_mla_uses_recipe_and_unquantized_indexer_has_no_scale(self):
        config, specs, layers = make_attention_cache_case(False)
        config.compilation_config.static_forward_context = layers
        config.kv_transfer_config = KVTransferConfig(kv_connector="MooncakeConnectorV2", kv_role="kv_consumer")
        config.quant_config = Mock(enable_fa_quant=True)
        config.quant_config.get_kv_quant_split_factor.return_value = (2, 2)
        main, indexer = layer_name(9), indexer_name(9)
        pair = {
            main: replace(specs[main], head_size=16, dtype=torch.int8),
            indexer: replace(specs[indexer], dtype=torch.bfloat16, scale_dim=0, cache_sparse_li_c8=False),
        }
        self.assertEqual(placement.build_kvpp_buffer_sizes(config, pair), {main: (16, 16), indexer: (16,)})
        config.quant_config.get_kv_quant_split_factor.assert_called_once_with(main, [8, 4])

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
                    self.assertEqual(plan.tensor_sizes[name], (64, 64))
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
