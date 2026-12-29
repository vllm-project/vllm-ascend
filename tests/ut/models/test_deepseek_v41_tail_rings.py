# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU layout contracts for tail-ring compact_circular_kv on DeepSeek V4.1."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch

from tests.deepseek_v41_utils import allocate_cache_views, gather_cache_rows, scatter_cache
from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.ascend_config import AscendConfig, SparseKVOffloadConfig
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.core.kv_cache_interface import AscendCircularBufferSpec
from vllm_ascend.models.deepseek_v41 import cache_config as v41_cache
from vllm_ascend.models.deepseek_v41.calibration import C2Calibration

A5_PACKED = "vllm_ascend.models.deepseek_v41.cache_config.uses_a5_packed_cache"
LONG = "long_kv_cache"
INDEX = "indexer.k_cache"
FOLDED = "indexer.k_cache_folded"
RING = "compressor.state_cache"
KV_SOURCE_LAYERS = (2, 8, 14, 20)
TARGET_LAYERS = 40


def make_runtime(additional_config=None):
    return SimpleNamespace(
        additional_config=dict(additional_config or {}),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="deepseek_v41"),
            hf_text_config=SimpleNamespace(model_type="deepseek_v41"),
            supports_kv_cache_grouping=False,
            enforce_eager=True,
            original_max_model_len=16,
            max_model_len=16,
        ),
        cache_config=SimpleNamespace(
            block_size=128,
            enable_prefix_caching=False,
            cache_dtype="auto",
            kv_offloading_size=None,
            kv_offloading_backend="native",
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
            enable_extensible_kv_cache=False,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False, max_num_batched_tokens=8),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
        speculative_config=None,
        kv_transfer_config=None,
        kv_events_config=SimpleNamespace(enable_kv_cache_events=False),
        compilation_config=SimpleNamespace(static_forward_context={}),
        max_in_flight_tokens=16,
    )


def build_specs(drafts=3):
    specs = {}
    for layer in range(TARGET_LAYERS):
        stem = f"model.layers.{layer}.self_attn"
        specs[f"{stem}.swa_cache"] = v41_cache.make_swa_cache_spec(
            block_size=128,
            window_size=128,
            head_size=512,
            dtype=torch.bfloat16,
            cache_dtype="auto",
            use_flashmla=True,
        )
        if layer not in KV_SOURCE_LAYERS:
            continue
        ratio = 1 if layer == KV_SOURCE_LAYERS[-1] else 2
        specs[f"{stem}.{LONG}"] = v41_cache.make_mla_cache_spec(
            block_size=128, head_size=512, compress_ratio=ratio, use_flashmla=True
        )
        specs[f"{stem}.{INDEX}"] = v41_cache.make_index_cache_spec(block_size=128, head_size=128, compress_ratio=ratio)
        if layer == KV_SOURCE_LAYERS[-1]:
            specs[f"{stem}.{FOLDED}"] = v41_cache.make_folded_index_cache_spec(block_size=128)
        else:
            specs[f"{stem}.{RING}"] = AscendCircularBufferSpec(
                block_size=v41_cache.STATE_RING_ROWS,
                num_kv_heads=1,
                head_size=2 * v41_cache.MLA_HEAD_DIM,
                dtype=torch.float32,
                head_size_v=0,
            )
    for draft in range(drafts):
        specs[f"mtp.{draft}.self_attn.swa_cache"] = v41_cache.make_swa_cache_spec(
            block_size=128,
            window_size=128,
            head_size=512,
            dtype=torch.bfloat16,
            cache_dtype="auto",
            use_flashmla=True,
        )
    return specs


def source_name(layer, suffix):
    return f"model.layers.{layer}.self_attn.{suffix}"


class TestDeepseekV41TailRings(unittest.TestCase):
    @patch(A5_PACKED, lambda: True)
    def test_config_default_and_typed_validation(self):
        required = {"sparse_kv_offload_config": SparseKVOffloadConfig()}
        self.assertIs(AscendConfig(**required).compact_circular_kv, False)
        for value, expected in ((True, True), (False, False), ("true", True), ("false", False), (1, True), (0, False)):
            with self.subTest(value=value):
                self.assertIs(AscendConfig(**required, compact_circular_kv=value).compact_circular_kv, expected)
        for invalid in (2, "invalid", None):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                AscendConfig(**required, compact_circular_kv=invalid)

    @patch(A5_PACKED, lambda: True)
    def test_tail_group_order_and_unit_geometry_stay_stable(self):
        specs = build_specs()
        builder = AscendKVCacheConfigBuilder()
        layer_configs = make_layer_cache_configs(specs)
        baseline_groups = builder.get_kv_cache_groups(make_runtime({}), layer_configs)
        compact_groups = builder.get_kv_cache_groups(make_runtime({"compact_circular_kv": True}), layer_configs)

        self.assertEqual(len(baseline_groups), 13)
        self.assertEqual(len(compact_groups), 15)
        self.assertEqual(compact_groups[0].layer_names, baseline_groups[0].layer_names)
        self.assertEqual(compact_groups[1].layer_names, [source_name(2, RING)])
        for group_id in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12):
            with self.subTest(unchanged_group=group_id):
                self.assertEqual(compact_groups[group_id].layer_names, baseline_groups[group_id].layer_names)
                self.assertEqual(compact_groups[group_id].block_size, baseline_groups[group_id].block_size)
        self.assertEqual(
            [compact_groups[group_id].layer_names for group_id in (13, 14)],
            [[source_name(8, RING)], [source_name(14, RING)]],
        )
        self.assertEqual(
            [group.block_size for group in compact_groups],
            [128, 32] + [128] * 11 + [32, 32],
        )

        page_sizes, layer_tuples = v41_cache.get_layer_tuples(specs, compact_circular_kv=True)
        self.assertEqual(page_sizes, [131072, 67584, 67584, 67584])
        self.assertEqual(sum(page_sizes), 333824)
        rings = [source_name(layer, RING) for layer in KV_SOURCE_LAYERS[:3]]
        self.assertEqual(layer_tuples[0][:5], (source_name(2, LONG), source_name(2, INDEX), *rings))
        for slot in layer_tuples[1:]:
            self.assertFalse(set(rings) & set(slot))
        flattened = [name for slot in layer_tuples for name in slot]
        self.assertEqual(set(flattened), set(specs))
        self.assertEqual(len(flattened), len(specs))
        self.assertEqual(v41_cache.get_deepseek_v41_pool_bytes_per_block(compact_groups), 333824)

    @patch(A5_PACKED, lambda: True)
    def test_draftless_tail_groups_and_baseline_unchanged(self):
        builder = AscendKVCacheConfigBuilder()
        for drafts, baseline_count, tail_count in ((0, 12, 14), (3, 13, 15)):
            with self.subTest(drafts=drafts):
                specs = build_specs(drafts=drafts)
                layer_configs = make_layer_cache_configs(specs)
                baseline = builder.get_kv_cache_groups(make_runtime({}), layer_configs)
                compact = builder.get_kv_cache_groups(make_runtime({"compact_circular_kv": True}), layer_configs)
                self.assertEqual(len(baseline), baseline_count)
                self.assertEqual(len(compact), tail_count)
                self.assertEqual(compact[0].layer_names, baseline[0].layer_names)
                self.assertEqual(compact[1].layer_names, [source_name(2, RING)])
                self.assertEqual(
                    [group.layer_names for group in compact[2:baseline_count]],
                    [baseline[i].layer_names for i in range(2, baseline_count)],
                )
                self.assertEqual(
                    [group.layer_names for group in compact[baseline_count:]],
                    [[source_name(8, RING)], [source_name(14, RING)]],
                )
                page_sizes, _ = v41_cache.get_layer_tuples(specs, compact_circular_kv=True)
                self.assertEqual(page_sizes, [131072, 67584, 67584, 67584])
                baseline_pages, _ = v41_cache.get_layer_tuples(specs)
                self.assertEqual(baseline_pages, [131072, 131072, 131072, 67584])

    @patch(A5_PACKED, lambda: True)
    def test_compact_placement_aliases_rings_on_slot0_without_touching_slot1_and_2(self):
        runtime = make_runtime({"compact_circular_kv": True})
        specs = build_specs()
        groups = v41_cache.group_layer_configs(make_layer_cache_configs(specs), vllm_config=runtime)
        num_blocks = 6
        config = v41_cache.get_deepseek_v41_kv_cache_config(runtime, groups, num_blocks)
        self.assertEqual(config.num_blocks, num_blocks)
        self.assertEqual({tensor.size for tensor in config.kv_cache_tensors}, {num_blocks * 333824})
        placements = {tensor.layers[0]: tensor for tensor in config.kv_cache_tensors}
        rings = [source_name(layer, RING) for layer in KV_SOURCE_LAYERS[:3]]
        self.assertEqual({placements[name].offset for name in rings}, {0})
        self.assertEqual({placements[name].block_stride for name in rings}, {131072})
        self.assertEqual({placements[name].layer_stride for name in rings}, {num_blocks * 131072})
        # The target SWA layer assigned to slot 1 keeps the smaller 67584 B stride.
        slot1_swa = layer_for_swa_slot(specs, 1)
        self.assertEqual(placements[slot1_swa].offset, num_blocks * 131072)
        self.assertEqual(placements[slot1_swa].block_stride, 67584)

        raw, caches = allocate_cache_views(config)
        self.assertEqual(len(raw), 1)
        backing = raw[0].view(torch.uint8)
        # Pages used by the three rings are distinct global block IDs; writing one
        # ring page at its own block ID never touches another ring's block ID.
        ring_blocks = dict(zip(rings, (1, 2, 3)))
        expected = []
        for index, name in enumerate(rings):
            cache = caches[name]
            slots = ring_blocks[name] * cache.shape[1] + torch.arange(cache.shape[1])
            value = torch.full((cache.shape[1], cache.shape[-1]), 10 + index, dtype=cache.dtype)
            scatter_cache(cache, slots, value)
            expected.append((cache, slots, value))
        for cache, slots, value in expected:
            torch.testing.assert_close(gather_cache_rows(cache, slots), value)
        self.assertFalse(backing[: ring_blocks[rings[0]] * 131072].any())
        self.assertTrue(backing[ring_blocks[rings[0]] * 131072 : (ring_blocks[rings[0]] + 1) * 131072].any())
        self.assertFalse(backing[4 * 131072 :].any())

    @patch(A5_PACKED, lambda: True)
    def test_compact_rejects_stale_groups_and_invalid_geometries(self):
        runtime = make_runtime({"compact_circular_kv": True})
        specs = build_specs()
        compact_groups = v41_cache.group_layer_configs(make_layer_cache_configs(specs), vllm_config=runtime)
        baseline_groups = v41_cache.group_layer_configs(make_layer_cache_configs(specs), compact_circular_kv=False)
        with self.assertRaisesRegex(ValueError, "group count mismatch"):
            v41_cache.get_deepseek_v41_pool_bytes_per_block(baseline_groups, vllm_config=runtime)
        swapped = list(compact_groups)
        swapped[13], swapped[14] = swapped[14], swapped[13]
        with self.assertRaisesRegex(ValueError, "group order or page geometry mismatch"):
            v41_cache.get_deepseek_v41_kv_cache_config(runtime, swapped, num_blocks=2)

        def assert_rejected(changed_specs, pattern):
            with self.assertRaisesRegex(ValueError, pattern):
                v41_cache.get_layer_tuples(changed_specs, compact_circular_kv=True)

        changed = build_specs()
        for layer in KV_SOURCE_LAYERS[1:3]:
            del changed[source_name(layer, RING)]
        assert_rejected(changed, "multiple C2 rings")
        changed = build_specs()
        changed[source_name(2, RING)] = replace(changed[source_name(2, RING)], block_size=64)
        assert_rejected(changed, "identical circular page geometry")
        changed = build_specs()
        changed[source_name(2, RING)] = replace(changed[source_name(2, RING)], head_size=512)
        assert_rejected(changed, "identical circular page geometry")
        changed = build_specs()
        changed[source_name(2, LONG)] = replace(changed[source_name(2, LONG)], block_size=64)
        assert_rejected(changed, "matching FlashMLA source pages")
        changed = build_specs()
        del changed[source_name(2, INDEX)]
        assert_rejected(changed, "paired index")
        changed = build_specs()
        del changed[source_name(20, FOLDED)]
        assert_rejected(changed, "paired index")
        changed = build_specs()
        changed[source_name(0, "swa_cache")] = replace(changed[source_name(0, "swa_cache")], block_size=64)
        assert_rejected(changed, "FlashMLA SWA pages")
        with patch(A5_PACKED, lambda: False), self.assertRaisesRegex(ValueError, "A5 packed cache"):
            v41_cache.get_layer_tuples(build_specs(), compact_circular_kv=True)
        int8_specs = build_specs()
        int8_specs[source_name(2, LONG)] = replace(
            int8_specs[source_name(2, LONG)], cache_dtype_str=v41_cache.DSV41_INT8_CACHE_DTYPE
        )
        with self.assertRaisesRegex(ValueError, "INT8 long KV"):
            AscendKVCacheConfigBuilder().get_kv_cache_groups(
                make_runtime({"compact_circular_kv": True}), make_layer_cache_configs(int8_specs)
            )
        with self.assertRaisesRegex(ValueError, "must be a boolean"):
            AscendKVCacheConfigBuilder().get_kv_cache_groups(
                make_runtime({"compact_circular_kv": "maybe"}), make_layer_cache_configs(specs)
            )
        pp_runtime = make_runtime({"compact_circular_kv": True})
        pp_runtime.parallel_config.pipeline_parallel_size = 2
        with self.assertRaisesRegex(ValueError, "pipeline_parallel_size == 1"):
            AscendKVCacheConfigBuilder().get_kv_cache_groups(pp_runtime, make_layer_cache_configs(specs))

    @patch(A5_PACKED, lambda: True)
    def test_c2_calibration_partitions_tail_ring_pages_in_real_pool(self):
        runtime = make_runtime({"compact_circular_kv": True})
        specs = build_specs()
        groups = v41_cache.group_layer_configs(make_layer_cache_configs(specs), vllm_config=runtime)
        config = v41_cache.get_deepseek_v41_kv_cache_config(runtime, groups, 7)
        ring_groups = tuple(
            group_id
            for group_id, group in enumerate(groups)
            if any(name.endswith(f".{RING}") for name in group.layer_names)
        )
        self.assertEqual(ring_groups, (1, 13, 14))
        calibration = C2Calibration(ring_groups, config.num_blocks)
        tables = tuple(torch.full((2, 2), 7, dtype=torch.int32) for _ in groups)
        self.assertTrue(calibration.fits(2))
        calibration.prepare(tables, 2)
        self.assertEqual(
            {group_id: tables[group_id][:, 0].tolist() for group_id in ring_groups},
            {1: [1, 2], 13: [3, 4], 14: [5, 6]},
        )
        for group_id, table in enumerate(tables):
            if group_id not in ring_groups:
                self.assertFalse(table.any())
            self.assertTrue((table >= 0).all() and (table < config.num_blocks).all())

        raw, caches = allocate_cache_views(config)
        backing = raw[0]
        backing.zero_()
        backing_float = backing.view(torch.float32)
        ring_layers = [source_name(layer, RING) for layer in KV_SOURCE_LAYERS[:3]]
        placements = {tensor.layers[0]: tensor for tensor in config.kv_cache_tensors}
        intervals: list[tuple[int, int]] = []
        markers = {}
        for group_id, layer in zip(ring_groups, ring_layers, strict=True):
            cache = caches[layer]
            placement = placements[layer]
            page_bytes = cache[0].nelement() * cache.element_size()
            for page in tables[group_id][:, 0].tolist():
                start = placement.offset + page * placement.block_stride
                end = start + page_bytes
                marker = float(101 + len(intervals))
                cache_page = cache[page].reshape(-1)
                cache_page[0] = marker
                cache_page[-1] = marker
                intervals.append((start, end))
                markers[start] = marker

        self.assertEqual(len(set(intervals)), 6)
        for start, end in intervals:
            self.assertLessEqual(end, backing.nelement())
            self.assertEqual(backing_float[start // 4].item(), markers[start])
            self.assertEqual(backing_float[end // 4 - 1].item(), markers[start])
        read_pages = {
            page
            for group_id, table in enumerate(tables)
            if group_id not in ring_groups
            for page in table.flatten().tolist()
        }
        self.assertEqual(read_pages, {0})
        self.assertFalse(read_pages & set(range(1, 7)))

    @patch(A5_PACKED, lambda: True)
    def test_c2_calibration_rejects_exact_capacity_without_writes(self):
        runtime = make_runtime({"compact_circular_kv": True})
        specs = build_specs()
        groups = v41_cache.group_layer_configs(make_layer_cache_configs(specs), vllm_config=runtime)
        config = v41_cache.get_deepseek_v41_kv_cache_config(runtime, groups, 6)
        calibration = C2Calibration((1, 13, 14), config.num_blocks)
        self.assertFalse(calibration.fits(2))
        tables = tuple(torch.full((2, 2), 5, dtype=torch.int32) for _ in groups)
        raw, _ = allocate_cache_views(config)
        raw[0].fill_(0x55)
        before = raw[0].clone()
        calibration.prepare(tables, 2)
        for group_id, table in enumerate(tables):
            if group_id in (1, 13, 14):
                self.assertFalse(table.any())
            else:
                self.assertTrue((table == 5).all())
            self.assertTrue((table >= 0).all() and (table < config.num_blocks).all())
        self.assertTrue(torch.equal(raw[0], before))

    def test_c2_calibration_request_count_boundaries(self):
        cases: tuple[tuple[int, int, bool, dict[int, list[int]]], ...] = (
            (7, 0, False, {}),
            (7, 1, True, {1: [4], 13: [5], 14: [6]}),
            (7, 2, True, {1: [1, 2], 13: [3, 4], 14: [5, 6]}),
            (7, 3, False, {}),
            (10, 3, True, {1: [1, 2, 3], 13: [4, 5, 6], 14: [7, 8, 9]}),
            (10, 4, False, {}),
            (3, 1, False, {}),
        )
        for num_blocks, num_reqs, fits, expected in cases:
            with self.subTest(num_blocks=num_blocks, num_reqs=num_reqs):
                rows = max(1, num_reqs + 1)
                tables = tuple(torch.arange(rows * 2, dtype=torch.int32).view(rows, 2) + 11 for _ in range(15))
                calibration = C2Calibration((1, 13, 14), num_blocks)
                self.assertEqual(calibration.fits(num_reqs), fits)
                calibration.prepare(tables, num_reqs)
                if not fits:
                    for group_id in (1, 13, 14):
                        self.assertFalse(tables[group_id].any())
                    continue
                self.assertEqual(
                    {group_id: tables[group_id][:num_reqs, 0].tolist() for group_id in (1, 13, 14)},
                    expected,
                )
                first = num_blocks - 3 * num_reqs
                self.assertGreaterEqual(first, 1)
                for group_id, table in enumerate(tables):
                    if group_id in (1, 13, 14):
                        self.assertTrue((table[:num_reqs, 0] >= first).all())
                        self.assertTrue((table[:num_reqs, 0] < num_blocks).all())
                        self.assertFalse(table[num_reqs:].any())
                    else:
                        self.assertTrue((table[:num_reqs] >= 0).all())
                        self.assertTrue((table[:num_reqs] < first).all())
                ring_pages = {page for group_id in (1, 13, 14) for page in tables[group_id][:num_reqs, 0].tolist()}
                read_pages = {
                    page
                    for group_id, table in enumerate(tables)
                    if group_id not in (1, 13, 14)
                    for page in table[:num_reqs].flatten().tolist()
                }
                self.assertFalse(ring_pages & read_pages)

    def test_c2_calibration_single_ring_matches_original_behavior(self):
        for num_blocks, num_reqs in ((3, 2), (3, 3), (5, 2), (7, 0), (7, 2), (7, 6), (7, 7)):
            with self.subTest(num_blocks=num_blocks, num_reqs=num_reqs):
                rows = max(1, num_reqs) + 1
                base = tuple(
                    torch.arange(rows * 3, dtype=torch.int32).view(rows, 3).remainder_(num_blocks + 4) + group_id
                    for group_id in range(13)
                )
                tables = tuple(t.clone() for t in base)
                reference = tuple(t.clone() for t in base)
                calibration = C2Calibration((1,), num_blocks)
                fits = 0 < num_reqs < num_blocks
                self.assertEqual(calibration.fits(num_reqs), fits)
                calibration.prepare(tables, num_reqs)
                reference[1].zero_()
                if fits:
                    first = num_blocks - num_reqs
                    ring = reference[1]
                    pages = torch.arange(first, num_blocks, dtype=ring.dtype, device=ring.device)
                    for group_id, table in enumerate(reference):
                        if group_id == 1:
                            table[:num_reqs, 0].copy_(pages)
                        else:
                            table[:num_reqs].remainder_(first)
                for group_id, (actual, expected) in enumerate(zip(tables, reference, strict=True)):
                    self.assertTrue(torch.equal(actual, expected), f"group {group_id}")

    def test_c2_calibration_truncated_table_set_is_untouched(self):
        tables = tuple(torch.full((3, 2), 5, dtype=torch.int32) for _ in range(14))
        before = tuple(table.clone() for table in tables)
        C2Calibration((1, 13, 14), 7).prepare(tables, 2)
        for actual, expected in zip(tables, before, strict=True):
            self.assertTrue(torch.equal(actual, expected))


def layer_for_swa_slot(specs, slot_idx):
    _, tuples = v41_cache.get_layer_tuples(specs)
    for name in tuples[slot_idx]:
        if name.endswith(".swa_cache") and ".mtp." not in f".{name}":
            return name
    raise AssertionError("no target SWA layer in slot")


if __name__ == "__main__":
    unittest.main()
