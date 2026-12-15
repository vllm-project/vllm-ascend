#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

import inspect
import unittest
from unittest.mock import patch
from weakref import ref

# isort: off
import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
import torch
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, MambaSpec
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import get_block_hashes
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.coordinator import (
    AscendStoreCoordinator,
    ExternalCachedBlockPool,
)
# isort: on


def _hashes(num_blocks: int) -> list[bytes]:
    return [bytes([idx % 251]) * 32 for idx in range(num_blocks)]


def _attn_spec(block_size: int) -> AttentionSpec:
    return AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )


def _full_group(layers: list[str], block_size: int) -> KVCacheGroup:
    spec = _attn_spec(block_size)
    return KVCacheGroup.from_layers({name: FullAttentionManager.layer_config(spec) for name in layers})


def _sliding_group(layers: list[str], block_size: int, sliding_window: int) -> KVCacheGroup:
    spec = _attn_spec(block_size)
    return KVCacheGroup.from_layers(
        {name: SlidingWindowManager.layer_config(spec, sliding_window=sliding_window) for name in layers}
    )


def _mamba_group(
    layers: list[str],
    block_size: int,
    *,
    shapes: tuple[tuple[int, ...], ...] = ((1, 1),),
    dtypes: tuple[torch.dtype, ...] = (torch.float32,),
) -> KVCacheGroup:
    spec = MambaSpec(block_size=block_size, shapes=shapes, dtypes=dtypes)
    return KVCacheGroup.from_layers(
        {name: MambaManager.layer_config(spec, enable_prefix_caching=True) for name in layers}
    )


class _FakeCompressedManager(FullAttentionManager):
    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes,
        max_length,
        kv_cache_group_ids,
        block_pool,
        block_size,
        manager_config,
        drop_eagle_block=False,
        alignment_tokens=16,
        **kwargs,
    ):
        computed: tuple[list[object], ...] = tuple([] for _ in kv_cache_group_ids)
        if block_size != block_pool.hash_block_size:
            scale_factor = block_size // block_pool.hash_block_size
            block_hashes = [
                block_hashes[index + scale_factor - 1]
                for index in range(0, len(block_hashes) // scale_factor * scale_factor, scale_factor)
            ]
        max_blocks = max_length // block_size
        for block_hash in list(block_hashes)[:max_blocks]:
            cached = block_pool.get_cached_block(block_hash, kv_cache_group_ids)
            if not cached:
                break
            for blocks, block in zip(computed, cached):
                blocks.append(block)
        return computed, len(computed[0]) * block_size


class TestAscendStoreCoordinator(unittest.TestCase):
    def test_group_geometry_must_be_explicit(self):
        groups = [_full_group(["attention"], 32)]
        with self.assertRaises(TypeError):
            AscendStoreCoordinator(groups, 32, 16)
        with self.assertRaises(TypeError):
            AscendStoreCoordinator(groups, 32, 16, group_block_sizes=[32])

    def test_partial_hash_hit_uses_existing_coordinator(self):
        """Hit arbitration changes alignment, not the physical cache page."""
        groups = [
            _full_group(["attention"], 32),
            _mamba_group(["state"], 32),
        ]
        hashes = _hashes(4)
        for partial, expected in ((False, 32), (True, 48)):
            with self.subTest(partial=partial):
                coord = AscendStoreCoordinator(
                    groups,
                    32,
                    16,
                    group_block_sizes=[32, 32],
                    group_cache_families=["default", "default"],
                    enable_partial_hash_hits=partial,
                )
                exists = {(group, hashes[index]) for group in (0, 1) for index in (1, 2)}
                _, hit = coord.find_longest_cache_hit(hashes, 64, ExternalCachedBlockPool(16, exists))
                self.assertEqual(hit, expected)
                self.assertEqual(coord.group_effective_block_sizes, [32, 32])
                # The second page must be populated even for a sub-page hit.
                self.assertEqual(coord.load_mask(hashes, hit)[0], [True] * ((hit + 31) // 32))

    def test_partial_hash_hit_requires_every_group_boundary(self):
        groups = [
            _full_group(["attention"], 32),
            _mamba_group(["state"], 32),
        ]
        coord = AscendStoreCoordinator(
            groups,
            32,
            16,
            group_block_sizes=[32, 32],
            group_cache_families=["default", "default"],
            enable_partial_hash_hits=True,
        )
        hashes = _hashes(4)
        exists = {(0, hashes[1]), (1, hashes[1]), (0, hashes[2])}
        _, hit = coord.find_longest_cache_hit(hashes, 64, ExternalCachedBlockPool(16, exists))
        self.assertEqual(hit, 32)
        # The positional recurrent table is never a valid source for a CoW
        # boundary save: it is handled separately via Core's exact block ID.
        self.assertEqual(coord.store_mask(48)[1], [False])

    def test_mla_prefix_is_checked_first_and_trimmed_to_the_state_hit(self):
        mla = AscendMLAAttentionSpec(block_size=32, num_kv_heads=1, head_size=16, dtype=torch.float32)
        coord = AscendStoreCoordinator(
            [
                _mamba_group(["state"], 32),
                KVCacheGroup.from_layers({"mla": FullAttentionManager.layer_config(mla)}),
            ],
            scheduler_block_size=32,
            hash_block_size=32,
            group_block_sizes=[32, 32],
            group_cache_families=["default", "default"],
        )
        hashes = _hashes(2)
        # Both MLA pages are available, but only the first recurrent checkpoint is stored.
        pool = ExternalCachedBlockPool(32, {(0, hashes[0]), (1, hashes[0]), (1, hashes[1])})
        masks, hit = coord.find_longest_cache_hit(hashes, 64, pool)
        self.assertEqual(coord.attention_groups[0].group_ids, [1])
        self.assertEqual(hit, 32)
        self.assertEqual(masks[1], [True])

    def test_compressed_group_hits_on_effective_granularity(self):
        block_hashes = _hashes(128)
        grouped_hash = get_block_hashes(block_hashes, group_block_size=128 * 128, hash_block_size=128)[0]
        coord = AscendStoreCoordinator(
            [_full_group(["layer.0"], 128 * 128)],
            scheduler_block_size=128 * 128,
            hash_block_size=128,
            group_block_sizes=[128 * 128],
            group_cache_families=["c128"],
        )

        _, hit_length = coord.find_longest_cache_hit(
            block_hashes,
            128 * 128,
            ExternalCachedBlockPool(128, {(0, bytes(grouped_hash))}),
        )

        self.assertEqual(hit_length, 128 * 128)

    def test_compressed_spec_does_not_apply_ratio_twice(self):
        block_hashes = _hashes(128)
        grouped_hash = get_block_hashes(block_hashes, group_block_size=128 * 128, hash_block_size=128)[0]
        spec = AscendMLAAttentionSpec(
            block_size=128 * 128,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
            tokens_per_state=128,
        )
        group = KVCacheGroup.from_layers({"layer.0": _FakeCompressedManager.layer_config(spec)})
        coord = AscendStoreCoordinator(
            [group],
            scheduler_block_size=128 * 128,
            hash_block_size=128,
            group_block_sizes=[128 * 128],
            group_cache_families=["c128"],
        )

        _, hit_length = coord.find_longest_cache_hit(
            block_hashes,
            128 * 128,
            ExternalCachedBlockPool(128, {(0, bytes(grouped_hash))}),
        )

        self.assertEqual(coord.kv_cache_groups[0].kv_cache_specs["layer.0"].tokens_per_state, 128)
        self.assertEqual(coord.attention_groups[0].block_size, 128 * 128)
        self.assertEqual(hit_length, 128 * 128)

    def test_missing_required_group_returns_zero(self):
        block_hashes = _hashes(128)
        c1_exists = {(0, block_hash) for block_hash in block_hashes}
        coord = AscendStoreCoordinator(
            [
                _full_group(["layer.0"], 128),
                _full_group(["layer.1"], 128 * 128),
            ],
            scheduler_block_size=128 * 128,
            hash_block_size=128,
            group_block_sizes=[128, 128 * 128],
            group_cache_families=["c1", "c128"],
        )

        _, hit_length = coord.find_longest_cache_hit(
            block_hashes,
            128 * 128,
            ExternalCachedBlockPool(128, c1_exists),
        )

        self.assertEqual(hit_length, 0)
        for local, expected in ((16383, 0), (16384, 16384)):
            with self.subTest(local=local):
                self.assertEqual(
                    coord.find_reachable_hit_tokens(block_hashes, 16384, lambda *args: [], hbm_hit_tokens=local),
                    expected,
                )

    def test_store_mask_uses_manager_reachability(self):
        coord = AscendStoreCoordinator(
            [_sliding_group(["layer.0"], block_size=128, sliding_window=256)],
            scheduler_block_size=512,
            hash_block_size=128,
            group_block_sizes=[128],
            group_cache_families=["c1"],
        )

        with patch.object(
            SlidingWindowManager,
            "reachable_block_mask",
            return_value=[False, False, False, True],
        ):
            masks = coord.store_mask(512)

        self.assertEqual(masks, ([False, False, False, True],))

    def test_whole_page_eagle_save_matches_external_lookup(self):
        # DeepSeek V4 layerwise: sparse retention, 128-token SWA and
        # 16K compressed pages. The scheduler, not the mask, drops the tail.
        coord = AscendStoreCoordinator(
            [_sliding_group(["layer.0"], 128, 256)],
            scheduler_block_size=16384,
            hash_block_size=128,
            group_block_sizes=[128],
            group_cache_families=["c1"],
            use_eagle=True,
            retention_interval=0,
        )
        hashes = _hashes(128)
        mask = coord.store_mask(16384, num_prompt_tokens=16393)[0]
        self.assertTrue(mask[-1])
        self.assertEqual(
            coord.find_reachable_hit_tokens(
                hashes, 16384, lambda group, values, allowed: [h for h, keep in zip(values, mask) if keep]
            ),
            16384,
        )

    def test_lookup_mask_preserves_retention_and_lcm_boundaries(self):
        coord = AscendStoreCoordinator(
            [_sliding_group(["layer.0"], block_size=128, sliding_window=256)],
            scheduler_block_size=512,
            hash_block_size=128,
            group_block_sizes=[128],
            group_cache_families=["c1"],
            retention_interval=256,
        )
        with patch.object(
            SlidingWindowManager,
            "reachable_block_mask",
            return_value=[False, False, False, True],
        ) as reachable:
            masks = coord.lookup_mask(512)

        self.assertEqual(masks, ([False, False, False, True],))
        self.assertEqual(reachable.call_args.kwargs["retention_interval"], 256)
        self.assertEqual(list(reachable.call_args.kwargs["reachable_boundaries"]), [512])

    def test_mamba_replay_boundary_and_partial_prefix_lookup(self):
        if "reachable_boundaries" not in inspect.signature(MambaManager.reachable_block_mask).parameters:
            self.skipTest("requires the reachable_boundaries vLLM API")
        for interval in [0, 512, None]:
            with self.subTest(retention_interval=interval):
                coord = AscendStoreCoordinator(
                    [_full_group(["attention"], 256), _mamba_group(["state"], 256, shapes=((1,),))],
                    scheduler_block_size=256,
                    hash_block_size=256,
                    group_block_sizes=[256, 256],
                    group_cache_families=["default", "default"],
                    retention_interval=interval,
                )
                coord.enable_partial_hash_hits = True
                if interval == 512 and not vllm_version_is("0.35.0"):
                    with self.assertRaisesRegex(ValueError, "must be 0 or None"):
                        coord.store_mask(1024, num_prompt_tokens=769)
                    continue
                self.assertEqual(coord.store_mask(1024, num_prompt_tokens=769)[1], [False] * 4)
                hashes = _hashes(4)

                def query(group_id, group_hashes, mask):
                    # A shorter request published only its 768-token checkpoint.
                    return [
                        h for i, h in enumerate(group_hashes) if (mask is None or mask[i]) and (group_id == 0 or i == 2)
                    ]

                self.assertEqual(coord.find_reachable_hit_tokens(hashes, 1024, query), 768)

    def test_store_mask_propagates_to_same_policy_siblings(self):
        calls = []

        def fake_reachable_block_mask(*args, **kwargs):
            calls.append((kwargs["manager_config"], tuple(kwargs["reachable_boundaries"])))
            return [True, False, True, False]

        coord = AscendStoreCoordinator(
            [
                _sliding_group(["layer.0"], block_size=128, sliding_window=256),
                _sliding_group(["layer.mtp"], block_size=128, sliding_window=256),
            ],
            scheduler_block_size=512,
            hash_block_size=128,
            group_block_sizes=[128, 128],
            group_cache_families=["c1", "c1"],
        )

        with patch.object(
            SlidingWindowManager,
            "reachable_block_mask",
            side_effect=fake_reachable_block_mask,
        ):
            masks = coord.store_mask(512)

        expected_config = SlidingWindowManager.config(sliding_window=256)
        self.assertEqual(calls, [(expected_config, (512,)), (expected_config, (512,))])
        self.assertEqual(masks, ([True, False, True, False], [True, False, True, False]))

    def test_reachable_mask_cache_preserves_inputs_and_caller_isolation(self):
        coord = AscendStoreCoordinator(
            [_sliding_group(["layer.0"], 16, 32)],
            scheduler_block_size=16,
            hash_block_size=16,
            group_block_sizes=[16],
            group_cache_families=["c1"],
        )
        with patch.object(
            SlidingWindowManager,
            "reachable_block_mask",
            side_effect=lambda *args, **kwargs: [True] + [False] * (kwargs["end_block"] - 1),
        ) as build_mask:
            coord.store_mask(32, 33)[0][0] = False
            self.assertEqual(coord.store_mask(32, 33), ([True, False],))
            coord.lookup_mask(32)[0][0] = False
            self.assertEqual(coord.lookup_mask(32), ([True, False],))
            self.assertEqual(build_mask.call_count, 2)
            coord.retention_interval = 64
            coord.store_mask(32, 33)
            coord.store_mask(48, 33)
            coord.store_mask(32, 65)
            self.assertEqual(build_mask.call_count, 5)

        cached_masks = coord._cached_reachable_masks
        coord_ref = ref(coord)
        del coord
        self.assertIsNone(coord_ref())
        self.assertGreater(cached_masks.cache_info().currsize, 0)

    def test_compressed_masks_use_full_attention_reachability(self):
        coord = AscendStoreCoordinator(
            [_full_group(["layer.0"], block_size=512)],
            scheduler_block_size=2048,
            hash_block_size=128,
            group_block_sizes=[512],
            group_cache_families=["c4"],
        )

        self.assertEqual(
            coord.store_mask(2048, num_prompt_tokens=2048),
            ([True, True, True, True],),
        )
        cached_mask = [True, True, False, False]
        with patch.object(
            coord,
            "find_longest_cache_hit",
            return_value=((cached_mask,), 1024),
        ):
            self.assertEqual(
                coord.load_mask(_hashes(16), 2048),
                (cached_mask,),
            )


class TestFindReachableHitTokens(unittest.TestCase):
    """The shared driver behind the scheduler/worker coordinator lookups."""

    def test_passes_mask_allowed_hashes_to_query_callback(self):
        coord = AscendStoreCoordinator(
            [_sliding_group(["layer.0"], block_size=128, sliding_window=256)],
            scheduler_block_size=256,
            hash_block_size=128,
            group_block_sizes=[128],
            group_cache_families=["c1"],
        )
        calls: list[tuple[int, list, list | None]] = []

        def query_group_hits(group_id, group_block_hashes, lookup_mask):
            calls.append((group_id, list(group_block_hashes), list(lookup_mask) if lookup_mask is not None else None))
            return []

        with patch.object(
            SlidingWindowManager,
            "reachable_block_mask",
            return_value=[False, True],
        ):
            hit = coord.find_reachable_hit_tokens(_hashes(2), 256, query_group_hits)

        self.assertEqual(hit, 0)
        self.assertEqual(calls, [(0, _hashes(2), [False, True])])

    def test_hit_length_derived_from_callback_hits(self):
        coord = AscendStoreCoordinator(
            [_full_group(["layer.0"], 128)],
            scheduler_block_size=256,
            hash_block_size=128,
            group_block_sizes=[128],
            group_cache_families=["c4"],
            enable_partial_hash_hits=True,
        )
        block_hashes = _hashes(4)
        received: list[list] = []

        def query_group_hits(group_id, group_block_hashes, lookup_mask):
            received.append(list(group_block_hashes))
            self.assertIsNone(lookup_mask)
            return list(group_block_hashes[:3])

        with patch.object(coord, "find_longest_cache_hit", wraps=coord.find_longest_cache_hit) as derive:
            hit = coord.find_reachable_hit_tokens(block_hashes, 384, query_group_hits)

        # Only whole hash blocks within token_len are queried (384 // 128 = 3).
        self.assertEqual(received, [_hashes(3)])
        self.assertEqual(hit, 384)
        derive.assert_called_once()
        self.assertFalse(derive.call_args.kwargs["apply_eagle"])

    def test_no_hits_returns_zero_without_deriving(self):
        coord = AscendStoreCoordinator(
            [_full_group(["layer.0"], 128)],
            scheduler_block_size=256,
            hash_block_size=128,
            group_block_sizes=[128],
            group_cache_families=["c4"],
        )

        with patch.object(coord, "find_longest_cache_hit") as derive:
            hit = coord.find_reachable_hit_tokens(_hashes(2), 256, lambda *args: [])

        self.assertEqual(hit, 0)
        derive.assert_not_called()


if __name__ == "__main__":
    unittest.main()
