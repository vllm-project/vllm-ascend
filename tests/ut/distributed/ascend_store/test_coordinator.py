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
import itertools
import unittest
from unittest.mock import patch
from weakref import ref

# isort: off
import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
import torch
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm_ascend.core.kv_cache_compat import LegacyMambaSpec
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec, SlidingWindowSpec
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import StoreLookupResult, get_block_hashes
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.coordinator import (
    AscendStoreCoordinator,
    ExternalCachedBlockPool,
    _reachable_block_mask,
)
from vllm_ascend.utils import vllm_version_is
# isort: on


def _hashes(num_blocks: int) -> list[bytes]:
    return [bytes([idx % 251]) * 32 for idx in range(num_blocks)]


def _full_spec(block_size: int) -> FullAttentionSpec:
    return FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )


def _sliding_spec(block_size: int, sliding_window: int) -> SlidingWindowSpec:
    return SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=sliding_window,
    )


class TestReplayLookup(unittest.TestCase):
    def _coordinator(self, state_spec, retention=None):
        return AscendStoreCoordinator(
            [KVCacheGroupSpec(["layer.0"], _full_spec(16)), KVCacheGroupSpec(["layer.1"], state_spec)],
            scheduler_block_size=state_spec.block_size,
            hash_block_size=16,
            group_block_sizes=[16, state_spec.block_size],
            group_cache_families=["default", "default"],
            use_eagle=True,
            retention_interval=retention,
        )

    def test_one_query_matches_independent_solves_across_sparse_layouts(self):
        hashes = _hashes(4)
        for family, block_size, retention in itertools.product(("mamba", "swa"), (16, 32), (None, 0, 32)):
            state = (
                LegacyMambaSpec(
                    block_size=block_size, shapes=((4,),), dtypes=(torch.float32,), mamba_cache_mode="align"
                )
                if family == "mamba"
                else _sliding_spec(block_size, block_size)
            )
            coord = self._coordinator(state, retention)
            for full_mask, state_mask, local in itertools.product(range(16), range(16), (0, 16, 48)):
                present = [
                    {h for i, h in enumerate(hashes) if full_mask & (1 << i)},
                    {h for i, h in enumerate(hashes) if state_mask & (1 << i)},
                ]
                calls: list[int] = []

                def query(group, group_hashes, mask, calls=calls, present=present):
                    calls.append(group)
                    return [h for i, h in enumerate(group_hashes) if h in present[group] and (mask is None or mask[i])]

                cap = 64 - block_size
                raw = coord.find_reachable_hit_tokens(hashes, 64, query, hbm_hit_tokens=local)
                replay = raw
                if raw > cap:
                    replay = (
                        coord.find_reachable_hit_tokens(hashes, cap, query, hbm_hit_tokens=local) if cap > local else 0
                    )
                calls.clear()
                actual = coord.find_reachable_hits_with_replay(
                    hashes,
                    64,
                    query,
                    replay_token_limit=cap,
                    hbm_hit_tokens=local,
                )
                self.assertEqual(
                    actual,
                    StoreLookupResult(raw, replay_hit_tokens=replay),
                    (family, block_size, retention, full_mask, state_mask, local),
                )
                self.assertEqual(calls, [0, 1])

    def test_whole_page_lookup_covers_shorter_manager_masks(self):
        # A full lookup includes every aligned resume boundary, even when the
        # manager probes only recurrent checkpoints or sliding-window tails.
        for state_size, retention in itertools.product((16, 32), (None, 0, 32)):
            for state in (
                LegacyMambaSpec(
                    block_size=state_size, shapes=((4,),), dtypes=(torch.float32,), mamba_cache_mode="align"
                ),
                _sliding_spec(state_size, 2 * state_size),
            ):
                coord = self._coordinator(state, retention)
                step = coord.lcm_block_size
                original = coord.lookup_mask(4 * step)
                for limit in range(step, 4 * step, step):
                    for group, bounded in enumerate(coord.lookup_mask(limit)):
                        count = limit // coord.group_effective_block_sizes[group]
                        for index in range(count):
                            if bounded is None or bounded[index]:
                                assert original[group] is None or original[group][index]

    def test_zero_replay_limit_and_no_cross_lookup_existence_cache(self):
        state = LegacyMambaSpec(block_size=16, shapes=((4,),), dtypes=(torch.float32,), mamba_cache_mode="align")
        coord = self._coordinator(state)
        hashes = _hashes(1)
        present = True

        def query(group, group_hashes, mask):
            return group_hashes if present else []

        self.assertEqual(
            coord.find_reachable_hits_with_replay(hashes, 16, query, replay_token_limit=0),
            StoreLookupResult(16, replay_hit_tokens=0),
        )
        present = False
        self.assertEqual(
            coord.find_reachable_hits_with_replay(hashes, 16, query, replay_token_limit=0),
            StoreLookupResult(0, replay_hit_tokens=0),
        )


class _FakeCompressedManager(FullAttentionManager):
    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes,
        max_length,
        kv_cache_group_ids,
        block_pool,
        kv_cache_spec=None,
        drop_eagle_block=False,
        alignment_tokens=16,
        block_size=None,
        **kwargs,
    ):
        computed: tuple[list[object], ...] = tuple([] for _ in kv_cache_group_ids)
        logical_block_size = kv_cache_spec.block_size if block_size is None else block_size
        if logical_block_size != block_pool.hash_block_size:
            scale_factor = logical_block_size // block_pool.hash_block_size
            block_hashes = [
                block_hashes[index + scale_factor - 1]
                for index in range(0, len(block_hashes) // scale_factor * scale_factor, scale_factor)
            ]
        max_blocks = max_length // logical_block_size
        for block_hash in list(block_hashes)[:max_blocks]:
            cached = block_pool.get_cached_block(block_hash, kv_cache_group_ids)
            if not cached:
                break
            for blocks, block in zip(computed, cached):
                blocks.append(block)
        return computed, len(computed[0]) * logical_block_size


class _FakePrefixManager:
    """FA manager: contiguous prefix walk over externally cached blocks."""

    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes,
        max_length,
        kv_cache_group_ids,
        block_pool,
        kv_cache_spec,
        drop_eagle_block=False,
        alignment_tokens=16,
        **kwargs,
    ):
        computed: tuple[list[object], ...] = tuple([] for _ in kv_cache_group_ids)
        max_blocks = max_length // kv_cache_spec.block_size
        for block_hash in list(block_hashes)[:max_blocks]:
            cached = block_pool.get_cached_block(block_hash, kv_cache_group_ids)
            if not cached:
                break
            for blocks, block in zip(computed, cached):
                blocks.append(block)
        return computed, len(computed[0]) * kv_cache_spec.block_size


class TestAscendStoreCoordinator(unittest.TestCase):
    def test_group_geometry_must_be_explicit(self):
        groups = [KVCacheGroupSpec(["attention"], _full_spec(32))]
        with self.assertRaises(TypeError):
            AscendStoreCoordinator(groups, 32, 16)
        with self.assertRaises(TypeError):
            AscendStoreCoordinator(groups, 32, 16, group_block_sizes=[32])

    def test_partial_hash_hit_uses_existing_coordinator(self):
        """Hit arbitration changes alignment, not the physical cache page."""
        groups = [
            KVCacheGroupSpec(["attention"], _full_spec(32)),
            KVCacheGroupSpec(
                ["state"],
                LegacyMambaSpec(block_size=32, shapes=((1, 1),), dtypes=(torch.float32,), mamba_cache_mode="align"),
            ),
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
            KVCacheGroupSpec(["attention"], _full_spec(32)),
            KVCacheGroupSpec(
                ["state"],
                LegacyMambaSpec(block_size=32, shapes=((1, 1),), dtypes=(torch.float32,), mamba_cache_mode="align"),
            ),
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

    def test_compressed_group_hits_on_effective_granularity(self):
        block_hashes = _hashes(128)
        grouped_hash = get_block_hashes(block_hashes, group_block_size=128 * 128, hash_block_size=128)[0]
        coord = AscendStoreCoordinator(
            [KVCacheGroupSpec(["layer.0"], _full_spec(128 * 128))],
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
        if vllm_version_is("0.34.0"):
            group = KVCacheGroupSpec(["layer.0"], spec)
        else:
            from vllm.v1.kv_cache_interface import KVCacheGroup

            group = KVCacheGroup.from_layers({"layer.0": _FakeCompressedManager.layer_config(spec)})

        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.coordinator._get_manager_class",
            return_value=_FakeCompressedManager,
        ):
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

        self.assertEqual(coord.group_effective_specs[0].tokens_per_state, 128)
        self.assertEqual(hit_length, 128 * 128)

    def test_missing_required_group_returns_zero(self):
        block_hashes = _hashes(128)
        c1_exists = {(0, block_hash) for block_hash in block_hashes}
        coord = AscendStoreCoordinator(
            [
                KVCacheGroupSpec(["layer.0"], _full_spec(128)),
                KVCacheGroupSpec(["layer.1"], _full_spec(128 * 128)),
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
            [KVCacheGroupSpec(["layer.0"], _sliding_spec(block_size=128, sliding_window=256))],
            scheduler_block_size=512,
            hash_block_size=128,
            group_block_sizes=[128],
            group_cache_families=["c1"],
        )

        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.coordinator._reachable_block_mask",
            return_value=[False, False, False, True],
        ):
            masks = coord.store_mask(512)

        self.assertEqual(masks, ([False, False, False, True],))

    def test_whole_page_eagle_save_matches_external_lookup(self):
        # DeepSeek V4 layerwise: sparse retention, 128-token SWA and
        # 16K compressed pages. The scheduler, not the mask, drops the tail.
        coord = AscendStoreCoordinator(
            [KVCacheGroupSpec(["layer.0"], _sliding_spec(128, 256))],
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
            [KVCacheGroupSpec(["layer.0"], _sliding_spec(block_size=128, sliding_window=256))],
            scheduler_block_size=512,
            hash_block_size=128,
            group_block_sizes=[128],
            group_cache_families=["c1"],
            retention_interval=256,
        )
        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.coordinator._reachable_block_mask",
            return_value=[False, False, False, True],
        ) as reachable:
            masks = coord.lookup_mask(512)

        self.assertEqual(masks, ([False, False, False, True],))
        self.assertEqual(reachable.call_args.kwargs["retention_interval"], 256)
        self.assertEqual(list(reachable.call_args.kwargs["reachable_boundaries"]), [512])

    def test_reachable_mask_preserves_optional_kwargs_for_flexible_signature(self):
        class FlexibleManager:
            @staticmethod
            def reachable_block_mask(
                start_block,
                end_block,
                alignment_tokens,
                kv_cache_spec,
                use_eagle,
                retention_interval=None,
                **kwargs,
            ):
                return [retention_interval, kwargs["num_prompt_tokens"]]

        result = _reachable_block_mask(
            FlexibleManager,
            start_block=0,
            end_block=8,
            alignment_tokens=128,
            kv_cache_spec=None,
            use_eagle=False,
            retention_interval=256,
            num_prompt_tokens=1024,
        )

        self.assertEqual(result, [256, 1024])

    def test_mamba_replay_boundary_and_partial_prefix_lookup(self):
        from vllm.v1.core.single_type_kv_cache_manager import MambaManager

        if "reachable_boundaries" not in inspect.signature(MambaManager.reachable_block_mask).parameters:
            self.skipTest("requires the reachable_boundaries vLLM API")
        spec = LegacyMambaSpec(block_size=256, shapes=((1,),), dtypes=(torch.float32,), mamba_cache_mode="align")
        for interval in [0, 512, None]:
            with self.subTest(retention_interval=interval):
                coord = AscendStoreCoordinator(
                    [KVCacheGroupSpec(["attention"], _full_spec(256)), KVCacheGroupSpec(["state"], spec)],
                    scheduler_block_size=256,
                    hash_block_size=256,
                    group_block_sizes=[256, 256],
                    group_cache_families=["default", "default"],
                    retention_interval=interval,
                )
                coord.enable_partial_hash_hits = True
                self.assertEqual(coord.store_mask(1024, num_prompt_tokens=769)[1], [False] * 4)
                hashes = _hashes(4)

                def query(group_id, group_hashes, mask):
                    # A shorter request published only its 768-token checkpoint.
                    return [
                        h for i, h in enumerate(group_hashes) if (mask is None or mask[i]) and (group_id == 0 or i == 2)
                    ]

                self.assertEqual(coord.find_reachable_hit_tokens(hashes, 1024, query), 768)

    def test_legacy_reachable_mask_ignores_new_boundary_argument(self):
        class LegacyManager:
            @staticmethod
            def reachable_block_mask(
                start_block,
                end_block,
                alignment_tokens,
                kv_cache_spec,
                use_eagle,
                retention_interval=None,
                num_prompt_tokens=None,
            ):
                return [retention_interval, num_prompt_tokens]

        result = _reachable_block_mask(
            LegacyManager,
            start_block=0,
            end_block=1,
            alignment_tokens=128,
            kv_cache_spec=None,
            use_eagle=False,
            retention_interval=0,
            num_prompt_tokens=129,
            reachable_boundaries=(128,),
        )
        self.assertEqual(result, [0, 129])

    def test_store_mask_propagates_eagle_to_same_spec_siblings(self):
        calls = []

        def fake_reachable_block_mask(*args, **kwargs):
            calls.append((kwargs.get("use_eagle"), tuple(kwargs["reachable_boundaries"])))
            return [True, False, True, False]

        shared_spec = _sliding_spec(block_size=128, sliding_window=256)
        coord = AscendStoreCoordinator(
            [
                KVCacheGroupSpec(["layer.0"], shared_spec),
                KVCacheGroupSpec(["layer.mtp"], shared_spec, is_eagle_group=True),
            ],
            scheduler_block_size=512,
            hash_block_size=128,
            group_block_sizes=[128, 128],
            group_cache_families=["c1", "c1"],
        )

        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.coordinator._reachable_block_mask",
            side_effect=fake_reachable_block_mask,
        ):
            masks = coord.store_mask(512)

        expected_drop = True if vllm_version_is("0.34.0") else None
        self.assertEqual(calls, [(expected_drop, (512,)), (expected_drop, (512,))])
        self.assertEqual(masks, ([True, False, True, False], [True, False, True, False]))

    def test_reachable_mask_cache_preserves_inputs_and_caller_isolation(self):
        coord = AscendStoreCoordinator(
            [KVCacheGroupSpec(["layer.0"], _sliding_spec(16, 32))],
            scheduler_block_size=16,
            hash_block_size=16,
            group_block_sizes=[16],
            group_cache_families=["c1"],
        )
        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.coordinator._reachable_block_mask",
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
            [KVCacheGroupSpec(["layer.0"], _full_spec(block_size=512))],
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
            [KVCacheGroupSpec(["layer.0"], _sliding_spec(block_size=128, sliding_window=256))],
            scheduler_block_size=256,
            hash_block_size=128,
            group_block_sizes=[128],
            group_cache_families=["c1"],
        )
        calls: list[tuple[int, list, list | None]] = []

        def query_group_hits(group_id, group_block_hashes, lookup_mask):
            calls.append((group_id, list(group_block_hashes), list(lookup_mask) if lookup_mask is not None else None))
            return []

        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.coordinator._reachable_block_mask",
            return_value=[False, True],
        ):
            hit = coord.find_reachable_hit_tokens(_hashes(2), 256, query_group_hits)

        self.assertEqual(hit, 0)
        self.assertEqual(calls, [(0, _hashes(2), [False, True])])

    def test_hit_length_derived_from_callback_hits(self):
        coord = AscendStoreCoordinator(
            [KVCacheGroupSpec(["layer.0"], _full_spec(128))],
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
        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.coordinator._get_manager_class",
            return_value=_FakePrefixManager,
        ):
            coord = AscendStoreCoordinator(
                [KVCacheGroupSpec(["layer.0"], _full_spec(128))],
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
