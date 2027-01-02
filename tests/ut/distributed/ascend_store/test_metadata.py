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

import unittest
from copy import copy
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402

# isort: split
import torch
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, MambaSpec

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    LayerPoolKey,
    masked_block_runs,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendConnectorMetadata,
    ChunkedTokenDatabase,
    KeyMetadata,
    LoadSpec,
    PoolKey,
    ReqMeta,
    RequestTracker,
    get_block_hashes,
    get_engine_transfer_config,
    get_group_block_size,
    get_group_cache_family,
    get_sharded_mamba_group_ids,
    infer_cache_transfer_granularity,
    infer_dcp_mismatch_info,
    infer_group_block_sizes,
    infer_tp_mismatch_info,
    uses_hybrid_kv_cache,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_keys import (
    parse_model_name_and_hash_from_whole_block_key,
)


@pytest.mark.parametrize(
    "layer_id,start,end,byte_offset,byte_count",
    [(1, 0, 16, 0, 160), (2, 20, 28, 40, 80), (3, 0, 16, 0, 160)],
)
# Verify multi-layer cache addresses use the selected layer and byte range.
def test_multilayer_addresses(layer_id, start, end, byte_offset, byte_count):
    db = ChunkedTokenDatabase([KeyMetadata("llama", 0, 0, 0)], [16], None)
    bases = [10000 * (index + 1) for index in range(8)]
    db.set_group_buffers({0: bases}, {0: [160, 320] * 4}, group_num_layers={0: 4})
    addresses, sizes, block_id = db.prepare_value_layer(start, end, [5, 7], layer_id)
    expected_block = 5 if start == 0 else 7
    assert block_id == expected_block
    assert addresses == [
        bases[2 * layer_id] + expected_block * 160 + byte_offset,
        bases[2 * layer_id + 1] + expected_block * 320 + 2 * byte_offset,
    ]
    assert sizes == [byte_count, 2 * byte_count]


@pytest.mark.parametrize("layer_id", [-1, 4, 99])
# Verify invalid layer IDs do not alias another layer buffer.
def test_invalid_layer_does_not_alias_another_layer(layer_id):
    db = ChunkedTokenDatabase([KeyMetadata("llama", 0, 0, 0)], [16], None)
    db.set_group_buffers({0: [1000, 2000, 3000, 4000]}, {0: [160] * 4}, group_num_layers={0: 4})
    assert db.prepare_value_layer(0, 16, [5], layer_id) == ([], [], 0)


@pytest.mark.parametrize("partitions", [[1, 3], [0, 4], [1, 1, 2]])
# Verify uneven and empty PP partitions preserve every key, address, and size.
def test_uneven_pp_partitions_preserve_all_entries(partitions):
    db = ChunkedTokenDatabase([KeyMetadata("llama", 0, 0, 0)], [16], partitions)
    db.set_group_buffers({0: list(range(8))}, {0: [16] * 8}, group_num_layers={0: 4})
    keys = ["model@pp_rank:0@hash-a", "model@pp_rank:0@hash-b"]
    addresses = [list(range(8)), list(range(100, 108))]
    sizes = [[16] * 8, [32] * 8]
    actual_keys, actual_addresses, actual_sizes = db.decode_adaptor_prefill_pp(keys, addresses, sizes)
    width = len(partitions)
    assert len(actual_keys) == 2 * width
    for chunk in range(2):
        rows = slice(chunk * width, (chunk + 1) * width)
        assert actual_keys[rows] == [keys[chunk].replace("@pp_rank:0", f"@pp_rank:{rank}") for rank in range(width)]
        assert [len(row) for row in actual_addresses[rows]] == [2 * count for count in partitions]
        assert [value for row in actual_addresses[rows] for value in row] == addresses[chunk]
        assert [value for row in actual_sizes[rows] for value in row] == sizes[chunk]
    assert addresses == [list(range(8)), list(range(100, 108))]


@pytest.mark.parametrize("is_last_chunk", [None, False, True])
@pytest.mark.parametrize("discard_partial_chunks,expected_tokens", [(True, 16), (False, 20)])
# Verify bytes hashes and final partial chunks across all is_last_chunk states.
def test_bytes_hashes_and_final_partial_chunk(is_last_chunk, discard_partial_chunks, expected_tokens):
    hashes = [b"\x00\xff", b"\x80\x01"]
    tracker = RequestTracker("partial", token_len=20, allocated_block_ids=[5, 7], token_ids=list(range(20)))
    meta = ReqMeta.from_request_tracker(
        tracker,
        cache_transfer_granularity=16,
        block_hashes=hashes,
        is_last_chunk=is_last_chunk,
        discard_partial_chunks=discard_partial_chunks,
    )
    assert meta is not None and meta.can_save
    assert meta.is_last_chunk is is_last_chunk
    assert meta.block_hashes == hashes
    assert meta.token_len_chunk == meta.save_end_token == tracker.num_saved_tokens == expected_tokens
    assert meta.target_token_len == 20
    assert meta.token_ids == list(range(expected_tokens))
    tracker.token_ids[0] = 999
    assert meta.token_ids[0] == 0


class TestCacheLayoutHelpers(unittest.TestCase):
    def test_engine_transfer_config_uses_planner_then_core_context_then_child(self):
        child, engine, planner = object(), object(), object()
        config = SimpleNamespace(kv_transfer_config=child)
        current = SimpleNamespace(kv_transfer_config=engine)
        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata.get_current_vllm_config_or_none",
            return_value=current,
        ):
            self.assertIs(get_engine_transfer_config(config, SimpleNamespace(kv_transfer_config=planner)), planner)
            self.assertIs(get_engine_transfer_config(config, SimpleNamespace()), engine)
        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata.get_current_vllm_config_or_none",
            return_value=None,
        ):
            self.assertIs(get_engine_transfer_config(config, SimpleNamespace()), child)

    @staticmethod
    def _attn_group(name: str, block_size: int, *, dcp_sharded: bool = True) -> KVCacheGroup:
        spec = AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32, dcp_sharded=dcp_sharded
        )
        return KVCacheGroup.from_layers({name: FullAttentionManager.layer_config(spec)})

    def test_sharded_mamba_groups_exclude_tp_replicas(self):
        mamba_spec = MambaSpec(shapes=((4,),), dtypes=(torch.float32,), block_size=16)
        mamba_cfg = MambaManager.config(enable_prefix_caching=True)
        config = SimpleNamespace(
            kv_cache_groups=[
                self._attn_group("layer.0", 16),
                KVCacheGroup({"layer.1": mamba_spec}, mamba_cfg, 16),
                KVCacheGroup({"layer.2": replace(mamba_spec, tp_replicated=True)}, mamba_cfg, 16),
                KVCacheGroup({"layer.3": mamba_spec, "layer.3b": mamba_spec}, mamba_cfg, 16),
            ]
        )
        self.assertEqual(get_sharded_mamba_group_ids(config), {1, 3})

    def test_uses_hybrid_kv_cache(self):
        groups = [self._attn_group("layer.0", 16), self._attn_group("layer.1", 32)]
        scheduler_config = SimpleNamespace(disable_hybrid_kv_cache_manager=False)
        self.assertTrue(uses_hybrid_kv_cache(scheduler_config, groups))
        self.assertFalse(
            uses_hybrid_kv_cache(scheduler_config, [self._attn_group("layer.0", 16), self._attn_group("layer.1", 16)])
        )
        self.assertTrue(
            uses_hybrid_kv_cache(
                scheduler_config,
                [
                    self._attn_group("layer.0", 16, dcp_sharded=True),
                    self._attn_group("layer.1", 16, dcp_sharded=False),
                ],
            )
        )
        self.assertFalse(uses_hybrid_kv_cache(scheduler_config, []))

    def test_uses_hybrid_kv_cache_disabled(self):
        groups = [self._attn_group("layer.0", 16), self._attn_group("layer.1", 32)]
        scheduler_config = SimpleNamespace(disable_hybrid_kv_cache_manager=True)
        self.assertFalse(uses_hybrid_kv_cache(scheduler_config, groups))

    def test_infer_group_block_sizes(self):
        groups = [self._attn_group("layer.0", 16), self._attn_group("layer.1", 32)]
        self.assertEqual(infer_group_block_sizes(8, groups), [16, 32])
        self.assertEqual(infer_group_block_sizes(8, []), [8])

    def test_get_group_cache_family(self):
        self.assertEqual(get_group_cache_family(["c1", "c2"], 1), "c2")
        self.assertEqual(get_group_cache_family(["c1"], 3), "default")

    def test_get_group_block_size(self):
        self.assertEqual(get_group_block_size([16, 32], 1), 32)

    def test_get_group_block_size_out_of_range(self):
        self.assertEqual(get_group_block_size([16, 32], 5), 16)

    def test_infer_cache_transfer_granularity(self):
        self.assertEqual(infer_cache_transfer_granularity([16, 32], 32, [0, 1]), 32)


class TestMaskedBlockRuns(unittest.TestCase):
    def test_none_mask_returns_single_run(self):
        self.assertEqual(masked_block_runs(None, 1, 5), [(1, 5)])

    def test_sparse_mask_splits_into_runs(self):
        mask = [False, True, False, True, True]
        self.assertEqual(masked_block_runs(mask, 0, 5), [(1, 2), (3, 5)])

    def test_empty_range_returns_no_runs(self):
        self.assertEqual(masked_block_runs([True, True], 2, 2), [])
        self.assertEqual(masked_block_runs(None, 3, 1), [])

    def test_blocks_beyond_mask_length_are_allowed(self):
        self.assertEqual(masked_block_runs([False, True], 0, 4), [(1, 4)])

    def test_all_disallowed_mask_returns_no_runs(self):
        self.assertEqual(masked_block_runs([False, False], 0, 2), [])


class TestPoolKey(unittest.TestCase):
    def setUp(self):
        self.meta = KeyMetadata("llama", 1, 3, 0)

    def test_hash_equal(self):
        k1 = PoolKey(self.meta, "abc123")
        k2 = PoolKey(self.meta, "abc123")
        self.assertEqual(hash(k1), hash(k2))

    def test_hash_diff(self):
        k1 = PoolKey(self.meta, "abc123")
        k2 = PoolKey(self.meta, "def456")
        self.assertNotEqual(hash(k1), hash(k2))

    def test_to_string(self):
        k = PoolKey(self.meta, "hash1")
        s = k.to_string()
        self.assertEqual(
            s,
            "llama@dcp:3@head_or_tp_rank:1@pp_rank:0@group:0@cache_role:kv@cache_family:default@hash1",
        )

    def test_cache_partitions_use_distinct_keys(self):
        key = PoolKey(self.meta, "hash1")
        for field, value in (
            ("model_name", "other-model"),
            ("head_or_tp_rank", 2),
            ("dcp_rank", 0),
            ("pp_rank", 1),
            ("kv_cache_group_id", 1),
            ("cache_role", "state"),
            ("cache_family", "swa"),
        ):
            with self.subTest(field=field):
                other = PoolKey(replace(self.meta, **{field: value}), "hash1")
                self.assertNotEqual(key.to_string(), other.to_string())
                self.assertNotEqual(key, other)

    def test_split_layers(self):
        k = PoolKey(self.meta, "hash1")
        layers = k.split_layers(3)
        self.assertEqual(len(layers), 3)
        for i, lk in enumerate(layers):
            self.assertIsInstance(lk, LayerPoolKey)
            self.assertEqual(lk.layer_id, i)
            self.assertEqual(lk.chunk_hash, "hash1")


class TestWholeBlockKeyParser(unittest.TestCase):
    """``parse_model_name_and_hash_from_whole_block_key`` stays in sync with the
    whole-block layouts of ``PoolKey.to_string`` and ``_get_key_prefix``."""

    AT_MODELS = ["llama", "Qwen3-32B", "model@cp-span-v2", "foo@bar@baz"]
    MARKER_MODELS = [
        "m@dcp:5",
        "x@group:",
        "y@head_or_tp_rank:2",
        "z@pp_rank:9",
        "w@cache_role:kv",
        "v@cache_family:swa",
    ]
    # Chunk hash is opaque (hex-ness must not be required); both layouts pin
    # the suffix order. Right-to-left marker stripping keeps '@' model names.
    VARIANTS = [("a" * 64, "kv", "default", 0), ("pd_state_128_DEADBEef", "state", "swa", 2)]

    def test_roundtrip_preserves_model_and_opaque_hash(self):
        for model in [*self.AT_MODELS, *self.MARKER_MODELS]:
            for chunk_hash, role, family, group in self.VARIANTS:
                with self.subTest(model=model, chunk_hash=chunk_hash):
                    meta = replace(
                        KeyMetadata(model, 1, 3, 0), cache_role=role, cache_family=family, kv_cache_group_id=group
                    )
                    key = PoolKey(meta, chunk_hash).to_string()
                    self.assertEqual(parse_model_name_and_hash_from_whole_block_key(key), (model, chunk_hash))
        # ChunkedTokenDatabase emits the same suffix layout; prefix + hash parses.
        db = ChunkedTokenDatabase([KeyMetadata("llama", 1, 3, 0)], [16], None)
        self.assertEqual(
            parse_model_name_and_hash_from_whole_block_key(db._get_key_prefix(0) + "hash1"), ("llama", "hash1")
        )

    def test_malformed_keys_return_none(self):
        standard = PoolKey(KeyMetadata("llama", 1, 3, 0), "hash1").to_string()
        cases = {
            "empty": "",
            "at_only": "@",
            "no_at_sign": "plainkey",
            "single_field": "a@b",
            "empty_hash": standard[:-5],
            "layerwise_key": LayerPoolKey(KeyMetadata("llama", 1, 3, 0), "hash1", 5).to_string(),
            # An '@' inside the chunk hash lands in the cache_family value.
            "hash_with_at": standard + "@extra",
            "empty_model": standard[len("llama") :],
        }
        # Marker values are plain strings so f-string concatenation and mypy
        # both see tuple[str, str] across the two loops (3 stays "3").
        for marker, value in (("@dcp:", "3"), ("@head_or_tp_rank:", "1"), ("@pp_rank:", "0"), ("@group:", "0")):
            cases[f"missing{marker}"] = standard.replace(f"{marker}{value}", "", 1)
            cases[f"empty{marker}"] = standard.replace(f"{marker}{value}", marker, 1)
        for marker, value in (("@cache_role:", "kv"), ("@cache_family:", "default")):
            cases[f"missing{marker}"] = standard.replace(f"{marker}{value}", "", 1)
            cases[f"empty{marker}"] = standard.replace(f"{marker}{value}", marker, 1)
        for name, key in cases.items():
            with self.subTest(case=name):
                # None, never an exception: group tagging degrades on it.
                self.assertIsNone(parse_model_name_and_hash_from_whole_block_key(key))

    def test_non_string_inputs_follow_the_documented_contract(self):
        # Falsy returns None; other non-strings raise (bytes TypeError from
        # bytes.rfind(str), AttributeError for missing rfind) instead of a
        # silent None that would hide caller bugs.
        falsy_values: tuple[Any, ...] = ("", b"", None, 0, [], {})
        for falsy in falsy_values:
            with self.subTest(falsy=falsy):
                self.assertIsNone(parse_model_name_and_hash_from_whole_block_key(cast(Any, falsy)))
        with self.assertRaises(TypeError):
            parse_model_name_and_hash_from_whole_block_key(cast(Any, b"llama@dcp:3@hash1"))
        with self.assertRaises(AttributeError):
            parse_model_name_and_hash_from_whole_block_key(cast(Any, 1))


class TestLayerPoolKey(unittest.TestCase):
    def test_hash(self):
        meta = KeyMetadata("model", 0, 0, 0)
        k1 = LayerPoolKey(meta, "h1", 0)
        k2 = LayerPoolKey(meta, "h1", 1)
        self.assertNotEqual(hash(k1), hash(k2))

    def test_to_string_contains_layer_id(self):
        meta = KeyMetadata("model", 0, 0, 0)
        k = LayerPoolKey(meta, "h1", 5)
        s = k.to_string()
        self.assertIn("@dcp:0", s)
        self.assertIn("@layer_id:5", s)
        self.assertIn("model", s)
        self.assertTrue(s.endswith("@h1"))


class TestChunkedTokenDatabase(unittest.TestCase):
    def setUp(self):
        self.meta = KeyMetadata("llama", 0, 0, 0)
        self.db = ChunkedTokenDatabase([self.meta], block_size=[16], partitions=None)
        self.db.set_group_buffers({0: [1000, 2000]}, {0: [160, 320]}, group_num_layers={0: 1})

    def test_make_key_by_hash(self):
        key = self.db._make_key_by_hash("abc")
        self.assertIsInstance(key, PoolKey)
        self.assertEqual(key.chunk_hash, "abc")

    def test_process_tokens_empty(self):
        result = list(self.db.process_tokens(32, []))
        self.assertEqual(result, [])

    def test_process_tokens_with_str_hashes(self):
        hashes = ["aaa", "bbb"]
        result = list(self.db.process_tokens(32, hashes))
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0][0], 0)  # start
        self.assertEqual(result[0][1], 16)  # end
        self.assertEqual(result[1][0], 16)
        self.assertEqual(result[1][1], 32)

    def test_process_tokens_with_bytes_hashes(self):
        hashes = [b"\xaa\xbb", b"\xcc\xdd"]
        result = list(self.db.process_tokens(32, hashes))
        self.assertEqual(len(result), 2)

    def test_process_tokens_with_mask(self):
        hashes = ["a", "b", "c"]
        result = list(self.db.process_tokens(48, hashes, mask_num=16))
        # first chunk (start=0 < mask_num=16) should be skipped
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0][0], 16)

    def test_process_tokens_with_tail_clipped_block_ids_maps_tail_chunks(self):
        db = ChunkedTokenDatabase([self.meta], block_size=[128], partitions=None)
        hashes = [bytes([idx % 251]) * 32 for idx in range(128)]
        predicate = MagicMock(return_value=True)

        result = list(
            db.process_token_key_strings_with_block_ids(
                128 * 128,
                hashes,
                [1000, 1001, 1002, 1003],
                chunk_filter=predicate,
            )
        )

        self.assertEqual(
            [start for start, _, _, _, _ in result],
            [124 * 128, 125 * 128, 126 * 128, 127 * 128],
        )
        self.assertEqual(
            [block_id for _, _, _, _, block_id in result],
            [1000, 1001, 1002, 1003],
        )
        self.assertEqual(predicate.call_count, 4)

    def test_process_tokens_token_len_shorter_than_all_blocks(self):
        hashes = ["a", "b", "c", "d"]
        # token_len=32 means only first 2 blocks valid
        result = list(self.db.process_tokens(32, hashes))
        self.assertEqual(len(result), 2)

    def test_process_tokens_selects_terminal_group_hash(self):
        db = ChunkedTokenDatabase([self.meta], block_size=[16], partitions=None, hash_block_size=8)
        result = list(db.process_tokens(32, ["a", "b", "c", "d"]))
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0][2].chunk_hash, "b")

    def test_key_strings_match_pool_keys(self):
        hashes = ["aaa", "bbb", "ccc"]
        pool_keys = list(self.db.process_tokens(40, hashes))
        self.assertEqual(
            list(self.db.process_token_key_strings(40, hashes)),
            [
                (start, end, key.to_string(), hash_val)
                for (start, end, key), hash_val in zip(pool_keys, hashes, strict=True)
            ],
        )

        block_ids = [5, 6]
        self.assertEqual(
            list(self.db.process_token_key_strings_with_block_ids(32, hashes, block_ids)),
            [
                (start, end, key.to_string(), hash_val, block_id)
                for (start, end, key), hash_val, block_id in zip(pool_keys[:2], hashes[:2], block_ids, strict=True)
            ],
        )

    def test_direct_keys_preserve_multigroup_layerwise_key_semantics(self):
        group_metadata = [
            KeyMetadata("llama", 0, 0, 0),
            KeyMetadata("llama", 1, 0, 0),
        ]
        db = ChunkedTokenDatabase(group_metadata, block_size=[16, 64], partitions=None, hash_block_size=16)
        db.set_group_buffers(
            {0: [1000], 1: [2000]},
            {0: [160], 1: [320]},
            group_cache_families={0: "c1", 1: "c2"},
            group_num_layers={0: 2, 1: 2},
        )
        hashes = ["a", "b", "c", "d"]

        pool_key_result = list(db.process_tokens(64, hashes, kv_cache_group_id=1))
        direct_key_result = list(db.process_token_key_strings(64, hashes, kv_cache_group_id=1))

        self.assertEqual(len(pool_key_result), 1)
        self.assertEqual(
            direct_key_result[0][:3],
            (pool_key_result[0][0], pool_key_result[0][1], pool_key_result[0][2].to_string()),
        )
        layer_key = pool_key_result[0][2].split_layers(2)[1]
        self.assertIn("@group:1@cache_role:kv@cache_family:c2@layer_id:1", layer_key.to_string())

    def test_key_strings_shard_by_absolute_block_index(self):
        # Ownership keys on the absolute chunk index, so a chunk_filter that
        # differs across ranks (divergent save frontiers) cannot reassign a
        # block to a different shard.
        hashes = ["a", "b", "c", "d"]
        store_mask = [True, False, True, True]
        predicates = (
            MagicMock(return_value=True),
            MagicMock(side_effect=lambda start: start != 0),
        )
        for predicate in predicates:
            with self.subTest(predicate=predicate):
                result = list(
                    self.db.process_token_key_strings_with_block_ids(
                        64,
                        hashes,
                        [10, 11, 12, 13],
                        chunk_mask=store_mask,
                        chunk_filter=predicate,
                        shard_rank=1,
                        shard_size=2,
                    )
                )
                # chunk 3 owns shard 1 regardless of whether chunk 0 passed
                # the filter.
                self.assertEqual([(start, end, block_id) for start, end, _, _, block_id in result], [(48, 64, 13)])
                self.assertEqual(predicate.call_count, 3)

    def test_lookup_mask_start_and_short_mask_bounds(self):
        for mask, expected in ((None, [32, 48]), ([], []), ([True, True, True], [32])):
            with self.subTest(mask=mask):
                result = list(self.db.process_token_key_strings(64, ["a", "b", "c", "d"], mask_num=17, chunk_mask=mask))
                self.assertEqual([item[0] for item in result], expected)

    def test_compressed_keys_use_logical_spans_and_values_use_physical_rows(self):
        db = ChunkedTokenDatabase(
            [self.meta],
            block_size=[512],
            partitions=None,
            hash_block_size=128,
        )
        db.set_group_buffers(
            {0: [1000]},
            {0: [1024]},
            group_cache_families={0: "c4"},
            group_num_layers={0: 1},
        )
        hashes = [bytes([idx]) * 32 for idx in range(8)]

        chunks = list(
            db.process_tokens(
                1024,
                hashes,
                kv_cache_group_id=0,
                cache_family="c4",
            )
        )
        self.assertEqual(
            [(start, end) for start, end, _ in chunks],
            [(0, 512), (512, 1024)],
        )

        first_addr, first_size, first_block = db.prepare_value(
            0,
            512,
            [5, 6],
            kv_cache_group_id=0,
        )
        second_addr, second_size, second_block = db.prepare_value(
            512,
            1024,
            [5, 6],
            kv_cache_group_id=0,
        )
        self.assertEqual((first_block, second_block), (5, 6))
        self.assertEqual(
            (first_addr, second_addr),
            ([1000 + 5 * 1024], [1000 + 6 * 1024]),
        )
        self.assertEqual((first_size, second_size), ([1024], [1024]))

    def test_get_block_hashes_selects_terminal_str_hashes(self):
        result = get_block_hashes(["a", "b", "c", "d"], group_block_size=32, hash_block_size=16)
        self.assertEqual(list(result), ["b", "d"])

    def test_get_block_hashes_selects_terminal_byte_hashes(self):
        result = get_block_hashes([b"a", b"b", b"c", b"d"], group_block_size=32, hash_block_size=16)
        self.assertEqual(list(result), [b"b", b"d"])

    def test_prepare_value(self):
        addr, size, block_id = self.db.prepare_value(0, 16, [5, 6, 7])
        self.assertEqual(block_id, 5)
        self.assertEqual(len(addr), 2)
        self.assertEqual(addr[0], 1000 + 5 * 160)
        self.assertEqual(addr[1], 2000 + 5 * 320)
        self.assertEqual(size[0], 160)
        self.assertEqual(size[1], 320)

    def test_prepare_value_partial_block(self):
        addr, size, block_id = self.db.prepare_value(0, 8, [5])
        self.assertEqual(size[0], 80)  # 160/16*8
        self.assertEqual(size[1], 160)  # 320/16*8

    def test_prepare_value_cached_layout_preserves_segmented_strides(self):
        # Two physical segments per logical block, with padding between blocks.
        class CountingSegments(list[tuple[int, int]]):
            accesses = 0

            def __getitem__(self, key):
                self.accesses += 1
                return super().__getitem__(key)

        segments = CountingSegments([(0, 2), (0, 2), (1, 2), (1, 2)])
        self.db.set_group_buffers(
            {0: [1000, 2000, 3000, 4000]},
            {0: [80, 160]},
            {0: [512, 1024]},
            group_cache_entry_segments={0: segments},
        )
        self.assertEqual(segments.accesses, 4)
        for block_id in (5, 9, 0):
            with self.subTest(block_id=block_id):
                addresses, sizes, actual_id = self.db.prepare_value(32, 48, [], block_id=block_id)
                self.assertEqual(actual_id, block_id)
                self.assertEqual(
                    addresses,
                    [
                        1000 + block_id * 512,
                        2000 + block_id * 1024,
                        3000 + block_id * 512,
                        4000 + block_id * 1024,
                    ],
                )
                self.assertEqual(sizes, [80, 160, 80, 160])
                # Backends may modify their returned lists.
                addresses.clear()
                sizes.clear()
                self.assertEqual(segments.accesses, 4)
        self.assertEqual(self.db.prepare_value(4, 12, [5]), ([3600, 7200, 5560, 9120], [40, 80, 40, 80], 5))
        self.assertEqual(segments.accesses, 8)
        self.assertEqual(self.db.prepare_value(0, 16, [], cache_role="state", block_id=5), ([], [], 5))

    def test_prepare_value_reregister_invalidates_cached_addresses(self):
        old_result = self.db.prepare_value(0, 16, [5])
        in_flight_results = []
        db = self.db

        class InterleavedSegments(list[tuple[int, int]]):
            def __getitem__(self, key):
                # Simulate a transfer reading while registration builds the new snapshot.
                in_flight_results.append(db.prepare_value(0, 16, [5]))
                return super().__getitem__(key)

        self.db.set_group_buffers(
            {0: [3000]}, {0: [640]}, {0: [1024]}, group_cache_entry_segments={0: InterleavedSegments([(0, 1)])}
        )
        self.assertEqual(in_flight_results, [old_result])
        for block_id in (5, 7):
            self.assertEqual(
                self.db.prepare_value(0, 16, [block_id]),
                ([3000 + block_id * 1024], [640], block_id),
            )

    def test_prepare_value_keeps_group_layouts_separate(self):
        db = ChunkedTokenDatabase([self.meta, self.meta], [16, 64], partitions=None)
        db.set_group_buffers({0: [1000], 1: [2000]}, {0: [160], 1: [640]})
        for block_id in (3, 7):
            for group, block_size, base, length in ((0, 16, 1000, 160), (1, 64, 2000, 640)):
                self.assertEqual(
                    db.prepare_value(0, block_size, [block_id], kv_cache_group_id=group),
                    ([base + block_id * length], [length], block_id),
                )

    def test_prepare_value_uses_block_id_override(self):
        addr, size, block_id = self.db.prepare_value(64, 80, [5], block_id=99)
        self.assertEqual(block_id, 99)
        self.assertEqual(addr[0], 1000 + 99 * 160)
        self.assertEqual(addr[1], 2000 + 99 * 320)
        self.assertEqual(size[0], 160)
        self.assertEqual(size[1], 320)

    def test_prepare_value_layer(self):
        addr, size, block_id = self.db.prepare_value_layer(0, 16, [5, 6], layer_id=0)
        self.assertEqual(block_id, 5)
        self.assertEqual(len(addr), 2)
        # layer_id=0, entries_per_layers=2 => group_addrs[0] and group_addrs[1]
        self.assertEqual(addr[0], 1000 + 5 * 160)
        self.assertEqual(addr[1], 2000 + 5 * 320)

    def test_prepare_value_layer_selects_group_with_segmented_partial_range(self):
        db = ChunkedTokenDatabase([self.meta, self.meta], [16, 16], None)
        db.set_group_buffers(
            {1: [1000, 2000, 3000]},
            {1: [80, 80, 160]},
            {1: [100, 100, 200]},
            group_num_layers={1: 2},
            group_layer_cache_entry_offsets={1: [0, 2, 3]},
            group_cache_entry_segments={1: [(0, 2), (1, 2), (0, 1)]},
        )
        self.assertEqual(db.prepare_value_layer(4, 12, [2], 0, kv_cache_group_id=1), ([1240, 2200], [40, 40], 2))
        self.assertEqual(db.prepare_value_layer(4, 12, [2], 1, kv_cache_group_id=1), ([3440], [80], 2))
        self.assertEqual(db.prepare_value(4, 12, [2], kv_cache_group_id=1), ([1240, 2200, 3440], [40, 40, 80], 2))

    def test_prepare_value_layer_broadcasts_descriptor_lengths_and_strides(self):
        db = ChunkedTokenDatabase([self.meta, self.meta], [16, 16], None)
        db.set_group_buffers(
            {1: [1000, 2000, 3000, 4000]},
            {1: [160]},
            {1: [200]},
            group_num_layers={1: 2},
        )
        self.assertEqual(db.prepare_value_layer(0, 8, [2], 1, kv_cache_group_id=1), ([3400, 4400], [80, 80], 2))

    def test_decode_adaptor_prefill_pp_no_partitions(self):
        key, addr, size = self.db.decode_adaptor_prefill_pp(["k1"], [[1, 2]], [[10, 20]])
        self.assertEqual(key, ["k1"])

    def test_decode_adaptor_prefill_pp_single_partition(self):
        db = ChunkedTokenDatabase([self.meta], [16], partitions=[4])
        key, addr, size = db.decode_adaptor_prefill_pp(["k1"], [[1, 2]], [[10, 20]])
        self.assertEqual(key, ["k1"])

    def test_decode_adaptor_prefill_pp_multi_partition(self):
        db = ChunkedTokenDatabase([self.meta], [16], partitions=[2, 2])
        db.set_group_buffers({0: [1000, 2000]}, {0: [160, 320]})
        keys = ["k1@pp_rank:0"]
        addrs = [[1, 2, 3, 4, 5, 6, 7, 8]]
        sizes = [[10, 20, 30, 40, 50, 60, 70, 80]]
        new_keys, new_addrs, new_sizes = db.decode_adaptor_prefill_pp(keys, addrs, sizes)
        self.assertEqual(len(new_keys), 2)
        self.assertIn("@pp_rank:0", new_keys[0])
        self.assertIn("@pp_rank:1", new_keys[1])


class TestLoadSpec(unittest.TestCase):
    def test_token_len(self):
        self.assertEqual(LoadSpec(10, 20, True).token_len, 0)
        self.assertEqual(LoadSpec(0, 0, False, token_len=128).token_len, 128)


class TestRequestTracker(unittest.TestCase):
    def test_update_with_list(self):
        tracker = RequestTracker(req_id="r1", token_len=16, allocated_block_ids=[1, 2])
        tracker.update([3, 4])
        self.assertEqual(tracker.allocated_block_ids, [1, 2, 3, 4])

    def test_update_with_tuple(self):
        tracker = RequestTracker(req_id="r1", token_len=16, allocated_block_ids=[1])
        tracker.update(([5, 6], [7, 8]))
        self.assertEqual(tracker.allocated_block_ids, [1, 5, 6])

    def test_update_with_empty(self):
        tracker = RequestTracker(req_id="r1", token_len=16, allocated_block_ids=[1])
        tracker.update([])
        self.assertEqual(tracker.allocated_block_ids, [1])

    def test_update_invalid_type(self):
        tracker = RequestTracker(req_id="r1", token_len=16, allocated_block_ids=[1])
        with self.assertRaises(ValueError):
            tracker.update("invalid")  # type: ignore[arg-type]

    def test_update_mamba_with_tuple(self):
        tracker = RequestTracker(
            req_id="r1", token_len=16, allocated_block_ids_by_group=[[1], [2], [3], [4]], block_sizes=[16] * 4
        )
        tracker.update(([5, 6], [0, 7], [0, 8], [0, 9]))
        self.assertEqual(tracker.allocated_block_ids_by_group[0], [1, 5, 6])
        self.assertEqual(tracker.allocated_block_ids_by_group[1], [2, 0, 7])
        self.assertEqual(tracker.allocated_block_ids_by_group[2], [3, 0, 8])
        self.assertEqual(tracker.allocated_block_ids_by_group[3], [4, 0, 9])

    def test_update_mamba_uses_per_group_speculative_counts(self):
        tracker = RequestTracker(
            req_id="r1",
            token_len=32,
            allocated_block_ids_by_group=[[1, 2], [3, 4], [5, 6]],
            num_mamba_speculative_blocks_by_group={1: 1, 2: 0},
            block_sizes=[16] * 3,
        )

        tracker.update(([7], [4, 8], [9]), 32)

        self.assertEqual(tracker.allocated_block_ids_by_group[0], [1, 2, 7])
        self.assertEqual(tracker.allocated_block_ids_by_group[1], [0, 0, 4, 8])
        self.assertEqual(tracker.allocated_block_ids_by_group[2], [0, 6, 9])

    def test_update_mamba_mtp_with_tuple(self):
        cases = [
            (
                "chunk 2",
                32,
                [[1, 2], [0, 3, 4, 5, 6], [0, 7, 8, 9, 10], [0, 11, 12, 13, 14]],
                ([15, 16], [4, 17], [8, 18], [12, 19]),
                [[1, 2, 15, 16], [0, 3, 0, 5, 6, 4, 17], [0, 7, 0, 9, 10, 8, 18], [0, 11, 0, 13, 14, 12, 19]],
            ),
            (
                "chunk 8",
                128,
                [
                    [1, 2, 3, 4, 5, 6, 7, 8],
                    [0, 0, 0, 0, 0, 0, 0, 9, 10, 11, 12],
                    [0, 0, 0, 0, 0, 0, 0, 13, 14, 15, 16],
                    [0, 0, 0, 0, 0, 0, 0, 17, 18, 19, 20],
                ],
                (
                    [21, 22, 23, 24, 25, 26, 27, 28],
                    [0, 0, 0, 0, 10, 11, 12, 29],
                    [0, 0, 0, 0, 14, 15, 16, 30],
                    [0, 0, 0, 0, 18, 19, 20, 31],
                ),
                [
                    [1, 2, 3, 4, 5, 6, 7, 8, 21, 22, 23, 24, 25, 26, 27, 28],
                    [0, 0, 0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0, 10, 11, 12, 29],
                    [0, 0, 0, 0, 0, 0, 0, 13, 0, 0, 0, 0, 0, 0, 0, 14, 15, 16, 30],
                    [0, 0, 0, 0, 0, 0, 0, 17, 0, 0, 0, 0, 0, 0, 0, 18, 19, 20, 31],
                ],
            ),
        ]
        for name, token_len, initial, update_args, expected in cases:
            with self.subTest(case=name):
                tracker = RequestTracker(
                    req_id="r1",
                    token_len=token_len,
                    allocated_block_ids_by_group=[list(group) for group in initial],
                    num_mamba_speculative_blocks_by_group={1: 3, 2: 3, 3: 3},
                    block_sizes=[16] * 4,
                )
                tracker.update(update_args, token_len)
                self.assertEqual(tracker.allocated_block_ids_by_group, expected)


class TestReqMeta(unittest.TestCase):
    def test_save_decision_does_not_advance_tracker(self):
        tracker = RequestTracker("r1", 256, allocated_block_ids=[1, 2], num_saved_tokens=0)
        decision = tracker.plan_save(128, block_hash_count=1, save_partial_block=True)
        self.assertEqual(decision.save_end_token, 128)
        self.assertEqual(decision.target_token_len, 256)
        self.assertTrue(decision.should_save_partial_block)
        self.assertEqual(tracker.num_saved_tokens, 0)

    def test_transfer_preparation_is_independent_for_copied_views(self):
        original = ReqMeta("r1", block_ids_np=np.array([1]), block_gvas_np=np.array([100]))
        original.transfer.load_keys = ["original"]
        view = copy(original)
        view.transfer.load_keys = ["view"]
        view.transfer.block_gvas_np = np.array([200])
        other = ReqMeta("r2")
        other.transfer.load_keys.append("other")
        self.assertEqual(original.transfer.load_keys, ["original"])
        self.assertEqual(view.transfer.load_keys, ["view"])
        np.testing.assert_array_equal(original.get_transfer_arrays(0)[1], [100])
        np.testing.assert_array_equal(view.get_transfer_arrays(0)[1], [200])
        self.assertEqual(ReqMeta("r3").transfer.load_keys, [])

    def test_group_arrays_prefer_selected_group(self):
        meta = ReqMeta(
            "r1",
            block_ids_np=np.array([99]),
            block_ids_by_group_np=[np.array([10]), np.array([20, 21])],
            block_gvas_np=np.array([999]),
            block_gvas_by_group_np=[np.array([100]), np.array([200, 210])],
            load_block_gvas_np=np.array([888]),
            load_block_gvas_by_group_np=[np.array([300]), np.array([400, 410])],
        )
        np.testing.assert_array_equal(meta.get_block_ids_array(1), [20, 21])
        ids, gvas = meta.get_transfer_arrays(1)
        np.testing.assert_array_equal(ids, [20, 21])
        np.testing.assert_array_equal(gvas, [200, 210])
        ids, gvas = meta.get_transfer_arrays(1, is_save=False)
        np.testing.assert_array_equal(ids, [20, 21])
        np.testing.assert_array_equal(gvas, [400, 410])

    def test_transfer_arrays_fall_back_as_a_pair(self):
        meta = ReqMeta(
            "r1",
            block_ids_np=np.array([99]),
            block_ids_by_group_np=[np.array([10]), np.array([20])],
            block_gvas_np=np.array([999]),
            block_gvas_by_group_np=[np.array([100])],
            load_block_gvas_np=np.array([888]),
        )
        for is_save, expected in ((True, [999]), (False, [888])):
            with self.subTest(is_save=is_save):
                ids, gvas = meta.get_transfer_arrays(1, is_save=is_save)
                np.testing.assert_array_equal(ids, [99])
                np.testing.assert_array_equal(gvas, expected)

    def test_group_arrays_preserve_empty_groups_and_missing_data(self):
        meta = ReqMeta("r1", block_ids_np=np.array([99]), block_ids_by_group_np=[np.array([], dtype=np.int64)])
        np.testing.assert_array_equal(meta.get_block_ids_array(0), [])
        np.testing.assert_array_equal(meta.get_block_ids_array(1), [99])
        self.assertEqual(ReqMeta("empty").get_transfer_arrays(0), (None, None))

    def test_from_request_tracker_basic_save(self):
        tracker = RequestTracker(
            req_id="r1",
            token_len=32,
            allocated_block_ids=[0, 1],
            num_saved_tokens=0,
            token_ids=list(range(32)),
        )
        meta = ReqMeta.from_request_tracker(tracker, cache_transfer_granularity=16, block_hashes=[b"h1", b"h2"])
        self.assertIsNotNone(meta)
        self.assertEqual(meta.req_id, "r1")
        self.assertTrue(meta.can_save)
        self.assertEqual(meta.token_len_chunk, 32)
        self.assertIsNone(meta.load_spec)

    def test_from_request_tracker_owns_only_new_token_suffix(self):
        tracker = RequestTracker(
            req_id="r1",
            token_len=48,
            allocated_block_ids=[0, 1, 2],
            num_saved_tokens=32,
            token_ids=list(range(48)),
        )

        meta = ReqMeta.from_request_tracker(
            tracker,
            cache_transfer_granularity=16,
            block_hashes=[b"h1", b"h2", b"h3"],
        )

        self.assertIsNotNone(meta)
        self.assertEqual(meta.save_start_token, 32)
        self.assertEqual(meta.token_ids, list(range(32, 48)))
        tracker.token_ids.append(99)
        self.assertEqual(meta.token_ids, list(range(32, 48)))
        self.assertEqual(meta.get_event_token_ids(32, 48), list(range(32, 48)))
        self.assertEqual(meta.get_event_token_ids(0, 16), [])

    def test_from_request_tracker_skip_save(self):
        tracker = RequestTracker(
            req_id="r1",
            token_len=32,
            allocated_block_ids=[0, 1],
            num_saved_tokens=0,
        )
        meta = ReqMeta.from_request_tracker(tracker, cache_transfer_granularity=16, skip_save=True)
        self.assertIsNone(meta)

    def test_from_request_tracker_with_load_spec(self):
        tracker = RequestTracker(
            req_id="r1",
            token_len=32,
            allocated_block_ids=[0, 1],
            num_saved_tokens=0,
        )
        load_spec = LoadSpec(vllm_cached_tokens=0, kvpool_cached_tokens=32, can_load=True)
        meta = ReqMeta.from_request_tracker(tracker, cache_transfer_granularity=16, load_spec=load_spec, skip_save=True)
        self.assertIsNotNone(meta)
        self.assertIsNotNone(meta.load_spec)

    def test_from_request_tracker_load_spec_cannot_load(self):
        tracker = RequestTracker(
            req_id="r1",
            token_len=32,
            allocated_block_ids=[0, 1],
            num_saved_tokens=32,
        )
        load_spec = LoadSpec(vllm_cached_tokens=0, kvpool_cached_tokens=32, can_load=False)
        meta = ReqMeta.from_request_tracker(tracker, cache_transfer_granularity=16, load_spec=load_spec, skip_save=True)
        # can_load=False => load_spec set to None in meta,
        # but skip_save+load_spec input is not None, so meta is still created
        self.assertIsNotNone(meta)
        self.assertIsNone(meta.load_spec)
        self.assertFalse(meta.can_save)

    def test_from_request_tracker_can_load_suppresses_save(self):
        # Port of vllm-project/vllm#43371: a ReqMeta must never carry both a
        # save AND a load. When the request can load from the KV pool, force
        # skip_save so the same req_id is not queued into both the send and
        # recv threads (which double delayed-free and can crash the scheduler
        # with `assert req_id in self.requests`).
        tracker = RequestTracker(
            req_id="r1",
            token_len=32,
            allocated_block_ids=[0, 1],
            num_saved_tokens=0,
        )
        load_spec = LoadSpec(vllm_cached_tokens=0, kvpool_cached_tokens=32, can_load=True)
        meta = ReqMeta.from_request_tracker(tracker, cache_transfer_granularity=16, load_spec=load_spec)
        self.assertIsNotNone(meta)
        self.assertIsNotNone(meta.load_spec)
        self.assertFalse(meta.can_save)

    def test_from_request_tracker_partial_tokens_discarded(self):
        tracker = RequestTracker(
            req_id="r1",
            token_len=20,
            allocated_block_ids=[0, 1],
            num_saved_tokens=0,
        )
        meta = ReqMeta.from_request_tracker(
            tracker, cache_transfer_granularity=16, discard_partial_chunks=True, block_hashes=[b"h0"]
        )
        self.assertIsNotNone(meta)
        self.assertEqual(meta.token_len_chunk, 16)

    def test_from_request_tracker_keeps_intermediate_partial_prefill(self):
        tracker = RequestTracker(
            req_id="r1",
            token_len=20,
            allocated_block_ids=[0, 1],
            num_saved_tokens=16,
        )
        meta = ReqMeta.from_request_tracker(
            tracker,
            cache_transfer_granularity=16,
            block_hashes=[b"h0"],
            save_partial_block=True,
        )

        self.assertIsNotNone(meta)
        self.assertTrue(meta.can_save)
        self.assertEqual(meta.save_start_token, 16)
        self.assertEqual(meta.save_end_token, 16)
        self.assertEqual(meta.target_token_len, 20)

    def test_from_request_tracker_keeps_partial_decode_step(self):
        tracker = RequestTracker(
            req_id="r1",
            token_len=33,
            allocated_block_ids=[0, 1, 2],
            num_saved_tokens=32,
            num_prompt_tokens=32,
        )
        meta = ReqMeta.from_request_tracker(
            tracker,
            cache_transfer_granularity=16,
            block_hashes=[b"h0", b"h1"],
            save_partial_block=True,
        )

        self.assertIsNotNone(meta)
        self.assertTrue(meta.can_save)
        self.assertEqual(meta.save_start_token, 32)
        self.assertEqual(meta.save_end_token, 32)
        self.assertEqual(meta.target_token_len, 33)

    def test_from_request_tracker_uses_mrv2_reprefill_boundary_for_masks(self):
        tracker = RequestTracker(
            req_id="r1",
            token_len=64,
            allocated_block_ids=[0, 1, 2, 3],
            num_prompt_tokens=32,
            prefill_end_tokens=48,
        )

        meta = ReqMeta.from_request_tracker(
            tracker,
            cache_transfer_granularity=16,
            block_hashes=[b"h0", b"h1", b"h2", b"h3"],
        )

        self.assertIsNotNone(meta)
        self.assertEqual(meta.num_prompt_tokens, 48)

    def test_from_request_tracker_defers_c8_boundary_without_hash(self):
        tracker = RequestTracker(
            req_id="r1",
            token_len=128,
            allocated_block_ids=list(range(8)),
            num_saved_tokens=0,
        )

        partial_meta = ReqMeta.from_request_tracker(
            tracker,
            cache_transfer_granularity=128,
            block_hashes=[f"h{i}".encode() for i in range(7)],
            save_partial_block=True,
            hash_block_size=16,
        )

        self.assertIsNotNone(partial_meta)
        self.assertTrue(partial_meta.can_save)
        self.assertEqual(partial_meta.save_end_token, 0)
        self.assertEqual(tracker.num_saved_tokens, 0)

        full_meta = ReqMeta.from_request_tracker(
            tracker,
            cache_transfer_granularity=128,
            block_hashes=[f"h{i}".encode() for i in range(8)],
            save_partial_block=True,
            hash_block_size=16,
        )

        self.assertIsNotNone(full_meta)
        self.assertTrue(full_meta.can_save)
        self.assertEqual(full_meta.save_end_token, 128)
        self.assertEqual(tracker.num_saved_tokens, 128)

    def test_from_request_tracker_no_discard(self):
        tracker = RequestTracker(
            req_id="r1",
            token_len=20,
            allocated_block_ids=[0, 1],
            num_saved_tokens=0,
        )
        meta = ReqMeta.from_request_tracker(
            tracker, cache_transfer_granularity=16, discard_partial_chunks=False, block_hashes=[b"h0"]
        )
        self.assertIsNotNone(meta)
        self.assertEqual(meta.token_len_chunk, 20)

    def test_from_request_tracker_already_saved(self):
        tracker = RequestTracker(
            req_id="r1",
            token_len=32,
            allocated_block_ids=[0, 1],
            num_saved_tokens=32,
        )
        meta = ReqMeta.from_request_tracker(tracker, cache_transfer_granularity=16)

        # num_saved_tokens=32, chunk_boundary=ceil(33/16)*16=48 > 32
        # so skip_save, and no load_spec => None
        self.assertIsNone(meta)

    def test_from_request_tracker_with_original_block_size(self):
        tracker = RequestTracker(
            req_id="r1",
            token_len=32,
            allocated_block_ids=[0, 1],
            num_saved_tokens=0,
        )
        # Provide block_hashes (2 full blocks for token_len=32 / granularity=16)
        # so the boundary_without_hash short-circuit does not zero out the save
        # length and skip; this exercises the original_block_size propagation.
        meta = ReqMeta.from_request_tracker(
            tracker,
            cache_transfer_granularity=16,
            original_block_size=8,
            block_hashes=[b"h0", b"h1"],
        )
        self.assertIsNotNone(meta)
        self.assertEqual(meta.original_block_size, 8)


class TestAscendConnectorMetadata(unittest.TestCase):
    def test_add_request(self):
        meta = AscendConnectorMetadata(preempted_req_ids=set())
        req = ReqMeta(
            req_id="r1",
            token_len_chunk=16,
            block_ids=[0],
            block_hashes=[],
        )
        meta.add_request(req)
        self.assertEqual(len(meta.requests), 1)
        self.assertEqual(meta.requests[0].req_id, "r1")


class TestInferTpMismatchInfo(unittest.TestCase):
    def test_rejects_partial_sub_keys_on_either_peer(self):
        for role, key in (("kv_producer", "decode_tp_size"), ("kv_consumer", "prefill_tp_size")):
            for local, peer in ((4, 6), (6, 4)):
                # Both TP sizes divide 12, but the two-head shard [H2, H3] spans TP4 ranks 0 and 1.
                message = (
                    f"local_tp={local}, peer_tp={peer}.*whole KV sub-keys.*"
                    "6 sub-keys cannot be split evenly across 4 ranks.*integer multiple"
                )
                with self.subTest(role=role, local=local, peer=peer), self.assertRaisesRegex(ValueError, message):
                    infer_tp_mismatch_info(role, {key: peer}, local, 12, use_mla=False)

    def test_divisible_layouts_cover_all_heads_and_key_ranks(self):
        for local, peer, sub_keys in ((2, 4, 2), (4, 2, 1), (2, 6, 3), (6, 2, 1)):
            with self.subTest(local=local, peer=peer):
                info = infer_tp_mismatch_info("kv_producer", {"decode_tp_size": peer}, local, 12, use_mla=False)
                self.assertTrue(info.enabled)
                self.assertEqual(info.num_sub_keys, sub_keys)
                self.assertEqual(local * info.num_sub_keys, max(local, peer))
                self.assertEqual(info.effective_heads_per_rank * info.num_sub_keys, info.local_heads_per_rank)

    def test_inactive_paths_skip_divisibility_check(self):
        for extra, heads, mla, hybrid in (
            ({}, 12, False, False),
            ({"decode_tp_size": 4}, 12, False, False),
            ({"decode_tp_size": 6}, 12, True, False),
            ({"decode_tp_size": 6}, 12, False, True),
            ({"decode_tp_size": 6}, 4, False, False),
            ({"decode_tp_size": 6}, 8, False, False),
        ):
            with self.subTest(extra=extra, heads=heads, mla=mla, hybrid=hybrid):
                info = infer_tp_mismatch_info("kv_producer", extra, 4, heads, use_mla=mla, use_hybrid=hybrid)
                self.assertFalse(info.enabled)
                self.assertEqual(info.num_sub_keys, 1)


if __name__ == "__main__":
    unittest.main()


class TestInferDcpMismatchInfo(unittest.TestCase):
    def test_infer_dcp_mismatch_info(self):
        cases = [
            ("same dcp consumer", "kv_consumer", {"prefill_dcp_size": 2}, 2, 1, False),
            ("same dcp producer", "kv_producer", {"decode_dcp_size": 8}, 8, 1, False),
            # single-group path: peer topology absent -> local layout authoritative
            ("missing peer key", "kv_consumer", {}, 2, 1, False),
            ("consumer prefill mismatch", "kv_consumer", {"prefill_dcp_size": 8}, 2, 1, True),
            ("producer decode mismatch", "kv_producer", {"decode_dcp_size": 2}, 8, 1, True),
            ("pcp mismatch", "kv_consumer", {"prefill_dcp_size": 2, "prefill_pcp_size": 4}, 2, 1, True),
            ("non mapping extra config", "kv_consumer", object(), 2, 1, False),
            ("kv both", "kv_both", {"prefill_dcp_size": 8}, 2, 1, False),
            ("invalid peer value", "kv_consumer", {"prefill_dcp_size": "bad"}, 2, 1, False),
        ]
        for name, kv_role, extra_config, local_dcp, local_pcp, expected in cases:
            with self.subTest(case=name):
                self.assertEqual(
                    infer_dcp_mismatch_info(kv_role, extra_config, local_dcp, local_pcp),
                    expected,
                )
