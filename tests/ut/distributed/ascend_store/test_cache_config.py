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
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import cache_config
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import (
    PoolCachePolicy,
    TPMismatchInfo,
    _as_positive_int,
    infer_cache_family_from_ratio,
    infer_cacheable_group_ids,
    infer_group_cache_families,
    infer_tp_mismatch_info,
    is_capacity_only,
    is_kv_save_role,
)


def _group(specs=None, layer_names=()):
    specs = specs or []
    return SimpleNamespace(
        distinct_specs=specs,
        kv_cache_specs={str(index): spec for index, spec in enumerate(specs)},
        layer_names=list(layer_names),
        prefix_cacheable=True,
        block_size=128,
    )


def _config(
    *,
    kv_role="kv_consumer",
    connector="AscendStoreConnector",
    extra=None,
    prefix_caching=False,
    lookahead_tokens=0,
):
    transfer = SimpleNamespace(
        kv_role=kv_role,
        kv_connector=connector,
        kv_connector_extra_config={} if extra is None else extra,
    )
    return SimpleNamespace(
        kv_transfer_config=transfer,
        cache_config=SimpleNamespace(enable_prefix_caching=prefix_caching),
        num_hash_lookahead_tokens=lookahead_tokens,
    )


class TestCacheConfigHelpers(unittest.TestCase):
    def test_is_kv_save_role_truth_table(self):
        cases = [
            ("kv_producer", False, True),
            ("kv_producer", True, True),
            ("kv_both", False, True),
            ("kv_consumer", False, False),
            ("kv_consumer", True, True),
            ("other", False, False),
        ]
        for role, save_decode_cache, expected in cases:
            with self.subTest(role=role, save_decode_cache=save_decode_cache):
                self.assertEqual(is_kv_save_role(role, save_decode_cache), expected)

    def test_as_positive_int_invalid_values_fall_back_to_default(self):
        self.assertEqual(_as_positive_int(4, 7), 4)
        self.assertEqual(_as_positive_int("5", 7), 5)
        values: tuple[Any, ...] = ("bad", None, 0, -3, {})
        for value in values:
            with self.subTest(value=value):
                self.assertEqual(_as_positive_int(value, 7), 7)

    def test_infer_tp_mismatch_info(self):
        cases = [
            (
                "same tp",
                "kv_consumer",
                {"prefill_tp_size": 4},
                4,
                8,
                False,
                False,
                TPMismatchInfo(False, 4, 4, 2, 2, 1),
            ),
            (
                "consumer uses prefill tp",
                "kv_consumer",
                {"prefill_tp_size": 8},
                4,
                8,
                False,
                False,
                TPMismatchInfo(True, 8, 8, 2, 1, 2),
            ),
            (
                "producer uses decode tp",
                "kv_producer",
                {"decode_tp_size": 2},
                4,
                8,
                False,
                False,
                TPMismatchInfo(True, 2, 4, 2, 2, 1),
            ),
            (
                "non-mapping extra config keeps local tp",
                "kv_consumer",
                object(),
                4,
                8,
                False,
                False,
                TPMismatchInfo(False, 4, 4, 2, 2, 1),
            ),
            (
                "mla disables mismatch splitting",
                "kv_consumer",
                {"prefill_tp_size": 8},
                4,
                8,
                True,
                False,
                TPMismatchInfo(False, 8, 8, 2, 2, 1),
            ),
            (
                "hybrid disables mismatch splitting",
                "kv_consumer",
                {"prefill_tp_size": 8},
                4,
                8,
                False,
                True,
                TPMismatchInfo(False, 8, 8, 2, 2, 1),
            ),
            (
                "fewer kv heads than effective tp",
                "kv_consumer",
                {"prefill_tp_size": 8},
                4,
                4,
                False,
                False,
                TPMismatchInfo(False, 8, 8, 1, 1, 1),
            ),
            (
                "kv heads not divisible by effective tp",
                "kv_consumer",
                {"prefill_tp_size": 8},
                4,
                12,
                False,
                False,
                TPMismatchInfo(False, 8, 8, 3, 3, 1),
            ),
            (
                "local tp greater than kv heads",
                "kv_consumer",
                {"prefill_tp_size": 2},
                8,
                4,
                False,
                False,
                TPMismatchInfo(False, 2, 8, 1, 1, 1),
            ),
            (
                "multiple sub-keys per rank",
                "kv_producer",
                {"decode_tp_size": 8},
                4,
                16,
                False,
                False,
                TPMismatchInfo(True, 8, 8, 4, 2, 2),
            ),
            (
                "invalid local/peer/head sizes use positive defaults",
                "kv_consumer",
                {"prefill_tp_size": 0},
                "bad",
                None,
                False,
                False,
                TPMismatchInfo(False, 1, 1, 1, 1, 1),
            ),
        ]
        for name, role, extra, local_tp, heads, use_mla, use_hybrid, expected in cases:
            with self.subTest(case=name):
                self.assertEqual(
                    infer_tp_mismatch_info(role, extra, local_tp, heads, use_mla, use_hybrid),
                    expected,
                )

    def test_infer_cache_family_from_ratio(self):
        cases = [(None, "default"), (-1, "c1"), (0, "c1"), (1, "c1"), (2, "c2"), (4, "c4")]
        for ratio, expected in cases:
            with self.subTest(ratio=ratio):
                self.assertEqual(infer_cache_family_from_ratio(ratio), expected)

    def test_group_spec_ratios_across_vllm_versions(self):
        spec_a = SimpleNamespace(compress_ratio=2)
        spec_b = SimpleNamespace()
        group = _group([spec_a, spec_b])
        for version_check in (True, False):
            with (
                self.subTest(vllm_0_35=version_check),
                patch.object(cache_config, "vllm_version_is", return_value=version_check),
            ):
                self.assertEqual(cache_config._get_group_spec_ratios(group), {2, None})

    def test_get_layer_compress_ratio_paths(self):
        self.assertIsNone(cache_config._get_layer_compress_ratio("model.layers.0.attn", None))
        with patch("vllm.model_executor.models.utils.extract_layer_index", return_value=1):
            self.assertEqual(cache_config._get_layer_compress_ratio("model.layers.1.attn", [4, 8]), 8)
        with (
            patch("vllm_ascend.utils.extract_dsv4_layer_index", return_value=2),
            patch("vllm_ascend.utils.get_dsv4_compress_ratio", return_value=16),
        ):
            config = SimpleNamespace(model_type="deepseek_v4")
            self.assertEqual(
                cache_config._get_layer_compress_ratio("model.layers.2.attn", [4], config),
                16,
            )

    def test_infer_group_cache_families(self):
        c2 = SimpleNamespace(compress_ratio=2)
        c1 = SimpleNamespace(compress_ratio=1)
        no_ratio = SimpleNamespace()
        with patch.object(cache_config, "vllm_version_is", return_value=False):
            self.assertEqual(infer_group_cache_families([_group([c2])], None), ["c2"])
            self.assertEqual(infer_group_cache_families([_group([c1, c2])], None), ["mixed"])
            self.assertEqual(infer_group_cache_families([_group([no_ratio])], None), ["default"])
            self.assertEqual(
                infer_group_cache_families([_group([], ["layer.a"])], None),
                ["default"],
            )
            with patch.object(cache_config, "_get_layer_compress_ratio", return_value=4):
                self.assertEqual(infer_group_cache_families([_group([], ["layer.a"])], [4]), ["c4"])
            with patch.object(cache_config, "_get_layer_compress_ratio", side_effect=[2, 4]):
                self.assertEqual(
                    infer_group_cache_families([_group([], ["layer.a", "layer.b"])], [2, 4]),
                    ["mixed"],
                )
            with patch.object(cache_config, "_get_layer_compress_ratio", return_value=None):
                self.assertEqual(infer_group_cache_families([_group([], ["layer.a"])], [4]), ["default"])

    def test_infer_cacheable_group_ids(self):
        keep = _group([])
        skip = _group([])
        skip.prefix_cacheable = False
        self.assertEqual(infer_cacheable_group_ids([keep, skip, keep]), [0, 2])
        with self.assertRaises(AssertionError):
            infer_cacheable_group_ids([skip])

    def test_is_capacity_only_requires_all_conditions(self):
        self.assertTrue(is_capacity_only(_config()))
        cases: list[dict[str, Any]] = [
            {"kv_role": "kv_producer"},
            {"connector": "MooncakeConnectorV2"},
            {"extra": {"enable_lookup": True}},
            {"extra": {"save_decode_cache": True}},
            {"extra": {"store_tp_size": 4}},
            {"prefix_caching": True},
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides):
                self.assertFalse(is_capacity_only(_config(**overrides)))


class TestPoolCachePolicy(unittest.TestCase):
    def test_init_transfer_policy_defaults_and_overrides(self):
        policy = PoolCachePolicy()
        policy._init_transfer_policy(
            _config(
                kv_role="kv_consumer",
                connector="MooncakeConnectorV2",
                extra={"enable_lookup": True, "save_decode_cache": True, "load_async": True},
                lookahead_tokens=8,
            ),
            use_layerwise=True,
        )
        self.assertEqual(policy.kv_role, "kv_consumer")
        self.assertTrue(policy.enable_lookup)
        self.assertTrue(policy.save_decode_cache)
        self.assertTrue(policy.can_put)
        self.assertFalse(policy.capacity_only)
        self.assertTrue(policy.load_async)
        self.assertTrue(policy.use_layerwise)
        self.assertFalse(policy.use_eagle)
        self.assertEqual(policy.num_hash_lookahead_tokens, 8)

        default_policy = PoolCachePolicy()
        default_policy._init_transfer_policy(_config(), use_layerwise=False)
        self.assertFalse(default_policy.enable_lookup)
        self.assertFalse(default_policy.use_layerwise)
        self.assertFalse(default_policy.can_put)
        self.assertTrue(default_policy.capacity_only)

    def _cache_config(self, *, groups=None, hash_block_size=64, alignment=64):
        return SimpleNamespace(
            kv_cache_groups=groups or [_group([], ["layer.0"]), _group([], ["layer.1"])],
            hash_block_size=hash_block_size,
            cache_hit_alignment_tokens=alignment,
        )

    def test_init_cache_blocks_capacity_only_returns_early(self):
        policy = PoolCachePolicy()
        policy.capacity_only = True
        policy.use_layerwise = False
        cache_config_obj = self._cache_config(alignment=64)
        with patch.object(
            cache_config,
            "resolve_dcp_kv_block_size",
            side_effect=lambda group, dcp_size: group.block_size * dcp_size,
        ):
            policy._init_cache_blocks(cache_config_obj, block_size=128, dcp_size=1, hisparse=False)
        self.assertEqual(policy.cacheable_group_ids, [0, 1])
        self.assertEqual(policy.lcm_block_size, 128)
        self.assertEqual(policy.cache_transfer_granularity, 128)
        self.assertFalse(policy.enable_partial_hash_hits)

    def test_init_cache_blocks_partial_hash_hit_gate(self):
        cases = [
            ("enabled", False, None, False, 64, True),
            ("layerwise", True, None, False, 64, False),
            ("prefix_groups", False, [1], False, 64, False),
            ("hisparse", False, None, True, 64, False),
            ("aligned", False, None, False, 128, False),
        ]
        for name, use_layerwise, prefix_groups, hisparse, alignment, expected in cases:
            with self.subTest(case=name):
                policy = PoolCachePolicy()
                policy.capacity_only = False
                policy.use_layerwise = use_layerwise
                cache_config_obj = self._cache_config(alignment=alignment)
                with patch.object(
                    cache_config,
                    "resolve_dcp_kv_block_size",
                    side_effect=lambda group, dcp_size: group.block_size * dcp_size,
                ):
                    policy._init_cache_blocks(
                        cache_config_obj,
                        block_size=128,
                        dcp_size=1,
                        hisparse=hisparse,
                        prefix_groups=prefix_groups,
                    )
                self.assertEqual(policy.enable_partial_hash_hits, expected)
                if prefix_groups is not None:
                    self.assertEqual(policy.cacheable_group_ids, prefix_groups)

    def test_init_cache_blocks_rejects_unaligned_block_size(self):
        policy = PoolCachePolicy()
        policy.capacity_only = False
        policy.use_layerwise = False
        groups = [_group([], ["layer.0"])]
        groups[0].block_size = 100
        with (
            patch.object(
                cache_config,
                "resolve_dcp_kv_block_size",
                side_effect=lambda group, dcp_size: group.block_size * dcp_size,
            ),
            self.assertRaisesRegex(AssertionError, "block_size must be divisible by hash_block_size"),
        ):
            policy._init_cache_blocks(
                self._cache_config(groups=groups, hash_block_size=64, alignment=64),
                block_size=100,
                dcp_size=1,
                hisparse=False,
            )


if __name__ == "__main__":
    unittest.main()
