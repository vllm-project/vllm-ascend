# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from vllm_ascend.patch.platform import patch_kv_cache_owner_map


class TestPatchKVCacheOwnerMap(unittest.TestCase):
    def test_get_kv_cache_configs_attaches_owner_map(self):
        configs = [
            SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=[])]),
            SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["layer.0"])]),
        ]
        vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=2,
                tensor_parallel_size=1,
                prefill_context_parallel_size=1,
            )
        )
        with patch.object(patch_kv_cache_owner_map, "_OriginalGetKVCacheConfigs", return_value=configs):
            result = patch_kv_cache_owner_map._get_kv_cache_configs(vllm_config, [], [], [])
        self.assertIs(result, configs)
        self.assertEqual(result[0].pp_group_owner_stages, {0: (1,)})
        self.assertEqual(result[1].pp_group_owner_stages, {0: (1,)})
