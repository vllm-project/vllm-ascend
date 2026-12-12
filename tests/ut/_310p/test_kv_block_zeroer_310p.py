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

import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

from tests.ut.base import TestBase
from vllm_ascend._310p import kv_block_zeroer
from vllm_ascend._310p.kv_block_zeroer import AscendKVBlockZeroer310
from vllm_ascend._310p.worker.v2.kv_block_zeroer import AscendKVBlockZeroer310V2
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec


class TestAscendKVBlockZeroer310(TestBase):
    def setUp(self):
        self.zeroer = AscendKVBlockZeroer310(torch.device("cpu"), pin_memory=False)

    def _init_kv_cache(self, k_cache, v_cache):
        spec = FullAttentionSpec(
            block_size=128,
            num_kv_heads=2,
            head_size=64,
            dtype=torch.float16,
        )
        group = SimpleNamespace(kv_cache_spec=spec, kv_cache_group_id=0, layer_names=["layer_0"])
        self.zeroer.init_meta(
            attn_groups_iter=[group],
            kernel_block_sizes=[[64]],
            cache_dtype="float16",
            runner_only_attn_layers=set(),
            static_forward_context={"layer_0": SimpleNamespace(kv_cache=(k_cache, v_cache))},
        )

    def test_zero_block_ids_zeros_target_slices(self):
        k_cache = torch.ones(6, 2, 3)
        v_cache = torch.ones_like(k_cache)
        self._init_kv_cache(k_cache, v_cache)

        self.zeroer.zero_block_ids([])
        for kv in (k_cache, v_cache):
            self.assertTrue(torch.all(kv == 1))

        self.zeroer.zero_block_ids([1])

        for kv in (k_cache, v_cache):
            self.assertTrue(torch.all(kv[:2] == 1))
            self.assertTrue(torch.all(kv[2:4] == 0))
            self.assertTrue(torch.all(kv[4:] == 1))

    def test_zero_block_ids_enqueues_one_memset_for_adjacent_pages(self):
        kv = torch.ones(8, 2, 3)
        block_bytes = kv[0].numel() * kv.element_size()

        with (
            patch.object(kv_block_zeroer, "_can_use_direct_memset", return_value=(True, block_bytes)),
            patch.object(kv_block_zeroer, "_get_acl_memset") as get_memset,
            patch.object(torch.npu, "current_stream", return_value=SimpleNamespace(npu_stream=123)) as current_stream,
        ):
            # K and V alias the same storage, so only one memset is needed.
            self._init_kv_cache(kv, kv)
            memset = get_memset.return_value
            memset.return_value = 0
            self.zeroer.zero_block_ids([2, 1, 2])

        current_stream.assert_called_once_with(self.zeroer.device)
        memset.assert_called_once_with(kv.data_ptr() + 2 * block_bytes, 6 * block_bytes, 0, 4 * block_bytes, 123)
        self.assertTrue(torch.all(kv == 1))

    def test_zero_block_ids_falls_back_after_acl_error(self):
        kv = torch.ones(6, 2, 3)
        block_bytes = kv[0].numel() * kv.element_size()

        with (
            patch.object(kv_block_zeroer, "_can_use_direct_memset", return_value=(True, block_bytes)),
            patch.object(kv_block_zeroer, "_get_acl_memset") as get_memset,
            patch.object(torch.npu, "current_stream", return_value=SimpleNamespace(npu_stream=123)),
        ):
            self._init_kv_cache(kv, kv)
            memset = get_memset.return_value
            memset.return_value = 1
            self.zeroer.zero_block_ids([1])

        memset.assert_called_once_with(kv.data_ptr() + 2 * block_bytes, 4 * block_bytes, 0, 2 * block_bytes, 123)
        self.assertTrue(torch.all(kv[:2] == 1))
        self.assertTrue(torch.all(kv[2:4] == 0))
        self.assertTrue(torch.all(kv[4:] == 1))

    def test_zero_block_ids_falls_back_when_acl_binding_is_missing(self):
        kv = torch.ones(6, 2, 3)
        block_bytes = kv[0].numel() * kv.element_size()
        kv_block_zeroer._get_acl_memset.cache_clear()
        self.addCleanup(kv_block_zeroer._get_acl_memset.cache_clear)
        with (
            patch.dict(sys.modules, {"acl": None}),
            patch.object(kv_block_zeroer, "_can_use_direct_memset", return_value=(True, block_bytes)),
            patch.object(torch.npu, "current_stream") as current_stream,
        ):
            self._init_kv_cache(kv, kv)
            self.zeroer.zero_block_ids([1])

        current_stream.assert_not_called()
        self.assertTrue(torch.all(kv[:2] == 1))
        self.assertTrue(torch.all(kv[2:4] == 0))
        self.assertTrue(torch.all(kv[4:] == 1))

    def test_init_meta_prefers_attention_group_kernel_block_size(self):
        k_cache = torch.ones(4, 2, 3)
        v_cache = torch.ones(4, 2, 3)
        layer_context = SimpleNamespace(kv_cache=(k_cache, v_cache))
        spec = FullAttentionSpec(
            block_size=128,
            num_kv_heads=2,
            head_size=256,
            dtype=torch.float16,
        )
        group = SimpleNamespace(
            kv_cache_spec=spec,
            kv_cache_group_id=0,
            kernel_block_size=64,
            layer_names=["layer_0"],
        )

        zeroer = AscendKVBlockZeroer310V2(torch.device("cpu"), pin_memory=False)
        zeroer.init_meta(
            attn_groups_iter=[group],
            kernel_block_sizes=[[128]],
            cache_dtype="float16",
            runner_only_attn_layers=set(),
            static_forward_context={"layer_0": layer_context},
        )

        zeroer.zero_block_ids([1])
        for kv in (k_cache, v_cache):
            self.assertTrue(torch.all(kv[:2] == 1))
            self.assertTrue(torch.all(kv[2:] == 0))

    def test_zero_block_ids_uses_per_group_page_ratio(self):
        k_group0 = torch.ones(16, 2, 3)
        v_group0 = torch.ones(16, 2, 3)
        k_group1 = torch.ones(20, 2, 3)
        v_group1 = torch.ones(20, 2, 3)
        spec_128 = FullAttentionSpec(
            block_size=128,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.float16,
        )
        spec_256 = FullAttentionSpec(
            block_size=128,
            num_kv_heads=2,
            head_size=256,
            dtype=torch.float16,
        )
        group0 = SimpleNamespace(
            kv_cache_spec=spec_128,
            kv_cache_group_id=0,
            kernel_block_size=None,
            layer_names=["layer_0"],
        )
        group1 = SimpleNamespace(
            kv_cache_spec=spec_256,
            kv_cache_group_id=1,
            kernel_block_size=64,
            layer_names=["layer_1"],
        )

        zeroer = AscendKVBlockZeroer310V2(torch.device("cpu"), pin_memory=False)
        zeroer.init_meta(
            attn_groups_iter=[group0, group1],
            kernel_block_sizes=[128, 128],
            cache_dtype="float16",
            runner_only_attn_layers=set(),
            static_forward_context={
                "layer_0": SimpleNamespace(kv_cache=(k_group0, v_group0)),
                "layer_1": SimpleNamespace(kv_cache=(k_group1, v_group1)),
            },
        )
        zeroer.zero_block_ids([7])

        for kv in (k_group0, v_group0):
            self.assertTrue(torch.all(kv[:7] == 1))
            self.assertTrue(torch.all(kv[7:8] == 0))
            self.assertTrue(torch.all(kv[8:] == 1))
        for kv in (k_group1, v_group1):
            self.assertTrue(torch.all(kv[:14] == 1))
            self.assertTrue(torch.all(kv[14:16] == 0))
            self.assertTrue(torch.all(kv[16:] == 1))
