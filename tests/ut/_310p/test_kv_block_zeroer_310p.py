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
from vllm.v1.kv_cache_interface import AttentionSpec

from tests.ut.base import TestBase
from vllm_ascend._310p import kv_block_zeroer
from vllm_ascend._310p.kv_block_zeroer import AscendKVBlockZeroer310
from vllm_ascend._310p.worker.v2.kv_block_zeroer import AscendKVBlockZeroer310V2


class TestAscendKVBlockZeroer310(TestBase):
    def setUp(self):
        self.zeroer = AscendKVBlockZeroer310(torch.device("cpu"), pin_memory=False)

    def _init_kv_cache(self, k_cache, v_cache):
        spec = AttentionSpec(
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

    def test_v2_zeroing_uses_each_attention_groups_kernel_size(self):
        zeroer = AscendKVBlockZeroer310V2(torch.device("cpu"), pin_memory=False)
        spec = AttentionSpec(block_size=128, num_kv_heads=2, head_size=128, dtype=torch.float16)
        caches = {"wide": torch.ones(4, 2, 3), "split": torch.ones(8, 2, 3)}
        groups = [
            SimpleNamespace(kv_cache_spec=spec, kv_cache_group_id=0, layer_names=[name], kernel_block_size=size)
            for name, size in (("wide", None), ("split", 64))
        ]
        zeroer.init_meta(
            groups,
            [128],
            "float16",
            set(),
            {name: SimpleNamespace(kv_cache=(cache, cache)) for name, cache in caches.items()},
        )
        zeroer.zero_block_ids([1])
        for name, start, end in (("wide", 1, 2), ("split", 2, 4)):
            with self.subTest(layer=name):
                self.assertTrue(torch.all(caches[name][:start] == 1))
                self.assertTrue(torch.all(caches[name][start:end] == 0))
                self.assertTrue(torch.all(caches[name][end:] == 1))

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
