# SPDX-License-Identifier: Apache-2.0
import unittest

import torch
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, KVCacheTensor
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.worker.v2.attn_utils import create_kv_cache_runtime_views


class TestKVTCAllocator(unittest.TestCase):
    def test_split_kernel_blocks_use_dense_planes_only_when_requested(self):
        spec = AttentionSpec(block_size=256, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)
        group = KVCacheGroup.from_layers({"layer": FullAttentionManager.layer_config(spec)})
        size = 2 * spec.page_size_bytes
        tensor = KVCacheTensor(size=size, layers=["layer"], block_stride=spec.page_size_bytes, layer_stride=size)
        config = KVCacheConfig(2, [tensor], [group])
        attention = AttentionGroup(AscendAttentionBackend, ["layer"], spec, 0)
        backing = torch.zeros(size, dtype=torch.int8)
        args = (config, backing, [attention], [128], {})
        normal_k, normal_v = create_kv_cache_runtime_views(*args)["layer"]
        self.assertEqual(normal_v.data_ptr() - normal_k.data_ptr(), normal_k[0].nbytes)
        self.assertFalse(normal_k.is_contiguous())
        key, value = create_kv_cache_runtime_views(*args, contiguous_kv=True)["layer"]
        self.assertEqual(key.shape, (4, 128, 2, 64))
        self.assertEqual(key.data_ptr(), backing.data_ptr())
        self.assertEqual(value.data_ptr(), backing.data_ptr() + size // 2)
        key.view(2, 256, 2, 64)[1].fill_(3)
        self.assertTrue(torch.all(backing.view(torch.bfloat16).chunk(4)[1] == 3))
        self.assertEqual(torch.count_nonzero(value), 0)
