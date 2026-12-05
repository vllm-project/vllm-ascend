# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import pickle
from dataclasses import fields, replace

import pytest
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor

from vllm_ascend.core.independent_block_pools import IndependentKVCacheConfig, IndependentKVCacheTensor


@pytest.mark.parametrize("copy_config", [copy.deepcopy, lambda value: pickle.loads(pickle.dumps(value)), replace])
def test_capacity_metadata_survives_scheduler_copies_and_worker_ipc(copy_config):
    tensor = IndependentKVCacheTensor(size=4096, layers=["draft"], layer_stride=4096, block_stride=16, num_blocks=256)
    config = IndependentKVCacheConfig(
        num_blocks=64, kv_cache_tensors=[tensor], kv_cache_groups=[], independent_pool_ranges={4: (64, 256)}
    )
    restored = copy_config(config)
    assert restored.independent_pool_ranges == {4: (64, 256)}
    assert restored.num_blocks == 64
    assert restored.num_blocks_of(restored.kv_cache_tensors[0]) == 256
    assert restored.kv_cache_tensors[0].size == 4096


def test_primary_and_host_descriptors_keep_the_upstream_capacity_contract():
    primary = KVCacheTensor(size=1024, layers=["target"], layer_stride=1024, block_stride=16)
    host = replace(primary, host_resident=True)
    config = IndependentKVCacheConfig(
        num_blocks=64, kv_cache_tensors=[primary], kv_cache_groups=[], hisparse_host_num_blocks=128
    )
    assert config.num_blocks_of(primary) == 64
    assert config.num_blocks_of(host) == 128
    assert "independent_pool_ranges" not in {entry.name for entry in fields(KVCacheConfig)}
    assert "num_blocks" not in {entry.name for entry in fields(KVCacheTensor)}
