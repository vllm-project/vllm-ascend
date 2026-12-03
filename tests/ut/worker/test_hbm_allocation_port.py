# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Exercise byte ownership on real CPU tensor storages, without NPU imports."""

import runpy
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def allocation():
    logger = ModuleType("vllm.logger")
    logger.logger = Mock()
    with patch.dict(sys.modules, {"vllm.logger": logger}):
        return runpy.run_path(str(ROOT / "vllm_ascend/worker/sentinel/kv_cache_region_registry.py"))


def register(allocation, raw, views, count):
    allocation["register_kv_allocations"](raw, views, count)
    registry = allocation["KvCacheRegionRegistry"]()
    registry.register(views)
    registry._update_tensor_to_safe = Mock()
    return registry


def match(registry, address, size):
    return registry.recover_uce_addresses([{"ptr": address, "size": size}])


def test_broadcast_byte_has_multiple_direct_owners(allocation):
    raw = torch.ones(8, 4)
    shifted = raw.flip(0)  # Independent storage must not be accepted as an alias.
    mapping = allocation["CacheAllocationMap"](8)
    mapping.own(raw)
    with pytest.raises(ValueError, match="allocator-owned"):
        mapping.block_view(shifted, rows_per_block=1)
    # A broadcast page is shared by every logical block.
    broadcast = raw[:1].expand(8, 4)
    mapping.block_view(raw, rows_per_block=1)
    mapping.block_view(broadcast, rows_per_block=1)
    mapping.seal()
    registry = allocation["KvCacheRegionRegistry"]()
    registry.register({"normal": raw, "shared": broadcast})
    registry._update_tensor_to_safe = Mock()
    assert match(registry, raw.data_ptr(), 1)
    assert registry.hit_blocks == set(range(8))


def test_unknown_allocation_and_out_of_range_uce_fail_closed(allocation):
    registry = allocation["KvCacheRegionRegistry"]()
    with pytest.raises(ValueError, match="did not register"):
        registry.register({"layer": torch.ones(8, 4)})
    raw = torch.ones(8, 4)
    allocation["register_kv_allocations"]({"layer": raw}, {"layer": raw}, 8)
    registry.register({"layer": raw})
    assert registry.recover_uce_addresses([{"ptr": raw.data_ptr() - 1, "size": 2}]) is None
    assert not registry.hit_blocks


def test_runner_tensor_list_registers_original_allocations(allocation):
    from .test_v2_kv_cache_mapping import initialize_cache_consumers

    raw = torch.ones(8, 4)
    key, value = raw[:, :2], raw[:, 2:]
    mapping = {"layer": (key, value)}
    allocation["register_kv_allocations"]({"layer": raw}, mapping, 8)
    runner, connector = initialize_cache_consumers(mapping, raw.device)
    connector.assert_called_once_with(runner.vllm_config, mapping)
    registry = allocation["KvCacheRegionRegistry"]()
    registry.register(runner.kv_caches)
    registry._update_tensor_to_safe = Mock()
    assert match(registry, raw.data_ptr() + 15, 2)
    assert registry.hit_blocks == {0, 1}
    assert torch.all(raw == 1)


def test_partitioned_kv_only_matches_the_requested_page(allocation):
    raw = torch.ones(2, 16, 32, dtype=torch.uint8)
    cache = raw.transpose(0, 1)
    registry = register(allocation, raw, cache, 16)
    assert match(registry, cache[7, 0].data_ptr(), 1)
    assert registry.hit_blocks == {7}
    assert torch.all(raw == 1)


def test_shared_layer_slots_only_evict_direct_owners(allocation):
    raw = torch.full((256,), 0xAB, dtype=torch.uint8)
    healthy = raw.clone()
    caches = {
        "fp16": raw.view(torch.float16).view(8, 16),
        "c8": raw[:128].view(torch.int8).view(8, 16),
        "healthy": healthy.view(8, 32),
    }
    registry = register(allocation, [raw, healthy], caches, 8)
    assert match(registry, raw.data_ptr() + 20, 4)
    assert registry.hit_blocks == {0, 1}
    assert torch.equal(raw, healthy)


def test_fault_crossing_two_backings_requires_complete_coverage(allocation):
    memory = bytearray([0xAB] * 64)
    left = torch.frombuffer(memory, dtype=torch.uint8, count=32)
    right = torch.frombuffer(memory, dtype=torch.uint8, offset=32)
    caches = [left.view(4, 8), right.view(4, 8)]
    registry = register(allocation, [left, right], caches, 4)
    crossing = {"ptr": left.data_ptr() + 30, "size": 5}
    assert registry.recover_uce_addresses([crossing, {"ptr": right.data_ptr() + 31, "size": 2}]) is None
    registry._update_tensor_to_safe.assert_not_called()
    assert not registry.hit_blocks
    assert registry.recover_uce_addresses([crossing])
    assert registry.hit_blocks == {0, 3}
    assert memory == bytes([0xAB] * 64)
