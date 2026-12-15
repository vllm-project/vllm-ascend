# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from tests.ut.kvpp_utils import (
    indexer_name,
    layer_name,
    make_cache_config,
    make_dspark_kvpp_case,
    make_kvpp_config,
    make_kvpp_specs,
    make_layer_cache_configs,
)
from vllm_ascend.core.kv_cache_placement import create_kvpp_cache_allocation_plan
from vllm_ascend.worker import kvpp_cache


class TestKVPPAllocation(TestCase):
    @patch.object(kvpp_cache, "get_kvpp_group", return_value=SimpleNamespace(rank_in_group=1))
    def test_physical_allocations_and_scratch_aliases(self, _group):
        for num_blocks in (3, 2):
            with self.subTest(num_blocks=num_blocks):
                self.check_allocation(num_blocks)

    def check_allocation(self, num_blocks):
        specs = make_kvpp_specs()
        config = make_kvpp_config()
        plan = create_kvpp_cache_allocation_plan(config, make_layer_cache_configs(specs), 1)
        caches = kvpp_cache.allocate_kvpp_cache(config, make_cache_config(specs, num_blocks), torch.device("cpu"))
        assert set(caches) == set(specs)
        storages = {
            part.untyped_storage().data_ptr(): part.untyped_storage() for parts in caches.values() for part in parts
        }
        alignment = kvpp_cache.KVPP_BUFFER_ALIGNMENT
        allocated = sum(storage.nbytes() - alignment for storage in storages.values())
        assert plan.get_num_blocks(allocated) == num_blocks
        assert plan.get_num_blocks(allocated - 1) == num_blocks - 1
        assert all(torch.count_nonzero(part).item() == 0 for parts in caches.values() for part in parts)

        def storage_id(index):
            return caches[layer_name(index)][0].untyped_storage().data_ptr()

        assert storage_id(9) == storage_id(11) == storage_id(15)
        assert storage_id(10) == storage_id(16)
        assert len({storage_id(i) for i in (9, 10, 12, 13, 14, 17)}) == 6
        for index, size in ((9, 76), (10, 76), (12, 32), (13, 48), (14, 64), (17, 96)):
            cache = caches[layer_name(index)][0]
            assert cache.data_ptr() % alignment == 0
            assert cache.untyped_storage().nbytes() == size * num_blocks + alignment
            assert cache.storage_offset() + size * num_blocks <= cache.untyped_storage().nbytes()

        parts = (*caches[layer_name(11)], *caches[indexer_name(11)])
        assert [part.numel() for part in parts] == [64 * num_blocks, 8 * num_blocks, 4 * num_blocks]
        assert [part.data_ptr() - parts[0].data_ptr() for part in parts] == [0, 64 * num_blocks, 72 * num_blocks]
        assert all(part.untyped_storage().data_ptr() == storage_id(11) for part in parts)
        caches[layer_name(9)][0][0] = 7
        assert all(caches[layer_name(i)][0][0].item() == 7 for i in (11, 15))
        assert all(caches[layer_name(i)][0][0].item() == 0 for i in (10, 12, 13, 14, 16, 17))
        for value, part in enumerate(parts, 1):
            part.fill_(value)
        for value, part in enumerate(parts, 1):
            assert torch.all(part == value)

    def test_dspark_context_writes_survive_target_scratch_reuse(self):
        for rank in range(3):
            for draft_names in (None, ("draft.layers.9.attn", "draft.layers.103.attn", "draft.cache")):
                with (
                    self.subTest(rank=rank, drafts=draft_names),
                    patch.object(kvpp_cache, "get_kvpp_group", return_value=SimpleNamespace(rank_in_group=rank)),
                ):
                    self.check_draft_storage(draft_names)

    def check_draft_storage(self, draft_names):
        config, specs, drafts = make_dspark_kvpp_case(draft_names=draft_names)
        caches = kvpp_cache.allocate_kvpp_cache(config, make_cache_config(specs), torch.device("cpu"))
        draft_storage = set()
        # DSpark populates every draft layer before running the draft network.
        for value, name in enumerate(drafts, 1):
            k, v = caches[name]
            assert (k.numel(), v.numel()) == (3 * 64, 3 * 64)
            k.view(torch.float16).fill_(value)
            v.view(torch.float16).fill_(-value)
            draft_storage.add(k.untyped_storage().data_ptr())
        assert len(draft_storage) == len(drafts)
        for name, parts in caches.items():
            if name not in drafts:
                for part in parts:
                    assert part.untyped_storage().data_ptr() not in draft_storage
                    part.fill_(42)
        for value, name in enumerate(drafts, 1):
            k, v = caches[name]
            assert torch.all(k.view(torch.float16) == value)
            assert torch.all(v.view(torch.float16) == -value)
