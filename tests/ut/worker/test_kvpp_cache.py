# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest import TestCase

import torch

from tests.kv_cache_utils import allocate_cache
from tests.ut.kvpp_utils import (
    allocate_kvpp_test_cache,
    indexer_name,
    layer_name,
    make_dspark_kvpp_case,
    make_kvpp_config,
    make_kvpp_specs,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import KV_CACHE_BUFFER_ALIGNMENT
from vllm_ascend.worker.kv_cache_placement import (
    apply_kvpp_kv_cache_plan,
    create_kvpp_cache_allocation_plan,
)
from vllm_ascend.worker.v2 import kv_cache as cache_storage


class TestKVPPAllocation(TestCase):
    def test_physical_allocations_and_scratch_aliases(self):
        # Include an owner of the indexer bundle and a rank without any target.
        for tp, pcp, rank, owned in ((3, 1, 1, (12, 13, 14)), (2, 2, 1, (11, 12)), (10, 1, 9, ())):
            for num_blocks, transfer in ((2, False), (3, False), (2, True), (3, True)):
                with self.subTest(tp=tp, pcp=pcp, rank=rank, blocks=num_blocks, transfer=transfer):
                    self.check_allocation(make_kvpp_config(tp, pcp), rank, owned, num_blocks, transfer)

    def check_allocation(self, config, rank, owned, num_blocks, transfer):
        specs = make_kvpp_specs()
        if transfer:
            config.kv_transfer_config = SimpleNamespace(kv_connector="MooncakeConnectorV2")
        layers: dict[str, Any] = config.compilation_config.static_forward_context
        attach_kvpp_backends(layers, specs)
        plan = create_kvpp_cache_allocation_plan(config, specs, 1)
        worker_config = apply_kvpp_kv_cache_plan(make_cache_config(specs, num_blocks), plan)
        with (
            patch.object(cache_storage, "get_current_vllm_config", return_value=config),
            patch.object(cache_storage, "get_layers_from_vllm_config", return_value=layers),
        ):
            caches = allocate_cache(worker_config, torch.device("cpu"), KVCacheLayout.LBNHC, [2])
        assert set(caches) == set(specs)
        assert len(worker_config.kv_cache_tensors) == len(specs)
        backing_size = worker_config.kv_cache_tensors[0].size
        assert plan.get_num_blocks(backing_size) == num_blocks
        assert plan.get_num_blocks(backing_size - 1) == num_blocks - 1
        assert all(torch.count_nonzero(part).item() == 0 for parts in caches.values() for part in parts)

        def base_ptr(index):
            return caches[layer_name(index)][0].data_ptr()

        # Target order advances even for locally owned layers. Only remote
        # targets may share one of the two alternating scratch ranges.
        persistent = (*owned, 17)
        self.assertEqual(len({base_ptr(i) for i in (*persistent, 9, 10)}), len(persistent) + 2)
        for i in range(9, 17):
            if i not in owned:
                self.assertEqual(base_ptr(i), base_ptr(9 + (i - 9) % 2))
        if transfer:
            self.assertEqual(base_ptr(persistent[0]) % KV_CACHE_BUFFER_ALIGNMENT, 0)

        parts = (*caches[layer_name(11)], *caches[indexer_name(11)])
        assert [part.nbytes for part in parts] == [64 * num_blocks, 8 * num_blocks, 4 * num_blocks]
        assert [part.data_ptr() - parts[0].data_ptr() for part in parts] == [0, 64 * num_blocks, 72 * num_blocks]
        caches[layer_name(9)][0].reshape(-1)[0] = 7
        for i in range(9, 18):
            expected = 7 if i in (9, 11, 13, 15) and i not in owned else 0
            self.assertEqual(caches[layer_name(i)][0].reshape(-1)[0].item(), expected)
        for value, part in enumerate(parts, 1):
            part.fill_(value)
        for value, part in enumerate(parts, 1):
            assert torch.all(part == value)

    def test_dspark_context_writes_survive_target_scratch_reuse(self):
        for rank in range(3):
            for draft_names in (None, ("draft.layers.9.attn", "draft.layers.103.attn", "draft.cache")):
                with self.subTest(rank=rank, drafts=draft_names):
                    self.check_draft_storage(rank, draft_names)

    def check_draft_storage(self, rank, draft_names):
        config, specs, drafts = make_dspark_kvpp_case(draft_names=draft_names)
        context = config.compilation_config.static_forward_context
        attach_kvpp_backends(context, specs, drafts=drafts)
        plan = create_kvpp_cache_allocation_plan(config, specs, kvpp_rank=rank)
        worker_config = apply_kvpp_kv_cache_plan(make_cache_config(specs), plan)
        with (
            patch.object(cache_storage, "get_current_vllm_config", return_value=config),
            patch.object(cache_storage, "get_layers_from_vllm_config", return_value=context),
        ):
            caches = allocate_cache(worker_config, torch.device("cpu"), KVCacheLayout.LBNHC, [2])
        draft_ranges = []
        # DSpark populates every draft layer before running the draft network.
        for value, name in enumerate(drafts, 1):
            k, v = caches[name]
            assert (k.nbytes, v.nbytes) == (3 * 64, 3 * 64)
            k.fill_(value)
            v.fill_(-value)
            draft_ranges.append((k.data_ptr(), k.data_ptr() + k.nbytes))
            draft_ranges.append((v.data_ptr(), v.data_ptr() + v.nbytes))
        for name, parts in caches.items():
            if name not in drafts:
                for part in parts:
                    start, end = part.data_ptr(), part.data_ptr() + part.nbytes
                    assert all(end <= d_start or start >= d_end for d_start, d_end in draft_ranges)
                    part.fill_(42)
        for value, name in enumerate(drafts, 1):
            k, v = caches[name]
            assert torch.all(k == value)
            assert torch.all(v == -value)
