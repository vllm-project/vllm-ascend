# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import torch
from vllm.v1.hisparse.decode_metrics import DecodeTopKMetrics
from vllm.v1.hisparse.global_lru import GlobalHotPool


def test_global_pool_uses_resident_and_deduplicates_host_across_requests():
    pool = GlobalHotPool(4, 2, 1, torch.float32, torch.device("cpu"), block_size=128)
    host = torch.arange(16, dtype=torch.float32).view(-1, 1)
    resident = (100 + torch.arange(16, dtype=torch.float32)).view(8, 2, 1)
    copies = []
    metrics = DecodeTopKMetrics(("layer.0",), 3, torch.device("cpu"))
    metrics.start(("a", "b", "inactive"))

    def copy_host(source_cache, target_cache, source, destination, mask):
        copies.extend(source[mask].tolist())
        target_cache.view(-1, 1)[destination[mask].long()] = source_cache[source[mask].long()]

    def copy_resident(source_cache, destination, row_ids):
        destination.copy_(source_cache.view(-1, 1)[row_ids.clamp_min(0).long()])

    runtime = SimpleNamespace(
        cache_ops=SimpleNamespace(hisparse_gather_plan=copy_host),
        backend=SimpleNamespace(gather_resident_rows=copy_resident),
        decode_topk_metrics=(metrics, 0),
        host_cache=host,
        request_state_indices=torch.tensor([1, 0, -1]),
    )
    handle = SimpleNamespace(
        runtime=runtime,
        source_block_table=torch.tensor([[4, 5], [4, 5], [4, 5]]),
        block_table=torch.tensor([[0, 0], [0, 3]]),
        view=SimpleNamespace(cache=resident, block_size=2),
    )

    active_rows = torch.tensor([2])

    def resolve(layer, requests, logical, *, row_offset=0):
        return pool.resolve(
            handle,
            layer,
            torch.tensor(requests),
            torch.tensor(logical),
            torch.tensor([4, 4, 4]),
            num_valid_rows=active_rows,
            row_offset=row_offset,
        )

    physical = resolve(0, [0, 1], [[0, 2], [0, 4]])
    assert physical[0, 0] == physical[1, 0]
    assert physical[1, 1] == -1
    assert copies == [8]
    assert pool.storage[physical[0].long(), 0].tolist() == [8, 106]
    assert metrics.counts.tolist() == [[[1, 1], [0, 1], [0, 0]]]

    assert resolve(0, [1], [[0, -1]])[0, 0] == physical[0, 0]
    assert copies == [8]
    assert resolve(0, [2], [[0, 1]]).tolist() == [[-1, -1]]
    assert metrics.counts.tolist() == [[[1, 1], [1, 1], [0, 0]]]

    # A replay can shrink the active rows while the captured shapes and
    # request IDs stay unchanged. A padded row must not refill or touch LRU.
    keys, lru = pool.keys.clone(), pool.lru.clone()
    active_rows.fill_(1)
    assert resolve(0, [1], [[1, 2]], row_offset=1).tolist() == [[-1, -1]]
    assert copies == [8]
    torch.testing.assert_close(pool.keys, keys)
    torch.testing.assert_close(pool.lru, lru)

    # A different layer has different payload identity, even with the same Host row.
    host[8, 0] = 80
    other_layer = resolve(1, [1], [[0, -1]])[0, 0]
    assert other_layer != physical[0, 0]
    assert pool.storage[other_layer.long(), 0] == 80

    # Core reports source page 4 recycled. Purge references in every layer.
    host[8, 0] = 800
    pool.invalidate(torch.tensor([4]), host.size(0), 2)
    assert (pool.keys == -1).all()
    recycled = resolve(0, [1], [[0, -1]])[0, 0]
    assert pool.storage[recycled.long(), 0] == 800
    assert copies == [8, 8, 8]
    pool.reset()
    assert (pool.keys == -1).all()
