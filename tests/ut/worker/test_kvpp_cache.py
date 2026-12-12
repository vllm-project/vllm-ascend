# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from tests.ut.kvpp_utils import (
    indexer_name,
    layer_name,
    make_cache_config,
    make_dspark_kvpp_case,
    make_kvpp_config,
    make_kvpp_specs,
)
from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
from vllm_ascend.attention.sfa_v1 import AscendSFABackend
from vllm_ascend.core.kv_cache_placement import apply_kvpp_kv_cache_plan, create_kvpp_cache_allocation_plan
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import KV_CACHE_BUFFER_ALIGNMENT
from vllm_ascend.worker.v2 import attn_utils


def _attach_kvpp_backends(context, specs, drafts=()):
    for name in specs:
        if name in drafts:
            backend = AscendFlashAttentionBackend
        elif name == indexer_name(11):
            backend = AscendSFAIndexerBackend
        else:
            backend = AscendSFABackend
        context[name].get_attn_backend = lambda b=backend: b
        context[name].num_heads = 1


@pytest.mark.parametrize("with_transfer", [False, True])
@pytest.mark.parametrize("num_blocks,total_bytes", [(3, 1176), (2, 784)])
def test_physical_allocations_and_scratch_aliases(monkeypatch, num_blocks, total_bytes, with_transfer):
    config = make_kvpp_config()
    if with_transfer:
        config.kv_transfer_config = SimpleNamespace(kv_connector="MooncakeConnectorV2")
    specs = make_kvpp_specs()
    context = config.compilation_config.static_forward_context
    _attach_kvpp_backends(context, specs)
    plan = create_kvpp_cache_allocation_plan(config, specs, kvpp_rank=1)
    worker_config = apply_kvpp_kv_cache_plan(make_cache_config(specs, num_blocks), plan)
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_args, **_kwargs: context)
    caches = attn_utils.allocate_kv_cache_main(worker_config, torch.device("cpu"), None, [2])

    assert set(caches) == set(specs)
    storages = {
        part.untyped_storage().data_ptr(): part.untyped_storage() for parts in caches.values() for part in parts
    }
    assert len(storages) == 1
    backing_storage = next(iter(storages.values()))
    expected_nbytes = total_bytes + (KV_CACHE_BUFFER_ALIGNMENT if with_transfer else 0)
    assert backing_storage.nbytes() == expected_nbytes
    if with_transfer:
        min_ptr = min(part.data_ptr() for parts in caches.values() for part in parts)
        assert min_ptr % KV_CACHE_BUFFER_ALIGNMENT == 0
    assert all(torch.count_nonzero(part).item() == 0 for parts in caches.values() for part in parts)

    def base_ptr(index):
        return caches[layer_name(index)][0].data_ptr()

    assert base_ptr(9) == base_ptr(11) == base_ptr(15)
    assert base_ptr(10) == base_ptr(16)
    assert len({base_ptr(i) for i in (9, 10, 12, 13, 14, 17)}) == 6

    parts = (*caches[layer_name(11)], *caches[indexer_name(11)])
    assert [part.nbytes for part in parts] == [64 * num_blocks, 8 * num_blocks, 4 * num_blocks]
    assert [part.data_ptr() - parts[0].data_ptr() for part in parts] == [0, 64 * num_blocks, 72 * num_blocks]
    caches[layer_name(9)][0].reshape(-1)[0] = 7
    assert all(caches[layer_name(i)][0].reshape(-1)[0].item() == 7 for i in (11, 15))
    assert all(caches[layer_name(i)][0].reshape(-1)[0].item() == 0 for i in (10, 12, 13, 14, 16, 17))
    for value, part in enumerate(parts, 1):
        part.fill_(value)
    for value, part in enumerate(parts, 1):
        assert torch.all(part == value)


@pytest.mark.parametrize("rank", [0, 1, 2])
@pytest.mark.parametrize("draft_names", [None, ("draft.layers.9.attn", "draft.layers.103.attn", "draft.cache")])
def test_dspark_context_writes_survive_target_scratch_reuse(monkeypatch, rank, draft_names):
    config, specs, drafts = make_dspark_kvpp_case(draft_names=draft_names)
    context = config.compilation_config.static_forward_context
    _attach_kvpp_backends(context, specs, drafts=drafts)
    plan = create_kvpp_cache_allocation_plan(config, specs, kvpp_rank=rank)
    worker_config = apply_kvpp_kv_cache_plan(make_cache_config(specs), plan)
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_args, **_kwargs: context)
    caches = attn_utils.allocate_kv_cache_main(worker_config, torch.device("cpu"), None, [2])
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
