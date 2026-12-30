# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""ML4 BF16 draft pages in the layerwise Memcache data plane."""

from types import SimpleNamespace as NS

import pytest
import torch

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401
from tests.ut.distributed.ascend_store.test_layerwise_strided_roundtrip import addresses
from tests.ut.distributed.ascend_store.test_segmented_cache_transfer import make_database, make_worker
from vllm_ascend.core.ml4_flashmla_pool import ML4_POOL_OPTION
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import MemcacheBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker


def keys(enabled):
    cfg = NS(
        additional_config={ML4_POOL_OPTION: enabled},
        parallel_config=NS(
            tensor_parallel_size=4,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=2,
            decode_context_parallel_size=1,
        ),
    )
    return MemcacheBackend.bind_layerwise_keys(
        vllm_config=cfg,
        kv_cache_config=NS(kv_cache_groups=[]),
        model_name="ml4",
        use_hybrid=False,
        grouped_block_size=[128],
    )


def test_memcache_lookup_publish_and_partial_keys_are_layout_specific():
    old, scheduler, worker = keys(False), keys(True), keys(True)
    full = worker.make_full_key(0, "abcd", 0, 0)
    assert scheduler.make_hit_check_keys(0, "abcd", 1) == [full]
    assert old.make_full_key(0, "abcd", 0, 0) == "ml4@abcd@0"
    assert full not in old.make_hit_check_keys(0, "abcd", 1)
    args = ("ml4", "request", 0, 1, 80, 0)
    assert old.make_partial_key(*args) != worker.make_partial_key(*args)


def test_layerwise_draft_finish_and_save_are_separate():
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.num_layers = 75
    worker.hf_config = NS(num_hidden_layers=72)
    worker._global_to_local_layer = {i: i for i in range(75)}
    worker._init_dflash_draft_layers(frozenset(f"model.layers.{i}.self_attn.attn" for i in range(72, 75)))
    worker.next_layer_to_submit, worker.current_layer, worker.can_put = 72, 72, True
    worker._get_num_local_layers = lambda: 75
    events = []
    worker.wait_for_layer_load = lambda: events.append(("load", worker.current_layer))
    worker.wait_for_previous_save = lambda: events.append(("done", worker.current_layer))

    def save(_):
        events.append(("save", worker.current_layer))
        worker.current_layer += 1

    worker.save_kv_layer = save
    worker.load_dflash_draft_kv()
    assert events == [("load", i) for i in range(72, 75)]
    assert worker.current_layer == 72
    worker.save_dflash_draft_kv(None)
    worker.save_dflash_draft_kv(None)
    assert events[3:] == [("save", 72), ("save", 73), ("save", 74), ("done", 75)]


@pytest.mark.parametrize("padding", [0, 64])
def test_gva_roundtrip_after_72_mixed_descriptor_layers(padding):
    # Target data are stand-ins: the test exercises descriptor offsets and
    # page ownership, without claiming to reproduce an SFA projection.
    n = 128 * 576
    page = 2 * n
    names = [f"model.layers.{i}.self_attn.attn" for i in range(75)]

    def memory(fill, gap):
        target = {
            name: (torch.zeros(3, 128, 1, 16, dtype=torch.uint8), torch.zeros(3, 128, 1, 8, dtype=torch.uint8))
            for name in names[:72]
        }
        raw = [torch.full((3, n + gap), fill, dtype=torch.bfloat16) for _ in range(3)]
        draft = {name: owner[:, :n].view(3, 128, 1, 576) for name, owner in zip(names[72:], raw, strict=True)}
        worker = make_worker({**target, **draft}, layerwise=True)
        db = make_database(worker, 1)
        db.block_size = [128]
        assert worker.group_layer_cache_entry_offsets[0][72:] == [144, 145, 146, 147]
        return raw, draft, db

    _, src, source = memory(-1, padding)
    raw, dst, restored = memory(-9, padding * 2)
    prior = 72 * 128 * (16 + 8)
    for j, name in enumerate(names[72:]):
        src[name][1].copy_(torch.arange(n).reshape(128, 1, 576).remainder(191) + j)
        a, sizes, gva = addresses(source, "gva", 1, 128, layer_id=72 + j)
        b, other_sizes, other_gva = addresses(restored, "gva", 1, 128, layer_id=72 + j)
        assert sizes == other_sizes == [page]
        assert gva == other_gva == [4096 + prior + j * page]
        assert a == [src[name][1].data_ptr()] and b == [dst[name][1].data_ptr()]
        # Copy only the descriptor payload and compare the surrounding padding.
        payload = src[name][1].view(torch.uint8).flatten().clone()
        offset = b[0] - raw[j].data_ptr()
        raw[j].view(torch.uint8).flatten()[offset : offset + sizes[0]].copy_(payload)
        assert torch.equal(src[name][1], dst[name][1])
        assert torch.all(raw[j][[0, 2]] == -9) and torch.all(raw[j][1, n:] == -9)
