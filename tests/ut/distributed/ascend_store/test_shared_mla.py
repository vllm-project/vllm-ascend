# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import Counter
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheGroup, MLAAttentionSpec

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import KeyMetadata
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_io import MemcacheStoreLayoutIO
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_layout import SharedPoolLayout
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_transfer import (
    SharedPoolTransfer,
    shared_draft_names,
    target_group_specs,
)
from vllm_ascend.distributed.kv_transfer.pd_pool.metadata import PoolPDRequest
from vllm_ascend.distributed.kv_transfer.pd_pool.worker import PoolPDWorker

from .test_shared_io import MemoryBackend
from .test_shared_layout import attention, copy_modes


@pytest.mark.parametrize("valid", [1, 3, 4, 5, 7, 8])
@pytest.mark.parametrize("layerwise", [False, True])
def test_mixed_compressed_mla_rows_and_empty_rope(valid, layerwise):
    """Logical pages contain two kernel pages and mixed compression ratios.

    A partial compressed row is NOT a prefix value: its live values reside
    in a separate circular state. Destination padding must remain untouched.
    """
    backend = MemoryBackend()
    bound = []
    for source in (True, False):
        specs, caches = {}, {}
        for name, ratio in (("main", 1), ("indexer", 4)):
            rows, width = 4 // ratio, 3
            backing = torch.full((6, rows * width + 5), -7.0)
            value = backing.as_strided((6, rows, 1, width), (rows * width + 5, width, width, 1))
            if source:
                value[2:4] = torch.arange(2 * rows * width).reshape(2, rows, 1, width)
            specs[name] = MLAAttentionSpec(
                block_size=8,
                num_kv_heads=1,
                head_size=width,
                dtype=torch.float32,
                tokens_per_state=ratio,
            )
            caches[name] = (value, value[..., :0])
        layout = SharedPoolLayout(
            KeyMetadata("model", 0, 0, 0),
            specs,
            local_tp=1,
            store_tp=1,
            rank=0,
            chunk_size=8,
            hash_block_size=4,
            cache_prefix="epoch",
        )
        layout.register(caches, 3)
        plans = (
            layout.objects(0, 1 if source else 2, "prefix")
            if valid == 8
            else layout.partial_objects(0, 1 if source else 2, "prefix", valid)
        )
        assert plans[0].size == (valid + valid // 4) * 3 * 4
        copy_modes(MemcacheStoreLayoutIO(backend), plans, source, layerwise if source else False)
        bound.append(caches)
    for name, ratio in (("main", 1), ("indexer", 4)):
        expected = bound[0][name][0][2:4].reshape(-1, 3)
        actual = bound[1][name][0][4:6].reshape(-1, 3)
        rows = valid // ratio
        torch.testing.assert_close(actual[:rows], expected[:rows], rtol=0, atol=0)
        assert torch.all(actual[rows:] == -7)


def mla(tp, rank, source, *, group_id=0):
    # Split latent/rope and indexer/scales, including different dtypes and
    # physical page padding. No model-specific dimensions in the binding.
    caches = {}
    for name, components in (
        ("model.layers.0.attn", ((5, torch.float32), (3, torch.float32))),
        ("model.layers.0.indexer", ((7, torch.int8), (1, torch.float32))),
    ):
        tensors = []
        for width, dtype in components:
            backing = torch.full((6, 2 * width + 5), -7, dtype=dtype)
            value = backing.as_strided((6, 2, 1, width), (2 * width + 5, width, width, 1))
            if source:
                value[2:4] = torch.arange(4 * width, dtype=dtype).reshape(2, 2, 1, width)
            tensors.append(value)
        caches[name] = tuple(tensors)
    spec = MLAAttentionSpec(block_size=4, num_kv_heads=1, head_size=8, dtype=torch.float32)
    layout = SharedPoolLayout(
        KeyMetadata("model", rank, 0, 0, group_id),
        {name: spec for name in caches},
        local_tp=tp,
        store_tp=8,
        rank=rank,
        chunk_size=4,
        hash_block_size=2,
        cache_prefix="epoch",
    )
    layout.register(caches, 3)
    return layout, caches


@pytest.mark.parametrize("enabled", [False, True])
def test_mla_prefix_tail_and_handoff_share_one_writer(enabled):
    extra = {"use_layerwise": True, "balance_replica_writes": enabled}
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_connector_extra_config=extra, kv_role="kv_producer"),
        model_config=SimpleNamespace(enforce_eager=True),
    )
    req = PoolPDRequest("r", 6, "prompt", [[1, 2]], [b"h2", b"h4", b"h6"])
    prefix = SimpleNamespace(
        load_spec=None,
        store_tp=None,
        save_start_token=0,
        save_end_token=4,
        published_prompt_end=0,
        block_ids_by_group=req.block_ids,
        block_hashes=req.block_hashes,
    )
    writers = []
    written = []
    owners = Counter()
    for rank in range(8):
        pool = SimpleNamespace(vllm_config=config, tp_size=8, tp_rank=rank, m_store=MemoryBackend())
        transfer = pool.shared_pool = SharedPoolTransfer(pool)
        layout, _caches = mla(8, rank, True)
        transfer.layouts[0] = layout
        if enabled:
            owners.update(i for i in range(64) if transfer.owns_mla_digest(layout, str(i)))
            assert any(transfer.owns_mla_digest(layout, str(i)) for i in range(64))
        worker = PoolPDWorker(pool)
        worker.handoff_store_tp = 8
        full = transfer._plans(prefix, writing=True)
        tail = worker._plans(req, tail_only=True, writing=True)
        keys = [plan.key for plan in full + tail]
        pins = worker._plans(req, tail_only=False, writing=True, keys_only=True)
        assert Counter(pins) == Counter(keys * 8)
        assert keys == [p.key for p in worker._plans(req, tail_only=False, writing=True)]
        writers.extend([rank] * len(keys))
        written.extend(keys)
        reads = [p.key for p in worker._plans(req, tail_only=False, writing=False)]
        assert len(reads) == 2
        if rank == 0:
            expected = reads
        assert reads == expected
    assert sorted(written) == sorted(expected)
    if not enabled:
        assert writers == [0, 0]
    else:
        assert owners == Counter(range(64))


@pytest.mark.parametrize("writer_tp,reader_tp", [(1, 8), (8, 1), (4, 8)])
@pytest.mark.parametrize("layerwise", [False, True])
@pytest.mark.parametrize("valid", [1, 3, 4])
def test_replicated_mla_components_and_tail(writer_tp, reader_tp, layerwise, valid):
    backend = MemoryBackend()
    writer, expected = mla(writer_tp, 0, True, group_id=9)
    plans = writer.objects(0, 1, "prefix") if valid == 4 else writer.partial_objects(0, 1, "prefix", valid)
    copy_modes(MemcacheStoreLayoutIO(backend), plans, True, layerwise)
    for rank in range(reader_tp):
        reader, actual = mla(reader_tp, rank, False, group_id=9)
        incoming = reader.objects(0, 2, "prefix") if valid == 4 else reader.partial_objects(0, 2, "prefix", valid)
        assert [p.key for p in incoming] == [p.key for p in plans]
        copy_modes(MemcacheStoreLayoutIO(backend), incoming, False, False)
        for name in actual:
            for result, wanted in zip(actual[name], expected[name], strict=True):
                flat = result[4:6].reshape(4, -1)
                torch.testing.assert_close(flat[:valid], wanted[2:4].reshape(4, -1)[:valid], rtol=0, atol=0)
                assert torch.all(flat[valid:] == -7)
                assert torch.all(result[:4] == -7)
    assert len(backend.objects) == 1
    assert not backend.leases


def test_hnd_tail_uses_existing_store_shards():
    backend = MemoryBackend()
    for rank in range(2):
        layout, _ = attention(2, rank, source=True, chunk=4)
        copy_modes(MemcacheStoreLayoutIO(backend), layout.partial_objects(0, 1, "tail", 3), True, True)
    for rank in range(4):
        reader, actual = attention(4, rank, source=False, chunk=4)
        _, expected = attention(4, rank, source=True, chunk=4)
        copy_modes(MemcacheStoreLayoutIO(backend), reader.partial_objects(0, 2, "tail", 3), False, False)
        for name in actual:
            for result, wanted in zip(actual[name], expected[name], strict=True):
                torch.testing.assert_close(result[4], wanted[2], rtol=0, atol=0)
                torch.testing.assert_close(result[5, :, :1], wanted[3, :, :1], rtol=0, atol=0)
                assert torch.all(result[5, :, 1:] == -99)


def test_full_and_partial_namespaces_cannot_alias():
    layout, _ = mla(1, 0, True)
    full = layout.objects(0, 1, "same")[0]
    tail = layout.partial_objects(0, 1, "same", 3)[0]
    assert full.key != tail.key
    assert tail.size * 4 == full.size * 3
    with pytest.raises(ValueError):
        layout.partial_objects(0, 1, "same", 4)


@pytest.mark.parametrize("group_id", [0, 1, 4])
def test_target_keys_preserve_cache_group_across_tp(group_id):
    target, caches = mla(8, 0, True, group_id=group_id)
    spec = next(iter(target.specs.values()))
    draft = KVCacheGroup.from_layers({"draft.layers.0.attn": FullAttentionManager.layer_config(spec)})
    assert target_group_specs(draft, {"draft.layers.0.attn"}) == {}
    target_group = KVCacheGroup.from_layers(dict.fromkeys(caches, FullAttentionManager.layer_config(spec)))
    assert target_group_specs(target_group) == target.specs
    receiver, _ = mla(4, 1, False, group_id=group_id)
    other_group, _ = mla(4, 1, False, group_id=group_id + 1)
    assert f"@group:{group_id}@" in target.key(0, "hash")
    assert target.key(0, "hash") == receiver.key(0, "hash")
    assert target.key(0, "hash") != other_group.key(0, "hash")
    tail = target.partial_objects(0, 1, "hash", 3)[0]
    assert tail.key == receiver.partial_objects(0, 2, "hash", 3)[0].key
    assert tail.key != other_group.partial_objects(0, 2, "hash", 3)[0].key


def test_draft_indexer_inherits_exact_main_owner_without_runner_changes():
    from vllm_ascend.core.kv_cache_interface import AscendIndexerKPoolTailSpec, AscendSFAIndexerCacheSpec
    from vllm_ascend.models.glm5next.kv_cache import KpoolTailManager

    main = MLAAttentionSpec(block_size=4, num_kv_heads=1, head_size=8, dtype=torch.float32)
    indexer = AscendSFAIndexerCacheSpec(block_size=4, num_kv_heads=1, head_size=7, dtype=torch.int8)
    tail = AscendIndexerKPoolTailSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=7,
        dtype=torch.float32,
        sliding_window=4,
        compress_ratio=4,
        ring_capacity=4,
    )
    groups = [
        KVCacheGroup.from_layers({"draft.layers.0.self_attn.attn": FullAttentionManager.layer_config(main)}),
        KVCacheGroup.from_layers(
            dict.fromkeys(
                ("draft.layers.0.self_attn.indexer.k_cache", "model.layers.0.self_attn.indexer.k_cache"),
                FullAttentionManager.layer_config(indexer),
            )
        ),
        KVCacheGroup.from_layers(
            dict.fromkeys(
                ("draft.layers.0.self_attn.indexer.tail_cache", "model.layers.0.self_attn.indexer.tail_cache"),
                KpoolTailManager.layer_config(tail),
            )
        ),
    ]
    modules = {"draft.layers.0.self_attn.attn": SimpleNamespace(is_draft_layer=True)}
    draft = shared_draft_names(SimpleNamespace(kv_cache_groups=groups), modules)
    assert draft == {
        "draft.layers.0.self_attn.attn",
        "draft.layers.0.self_attn.indexer.k_cache",
        "draft.layers.0.self_attn.indexer.tail_cache",
    }
    assert list(target_group_specs(groups[1], draft)) == ["model.layers.0.self_attn.indexer.k_cache"]
    assert list(target_group_specs(groups[2], draft)) == ["model.layers.0.self_attn.indexer.tail_cache"]


def test_quantization_semantics_are_not_inferred_from_equal_payload_size():
    from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec

    keys = []
    for quantized in (False, True):
        spec = AscendSFAIndexerCacheSpec(
            block_size=4, num_kv_heads=1, head_size=8, dtype=torch.int8, cache_sparse_li_c8=quantized
        )
        layout = SharedPoolLayout(
            KeyMetadata("model", 0, 0, 0),
            {"layer.0": spec},
            local_tp=1,
            store_tp=1,
            rank=0,
            chunk_size=4,
            hash_block_size=4,
            cache_prefix="epoch",
        )
        layout.register({"layer.0": (torch.zeros((2, 4, 1, 8), dtype=torch.int8),)}, 2)
        keys.append(layout.key(0, "same-prefix"))
    assert keys[0] != keys[1]
