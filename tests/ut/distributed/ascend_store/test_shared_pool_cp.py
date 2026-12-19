# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the shared object protocol across simulated PCP and DCP workers."""

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.mamba.mamba_utils import get_conv_state_layout

from vllm_ascend.core.kv_cache_compat import LegacyMLAAttentionSpec as MLAAttentionSpec
from vllm_ascend.core.kv_cache_compat import UniformTypeKVCacheSpecs
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import ReqMeta
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_transfer import SharedPoolTransfer
from vllm_ascend.distributed.kv_transfer.pd_pool.metadata import PoolPDRequest
from vllm_ascend.distributed.kv_transfer.pd_pool.worker import PoolPDWorker

from .test_shared_io import MemoryBackend
from .test_shared_layout import copy_modes, state


def bind(
    backend,
    tp,
    pcp,
    dcp,
    rank,
    spec,
    caches,
    *,
    interleave=4,
    peer=None,
    role="kv_producer",
    hash_size=None,
    num_blocks=3,
):
    # In a full DCP group rank order is sorted by global rank. A
    # PCP-only DCP group spans the PCP coordinates of a single TP rank.
    pcp_rank, tp_rank = divmod(rank, tp)
    dcp_rank = pcp_rank if dcp == pcp else rank % dcp
    extra = {"store_tp_size": tp * pcp, "cache_prefix": "epoch"}
    if peer is not None:
        extra["prefill_dcp_size" if role == "kv_consumer" else "decode_dcp_size"] = peer
    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=interleave),
            kv_transfer_config=SimpleNamespace(
                kv_connector="LayerwisePoolConnector",
                kv_role=role,
                kv_connector_extra_config=extra,
            ),
        ),
        model_name="model",
        tp_size=tp,
        tp_rank=tp_rank,
        pcp_size=pcp,
        pcp_rank=pcp_rank,
        dcp_size=dcp,
        dcp_rank=dcp_rank,
        m_store=backend,
        cache_transfer_granularity=spec.block_size * dcp,
        hash_block_size=hash_size or spec.block_size * dcp,
        kv_cache_config=SimpleNamespace(
            num_blocks=num_blocks, kv_cache_groups=[SimpleNamespace(layer_names=list(caches), kv_cache_spec=spec)]
        ),
        _as_cache_tuple=tuple,
    )
    worker.shared_pool = SharedPoolTransfer(worker)
    worker.shared_pool.register(caches)
    return PoolPDWorker(worker)


def mla_worker(backend, tp, pcp, dcp, rank, source, *, interleave=4):
    spec = MLAAttentionSpec(block_size=4, num_kv_heads=1, head_size=2, dtype=torch.float32)
    kv = torch.full((3, 4, 1, 2), -1.0)
    caches = {"model.layers.0.attn": (kv,)}
    if dcp > 1:
        indexer = AscendSFAIndexerCacheSpec(
            block_size=4, num_kv_heads=1, head_size=2, dtype=torch.float32, sfa_dcp_replicated_indexer_size=dcp
        )
        index = torch.full((3, 4 * dcp, 1, 2), -1.0)
        caches["model.layers.0.indexer"] = (index,)
        spec = UniformTypeKVCacheSpecs(block_size=4, kv_cache_specs=dict(zip(caches, (spec, indexer), strict=True)))
    if source:
        shard = rank // tp if dcp == pcp else rank % dcp
        for block in (1, 2):
            kv[block] = torch.arange(8).view(4, 1, 2) + shard * 10 + block * 100
            if dcp > 1:
                index[block] = torch.arange(8 * dcp).view(-1, 1, 2) + block * 1000
    return bind(
        backend,
        tp,
        pcp,
        dcp,
        rank,
        spec,
        caches,
        interleave=interleave,
        role="kv_producer" if source else "kv_consumer",
    ), caches


@pytest.mark.parametrize(("tp", "pcp", "dcp", "decode_tp"), [(2, 2, 1, 2), (4, 1, 2, 2), (2, 2, 2, 4), (2, 2, 4, 4)])
def test_pd_cp_full_tail_and_missing_shard(tp, pcp, dcp, decode_tp):
    backend = MemoryBackend()
    page = 4 * dcp
    tail = page - 2 if dcp == 1 else 6
    request = PoolPDRequest("r", page + tail, "prompt", [[1, 2]], [b"hash"], store_tp=tp * pcp)
    writes: Counter[str] = Counter()
    pins: Counter[str] = Counter()
    releases: Counter[str] = Counter()
    schemas = set()
    for rank in range(tp * pcp):
        producer, _ = mla_worker(backend, tp, pcp, dcp, rank, True)
        common = producer.transfer
        schemas.add(common.describe_groups()["handoff_schema"])
        full = ReqMeta("r", block_ids_by_group=[[1]], block_hashes=[b"hash"], can_save=True, save_end_token=page)
        plans = common._plans(full, writing=True) + producer._plans(request, tail_only=True, writing=True)
        writes.update(plan.key for plan in plans)
        pins.update(producer._plans(request, tail_only=False, writing=True, keys_only=True))
        copy_modes(common.io, plans, True, True)
        common.close()
    assert len(schemas) == 1
    request.handoff_schema = schemas.pop()
    assert all(count == 1 for count in writes.values())
    assert len(writes) == (2 if dcp == 1 else dcp + 1 + 2 + 1)
    for rank in range(decode_tp):
        decoder, caches = mla_worker(backend, decode_tp, 1, dcp, rank, False)
        reference, expected = mla_worker(MemoryBackend(), decode_tp, 1, dcp, rank, True)
        decoder._restore(request)
        releases.update(decoder._plans(request, tail_only=False, writing=False, keys_only=True))
        for name, (value,) in caches.items():
            valid = tail if "indexer" in name else min(4, max(0, tail - rank % dcp * 4))
            torch.testing.assert_close(value[1], expected[name][0][1])
            torch.testing.assert_close(value[2, :valid], expected[name][0][2, :valid])
            assert torch.all(value[2, valid:] == -1)
        assert decoder.transfer.lookup(page, [b"hash"]) == page
        if rank == 0:
            for key in list(backend.readable):
                if "partial_" not in key:
                    backend.readable.remove(key)
                    assert decoder.transfer.lookup(page, [b"hash"]) == 0
                    backend.readable.add(key)
        decoder.transfer.close()
        reference.transfer.close()
    assert pins == releases and set(pins) == set(writes)


def test_dcp_interleave_is_part_of_schema_and_tail_mapping():
    for interleave in (1, 2, 4):
        schemas = set()
        for rank in range(4):
            producer, _ = mla_worker(MemoryBackend(), 2, 2, 4, rank, True, interleave=interleave)
            layout = producer.transfer.layouts[0]
            with pytest.raises(ValueError, match="equal logical page sizes"):
                layout.producer_view(8, 4)
            schemas.add(producer.transfer.describe_groups()["handoff_schema"])
            for end in range(1, 16):
                rows = sum(t // interleave % 4 == rank for t in range(end))
                plans = layout.partial_objects(0, 1, "id", end)
                assert sum(p.size for p in plans) == rows * 8
            producer.transfer.close()
        assert len(schemas) == 1
        if interleave == 1:
            request = PoolPDRequest("r", 7, "prompt", [[1]], [], store_tp=4, handoff_schema=schemas.pop())
        else:
            decoder, _ = mla_worker(MemoryBackend(), 4, 1, 4, 0, False, interleave=interleave)
            with pytest.raises(ValueError, match="schema"):
                decoder._restore(request)
            decoder.transfer.close()


@pytest.mark.parametrize(("peer", "interleave"), [(0, 4), (3, 4), (4, 2), (16, 4)])
def test_cross_dcp_rejects_incompatible_pages(peer, interleave):
    spec = MLAAttentionSpec(block_size=4, num_kv_heads=1, head_size=2, dtype=torch.float32)
    with pytest.raises(ValueError, match="DCP"):
        bind(
            MemoryBackend(),
            2,
            1,
            2,
            0,
            spec,
            {"model.layers.0.attn": (torch.zeros(3, 4, 1, 2),)},
            interleave=interleave,
            peer=peer,
        )


@pytest.mark.parametrize(("prefill", "decode"), [(1, 4), (4, 1), (2, 4), (4, 2)])
def test_cross_dcp_restores_prefill_pages_and_tail(prefill, decode):
    # Four workers on each side. The same 16-token logical page is
    # physically wider on the side with fewer sequence partitions.
    backend = MemoryBackend()
    request = PoolPDRequest("r", 23, "prompt", [[1, 2]], [b"hash"], store_tp=4)
    pins: Counter[str] = Counter()
    releases: Counter[str] = Counter()
    expected = torch.arange(64, dtype=torch.float32).reshape(2, 16, 1, 2)
    schemas = set()
    for source, local, peer in [(True, prefill, decode), (False, decode, prefill)]:
        width = 16 // local
        spec = MLAAttentionSpec(block_size=width, num_kv_heads=1, head_size=2, dtype=torch.float32)
        for rank in range(4):
            start = rank % local * width
            wanted = expected[:, start : start + width]
            value = torch.full((3, width, 1, 2), -1.0)
            pd = bind(
                backend,
                4,
                1,
                local,
                rank,
                spec,
                {"model.layers.0.attn": (value,)},
                interleave=width,
                peer=peer,
                role="kv_producer" if source else "kv_consumer",
            )
            schemas.add(pd.transfer.describe_groups()["handoff_schema"])
            if source:
                value[1:].copy_(wanted)
                plans = pd._plans(request, tail_only=False, writing=True)
                copy_modes(pd.transfer.io, plans, True, False)
                pins.update(pd._plans(request, tail_only=False, writing=True, keys_only=True))
            else:
                assert pd.transfer.lookup(16, [b"hash"]) == 16
                pd._restore(request)
                releases.update(pd._plans(request, tail_only=False, writing=False, keys_only=True))
                rows = min(width, max(0, 7 - start))
                torch.testing.assert_close(value[1], wanted[0])
                torch.testing.assert_close(value[2, :rows], wanted[1, :rows])
                assert torch.all(value[2, rows:] == -1)
            pd.transfer.close()
    assert pins == releases and len(pins) == 6
    assert len(schemas) == 1
    assert backend.readable == set(pins)


@pytest.mark.parametrize(
    "p_page,d_page,length,local",
    [
        (8, 6, 12, 0),
        (8, 6, 12, 6),
        (6, 8, 12, 8),
        (6, 8, 11, 0),
        (8, 6, 7, 0),
        (8, 6, 8, 0),
        (6, 6, 11, 0),
    ],
)
@pytest.mark.parametrize("lookahead", [0, 1])
@pytest.mark.parametrize("ratio", [1, 2])
def test_pd_producer_pages_restore_into_private_kernel_blocks(p_page, d_page, length, local, lookahead, ratio):
    backend = MemoryBackend()
    name = "model.layers.0.attn"

    def endpoint(page, source):
        spec = MLAAttentionSpec(
            block_size=page, num_kv_heads=1, head_size=3, dtype=torch.float32, tokens_per_state=ratio
        )
        # Each scheduler page consists of several two-token kernel blocks.
        values = tuple(torch.full((3, page // ratio, 1, width), -1.0) for width in (2, 1))
        if source:
            for i, value in enumerate(values):
                value.copy_(torch.arange(value.numel()).view_as(value) + 100 * i)
        caches = {name: tuple(value.view(-1, 2 // ratio, 1, value.shape[-1]) for value in values)}
        return bind(
            backend,
            1,
            2 if source else 1,
            1,
            0,
            spec,
            caches,
            role="kv_producer" if source else "kv_consumer",
            hash_size=2 if source else page,
        ), values

    producer, source = endpoint(p_page, True)
    decoder, dest = endpoint(d_page, False)
    reusable = length - lookahead
    hashes = [bytes([i]) for i in range(reusable // 2)]
    tail = PoolPDRequest("r", length, "prompt", [[1, 2]], hashes, store_tp=2)
    full = ReqMeta("r", block_ids_by_group=[[1, 2]], block_hashes=hashes, can_save=True, save_end_token=reusable)
    plans = producer.transfer._plans(full, writing=True) + producer._plans(tail, tail_only=True, writing=True)
    copy_modes(producer.transfer.io, plans, True, False)
    assert producer.transfer.lookup(reusable, hashes) == reusable // p_page * p_page
    assert any("pd_full_" in key for key in backend.readable) == bool(lookahead and length % p_page == 0)
    blocks = [2, 1] if length - 1 > d_page else [2]
    receive = replace(
        tail,
        block_ids=[blocks],
        local_tokens=local,
        unhashed_block_ids=[blocks[local // d_page :]],
        producer_pages=[p_page],
        producer_hash_size=2,
        handoff_schema=producer.transfer.describe_groups()["handoff_schema"],
    )
    before = decoder.transfer.describe_groups()
    with pytest.raises(ValueError, match="schema"):
        decoder._restore(replace(receive, handoff_schema="wrong"))
    assert all(torch.all(value == -1) for value in dest)
    decoder._restore(receive)
    assert before == decoder.transfer.describe_groups()
    assert not backend.leases
    assert set(decoder._plans(receive, tail_only=False, writing=False, keys_only=True)) == backend.readable
    for original, actual in zip(source, dest, strict=True):
        expected = torch.full_like(actual, -1)
        for row in range(local // ratio, min(length, len(blocks) * d_page) // ratio):
            token = row * ratio
            expected[blocks[token // d_page], token % d_page // ratio] = original[
                1 + token // p_page, token % p_page // ratio
            ]
        torch.testing.assert_close(actual, expected)
    producer.transfer.close()
    decoder.transfer.close()


def _stripe_endpoint(backend, geometry, rank, source, ratio, peer=None):
    width, page, stripe = geometry
    tp, pcp = (2, 2) if source and width > 1 else (4 if source else width, 1)
    spec = MLAAttentionSpec(block_size=page, num_kv_heads=1, head_size=3, dtype=torch.float32, tokens_per_state=ratio)
    values = tuple(torch.full((9, page // ratio, 1, n), -1.0) for n in (2, 1))
    caches = {"model.layers.0.attn": tuple(t.view(-1, 2 // ratio, 1, t.shape[-1]) for t in values)}
    worker = bind(
        backend,
        tp,
        pcp,
        width,
        rank,
        spec,
        caches,
        interleave=stripe,
        peer=peer,
        role="kv_producer" if source else "kv_consumer",
        hash_size=2 if source else page,
        num_blocks=9,
    )
    return worker, values


def _fill_stripes(values, geometry, rank, blocks, length, ratio, local=0):
    # Oracle independent of the transfer planner. Filter the global token
    # sequence by owner, then pack its complete rows in local table order.
    width, page, stripe = geometry
    owned = [t for t in range(length) if t // stripe % width == rank]
    for row in range(len(owned) // ratio):
        token = owned[row * ratio]
        if token < local:
            continue
        index, offset = divmod(row, page // ratio)
        for component, value in enumerate(values):
            value[blocks[index], offset] = token * 10 + component * 3 + torch.arange(value.shape[-1])


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize(
    "prefill,decode,length,local,peer",
    [
        ((2, 4, 4), (4, 4, 4), 23, 0, None),
        ((4, 4, 4), (2, 4, 4), 23, 8, None),
        ((2, 6, 2), (4, 4, 4), 23, 16, None),
        ((4, 4, 2), (2, 6, 6), 25, 12, None),
        ((2, 4, 2), (2, 4, 4), 15, 0, None),
        ((1, 6, 6), (4, 4, 2), 23, 16, None),
        ((4, 4, 2), (1, 6, 6), 19, 6, None),
        ((2, 8, 8), (4, 6, 2), 31, 0, 4),
        ((2, 128, 128), (4, 128, 128), 512, 0, None),
    ],
)
def test_pd_global_token_mapping_across_dcp_pages(prefill, decode, length, local, peer, ratio):
    backend = MemoryBackend()
    pins: Counter[str] = Counter()
    releases: Counter[str] = Counter()
    source_blocks = [3, 1, 6, 2, 7, 4, 8, 5]
    page = prefill[0] * prefill[1]
    hashes = [bytes([i]) for i in range(length // 2)]
    tail = PoolPDRequest("r", length + 1, "prompt", [source_blocks], hashes, cache_tokens=length, store_tp=4)
    for rank in range(4):
        producer, values = _stripe_endpoint(backend, prefill, rank, True, ratio, peer)
        _fill_stripes(values, prefill, producer.pool.dcp_rank, source_blocks, length, ratio)
        groups = producer.transfer.describe_groups()
        full = ReqMeta(
            "r", block_ids_by_group=[source_blocks], block_hashes=hashes, can_save=True, save_end_token=length
        )
        plans = producer.transfer._plans(full, writing=True) + producer._plans(tail, tail_only=True, writing=True)
        pins.update(producer._plans(tail, tail_only=False, writing=True, keys_only=True))
        if plans:
            copy_modes(producer.transfer.io, plans, True, False)
        producer.transfer.close()
    assert set(pins) == backend.readable
    logical = decode[0] * decode[1]
    blocks = [8, 1, 4, 7, 2, 6, 3, 5][: (length + logical - 1) // logical]
    receive = replace(
        tail,
        block_ids=[blocks],
        local_tokens=local,
        unhashed_block_ids=[blocks[local // logical :]],
        handoff_schema=groups["handoff_schema"],
        producer_pages=[page],
        producer_hash_size=2,
        producer_dcp=groups["dcp_layouts"],
    )
    for rank in range(decode[0]):
        decoder, values = _stripe_endpoint(backend, decode, rank, False, ratio)
        expected = tuple(torch.full_like(t, -1) for t in values)
        _fill_stripes(expected, decode, decoder.pool.dcp_rank, blocks, length, ratio, local)
        before = decoder.transfer.describe_groups()
        decoder._restore(receive)
        assert before == decoder.transfer.describe_groups()
        releases.update(decoder._plans(receive, tail_only=False, writing=False, keys_only=True))
        for actual, wanted in zip(values, expected, strict=True):
            torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
        decoder.transfer.close()
    assert releases == pins
    assert not backend.leases


def test_pd_dcp_maps_replicated_indexer_independently():
    backend = MemoryBackend()
    tail = PoolPDRequest("r", 15, "prompt", [[1, 2]], [b"prefix"], store_tp=4)
    for rank in range(4):
        p, tensors = mla_worker(backend, 2, 2, 2, rank, True)
        for name, (value,) in tensors.items():
            if "indexer" in name:
                value[1:] = torch.arange(16).view(2, 8, 1, 1)
            else:
                value[1:] = torch.arange(16).view(2, 2, 4)[:, p.pool.dcp_rank, :, None, None]
        groups = p.transfer.describe_groups()
        assert groups["dcp_layouts"] == {"model.layers.0.attn": [2, 2, 4]}
        plans = p._plans(tail, tail_only=False, writing=True)
        if plans:
            copy_modes(p.transfer.io, plans, True, False)
        p.transfer.close()
    for rank in range(4):
        d, tensors = mla_worker(backend, 4, 1, 4, rank, False, interleave=2)
        receive = replace(
            tail,
            block_ids=[[2]],
            producer_pages=[8],
            producer_hash_size=8,
            producer_dcp=groups["dcp_layouts"],
            handoff_schema=groups["handoff_schema"],
        )
        d._restore(receive)
        for name, (value,) in tensors.items():
            expected = torch.full_like(value, -1)
            width = 1 if "indexer" in name else 4
            tokens = [t for t in range(15) if t // 2 % width == rank % width]
            expected[2, : len(tokens)] = torch.tensor(tokens)[:, None, None]
            torch.testing.assert_close(value, expected)
        d.transfer.close()


def test_pd_dcp_invalid_geometry_and_missing_ranges_fail_before_copy():
    backend = MemoryBackend()
    p, _ = _stripe_endpoint(backend, (2, 4, 4), 0, True, 2)
    d, values = _stripe_endpoint(backend, (4, 4, 2), 0, False, 2)
    groups = p.transfer.describe_groups()
    receive = PoolPDRequest(
        "r",
        9,
        "prompt",
        [[1]],
        [b"h"] * 4,
        cache_tokens=8,
        store_tp=4,
        producer_pages=[8],
        producer_hash_size=2,
        producer_dcp=groups["dcp_layouts"],
        handoff_schema=groups["handoff_schema"],
    )
    for geometry in ([2, 2, 3], [2, 2, 1], [2, 2, 2], [3, 3, 2], [2, 3, 2]):
        with pytest.raises(ValueError, match="DCP|compressed|schema"):
            d._restore(replace(receive, producer_dcp={"model.layers.0.attn": geometry}))
    with pytest.raises(ValueError, match="allocated"):
        d._restore(replace(receive, block_ids=[[0]]))
    with pytest.raises(RuntimeError, match="lease"):
        d._restore(receive)
    assert not backend.leases
    assert all(torch.all(t == -1) for t in values)
    p.transfer.close()
    d.transfer.close()


def test_pcp_state_handoff_uses_decode_checkpoint_index(monkeypatch):
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", "SD")
    get_conv_state_layout.cache_clear()
    backend = MemoryBackend()
    try:
        for rank in range(4):
            layout, tensors, _ = state(4, rank % 2 * 2 + rank // 2, True, "SD")
            name, spec = next(iter(layout.specs.items()))
            producer = bind(backend, 2, 2, 1, rank, replace(spec, block_size=8), {name: tensors})
            tail = PoolPDRequest("r", 8, "prompt", [[1]], [], cache_tokens=7, store_tp=4)
            schema = producer.transfer.describe_groups()["handoff_schema"]
            copy_modes(producer.transfer.io, producer._plans(tail, tail_only=True, writing=True), True, False)
            producer.transfer.close()
        for rank in range(2):
            layout, tensors, _ = state(2, rank, False, "SD")
            name, spec = next(iter(layout.specs.items()))
            decoder = bind(backend, 2, 1, 1, rank, spec, {name: tensors}, role="kv_consumer")
            decoder._restore(
                replace(tail, block_ids=[[0, 2]], producer_pages=[8], producer_hash_size=8, handoff_schema=schema)
            )
            _, expected, _ = state(2, rank, True, "SD")
            for actual, target in zip(tensors, expected, strict=True):
                torch.testing.assert_close(actual[2], target[1])
            decoder.transfer.close()
    finally:
        get_conv_state_layout.cache_clear()


def test_pcp_state_heads_restore_on_decode(monkeypatch):
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", "SD")
    get_conv_state_layout.cache_clear()
    backend = MemoryBackend()
    try:
        for source, tp, pcp in [(True, 2, 2), (False, 2, 1)]:
            for rank in range(tp * pcp):
                head_rank = rank % tp * pcp + rank // tp
                layout, tensors, _ = state(tp * pcp, head_rank, source, "SD")
                name, spec = next(iter(layout.specs.items()))
                pd = bind(
                    backend, tp, pcp, 1, rank, spec, {name: tensors}, role="kv_producer" if source else "kv_consumer"
                )
                group = next(pd.transfer.prefix_layouts(4))[1]
                copy_modes(pd.transfer.io, group.objects(0, 1, "checkpoint"), source, False)
                if not source:
                    _, expected, _ = state(tp, rank, True, "SD")
                    for actual, target in zip(tensors, expected, strict=True):
                        torch.testing.assert_close(actual[1], target[1])
                pd.transfer.close()
        assert len(backend.readable) == 4
    finally:
        get_conv_state_layout.cache_clear()
