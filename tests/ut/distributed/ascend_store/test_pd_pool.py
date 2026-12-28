# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import time
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.v1.request import RequestStatus

from vllm_ascend.core.kv_cache_interface import AscendIndexerKPoolTailSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import lookup_key
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    KeyMetadata,
    LoadSpec,
    ReqMeta,
    block_hash_to_str,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_io import MemCacheAllocationError
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_layout import RequestStateLayout
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_mtp import draft_key_suffixes
from vllm_ascend.distributed.kv_transfer.pd_pool import scheduler as pd_scheduler
from vllm_ascend.distributed.kv_transfer.pd_pool.connector import LayerwisePoolConnector
from vllm_ascend.distributed.kv_transfer.pd_pool.metadata import (
    POOL_PD_MTP_PROTOCOL,
    POOL_PD_PROTOCOL,
    PoolPDMetadata,
    PoolPDRequest,
    prompt_digest,
)
from vllm_ascend.distributed.kv_transfer.pd_pool.scheduler import PoolPDScheduler
from vllm_ascend.distributed.kv_transfer.pd_pool.worker import PoolPDWorker

from .test_shared_io import MemoryBackend
from .test_shared_transfer import step, transfer


def test_background_pd_receive_retains_destination_through_cancel(monkeypatch):
    import ctypes

    from .test_shared_io import plan

    backend = MemoryBackend()
    common, _ = transfer(backend, 2, 0, False, False)
    source = ctypes.create_string_buffer(b"abcdefgh", 8)
    destination = ctypes.create_string_buffer(8)
    published = common.io.begin([plan(source)], writing=True)
    common.io.copy(published)
    common.io.finish(published)
    entered, release = Event(), Event()
    bound = []
    monkeypatch.setattr(backend, "set_device", lambda: bound.append(get_ident()))
    native = backend.batch_copy

    def delayed_copy(*args):
        assert get_ident() == bound[0] != main_thread
        entered.set()
        assert release.wait(5)
        return native(*args)

    main_thread = get_ident()
    monkeypatch.setattr(backend, "batch_copy", delayed_copy)
    worker = PoolPDWorker(SimpleNamespace(shared_pool=common, shutdown=lambda: None), background_receive=True)
    monkeypatch.setattr(worker, "_plans", lambda *a, **kw: [plan(destination)])
    first, queued = (PoolPDRequest(rid, 2, "prompt", [[1]], []) for rid in ("in-flight", "queued"))
    try:
        worker.start_load(PoolPDMetadata(step(), receives=[first, queued]))
        assert entered.wait(5)
        worker.finish()  # Old decode can finish its step before the native read returns.
        result = worker.take_results({"in-flight", "queued"})
        assert result.finished_recving == {"queued"} and not result.failed_recving
        assert not backend.leases and destination.raw == bytes(8)
        release.set()
        worker.receives["in-flight"].result(timeout=5)
        assert worker.take_results().finished_recving == {"in-flight"}
        assert not worker.take_results().finished_recving
        assert destination.raw == source.raw and not backend.leases
    finally:
        release.set()
        worker.shutdown()


def test_background_pd_receive_never_reads_from_unpublished_local_write(monkeypatch):
    import ctypes

    from .test_shared_io import plan

    backend = MemoryBackend()
    common, _ = transfer(backend, 2, 0, False, False)
    destination = ctypes.create_string_buffer(8)
    local_write = common.io.begin([plan(destination)], writing=True)
    worker = PoolPDWorker(SimpleNamespace(shared_pool=common, shutdown=lambda: None), background_receive=True)
    monkeypatch.setattr(worker, "_plans", lambda *a, **kw: [plan(destination)])
    request = PoolPDRequest("recv", 2, "prompt", [[1]], [])
    try:
        worker.start_load(PoolPDMetadata(step(), receives=[request]))
        with pytest.raises(RuntimeError, match="key read failed"):
            worker.receives["recv"].result(timeout=5)
        result = worker.take_results()
        assert result.failed_recving == result.finished_recving == {"recv"}
        assert not local_write.closed and backend.leases == {"shared-key"}
        common.io.copy(local_write)
        common.io.finish(local_write)
        worker.start_load(PoolPDMetadata(step(), receives=[request]))
        worker.receives["recv"].result(timeout=5)
        result = worker.take_results()
        assert result.finished_recving == {"recv"} and not result.failed_recving
    finally:
        worker.shutdown()
        common.io.abort(local_write)


def test_pd_forwards_pool_checkpoint_completion_and_releases_pins():
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import KVPoolScheduler
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker

    scheduler = object.__new__(KVPoolScheduler)
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.in_flight_save_blocks import InFlightSaveBlockTracker
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import BoundaryPut, ReqMeta

    scheduler.cache_coordinator = None
    scheduler._in_flight_save_blocks = InFlightSaveBlockTracker(8)
    blocks = [SimpleNamespace(ref_cnt=1) for _ in range(3)]

    def touch(items):
        for block in items:
            block.ref_cnt += 1

    def free(items):
        for block in items:
            block.ref_cnt -= 1

    scheduler._block_pool = SimpleNamespace(blocks=blocks, touch=touch, free_blocks=free)
    meta = ReqMeta(
        req_id="checkpoint",
        token_len_chunk=0,
        can_save=True,
        block_ids_by_group=[[1, 2]],
        boundary_puts=[BoundaryPut(0, 1, 16)],
    )
    scheduler.retain_blocks_for_save(meta)
    assert blocks[1].ref_cnt == 2
    assert blocks[2].ref_cnt == 1  # speculative scratch must stay exclusive
    connector = object.__new__(LayerwisePoolConnector)
    connector.scheduler = PoolPDScheduler(scheduler)
    assert connector.has_pending_push_work()
    # Simulate request finish/cancellation releasing its own allocation while
    # the save still owns one reference. Only the eighth ACK may release it.
    free([blocks[1]])
    for rank in range(8):
        worker = object.__new__(KVPoolWorker)
        worker.shared_pool = SimpleNamespace(completed_events={meta.event_id: 1})  # type: ignore[assignment]
        connector.worker = SimpleNamespace(pool=worker)  # type: ignore[assignment]
        ack = connector.build_connector_worker_meta()
        assert connector.build_connector_worker_meta() is None
        connector.update_connector_output(
            SimpleNamespace(finished_recving=None, failed_recving=None, kv_connector_worker_meta=ack)
        )
        assert blocks[1].ref_cnt == (0 if rank == 7 else 1)
    assert not connector.has_pending_push_work()
    assert not scheduler._in_flight_save_blocks.has_tracked_blocks()


def request(tokens, **overrides):
    fields = dict(
        request_id="r",
        prompt_token_ids=tokens,
        all_token_ids=tokens,
        block_hashes=[b"h2", b"h4"],
        num_computed_tokens=0,
        kv_transfer_params={"do_remote_decode": True},
        cache_salt=None,
        mm_features=[],
        lora_request=None,
        prompt_embeds=None,
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def test_loaded_groups_distinguish_pd_from_prefix_after_allocation():
    scheduler = PoolPDScheduler(MagicMock())
    connector = LayerwisePoolConnector.__new__(LayerwisePoolConnector)
    connector.scheduler = scheduler
    connector.target_groups = (0, 1, 2)
    connector.prefix_groups = (0, 2)
    req = request([1, 2, 3, 4])
    scheduler.get_num_new_matched_tokens(req, 0)
    assert connector.get_loaded_kv_cache_group_ids(req) == (0, 2)
    req.kv_transfer_params = dict(do_remote_prefill=True, pool_pd_protocol=POOL_PD_PROTOCOL, remote_num_prompt_tokens=4)
    assert scheduler.get_num_new_matched_tokens(req, 0) == (3, True)
    assert connector.get_loaded_kv_cache_group_ids(req) == (0, 1, 2)
    # Allocation clears the wire flag, but async completion still needs the
    # original loaded-group contract. A later prefix lookup must reset it.
    req.kv_transfer_params["do_remote_prefill"] = False
    assert connector.get_loaded_kv_cache_group_ids(req) == (0, 1, 2)
    scheduler.get_num_new_matched_tokens(req, 0)
    assert connector.get_loaded_kv_cache_group_ids(req) == (0, 2)


@pytest.mark.parametrize("layerwise", [False, True])
@pytest.mark.parametrize("length", [1, 3, 4])
def test_pd_tail_and_full_block_copy_and_retention(monkeypatch, layerwise, length):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock), raising=False)
    backend = MemoryBackend()
    for rank in range(2):
        common, caches = transfer(backend, 2, rank, layerwise, True)
        producer = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_rank=0))
        tail = PoolPDRequest("p", length, "prompt", [[1]], [b"h2", b"h4"])
        full = ReqMeta(
            "p", block_ids_by_group=[[1]], block_hashes=tail.block_hashes, can_save=True, save_end_token=length // 4 * 4
        )
        metadata = PoolPDMetadata(step(full), tails=[tail])
        producer.prepare(metadata)
        producer.start_load(metadata)
        if layerwise:
            for name in caches:
                producer.save_layer(name)
        producer.finish()
    retained = set(backend.objects)
    for rank in range(4):
        common, actual = transfer(backend, 4, rank, False, False)
        _, expected = transfer(MemoryBackend(), 4, rank, False, True)
        decoder = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_rank=0))
        metadata = PoolPDMetadata(step(), receives=[PoolPDRequest("d", length, "prompt", [[2]], [b"h2", b"h4"])])
        decoder.prepare(metadata)
        decoder.start_load(metadata)
        decoder.finish()
        result = decoder.take_results()
        assert result.finished_recving == {"d"} and not result.failed_recving
        for name in actual:
            for output, wanted in zip(actual[name], expected[name], strict=True):
                flat = output[4:6].permute(1, 0, 2, 3).reshape(output.shape[1], 4, -1)
                ref = wanted[2:4].permute(1, 0, 2, 3).reshape(output.shape[1], 4, -1)
                loaded = length if length > 1 else 0
                torch.testing.assert_close(flat[:, :loaded], ref[:, :loaded], rtol=0, atol=0)
                assert torch.all(flat[:, loaded:] == -99)
        # Ordinary lookup can discover complete PD objects, never the tail.
        assert common.lookup(4, [b"h2", b"h4"]) == (4 if length == 4 else 0)
    assert set(backend.objects) == retained
    assert not backend.leases


@pytest.mark.parametrize("layerwise", [False, True])
@pytest.mark.parametrize("cache_end", [4, 5, 7, 8])
@pytest.mark.parametrize("lookahead", [0, 1, 2])
def test_mtp_handoff_transfers_draft_history_without_changing_target_keys(monkeypatch, layerwise, cache_end, lookahead):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock), raising=False)
    backend = MemoryBackend()
    hashes = [b"h2", b"h4", b"h6", b"h8"][: (cache_end - lookahead) // 2]
    prompt_tokens = cache_end + 1
    suffixes = draft_key_suffixes(request(list(range(prompt_tokens))), 2, max(1, lookahead), cache_end)
    source = PoolPDRequest(
        "p",
        prompt_tokens,
        "prompt",
        [[1, 2]],
        hashes,
        cache_tokens=cache_end,
        handoff_id="test-handoff",
        draft_key_suffixes=suffixes,
        hash_lookahead=lookahead,
    )
    full = ReqMeta(
        "p",
        block_ids_by_group=[[1, 2]],
        block_hashes=hashes,
        draft_key_suffixes=suffixes,
        can_save=True,
        save_end_token=(cache_end - lookahead) // 4 * 4,
    )
    for rank in range(2):
        common, caches = transfer(backend, 2, rank, layerwise, True, mtp=True)
        baseline, _ = transfer(MemoryBackend(), 2, rank, False, True)
        assert common.layouts[0].key(0, "prefix") == baseline.layouts[0].key(0, "prefix")
        producer = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_rank=0))
        meta = PoolPDMetadata(step(full), tails=[source])
        producer.prepare(meta)
        producer.start_load(meta)
        if layerwise:
            for name in caches:
                producer.save_layer(name)
        producer.finish()
    common, actual = transfer(backend, 2, 0, False, False, mtp=True)
    _, expected = transfer(MemoryBackend(), 2, 0, False, True, mtp=True)
    receive = PoolPDRequest(
        "d",
        prompt_tokens,
        "prompt",
        [[1, 2]],
        hashes,
        cache_tokens=cache_end,
        handoff_id="test-handoff",
        draft_key_suffixes=suffixes,
        hash_lookahead=lookahead,
    )
    consumer = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_rank=0))
    consumer.start_load(PoolPDMetadata(step(), receives=[receive]))
    assert consumer.take_results().finished_recving == {"d"}
    for name in actual:
        for output, reference in zip(actual[name], expected[name], strict=True):
            flattened = output[2:6].transpose(0, 1).flatten(1, 2)
            wanted = reference[2:6].transpose(0, 1).flatten(1, 2)
            torch.testing.assert_close(flattened[:, :cache_end], wanted[:, :cache_end], rtol=0, atol=0)
            assert (flattened[:, cache_end:] == -99).all()
    # Only the first successor is consumed. The rest of its block can diverge.
    assert common.lookup(4, [b"h2", b"h4", b"different"], suffixes) == (4 if cache_end >= 4 + max(1, lookahead) else 0)
    assert common.lookup(4, hashes, [2, 99]) == 0
    assert common.lookup(4, hashes, [2]) == 0
    assert not backend.leases


@pytest.mark.parametrize("schema", ["tp4", "incompatible"])
def test_pool_handoff_uses_producer_hash_window_and_rejects_mixed_modes(schema):
    pool = SimpleNamespace(hash_block_size=2, shared_mtp_lookahead=1)
    scheduler = PoolPDScheduler(
        pool,
        need_truncate=True,
        hash_lookahead=1,
        request_hash_block_size=2,
        transfer_mtp=True,
        mtp_tokens=1,
        local_tp=2,
        store_tp=4,
        handoff_schema="tp4",
    )
    req = request(
        list(range(5)),
        kv_transfer_params=dict(
            do_remote_prefill=True,
            pool_pd_protocol=scheduler.handoff_protocol,
            remote_num_prompt_tokens=5,
            pool_pd_mtp_tokens=1,
            pool_pd_hash_lookahead=0,
            last_token_id=4,
            pool_pd_store_tp=4,
            pool_pd_schema=schema,
        ),
    )
    with pytest.raises(ValueError, match="hash lookahead"):
        scheduler.get_num_new_matched_tokens(req, 0)
    req.kv_transfer_params["pool_pd_hash_lookahead"] = 1
    assert scheduler.get_num_new_matched_tokens(req, 0) == (4, True)
    pool.update_state_after_alloc = lambda *args: None
    blocks = SimpleNamespace(get_block_ids=lambda: [[1]], get_unhashed_block_ids_all_groups=lambda: [[1]])
    scheduler.published_prompt_ends[req.request_id] = 2
    scheduler.update_state_after_alloc(req, blocks, 4)
    receive = scheduler.receives.pop(req.request_id)
    assert (receive.store_tp, receive.handoff_schema, receive.hash_lookahead) == (4, schema, 1)
    assert receive.block_hashes == [b"h2"]
    assert bool(receive.load_error) == (schema != "tp4")
    assert scheduler.published_prompt_ends == ({req.request_id: 4} if schema == "tp4" else {})

    req.kv_transfer_params["do_remote_prefill"] = True
    req.kv_transfer_params["last_token_id"] = 99
    assert scheduler.get_num_new_matched_tokens(req, 0) == (0, False)
    assert req.kv_transfer_params["_ascend_defer_mtp_tail_cache"]
    scheduler.update_state_after_alloc(req, blocks, 0)
    assert bool(scheduler.releases[req.request_id].load_error) == (schema != "tp4")
    assert req.request_id not in scheduler.pd_load_requests
    assert req.request_id not in scheduler.published_prompt_ends


def test_mtp_suffixes_cover_actual_lookahead_and_side_inputs():
    a = request([0, 1, 2, 3, 4, 5, 6])
    b = request([0, 1, 2, 3, 4, 55, 6])
    assert draft_key_suffixes(a, 4, 1) == draft_key_suffixes(b, 4, 1) == [4]
    assert draft_key_suffixes(a, 4, 2) != draft_key_suffixes(b, 4, 2)
    assert draft_key_suffixes(a, 4, 2, token_limit=5) == []
    for req in (a, b):
        req.mm_features = [SimpleNamespace(identifier="image", mm_position=SimpleNamespace(offset=4, length=1))]
    assert draft_key_suffixes(a, 4, 1) == draft_key_suffixes(b, 4, 1)
    b.mm_features[0].identifier = "another-image"
    assert draft_key_suffixes(a, 4, 1) != draft_key_suffixes(b, 4, 1)


@pytest.mark.parametrize(
    "protocol",
    [POOL_PD_PROTOCOL, "ascend_shared_mtp_v1", "ascend_shared_mtp_softpin_v1", "ascend_shared_mtp_softpin_v2"],
)
def test_mtp_handoff_rejects_incompatible_draft_keys(protocol):
    consumer = PoolPDScheduler(MagicMock(), transfer_mtp=True, mtp_tokens=3)
    req = request(
        [1, 2, 3, 4],
        kv_transfer_params=dict(
            do_remote_prefill=True,
            pool_pd_protocol=protocol,
            remote_num_prompt_tokens=4,
            pool_pd_mtp_tokens=3,
        ),
    )
    with pytest.raises(ValueError, match="compatible completed producer handoff"):
        consumer.get_num_new_matched_tokens(req, 0)
    req.kv_transfer_params["pool_pd_protocol"] = POOL_PD_MTP_PROTOCOL
    assert consumer.get_num_new_matched_tokens(req, 0) == (3, True)


def test_pd_adopts_per_group_attention_hits_and_restores_state():
    connector = LayerwisePoolConnector.__new__(LayerwisePoolConnector)
    config = SimpleNamespace(kv_role="kv_consumer", kv_connector_extra_config={})
    connector._kv_transfer_config = config
    assert connector.supports_divergent_local_hybrid_hits
    config.kv_connector_extra_config["enable_lookup"] = True
    assert not connector.supports_divergent_local_hybrid_hits
    config.kv_role = "kv_producer"
    config.kv_connector_extra_config.clear()
    assert not connector.supports_divergent_local_hybrid_hits

    scheduler = PoolPDScheduler(MagicMock(), need_truncate=True)
    req = request(
        list(range(11)),
        block_hashes=[b"h2", b"h4", b"h6", b"h8"],
        kv_transfer_params=dict(do_remote_prefill=True, pool_pd_protocol=POOL_PD_PROTOCOL, remote_num_prompt_tokens=11),
    )
    assert scheduler.get_num_new_matched_tokens(req, 8) == (2, True)
    blocks = SimpleNamespace(
        get_block_ids=lambda: ([1, 2, 3], [4, 5, 6], [0, 0, 7], [8]),
        get_unhashed_block_ids_all_groups=lambda: [[3], [5, 6], [7], [8]],
    )
    scheduler.update_state_after_alloc(req, blocks, 2)

    def layout(group, *, state=False):
        return SimpleNamespace(
            chunk_size=4,
            block_size=4,
            hash_block_size=2,
            state=state,
            objects=lambda start, block, key: [(group, start, block)],
            partial_objects=lambda start, block, key, remainder: [(group, start, block, remainder)],
        )

    common = SimpleNamespace(
        io=MagicMock(),
        prefix_layouts=lambda store_tp=None: [
            (0, layout(0), False),
            (1, layout(1), False),
            (2, layout(2, state=True), False),
        ],
        request_state_layouts=lambda: [(3, SimpleNamespace(snapshot=lambda block, digest, end: [(3, end, block)]))],
    )
    worker = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_rank=0))
    receive = scheduler.receives["r"]
    # The second attention group missed a block inside the first group's
    # local hit. Restore it, both tails and the exact recurrent/ring state.
    assert worker._plans(receive, tail_only=False, writing=False) == (
        (3, 10, 8),
        (0, 8, 3, 2),
        (1, 4, 5),
        (1, 8, 6, 2),
        (2, 0, 7),
    )


def test_pd_receive_does_not_require_recomputed_token_block(monkeypatch):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock), raising=False)
    backend = MemoryBackend()
    # A five-token prompt needs only its first four tokens remotely. The
    # scheduler allocates one block, and the PD-only one-token tail may be absent.
    for rank in range(2):
        common, _ = transfer(backend, 2, rank, False, True)
        producer = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_rank=0))
        full = ReqMeta("p", block_ids_by_group=[[1]], block_hashes=[b"h2", b"h4"], can_save=True, save_end_token=4)
        metadata = PoolPDMetadata(step(full))
        producer.prepare(metadata)
        producer.start_load(metadata)
        producer.finish()
    for rank in range(4):
        common, actual = transfer(backend, 4, rank, False, False)
        _, expected = transfer(MemoryBackend(), 4, rank, False, True)
        decoder = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_rank=0))
        metadata = PoolPDMetadata(step(), receives=[PoolPDRequest("d", 5, "no-tail", [[2]], [b"h2", b"h4"])])
        decoder.prepare(metadata)
        decoder.start_load(metadata)
        decoder.finish()
        result = decoder.take_results()
        assert result.finished_recving == {"d"} and not result.failed_recving
        for name in actual:
            for output, wanted in zip(actual[name], expected[name], strict=True):
                torch.testing.assert_close(output[4:6], wanted[2:4], rtol=0, atol=0)
    assert not backend.leases


def test_pd_miss_reports_failed_receive_and_never_holds_blocks(monkeypatch):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock), raising=False)
    backend = MemoryBackend()
    common, _ = transfer(backend, 4, 0, False, False)
    worker = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_rank=0))
    metadata = PoolPDMetadata(step(), receives=[PoolPDRequest("d", 3, "missing", [[2]], [])])
    worker.prepare(metadata)
    worker.start_load(metadata)
    worker.finish()
    result = worker.take_results()
    assert result.finished_recving == result.failed_recving == {"d"}
    connector = object.__new__(LayerwisePoolConnector)
    connector.worker = worker
    assert connector.get_block_ids_with_load_errors() == set()
    assert not backend.leases


def test_partial_pd_copy_failure_invalidates_destination_and_preserves_pool(monkeypatch):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock), raising=False)
    backend = MemoryBackend()
    common, _ = transfer(backend, 2, 0, False, True)
    producer = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_rank=0))
    source = PoolPDRequest("p", 3, "prompt", [[1]], [])
    metadata = PoolPDMetadata(step(), tails=[source])
    producer.prepare(metadata)
    producer.start_load(metadata)
    producer.finish()
    published = set(backend.readable)
    common, caches = transfer(backend, 2, 0, False, False)
    decoder = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_rank=0))
    destination = PoolPDRequest("d", 3, "prompt", [[2]], [])
    metadata = PoolPDMetadata(step(), receives=[destination])
    copy = backend.batch_copy

    def partial_failure(gvas, addresses, sizes, direction):
        assert direction == 1
        assert copy(gvas[:1], addresses[:1], sizes[:1], direction) == 0
        return -1

    monkeypatch.setattr(backend, "batch_copy", partial_failure)
    decoder.prepare(metadata)
    decoder.start_load(metadata)
    decoder.finish()
    result = decoder.take_results()
    assert result.finished_recving == result.failed_recving == {"d"}
    connector = object.__new__(LayerwisePoolConnector)
    connector.worker = decoder
    assert connector.get_block_ids_with_load_errors() == set()
    assert any(torch.any(cache != -99) for parts in caches.values() for cache in parts)
    assert backend.readable == published and not backend.leases


def test_digest_includes_prefix_salt_and_lora():
    base = request([1, 2, 3])
    reference = prompt_digest(base)
    assert prompt_digest(request([9, 2, 3])) != reference
    assert prompt_digest(request([1, 2, 3], cache_salt="tenant")) != reference
    lora = SimpleNamespace(lora_name="a", lora_path="p", lora_version=None)
    assert prompt_digest(request([1, 2, 3], lora_request=lora)) != reference
    assert prompt_digest(request([1, 2, 3], request_id="another")) == reference


def test_scheduler_cpd_contract_and_last_token_recompute():
    pool = MagicMock()
    core_blocks = [[1]]
    pool.build_connector_meta.return_value = step()
    scheduler = PoolPDScheduler(pool)
    req = request([1, 2, 3])
    scheduler.requests["r"] = req
    output = SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        num_scheduled_tokens={"r": 2},
        kv_connector_block_state=SimpleNamespace(get_block_ids=lambda rid: core_blocks),
    )
    assert not scheduler.build_connector_meta(output).tails
    req.num_computed_tokens = 2
    output.num_scheduled_tokens["r"] = 1
    assert len(scheduler.build_connector_meta(output).tails) == 1
    delay, params = scheduler.request_finished(req, [[1]])
    assert not delay
    assert params == dict(
        do_remote_prefill=True,
        do_remote_decode=False,
        pool_pd_protocol=POOL_PD_PROTOCOL,
        pool_pd_store_tp=1,
        remote_num_prompt_tokens=3,
        pool_pd_handoff_id=scheduler.handoff_ids[req.request_id],
    )
    decoder = PoolPDScheduler(MagicMock())
    req.kv_transfer_params = params
    assert decoder.get_num_new_matched_tokens(req, 0) == (2, True)
    decoder.update_state_after_alloc(
        req, SimpleNamespace(get_block_ids=lambda: ([2],), get_unhashed_block_ids_all_groups=lambda: [[2]]), 2
    )
    assert decoder.receives["r"].prompt_digest == prompt_digest(req)
    assert not req.kv_transfer_params["do_remote_prefill"]
    decoder.pool.update_state_after_alloc.assert_called_once()
    assert decoder.pool.update_state_after_alloc.call_args.args[-1] == 0


def test_scheduler_rejects_unpublished_or_different_handoff():
    scheduler = PoolPDScheduler(MagicMock())
    req = request([1, 2, 3])
    with pytest.raises(RuntimeError, match="publication"):
        scheduler.request_finished(req, [[1]])
    req.kv_transfer_params = {"do_remote_prefill": True}
    with pytest.raises(ValueError, match="compatible"):
        scheduler.get_num_new_matched_tokens(req, 0)
    req.kv_transfer_params.update(pool_pd_protocol=POOL_PD_PROTOCOL, remote_num_prompt_tokens=4)
    with pytest.raises(ValueError, match="length"):
        scheduler.get_num_new_matched_tokens(req, 0)


def test_preempted_producer_republishes_from_new_blocks_without_retruncating(monkeypatch):
    pool = MagicMock()
    pool.build_connector_meta.return_value = step()
    core_blocks = [[1]]
    scheduler = PoolPDScheduler(pool, need_truncate=True)
    req = request(
        [1, 2, 3], num_prompt_tokens=3, _all_token_ids=[1, 2, 3], update_block_hashes=MagicMock(), max_tokens=1
    )
    digest = prompt_digest(req)
    digest_fn = MagicMock(wraps=prompt_digest)
    monkeypatch.setattr(pd_scheduler, "prompt_digest", digest_fn)
    scheduler.on_new_request(req)
    scheduler.get_num_new_matched_tokens(req, 0)
    output = SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        num_scheduled_tokens={"r": 2},
        kv_connector_block_state=SimpleNamespace(get_block_ids=lambda rid: core_blocks),
    )
    first = scheduler.build_connector_meta(output).tails[0]
    assert first.block_ids == [[1]]
    output.preempted_req_ids = {"r"}
    output.num_scheduled_tokens = {}
    assert not scheduler.build_connector_meta(output).tails
    with pytest.raises(RuntimeError, match="publication"):
        scheduler.request_finished(req, [[1]])
    scheduler.on_new_request(req)
    assert req.prompt_token_ids == [1, 2]
    assert req.update_block_hashes.call_count == 1
    core_blocks = [[5]]
    output.preempted_req_ids = set()
    output.num_scheduled_tokens = {"r": 2}
    retry = scheduler.build_connector_meta(output).tails[0]
    assert retry.block_ids == [[5]]
    assert retry.prompt_digest == first.prompt_digest == digest
    assert retry.cache_tokens == first.cache_tokens == 2
    digest_fn.assert_called_once_with(req)


def test_finished_decode_clears_pending_receive_and_request_identity():
    pool = MagicMock()
    pool.build_connector_meta.return_value = step()
    scheduler = PoolPDScheduler(pool, need_truncate=True)
    req = request(
        [1, 2, 3],
        kv_transfer_params=dict(do_remote_prefill=True, pool_pd_protocol=POOL_PD_PROTOCOL, remote_num_prompt_tokens=3),
    )
    assert scheduler.get_num_new_matched_tokens(req, 0) == (2, True)
    scheduler.update_state_after_alloc(
        req, SimpleNamespace(get_block_ids=lambda: ([4],), get_unhashed_block_ids_all_groups=lambda: [[4]]), 2
    )
    assert "r" in scheduler.receives
    output = SimpleNamespace(finished_req_ids={"r"}, preempted_req_ids=set(), num_scheduled_tokens={})
    metadata = scheduler.build_connector_meta(output)
    assert not metadata.receives
    assert not scheduler.requests and not scheduler.receives and not scheduler.matches
    assert not scheduler.pd_load_requests and not scheduler.original_prompts and not scheduler.tail_scheduled
    assert not scheduler.published_prompt_ends


@pytest.mark.parametrize("external_tokens", [0, 31])
def test_decode_writeback_inherits_only_validated_producer_prompt(external_tokens):
    pool = MagicMock()
    pool.build_connector_meta.return_value = step()
    scheduler = PoolPDScheduler(pool, need_truncate=True)
    req = request(
        list(range(32)),
        kv_transfer_params=dict(do_remote_prefill=True, pool_pd_protocol=POOL_PD_PROTOCOL, remote_num_prompt_tokens=32),
    )
    assert scheduler.get_num_new_matched_tokens(req, 31 - external_tokens) == (external_tokens, bool(external_tokens))
    blocks = SimpleNamespace(get_block_ids=lambda: ([4, 5],), get_unhashed_block_ids_all_groups=lambda: [[4, 5]])
    scheduler.update_state_after_alloc(req, blocks, external_tokens)

    output = SimpleNamespace(finished_req_ids=set(), preempted_req_ids=set(), num_scheduled_tokens={})
    scheduler.build_connector_meta(output)
    assert pool.build_connector_meta.call_args.kwargs["writeback_starts"] == {"r": 31}

    scheduler.update_connector_output(SimpleNamespace(failed_recving={"r"}))
    scheduler.build_connector_meta(output)
    assert pool.build_connector_meta.call_args.kwargs["writeback_starts"] == {}


@pytest.mark.parametrize("length", [65535, 65536, 131072])
@pytest.mark.parametrize("edge", [4294967295, -1, 4294967296])
def test_long_prompt_digest_matches_canonical_cbor(length, edge):
    from vllm.utils.hashing import sha256_cbor
    from vllm.v1.core.kv_cache_utils import generate_block_hash_extra_keys

    values = [0, 23, 24, 255, 256, 65535, 65536, 153599, edge]
    tokens = (values * (1 + length // len(values)))[:length]
    req = request(tokens, cache_salt="same-as-prefix-identity")
    extras, _ = generate_block_hash_extra_keys(req, 0, len(tokens), 0)
    assert prompt_digest(req) == sha256_cbor((POOL_PD_PROTOCOL, tuple(tokens), extras)).hex()


@pytest.mark.parametrize("length", [1, 4, 5, 8, 9])
def test_stateful_prefill_reuses_complete_chain_hashes(length, monkeypatch):
    from hashlib import sha256

    from vllm.v1.core import kv_cache_utils

    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", b"test-empty-prefix", raising=False)

    def hash_items(items):
        return sha256(repr(items).encode()).digest()

    size = 4
    hasher = kv_cache_utils.get_request_block_hasher(size, hash_items)
    tokens = list(range(length))
    all_tokens = tokens.copy()
    req = request(
        tokens.copy(),
        num_prompt_tokens=length,
        _all_token_ids=all_tokens,
        all_token_ids=all_tokens,
        num_tokens=length,
        block_hashes=[],
        update_block_hashes=MagicMock(),
        _prompt_embeds_per_block_hashes={},
        max_tokens=32,
    )
    req.block_hashes.extend(hasher(req))
    scheduler = PoolPDScheduler(MagicMock(), need_truncate=True, request_hash_block_size=size)
    # The real Request derives num_tokens from the mutable token list.
    req.num_tokens = max(1, length - 1)
    scheduler.on_new_request(req)
    scheduler.on_new_request(req)
    req.update_block_hashes.assert_not_called()
    full_recompute = request(
        req.prompt_token_ids,
        _all_token_ids=req.prompt_token_ids,
        num_tokens=req.num_tokens,
        block_hashes=[],
    )
    assert req.block_hashes == hasher(full_recompute)


@pytest.mark.parametrize("length", [1, 4, 5, 8, 9])
def test_stateful_prefill_preserves_original_identity_and_is_idempotent(length):
    tokens = list(range(length))
    producer = PoolPDScheduler(MagicMock(), need_truncate=True)
    req = request(
        tokens.copy(),
        num_prompt_tokens=length,
        _all_token_ids=tokens.copy(),
        update_block_hashes=MagicMock(),
        _prompt_embeds_per_block_hashes={},
        max_tokens=32,
    )
    digest = prompt_digest(req)
    producer.on_new_request(req)
    producer.on_new_request(req)
    computed = max(1, length - 1)
    assert len(req.prompt_token_ids) == req.num_prompt_tokens == len(req._all_token_ids) == computed
    assert req.update_block_hashes.call_count == int(length > 1)
    record = producer._request(req, [[1]])
    assert (record.prompt_tokens, record.prompt_digest, record.cache_tokens) == (length, digest, computed)
    producer.tail_scheduled.add(req.request_id)
    _, params = producer.request_finished(req, [[1]])
    assert params["remote_num_prompt_tokens"] == length
    decoder = PoolPDScheduler(MagicMock(), need_truncate=True)
    incoming = request(tokens.copy(), kv_transfer_params=params)
    assert decoder.get_num_new_matched_tokens(incoming, 0) == (length - 1, length > 1)
    restored = decoder._request(incoming, [[2]])
    assert restored.prompt_digest == record.prompt_digest
    assert restored.cache_tokens == record.cache_tokens


def test_stateful_attention_transfer_ends_before_recomputed_token():
    common, _ = transfer(MemoryBackend(), 2, 0, False, False)
    worker = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_rank=0))
    handoff = PoolPDRequest("d", 5, "original", [[2]], [b"h2", b"h4"], cache_tokens=4)
    assert worker._plans(handoff, tail_only=True, writing=True) == ()
    plans = worker._plans(handoff, tail_only=False, writing=False)
    assert plans
    assert all("partial_" not in plan.key for plan in plans)


@pytest.mark.parametrize("layerwise", [False, True])
def test_pd_circular_state_copies_payload_without_padding(monkeypatch, layerwise):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock), raising=False)
    backend = MemoryBackend()
    tensors = []
    keys = []
    for writing in (True, False):
        common, _ = transfer(backend, 2, 0, layerwise, writing)
        owner = "model.layers.0.indexer.tail_cache"
        spec = AscendIndexerKPoolTailSpec(
            block_size=4,
            num_kv_heads=1,
            head_size=3,
            dtype=torch.float32,
            sliding_window=4,
            compress_ratio=4,
            ring_capacity=4,
        )
        backing = torch.full((3, 40), -9.0)
        cache = backing.as_strided((3, 4, 6), (40, 6, 1))
        if writing:
            cache[1] = torch.arange(24).reshape(4, 6)
        layout = RequestStateLayout(KeyMetadata("model", 0, 0, 0, 2), {owner: spec}, {owner: (cache,)}, 3, "weights", 0)
        assert "@group:2@" in layout.snapshot_key(None, "prompt", 6)
        other_group = RequestStateLayout(
            KeyMetadata("model", 0, 0, 0, 3), {owner: spec}, {owner: (cache,)}, 3, "weights", 0
        )
        assert layout.snapshot_key(None, "prompt", 6) != other_group.snapshot_key(None, "prompt", 6)
        common.layouts = {}
        common.request_states = {2: layout}
        worker = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_rank=0))
        req = PoolPDRequest("r", 7, "prompt", [[], [], [1 if writing else 2]], [], cache_tokens=6)
        keys.append(worker._plans(req, tail_only=writing, writing=writing)[0].key)
        worker.handoff_store_tp = worker.pool.tp_size = 2
        allocated = req.block_ids
        req.block_ids = [[], [], []]  # Key-only pin/unpin also handles a local hit without destination pages.
        assert worker._plans(req, tail_only=False, writing=writing, keys_only=True) == (keys[-1],) * (
            2 if writing else 1
        )
        req.block_ids = allocated
        meta = PoolPDMetadata(step(), tails=[req] if writing else [], receives=[] if writing else [req])
        worker.prepare(meta)
        worker.start_load(meta)
        if writing and layerwise:
            worker.save_layer(owner)
        worker.finish()
        assert not worker.take_results().failed_recving
        assert common.lookup(8, [b"a", b"b"]) == 0
        assert torch.all(backing[:, 24:] == -9)
        tensors.append(cache)
    assert keys[0] == keys[1]
    torch.testing.assert_close(tensors[0][1], tensors[1][2], rtol=0, atol=0)


def test_pd_layerwise_restores_checkpoint_before_runner_state_copy():
    connector = object.__new__(LayerwisePoolConnector)
    connector.requires_mamba_state_copy_after_layer_load = True
    connector._mamba_state = None
    calls = []
    connector.worker = SimpleNamespace(  # type: ignore[assignment]
        transfer=SimpleNamespace(layerwise=True, load_layer=lambda name: calls.append(("load", name)))
    )
    state = SimpleNamespace(do_mamba_copy_for_layer=lambda name: calls.append(("copy", name)))
    assert connector.prepare_mamba_state_copy(state)
    connector.wait_for_layer_load("kda")
    assert calls == [("load", "kda"), ("copy", "kda")]
    connector.finish_mamba_state_copy()
    connector.wait_for_layer_load("other")
    assert calls[-1] == ("load", "other")
    with pytest.raises(TypeError, match="MRV2"):
        connector.prepare_mamba_state_copy(object())
    connector.requires_mamba_state_copy_after_layer_load = False
    assert not connector.prepare_mamba_state_copy(state)


@pytest.mark.parametrize("producer_tokens,decoder_tokens", [(0, 0), (1, 1), (3, 3), (0, 1), (1, 0), (1, 3)])
def test_pd_checks_mtp_cache_contract_before_allocating(producer_tokens, decoder_tokens):
    producer = PoolPDScheduler(MagicMock(), need_truncate=True, mtp_tokens=producer_tokens)
    req = request([1, 2, 3])
    producer.tail_scheduled.add(req.request_id)
    _, params = producer.request_finished(req, [[1]])
    decoder = PoolPDScheduler(MagicMock(), need_truncate=True, mtp_tokens=decoder_tokens)
    req.kv_transfer_params = params
    if producer_tokens == decoder_tokens:
        assert decoder.get_num_new_matched_tokens(req, 0) == (2, True)
    else:
        with pytest.raises(ValueError, match="matching P/D"):
            decoder.get_num_new_matched_tokens(req, 0)
        assert not decoder.matches and not decoder.receives


@pytest.mark.parametrize("length", [3, 4, 5])
def test_protected_handoff_pins_full_blocks_and_tail_for_native_ttl(monkeypatch, length):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock), raising=False)
    backend = MemoryBackend()
    common, _ = transfer(backend, 2, 0, False, True)
    worker = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_rank=0))
    worker.handoff_store_tp = 4
    req = PoolPDRequest(
        "p", length, "prompt", [[1, 2]], [b"h2", b"h4"], handoff_ttl_s=60, handoff_id="83878c91171338902e0fe0fb97a8c47a"
    )
    full = ReqMeta(
        "p", block_ids_by_group=[[1, 2]], block_hashes=req.block_hashes, can_save=True, save_end_token=(length // 4) * 4
    )
    meta = PoolPDMetadata(step(full), tails=[req])
    worker.prepare(meta)
    worker.start_load(meta)
    monkeypatch.setattr(backend, "batch_get_key_info", lambda *a, **k: pytest.fail("handoff queried copy addresses"))
    worker.finish()
    keys = {p.key for p in worker._plans(req, tail_only=False, writing=True)}
    assert keys == set(worker._plans(req, tail_only=False, writing=True, keys_only=True))
    assert keys and keys <= backend.soft_pins.keys()
    # The producer has no reaper. Native finite TTL reclaims an abandoned handoff.
    monkeypatch.setattr(time, "monotonic", lambda: 10**12)
    assert not backend.soft_pins and not backend.leases


def test_consumer_accepts_readable_handoff(monkeypatch):
    scheduler = PoolPDScheduler(MagicMock(), handoff_ttl_s=60)
    req = request([1, 2, 3])
    req.kv_transfer_params = dict(do_remote_prefill=True, pool_pd_protocol=POOL_PD_PROTOCOL, remote_num_prompt_tokens=3)
    assert scheduler.get_num_new_matched_tokens(req, 0) == (2, True)
    backend = MemoryBackend()
    producer, _ = transfer(backend, 2, 0, False, True)
    consumer, _ = transfer(backend, 2, 0, False, False)
    tail = PoolPDRequest("p", 3, "same", [[1]], [])
    sender = PoolPDWorker(SimpleNamespace(shared_pool=producer))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock), raising=False)
    sender.prepare(PoolPDMetadata(step(), tails=[tail]))
    sender.finish()
    worker = PoolPDWorker(SimpleNamespace(shared_pool=consumer))
    worker.start_load(PoolPDMetadata(step(), receives=[PoolPDRequest("d", 3, "same", [[2]], [])]))
    result = worker.take_results()
    assert result.finished_recving == {"d"} and not result.failed_recving


@pytest.mark.parametrize("full", [False, True])
def test_pd_allocation_failure_propagates_and_cleans_up(monkeypatch, full):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock), raising=False)
    backend = MemoryBackend()
    common, _ = transfer(backend, 2, 0, False, True)
    worker = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_rank=0))
    worker.handoff_store_tp = 4
    length = 4 if full else 3
    bad = PoolPDRequest(
        "bad", length, "bad", [[1]], [b"b2", b"b4"], handoff_ttl_s=60, handoff_id="bae60998ffe4923b131e3d6e4c19993e"
    )
    good = PoolPDRequest(
        "good", length, "good", [[2]], [b"g2", b"g4"], handoff_ttl_s=60, handoff_id="755f85c2723bb39381c7379a604160d8"
    )
    tail_keys = {plan.key for plan in worker._plans(good, tail_only=True, writing=True)}
    bad_keys = set(worker._plans(bad, tail_only=False, writing=True, keys_only=True))
    alloc = backend.batch_alloc

    def reject_bad(keys, sizes, ttl):
        assert ttl > 0
        return [0] * len(keys) if bad_keys.intersection(keys) else alloc(keys, sizes, ttl)

    monkeypatch.setattr(backend, "batch_alloc", reject_bad)
    saves = (
        [
            ReqMeta(
                r.request_id,
                block_ids_by_group=r.block_ids,
                block_hashes=r.block_hashes,
                can_save=True,
                save_end_token=4,
                event_id=i,
            )
            for i, r in enumerate((bad, good), 1)
        ]
        if full
        else []
    )
    metadata = PoolPDMetadata(step(*saves), tails=[good, bad])
    if full:
        worker.prepare(metadata)
        with pytest.raises(RuntimeError, match="MemCache handoff soft pin failed"):
            worker.finish()
    else:
        with pytest.raises(MemCacheAllocationError):
            worker.prepare(metadata)
    assert not bad_keys.intersection(backend.readable)
    if full:
        assert not backend.leases
    else:
        # An unpublished allocation keeps its write lease until the backend TTL.
        assert tail_keys and backend.leases == tail_keys
        assert tail_keys.isdisjoint(backend.readable)
    assert not common.io._references
    assert not worker.tails
    assert not worker.handoff_requests


@pytest.mark.parametrize("sdk_exception", [False, True])
def test_handoff_pin_failure_propagates_and_cleans_up(monkeypatch, sdk_exception):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock), raising=False)
    backend = MemoryBackend()
    common, _ = transfer(backend, 2, 0, False, True)
    worker = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_rank=0))
    worker.handoff_store_tp = 4
    missing = PoolPDRequest(
        "missing", 3, "missing", [[1]], [], handoff_ttl_s=60, handoff_id="ea21841da70e6405af19fabc4ff8bdd9"
    )
    healthy = PoolPDRequest(
        "healthy", 3, "healthy", [[2]], [], handoff_ttl_s=60, handoff_id="741839f346d6e8126ae38ee76a96fd12"
    )
    metadata = PoolPDMetadata(step(), tails=[missing, healthy])
    worker.prepare(metadata)
    missing_keys = {plan.key for plan in worker._plans(missing, tail_only=False, writing=True)}
    add_pin = backend.soft_pin_add

    def evict_before_protection(keys, ttl):
        if sdk_exception:
            raise RuntimeError("injected pin SDK error")
        # Both requests publish. One object is evicted before the hold.
        backend.readable.difference_update(missing_keys)
        return [-3102 if result else 0 for result in add_pin(keys, ttl)]

    monkeypatch.setattr(backend, "soft_pin_add", evict_before_protection)
    error = "injected pin SDK error" if sdk_exception else "MemCache handoff soft pin failed"
    with pytest.raises(RuntimeError, match=error):
        worker.finish()
    assert not backend.soft_pins
    assert not backend.leases
    assert not worker.tails
    assert not worker.handoff_requests


def test_shared_read_leases_roll_back_only_confirmed_acquisitions():
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_io import MemcacheStoreLayoutIO

    backend = MagicMock()
    io = MemcacheStoreLayoutIO(backend)
    backend.batch_remove_lease.return_value = 0
    backend.batch_add_lease.return_value = [0, -3102]
    with pytest.raises(RuntimeError, match="incomplete"):
        io.hold_keys(("acquired", "missing", "unknown"), 60000)
    backend.batch_remove_lease.assert_called_once_with(["acquired"])
    backend.batch_add_lease.reset_mock()
    backend.batch_add_lease.return_value = [0, -3101, -3102]
    with pytest.raises(RuntimeError, match="-3102"):
        io.hold_keys(("acquired", "k@partial_45_x", "missing"), 60000)
    backend.batch_add_lease.assert_called_once_with(["acquired", "k@partial_45_x", "missing"], 60000)
    backend.batch_remove_lease.assert_called_with(["acquired"])


def test_cleanup_exception_cannot_turn_a_completed_copy_into_request_failure():
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_io import MemcacheStoreLayoutIO

    backend = MagicMock()
    backend.batch_remove_lease.side_effect = RuntimeError("client is closing")
    MemcacheStoreLayoutIO(backend).release_keys(("drained",))
    backend.batch_remove_lease.assert_called_once_with(["drained"])


@pytest.mark.parametrize("fail_pin", [False, True])
def test_deferred_draft_publication_propagates_pin_failure(monkeypatch, fail_pin):
    from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector

    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock), raising=False)
    backend = MemoryBackend()
    common, _ = transfer(backend, 2, 0, False, True)
    worker = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_rank=0, build_connector_worker_meta=lambda: None))
    worker.handoff_store_tp = 4
    metadata = PoolPDMetadata(step(), tails=[PoolPDRequest("r", 3, "ok", [[1]], [], handoff_ttl_s=60)])
    worker.prepare(metadata)
    connector = object.__new__(LayerwisePoolConnector)
    connector._kv_transfer_config = SimpleNamespace(is_kv_producer=True, is_kv_consumer=False)
    connector.worker = worker
    connector._connector_metadata = metadata
    # The connector is built without __init__, so the transfer config that the
    # vLLM base class sets is missing. The runtime reads it when it asks the
    # connector whether the hand-off needs reliable delivery, so provide it
    # here: this connector is the producer side of the hand-off.
    connector._kv_transfer_config = SimpleNamespace(
        kv_role="kv_producer",
        kv_connector_extra_config={},
        is_kv_producer=True,
        is_kv_consumer=False,
    )
    monkeypatch.setattr("vllm.v1.worker.gpu.kv_connector.get_kv_transfer_group", lambda: connector)
    monkeypatch.setattr(connector, "register_kv_caches", MagicMock())
    monkeypatch.setattr(connector, "_kv_transfer_config", SimpleNamespace(is_kv_producer=True), raising=False)
    runner_config = MagicMock()
    runner_config.kv_transfer_config = None
    runtime = ActiveKVConnector(runner_config, MagicMock(), {}, MagicMock())
    if fail_pin:
        monkeypatch.setattr(backend, "soft_pin_add", lambda keys, ttl: [-3102] * len(keys))

    runtime.post_forward(set(), defer_finalize=True)
    assert not backend.soft_pins
    if fail_pin:
        with pytest.raises(RuntimeError, match="MemCache handoff soft pin failed"):
            runtime.finalize_step()
    else:
        runtime.finalize_step()
        assert backend.soft_pins
    assert not backend.leases
    assert not worker.tails
    assert not worker.handoff_requests


@pytest.mark.parametrize(
    "advertised,local_tp,expected_error",
    [
        (8, 4, False),
        (4, 4, False),
        (None, 4, False),
        (None, 8, False),
        (2, 4, True),
        (6, 4, True),
        (0, 4, True),
        (-4, 4, True),
        (True, 4, True),
        ("8", 4, True),
    ],
)
def test_pool_pd_store_topology_validated_before_copy(advertised, local_tp, expected_error):
    scheduler = PoolPDScheduler(MagicMock(), local_tp=local_tp, store_tp=8)
    req = request([1, 2, 3])
    req.kv_transfer_params = dict(do_remote_prefill=True, pool_pd_protocol=POOL_PD_PROTOCOL, remote_num_prompt_tokens=3)
    if advertised is not None:
        req.kv_transfer_params["pool_pd_store_tp"] = advertised
    assert scheduler.get_num_new_matched_tokens(req, 0) == (2, True)
    scheduler.update_state_after_alloc(
        req, SimpleNamespace(get_block_ids=lambda: [[1]], get_unhashed_block_ids_all_groups=lambda: [[1]]), 2
    )
    receive = scheduler.receives["r"]
    assert receive.store_tp == (local_tp if advertised is None else advertised)
    assert bool(receive.load_error) == expected_error
    if expected_error:
        common = MagicMock()
        worker = PoolPDWorker(SimpleNamespace(shared_pool=common))
        worker.start_load(PoolPDMetadata(step(), receives=[receive]))
        common.io.begin.assert_not_called()
        assert worker.take_results().failed_recving == {"r"}


def test_pd_incompatible_group_schema_reaches_request_load_failure():
    scheduler = PoolPDScheduler(MagicMock(), local_tp=4, store_tp=8, handoff_schema="local")
    req = request([1, 2, 3])
    req.kv_transfer_params = dict(
        do_remote_prefill=True,
        pool_pd_protocol=POOL_PD_PROTOCOL,
        remote_num_prompt_tokens=3,
        pool_pd_store_tp=8,
        pool_pd_schema="other",
    )
    assert scheduler.get_num_new_matched_tokens(req, 0) == (2, True)
    blocks = SimpleNamespace(get_block_ids=lambda: [[2]], get_unhashed_block_ids_all_groups=lambda: [[2]])
    scheduler.update_state_after_alloc(req, blocks, 2)
    assert "cache schema" in scheduler.receives["r"].load_error


@pytest.mark.parametrize("length", [3, 4, 5])
@pytest.mark.parametrize("mtp", [False, True])
def test_pd_mixed_producer_topologies_restore_and_release_per_request(monkeypatch, length, mtp):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock), raising=False)
    backend = MemoryBackend()
    schemas = {}
    for tp in (4, 2):
        for rank in range(tp):
            common, _ = transfer(backend, tp, rank, False, True, mtp=mtp, store_tp=tp)
            schemas[tp] = common.describe_groups()["handoff_schema"]
            producer = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_size=tp))
            tail = PoolPDRequest(
                f"p{tp}",
                length,
                "prompt",
                [[1, 2]],
                [b"h2", b"h4"],
                store_tp=tp,
                handoff_ttl_s=60,
                handoff_id=f"handoff-{tp}",
            )
            full = ReqMeta(
                tail.request_id,
                block_ids_by_group=tail.block_ids,
                block_hashes=tail.block_hashes,
                can_save=True,
                save_end_token=length // 4 * 4,
            )
            producer.prepare(PoolPDMetadata(step(full), tails=[tail]))
            producer.finish()
            common.close()

    for rank in range(2):
        # D starts with its own TP, without knowing either producer's topology.
        common, actual = transfer(backend, 2, rank, False, False, mtp=mtp, store_tp=2)
        reference, expected = transfer(MemoryBackend(), 2, rank, False, True, mtp=mtp, store_tp=2)
        decoder = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_size=2))
        default_schema = common.describe_groups()["handoff_schema"]
        receives = [
            PoolPDRequest(
                f"d{tp}",
                length,
                "prompt",
                [[block]],
                [b"h2", b"h4"],
                store_tp=tp,
                handoff_schema=schemas[tp],
                handoff_id=f"handoff-{tp}",
            )
            for tp, block in ((4, 1), (2, 2))
        ]
        decoder.start_load(PoolPDMetadata(step(), receives=receives))
        result = decoder.take_results()
        assert result.finished_recving == {"d4", "d2"} and not result.failed_recving
        for name, tensors in actual.items():
            for output, wanted in zip(tensors, expected[name], strict=True):
                for block in (1, 2):
                    for token in range(min(length, 4)):
                        page, offset = divmod(token, 2)
                        torch.testing.assert_close(
                            output[block * 2 + page, :, offset],
                            wanted[2 + page, :, offset],
                            rtol=0,
                            atol=0,
                        )
        # Continuations use their producer's keys, without replacing D's
        # ordinary pool lookup layout or another request's address plans.
        for receive in receives:
            writeback = ReqMeta(
                receive.request_id,
                block_ids_by_group=receive.block_ids,
                block_hashes=receive.block_hashes,
                can_save=True,
                save_end_token=4,
                store_tp=receive.store_tp,
            )
            plans = common._plans(writeback, writing=True)
            layout = next(common.prefix_layouts(receive.store_tp))[1]
            assert {plan.key for plan in plans} == set(layout.object_keys(block_hash_to_str(b"h4")))
        assert common.describe_groups()["handoff_schema"] == default_schema
        common.close()
        reference.close()
    assert not backend.soft_pins and not backend.leases


@pytest.mark.parametrize("local_hit", [False, True])
def test_pd_dynamic_topology_schema_failure_does_not_copy_or_release(monkeypatch, local_hit):
    backend = MemoryBackend()
    common, _ = transfer(backend, 2, 0, False, False, store_tp=2)
    worker = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_size=2))
    receive = PoolPDRequest(
        "bad",
        3,
        "prompt",
        [[2]],
        [],
        store_tp=4,
        handoff_schema="wrong",
        handoff_id="handoff",
    )
    get = MagicMock()
    unpin = MagicMock()
    monkeypatch.setattr(backend, "get", get)
    monkeypatch.setattr(backend, "soft_pin_dec", unpin)
    metadata = PoolPDMetadata(step(), releases=[receive]) if local_hit else PoolPDMetadata(step(), receives=[receive])
    worker.start_load(metadata)
    get.assert_not_called()
    unpin.assert_not_called()
    if not local_hit:
        assert worker.take_results().failed_recving == {"bad"}
    common.close()


def test_pd_scheduler_preserves_producer_topology_in_writeback_and_local_hit_release(monkeypatch):
    monkeypatch.setattr(pd_scheduler, "get_shared_groups", lambda *a, **kw: {"handoff_schema": "tp4"})
    pool = MagicMock()
    scheduler = PoolPDScheduler(pool, local_tp=2, handoff_schema="tp2")
    output = SimpleNamespace(finished_req_ids=set(), preempted_req_ids=set(), num_scheduled_tokens={})
    reqs = []
    for tp in (4, 2):
        req = request([1, 2, 3], request_id=f"r{tp}")
        req.kv_transfer_params = dict(
            do_remote_prefill=True,
            pool_pd_protocol=POOL_PD_PROTOCOL,
            remote_num_prompt_tokens=3,
            pool_pd_store_tp=tp,
            pool_pd_schema=f"tp{tp}",
            pool_pd_handoff_id=f"h{tp}",
        )
        assert scheduler.get_num_new_matched_tokens(req, 2) == (0, False)
        scheduler.update_state_after_alloc(req, SimpleNamespace(get_block_ids=lambda: [[1]]), 0)
        reqs.append(ReqMeta(req.request_id))
    pool.build_connector_meta.return_value = step(*reqs)
    metadata = scheduler.build_connector_meta(output)
    assert [r.store_tp for r in metadata.releases] == [4, 2]
    assert [r.handoff_schema for r in metadata.releases] == ["tp4", "tp2"]
    assert not any(r.load_error for r in metadata.releases)
    assert [r.store_tp for r in metadata.pool.requests] == [4, 2]
    scheduler.update_connector_output(SimpleNamespace(failed_recving={"r4"}))
    pool.build_connector_meta.return_value = step(reqs[0])
    assert scheduler.build_connector_meta(output).pool.requests[0].store_tp is None


def test_local_hit_retries_failed_schema_lookup_and_caches_only_worker_schema(monkeypatch):
    lookup = MagicMock(side_effect=[RuntimeError("unavailable"), {"handoff_schema": "tp4"}])
    monkeypatch.setattr(pd_scheduler, "get_shared_groups", lookup)
    scheduler = PoolPDScheduler(MagicMock(), local_tp=2, handoff_schema="tp2")
    for rid, schema in (("unavailable", "tp4"), ("valid", "tp4"), ("invalid", "wrong")):
        req = request(
            [1, 2, 3],
            request_id=rid,
            kv_transfer_params=dict(
                do_remote_prefill=True,
                pool_pd_protocol=POOL_PD_PROTOCOL,
                remote_num_prompt_tokens=3,
                pool_pd_store_tp=4,
                pool_pd_schema=schema,
            ),
        )
        assert scheduler.get_num_new_matched_tokens(req, 2) == (0, False)
        scheduler.update_state_after_alloc(req, SimpleNamespace(get_block_ids=lambda: [[1]]), 0)
    assert lookup.call_count == 2
    assert scheduler.published_prompt_ends == {"valid": 3}
    assert scheduler.releases["unavailable"].load_error
    assert scheduler.releases["invalid"].load_error


@pytest.mark.parametrize("compatible", [False, True])
def test_full_local_hit_validates_dynamic_schema_before_decode_writeback(tmp_path, monkeypatch, compatible):
    monkeypatch.setattr(lookup_key, "get_zmq_rpc_path_lookup", lambda _: f"ipc://{tmp_path}/groups")
    backend = MemoryBackend()
    common, _ = transfer(backend, 2, 0, False, False, store_tp=2)
    worker = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_size=2))
    server = lookup_key.LookupKeyServer(worker.pool, None)
    pool = MagicMock(kv_cache_config=common.worker.kv_cache_config)
    scheduler = PoolPDScheduler(pool, local_tp=2, handoff_schema=common.describe_groups()["handoff_schema"])
    params = dict(
        do_remote_prefill=True,
        pool_pd_protocol=POOL_PD_PROTOCOL,
        remote_num_prompt_tokens=5,
        pool_pd_store_tp=4,
        pool_pd_schema=common.describe_groups(4)["handoff_schema"] if compatible else "wrong",
        pool_pd_handoff_id="h",
    )
    req = request(list(range(5)), kv_transfer_params=params)
    output = SimpleNamespace(finished_req_ids=set(), preempted_req_ids=set(), num_scheduled_tokens={})
    unpin = MagicMock(return_value=[0] * 4)
    monkeypatch.setattr(backend, "soft_pin_dec", unpin)
    try:
        assert scheduler.get_num_new_matched_tokens(req, 4) == (0, False)
        scheduler.update_state_after_alloc(req, SimpleNamespace(get_block_ids=lambda: [[1, 2]]), 0)
        pool.build_connector_meta.return_value = step()
        worker.start_load(scheduler.build_connector_meta(output))
        scheduler.update_connector_output(worker.take_results())
        assert unpin.called is compatible

        # The first decode save completes a second page. Only a validated P
        # can supply the first page and select the continuation's Store keys.
        save = ReqMeta(
            "r", block_ids_by_group=[[1, 2]], block_hashes=[b"h2", b"h4", b"h6", b"h8"], can_save=True, save_end_token=8
        )
        pool.build_connector_meta.return_value = step(save)
        meta = scheduler.build_connector_meta(output).pool.requests[0]
        assert pool.build_connector_meta.call_args.kwargs["writeback_starts"] == ({"r": 5} if compatible else {})
        layout = next(common.prefix_layouts(4 if compatible else 2))[1]
        hashes = [b"h8"] if compatible else [b"h4", b"h8"]
        assert {plan.key for plan in common._plans(meta, writing=True)} == {
            key for block_hash in hashes for key in layout.object_keys(block_hash_to_str(block_hash))
        }
    finally:
        server.close()
        common.close()


def test_preempted_pd_request_reads_lookup_layout_and_writes_producer_layout():
    backend = MemoryBackend()
    common, _ = transfer(backend, 2, 0, False, False, store_tp=2, kv_role="kv_consumer")
    pool = MagicMock()
    scheduler = PoolPDScheduler(pool, local_tp=2, handoff_schema=common.describe_groups()["handoff_schema"])
    req = request(
        list(range(5)),
        kv_transfer_params=dict(
            do_remote_prefill=True,
            pool_pd_protocol=POOL_PD_PROTOCOL,
            remote_num_prompt_tokens=5,
            pool_pd_store_tp=4,
            pool_pd_schema=common.describe_groups(4)["handoff_schema"],
        ),
    )
    output = SimpleNamespace(finished_req_ids=set(), preempted_req_ids=set(), num_scheduled_tokens={})
    blocks = SimpleNamespace(get_block_ids=lambda: [[1, 2]], get_unhashed_block_ids_all_groups=lambda: [[1]])
    try:
        assert scheduler.get_num_new_matched_tokens(req, 0) == (4, True)
        scheduler.update_state_after_alloc(req, blocks, 4)
        pool.build_connector_meta.return_value = step()
        scheduler.build_connector_meta(output)
        scheduler.update_connector_output(SimpleNamespace(failed_recving=set(), finished_recving={"r"}))
        output.preempted_req_ids = {"r"}
        scheduler.build_connector_meta(output)
        output.preempted_req_ids = set()

        # Only D's regular lookup keys are still readable after preemption.
        local = common.layouts[0]
        digest = block_hash_to_str(b"h4")
        backend.readable.update(local.key(shard, digest) for shard in range(local.store_tp))
        pool.get_num_new_matched_tokens.side_effect = lambda req, n: (common.lookup(4, req.block_hashes), False)
        assert scheduler.get_num_new_matched_tokens(req, 0) == (4, False)
        scheduler.update_state_after_alloc(req, blocks, 4)
        load = ReqMeta("r", block_ids_by_group=[[1, 2]], block_hashes=req.block_hashes, load_spec=LoadSpec(0, 4, True))
        pool.build_connector_meta.return_value = step(load)
        meta = scheduler.build_connector_meta(output).pool.requests[0]
        assert {plan.key for plan in common._plans(meta, writing=False)} == set(local.object_keys(digest))

        save = ReqMeta(
            "r", block_ids_by_group=[[1, 2]], block_hashes=[b"h2", b"h4", b"h6", b"h8"], can_save=True, save_end_token=8
        )
        pool.build_connector_meta.return_value = step(save)
        meta = scheduler.build_connector_meta(output).pool.requests[0]
        producer = next(common.prefix_layouts(4))[1]
        assert {plan.key for plan in common._plans(meta, writing=True)} == set(
            producer.object_keys(block_hash_to_str(b"h8"))
        )
    finally:
        common.close()


@pytest.mark.parametrize("cache_end", [3, 4])
def test_private_draft_belongs_to_one_handoff(monkeypatch, cache_end):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock), raising=False)
    backend = MemoryBackend()

    def handoff(identity):
        return PoolPDRequest(
            identity,
            cache_end + 1,
            "same",
            [[1]],
            [b"h2"],
            cache_tokens=cache_end,
            draft_key_suffixes=[2],
            hash_lookahead=1,
            handoff_id=identity,
            handoff_ttl_s=60,
        )

    for identity, marker in [("A", 11), ("B", 22)]:
        for rank in range(2):
            common, caches = transfer(backend, 2, rank, False, True, mtp=True)
            for value in caches["draft.attn"]:
                value.fill_(marker)
            producer = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_rank=rank, tp_size=2))
            producer.handoff_store_tp = 4
            metadata = PoolPDMetadata(step(), tails=[handoff(identity)])
            producer.prepare(metadata)
            producer.start_load(metadata)
            producer.finish()

    for rank in range(2):
        common, dest = transfer(backend, 2, rank, False, False, mtp=True)
        consumer = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_rank=rank, tp_size=2))
        consumer.handoff_store_tp = 4
        for identity, marker in [("B", 22), ("A", 11)]:
            consumer.start_load(PoolPDMetadata(step(), receives=[handoff(identity)]))
            assert consumer.take_results().finished_recving == {identity}
            for value in dest["draft.attn"]:
                assert (value[2:4].transpose(0, 1).flatten(1, 2)[:, :cache_end] == marker).all()
    assert not backend.soft_pins
    with pytest.raises(ValueError, match="handoff ID"):
        consumer._plans(handoff(None), tail_only=True, writing=True)
