# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import time
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
from vllm.v1.request import RequestStatus

from vllm_ascend.core.kv_cache_interface import AscendIndexerKPoolTailSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import KeyMetadata, ReqMeta
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_layout import RequestStateLayout
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_mtp import draft_key_suffixes
from vllm_ascend.distributed.kv_transfer.pd_pool.connector import LayerwisePoolConnector
from vllm_ascend.distributed.kv_transfer.pd_pool.metadata import (
    POOL_PD_MTP_PROTOCOL,
    POOL_PD_PROTOCOL,
    PoolPDMetadata,
    PoolPDRequest,
    PoolPDWorkerMetadata,
    prompt_digest,
)
from vllm_ascend.distributed.kv_transfer.pd_pool.producer_scheduler import (
    PoolPDProducerScheduler,
    configure_producer_scheduler,
)
from vllm_ascend.distributed.kv_transfer.pd_pool.scheduler import PoolPDScheduler
from vllm_ascend.distributed.kv_transfer.pd_pool.worker import PoolPDWorker

from .test_shared_io import MemoryBackend
from .test_shared_transfer import step, transfer


@pytest.mark.parametrize("failed_resource", [None, "scheduler", "lookup", "worker"])
def test_connector_shutdown_closes_all_resources(monkeypatch, failed_resource):
    closed = []

    def close(name):
        closed.append(name)
        if name == failed_resource:
            raise RuntimeError(name)

    connector = LayerwisePoolConnector.__new__(LayerwisePoolConnector)
    connector.scheduler = SimpleNamespace(shutdown=lambda: close("scheduler"))
    connector.lookup_server = SimpleNamespace(close=lambda: close("lookup"))
    connector.worker = SimpleNamespace(shutdown=lambda: close("worker"))
    monkeypatch.setattr(LayerwisePoolConnector.__mro__[1], "shutdown", lambda self: close("base"))

    if failed_resource is None:
        connector.shutdown()
    else:
        with pytest.raises(RuntimeError, match=failed_resource):
            connector.shutdown()
    expected = ["scheduler", "lookup", "worker"]
    if failed_resource is None:
        expected.append("base")
    assert closed == expected


@pytest.mark.parametrize("has_client,client_fails", [(False, False), (True, False), (True, True)])
def test_pd_scheduler_shutdown_closes_store_after_client_failure(has_client, client_fails):
    pool = SimpleNamespace(client=MagicMock() if has_client else None, store_scheduler=MagicMock())
    if client_fails:
        pool.client.close.side_effect = RuntimeError("client")
    scheduler = PoolPDScheduler.__new__(PoolPDScheduler)
    scheduler.pool = pool

    if client_fails:
        with pytest.raises(RuntimeError, match="client"):
            scheduler.shutdown()
    else:
        scheduler.shutdown()
    if has_client:
        pool.client.close.assert_called_once_with()
    pool.store_scheduler.close.assert_called_once_with()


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
        assert backend.leases == {"shared-key"} and destination.raw == bytes(8)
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
        with pytest.raises(RuntimeError, match="read lease failed"):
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
        worker.shared_pool = SimpleNamespace(completed_events={meta.event_id: 1})
        connector.worker = PoolPDWorker.__new__(PoolPDWorker)
        connector.worker.pool = worker
        connector.worker.pending_handoff_result = None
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
def test_mtp_handoff_transfers_draft_history_without_changing_target_keys(monkeypatch, layerwise, cache_end):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock), raising=False)
    backend = MemoryBackend()
    hashes = [b"h2", b"h4", b"h6", b"h8"][: cache_end // 2]
    prompt_tokens = cache_end + 1
    suffixes = draft_key_suffixes(request(list(range(prompt_tokens))), 2, 1, cache_end)
    source = PoolPDRequest(
        "p", prompt_tokens, "prompt", [[1, 2]], hashes, cache_tokens=cache_end, draft_key_suffixes=suffixes
    )
    full = ReqMeta(
        "p",
        block_ids_by_group=[[1, 2]],
        block_hashes=hashes,
        draft_key_suffixes=suffixes,
        can_save=True,
        save_end_token=cache_end // 4 * 4,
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
        "d", prompt_tokens, "prompt", [[1, 2]], hashes, cache_tokens=cache_end, draft_key_suffixes=suffixes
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
    assert common.lookup(4, [b"h2", b"h4", b"different"], [2, 4]) == (4 if cache_end >= 5 else 0)
    assert common.lookup(4, hashes, [2, 99]) == 0
    assert common.lookup(4, hashes, [2]) == 0
    assert not backend.leases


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


@pytest.mark.parametrize("protocol", [POOL_PD_PROTOCOL, "ascend_shared_mtp_v1"])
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
        prefix_layouts=lambda: [(0, layout(0), False), (1, layout(1), False), (2, layout(2, state=True), False)],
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
    assert prompt_digest(request([1, 2, 3], lora_request=SimpleNamespace(lora_name="a", lora_path="p"))) != reference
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
        pool_pd_handoff_id=scheduler.handoff_ids[req.request_id],
        remote_num_prompt_tokens=3,
    )
    decoder = PoolPDScheduler(MagicMock())
    req.kv_transfer_params = params
    assert decoder.get_num_new_matched_tokens(req, 0) == (2, True)
    decoder.update_state_after_alloc(
        req, SimpleNamespace(get_block_ids=lambda: ([2],), get_unhashed_block_ids_all_groups=lambda: [[2]]), 2
    )
    assert decoder.receives["r"].handoff_id == params["pool_pd_handoff_id"]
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
    monkeypatch.setattr("vllm_ascend.distributed.kv_transfer.pd_pool.scheduler.prompt_digest", digest_fn)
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
        layout = RequestStateLayout(KeyMetadata("model", 0, 0, 0), {owner: spec}, {owner: (cache,)}, 3, "weights", 0)
        common.layouts = {}
        common.request_states = {0: layout}
        worker = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_rank=0))
        req = PoolPDRequest("r", 7, "prompt", [[1 if writing else 2]], [], cache_tokens=6)
        keys.append(worker._plans(req, tail_only=writing, writing=writing)[0].key)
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
    common = SimpleNamespace(layerwise=True, io=None, load_layer=lambda name: calls.append(("load", name)))
    connector.worker = PoolPDWorker(SimpleNamespace(shared_pool=common))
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


@pytest.mark.parametrize("has_events", [False, True])
@pytest.mark.parametrize("has_handoff", [False, True])
def test_pd_worker_metadata_consumption_preserves_handoff_identity(has_events, has_handoff):
    pool = SimpleNamespace(
        shared_pool=SimpleNamespace(io=None),
        build_connector_worker_meta=MagicMock(
            side_effect=[SimpleNamespace(completed_events={7: 1}) if has_events else None, None]
        ),
    )
    worker = PoolPDWorker(pool)
    handoff = PoolPDWorkerMetadata() if has_handoff else None
    worker.pending_handoff_result = handoff
    result = worker.build_connector_worker_meta()
    if has_handoff:
        assert result is handoff  # Deferred publication updates the same object.
    if has_events:
        assert result.completed_events == {7: 1}
    if not has_events and not has_handoff:
        assert result is None
    assert worker.pending_handoff_result is None
    assert worker.build_connector_worker_meta() is None


def test_pd_bulk_layer_callbacks_do_not_copy_or_save():
    common = SimpleNamespace(io=None, layerwise=False, load_layer=MagicMock(), save_layer=MagicMock())
    connector = LayerwisePoolConnector.__new__(LayerwisePoolConnector)
    connector.worker = PoolPDWorker(SimpleNamespace(shared_pool=common))
    connector._mamba_state = SimpleNamespace(do_mamba_copy_for_layer=MagicMock())
    connector.wait_for_layer_load("layer")
    connector.save_kv_layer("layer", None, None)
    common.load_layer.assert_not_called()
    common.save_layer.assert_not_called()
    connector._mamba_state.do_mamba_copy_for_layer.assert_not_called()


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
def test_protected_handoff_holds_full_blocks_and_tail_until_deadline(monkeypatch, length):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock), raising=False)
    backend = MemoryBackend()
    common, _ = transfer(backend, 2, 0, False, True)
    worker = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_rank=0))
    req = PoolPDRequest("p", length, "prompt", [[1, 2]], [b"h2", b"h4"], handoff_ttl_s=60)
    full = ReqMeta(
        "p", block_ids_by_group=[[1, 2]], block_hashes=req.block_hashes, can_save=True, save_end_token=(length // 4) * 4
    )
    meta = PoolPDMetadata(step(full), tails=[req])
    worker.prepare(meta)
    worker.start_load(meta)
    monkeypatch.setattr(backend, "batch_get_key_info", lambda *a, **k: pytest.fail("handoff queried copy addresses"))
    worker.finish()
    assert worker.handoff_holds
    keys = {p.key for p in worker._plans(req, tail_only=False, writing=True)}
    assert keys == set(worker._plans(req, tail_only=False, writing=True, keys_only=True))
    assert keys and keys <= backend.leases
    worker._reap_handoffs()
    assert keys <= backend.leases
    deadline = worker.handoff_holds[0][0]
    monkeypatch.setattr(time, "monotonic", lambda: deadline)
    worker._reap_handoffs()
    assert not backend.leases and not worker.handoff_holds


@pytest.mark.parametrize("legacy_deadline", [None, -1.0, 10**20])
def test_consumer_accepts_readable_handoff_independent_of_system_clocks(monkeypatch, legacy_deadline):
    scheduler = PoolPDScheduler(MagicMock(), handoff_ttl_s=60)
    req = request([1, 2, 3])
    req.kv_transfer_params = dict(do_remote_prefill=True, pool_pd_protocol=POOL_PD_PROTOCOL, remote_num_prompt_tokens=3)
    if legacy_deadline is not None:
        req.kv_transfer_params["pool_pd_handoff_deadline"] = legacy_deadline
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
def test_pd_allocation_failure_does_not_abort_forward_or_ack_missing_handoff(monkeypatch, full):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock), raising=False)
    backend = MemoryBackend()
    common, _ = transfer(backend, 2, 0, False, True)
    worker = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_rank=0))
    length = 4 if full else 3
    bad = PoolPDRequest("bad", length, "bad", [[1]], [b"b2", b"b4"], handoff_ttl_s=60)
    good = PoolPDRequest("good", length, "good", [[2]], [b"g2", b"g4"], handoff_ttl_s=60)
    bad_keys = set(worker._plans(bad, tail_only=False, writing=True, keys_only=True))
    alloc = backend.batch_alloc

    def reject_bad(keys, sizes, ttl):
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
    worker.prepare(PoolPDMetadata(step(*saves), tails=[bad, good]))
    worker.finish()
    assert worker.pending_handoff_result.failed_handoffs == {"bad"}
    assert worker.pending_handoff_result.ready_ranks == {"good": 1}
    assert not bad_keys.intersection(backend.readable)
    if full:
        assert common.completed_events == {1: 1, 2: 1}
    worker._reap_handoffs(all_holds=True)
    assert not backend.leases


def test_handoff_acquisition_failure_does_not_stop_other_handoffs(monkeypatch):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock), raising=False)
    backend = MemoryBackend()
    common, _ = transfer(backend, 2, 0, False, True)
    worker = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_rank=0))
    missing = PoolPDRequest("missing", 3, "missing", [[1]], [], handoff_ttl_s=60)
    healthy = PoolPDRequest("healthy", 3, "healthy", [[2]], [], handoff_ttl_s=60)
    metadata = PoolPDMetadata(step(), tails=[missing, healthy])
    worker.prepare(metadata)
    missing_keys = {plan.key for plan in worker._plans(missing, tail_only=False, writing=True)}
    add_lease = backend.batch_add_lease

    def evict_before_protection(keys, ttl):
        # Both requests publish. One object is evicted before the hold.
        backend.readable.difference_update(missing_keys)
        return [-3102 if result else 0 for result in add_lease(keys, ttl)]

    monkeypatch.setattr(backend, "batch_add_lease", evict_before_protection)
    worker.finish()
    assert worker.pending_handoff_result.failed_handoffs == {"missing"}
    assert worker.pending_handoff_result.ready_ranks == {"healthy": 1}
    assert len(worker.handoff_holds) == 1
    assert backend.leases == {p.key for p in worker._plans(healthy, tail_only=False, writing=True)}
    worker._reap_handoffs(all_holds=True)
    assert not backend.leases


def test_aggregated_rank_failure_is_finished_before_handoff(monkeypatch):
    from vllm.v1.core.sched.scheduler import Scheduler

    healthy = request([1, 2, 3], request_id="healthy")
    missing = request([1, 2, 3], request_id="missing")
    missing.client_index = 0
    missing.get_finished_reason = lambda: FinishReason.ERROR
    missing.take_events = lambda: None
    missing.trace_headers = None
    active = {r.request_id: r for r in (healthy, missing)}

    def finish_requests(request_ids, status):
        assert status == RequestStatus.FINISHED_ERROR
        assert request_ids == {"missing"}
        return [active.pop(rid) for rid in request_ids]

    def update_from_output(scheduler, scheduler_output, runner_output):
        assert active == {"healthy": healthy}
        return {0: EngineCoreOutputs(outputs=[EngineCoreOutput(request_id="healthy", new_token_ids=[1])])}

    monkeypatch.setattr(Scheduler, "update_from_output", update_from_output)
    meta = PoolPDWorkerMetadata({1: 1}).aggregate(PoolPDWorkerMetadata({1: 1}, {"missing"}))
    assert meta.completed_events == {1: 2}
    model_output = SimpleNamespace(kv_connector_output=SimpleNamespace(kv_connector_worker_meta=meta))
    scheduler = PoolPDProducerScheduler.__new__(PoolPDProducerScheduler)
    scheduler.finish_requests = finish_requests
    scheduler.connector = SimpleNamespace(scheduler=PoolPDScheduler(MagicMock()))
    outputs = scheduler.update_from_output(SimpleNamespace(kv_connector_metadata=PoolPDMetadata(step())), model_output)
    assert Scheduler.update_from_output is update_from_output
    healthy_output, failed_output = outputs[0].outputs
    assert healthy_output.request_id == "healthy"
    assert failed_output.request_id == "missing"
    assert failed_output.finish_reason == FinishReason.ERROR
    assert failed_output.kv_transfer_params is None


@pytest.mark.parametrize("asynchronous", [True, False])
def test_producer_scheduler_selection_is_scoped_and_idempotent(asynchronous):
    from vllm.config import KVTransferConfig, SchedulerConfig

    sched = SchedulerConfig(max_model_len=2048, is_encoder_decoder=False, async_scheduling=asynchronous)
    base = sched.get_scheduler_cls()
    for name, role in (("LayerwisePoolConnector", "kv_consumer"), ("AscendStoreConnector", "kv_producer")):
        config = SimpleNamespace(
            scheduler_config=sched, kv_transfer_config=KVTransferConfig(kv_connector=name, kv_role=role)
        )
        configure_producer_scheduler(config)
        assert sched.get_scheduler_cls() is base
    config.kv_transfer_config = KVTransferConfig(kv_connector="LayerwisePoolConnector", kv_role="kv_producer")
    configure_producer_scheduler(config)
    selected = sched.get_scheduler_cls()
    assert selected is not base and issubclass(selected, base)
    configure_producer_scheduler(config)
    assert sched.get_scheduler_cls() is selected


def test_producer_expiration_checks_only_its_local_dispatch_clock(monkeypatch):
    scheduler = PoolPDScheduler(MagicMock(), handoff_ttl_s=600)
    scheduler.handoff_deadlines = {"late": 100, "healthy": 101, "other-step": 99}
    monkeypatch.setattr(time, "monotonic", lambda: 100)
    assert scheduler.expired_handoffs(["late", "healthy", "unknown"]) == {"late"}


def test_shared_read_leases_roll_back_only_confirmed_acquisitions():
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_io import MemcacheStoreLayoutIO

    backend = MagicMock()
    io = MemcacheStoreLayoutIO(backend)
    backend.batch_remove_lease.return_value = 0
    backend.batch_add_lease.return_value = [0, -3102]
    with pytest.raises(RuntimeError, match="incomplete"):
        io.hold_keys(("acquired", "missing", "unknown"), 60000)
    backend.batch_remove_lease.assert_called_once_with(["acquired"])
    backend.batch_add_lease.side_effect = [[0, -3101, -3102], [0]]
    with pytest.raises(RuntimeError, match="-3102"):
        io.hold_keys(("acquired", "k@partial_45_x", "missing"), 60000)
    backend.batch_remove_lease.assert_called_with(["acquired", "k@partial_45_x"])


def test_multi_connector_routes_only_the_pool_producer_failures():
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiKVConnectorMetadata,
        MultiKVConnectorWorkerMetadata,
    )

    from vllm_ascend.distributed.kv_transfer.pd_pool.producer_scheduler import _failed_handoffs

    scheduler = PoolPDScheduler(MagicMock(), handoff_ttl_s=600)
    scheduler.handoff_deadlines["late"] = time.monotonic() - 1
    pool_step = PoolPDMetadata(step(), tails=[PoolPDRequest("late", 2, "d", [[1]], [])])
    root = SimpleNamespace(sub_connectors=[MagicMock(), SimpleNamespace(scheduler=scheduler)])
    output = MultiKVConnectorWorkerMetadata((None, PoolPDWorkerMetadata({}, {"missing"})))
    assert _failed_handoffs(root, MultiKVConnectorMetadata((None, pool_step)), output) == {"late", "missing"}
    root.sub_connectors[0].scheduler.expired_handoffs.assert_not_called()


def test_cleanup_exception_cannot_turn_a_completed_copy_into_request_failure():
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_io import MemcacheStoreLayoutIO

    backend = MagicMock()
    backend.batch_remove_lease.side_effect = RuntimeError("client is closing")
    MemcacheStoreLayoutIO(backend).release_keys(("drained",))
    backend.batch_remove_lease.assert_called_once_with(["drained"])


def test_deferred_draft_publication_updates_same_step_output_and_requires_every_rank(monkeypatch):
    from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector

    from vllm_ascend.distributed.kv_transfer.pd_pool.producer_scheduler import _failed_handoffs

    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock), raising=False)
    request = PoolPDRequest("r", 3, "ok", [[1]], [], handoff_ttl_s=60)
    metadata = PoolPDMetadata(step(), tails=[request])
    sched = SimpleNamespace(scheduler=PoolPDScheduler(MagicMock(), handoff_ttl_s=60, local_tp=2))
    combined = None
    for rank in (0, 1):
        common, _ = transfer(MemoryBackend(), 2, rank, False, True)
        worker = PoolPDWorker(
            SimpleNamespace(shared_pool=common, tp_rank=rank, build_connector_worker_meta=lambda: None)
        )
        worker.prepare(metadata)
        connector = object.__new__(LayerwisePoolConnector)
        connector.worker = worker
        connector._connector_metadata = metadata
        runtime = object.__new__(ActiveKVConnector)
        runtime._disabled = False
        runtime._pending_load_kwargs = None
        runtime.kv_connector = connector
        out = runtime.post_forward(set(), defer_finalize=True)
        report = out.kv_connector_worker_meta
        assert report is not None and not report.ready_ranks
        runtime.finalize_step()
        assert report.ready_ranks == {"r": 1 << rank}
        assert connector.build_connector_worker_meta() is None
        assert _failed_handoffs(sched, metadata, report.aggregate(report)) == {"r"}
        combined = report if combined is None else combined.aggregate(report)
    assert _failed_handoffs(sched, metadata, combined) == set()
    assert _failed_handoffs(sched, metadata, None) == {"r"}


@pytest.mark.parametrize(
    "advertised,local_tp,expected_error", [(8, 4, False), (4, 4, True), (None, 4, True), (None, 8, False)]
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


@pytest.mark.parametrize("background", [False, True])
def test_missing_attention_hash_reports_receive_failure(background):
    from concurrent.futures import ThreadPoolExecutor

    layout = SimpleNamespace(chunk_size=4, hash_block_size=2)
    common = SimpleNamespace(
        request_state_layouts=lambda: [],
        prefix_layouts=lambda: [(0, layout, False)],
        start_load=lambda metadata: None,
        io=MagicMock(),
    )
    worker = PoolPDWorker(SimpleNamespace(shared_pool=common))
    request = PoolPDRequest("missing-hash", 5, "prompt", [[1]], [], cache_tokens=4)
    if background:
        worker.receiver = ThreadPoolExecutor(max_workers=1)
    try:
        worker.start_load(PoolPDMetadata(None, receives=[request]))
        if background:
            worker.receiver.shutdown(wait=True)
        result = worker.take_results()
        assert result.failed_recving == {"missing-hash"}
        assert result.finished_recving == {"missing-hash"}
        common.io.begin.assert_not_called()
    finally:
        if worker.receiver is not None:
            worker.receiver.shutdown(wait=True)


def test_prepare_step_failure_cleans_pd_state():
    common = MagicMock()
    common.prepare_step.side_effect = RuntimeError("prepare failed")
    worker = PoolPDWorker(SimpleNamespace(shared_pool=common))
    request = PoolPDRequest("p", 3, "prompt", [[1]], [], handoff_ttl_s=60)
    with pytest.raises(RuntimeError, match="prepare failed"):
        worker.prepare(PoolPDMetadata(None, tails=[request]))
    common.drain_saves.assert_called_once()
    common.abort_step.assert_called_once()
    assert worker.handoff_requests == []
    assert worker.handoff_result is None
    assert worker.tails == []
