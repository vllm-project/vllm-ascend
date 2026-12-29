# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import socket
import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import msgspec
import pytest
from vllm.v1.core.single_type_kv_cache_manager import MambaManager, SlidingWindowManager
from vllm.v1.request import RequestStatus
from zmq.constants import SocketOption, SocketType
from zmq.sugar.context import Context

from tests.ut.distributed.kv_transfer.kv_p2p.mooncake.helpers import (
    make_attention_spec,
    make_full_spec,
    make_group,
    make_mamba_spec,
)
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import push_bootstrap, utils
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_scheduler import (
    GET_META_MSG,
    MooncakeBaseConnectorScheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakeTransferMetadata,
    MooncakeTransferMetadataGroups,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_scheduler import (
    ACK_MSG,
    DONE_RECVING_MSG,
    MooncakeSchedulerSendingThread,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_bootstrap import GET_PREFILL_WORKERS, PrefillDiscovery
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_scheduler import MooncakePushConnectorScheduler
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_worker import (
    MooncakePrefillListenerThread,
    MooncakePushConnectorWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import MooncakeMetaserverClient
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    LAYERWISE_REUSE_BACKING_BYTES,
)


def workers():
    return {
        (pp, pcp, tp): MooncakeTransferMetadata(
            engine_id="d",
            te_rpc_port=9000 + pcp * 2 + tp,
            block_size=16,
            cp_kv_cache_interleave_size=16,
            num_blocks=8,
            layer_names=[f"layer.{pp}"],
            layer_dcp_sizes=[1],
            layer_block_sizes=[16],
            group_indices=[0],
            kv_caches_base_addr=[[4096 + pp * 1024 + pcp * 256 + tp * 128]],
            block_strides=[[128]],
            block_lens=[[128]],
            block_shapes=[[(16, 8)]],
            block_size_scales=[[1]],
            indexer_replication_sizes=[0],
            dcp_sharded=[True],
            local_ip=f"10.0.0.{pp + 1}",
            handshake_port=8000 + pcp * 2 + tp,
        )
        for pp in range(2)
        for pcp in range(2)
        for tp in range(2)
    }


@pytest.fixture
def scheduler():
    obj = MooncakePushConnectorScheduler.__new__(MooncakePushConnectorScheduler)
    obj.kv_transfer_config = SimpleNamespace(is_kv_producer=False)
    obj.ascend_config = SimpleNamespace(kvpp_config=SimpleNamespace(size=1))
    obj.engine_id = "d"
    obj.pp_size = obj.pcp_size = obj.tp_size = 2
    obj.dcp_size = 4
    obj.side_channel_host = "127.0.0.1"
    obj.side_channel_port = 0
    obj._metadata_thread = None
    obj._publish_prefill = False
    obj.prefill_discovery = None
    obj.metaserver_client = None
    obj._remote_worker_addresses = ()
    obj.group_block_size = [16, 16]
    obj._retained_window_groups = ()
    obj.kv_cache_groups = [make_group(make_full_spec()) for _ in range(2)]
    obj.num_speculative_tokens = 0
    obj._reqs_pending_recv = {}
    obj._reqs_need_send_layerwise = {}
    obj._reqs_sent_to_worker = set()
    obj._reqs_need_send = {}
    obj._reqs_finished_sending = set()
    obj._reqs_pending_send = {}
    obj._reqs_aborted = {}
    obj.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_index=2))
    yield obj
    obj.shutdown()


@pytest.fixture
def metaserver(monkeypatch):
    def create(handler):
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        monkeypatch.setattr(utils.httpx, "AsyncClient", lambda **kwargs: client)
        return MooncakeMetaserverClient()

    return create


@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("split", [False, True])
def test_push_publishes_only_decode_logical_prompt_blocks(scheduler, tp, split):
    import torch

    from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec

    block_size = 128 * tp
    common = dict(num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    main = FullAttentionSpec(block_size=block_size, **common)
    index = AscendSFAIndexerCacheSpec(block_size=block_size * (2 if split else 1), indexer_cp_size=tp, **common)
    scheduler.dcp_size = 1
    scheduler.group_block_size = [main.block_size, index.block_size] if split else [block_size]
    scheduler.kv_cache_groups = [make_group(main)]
    if split:
        scheduler.kv_cache_groups.append(make_group(index))
    else:
        scheduler.kv_cache_groups[0].kv_cache_specs["index"] = index
    blocks = ([7, 4, 9, 5], [13, 11, 12, 10]) if split else ([7, 4, 9, 5],)
    scheduler.metaserver_client = Mock()
    request = SimpleNamespace(
        request_id="mixed-abcdefghi",
        num_prompt_tokens=2 * block_size + 73,
        kv_transfer_params=dict(
            do_remote_prefill=True, num_computed_tokens=block_size, metaserver="http://proxy/v1/metaserver"
        ),
    )
    scheduler.update_state_after_alloc(request, SimpleNamespace(get_block_ids=lambda: blocks), block_size + 72)
    sent = scheduler.metaserver_client.submit.call_args.args[2]
    assert sent["remote_block_ids"] == (((7, 4, 9), (13, 11)) if split else ((7, 4, 9),))
    assert sent["remote_block_size"] == scheduler.group_block_size
    assert sent["remote_dcp_size"] == 1
    assert sent["remote_num_computed_tokens"] == block_size
    assert sent["remote_num_external_tokens"] == block_size + 72


def query(thread, message):
    with Context.instance().socket(SocketType.REQ) as sock:
        sock.setsockopt(SocketOption.LINGER, 0)
        sock.setsockopt(SocketOption.RCVTIMEO, 2000)
        sock.setsockopt(SocketOption.SNDTIMEO, 2000)
        sock.connect(thread.address)
        sock.send(msgspec.msgpack.encode(message))
        return sock.recv()


@pytest.mark.parametrize(
    "start,shared_buffers,original,expected",
    [(None, False, None, None), (0, False, None, 0), (16, False, 8, 8), (16, True, None, None)],
)
def test_push_window_caps_requests_unless_pool_bounds_local_reuse(scheduler, start, shared_buffers, original, expected):
    scheduler.need_truncate = False
    extra = {LAYERWISE_REUSE_BACKING_BYTES: 4096} if shared_buffers else {}
    scheduler.kv_cache_config = SimpleNamespace(kv_transfer_config=SimpleNamespace(kv_connector_extra_config=extra))
    request = SimpleNamespace(
        kv_transfer_params={"do_remote_decode": True, "retained_window_start": start},
        num_prompt_tokens=32,
        prefix_cache_hit_limit=original,
    )
    scheduler.on_new_request(request)
    assert request.prefix_cache_hit_limit == expected


@pytest.fixture
def window_scheduler(scheduler):
    def configure(alignment, *, interval=0, lookahead=1, hisparse=True, retain=True):
        scheduler.dcp_size = 1
        scheduler.kv_transfer_config.is_kv_consumer = True
        scheduler.vllm_config.cache_config = SimpleNamespace(enable_prefix_caching=True)
        scheduler.vllm_config.attention_config = SimpleNamespace(hisparse_config={} if hisparse else None)
        scheduler.vllm_config.num_hash_lookahead_tokens = lookahead
        scheduler.kv_cache_config = SimpleNamespace(
            cache_hit_alignment_tokens=alignment, prefix_cache_retention_interval=interval
        )
        spec = make_attention_spec(128)
        scheduler.group_block_size = [alignment, 128]
        policy = SlidingWindowManager.config(
            sliding_window=128, extra_retained_tokens=alignment + max(0, lookahead - 1) if retain else 0
        )
        scheduler.kv_cache_groups = [make_group(make_attention_spec(alignment)), make_group(spec, policy)]
        scheduler._window_alignment, scheduler._retained_window_groups = scheduler._resolve_retained_window_groups()
        scheduler.metaserver_client = Mock()
        scheduler.metaserver_client.get_failed_requests.return_value = {}
        return scheduler

    return configure


@pytest.mark.parametrize(
    "alignment,length,local,expected_limit,pages",
    [
        (1792, 131074, 0, 130816, {1021, 1023, 1024}),
        (1792, 131074, 130816, 130816, {1023, 1024}),
        (4096, 131072, 0, 126976, {991, 1023}),
        (1792, 100, 0, 0, {0}),
    ],
)
def test_dispatch_only_reachable_and_live_window_pages(
    window_scheduler, alignment, length, local, expected_limit, pages
):
    scheduler = window_scheduler(alignment)
    request = SimpleNamespace(
        request_id="d-12345678",
        num_prompt_tokens=length,
        shared_prefix_boundary=0,
        kv_transfer_params={"do_remote_prefill": True, "num_computed_tokens": local},
    )
    end = length - 1
    first = max(0, (end - alignment - 127) // 128)
    window = [0] * first + list(range(first + 1, (end + 127) // 128 + 1))
    blocks = (list(range(1, (end + alignment - 1) // alignment + 1)), window)
    scheduler.update_state_after_alloc(request, SimpleNamespace(get_block_ids=lambda: blocks), end - local)
    message = scheduler.metaserver_client.submit.call_args.args[-1]
    assert message["retained_window_groups"] == (1,)
    assert message["retained_window_start"] == expected_limit
    assert message["prefix_cache_checkpoint_tokens"] == expected_limit
    assert message["remote_block_ids"][0] == tuple(blocks[0])
    remote = message["remote_block_ids"][1]
    assert {i for i, block in enumerate(remote) if block and i * 128 >= local} == pages
    # Filtering the wire table must not mutate either D's allocation or its receive metadata.
    recv = scheduler.build_connector_meta(SimpleNamespace()).push_requests[request.request_id]
    assert not request.kv_transfer_params["do_remote_prefill"]
    assert request.kv_transfer_params["retained_window_start"] == expected_limit
    assert "prefix_cache_checkpoint_tokens" not in request.kv_transfer_params
    assert recv.retained_window_start == expected_limit
    assert list(recv.local_block_ids[1]) == window
    assert all(window[first:])


@pytest.mark.parametrize(
    "interval,junction,lookahead,expected_checkpoint",
    [(None, 0, 1, 130816), (1792, 0, 1, 130816), (0, 129024, 1, 130816), (0, 0, 3, 129024)],
)
def test_push_preserves_earlier_reachable_window(window_scheduler, interval, junction, lookahead, expected_checkpoint):
    scheduler = window_scheduler(1792, interval=interval, lookahead=lookahead)
    request = SimpleNamespace(num_prompt_tokens=130818, shared_prefix_boundary=junction)
    ids = [0] * 1007 + list(range(1, 17))
    limit, checkpoint = scheduler._plan_window_transfer(request, ([], ids), 0, 130817)
    assert (limit, checkpoint) == (129024, expected_checkpoint)
    assert {i for i, block in enumerate(ids) if block} == {1007, 1021, 1022}


@pytest.mark.parametrize("missing", [1021, 1024])
def test_push_rejects_unbacked_required_destination(window_scheduler, missing, metaserver, monkeypatch):
    scheduler = window_scheduler(1792)
    scheduler.metaserver_client = metaserver(Mock())
    submit = Mock()
    monkeypatch.setattr(scheduler.metaserver_client, "submit", submit)
    request = SimpleNamespace(
        request_id="d-12345678",
        num_prompt_tokens=131074,
        shared_prefix_boundary=0,
        kv_transfer_params={"do_remote_prefill": True, "num_computed_tokens": 0},
    )
    ids = [0] * 1009 + list(range(1, 17))
    ids[missing] = 0
    scheduler.update_state_after_alloc(request, SimpleNamespace(get_block_ids=lambda: ([], ids)), 131073)
    # Retrying the allocation callback must not queue a second failed receive.
    assert not request.kv_transfer_params["do_remote_prefill"]
    scheduler.update_state_after_alloc(request, Mock(), 131073)
    submit.assert_not_called()
    meta = scheduler.build_connector_meta(SimpleNamespace())
    assert meta.push_failed_requests == {request.request_id: True}
    assert request.request_id in meta.push_requests
    assert not scheduler.build_connector_meta(SimpleNamespace()).push_failed_requests


@pytest.mark.parametrize("hisparse,retain", [(False, True), (True, False)])
def test_push_uses_standard_window_without_hisparse_retention(window_scheduler, hisparse, retain):
    scheduler = window_scheduler(1792, hisparse=hisparse, retain=retain)
    request = SimpleNamespace(
        request_id="d-12345678",
        num_prompt_tokens=1794,
        kv_transfer_params={"do_remote_prefill": True, "num_computed_tokens": 0},
    )
    blocks = ([1, 2], list(range(3, 18)))
    scheduler.update_state_after_alloc(request, SimpleNamespace(get_block_ids=lambda: blocks), 1793)
    message = scheduler.metaserver_client.submit.call_args.args[-1]
    # Without extra history, standard SWA keeps the window and one boundary page.
    expected_window = tuple(blocks[1]) if retain else (16, 17)
    assert message["remote_block_ids"] == ((1, 2), expected_window)
    assert "retained_window_start" not in message
    assert "prefix_cache_checkpoint_tokens" not in message


@pytest.mark.parametrize("fallback,local,expected_start", [("manager", 0, 129152), ("alignment", 130816, 130816)])
def test_push_fallback_keeps_all_backed_window_pages(window_scheduler, fallback, local, expected_start):
    scheduler = window_scheduler(1792)
    if fallback == "manager":
        scheduler.kv_cache_groups[1] = SimpleNamespace()
    else:
        scheduler.kv_cache_config.cache_hit_alignment_tokens = 128
    request = SimpleNamespace(num_prompt_tokens=131074, shared_prefix_boundary=0)
    ids = [0] * 1009 + list(range(1, 17))
    assert scheduler._plan_window_transfer(request, ([], ids), local, 131073 - local) == (expected_start, 130816)
    assert all(ids[1009:])


def test_d_serves_all_ranks_and_snapshot_is_stable(scheduler):
    metadata = workers()
    scheduler.set_xfer_handshake_metadata_from_workers(metadata)
    thread = scheduler._metadata_thread
    response = query(thread, (GET_META_MSG, "d"))
    groups: MooncakeTransferMetadataGroups = msgspec.msgpack.decode(response, type=MooncakeTransferMetadataGroups)
    assert groups.engine_id == "d"
    assert (groups.pp_size, groups.pcp_size, groups.tp_size, groups.dcp_size) == (2, 2, 2, 4)
    encoded = msgspec.msgpack.encode(groups)
    for pp_metadata in groups.metadata_by_pp_rank.values():
        assert pp_metadata.layer_name_to_index == {name: i for i, name in enumerate(pp_metadata.layer_names)}
    assert msgspec.msgpack.encode(groups) == encoded
    for (pp, pcp, tp), worker in metadata.items():
        actual = groups.metadata_by_pp_rank[pp].metadata_by_pcp_rank[pcp].metadata_by_tp_rank[tp]
        assert actual.kv_caches_base_addr == worker.kv_caches_base_addr
        assert actual.local_ip == worker.local_ip
    scheduler.set_xfer_handshake_metadata_from_workers(metadata)
    assert scheduler._metadata_thread is thread
    metadata[(0, 0, 0)].kv_caches_base_addr[0][0] += 128
    assert query(thread, (GET_META_MSG, "d")) == response
    with pytest.raises(RuntimeError, match="Replacing"):
        scheduler.set_xfer_handshake_metadata_from_workers(metadata)
    scheduler.shutdown()
    assert not thread.is_alive()
    scheduler.shutdown()


def test_invalid_queries_do_not_stop_listener(scheduler):
    scheduler.set_xfer_handshake_metadata_from_workers(workers())
    for message in ((GET_META_MSG, "stale-engine"), (b"done_recving_msg", "request"), ()):
        assert "error" in msgspec.msgpack.decode(query(scheduler._metadata_thread, message))
    assert msgspec.msgpack.decode(query(scheduler._metadata_thread, (GET_META_MSG, "d")))["engine_id"] == "d"


def test_missing_or_foreign_metadata_does_not_start_thread(scheduler):
    metadata = workers()
    with pytest.raises(ValueError, match="incomplete"):
        scheduler.set_xfer_handshake_metadata_from_workers({(0, 0, 0): metadata[(0, 0, 0)]})
    metadata[(0, 0, 0)] = replace(metadata[(0, 0, 0)], engine_id="other")
    with pytest.raises(ValueError, match="engine ID mismatch"):
        scheduler.set_xfer_handshake_metadata_from_workers(metadata)
    assert scheduler._metadata_thread is None


def test_bind_failure_is_reported_and_thread_is_cleaned_up(scheduler):
    with Context.instance().socket(SocketType.REP) as occupied:
        occupied.bind("tcp://127.0.0.1:*")
        scheduler.side_channel_port = int(occupied.getsockopt(SocketOption.LAST_ENDPOINT).decode().rsplit(":", 1)[1])
        with pytest.raises(RuntimeError, match="metadata thread failed"):
            scheduler.set_xfer_handshake_metadata_from_workers(workers())
        assert scheduler._metadata_thread is None


def test_shared_service_preserves_pull_query_and_completion_protocol():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    ready = threading.Event()
    thread = MooncakeSchedulerSendingThread("127.0.0.1", port, "d", workers(), 2, 2, 2, 4, False, ready)
    thread.start()
    try:
        assert ready.wait(5)
        assert thread.error is None
        # Pull clients send the original one-element request.
        groups: MooncakeTransferMetadataGroups = msgspec.msgpack.decode(
            query(thread, (GET_META_MSG,)), type=MooncakeTransferMetadataGroups
        )
        assert groups.engine_id == "d"
        thread.add_delayed_request("request")
        assert query(thread, (DONE_RECVING_MSG, "request")) == ACK_MSG
        assert "request" not in thread.delayed_free_requests
        assert thread.finished_requests.get_nowait() == "request"
        assert query(thread, (DONE_RECVING_MSG, "request")) == ACK_MSG
        assert thread.finished_requests.empty()
    finally:
        thread.shutdown()
    assert not thread.is_alive()


@pytest.fixture
def producer_scheduler(scheduler):
    scheduler.kv_transfer_config.is_kv_producer = True
    scheduler.dcp_size = 1
    return scheduler


@pytest.fixture
def prefill_workers():
    """Real, ephemeral loopback listeners for the existing PP/PCP/TP fixture."""
    metadata = {}
    listeners = {}
    try:
        for rank, worker in workers().items():
            # Initialize only the control endpoint to keep the probe test CPU-only.
            peer = MooncakePushConnectorWorker.__new__(MooncakePushConnectorWorker)
            peer.engine_id = worker.engine_id
            peer.pp_rank, peer.pcp_rank, peer.tp_rank = rank
            peer.side_channel_host = "127.0.0.1"
            peer.handshake_port = 0
            peer._stop_event = threading.Event()
            listener = MooncakePrefillListenerThread(peer)
            listener.start()
            listeners[rank] = listener
            metadata[rank] = replace(
                worker,
                local_ip="127.0.0.1",
                handshake_port=int(listener.address.rsplit(":", 1)[1]),
                prefill_generation=listener.generation,
            )
        yield metadata, listeners
    finally:
        for listener in listeners.values():
            listener.stop_event.set()
        for listener in listeners.values():
            listener.shutdown()


def test_prefill_discovery_revalidates_after_restart_at_the_same_address(producer_scheduler, prefill_workers):
    p = producer_scheduler
    metadata, listeners = prefill_workers
    p.set_xfer_handshake_metadata_from_workers(metadata)
    before_publish = p._metadata_thread
    assert before_publish is None
    p._publish_prefill = True
    p.set_xfer_handshake_metadata_from_workers(metadata)
    registry = p._metadata_thread
    discovery = PrefillDiscovery(registry.address)
    try:
        cold = discovery.discover().result(timeout=5)
        assert (cold.engine_id, cold.dp_rank, cold.pp_size, cold.pcp_size, cold.tp_size) == ("d", 2, 2, 2, 2)
        assert {w.rank: w.address for w in cold.workers} == {rank: w.address for rank, w in listeners.items()}
        assert all(w.layer_names == (f"layer.{w.rank[0]}",) for w in cold.workers)
        assert "error" in msgspec.msgpack.decode(query(registry, (GET_META_MSG, p.engine_id)))
        p.set_xfer_handshake_metadata_from_workers(dict(reversed(list(metadata.items()))))
        assert discovery.discover().result(timeout=5) is cold

        # The P scheduler can restart with exactly the same logical ID, ranks and port.
        p.side_channel_port = int(registry.address.rsplit(":", 1)[1])
        p.shutdown()
        p.set_xfer_handshake_metadata_from_workers(metadata)
        refreshed = discovery.discover().result(timeout=5)
        assert refreshed.generation != cold.generation
        assert refreshed.workers == cold.workers
        assert (
            msgspec.msgpack.decode(query(p._metadata_thread, (GET_PREFILL_WORKERS, refreshed.generation)))
            == refreshed.generation
        )
    finally:
        discovery.shutdown()


def test_prefill_discovery_withdraws_incomplete_and_stale_registrations(producer_scheduler, prefill_workers):
    p = producer_scheduler
    p._publish_prefill = True
    metadata, listeners = prefill_workers
    p.set_xfer_handshake_metadata_from_workers(metadata)
    discovery = PrefillDiscovery(p._metadata_thread.address)
    try:
        original = discovery.discover().result(timeout=5)
        rank = (1, 0, 1)
        listeners[rank].generation = "new-worker"
        # The worker may restart before its scheduler receives the replacement.
        with pytest.raises(ValueError, match="mismatched"):
            discovery.discover().result(timeout=5)
        with pytest.raises(ValueError, match="incomplete"):
            p.set_xfer_handshake_metadata_from_workers({rank: metadata[rank]})
        with pytest.raises(msgspec.ValidationError):
            discovery.discover().result(timeout=5)
        p.set_xfer_handshake_metadata_from_workers(metadata)
        with pytest.raises(ValueError, match="mismatched"):
            discovery.discover().result(timeout=5)

        metadata[rank] = replace(metadata[rank], prefill_generation=listeners[rank].generation)
        p.set_xfer_handshake_metadata_from_workers(metadata)
        replacement = discovery.discover().result(timeout=5)
        assert replacement.generation != original.generation
        assert next(w for w in replacement.workers if w.rank == rank).generation == "new-worker"
    finally:
        discovery.shutdown()


def test_decode_prefill_discovery_coalesces_without_blocking_dispatch(monkeypatch, producer_scheduler, prefill_workers):
    def init(scheduler, config, engine_id, kv_cache_config):
        scheduler.engine_id = engine_id
        scheduler.vllm_config = producer_scheduler.vllm_config
        scheduler.ascend_config = producer_scheduler.ascend_config
        scheduler.side_channel_host, scheduler.side_channel_port = "127.0.0.1", 0
        scheduler.pp_size = scheduler.tp_size = scheduler.pcp_size = 2
        scheduler.dcp_size = 1
        scheduler.kv_transfer_config = SimpleNamespace(
            is_kv_producer=config.producer, is_kv_consumer=not config.producer, get_from_extra_config=config.options.get
        )

    monkeypatch.setattr(MooncakeBaseConnectorScheduler, "__init__", init)
    p_config = SimpleNamespace(producer=True, options={"use_layerwise_bootstrap": True})
    p = MooncakePushConnectorScheduler(p_config, "d", None)
    metadata, _ = prefill_workers
    p.set_xfer_handshake_metadata_from_workers(metadata)
    started, resume = threading.Event(), threading.Event()
    registry = p._metadata_thread
    assert registry is not None
    handle = registry._handle_message

    def delayed_query(message):
        started.set()
        assert resume.wait(5)
        return handle(message)

    monkeypatch.setattr(registry, "_handle_message", delayed_query)
    d_config = SimpleNamespace(producer=False, options={"prefill_bootstrap_address": registry.address})
    d = MooncakePushConnectorScheduler(d_config, "decode", None)
    request = SimpleNamespace(kv_transfer_params={"do_remote_prefill": True})
    monkeypatch.setattr(push_bootstrap, "_WARMUP_INTERVAL_SECONDS", 60)
    try:
        d.on_new_request(request)
        assert started.wait(2)
        assert d.prefill_discovery is not None
        pending = d.prefill_discovery.discover()
        assert not pending.done()
        assert d.prefill_discovery.discover() is pending
        assert request.kv_transfer_params == {"do_remote_prefill": True}
        resume.set()
        assert len(pending.result(timeout=5).workers) == len(metadata)
        # Warming another request must not fan out to every rank again in the same burst.
        d.on_new_request(request)
        assert d.prefill_discovery._pending is pending
    finally:
        resume.set()
        d.shutdown()
        p.shutdown()


def test_discovery_timeout_forgets_cached_generation_and_retry_is_cold(
    producer_scheduler, prefill_workers, monkeypatch
):
    p = producer_scheduler
    p._publish_prefill = True
    metadata, _ = prefill_workers
    p.set_xfer_handshake_metadata_from_workers(metadata)
    registry = p._metadata_thread
    discovery = PrefillDiscovery(registry.address)
    try:
        cached = discovery.discover().result(timeout=5)
        messages = []
        original = registry._handle_message

        def drop_first(message):
            messages.append(message)
            return None if len(messages) == 1 else original(message)

        monkeypatch.setattr(registry, "_handle_message", drop_first)
        with monkeypatch.context() as patch:
            patch.setattr(utils.envs, "VLLM_MOONCAKE_CONNECTOR_TIMEOUT", 0.25)
            with pytest.raises(TimeoutError, match="discovering"):
                discovery.discover().result(timeout=3)
        assert discovery.discover().result(timeout=5) == cached
        assert messages == [(GET_PREFILL_WORKERS, cached.generation), (GET_PREFILL_WORKERS, None)]
    finally:
        discovery.shutdown()


def test_discovery_shutdown_cancels_pending_lookup():
    with Context() as ctx, ctx.socket(SocketType.ROUTER) as registry:
        registry.setsockopt(SocketOption.RCVTIMEO, 2000)
        port = registry.bind_to_random_port("tcp://127.0.0.1")
        discovery = PrefillDiscovery(f"tcp://127.0.0.1:{port}")
        try:
            pending = discovery.discover()
            registry.recv_multipart()
        finally:
            discovery.shutdown()
        with pytest.raises(RuntimeError, match="closed"):
            pending.result(timeout=2)
        with pytest.raises(RuntimeError, match="closed"):
            discovery.discover()


def prefill_request(request_id="p-request"):
    return SimpleNamespace(
        request_id=request_id,
        num_prompt_tokens=48,
        kv_transfer_params={
            "do_remote_decode": True,
            "remote_request_id": "d-request-123",
            "remote_engine_id": "d",
            "remote_host": "127.0.0.1",
            "remote_port": 9000,
            "remote_block_ids": [[10, 11, 12], [20, 21, 22]],
            "remote_num_computed_tokens": 0,
            "remote_num_external_tokens": 48,
            "remote_worker_addresses": [[0, 0, 0, "tcp://127.0.0.1:9001"]],
        },
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
    )


def step(request, blocks=None, computed=0, scheduled=16, *, resumed=False):
    cached = SimpleNamespace(req_ids=[], new_block_ids=[], num_computed_tokens=[], resumed_req_ids=set())
    new = []
    if computed == 0:
        new.append(SimpleNamespace(req_id=request.request_id, block_ids=blocks, num_computed_tokens=0))
    else:
        cached = SimpleNamespace(
            req_ids=[request.request_id],
            new_block_ids=[blocks],
            num_computed_tokens=[computed],
            resumed_req_ids={request.request_id} if resumed else set(),
        )
    return SimpleNamespace(
        scheduled_new_reqs=new,
        scheduled_cached_reqs=cached,
        num_scheduled_tokens={request.request_id: scheduled},
        preempted_req_ids=set(),
        has_sync_kv_loads=False,
    )


def allocate(scheduler, request, blocks=([1], [11])):
    scheduler.update_state_after_alloc(request, SimpleNamespace(get_block_ids=lambda: blocks), 0)


def test_producer_snapshots_new_and_cached_prefill_chunks(producer_scheduler):
    scheduler = producer_scheduler
    request = prefill_request()
    blocks = ([1], [11])
    allocate(scheduler, request, blocks)
    first = scheduler.build_connector_meta(step(request, blocks))
    assert first.push_send_requests[request.request_id].local_block_ids == ((1,), (11,))
    second = scheduler.build_connector_meta(step(request, ([2], [12]), computed=16))
    chunk = second.push_send_requests[request.request_id]
    assert chunk.local_block_ids == ((1, 2), (11, 12))
    assert (chunk.num_computed_tokens, chunk.num_scheduled_tokens, chunk.num_prompt_tokens) == (16, 16, 48)
    assert chunk.request_id == "d-request-123"
    assert not second.push_requests
    third = scheduler.build_connector_meta(step(request, ([3], [13]), computed=32, scheduled=20))
    assert third.push_send_requests[request.request_id].num_scheduled_tokens == 16
    assert first.push_send_requests[request.request_id].local_block_ids == ((1,), (11,))
    assert not scheduler.build_connector_meta(step(request, None, computed=48, scheduled=1)).push_send_requests


@pytest.mark.parametrize("num_speculative_blocks", [0, 2])
def test_producer_mamba_excludes_speculative_tail(producer_scheduler, num_speculative_blocks):
    producer_scheduler.kv_cache_groups[1] = make_group(
        make_mamba_spec(), MambaManager.config(num_speculative_blocks=num_speculative_blocks)
    )
    request = prefill_request()
    blocks = ([1, 2, 3], [10, 11, 12])
    allocate(producer_scheduler, request, blocks)
    meta = producer_scheduler.build_connector_meta(step(request, blocks, scheduled=48))
    state_blocks = meta.push_send_requests[request.request_id].local_block_ids[1]
    assert state_blocks == ((10,) if num_speculative_blocks else (10, 11, 12))
    # Preserve the allocator's complete table for subsequent scheduling.
    assert producer_scheduler._reqs_need_send_layerwise[request.request_id][1] == blocks


def test_prefix_hit_publishes_cached_prefix_and_new_token_range(producer_scheduler):
    request = prefill_request()
    allocate(producer_scheduler, request, ([1, 2, 3], [11, 12, 13]))
    output = step(request, ([1, 2, 3], [11, 12, 13]))
    output.scheduled_new_reqs[0].num_computed_tokens = 32
    chunk = producer_scheduler.build_connector_meta(output).push_send_requests[request.request_id]
    assert (chunk.num_computed_tokens, chunk.num_scheduled_tokens) == (32, 16)
    assert chunk.local_block_ids == ((1, 2, 3), (11, 12, 13))


@pytest.mark.parametrize("delay_free", [False, True])
@pytest.mark.parametrize("aborted", [False, True])
def test_producer_release_after_dispatch(producer_scheduler, aborted, delay_free):
    scheduler = producer_scheduler
    scheduler.delay_free = delay_free
    request = prefill_request()
    allocate(scheduler, request)
    scheduler.build_connector_meta(step(request, ([1], [11])))
    if aborted:
        request.status = RequestStatus.FINISHED_ABORTED
    assert scheduler.request_finished(request, ([1], [11])) == (delay_free or aborted, None)
    terminal_step = step(request, None, computed=16, scheduled=0)
    meta = scheduler.build_connector_meta(terminal_step)
    assert set(meta.requests_to_send) == {request.request_id}
    assert terminal_step.has_sync_kv_loads
    assert set(meta.push_aborted_requests) == ({request.request_id} if aborted else set())
    assert not meta.push_send_requests
    assert not scheduler.build_connector_meta(terminal_step).requests_to_send
    if not delay_free and not aborted:
        assert not scheduler._reqs_need_send
        assert not scheduler._reqs_sent_to_worker
        assert not scheduler._reqs_need_send_layerwise
        output = SimpleNamespace(finished_sending={"sibling"})
        scheduler.update_connector_output(output)
        assert output.finished_sending == {"sibling"}
        return
    output = SimpleNamespace(finished_sending={request.request_id}, finished_recving=None)
    scheduler.update_connector_output(output)
    assert output.finished_sending == {request.request_id}
    assert not scheduler._reqs_need_send
    assert not scheduler._reqs_need_send_layerwise
    if delay_free:
        # A duplicate completion cannot cause core to free an already-freed request.
        scheduler.update_connector_output(output)
        assert not output.finished_sending


@pytest.mark.parametrize("allocated", [False, True])
def test_abort_before_dispatch_preserves_routing_without_pinning_blocks(producer_scheduler, allocated):
    request = prefill_request()
    if allocated:
        allocate(producer_scheduler, request)
    request.status = RequestStatus.FINISHED_ABORTED
    assert producer_scheduler.request_finished(request, ([1], [11]) if allocated else ([], [])) == (False, None)
    assert not producer_scheduler._reqs_need_send_layerwise
    output = step(request, scheduled=0)
    output.num_scheduled_tokens = {}
    meta = producer_scheduler.build_connector_meta(output)
    assert output.has_sync_kv_loads
    assert not meta.push_send_requests
    assert meta.push_aborted_requests[request.request_id] == dict(
        remote_request_id="d-request-123",
        remote_engine_id="d",
        remote_worker_addresses=((0, 0, 0, "tcp://127.0.0.1:9001"),),
    )


@pytest.mark.parametrize("external_tokens", [0, 16])
@pytest.mark.parametrize("num_requests", [2, 512])
def test_metaserver_dispatch_is_concurrent_and_snapshots_blocks(scheduler, external_tokens, num_requests, metaserver):
    scheduler.dcp_size = 1
    scheduler.set_xfer_handshake_metadata_from_workers(workers())
    entered = [threading.Event() for _ in range(num_requests)]
    release = asyncio.Event()
    messages = []

    async def handle(http_request):
        message = json.loads(http_request.content)
        messages.append(message)
        entered[int(message["request_id"].rsplit("-", 1)[1])].set()
        # The first request may wait for 511 more submissions on a busy runner.
        # The test bounds the wait for entry below and releases all handlers in finally.
        await release.wait()
        return httpx.Response(200, json={"status": "ok"})

    scheduler.metaserver_client = metaserver(handle)
    try:
        for i in range(num_requests):
            request = SimpleNamespace(
                request_id=f"cmpl-parent-{i}-12345678",
                num_prompt_tokens=32,
                kv_transfer_params={
                    "do_remote_prefill": True,
                    "metaserver": "http://proxy/v1/metaserver",
                    "num_computed_tokens": 16,
                },
            )
            blocks = ([1, 2], [3, 4])
            scheduler.update_state_after_alloc(
                request, SimpleNamespace(get_block_ids=lambda blocks=blocks: blocks), external_tokens
            )
            blocks[0][0] = 99
        assert all(event.wait(3) for event in entered)
        # All HTTP calls are waiting, while scheduler metadata can still progress.
        output = SimpleNamespace()
        meta = scheduler.build_connector_meta(output)
        assert not meta.push_failed_requests
        assert len(meta.push_requests) == (num_requests if external_tokens else 0)
        assert {message["request_id"] for message in messages} == {f"cmpl-parent-{i}" for i in range(num_requests)}
        for message in messages:
            assert message["remote_block_ids"] == ([[1, 2], [3, 4]] if external_tokens else [[1], [3]])
            assert message["remote_request_id"] == message["request_id"] + "-12345678"
            assert len(message["remote_worker_addresses"]) == 8
            assert message["remote_num_external_tokens"] == external_tokens
            assert message["remote_num_computed_tokens"] == 16
    finally:
        scheduler.metaserver_client._loop.call_soon_threadsafe(release.set)
        scheduler.metaserver_client.shutdown()
    assert scheduler.metaserver_client.client.is_closed
    assert not scheduler.metaserver_client._thread.is_alive()
    assert not scheduler.metaserver_client._tasks
    assert not scheduler.metaserver_client.get_failed_requests()


@pytest.mark.parametrize("failure", ["connect", "response", "read_timeout"])
def test_metaserver_failure_is_propagated_without_redispatch(scheduler, failure, metaserver):
    calls = []

    def handle(request):
        calls.append(request)
        if failure == "connect":
            raise httpx.ConnectError("unreachable", request=request)
        if failure == "read_timeout":
            raise httpx.ReadTimeout("P may already be running", request=request)
        return httpx.Response(502)

    scheduler.metaserver_client = metaserver(handle)
    scheduler.metaserver_client.submit("request", "http://proxy/v1/metaserver", {})
    scheduler.metaserver_client.shutdown()
    assert len(calls) == (3 if failure == "connect" else 1)
    # The next metadata-only step carries failures; other scheduler hooks
    # neither raise nor consume the result before the worker can see it.
    scheduler.update_connector_output(SimpleNamespace(finished_recving=set()))
    scheduler.update_state_after_alloc(SimpleNamespace(kv_transfer_params=None), None, 0)
    meta = scheduler.build_connector_meta(SimpleNamespace())
    assert meta.push_failed_requests == {"request": failure == "connect"}
    assert not scheduler.build_connector_meta(SimpleNamespace()).push_failed_requests


def test_d_full_prefix_hit_needs_no_p_transfer(producer_scheduler):
    request = prefill_request()
    request.kv_transfer_params["remote_num_external_tokens"] = 0
    allocate(producer_scheduler, request)
    assert not producer_scheduler.build_connector_meta(step(request)).push_send_requests
    assert producer_scheduler.request_finished(request, ([1],)) == (False, None)


@pytest.mark.parametrize("initial_flag", [False, True])
def test_push_load_order_covers_chunks_pending_sends_and_idle(producer_scheduler, initial_flag):
    scheduler = producer_scheduler
    request = prefill_request()
    idle = step(request, scheduled=0)
    idle.scheduled_new_reqs = []
    idle.num_scheduled_tokens = {}
    idle.has_sync_kv_loads = initial_flag
    scheduler.build_connector_meta(idle)
    assert idle.has_sync_kv_loads is initial_flag

    allocate(scheduler, request)
    for computed in (0, 16):
        output = step(request, computed=computed)
        scheduler.build_connector_meta(output)
        assert output.has_sync_kv_loads

    request.status = RequestStatus.FINISHED_ABORTED
    assert scheduler.request_finished(request, ([1], [11]))[0]
    for _ in range(2):
        idle.has_sync_kv_loads = False
        scheduler.build_connector_meta(idle)
        assert idle.has_sync_kv_loads  # Includes steps after the finish notice was consumed.

    scheduler.update_connector_output(SimpleNamespace(finished_sending={request.request_id}))
    idle.has_sync_kv_loads = False
    scheduler.build_connector_meta(idle)
    assert not idle.has_sync_kv_loads


@pytest.mark.parametrize("use_replayssm", [False, True])
def test_metaserver_mamba_blocks_exclude_only_speculative_tail(scheduler, use_replayssm, metaserver):
    # RecoverSSM stores the verify window in one state page.
    num_speculative_blocks = 0 if use_replayssm else 2
    scheduler.kv_cache_groups[1] = make_group(
        make_mamba_spec(), MambaManager.config(num_speculative_blocks=num_speculative_blocks)
    )
    scheduler.dcp_size = 1
    scheduler._metadata_thread = Mock(error=None)
    messages = []

    def handle(request):
        messages.append(json.loads(request.content))
        return httpx.Response(200)

    scheduler.metaserver_client = metaserver(handle)
    request = SimpleNamespace(
        request_id="cmpl-test-12345678",
        num_prompt_tokens=32,
        kv_transfer_params={
            "do_remote_prefill": True,
            "num_computed_tokens": 0,
            "metaserver": "http://proxy/v1/metaserver",
        },
    )
    blocks = ([1, 2], [10, 11, 12])
    scheduler.update_state_after_alloc(request, SimpleNamespace(get_block_ids=lambda: blocks), 32)
    scheduler.metaserver_client.shutdown()
    assert messages[0]["remote_block_ids"] == [[1, 2], [10, 11, 12] if use_replayssm else [10]]
    assert "remote_num_speculative_tokens" not in messages[0]
    assert blocks == ([1, 2], [10, 11, 12])
    assert scheduler.build_connector_meta(None).push_requests[request.request_id].local_block_ids == (
        (1, 2),
        (10, 11, 12),
    )


@pytest.mark.parametrize("url", [None, "ftp://proxy/metaserver", "http://proxy:bad"])
def test_invalid_metaserver_url_fails_before_http(scheduler, metaserver, url):
    handler = Mock(return_value=httpx.Response(200))
    scheduler.metaserver_client = metaserver(handler)
    scheduler.metaserver_client.submit("d-request", url, {})
    assert scheduler.build_connector_meta(None).push_failed_requests == {"d-request": True}
    handler.assert_not_called()


@pytest.mark.parametrize("closed", [False, True])
def test_metaserver_submission_rejection_does_not_publish_metadata(scheduler, metaserver, monkeypatch, closed):
    handler = Mock(return_value=httpx.Response(200))
    scheduler.metaserver_client = metaserver(handler)
    if closed:
        scheduler.metaserver_client.shutdown()
    with monkeypatch.context() as patch:
        if not closed:
            patch.setattr(
                scheduler.metaserver_client._loop, "call_soon_threadsafe", Mock(side_effect=RuntimeError("closed"))
            )
        scheduler.metaserver_client.submit("d-request", "http://proxy/v1/metaserver", {})
    handler.assert_not_called()
    assert scheduler.build_connector_meta(None).push_failed_requests == {"d-request": True}


def test_scheduler_shutdown_stops_metadata_even_if_client_cleanup_fails(scheduler):
    scheduler.metaserver_client = Mock()
    scheduler.metaserver_client.shutdown.side_effect = RuntimeError("client cleanup failed")
    thread = Mock()
    scheduler._metadata_thread = thread
    with pytest.raises(RuntimeError, match="client cleanup failed"):
        scheduler.shutdown()
    thread.shutdown.assert_called_once_with()
    assert scheduler.metaserver_client is None
    assert scheduler._metadata_thread is None


@pytest.mark.parametrize("cp", [1, 4])
def test_swa_destination_table_ends_before_replayed_token(scheduler, cp):
    scheduler.dcp_size = cp
    scheduler.group_block_size = [16]
    scheduler.kv_cache_groups = [make_group(make_attention_spec(), SlidingWindowManager.config(sliding_window=16))]
    scheduler.metaserver_client = Mock()
    # The replay token starts a new page; publishing it would shift the suffix.
    request = SimpleNamespace(
        request_id="cmpl-test-12345678",
        num_prompt_tokens=129,
        kv_transfer_params={"do_remote_prefill": True, "num_computed_tokens": 16},
    )
    scheduler.update_state_after_alloc(request, SimpleNamespace(get_block_ids=lambda: ([0] * 7 + [108, 109],)), 112)
    message = scheduler.metaserver_client.submit.call_args.args[2]
    # Window clipping preserves the boundary null page for the worker to skip.
    assert message["remote_block_ids"] == ((0, 108),)
    assert message["remote_num_computed_tokens"] + message["remote_num_external_tokens"] == 128
