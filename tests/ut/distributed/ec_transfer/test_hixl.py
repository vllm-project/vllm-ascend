# SPDX-License-Identifier: Apache-2.0
"""ECCPU HIXL contracts using a controllable native service and real host bytes."""

import ctypes
import socket
import time
from dataclasses import dataclass
from enum import IntEnum

import msgspec
import pytest
import torch
import zmq
from vllm.distributed.ec_transfer.ec_connector.cpu import protocol, session
from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler import embedding_cache as cache

from vllm_ascend import ascend_config as config
from vllm_ascend.distributed.ec_transfer.ec_connector.cpu import hixl as backend


class Status(IntEnum):
    WAITING = 0
    COMPLETED = 1
    TIMEOUT = 2
    FAILED = 3


@dataclass
class Descriptor:
    local_addr: int
    remote_addr: int
    len: int


@dataclass
class MemDesc:
    addr: int
    len: int


class MemType(IntEnum):
    MEM_HOST = 1


class Op(IntEnum):
    READ = 0


class API:
    SUCCESS = 0
    FAILED = 503900
    TransferStatus = Status
    TransferOp = Op
    TransferOpDesc = Descriptor
    MemDesc = MemDesc
    MemType = MemType


class Engine:
    """Controllable native service: byte copy happens only on complete()."""

    def __init__(self):
        self.pending = {}
        self.consumed = set()
        self.request_peers = {}
        self.disconnect_error = False
        self.next = 0
        self.registrations = set()
        self.connected = set()
        self.finalized = False
        self.query_count = 0
        self.error = None
        self.deregister_error = False

    def initialize(self, endpoint, options):
        self.endpoint = endpoint
        return 0

    def register_mem(self, desc, kind):
        assert kind == MemType.MEM_HOST
        self.registrations.add(desc.addr)
        return 0, desc.addr

    def deregister_mem(self, handle):
        if self.deregister_error:
            return API.FAILED
        assert not any(state == Status.WAITING for _, state in self.pending.values())
        self.registrations.remove(handle)
        return 0

    def connect(self, endpoint):
        assert endpoint not in self.connected
        self.connected.add(endpoint)
        return 0

    def disconnect(self, endpoint):
        if self.disconnect_error:
            return API.FAILED
        self.connected.remove(endpoint)
        for handle, peer in list(self.request_peers.items()):
            if peer == endpoint:
                self.pending.pop(handle, None)
                self.consumed.add(handle)
                del self.request_peers[handle]
        return 0

    def transfer_async(self, endpoint, op, segments):
        assert endpoint in self.connected and op == Op.READ
        self.next += 1
        self.request_peers[self.next] = endpoint
        self.pending[self.next] = segments, Status.WAITING
        return 0, self.next

    def complete(self, handle, failed=False):
        segments, _ = self.pending[handle]
        if not failed:
            for segment in segments:
                ctypes.memmove(segment.local_addr, segment.remote_addr, segment.len)
        self.pending[handle] = segments, Status.FAILED if failed else Status.COMPLETED

    def get_transfer_status(self, handle):
        assert handle not in self.consumed, "native terminal queried twice"
        self.query_count += 1
        if isinstance(self.error, Exception):
            raise self.error
        if self.error:
            return self.error, Status.WAITING
        _, state = self.pending[handle]
        if state in (Status.COMPLETED, Status.FAILED):
            self.consumed.add(handle)
        return API.FAILED if state == Status.FAILED else 0, state

    def finalize(self):
        self.finalized = True


class Runtime:
    def __init__(self):
        self.api = API
        self.engine = Engine()

    def activate(self):
        pass


def endpoint():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return f"127.0.0.1:{sock.getsockname()[1]}"


def make_transport(name):
    region = torch.zeros(32, dtype=torch.uint8)
    cfg = config.HixlECConfig(endpoint=endpoint(), device=0)
    runtime = Runtime()
    return (
        backend.HixlDataTransport(name, region, 4, cfg, runtime=runtime),
        runtime,
        region,
    )


@pytest.fixture
def pair():
    producer, _pr, src = make_transport("producer")
    consumer, cr, dst = make_transport("consumer")
    src.copy_(torch.arange(32, dtype=torch.uint8))
    peer = consumer.add_remote_peer(producer.get_agent_metadata(), producer.get_mem_descriptor())
    assert consumer._peers[peer].socket.poll(timeout=2000, flags=zmq.POLLOUT)
    yield producer, consumer, cr, src, dst, peer
    for handle in list(cr.engine.pending):
        cr.engine.complete(handle)
    cr.engine.error = None
    consumer.deregister()
    producer.deregister()


def notifications(producer, consumer):
    deadline = time.monotonic() + 2
    messages = []
    while time.monotonic() < deadline:
        consumer.get_new_notifs()
        messages.extend(producer.get_new_notifs().get("hixl", []))
        if messages:
            break
    return messages


def test_mapping_merge_terminal_and_notification(pair):
    p, c, runtime, src, dst, peer = pair
    h = c.post_read([1, 2, 6, 0], peer, [3, 4, 1, 3], b"session:hash")
    segments, _ = runtime.engine.pending[h.native]
    assert [s.len for s in segments] == [8, 4, 4]
    assert c.check_xfer_state(h) == "PROC"
    assert not p.get_new_notifs()
    assert dst.count_nonzero() == 0
    runtime.engine.complete(h.native)
    assert c.check_xfer_state(h) == "DONE"
    for local, remote in zip([1, 2, 6, 0], [3, 4, 1, 3]):
        assert torch.equal(dst[local * 4 : local * 4 + 4], src[remote * 4 : remote * 4 + 4])
    before = runtime.engine.query_count
    for _ in range(3):
        assert c.check_xfer_state(h) == "DONE"
        c.release_xfer_handle(h)
        assert not c.xfer_in_flight(h)
    assert runtime.engine.query_count == before
    assert notifications(p, c) == [b"session:hash"]
    assert not p.get_new_notifs()


def test_batch_release_keeps_active_dma_without_repeated_scans(pair, monkeypatch):
    _, c, runtime, _, _, peer = pair
    completed = []
    for _ in range(32):
        handle = c.post_read([0], peer, [0], b"completed")
        runtime.engine.complete(handle.native)
        assert c.check_xfer_state(handle) == "DONE"
        completed.append(handle)
    active = c.post_read([1], peer, [1], b"active")
    polls = []
    poll = c._poll

    def counted_poll(handle):
        polls.append(handle)
        return poll(handle)

    monkeypatch.setattr(c, "_poll", counted_poll)
    queries = runtime.engine.query_count
    for handle in completed:
        c.release_xfer_handle(handle)
    assert len(polls) <= len(completed)
    assert runtime.engine.query_count == queries
    assert len(c._transfers) == 1
    assert active in c._transfers
    c.release_xfer_handle(active)
    assert active in c._transfers
    assert c.xfer_in_flight(active)
    c.deregister()
    assert c.region_in_use()
    assert runtime.engine.registrations
    runtime.engine.complete(active.native)
    c.get_new_notifs()
    assert not c._transfers
    c.deregister()
    assert not c.region_in_use()
    assert not runtime.engine.registrations


def test_failed_consumed_terminal(pair):
    p, c, runtime, _, _, peer = pair
    h = c.post_read([0], peer, [0], b"never")
    runtime.engine.complete(h.native, failed=True)
    for _ in range(3):
        assert c.check_xfer_state(h).startswith("ERR")
        c.release_xfer_handle(h)
    assert runtime.engine.query_count == 1
    assert not c.xfer_in_flight(h)
    assert not p.get_new_notifs()


@pytest.mark.parametrize("disconnect_error", [False, True])
def test_query_failure_disconnects_before_upstream_cleanup(pair, disconnect_error):
    p, c, runtime, _, dst, peer = pair
    blocks = cache.EmbeddingCache(1)
    entry = blocks.alloc("hash", 1)
    xfer = session.ConsumerXfer("hash", list(entry.block_ids), ("host", 1), 0, c, "session")
    ack = protocol.XferAck("hash", protocol.XferStatus.OK, src_block_indices=[0])
    assert xfer.handle_ack(ack, peer)
    other = c.post_read([1], peer, [1], b"never notify")
    runtime.engine.error = RuntimeError("query failed") if disconnect_error else 103902
    runtime.engine.disconnect_error = disconnect_error
    if disconnect_error:
        assert xfer.poll(xfer.deadline + 1) == session.XferState.QUARANTINED
        assert blocks.alloc("replacement", 1) is None
        assert blocks.has_held_entries()
        assert not blocks.get("hash").ready
        assert c.xfer_in_flight(other)
        assert runtime.engine.pending
        # A later successful disconnect must also settle quarantined requests.
        runtime.engine.disconnect_error = False
        assert xfer.poll(time.monotonic()) == session.XferState.SETTLED
    else:
        assert xfer.poll(time.monotonic()) == session.XferState.READ_FAILED
        assert xfer.transfer_handle is None
    assert not runtime.engine.pending
    assert c.check_xfer_state(other).startswith("ERR")
    assert not c.xfer_in_flight(other)
    c.release_xfer_handle(other)
    assert not runtime.engine.connected
    assert dst.count_nonzero() == 0
    assert not p.get_new_notifs()
    blocks.discard("hash")
    assert blocks.alloc("replacement", 1) is not None
    # Upstream may reuse its cached peer identity on the next request.
    runtime.engine.error = None
    retry = c.post_read([0], peer, [0], b"retry")
    runtime.engine.complete(retry.native)
    assert c.check_xfer_state(retry) == "DONE"
    c.release_xfer_handle(retry)
    assert notifications(p, c) == [b"retry"]


def test_release_and_shutdown_preserve_active_mapping(pair):
    _, c, runtime, _, dst, peer = pair
    h = c.post_read([0], peer, [1], b"complete later")
    c.release_xfer_handle(h)
    c.release_xfer_handle(h)
    assert c.xfer_in_flight(h)
    c.deregister()
    assert c.region_in_use()
    assert dst.data_ptr() in runtime.engine.registrations
    assert not runtime.engine.finalized
    runtime.engine.complete(h.native)
    assert not c.xfer_in_flight(h)
    c.deregister()
    assert not runtime.engine.registrations
    assert runtime.engine.finalized
    assert not c.region_in_use()
    assert c not in backend._RETAINED


def test_peer_restart_generation_and_inflight(pair):
    p, c, runtime, _, _, peer = pair
    h = c.post_read([0], peer, [0], b"old")
    meta = msgspec.msgpack.decode(p.get_agent_metadata(), type=backend._Metadata)
    meta.agent += "restart"
    with pytest.raises(RuntimeError, match="restart"):
        c.add_remote_peer(msgspec.msgpack.encode(meta), p.get_mem_descriptor())
    c.remove_remote_peer(peer)
    assert meta.endpoint in runtime.engine.connected
    runtime.engine.complete(h.native)
    c.release_xfer_handle(h)
    new_peer = c.add_remote_peer(msgspec.msgpack.encode(meta), p.get_mem_descriptor())
    assert new_peer != peer
    assert meta.endpoint in runtime.engine.connected
    with pytest.raises(KeyError):
        c.post_read([0], peer, [0], b"stale")


@pytest.mark.parametrize("deregister_error", [False, True])
def test_source_shutdown_cleans_after_consumers_disconnect(pair, deregister_error):
    p, c, runtime, _, _, peer = pair
    handle = c.post_read([0], peer, [0], b"session:source")
    runtime.engine.complete(handle.native)
    assert c.check_xfer_state(handle) == "DONE"
    c.release_xfer_handle(handle)
    assert notifications(p, c) == [b"session:source"]
    c.remove_remote_peer(peer)
    assert not runtime.engine.connected
    source_engine = p._runtime.engine
    source_engine.deregister_error = deregister_error
    p.deregister()
    assert p.region_in_use() == deregister_error
    assert bool(source_engine.registrations) == deregister_error
    assert source_engine.finalized != deregister_error
    source_engine.deregister_error = False
    p.deregister()
    assert not p.region_in_use()
    assert not source_engine.registrations
    assert source_engine.finalized


def test_runtime_sets_device_before_engine_and_restores_context(monkeypatch):
    import sys

    events = []

    class ACLRuntime:
        def set_device(self, device):
            events.append(("device", device))
            return 0

        def get_context(self):
            events.append(("context", 17))
            return 17, 0

        def set_context(self, context):
            events.append(("restore", context))
            return 0

    class ACL:
        rt = ACLRuntime()

    class SDK:
        def Hixl(self):
            events.append(("engine", None))
            return Engine()

    monkeypatch.setitem(sys.modules, "acl", ACL())
    monkeypatch.setitem(sys.modules, "hixl", SDK())
    runtime = backend._Runtime(2)
    runtime.activate()
    assert events == [("device", 2), ("context", 17), ("engine", None), ("restore", 17)]


def test_dp_ranks_initialize_and_advertise_distinct_endpoints():
    shared = config.HixlECConfig(endpoint="127.0.0.1:24000", device=0)
    transports = []
    try:
        for rank in range(2):
            local = shared.for_dp_rank(rank, 2)
            runtime = Runtime()
            transport = backend.HixlDataTransport(
                f"encoder_dp{rank}", torch.zeros(4, dtype=torch.uint8), 4, local, runtime=runtime
            )
            transports.append(transport)
            metadata = msgspec.msgpack.decode(transport.get_agent_metadata(), type=backend._Metadata)
            assert runtime.engine.endpoint == metadata.endpoint == f"127.0.0.1:{24000 + rank}"
        assert shared.endpoint == "127.0.0.1:24000"
        assert transports[0].add_remote_peer(transports[1].get_agent_metadata(), transports[1].get_mem_descriptor())
        with pytest.raises(ValueError, match="DP ranks"):
            config.HixlECConfig(endpoint="127.0.0.1:65535", device=0).for_dp_rank(0, 2)
    finally:
        for transport in transports:
            transport.deregister()
