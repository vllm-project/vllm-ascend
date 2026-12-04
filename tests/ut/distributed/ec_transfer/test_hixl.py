# SPDX-License-Identifier: Apache-2.0
"""ECCPU HIXL contracts using a controllable native service and real host bytes."""

import ctypes
import socket
import threading
import time
from dataclasses import dataclass
from enum import IntEnum

import msgspec
import pytest
import torch
import zmq
from pydantic import ValidationError
from vllm.distributed.ec_transfer.ec_connector.cpu import protocol, session, utils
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
        self.next = 0
        self.registrations = set()
        self.connected = set()
        self.finalized = False
        self.query_count = 0
        self.error = None
        self.register_error = False

    def initialize(self, endpoint, options):
        return 0

    def register_mem(self, desc, kind):
        if self.register_error:
            return API.FAILED, None
        assert kind == MemType.MEM_HOST
        self.registrations.add(desc.addr)
        return 0, desc.addr

    def deregister_mem(self, handle):
        assert not any(state == Status.WAITING for _, state in self.pending.values())
        self.registrations.remove(handle)
        return 0

    def connect(self, endpoint):
        assert endpoint not in self.connected
        self.connected.add(endpoint)
        return 0

    def disconnect(self, endpoint):
        self.connected.remove(endpoint)
        return 0

    def transfer_async(self, endpoint, op, segments):
        assert endpoint in self.connected and op == Op.READ
        self.next += 1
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
        self.context_error = False

    def activate(self):
        if self.context_error:
            raise RuntimeError("context unavailable")


def endpoint():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return f"127.0.0.1:{sock.getsockname()[1]}"


def make_transport(name="agent", runtime=None, address=None):
    region = torch.zeros(32, dtype=torch.uint8)
    cfg = config.HixlECConfig(endpoint=address or endpoint(), device=0)
    runtime = runtime or Runtime()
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
    cr.context_error = False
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


@pytest.mark.parametrize(
    "local,remote",
    [([-1], [0]), ([8], [0]), ([0], [8]), ([True], [0]), ([0], []), ([0, 0], [0, 1])],
)
def test_invalid_indices(pair, local, remote):
    _, c, runtime, _, _, peer = pair
    with pytest.raises(ValueError):
        c.post_read(local, peer, remote, b"bad")
    assert not runtime.engine.pending


def test_empty_read(pair):
    p, c, runtime, _, _, peer = pair
    h = c.post_read([], peer, [], b"empty")
    assert c.check_xfer_state(h) == "DONE"
    assert not runtime.engine.pending
    assert notifications(p, c) == [b"empty"]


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


@pytest.mark.parametrize("context_error", [False, True])
def test_unknown_query_quarantine_with_real_session_and_cache(pair, context_error):
    _, c, runtime, _, _, peer = pair
    blocks = cache.EmbeddingCache(1)
    entry = blocks.alloc("hash", 1)
    xfer = session.ConsumerXfer("hash", list(entry.block_ids), ("host", 1), 0, c, "session")
    ack = protocol.XferAck("hash", protocol.XferStatus.OK, src_block_indices=[0])
    assert xfer.handle_ack(ack, peer)
    handle = xfer.transfer_handle
    runtime.context_error = context_error
    runtime.engine.error = None if context_error else 103902
    assert xfer.poll(xfer.deadline + 1) == session.XferState.QUARANTINED
    assert xfer.poll(xfer.deadline + 1) == session.XferState.QUARANTINED
    assert blocks.alloc("replacement", 1) is None
    assert blocks.has_held_entries()
    assert not blocks.get("hash").ready
    runtime.context_error = False
    runtime.engine.error = None
    runtime.engine.complete(handle.native)
    assert xfer.poll(time.monotonic()) == session.XferState.SETTLED
    blocks.discard("hash")
    assert blocks.alloc("replacement", 1) is not None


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


def test_shutdown_preserves_unreleased_mapping(pair):
    _, c, runtime, _, dst, peer = pair
    h = c.post_read([0], peer, [1], b"late")
    c.deregister()
    assert c.region_in_use() and dst.data_ptr() in runtime.engine.registrations
    runtime.engine.complete(h.native)


def test_partial_initialization_cleanup():
    runtime = Runtime()
    runtime.engine.register_error = True
    with pytest.raises(RuntimeError, match="register host"):
        make_transport(runtime=runtime)
    assert runtime.engine.finalized
    assert not runtime.engine.registrations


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


def test_bad_metadata(pair):
    p, c, _, _, _, _ = pair
    meta = msgspec.msgpack.decode(p.get_agent_metadata(), type=backend._Metadata)
    for key, value in (("version", 99), ("size", 31), ("base", -4), ("block", 8)):
        original = getattr(meta, key)
        setattr(meta, key, value)
        with pytest.raises(ValueError):
            c.add_remote_peer(msgspec.msgpack.encode(meta), p.get_mem_descriptor())
        setattr(meta, key, original)
    with pytest.raises(ValueError, match="descriptor"):
        c.add_remote_peer(p.get_agent_metadata(), utils.serialize_mem_descriptor([(1, 4, 0)]))


def test_scheduler_thread_ownership(pair):
    _, c, _, _, _, _ = pair
    errors = []

    def wrong_thread():
        try:
            c.get_new_notifs()
        except RuntimeError as error:
            errors.append(str(error))

    thread = threading.Thread(target=wrong_thread)
    thread.start()
    thread.join()
    assert errors and "scheduler thread" in errors[0]


@pytest.mark.parametrize(
    "values",
    [
        {"endpoint": "bad", "device": 0},
        {"endpoint": "host:3", "device": -1},
        {"endpoint": "host:3", "device": 0, "typo": 1},
    ],
)
def test_config_validation(values):
    class Config:
        def __init__(self):
            self.additional_config = {"ec_hixl": values}

    with pytest.raises((ValueError, ValidationError)):
        config.HixlECConfig.from_vllm_config(Config())


def test_notification_failure_uses_upstream_lease_fallback(pair):
    p, c, runtime, _, _, peer = pair
    h = c.post_read([0], peer, [0], b"retry")
    # A failed notification uses the upstream pin lease; no custom retry loop.
    real_socket = h.peer.socket

    class Unavailable:
        def send(self, *args, **kwargs):
            raise zmq.Again()

    h.peer.socket = Unavailable()
    runtime.engine.complete(h.native)
    assert c.check_xfer_state(h) == "DONE"
    assert h.notified
    assert not p.get_new_notifs()
    h.peer.socket = real_socket
    assert c.check_xfer_state(h) == "DONE"
    c.release_xfer_handle(h)
    assert h not in c._transfers
    assert not p.get_new_notifs()
    assert runtime.engine.query_count == 1


def test_multiple_handles_peer_removal_waits_for_all(pair):
    _, c, runtime, _, _, peer = pair
    first = c.post_read([0], peer, [0], b"a")
    second = c.post_read([1], peer, [1], b"b")
    c.remove_remote_peer(peer)
    runtime.engine.complete(first.native)
    c.release_xfer_handle(first)
    assert runtime.engine.connected
    assert c.xfer_in_flight(second)
    runtime.engine.complete(second.native)
    c.release_xfer_handle(second)
    assert not runtime.engine.connected


def test_initialization_failure_finalizes_partial_engine():
    class BrokenEngine(Engine):
        def initialize(self, endpoint, options):
            return API.FAILED

    runtime = Runtime()
    runtime.engine = BrokenEngine()
    with pytest.raises(RuntimeError, match="initialize"):
        make_transport(runtime=runtime)
    assert runtime.engine.finalized


def test_failed_notification_does_not_hold_completed_record(pair):
    _, c, runtime, _, _, peer = pair
    h = c.post_read([0], peer, [0], b"undeliverable")
    real_socket = h.peer.socket

    class Unavailable:
        def send(self, *args, **kwargs):
            raise zmq.Again()

    h.peer.socket = Unavailable()
    runtime.engine.complete(h.native)
    assert c.check_xfer_state(h) == "DONE"
    c.release_xfer_handle(h)
    assert h not in c._transfers
    h.peer.socket = real_socket


def test_exported_source_shutdown_retains_registration(pair):
    p, _, _, src, _, _ = pair
    p.deregister()
    assert p.region_in_use()
    assert src.data_ptr() in p._runtime.engine.registrations
    assert not p._runtime.engine.finalized


def test_unpublished_region_shutdown_cleans_registration():
    transport, runtime, _ = make_transport()
    transport.deregister()
    transport.deregister()
    assert not transport.region_in_use()
    assert runtime.engine.finalized and not runtime.engine.registrations


def test_unsupported_timeout_is_not_dma_cancellation(pair):
    _, c, runtime, _, _, peer = pair
    h = c.post_read([0], peer, [0], b"timeout")
    segments, _ = runtime.engine.pending[h.native]
    runtime.engine.pending[h.native] = segments, Status.TIMEOUT
    assert c.check_xfer_state(h) == "PROC"
    c.release_xfer_handle(h)
    assert c.xfer_in_flight(h)
    # One uncertain request must not change admission policy for unrelated
    # requests. The upstream cache/session still owns its destination blocks.
    other = c.post_read([1], peer, [1], b"independent")
    runtime.engine.complete(other.native)
    assert c.check_xfer_state(other) == "DONE"
    runtime.engine.complete(h.native)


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


def test_valid_typed_config():
    class Config:
        def __init__(self):
            self.additional_config = {"ec_hixl": {"endpoint": "host:24000", "device": 1}}

    parsed = config.HixlECConfig.from_vllm_config(Config())
    assert parsed.device == 1 and parsed.options == {} and parsed.endpoint == "host:24000"


def test_disconnect_failure_during_shutdown_keeps_mapping(pair):
    _, c, runtime, _, dst, peer = pair
    h = c.post_read([0], peer, [0], b"read")
    c.remove_remote_peer(peer)
    runtime.engine.complete(h.native)
    disconnect = runtime.engine.disconnect

    def failure(endpoint):
        return API.FAILED

    runtime.engine.disconnect = failure
    c.deregister()
    assert c.region_in_use()
    assert dst.data_ptr() in runtime.engine.registrations
    assert not runtime.engine.finalized
    runtime.engine.disconnect = disconnect


def test_transient_query_error_recovers_to_native_result(pair):
    p, c, runtime, _, _, peer = pair
    h = c.post_read([0], peer, [0], b"uncertain")
    runtime.engine.error = 103902
    assert c.check_xfer_state(h) == "PROC"
    runtime.engine.error = None
    runtime.engine.complete(h.native)
    assert c.check_xfer_state(h) == "DONE"
    c.release_xfer_handle(h)
    assert not c.xfer_in_flight(h)
    assert notifications(p, c) == [b"uncertain"]
