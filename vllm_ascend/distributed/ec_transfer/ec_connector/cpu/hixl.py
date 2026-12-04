# SPDX-License-Identifier: Apache-2.0
"""Experimental registered-host READ backend. All calls belong to one thread.

Unknown native status is deliberately quarantined, never treated as cancelled.
The retained list is process-lifetime ownership of engines and mmap views whose
DMA could not be proven stopped. It must not be cleared during normal shutdown.
"""

import importlib
import threading
import uuid
from dataclasses import dataclass
from typing import Any

import msgspec
import zmq
from vllm.distributed.ec_transfer.ec_connector.cpu.data.base import DataTransport
from vllm.distributed.ec_transfer.ec_connector.cpu.utils import deserialize_mem_descriptor, serialize_mem_descriptor
from vllm.logger import logger

_RETAINED: list["HixlDataTransport"] = []
_PROTOCOL_VERSION = 1
_MAX_ADDRESS = 2**64


class _Metadata(msgspec.Struct, forbid_unknown_fields=True):
    version: int
    backend: str
    agent: str
    endpoint: str
    notify: str
    base: int
    size: int
    block: int


@dataclass(eq=False)
class _Peer:
    metadata: _Metadata
    socket: Any


@dataclass(eq=False)
class _Transfer:
    peer: _Peer
    native: Any
    message: bytes
    state: str = "PROC"
    released: bool = False
    notified: bool = False
    uncertain: bool = False


class _Runtime:
    """Use the installed official binding only; no guessed C++ ABI fallback."""

    def __init__(self, device):
        try:
            self.api = importlib.import_module("hixl")
            self.acl = importlib.import_module("acl")
        except ImportError as exc:
            raise RuntimeError("ec_transport=hixl requires official CANN hixl Python binding and acl") from exc
        if self.acl.rt.set_device(device) != 0:
            raise RuntimeError(f"aclrtSetDevice({device}) failed")
        self.context, status = self.acl.rt.get_context()
        if status != 0:
            raise RuntimeError("aclrtGetCurrentContext failed")
        self.engine = self.api.Hixl()

    def activate(self):
        if self.acl.rt.set_context(self.context) != 0:
            raise RuntimeError("Cannot restore HIXL scheduler ACL context")


class HixlDataTransport(DataTransport):
    def __init__(self, agent_name, region, block_size_bytes, config, *, runtime=None):
        if region.device.type != "cpu" or not region.is_contiguous():
            raise ValueError("HIXL EC requires a contiguous CPU region")
        size = region.numel() * region.element_size()
        if block_size_bytes <= 0 or size <= 0 or size % block_size_bytes:
            raise ValueError("region must contain whole nonempty blocks")
        self._owner = threading.get_ident()
        self._region = region
        self._base = region.data_ptr()
        self._size = size
        self._block = block_size_bytes
        self._peers = {}
        self._retired = []
        self._transfers = []
        self._closed = False
        self._retained = False
        self._exported = False
        self._registered = None
        self._initialized = False
        self._ctx = zmq.Context()
        self._pull = None
        self._runtime = None
        try:
            self._runtime = runtime if runtime is not None else _Runtime(config.device)
            self._runtime.activate()
            self._api = self._runtime.api
            self._engine = self._runtime.engine
            self._initialized = True  # Finalize even a partially failed Initialize.
            self._ok(self._engine.initialize(config.endpoint, config.options), "initialize")
            code, registration = self._engine.register_mem(
                self._api.MemDesc(self._base, size), self._api.MemType.MEM_HOST
            )
            self._ok(code, "register host mmap")
            self._registered = registration
            self._pull = self._ctx.socket(zmq.PULL)
            host = config.endpoint.rsplit(":", 1)[0]
            self._pull.bind(f"tcp://{host}:*")
            self._metadata = _Metadata(
                _PROTOCOL_VERSION,
                "hixl",
                f"{agent_name}:{uuid.uuid4().hex}",
                config.endpoint,
                self._pull.getsockopt_string(zmq.LAST_ENDPOINT),
                self._base,
                size,
                self._block,
            )
        except Exception:
            self.deregister()
            raise

    def _enter(self):
        if threading.get_ident() != self._owner:
            raise RuntimeError("HIXL EC transport used outside its scheduler thread")

    def _activate(self):
        if self._runtime is not None:
            self._runtime.activate()

    def _ok(self, status, operation):
        if status != self._api.SUCCESS:
            raise RuntimeError(f"HIXL {operation} failed: {status}")

    def get_agent_metadata(self):
        self._exported = True
        return msgspec.msgpack.encode(self._metadata)

    def get_mem_descriptor(self):
        return serialize_mem_descriptor([(self._base, self._block, 0)])

    def add_remote_peer(self, metadata, mem_descriptor):
        self._enter()
        if self._closed:
            raise RuntimeError("HIXL EC transport is closed")
        meta = msgspec.msgpack.decode(metadata, type=_Metadata)
        if (
            meta.version != _PROTOCOL_VERSION
            or meta.backend != "hixl"
            or not meta.agent
            or meta.block != self._block
            or meta.base <= 0
            or meta.size <= 0
            or meta.size % meta.block
            or meta.base + meta.size > _MAX_ADDRESS
            or not meta.notify.startswith("tcp://")
            or not meta.endpoint
        ):
            raise ValueError("incompatible HIXL EC metadata")
        if deserialize_mem_descriptor(mem_descriptor) != [(meta.base, meta.block, 0)]:
            raise ValueError("HIXL descriptor differs from registered layout")
        if meta.agent in self._peers:
            if self._peers[meta.agent].metadata != meta:
                raise ValueError("HIXL generation reused with different metadata")
            return meta.agent
        # A restarted process may bind the same engine endpoint. Do not attach
        # that endpoint while an old generation can still DMA into our region.
        self._reap()
        for old in [*self._peers.values(), *self._retired]:
            if old.metadata.endpoint == meta.endpoint:
                if self._busy(old):
                    raise RuntimeError("HIXL peer restart while old generation is in flight")
                self.remove_remote_peer(old.metadata.agent)
        self._activate()
        self._ok(self._engine.connect(meta.endpoint), "connect")
        sock = None
        try:
            sock = self._ctx.socket(zmq.PUSH)
            sock.setsockopt(zmq.IMMEDIATE, 1)
            sock.setsockopt(zmq.LINGER, 0)
            sock.connect(meta.notify)
        except Exception:
            if sock is not None:
                sock.close(0)
            self._ok(self._engine.disconnect(meta.endpoint), "disconnect after setup failure")
            raise
        self._peers[meta.agent] = _Peer(meta, sock)
        return meta.agent

    def _busy(self, peer):
        return any(h.peer is peer and h.state == "PROC" for h in self._transfers)

    def remove_remote_peer(self, agent_name):
        self._enter()
        peer = self._peers.pop(agent_name, None)
        if peer is not None:
            self._retired.append(peer)
        self._reap()

    def post_read(self, local_indices, agent_name, remote_indices, notif_msg):
        self._enter()
        if self._closed:
            raise RuntimeError("HIXL EC transport is closed")
        peer = self._peers[agent_name]
        if len(local_indices) != len(remote_indices):
            raise ValueError("local and remote block counts differ")
        for indices, count in (
            (local_indices, self._size // self._block),
            (remote_indices, peer.metadata.size // self._block),
        ):
            if any(type(i) is not int or i < 0 or i >= count for i in indices):
                raise ValueError("block index outside registered mmap")
        if len(set(local_indices)) != len(local_indices):
            raise ValueError("overlapping destination blocks are unsafe for async READ")
        segments = []
        for local, remote in zip(local_indices, remote_indices, strict=True):
            local = self._base + local * self._block
            remote = peer.metadata.base + remote * self._block
            if segments and segments[-1][0] + segments[-1][2] == local and segments[-1][1] + segments[-1][2] == remote:
                a, b, length = segments[-1]
                segments[-1] = (a, b, length + self._block)
            else:
                segments.append((local, remote, self._block))
        request = None
        if segments:
            self._activate()
            code, request = self._engine.transfer_async(
                peer.metadata.endpoint, self._api.TransferOp.READ, [self._api.TransferOpDesc(*s) for s in segments]
            )
            self._ok(code, "submit READ")
        handle = _Transfer(peer, request, notif_msg, state="PROC" if segments else "DONE")
        self._transfers.append(handle)
        return handle

    def _poll(self, handle):
        if handle.state == "PROC":
            try:
                self._activate()
                code, status = self._engine.get_transfer_status(handle.native)
                # CANN reports a consumed FAILED request with FAILED as both
                # the return code and output state. Other API errors do not
                # prove that DMA stopped.
                if code == self._api.FAILED and status == self._api.TransferStatus.FAILED:
                    handle.state = "ERR: HIXL READ failed"
                elif code != self._api.SUCCESS:
                    self._ok(code, "query READ")
                elif status == self._api.TransferStatus.COMPLETED:
                    handle.state = "DONE"
                elif status == self._api.TransferStatus.FAILED:
                    handle.state = "ERR: HIXL READ failed"
                elif status != self._api.TransferStatus.WAITING:
                    raise RuntimeError(f"Unconfirmed HIXL DMA state: {status}")
            except Exception:
                if not handle.uncertain:
                    logger.exception("HIXL READ status uncertain; retaining blocks until DMA settles or process exits")
                handle.uncertain = True
                return
        if handle.state == "DONE" and not handle.notified:
            # Match upstream MoRI-IO: one nonblocking completion notification;
            # producer pin lease is the fallback when notification fails.
            handle.notified = True
            try:
                handle.peer.socket.send(handle.message, flags=zmq.NOBLOCK)
            except zmq.ZMQError:
                logger.warning("EC: completion notification not sent")

    def check_xfer_state(self, handle):
        self._enter()
        self._poll(handle)
        return handle.state

    def release_xfer_handle(self, handle):
        self._enter()
        handle.released = True
        self._reap()

    def xfer_in_flight(self, handle):
        self._enter()
        self._poll(handle)
        return handle.state == "PROC"

    def _reap(self):
        for handle in self._transfers:
            self._poll(handle)
        self._transfers = [h for h in self._transfers if not h.released or h.state == "PROC"]
        for peer in list(self._retired):
            if not self._busy(peer):
                self._activate()
                self._ok(self._engine.disconnect(peer.metadata.endpoint), "disconnect")
                peer.socket.close(0)
                self._retired.remove(peer)

    def get_new_notifs(self):
        self._enter()
        self._reap()
        messages = []
        while self._pull is not None:
            try:
                messages.append(self._pull.recv(flags=zmq.NOBLOCK))
            except zmq.Again:
                break
        return {"hixl": messages} if messages else {}

    def _retain(self):
        if not self._retained:
            _RETAINED.append(self)
            self._retained = True

    def deregister(self):
        try:
            self._enter()
            self._closed = True
            # Includes active handles, not just handles already released by caller.
            self._reap()
        except Exception:
            self._retain()
            logger.exception("HIXL shutdown could not establish quiescence; keeping mmap alive")
            return
        if any(h.state == "PROC" for h in self._transfers):
            self._retain()
            logger.error("HIXL shutdown retains engine and registered mmap: DMA may still be active")
            return
        # The producer protocol does not expose inbound HIXL request handles.
        # Once metadata has escaped, even an empty local request list cannot
        # prove that remote READs have stopped. Retain source registration on
        # shutdown rather than relying on a pin lease as DMA cancellation.
        if self._exported and self._registered is not None:
            self._retain()
            self._close_notifications()
            logger.warning("HIXL exported source mmap retained until process exit")
            return
        try:
            self._activate()
            for name in list(self._peers):
                self.remove_remote_peer(name)
            if self._registered is not None:
                self._ok(self._engine.deregister_mem(self._registered), "deregister mmap")
                self._registered = None
            if self._initialized:
                self._engine.finalize()
                self._initialized = False
        except Exception:
            self._retain()
            logger.exception("HIXL teardown incomplete; keeping mmap and engine alive")
            return
        self._close_notifications()

    def _close_notifications(self):
        for peer in [*self._peers.values(), *self._retired]:
            peer.socket.close(0)
        if self._pull is not None:
            self._pull.close(0)
            self._pull = None
        if not self._ctx.closed:
            self._ctx.term()

    def region_in_use(self):
        # Once shutdown was uncertain, keep the owner from unmapping even if
        # a later native status happens to settle. Cleanup needs an explicit
        # subsequent deregister, and process-lifetime retention is conservative.
        return self._retained
