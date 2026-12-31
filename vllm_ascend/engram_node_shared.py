# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent node-local immutable Engram tables.

The owner CLI does not import the model or initialize the NPU.
Consumers receive size-sealed memfds, register and then protect their mappings.
"""

import argparse
import array
import contextlib
import hashlib
import json
import mmap
import os
import posixpath
import select
import socket
import stat
import struct
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Iterable
from functools import cache
from math import prod
from pathlib import Path
from typing import NamedTuple

PROTOCOL_VERSION = 2
MAX_SOCKET_PATH_BYTES = 107  # Linux sockaddr_un.sun_path includes a terminating NUL.
# Copying a cold 189 GiB table can take about 40 minutes before any worker attaches.
OWNER_READY_TIMEOUT = 3600
ATTACH_TIMEOUT = 1800
RPC_TIMEOUT = 30
# Linux UAPI value on Ascend host architectures, including older Python builds.
SO_PEERPIDFD = getattr(socket, "SO_PEERPIDFD", 77)
COPY_BYTES = 16 * 1024 * 1024
MEMORY_BUDGET_FRACTION = 0.9
MAX_MESSAGE_BYTES = 1024 * 1024
INDEX_FILES = (
    "quant_model_weights.safetensors.index.json",
    "model.safetensors.index.json",
)


def validate_endpoint(endpoint: str) -> None:
    if (
        not endpoint.startswith("/")
        or "\0" in endpoint
        or len(os.fsencode(endpoint)) > MAX_SOCKET_PATH_BYTES
        or any(part in ("", ".", "..") for part in endpoint.split("/")[1:])
        or (":" in endpoint and endpoint.rsplit(":", 1)[1].isdigit())
    ):
        raise ValueError("Local Engram requires an absolute Unix socket path without aliases or a port")


def _publish_ready(endpoint: str, generation: str, fingerprint: str) -> None:
    # Publish a complete record once. Never substitute another owner under a running deployment.
    record = dict(endpoint=endpoint, generation=generation, fingerprint=fingerprint)
    with tempfile.NamedTemporaryFile(dir=Path(endpoint).parent) as staging:
        staging.write(json.dumps(record).encode())
        staging.flush()
        os.link(staging.name, endpoint + ".ready")


def _read_ready(endpoint: str) -> dict:
    record = json.loads(Path(endpoint + ".ready").read_bytes())
    if (
        not isinstance(record, dict)
        or record.get("endpoint") != endpoint
        or not all(isinstance(record.get(key), str) and record[key] for key in ("generation", "fingerprint"))
    ):
        raise ValueError("Invalid Engram owner ready record")
    return record


def _check_owner_alive(endpoint: str) -> None:
    try:
        with Path(endpoint + ".lock").open("rb") as owner_lock:
            import fcntl

            fcntl.flock(owner_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            error = owner_lock.read().decode(errors="replace")
    except (FileNotFoundError, BlockingIOError):
        return  # The owner has yet to start or still holds the lock.
    raise RuntimeError(f"Engram owner exited: {error or 'check the owner logs'}")


def _check_identity(record, generation, fingerprint, *, error=ValueError):
    if generation is not None and record.get("generation") != generation:
        raise error("Engram generation mismatch")
    if fingerprint is not None and record.get("fingerprint") != fingerprint:
        raise error("Engram checkpoint mismatch")


def resolve_node_table(endpoint: str, fingerprint: str, *, rpc_timeout=None, timeout=None) -> dict:
    """Pin the deployment identity before any layer connects, even if the socket is replaced."""
    validate_endpoint(endpoint)
    deadline = time.monotonic() + (OWNER_READY_TIMEOUT if timeout is None else timeout)
    while True:
        _remaining(deadline)
        try:
            record = _read_ready(endpoint)
            _remaining(deadline)
            break
        except FileNotFoundError:
            _check_owner_alive(endpoint)
            time.sleep(min(0.2, _remaining(deadline)))
    if record["fingerprint"] != fingerprint:
        raise ValueError("Engram checkpoint mismatch")
    return dict(
        endpoint=endpoint,
        generation=record["generation"],
        fingerprint=fingerprint,
        timeout=ATTACH_TIMEOUT if timeout is None else timeout,
        rpc_timeout=RPC_TIMEOUT if rpc_timeout is None else rpc_timeout,
    )


def node_table_weight_names(layer_ids: Iterable[int]) -> frozenset[str]:
    """Exact checkpoint keys to skip before materializing a mixed shard."""
    return frozenset(f"layers.{layer}.engram.embed.{part}" for layer in layer_ids for part in ("weight", "scale"))


def checkpoint_index(root: Path, key: str, indices: dict[str, dict[str, str]] | None = None) -> dict[str, str]:
    """Select the weight and its scale from the same index, preferring quantized shards."""
    if indices is None:
        indices = {}
    for name in INDEX_FILES:
        path = root / name
        if name not in indices and path.is_file():
            indices[name] = json.loads(path.read_bytes())["weight_map"]
        if key in indices.get(name, {}):
            return indices[name]
    raise ValueError(
        f"Engram table {key!r} is not in an indexed safetensors checkpoint "
        f"under {root} (found: {', '.join(indices) or 'no index'})."
    )


def _source_stat(stat):
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def checkpoint_layout(model_path, tensor_parallel_size=1):
    """Read only checkpoint headers and fingerprint the selected table sources."""
    root = Path(model_path).resolve()
    config_bytes = (root / "config.json").read_bytes()
    config = json.loads(config_bytes)
    text = config.get("text_config", config)

    # Share headers between codes and scales, never across the owner's pre/post-load checks.
    @cache
    def shard_header(shard):
        if not shard.is_relative_to(root):
            raise ValueError("Checkpoint shard escapes the model directory")
        with shard.open("rb") as source:
            size = struct.unpack("<Q", source.read(8))[0]
            if size > MAX_MESSAGE_BYTES * 64:
                raise ValueError("Safetensors header is too large")
            return json.loads(source.read(size)), 8 + size, os.fstat(source.fileno())

    def read_part(index, name):
        shard = (root / index[name]).resolve()
        header, data_start, stat = shard_header(shard)
        entry = header[name]
        start, end = entry["data_offsets"]
        dtype, shape = entry["dtype"], entry["shape"]
        itemsize = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "F8_E4M3FN": 1, "F8_E8M0": 1, "I8": 1}.get(dtype)
        if itemsize is None or start < 0 or end - start != prod(shape) * itemsize or data_start + end > stat.st_size:
            raise ValueError(f"Invalid Engram tensor header: {name}")
        return {
            "name": name,
            "shape": shape,
            "dtype": dtype,
            "shard": str(shard),
            "offset": data_start + start,
            "size": end - start,
            "source_stat": _source_stat(stat),
        }

    if "engram_layer_head_vocab_sizes" in text:
        from vllm_ascend.models.hy_v4_flash.node_tables import flash_tables

        tables = flash_tables(root, text, tensor_parallel_size, read_part)
    else:
        tables = _mxfp8_tables(root, text, tensor_parallel_size, read_part)
    identity = {"config_sha256": hashlib.sha256(config_bytes).hexdigest(), "tables": tables}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return {
        "fingerprint": fingerprint,
        "tables": tables,
        "allocation_bytes": sum(p["size"] for t in tables.values() for p in t.values()),
    }


def _mxfp8_tables(root, text, tensor_parallel_size, read_part):
    layers = text["engram_layer_ids"]
    rows = text["engram_num_embeddings"]
    width = text["engram_head_dim"]
    if tensor_parallel_size != 1 or len(layers) != len(rows) or width % 32:
        raise ValueError("Invalid MXFP8 Engram model layout (requires TP1)")
    indices: dict[str, dict[str, str]] = {}
    tables = {}
    for layer, row_count in zip(layers, rows):
        key = f"layers.{layer}.engram.embed.weight"
        index = checkpoint_index(root, key, indices)
        parts = {}
        for kind, name, shape, dtypes in (
            ("codes", key, [row_count, width], ("F8_E4M3", "F8_E4M3FN")),
            ("scales", key.removesuffix(".weight") + ".scale", [row_count, width // 32], ("F8_E8M0",)),
        ):
            part = read_part(index, name)
            if part["shape"] != shape or part["dtype"] not in dtypes:
                raise ValueError(f"Unsupported MXFP8/E8M0 table header: {name}")
            parts[kind] = part
        tables[key] = parts
    return tables


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Timed out waiting for Engram owner")
    return remaining


def _recv_exact(connection, size, *, deadline=None):
    data = bytearray()
    while len(data) < size:
        if deadline is not None:
            connection.settimeout(_remaining(deadline))
        part = connection.recv(size - len(data))
        if not part:
            raise EOFError("Engram control connection closed")
        data.extend(part)
    return bytes(data)


def _send_json(connection, message, *, deadline=None):
    data = json.dumps(message).encode()
    if len(data) > MAX_MESSAGE_BYTES:
        raise ValueError("Engram control message too large")
    if deadline is not None:
        connection.settimeout(_remaining(deadline))
    connection.sendall(struct.pack("!I", len(data)) + data)


def _recv_json(connection, *, prefix=b"", deadline=None):
    size = struct.unpack("!I", prefix + _recv_exact(connection, 4 - len(prefix), deadline=deadline))[0]
    if size > MAX_MESSAGE_BYTES:
        raise ValueError("Engram control message too large")
    result = json.loads(_recv_exact(connection, size, deadline=deadline))
    if deadline is not None:
        _remaining(deadline)
    return result


def request(endpoint, message, timeout=RPC_TIMEOUT):
    # A fragmented reply must not restart the timeout on each recv.
    deadline = time.monotonic() + timeout
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(_remaining(deadline))
        connection.connect(endpoint)
        _send_json(connection, message, deadline=deadline)
        return _recv_json(connection, deadline=deadline)


def _close_fds(fds):
    for fd in fds:
        with contextlib.suppress(OSError):
            os.close(fd)


def _peer_pidfd(connection: socket.socket, peer_pid: int) -> int | None:
    # SO_PEERPIDFD identifies the connecting process even across PID namespaces.
    with contextlib.suppress(OSError):
        return connection.getsockopt(socket.SOL_SOCKET, SO_PEERPIDFD)
    # Older kernels only support pidfd_open. PID 0 is not visible to this owner.
    if peer_pid > 0 and hasattr(os, "pidfd_open"):
        with contextlib.suppress(OSError):
            return os.pidfd_open(peer_pid)
    return None


class _Lease(NamedTuple):
    pidfd: int | None
    stale: bool = False


class NodeTableLease:
    """A control lease kept until device synchronization and unregister finish."""

    def __init__(
        self, endpoint, generation, fingerprint, key, timeout=ATTACH_TIMEOUT, *, rpc_timeout=RPC_TIMEOUT, expected_fds=2
    ):
        deadline = time.monotonic() + timeout
        message = dict(op="attach", version=PROTOCOL_VERSION, generation=generation, fingerprint=fingerprint, key=key)
        self._rpc_timeout = rpc_timeout
        self.connection: socket.socket | None = None
        self.fds: list[int] = []
        while (now := time.monotonic()) < deadline:
            # One RPC covers the entire handshake, including the descriptor transfer.
            attempt_deadline = min(deadline, now + rpc_timeout)
            connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                connection.settimeout(_remaining(attempt_deadline))
                connection.connect(endpoint)
                _send_json(connection, message, deadline=attempt_deadline)
                response = _recv_json(connection, deadline=attempt_deadline)
                if response.get("state") == "loading":
                    raise TimeoutError("Engram owner is still loading")
                if not response.get("ok"):
                    raise RuntimeError(f"Engram attach rejected: {response}")
                if response.get("generation") != generation:
                    raise RuntimeError("Engram generation mismatch")
                if not isinstance(response.get("lease"), str) or not response["lease"]:
                    raise RuntimeError("Invalid Engram lease ID")
                self.metadata = response
                self.connection = connection
                _send_json(connection, {"op": "receive", "lease": response["lease"]}, deadline=attempt_deadline)
                itemsize = array.array("i").itemsize
                connection.settimeout(_remaining(attempt_deadline))
                received, ancillary, flags, _ = connection.recvmsg(
                    1, socket.CMSG_SPACE(2 * itemsize), socket.MSG_CMSG_CLOEXEC
                )
                if received and received != b"F" and not ancillary:
                    # On sendmsg failure the owner sends a control error. recvmsg
                    # already consumed the first byte of its length prefix.
                    error = _recv_json(connection, prefix=received, deadline=attempt_deadline)
                    raise RuntimeError(f"Engram descriptor transfer failed: {error['error']}")
                for level, kind, data in ancillary:
                    if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                        handles = array.array("i")
                        # Keep complete descriptors for cleanup even on a truncated reply.
                        handles.frombytes(data[: len(data) // itemsize * itemsize])
                        self.fds.extend(handles)
                # Record all received FDs before a late reply can trigger rollback.
                _remaining(attempt_deadline)
                if received != b"F" or flags & socket.MSG_CTRUNC or len(self.fds) != expected_fds:
                    raise RuntimeError("Invalid Engram FD response")
                return
            except BaseException as exc:
                if self.connection is None:
                    connection.close()
                else:
                    # No FD has reached the device. EOF alone would leave a
                    # stale lease on owners that cannot observe process exit.
                    with contextlib.suppress(OSError, EOFError, ValueError, RuntimeError):
                        self._release(attempt_deadline)
                if not isinstance(exc, (TimeoutError, FileNotFoundError, ConnectionRefusedError)):
                    raise
                _check_owner_alive(endpoint)
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    time.sleep(min(0.2, remaining))
        raise TimeoutError("Engram owner unavailable")

    def release(self) -> None:
        self._release(time.monotonic() + self._rpc_timeout)

    def _release(self, deadline: float) -> None:
        connection = self.connection
        if connection is None:
            return
        self.connection = None
        try:
            # Even when attach timed out, attempt a nonblocking release before closing.
            connection.settimeout(max(0, deadline - time.monotonic()))
            _send_json(connection, {"op": "release", "lease": self.metadata["lease"]})
            reply = _recv_json(connection, deadline=deadline)
            if not reply.get("ok"):
                raise RuntimeError(f"Engram release rejected: {reply}")
        finally:
            with contextlib.suppress(OSError):
                connection.close()
            _close_fds(self.fds)
            self.fds.clear()


def _copy_checkpoint_data(source, target):
    # Read directly into the mapping. Release both views on I/O errors so
    # closing the mmap cannot mask the original exception with BufferError.
    with memoryview(target) as view:
        offset = 0
        while offset < len(view):
            with view[offset : offset + COPY_BYTES] as chunk:
                n = source.readinto(chunk)
            if not n:
                raise EOFError("Short Engram checkpoint read")
            offset += n


def _load_sealed_memfd(part):
    import fcntl

    fd = os.memfd_create("engram-" + part["name"], os.MFD_ALLOW_SEALING)
    try:
        os.ftruncate(fd, part["size"])
        with mmap.mmap(fd, part["size"], flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE) as target:
            # Fault pages only after this hint. posix_fallocate materializes
            # 4 KiB shmem pages before the VMA can request transparent huge
            # pages, greatly increasing A5 registration time and page tables.
            try:
                target.madvise(mmap.MADV_HUGEPAGE)
            except (AttributeError, OSError) as exc:
                print(f"Warning: madvise(MADV_HUGEPAGE) failed for {part['name']}: {exc}", file=sys.stderr)
            with open(part["shard"], "rb", buffering=0) as source:
                if _source_stat(os.fstat(source.fileno())) != part["source_stat"]:
                    raise ValueError("Checkpoint changed before owner load")
                source.seek(part["offset"])
                _copy_checkpoint_data(source, target)
        # CANN pins host ranges with write access even for read-only lookups.
        # Consumers must register before applying mprotect(PROT_READ).
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS, fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL)
        return fd
    except BaseException:
        os.close(fd)
        raise


def _available_memory_bytes() -> int:
    available = next(
        int(line.split()[1]) * 1024
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )
    try:
        groups = Path("/proc/self/cgroup").read_text().splitlines()
    except FileNotFoundError:
        return available

    # The owner's cgroup may be unlimited while its parent (e.g. the pod) is not.
    # Keep the CPU-only owner independent of the model and device runtimes.
    for group in groups:
        _, controllers, path = group.split(":", 2)
        if not controllers:
            root = Path("/sys/fs/cgroup")
            limit_file, usage_file = "memory.max", "memory.current"
        elif "memory" in controllers.split(","):
            root = Path("/sys/fs/cgroup/memory")
            limit_file, usage_file = "memory.limit_in_bytes", "memory.usage_in_bytes"
        else:
            continue
        directory = root / posixpath.normpath("/" + path).lstrip("/")
        while True:
            try:
                limit = (directory / limit_file).read_text().strip()
            except FileNotFoundError:
                limit = "max"
            if limit != "max":
                usage = int((directory / usage_file).read_text())
                available = min(available, max(0, int(limit) - usage))
            if directory == root:
                break
            directory = directory.parent
    return available


@contextlib.contextmanager
def _listen(endpoint: Path):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(str(endpoint))
        bound = endpoint.lstat()
        try:
            os.chmod(endpoint, 0o600)
            server.listen(64)
            server.settimeout(1)
            yield server
        finally:
            # A draining owner must not remove a replacement at the same path.
            with contextlib.suppress(FileNotFoundError):
                current = endpoint.lstat()
                if stat.S_ISSOCK(current.st_mode) and os.path.samestat(current, bound):
                    endpoint.unlink()


class NodeTableOwner:
    """Own immutable backing across independent engine lifetimes."""

    def __init__(self, endpoint, generation, model_path, tensor_parallel_size=1):
        self.endpoint = endpoint
        self.generation = generation
        self.model_path = model_path
        self.tensor_parallel_size = tensor_parallel_size
        self.layout = checkpoint_layout(model_path, tensor_parallel_size)
        self.state = "loading"
        self.error: str | None = None
        self.handles: dict[str, list[int]] = {}
        self.leases: dict[str, _Lease] = {}
        self._pending_acks: set[socket.socket] = set()
        self.lock = threading.Lock()

    def load(self):
        loaded: dict[str, list[int]] = {}
        try:
            available = _available_memory_bytes()
            required = self.layout["allocation_bytes"]
            if required > available * MEMORY_BUDGET_FRACTION:
                raise MemoryError(
                    f"Engram tables require {required} bytes, {available} bytes available "
                    f"after host and cgroup limits (budget {MEMORY_BUDGET_FRACTION:.0%})"
                )
            for key, parts in self.layout["tables"].items():
                handles: list[int] = []
                loaded[key] = handles
                for part in parts.values():
                    handles.append(_load_sealed_memfd(part))
                print(f"Loaded {key}: {sum(p['size'] for p in parts.values())} bytes", flush=True)
            if checkpoint_layout(self.model_path, self.tensor_parallel_size) != self.layout:
                raise ValueError("Checkpoint changed while loading")
            with self.lock:
                if self.state == "loading":
                    _publish_ready(self.endpoint, self.generation, self.layout["fingerprint"])
                    self.handles = loaded
                    loaded = {}
                    self.state = "ready"
                    ready = dict(stage="POOL_READY", endpoint=self.endpoint, generation=self.generation)
                    print(json.dumps(ready), flush=True)
        except Exception as exc:
            with self.lock:
                self.error = f"{type(exc).__name__}: {exc}"
                self.state = "failed"
            print(self.error, flush=True)
        finally:
            for handles in loaded.values():
                _close_fds(handles)

    def status(self):
        return {
            "ok": self.state != "failed",
            "state": self.state,
            "generation": self.generation,
            "fingerprint": self.layout["fingerprint"],
            "allocation_bytes": self.layout["allocation_bytes"],
            "backing_inodes": {key: [os.fstat(fd).st_ino for fd in handles] for key, handles in self.handles.items()},
            "active_leases": sum(not lease.stale for lease in self.leases.values()),
            "stale_leases": sum(lease.stale for lease in self.leases.values()),
            "error": self.error,
        }

    def _remove_lease(self, lease: str) -> None:
        pidfd = self.leases.pop(lease).pidfd
        if pidfd is not None:
            _close_fds((pidfd,))

    def _reap_stale_leases(self) -> None:
        # Called under self.lock. Readable pidfds indicate an exited process.
        stale = {info.pidfd: lease for lease, info in self.leases.items() if info.stale and info.pidfd is not None}
        if stale:
            poller = select.poll()
            for pidfd in stale:
                poller.register(pidfd, select.POLLIN)
            for pidfd, event in poller.poll(0):
                if event & select.POLLIN:
                    self._remove_lease(stale[pidfd])

    def handle(self, connection):
        lease = None
        delivered = False
        try:
            connection.settimeout(RPC_TIMEOUT)
            peer_pid, peer_uid, _ = struct.unpack(
                "3i", connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
            )
            if peer_uid != os.getuid():
                raise ValueError("Engram control peer UID mismatch")
            message = _recv_json(connection)
            with self.lock:
                op = message.get("op")
                if op in ("drain", "drain_if_matches"):
                    expected = self.layout["fingerprint"] if "fingerprint" in message else None
                    _check_identity(message, self.generation, expected)
                    if self.state in ("loading", "ready"):
                        self.state = "draining"
                    self._pending_acks.add(connection)
                elif op not in ("status", "attach"):
                    raise ValueError("Unknown Engram control operation")
                if op == "attach" and self.state == "ready":
                    _check_identity(message, self.generation, self.layout["fingerprint"])
                    key = message.get("key")
                    if message.get("version") != PROTOCOL_VERSION or key not in self.handles:
                        raise ValueError("Engram protocol or layout mismatch")
                    lease = uuid.uuid4().hex
                    self.leases[lease] = _Lease(_peer_pidfd(connection, peer_pid))
                    handles = self.handles[key]
                    reply = dict(
                        ok=True,
                        lease=lease,
                        generation=self.generation,
                        parts=self.layout["tables"][key],
                        inodes=[os.fstat(fd).st_ino for fd in handles],
                    )
                else:
                    reply = self.status()
                    if op == "attach":
                        reply["ok"] = False
            # Do not hold the lease lock across socket I/O. Drain and final
            # release replies must still be sent before the server exits.
            _send_json(connection, reply)
            if lease is None:
                return
            # A client that timed out before learning its lease cannot release it.
            if _recv_json(connection) != {"op": "receive", "lease": lease}:
                raise ValueError("Invalid Engram descriptor request")
            if socket.send_fds(connection, [b"F"], handles) != 1:
                raise OSError("Engram table descriptors were not sent")
            delivered = True
            connection.settimeout(None)
            message = _recv_json(connection)
            connection.settimeout(RPC_TIMEOUT)
            if message != {"op": "release", "lease": lease}:
                raise ValueError("Invalid Engram lease release")
            with self.lock:
                self._remove_lease(lease)
                self._pending_acks.add(connection)
                lease = None
            _send_json(connection, {"ok": True})
        except Exception as exc:
            with contextlib.suppress(OSError):
                _send_json(connection, {"ok": False, "error": str(exc)})
        finally:
            with self.lock:
                self._pending_acks.discard(connection)
                if lease is not None and lease in self.leases:
                    if delivered:
                        # EOF alone does not prove asynchronous NPU reads are over.
                        self.leases[lease] = _Lease(self.leases[lease].pidfd, stale=True)
                    else:
                        self._remove_lease(lease)
            connection.close()

    @classmethod
    def serve(cls, endpoint: str, model_path: str, tensor_parallel_size: int = 1) -> None:
        import fcntl

        directory = Path(endpoint).parent
        parent = directory.stat()
        if parent.st_uid != os.getuid() or parent.st_mode & 0o077:
            raise ValueError("Create a private Engram endpoint directory first (mode 0700)")
        # Publish an already locked inode before inspecting the checkpoint. A waiter
        # can then distinguish a late start from an exit, even after a SIGKILL.
        with tempfile.NamedTemporaryFile(dir=directory) as owner_lock:
            fcntl.flock(owner_lock, fcntl.LOCK_EX)
            try:
                os.link(owner_lock.name, endpoint + ".lock")
            except FileExistsError:
                raise FileExistsError("Engram deployment already started. Use a fresh socket path") from None
            try:
                if os.path.lexists(endpoint + ".ready"):
                    raise FileExistsError("Engram deployment already published. Use a fresh socket path")
                owner = cls(endpoint, uuid.uuid4().hex, model_path, tensor_parallel_size)
                owner._serve()
            except Exception as exc:
                owner_lock.write(str(exc).encode())
                raise

    def _serve(self):
        with _listen(Path(self.endpoint)) as server:
            loader = threading.Thread(target=self.load, daemon=True)
            loader.start()
            try:
                while True:
                    with self.lock:
                        self._reap_stale_leases()
                        if self.state == "failed" or (
                            self.state == "draining"
                            and not self.leases
                            and not self._pending_acks
                            and not loader.is_alive()
                        ):
                            break
                    try:
                        connection, _ = server.accept()
                    except TimeoutError:
                        continue
                    threading.Thread(target=self.handle, args=(connection,), daemon=True).start()
            finally:
                loader.join()
                with self.lock:
                    for handles in self.handles.values():
                        _close_fds(handles)
                    self.handles.clear()
                    for lease in list(self.leases):
                        self._remove_lease(lease)
                    self.state = "closed"
        if self.error:
            raise RuntimeError(self.error)


def run_cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--backend", choices=("a5",), required=True)
    parser.add_argument("operation", nargs="?", default="serve", choices=("serve", "status", "wait", "drain"))
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--generation")
    parser.add_argument("--model")
    parser.add_argument("--tensor-parallel-size", type=int, default=1, help="Fixed worker TP size for this checkpoint")
    parser.add_argument(
        "--wait-timeout",
        type=int,
        metavar="SECONDS",
        help=f"Owner startup limit for wait (default: {OWNER_READY_TIMEOUT})",
    )
    args = parser.parse_args(argv)
    validate_endpoint(args.endpoint)
    if args.tensor_parallel_size < 1 or (args.tensor_parallel_size != 1 and not args.model):
        parser.error("--tensor-parallel-size must be positive and requires --model")
    if args.wait_timeout is not None and (args.operation != "wait" or args.wait_timeout <= 0):
        parser.error("--wait-timeout requires the wait operation and a positive number of seconds")
    if args.generation == "" or args.model == "":
        parser.error("supply nonempty values for --generation and --model")
    if args.operation == "serve":
        if not args.model:
            parser.error("serve requires --model")
        if args.generation is not None:
            parser.error("the local owner generates its own generation")
        NodeTableOwner.serve(args.endpoint, args.model, args.tensor_parallel_size)
        return
    wait = args.operation == "wait"
    wait_timeout = args.wait_timeout or OWNER_READY_TIMEOUT
    deadline = time.monotonic() + wait_timeout
    fingerprint = checkpoint_layout(args.model, args.tensor_parallel_size)["fingerprint"] if args.model else None
    message = {"op": "status"}
    if args.operation == "drain":
        record = _read_ready(args.endpoint)
        _check_identity(record, args.generation, fingerprint, error=RuntimeError)
        message = dict(op="drain_if_matches", generation=record["generation"], fingerprint=record["fingerprint"])
    while True:
        try:
            timeout = min(RPC_TIMEOUT, _remaining(deadline)) if wait else RPC_TIMEOUT
            result = request(args.endpoint, message, timeout)
        except (TimeoutError, FileNotFoundError, ConnectionRefusedError):
            if not wait:
                raise
            _check_owner_alive(args.endpoint)
        else:
            if "state" not in result:
                raise RuntimeError(result["error"])
            _check_identity(result, args.generation, fingerprint)
            if wait and result["state"] == "ready":
                record = _read_ready(args.endpoint)
                if any(record[key] != result[key] for key in ("generation", "fingerprint")):
                    raise ValueError("Engram owner does not match its ready record")
                _remaining(deadline)
            if not wait or result["state"] == "ready":
                print(json.dumps(result, indent=2), flush=True)
                if not result["ok"]:
                    raise RuntimeError(result["error"])
                return
            if result["state"] != "loading":
                raise RuntimeError(f"Engram owner unavailable: {result}")
        # A half-second poll interval can miss most of a short explicit wait.
        time.sleep(min(0.5, wait_timeout / 10, _remaining(deadline)))


if __name__ == "__main__":
    raise SystemExit("Use python -m vllm_ascend.shared_engram --backend a5 --endpoint /path/to/owner.sock.")
