# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os
import socket
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from vllm_ascend import engram_node_shared as shared
from vllm_ascend import shared_engram

linux_only = pytest.mark.skipif(sys.platform != "linux", reason="Engram sharing uses Linux memfds and peer credentials")

TABLE = "layers.0.engram.embed.weight"
SCALE = "layers.0.engram.embed.scale"
GENERATION = "test-generation"
CLI = (sys.executable, "-m", "vllm_ascend.shared_engram", "--backend", "a5")
# A fresh interpreter imports the Ascend package under contention on CI.
PROCESS_TIMEOUT = 90


@pytest.fixture
def checkpoint(tmp_path):
    shard = "model.safetensors"
    config = {"engram_layer_ids": [0], "engram_num_embeddings": [1], "engram_head_dim": 32}
    index = {"weight_map": {TABLE: shard, SCALE: shard}}
    header = {
        TABLE: {"dtype": "F8_E4M3", "shape": [1, 32], "data_offsets": [0, 32]},
        SCALE: {"dtype": "F8_E8M0", "shape": [1, 1], "data_offsets": [32, 33]},
    }
    header_bytes = json.dumps(header).encode()
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    (tmp_path / shard).write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(range(33)))
    return tmp_path


def run_cli(*args):
    with patch.object(sys, "argv", [shared_engram.__name__, "--backend", "a5", *args]):
        shared_engram.dispatch()


def test_consumers_and_drain_pin_the_published_owner(tmp_path, monkeypatch):
    endpoint = (tmp_path / "owner.sock").as_posix()
    monkeypatch.setattr(shared, "validate_endpoint", lambda _: None)  # Windows tmp_path is not a Unix socket.
    shared._publish_ready(endpoint, GENERATION, "fp")
    with pytest.raises(FileExistsError):
        shared._publish_ready(endpoint, "replacement", "fp")
    config = shared.resolve_node_table(endpoint, "fp", timeout=180)
    assert config["generation"] == GENERATION and config["timeout"] == 180
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        shared.resolve_node_table(endpoint, "other")

    # The socket may have been replaced after the ready record was read.
    send = Mock(return_value={"ok": False, "error": "Engram generation mismatch"})
    monkeypatch.setattr(shared, "request", send)
    with pytest.raises(RuntimeError, match="generation mismatch"):
        shared.run_cli(["--backend", "a5", "drain", "--endpoint", endpoint])
    send.assert_called_once_with(endpoint, {"op": "drain_if_matches", "generation": GENERATION, "fingerprint": "fp"})


def test_only_wait_retries_owner_startup(tmp_path, monkeypatch, capsys):
    ready = dict(generation=GENERATION, fingerprint="fp", ok=True, state="ready")
    monkeypatch.setattr(shared, "_read_ready", lambda _: ready)
    loading = dict(ready, state="loading")
    monkeypatch.setattr(shared, "request", Mock(side_effect=[FileNotFoundError(), loading, ready]))
    # A cold 189 GiB table can still be loading after 39 minutes on A5.
    clock = Mock(spec=time)
    clock.monotonic.side_effect = lambda: 39 * 60 if clock.sleep.called else 0
    monkeypatch.setattr(shared, "time", clock)
    run_cli("wait", "--endpoint", "/run/owner.sock")
    assert json.loads(capsys.readouterr().out)["state"] == "ready"

    clock.reset_mock()
    with patch.object(shared, "_read_ready", side_effect=[FileNotFoundError(), FileNotFoundError(), ready]):
        config = shared.resolve_node_table("/run/owner.sock", "fp")
    assert config["generation"] == GENERATION and config["timeout"] == 1800

    clock.reset_mock()
    monkeypatch.setattr(shared, "request", Mock(side_effect=[loading, ready]))
    with pytest.raises(TimeoutError, match="waiting for Engram owner"):
        run_cli("wait", "--endpoint", "/run/owner.sock", "--wait-timeout", "60")

    clock.sleep.side_effect = AssertionError("unexpected retry")
    monkeypatch.setattr(shared, "request", lambda *_: ready)
    with pytest.raises(FileNotFoundError, match="config.json"):
        run_cli("wait", "--endpoint", "/run/owner.sock", "--model", str(tmp_path))

    monkeypatch.setattr(shared, "request", Mock(side_effect=ConnectionRefusedError))
    for operation in ("status", "drain"):
        with pytest.raises(ConnectionRefusedError):
            run_cli(operation, "--endpoint", "/run/owner.sock")


def test_owner_checks_parent_cgroup_before_copy(checkpoint, monkeypatch):
    owner = shared.NodeTableOwner(str(checkpoint / "owner.sock"), GENERATION, checkpoint)
    files = {
        "/proc/meminfo": "MemAvailable: 1048576 kB",
        "/proc/self/cgroup": "0::/pod/worker",
        "/sys/fs/cgroup/pod/memory.max": "1000",
        "/sys/fs/cgroup/pod/memory.current": "980",
    }
    monkeypatch.setattr(Path, "read_text", lambda path: files.get(path.as_posix(), "max"))
    monkeypatch.setattr(shared, "_load_sealed_memfd", lambda _: pytest.fail("allocated before preflight"))
    owner.load()
    assert owner.state == "failed"
    assert owner.error and "MemoryError" in owner.error and "20 bytes" in owner.error


def test_failed_scale_load_closes_codes_without_publishing(checkpoint, monkeypatch):
    endpoint = checkpoint / "owner.sock"
    owner = shared.NodeTableOwner(str(endpoint), GENERATION, checkpoint)
    monkeypatch.setattr(shared, "_available_memory_bytes", lambda: 4096)
    codes = os.open(os.devnull, os.O_RDONLY)
    monkeypatch.setattr(shared, "_load_sealed_memfd", Mock(side_effect=[codes, OSError("scale load failed")]))
    owner.load()
    assert owner.state == "failed" and owner.error and "scale load failed" in owner.error
    assert not owner.handles and not (checkpoint / "owner.sock.ready").exists()
    with pytest.raises(OSError):
        os.fstat(codes)


@linux_only
def test_waiters_see_startup_failure_after_owner_exits(checkpoint, monkeypatch):
    endpoint = str(checkpoint / "owner.sock")
    monkeypatch.setattr(shared, "_available_memory_bytes", lambda: 0)
    with pytest.raises(RuntimeError, match="MemoryError"):
        run_cli("--model", str(checkpoint), "--endpoint", endpoint)

    monkeypatch.setattr(shared.time, "sleep", lambda _: pytest.fail("retried a failed deployment"))
    with pytest.raises(RuntimeError, match="MemoryError"):
        run_cli("wait", "--endpoint", endpoint)
    with pytest.raises(RuntimeError, match="MemoryError"):
        shared.resolve_node_table(endpoint, shared.checkpoint_layout(checkpoint)["fingerprint"])


@pytest.fixture
def ready_owner(checkpoint, capsys):
    endpoint = str(checkpoint / "owner.sock")
    with subprocess.Popen(
        [*CLI, "--model", str(checkpoint), "--endpoint", endpoint],
        stdout=subprocess.DEVNULL,
    ) as owner:
        try:
            run_cli("wait", "--endpoint", endpoint, "--wait-timeout", str(PROCESS_TIMEOUT))
            yield owner, json.loads(capsys.readouterr().out)
        finally:
            if owner.poll() is None:
                owner.kill()


@linux_only
def test_guarded_drain(checkpoint, ready_owner, capsys):
    endpoint = str(checkpoint / "owner.sock")
    owner, status = ready_owner
    generation = status["generation"]
    with pytest.raises(RuntimeError, match="generation mismatch"):
        run_cli("drain", "--endpoint", endpoint, "--generation", "previous")
    config = checkpoint / "config.json"
    config.write_bytes(config.read_bytes() + b"\n")
    with pytest.raises(RuntimeError, match="checkpoint mismatch"):
        run_cli("drain", "--endpoint", endpoint, "--model", str(checkpoint))
    assert shared.request(endpoint, {"op": "status"})["state"] == "ready"
    run_cli("drain", "--endpoint", endpoint, "--generation", generation)
    assert json.loads(capsys.readouterr().out)["state"] == "draining"
    assert owner.wait(timeout=PROCESS_TIMEOUT) == 0


@linux_only
@pytest.mark.parametrize("error,reason", [(TimeoutError, "owner unavailable"), (RuntimeError, "FD delivery failed")])
def test_failed_fd_delivery_drops_lease(checkpoint, error, reason):
    endpoint = str(checkpoint / "owner.sock")
    owner = shared.NodeTableOwner(endpoint, GENERATION, checkpoint)
    owner.load()
    client, server = socket.socketpair()
    worker = Mock(spec=socket.socket, wraps=client)
    worker.connect.return_value = None  # The socket pair is already connected.
    connection = Mock(spec=socket.socket, wraps=server)
    try:
        with ThreadPoolExecutor(max_workers=1) as executor, client, server:
            handler = executor.submit(owner.handle, connection)

            def timeout(_size):
                # Stop sending but keep the read end open until the owner has replied.
                client.shutdown(socket.SHUT_WR)
                handler.result(timeout=2)
                raise TimeoutError

            if error is TimeoutError:
                worker.recv.side_effect = timeout
            else:
                connection.sendmsg.side_effect = OSError("FD delivery failed")
            with patch.object(socket, "socket", return_value=worker), pytest.raises(error, match=reason):
                timeout_seconds = 0 if error is TimeoutError else 5
                shared.NodeTableLease(endpoint, GENERATION, owner.layout["fingerprint"], TABLE, timeout=timeout_seconds)
            handler.result(timeout=2)
            assert not owner.leases
    finally:
        for fd in owner.handles[TABLE]:
            os.close(fd)


@linux_only
def test_truncated_fd_reply_does_not_pin_owner(checkpoint, ready_owner, monkeypatch):
    _, status = ready_owner
    endpoint = str(checkpoint / "owner.sock")
    recvmsg = socket.socket.recvmsg
    received: list[int] = []

    def recv_one(sock, size, _space, flags):
        # Leave room for one real descriptor and remember it before the client rolls back.
        data, ancillary, msg_flags, addr = recvmsg(sock, size, socket.CMSG_LEN(struct.calcsize("i")), flags)
        received.extend(struct.unpack("i", ancillary[0][2]))
        return data, ancillary, msg_flags, addr

    monkeypatch.setattr(socket.socket, "recvmsg", recv_one)
    with pytest.raises(RuntimeError, match="Invalid Engram FD response"):
        shared.NodeTableLease(endpoint, status["generation"], status["fingerprint"], TABLE, timeout=2)
    with pytest.raises(OSError):
        os.fstat(received[0])
    status = shared.request(endpoint, {"op": "status"})
    assert status["active_leases"] == status["stale_leases"] == 0


def test_peer_without_pidfd_support_has_no_exit_monitor(monkeypatch):
    peer = Mock(spec=socket.socket)
    peer.getsockopt.side_effect = OSError("SO_PEERPIDFD unavailable")
    monkeypatch.delattr(os, "pidfd_open", raising=False)
    assert shared._peer_pidfd(peer, 123) is None


@linux_only
def test_drain_waits_for_disconnected_worker_to_exit(checkpoint, ready_owner):
    try:
        os.close(os.pidfd_open(os.getpid()))
    except (AttributeError, OSError) as exc:
        pytest.skip(f"pidfd_open unavailable: {exc}")
    endpoint = str(checkpoint / "owner.sock")
    owner, status = ready_owner
    fingerprint = status["fingerprint"]
    generation = status["generation"]
    lease = shared.NodeTableLease(endpoint, generation, fingerprint, TABLE, timeout=2)
    try:
        assert lease.metadata["inodes"] == status["backing_inodes"][TABLE]
        assert not any(os.get_inheritable(fd) for fd in lease.fds)
        assert [os.pread(fd, 1, 0) for fd in lease.fds] == [b"\x00", b"\x20"]
    finally:
        lease.release()
    assert shared.request(endpoint, {"op": "status"})["active_leases"] == 0

    worker_code = """
import sys
from vllm_ascend.engram_node_shared import NodeTableLease

lease = NodeTableLease(*sys.argv[1:], timeout=2)
lease.connection.close()
sys.stdin.read()
"""
    with subprocess.Popen(
        [sys.executable, "-c", worker_code, endpoint, generation, fingerprint, TABLE], stdin=subprocess.PIPE
    ) as worker:
        try:
            deadline = time.monotonic() + PROCESS_TIMEOUT
            while True:
                status = shared.request(endpoint, {"op": "status"}, timeout=2)
                if status["stale_leases"] == 1:
                    break
                assert worker.poll() is None and time.monotonic() < deadline
                time.sleep(0.05)
            draining = shared.request(endpoint, {"op": "drain_if_matches", "generation": generation}, timeout=2)
            assert draining["state"] == "draining"
            assert draining["stale_leases"] == 1
            with pytest.raises(subprocess.TimeoutExpired):
                owner.wait(timeout=1.2)
        finally:
            worker.kill()
            worker.wait(timeout=PROCESS_TIMEOUT)
    assert owner.wait(timeout=PROCESS_TIMEOUT) == 0
