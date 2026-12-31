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
from contextlib import contextmanager
from io import BytesIO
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


def test_consumers_and_drain_pin_the_published_owner(checkpoint, monkeypatch):
    endpoint = (checkpoint / "owner.sock").as_posix()
    monkeypatch.setattr(shared, "validate_endpoint", lambda _: None)  # Windows tmp_path is not a Unix socket.
    shared._publish_ready(endpoint, GENERATION, "fp")
    with pytest.raises(FileExistsError):
        shared._publish_ready(endpoint, "replacement", "fp")
    config = shared.resolve_node_table(endpoint, "fp", timeout=180)
    assert config["generation"] == GENERATION and config["timeout"] == 180
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        shared.resolve_node_table(endpoint, "other")

    drain = ["--backend", "a5", "drain", "--endpoint", endpoint]
    monkeypatch.setattr(shared, "request", lambda *_: pytest.fail("sent a mismatched drain"))
    with pytest.raises(RuntimeError, match="generation mismatch"):
        shared.run_cli([*drain, "--generation", "previous"])
    with pytest.raises(RuntimeError, match="checkpoint mismatch"):
        shared.run_cli([*drain, "--model", str(checkpoint)])


@pytest.fixture
def clock(monkeypatch):
    timer = Mock(spec=time)
    timer.monotonic.return_value = 0.0
    monkeypatch.setattr(shared, "time", timer)
    return timer


def test_only_wait_retries_owner_startup(tmp_path, monkeypatch, capsys, clock):
    endpoint = "/run/owner.sock"
    ready = dict(generation=GENERATION, fingerprint="fp", ok=True, state="ready")
    monkeypatch.setattr(shared, "_read_ready", lambda _: ready)
    loading = dict(ready, state="loading")

    def delay(seconds):
        clock.sleep.reset_mock()
        clock.monotonic.side_effect = lambda: seconds if clock.sleep.called else 0

    def wait(seconds, *options):
        delay(seconds)
        with patch.object(shared, "request", side_effect=[FileNotFoundError(), loading, ready]):
            run_cli("wait", "--endpoint", endpoint, *options)
        assert json.loads(capsys.readouterr().out)["state"] == "ready"

    def resolve(seconds, timeout=None):
        delay(seconds)
        with patch.object(shared, "_read_ready", side_effect=[FileNotFoundError(), ready]):
            return shared.resolve_node_table(endpoint, "fp", timeout=timeout)

    # Cover the observed cold start and the last second of the default budget.
    for seconds in (39 * 60, 3599):
        wait(seconds)
        config = resolve(seconds)
        assert config["generation"] == GENERATION and config["timeout"] == 1800
    with pytest.raises(TimeoutError, match="waiting for Engram owner"):
        wait(65 * 60)
    with pytest.raises(TimeoutError, match="waiting for Engram owner"):
        resolve(65 * 60)
    wait(65 * 60, "--wait-timeout", "5400")
    assert resolve(65 * 60, timeout=5400)["timeout"] == 5400
    with pytest.raises(TimeoutError, match="waiting for Engram owner"):
        wait(61, "--wait-timeout", "60")

    # Reading the ready record itself can consume the rest of the budget.
    def slow_read(_):
        clock.sleep(1.1)
        return ready

    delay(1.1)
    with patch.object(shared, "_read_ready", slow_read), pytest.raises(TimeoutError, match="waiting for Engram owner"):
        shared.resolve_node_table(endpoint, "fp", timeout=1)

    clock.sleep.side_effect = AssertionError("unexpected retry")
    monkeypatch.setattr(shared, "request", lambda *_: ready)
    with pytest.raises(FileNotFoundError, match="config.json"):
        run_cli("wait", "--endpoint", endpoint, "--model", str(tmp_path))

    monkeypatch.setattr(shared, "request", Mock(side_effect=ConnectionRefusedError))
    for operation in ("status", "drain"):
        with pytest.raises(ConnectionRefusedError):
            run_cli(operation, "--endpoint", endpoint)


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


def test_checkpoint_copy_handles_short_reads_and_stops_at_tensor_boundary():
    class ShortReader(BytesIO):
        def readinto(self, view):
            return super().readinto(view[:3])

    source = ShortReader(b"abcdefgXYZ")
    target = bytearray(7)
    shared._copy_checkpoint_data(source, target)
    assert target == b"abcdefg" and source.tell() == 7
    with pytest.raises(EOFError, match="Short Engram checkpoint read"):
        shared._copy_checkpoint_data(source, target)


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
    failed = checkpoint / "init.sock"
    with patch.object(socket.socket, "listen", side_effect=OSError("listen")), pytest.raises(OSError, match="listen"):
        run_cli("--model", str(checkpoint), "--endpoint", str(failed))
    assert not failed.exists()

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
    with running_owner(checkpoint, capsys) as running:
        yield running


@contextmanager
def running_owner(checkpoint, capsys, *options):
    endpoint = str(checkpoint / "owner.sock")
    with subprocess.Popen(
        [*CLI, "--model", str(checkpoint), "--endpoint", endpoint, *options],
        stdout=subprocess.DEVNULL,
    ) as owner:
        try:
            run_cli("wait", "--endpoint", endpoint, "--wait-timeout", str(PROCESS_TIMEOUT))
            yield owner, json.loads(capsys.readouterr().out)
        finally:
            if owner.poll() is None:
                owner.kill()


@linux_only
def test_hy4_workers_reattach_after_every_process_exits(tmp_path, capsys):
    import torch
    from safetensors.torch import save_file

    name = "model.layers.0.engram_layer.multi_head_embedding.embedding"
    config = dict(
        engram_layer_ids=[1],
        engram_n_embed_per_ngram=4,
        engram_n_head_per_ngram=2,
        engram_layer_head_vocab_sizes={"1": [[3, 5], [7, 11]]},
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    shard = "model.safetensors"
    weights = torch.arange(52, dtype=torch.bfloat16).view(26, 2)
    save_file({name + ".weight": weights}, tmp_path / shard)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {name + ".weight": shard}}))
    endpoint = str(tmp_path / "owner.sock")
    worker = """
import os, sys
from vllm_ascend.engram_node_shared import NodeTableLease
lease = NodeTableLease(*sys.argv[1:5], expected_fds=1, timeout=5)
try:
    fd, = lease.fds
    assert os.fstat(fd).st_ino == int(sys.argv[5])
    assert os.pread(fd, os.fstat(fd).st_size, 0) == bytes.fromhex(sys.argv[6])
finally:
    lease.release()
"""
    with running_owner(tmp_path, capsys, "--tensor-parallel-size", "2") as (owner, ready):

        def launch(rank):
            key = f"{name}:tp{rank}"
            (inode,) = ready["backing_inodes"][key]
            rows = weights[:15] if rank == 0 else weights[15:]
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    worker,
                    endpoint,
                    ready["generation"],
                    ready["fingerprint"],
                    key,
                    str(inode),
                    rows.view(torch.uint8).numpy().tobytes().hex(),
                ],
                check=True,
                timeout=PROCESS_TIMEOUT,
            )

        for _ in range(2):
            with ThreadPoolExecutor(2) as pool:
                list(pool.map(launch, range(2)))
            status = shared.request(endpoint, {"op": "status"})
            assert status == ready
            assert status["active_leases"] == status["stale_leases"] == 0
        run_cli("drain", "--endpoint", endpoint, "--model", str(tmp_path), "--tensor-parallel-size", "2")
        assert owner.wait(timeout=PROCESS_TIMEOUT) == 0


def test_attach_deadline_covers_fragments_and_retries(tmp_path, clock):
    def advance(seconds):
        clock.monotonic.return_value += seconds

    clock.sleep.side_effect = advance
    attempts = []

    def connect(*_):
        # A valid reply arrives one byte at a time, each within the RPC timeout.
        stream = Mock(spec=socket.socket)
        attempts.append(stream)
        body = b'{"state":"loading"}'
        reply = iter(struct.pack("!I", len(body)) + body)

        def recv(_):
            budget = stream.settimeout.call_args.args[0]
            advance(min(0.4, budget))
            if budget < 0.4:
                raise TimeoutError
            return bytes([next(reply)])

        stream.recv.side_effect = recv
        return stream

    with patch.object(shared, "socket") as network, pytest.raises(TimeoutError, match="owner unavailable"):
        network.socket.side_effect = connect
        shared.NodeTableLease(str(tmp_path / "owner.sock"), GENERATION, "fp", TABLE, timeout=2, rpc_timeout=1)
    assert clock.monotonic() == pytest.approx(2)
    assert len(attempts) == 2 and all(sock.close.called for sock in attempts)


@linux_only
@pytest.mark.parametrize(
    "phase,error,reason",
    [
        ("before_ack", TimeoutError, "owner unavailable"),
        ("sendmsg", RuntimeError, "FD delivery failed"),
        ("late_fds", TimeoutError, "owner unavailable"),
    ],
)
def test_failed_fd_delivery_drops_lease(checkpoint, clock, phase, error, reason):
    endpoint = str(checkpoint / "owner.sock")
    owner = shared.NodeTableOwner(endpoint, GENERATION, checkpoint)
    owner.load()
    client, server = socket.socketpair()
    worker = Mock(spec=socket.socket, wraps=client)
    worker.connect.return_value = None  # The socket pair is already connected.
    connection = Mock(spec=socket.socket, wraps=server)
    received: list[int] = []
    try:
        with ThreadPoolExecutor(max_workers=1) as executor, client, server:
            handler = executor.submit(owner.handle, connection)

            def timeout(_size):
                # Stop sending but keep the read end open until the owner has replied.
                client.shutdown(socket.SHUT_WR)
                handler.result(timeout=2)
                clock.monotonic.return_value = 5
                raise TimeoutError

            def receive_late(*args):
                reply = client.recvmsg(*args)
                received.extend(struct.unpack("ii", reply[1][0][2]))
                clock.monotonic.return_value = 5
                return reply

            if phase == "before_ack":
                worker.recv.side_effect = timeout
            elif phase == "sendmsg":
                connection.sendmsg.side_effect = OSError("FD delivery failed")
            else:
                worker.recvmsg.side_effect = receive_late
            with patch.object(socket, "socket", return_value=worker), pytest.raises(error, match=reason):
                shared.NodeTableLease(endpoint, GENERATION, owner.layout["fingerprint"], TABLE, timeout=5)
            handler.result(timeout=2)
            assert worker.recv.called
            assert not owner.leases
            if phase == "late_fds":
                assert len(received) == 2
                for fd in received:
                    with pytest.raises(OSError):
                        os.fstat(fd)
    finally:
        for fd in owner.handles[TABLE]:
            os.close(fd)


@linux_only
def test_guarded_drain_after_truncated_fd_reply(checkpoint, ready_owner, monkeypatch, capsys):
    owner, status = ready_owner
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

    # A replacement owner can answer after the CLI reads the ready record.
    identity = shared._read_ready(endpoint)
    for field, reason in (("generation", "generation mismatch"), ("fingerprint", "checkpoint mismatch")):
        stale = identity | {field: "previous"}
        with patch.object(shared, "_read_ready", return_value=stale), pytest.raises(RuntimeError, match=reason):
            run_cli("drain", "--endpoint", endpoint)
        with pytest.raises(RuntimeError, match="attach rejected.*mismatch"):
            shared.NodeTableLease(endpoint, stale["generation"], stale["fingerprint"], TABLE, timeout=2)
        status = shared.request(endpoint, {"op": "status"})
        assert status["state"] == "ready" and status["active_leases"] == status["stale_leases"] == 0
    run_cli("drain", "--endpoint", endpoint, "--model", str(checkpoint))
    assert json.loads(capsys.readouterr().out)["state"] == "draining"
    assert owner.wait(timeout=PROCESS_TIMEOUT) == 0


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
        # A live engine can hold the table far longer than its attach timeout.
        with patch.object(shared, "time") as clock:
            clock.monotonic.return_value = time.monotonic() + 3600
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
            # The old deployment still holds its draining socket, but no longer owns this path.
            Path(endpoint).rename(checkpoint / "retired.sock")
            Path(endpoint).write_text("replacement")
        finally:
            worker.kill()
            worker.wait(timeout=PROCESS_TIMEOUT)
    assert owner.wait(timeout=PROCESS_TIMEOUT) == 0
    assert Path(endpoint).read_text() == "replacement"
