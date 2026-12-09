# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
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


def test_cpu_owner_dispatch_generates_unique_identity(monkeypatch):
    owners = []

    def serve(owner):
        owners.append(owner.generation)

    monkeypatch.setattr(shared, "checkpoint_layout", lambda _: {"fingerprint": "fp"})
    monkeypatch.setattr(shared.NodeTableOwner, "serve", serve)
    for path in ("/run/one/owner.sock", "/run/two/owner.sock"):
        run_cli("--model", "model", "--endpoint", path)
    assert len(set(owners)) == 2 and all(owners)
    with pytest.raises(SystemExit):
        run_cli("--model", "model", "--endpoint", "/run/one/owner.sock", "--generation", "old")
    with pytest.raises(SystemExit):
        run_cli("--model", "model", "--endpoint", "/run/one/owner.sock", "--engine-endpoint", "host:1234")


def test_generation_is_pinned_across_consumers_and_drain(tmp_path, monkeypatch):
    endpoint = (tmp_path / "owner.sock").as_posix()
    # tmp_path can be longer than Linux sun_path on a non-Linux test host.
    monkeypatch.setattr(shared, "validate_endpoint", lambda _: None)
    shared._publish_ready(endpoint, "A", "fp")
    expected = shared.resolve_node_table(endpoint, "fp", rpc_timeout=7)
    assert expected["generation"] == "A" and expected["rpc_timeout"] == 7 and expected["timeout"] == 1800
    with pytest.raises(FileExistsError):
        shared._publish_ready(endpoint, "B", "fp")
    assert shared.resolve_node_table(endpoint, "fp", rpc_timeout=7) == expected
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        shared.resolve_node_table(endpoint, "wrong")
    calls = []

    def replacement(addr, message):
        calls.append((addr, message))
        return {"ok": False, "error": "Engram generation mismatch"}

    monkeypatch.setattr(shared, "request", replacement)
    shared_args = ["--backend", "a5", "drain", "--endpoint", endpoint]
    with pytest.raises(RuntimeError, match="generation mismatch"):
        shared.run_cli([*shared_args, "--generation", "B"])
    monkeypatch.setattr(shared, "checkpoint_layout", lambda _: {"fingerprint": "other"})
    with pytest.raises(RuntimeError, match="checkpoint mismatch"):
        shared.run_cli([*shared_args, "--model", "other"])
    assert not calls
    with pytest.raises(RuntimeError, match="generation mismatch"):
        shared.run_cli(shared_args)
    assert calls == [(endpoint, {"op": "drain_if_matches", "generation": "A", "fingerprint": "fp"})]


def test_missing_or_corrupt_ready_record_fails_closed(tmp_path, monkeypatch):
    endpoint = (tmp_path / "owner.sock").as_posix()
    monkeypatch.setattr(shared, "validate_endpoint", lambda _: None)
    with pytest.raises(TimeoutError, match="ready record"):
        shared.resolve_node_table(endpoint, "fp", timeout=0)
    for record in ({"endpoint": endpoint}, {"endpoint": "other", "generation": "A", "fingerprint": "fp"}):
        (tmp_path / "owner.sock.ready").write_text(json.dumps(record))
        with pytest.raises(ValueError, match="Invalid Engram"):
            shared.resolve_node_table(endpoint, "fp")


def test_owner_help(capsys):
    with pytest.raises(SystemExit) as exit_status:
        run_cli("--endpoint", "/run/owner.sock", "--help")
    assert exit_status.value.code == 0
    assert "serve,status,wait,drain" in capsys.readouterr().out


@pytest.mark.parametrize("operation", ["status", "drain"])
@pytest.mark.parametrize("error", [FileNotFoundError, ConnectionRefusedError, TimeoutError])
def test_cli_does_not_retry_stopped_owner(monkeypatch, operation, error):
    monkeypatch.setattr(shared, "_read_ready", lambda _: {"generation": GENERATION, "fingerprint": "fp"})
    send = Mock(side_effect=error("owner unavailable"))
    monkeypatch.setattr(shared, "request", send)
    monkeypatch.setattr(shared.time, "sleep", lambda _: pytest.fail("unexpected retry"))
    with pytest.raises(error, match="owner unavailable"):
        run_cli(operation, "--endpoint", "/run/owner.sock")
    assert send.call_count == 1


@pytest.mark.parametrize("operation", ["status", "wait", "drain"])
def test_cli_reports_missing_checkpoint(tmp_path, monkeypatch, operation):
    record = {"generation": GENERATION, "fingerprint": "fp"}
    monkeypatch.setattr(shared, "_read_ready", lambda _: record)
    monkeypatch.setattr(shared, "request", Mock(return_value=dict(record, ok=True, state="ready")))
    monkeypatch.setattr(shared.time, "sleep", lambda _: pytest.fail("retried a local file error"))
    with pytest.raises(FileNotFoundError, match="config.json"):
        run_cli(operation, "--endpoint", "/run/owner.sock", "--model", str(tmp_path))


def test_wait_retries_connection_and_loading(monkeypatch, capsys):
    record = {"generation": GENERATION, "fingerprint": "fp"}
    replies = [FileNotFoundError(), ConnectionRefusedError(), TimeoutError()]
    send = Mock(side_effect=[*replies, dict(record, ok=True, state="loading"), dict(record, ok=True, state="ready")])
    monkeypatch.setattr(shared, "_read_ready", lambda _: record)
    monkeypatch.setattr(shared, "request", send)
    monkeypatch.setattr(shared.time, "sleep", lambda _: None)
    run_cli("wait", "--endpoint", "/run/owner.sock")
    assert send.call_count == 5
    assert json.loads(capsys.readouterr().out)["state"] == "ready"


def test_wait_does_not_retry_missing_ready_record(monkeypatch):
    monkeypatch.setattr(shared, "request", Mock(return_value={"ok": True, "state": "ready"}))
    monkeypatch.setattr(shared, "_read_ready", Mock(side_effect=FileNotFoundError("owner.sock.ready")))
    monkeypatch.setattr(shared.time, "sleep", lambda _: pytest.fail("retried a missing ready record"))
    with pytest.raises(FileNotFoundError, match="owner.sock.ready"):
        run_cli("wait", "--endpoint", "/run/owner.sock")


@pytest.mark.parametrize(
    "membership,folder,limit,usage",
    [
        ("0::/", "", "memory.max", "memory.current"),
        ("0::/pod/worker", "pod/", "memory.max", "memory.current"),
        ("5:memory:/job", "memory/job/", "memory.limit_in_bytes", "memory.usage_in_bytes"),
    ],
)
def test_owner_checks_cgroup_before_copy(checkpoint, monkeypatch, membership, folder, limit, usage):
    owner = shared.NodeTableOwner(str(checkpoint / "owner.sock"), GENERATION, checkpoint)
    files = {
        "/proc/meminfo": "MemAvailable: 1048576 kB",
        "/proc/self/cgroup": membership,
        f"/sys/fs/cgroup/{folder}{limit}": "1000",
        f"/sys/fs/cgroup/{folder}{usage}": "980",
    }

    def read_text(path):
        if path.as_posix() not in files:
            raise FileNotFoundError(path)
        return files[path.as_posix()]

    copy = Mock(side_effect=AssertionError("allocated before preflight"))
    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(shared, "_load_sealed_memfd", copy)
    owner.load()
    copy.assert_not_called()
    assert owner.state == "failed"
    assert "MemoryError" in owner.error and "33 bytes" in owner.error and "20 bytes" in owner.error


@pytest.mark.parametrize("limit", ["max", "4096"])
def test_owner_respects_smaller_host_budget(monkeypatch, limit):
    files = {
        "/proc/meminfo": "MemAvailable: 1 kB",
        "/proc/self/cgroup": "0::/",
        "/sys/fs/cgroup/memory.max": limit,
        "/sys/fs/cgroup/memory.current": "512",
    }
    monkeypatch.setattr(Path, "read_text", lambda path: files[path.as_posix()])
    assert shared._available_memory_bytes() == 1024


@linux_only
def test_retired_owner_cli_rejects_drain():
    result = subprocess.run(
        [sys.executable, "-m", "vllm_ascend.engram_node_shared", "drain", "--endpoint", "/unused"],
        capture_output=True,
        text=True,
        timeout=PROCESS_TIMEOUT,
    )
    assert result.returncode != 0
    assert "python -m vllm_ascend.shared_engram --backend a5" in result.stderr


@pytest.fixture
def ready_owner(checkpoint, capsys, monkeypatch):
    monkeypatch.setattr(shared, "ATTACH_TIMEOUT", PROCESS_TIMEOUT)
    endpoint = str(checkpoint / "owner.sock")
    with subprocess.Popen(
        [*CLI, "--model", str(checkpoint), "--endpoint", endpoint],
        stdout=subprocess.DEVNULL,
    ) as owner:
        try:
            run_cli("wait", "--endpoint", endpoint)
            yield owner, json.loads(capsys.readouterr().out)
        finally:
            if owner.poll() is None:
                owner.kill()


@linux_only
def test_guarded_drain(checkpoint, ready_owner, capsys):
    endpoint = str(checkpoint / "owner.sock")
    owner, status = ready_owner
    generation = status["generation"]
    assert generation and generation == shared._read_ready(endpoint)["generation"]

    def drain(*args):
        run_cli("drain", "--endpoint", endpoint, *args)

    for option in ("--generation", "--model"):
        with pytest.raises(SystemExit) as exit_status:
            drain(option, "")
        assert exit_status.value.code == 2 and "nonempty" in capsys.readouterr().err
        assert shared.request(endpoint, {"op": "status"})["state"] == "ready"

    with pytest.raises(RuntimeError, match="Engram generation mismatch"):
        drain("--generation", "previous")
    assert shared.request(endpoint, {"op": "status"})["state"] == "ready"

    with pytest.raises(FileNotFoundError):
        drain("--model", str(checkpoint / "missing"))
    assert shared.request(endpoint, {"op": "status"})["state"] == "ready"

    config = checkpoint / "config.json"
    original = config.read_bytes()
    config.write_bytes(original + b"\n")
    with pytest.raises(RuntimeError, match="Engram checkpoint mismatch"):
        drain("--generation", generation, "--model", str(checkpoint))
    assert shared.request(endpoint, {"op": "status"})["state"] == "ready"

    config.write_bytes(original)
    drain("--generation", generation, "--model", str(checkpoint))
    assert json.loads(capsys.readouterr().out)["state"] == "draining"
    assert owner.wait(timeout=PROCESS_TIMEOUT) == 0
    for operation in ("status", "drain"):
        with (
            patch.object(shared.time, "sleep", side_effect=AssertionError("unexpected retry")),
            pytest.raises(FileNotFoundError),
        ):
            run_cli(operation, "--endpoint", endpoint)


@pytest.mark.parametrize("fail_load", [False, True])
@linux_only
def test_load_publishes_only_complete_tables(checkpoint, monkeypatch, fail_load):
    owner = shared.NodeTableOwner(str(checkpoint / "owner.sock"), GENERATION, checkpoint)
    load_memfd = shared._load_sealed_memfd
    reached_scales = threading.Event()
    resume_loading = threading.Event()
    opened: list[int] = []

    def load_one(part):
        if part["name"] == SCALE:
            reached_scales.set()
            assert resume_loading.wait(timeout=10)
            if fail_load:
                raise OSError("scale load failed")
        fd = load_memfd(part)
        opened.append(fd)
        return fd

    monkeypatch.setattr(shared, "_load_sealed_memfd", load_one)
    loader = threading.Thread(target=owner.load)
    loader.start()
    try:
        assert reached_scales.wait(timeout=10)
        with owner.lock:
            status = owner.status()
        assert status["state"] == "loading"
        assert status["backing_inodes"] == {}
    finally:
        resume_loading.set()
        loader.join(timeout=10)
    assert not loader.is_alive()
    if fail_load:
        assert owner.state == "failed"
        assert owner.handles == {}
        for fd in opened:
            with pytest.raises(OSError):
                os.fstat(fd)
    else:
        try:
            assert owner.state == "ready"
            assert owner.handles == {TABLE: opened}
            assert len(owner.status()["backing_inodes"][TABLE]) == 2
        finally:
            for fd in opened:
                os.close(fd)


@linux_only
def test_failed_fd_delivery_drops_lease(checkpoint):
    owner = shared.NodeTableOwner(str(checkpoint / "owner.sock"), GENERATION, checkpoint)
    owner.load()
    client, server = socket.socketpair()
    connection = Mock(wraps=server)
    connection.sendmsg.side_effect = BrokenPipeError("FD delivery failed")
    try:
        with client, server:
            client.settimeout(2)
            shared._send_json(
                client,
                {
                    "op": "attach",
                    "version": shared.PROTOCOL_VERSION,
                    "generation": GENERATION,
                    "fingerprint": owner.layout["fingerprint"],
                    "key": TABLE,
                },
            )
            owner.handle(connection)
            assert not owner.leases
            assert shared._recv_json(client)["ok"]
            assert not shared._recv_json(client)["ok"]
    finally:
        for fd in owner.handles[TABLE]:
            os.close(fd)


@pytest.mark.parametrize("close_peer", [False, True])
@linux_only
def test_release_closes_descriptors_when_exchange_fails(close_peer):
    client, server = socket.socketpair()
    with client, server:
        fds = os.pipe()
        lease = shared.NodeTableLease.__new__(shared.NodeTableLease)
        lease.connection = client
        lease.fds = list(fds)
        lease.metadata = {"lease": "test"}
        if close_peer:
            server.close()
        else:
            server.shutdown(socket.SHUT_WR)
        with pytest.raises((OSError, EOFError)):
            lease.release()
        assert client.fileno() == -1
        assert lease.fds == []
        for fd in fds:
            with pytest.raises(OSError):
                os.fstat(fd)
        lease.release()


@linux_only
def test_drain_waits_for_disconnected_worker_to_exit(checkpoint, ready_owner):
    try:
        os.close(os.pidfd_open(os.getpid()))
    except OSError as exc:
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
