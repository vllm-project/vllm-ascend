# SPDX-License-Identifier: Apache-2.0
"""Protocol and packed-row checks, including the real native packer when built."""

import argparse
import ast
import importlib.util
import json
import os
import signal
import socket
import struct
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from safetensors.torch import save_file


@pytest.fixture
def rdma():
    package_spec = importlib.util.find_spec("vllm_ascend")
    assert package_spec is not None and package_spec.origin is not None
    package = Path(package_spec.origin).parent
    source = Path(os.getenv("ENGRAM_TEST_SOURCE", package / "models/deepseek_v41/engram/shared_rdma.py"))
    holder = ModuleType("_engram_rdma_ut")
    holder.__path__ = [str(source.parent)]
    sys.modules[holder.__name__] = holder
    spec = importlib.util.spec_from_file_location(f"{holder.__name__}.shared_rdma", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("backend", [None, "a2", "a3", "a5"])
def test_shared_engram_entry_dispatches_to_owner(rdma, monkeypatch, backend):
    calls = []
    monkeypatch.setitem(sys.modules, "vllm_ascend", ModuleType("vllm_ascend"))
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.shared_engram_rdma", SimpleNamespace(main=lambda: calls.append("rdma"))
    )
    entry = Path(rdma.__file__).resolve().parents[3] / "shared_engram.py"
    module = ast.parse(entry.read_text())
    dispatch = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "dispatch")
    namespace: dict[str, Any] = {"argparse": argparse, "main": lambda: calls.append("a3")}
    exec(compile(ast.Module(body=[dispatch], type_ignores=[]), str(entry), "exec"), namespace)
    argv = ["owner", "--help"] if backend is None else ["owner", "--backend", backend]
    monkeypatch.setattr(sys, "argv", argv)
    namespace["dispatch"]()
    assert calls == ["a3" if backend in (None, "a3") else "rdma"]


@pytest.mark.parametrize("remote", [False, True])
def test_gathered_layer_slice_preserves_row_stride(rdma, remote):
    source = Path(rdma.__file__).parent / "embedding.py"
    module = ast.parse(source.read_text())
    cls = next(
        node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "AscendParallelEngramEmbedding"
    )
    methods: list[ast.stmt] = [
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name in {"embed_gathered", "gather_rows"}
    ]
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(source), "exec"), namespace)
    indices = torch.arange(24).reshape(4, 2, 3)[:, 1, :]
    assert not indices.is_contiguous()
    cpu_ids = indices.clone() if remote else None

    def lookup(received, out, **kwargs):
        assert received.data_ptr() == indices.data_ptr()
        assert received.stride() == indices.stride()
        assert kwargs.get("cpu_ids") is cpu_ids
        out.copy_(received.unsqueeze(-1))

    embedding = SimpleNamespace(part_n_hash_cols=3, dim=1, n_hash_cols=3, dp_size=1, tp_size=1, lookup=lookup)
    embedding.gather_rows = namespace["gather_rows"].__get__(embedding)
    actual = namespace["embed_gathered"](embedding, indices, 4, cpu_ids=cpu_ids)
    torch.testing.assert_close(actual.float(), indices.unsqueeze(-1).float())


def test_control_round_trip_and_closed_connection(rdma):
    left, right = socket.socketpair()
    try:
        rdma._send(left, {"generation": "g", "count": 17})
        assert rdma._receive(right) == {"generation": "g", "count": 17}
        left.close()
        with pytest.raises(ConnectionError):
            rdma._receive(right)
    finally:
        left.close()
        right.close()


def test_oversized_control_is_rejected_before_payload(rdma):
    left, right = socket.socketpair()
    try:
        left.sendall(struct.pack("!I", rdma.MAX_CONTROL_BYTES + 1))
        with pytest.raises(ValueError, match="message size"):
            rdma._receive(right)
    finally:
        left.close()
        right.close()


def test_hixl_engine_passes_explicit_options_to_native(rdma, monkeypatch):
    calls = []

    class Function:
        def __init__(self, name):
            self.name = name

        def __call__(self, *args):
            if self.name.startswith("engram_hixl_create"):
                calls.append((self.name, *args[:-1]))
            return 0

    class Library:
        def __getattr__(self, name):
            function = Function(name)
            setattr(self, name, function)
            return function

    monkeypatch.setattr(rdma.ctypes, "CDLL", lambda path: Library())
    rdma.HixlEngine("owner:123", 2, "fake.so", listen_port=26666, device_roce=True)
    rdma.HixlEngine("owner:123", 2, "fake.so", listen_port=26666)
    rdma.HixlEngine("reader:123", 1, "fake.so", local_comm_res="/tmp/ub-{physical}.json")
    assert calls == [
        ("engram_hixl_create_roce", b"owner:123", 2, b"26666"),
        ("engram_hixl_create_v2", b"owner:123", 2, b"26666", None),
        ("engram_hixl_create_v2", b"reader:123", 1, None, b"/tmp/ub-{physical}.json"),
    ]


def test_reader_sends_physical_device_id(rdma, monkeypatch):
    client, server = socket.socketpair()
    monkeypatch.setattr(rdma.socket, "create_connection", lambda *args: client)
    monkeypatch.setattr(rdma, "_configure_socket", lambda wire, timeout=120: None)
    monkeypatch.setattr(rdma, "checkpoint_metadata", lambda model: {"id": "checkpoint"})
    monkeypatch.setattr(rdma, "_physical_device_id", lambda logical: {0: 7}[logical])
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_device=lambda: 0), raising=False)
    captured = []

    def serve():
        captured.append(rdma._receive(server))
        rdma._send(server, {"error": "stop after attach"})
        server.close()

    worker = threading.Thread(target=serve)
    worker.start()
    with pytest.raises(RuntimeError, match="stop after attach"):
        rdma.RemoteReader("model", "owner:123", capacity=1)
    worker.join(timeout=5)
    assert not worker.is_alive()
    assert captured[0]["physical_device"] == 7
    assert "device" not in captured[0]


@pytest.mark.parametrize("timeout_seconds", [None, 300])
def test_reader_preserves_control_socket_timeout(rdma, monkeypatch, timeout_seconds):
    expected = 120 if timeout_seconds is None else timeout_seconds
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as wire:

        def connect(address, timeout):
            assert timeout == expected
            wire.settimeout(timeout)
            return wire

        def attach(wire, message):
            assert wire.gettimeout() == expected
            assert wire.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) == 1
            raise RuntimeError("stop after socket setup")

        monkeypatch.setattr(rdma.socket, "create_connection", connect)
        monkeypatch.setattr(rdma, "_send", attach)
        monkeypatch.setattr(rdma, "_physical_device_id", lambda device: device)
        monkeypatch.setattr(torch, "npu", SimpleNamespace(current_device=lambda: 0), raising=False)
        with pytest.raises(RuntimeError, match="stop after socket setup"):
            rdma.RemoteReader("model", "owner:123", capacity=1, metadata={}, timeout_seconds=timeout_seconds)


def test_same_nic_reader_uses_another_owner_device(rdma, monkeypatch):
    monkeypatch.setattr(rdma, "_physical_device_id", lambda device: 10)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(device_count=lambda: 2), raising=False)
    created = []

    def engine(endpoint, device, library_path, *, listen_port, local_comm_res, device_roce):
        created.append((endpoint, device, listen_port, device_roce))
        return Mock(spec=["close"])

    monkeypatch.setattr(rdma, "HixlEngine", engine)
    with rdma.SharedOwner(
        "model",
        "127.0.0.1:0",
        "127.0.0.1:29501",
        listen_port=26666,
        device_roce=True,
        metadata={"tables": {}},
        table_loader=dict,
    ) as owner:
        assert owner.engine_for_reader("10.0.0.2", 10) == (owner.engine, owner.engine_endpoint)
        # Different visibility masks can map logical 0 to different physical IDs.
        assert owner.engine_for_reader("127.0.0.1", 11) == (owner.engine, owner.engine_endpoint)
        alternate = owner.engine_for_reader("127.0.0.1", 10)
        assert alternate[1] == "127.0.0.1:29502"
        assert owner.engine_for_reader("127.0.0.1", 10) == alternate
        assert created == [("127.0.0.1:29501", 0, 26666, True), ("127.0.0.1:29502", 1, 26666, True)]


@pytest.mark.parametrize("abrupt", [False, True])
def test_owner_retains_unacknowledged_stage(rdma, monkeypatch, abrupt):
    """A control EOF does not establish completion of a remote HIXL read."""
    owner = object.__new__(rdma.SharedOwner)
    owner.metadata = {"tables": {"1": {"row_bytes": 264}}}
    owner.shard = {"index": 0, "count": 1}
    owner.generation = "test-generation"
    owner.sessions, owner.retained, owner.lock, owner.pending_handlers = {}, [], threading.Lock(), 0
    stage, handle, deregistered = SimpleNamespace(data_ptr=lambda: 123), object(), []
    engine = SimpleNamespace(
        device=0,
        register=lambda tensor: handle,
        deregister=lambda value: deregistered.append(value),
    )
    owner.engine_for_reader = lambda address, device: (engine, "owner:29501")
    monkeypatch.setattr(rdma, "_configure_socket", lambda wire: None)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(set_device=lambda device: None), raising=False)
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: stage)
    client, server = socket.socketpair()
    worker = threading.Thread(target=rdma._OwnerConnection, args=(server, ("127.0.0.1", 1), owner))
    worker.start()
    try:
        rdma._send(client, {"op": "attach", "metadata": owner.metadata, "capacity": 1, "physical_device": 4})
        ready = rdma._receive(client)
        assert ready["generation"] == owner.generation
        if not abrupt:
            rdma._send(client, {"op": "close", "generation": owner.generation})
            assert rdma._receive(client) == {"closed": True}
    finally:
        client.close()
        worker.join(timeout=5)
    assert not worker.is_alive()
    assert not owner.sessions
    if abrupt:
        assert len(owner.retained) == 1
        assert owner.retained[0] == (engine, stage, handle)
        assert not deregistered
        with pytest.raises(RuntimeError, match="retained Engram leases"):
            owner.server_close()
    else:
        assert owner.retained == []
        assert deregistered == [handle]


@pytest.mark.parametrize("physical_device", [None, -1, True, "0"])
def test_owner_rejects_missing_or_invalid_physical_device(rdma, monkeypatch, physical_device):
    owner = object.__new__(rdma.SharedOwner)
    owner.metadata = {"tables": {"1": {"row_bytes": 264}}}
    owner.shard = {"index": 0, "count": 1}
    owner.sessions, owner.retained, owner.lock = {}, [], threading.Lock()
    monkeypatch.setattr(rdma, "_configure_socket", lambda wire: None)
    client, server = socket.socketpair()
    worker = threading.Thread(target=rdma._OwnerConnection, args=(server, ("127.0.0.1", 1), owner))
    worker.start()
    try:
        rdma._send(
            client, {"op": "attach", "metadata": owner.metadata, "capacity": 1, "physical_device": physical_device}
        )
        assert "physical device ID" in rdma._receive(client)["error"]
    finally:
        client.close()
        worker.join(timeout=5)
    assert not worker.is_alive()
    assert not owner.sessions and not owner.retained


def test_shutdown_tracks_attach_until_abrupt_disconnect(rdma, monkeypatch):
    owner = object.__new__(rdma.SharedOwner)
    owner.metadata = {"tables": {"1": {"row_bytes": 264}}}
    owner.shard = {"index": 0, "count": 1}
    owner.generation = "test-generation"
    owner.sessions, owner.retained, owner.lock, owner.pending_handlers = {}, [], threading.Lock(), 0
    started, release = threading.Event(), threading.Event()
    closed = []
    stage = SimpleNamespace(data_ptr=lambda: 123)

    def register(tensor):
        started.set()
        assert release.wait(5)
        return object()

    engine = SimpleNamespace(device=0, register=register, close=lambda: closed.append(True))
    owner.engine = engine
    owner.alternate_engine = None
    owner.engine_for_reader = lambda address, device: (engine, "owner:29501")
    monkeypatch.setattr(rdma, "_configure_socket", lambda wire: None)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(set_device=lambda device: None), raising=False)
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: stage)
    rdma.socketserver.ThreadingTCPServer.__init__(owner, ("127.0.0.1", 0), rdma._OwnerConnection)
    service = threading.Thread(target=owner.serve_forever)
    service.start()
    client = socket.create_connection(owner.server_address, timeout=5)
    try:
        rdma._send(client, {"op": "attach", "metadata": owner.metadata, "capacity": 1, "physical_device": 4})
        assert started.wait(5)
        owner.shutdown()
        service.join(timeout=5)
        assert not service.is_alive()
        assert owner.pending_handlers == 1 and not owner.sessions
        with pytest.raises(RuntimeError, match="retained Engram leases"):
            owner.server_close()
        assert not closed
        release.set()
        assert rdma._receive(client)["generation"] == owner.generation
        client.close()
        owner._threads.join()
        assert owner.pending_handlers == 0 and len(owner.retained) == 1
        with pytest.raises(RuntimeError, match="retained Engram leases"):
            owner.server_close()
        assert not closed
    finally:
        release.set()
        client.close()
        owner.retained.clear()
        owner.server_close()


def test_capacity_error_keeps_reader_closable(rdma, monkeypatch):
    reader = object.__new__(rdma.RemoteReader)
    reader.closed = reader.failed = False
    reader._operation_lock = threading.Lock()
    reader.capacity = 1
    reader.metadata = {"tables": {"1": {"rows": 4, "row_bytes": 264}}}
    reader.generation = "generation"
    calls = []
    reader._last_use = SimpleNamespace(synchronize=lambda: calls.append("sync"))
    reader.engine = SimpleNamespace(close=lambda: calls.append("engine.close"))
    reader.wire = SimpleNamespace(close=lambda: calls.append("wire.close"))
    reader.buffer = object()
    monkeypatch.setattr(rdma, "_send", lambda wire, msg: calls.append(msg))
    monkeypatch.setattr(rdma, "_receive", lambda wire: {"closed": True})
    table = SimpleNamespace(
        _checkpoint_key="layers.1.weight",
        num_embeddings=4,
        head_start=0,
        part_n_hash_cols=1,
        vocab_start_idx=0,
        vocab_end_idx=4,
    )
    indices = torch.tensor([[0], [1]])
    with pytest.raises(rdma.EngramCapacityError):
        reader.lookup(table, indices, None, cpu_ids=np.array([[0], [1]]))
    assert not calls and not reader.failed
    reader.close()
    assert reader.closed and calls == [
        "sync",
        "engine.close",
        {"op": "close", "generation": "generation"},
        "wire.close",
    ]


@pytest.mark.parametrize(
    "reader_path",
    [
        ("_engram_remote_reader",),
        ("model", "_engram_remote_reader"),
        ("language_model", "model", "_engram_remote_reader"),
    ],
)
@pytest.mark.parametrize("close_fails", [False, True])
def test_model_init_failure_retires_attached_reader(rdma, reader_io, reader_path, close_fails):
    path = Path(rdma.__file__).resolve().parents[1] / "engram_lifecycle.py"
    spec = importlib.util.spec_from_file_location("engram_lifecycle_test", path)
    assert spec is not None and spec.loader is not None
    lifecycle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lifecycle)
    lib, events, wires = reader_io
    lib.fail_send = close_fails
    reader = rdma.RemoteReader("model", "owner:1", capacity=1)

    class Model:
        @lifecycle.close_engram_on_init_failure(reader_path)
        def __init__(self):
            current: object = self
            for name in reader_path[:-1]:
                child = SimpleNamespace()
                setattr(current, name, child)
                current = child
            setattr(current, reader_path[-1], reader)
            raise ValueError("original model error")

    with pytest.raises(ValueError, match="original model error"):
        Model()
    assert events == [("attach", 0), "engine-close", ("close", 0)]
    assert reader.failed is close_fails
    assert reader.closed is not close_fails
    assert reader.buffer is None and wires[0].fileno() == -1
    assert reader not in rdma._held_readers


def test_model_init_cleanup_ignores_unattached_and_success(rdma):
    path = Path(rdma.__file__).resolve().parents[1] / "engram_lifecycle.py"
    spec = importlib.util.spec_from_file_location("engram_lifecycle_test", path)
    assert spec is not None and spec.loader is not None
    lifecycle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lifecycle)
    calls = []

    class Model:
        @lifecycle.close_engram_on_init_failure(("_engram_remote_reader",))
        def __init__(self, fail):
            if fail:
                raise ValueError("before attach")
            self._engram_remote_reader = SimpleNamespace(close=lambda: calls.append("closed"))

    with pytest.raises(ValueError, match="before attach"):
        Model(True)
    Model(False)
    assert not calls


def test_capacity_for_batch_keeps_default_and_expands_per_layer(rdma):
    assert rdma.capacity_for_batch(65536, 8192, [32, 32], 4) == 65536
    assert rdma.capacity_for_batch(65536, 9000, [32, 32], 4) == 72000
    assert rdma.capacity_for_batch(100000, 8192, [32, 32], 4) == 100000
    assert rdma.capacity_for_batch(65536, 32768, [32], 4) == 262144
    with pytest.raises(ValueError, match="262152.*262144"):
        rdma.capacity_for_batch(65536, 32769, [32], 4)
    with pytest.raises(ValueError, match="divisible"):
        rdma.capacity_for_batch(65536, 8192, [31], 4)


def test_lookup_plan_accepts_larger_capacity_and_rejects_overflow(rdma):
    tables: dict[str, np.ndarray] = {"1": np.empty((1, 264), dtype=np.uint8)}
    plan, count = rdma._lookup_plan({"op": "lookup", "layer": "1", "count": 72000}, tables, 72000)
    assert count == 72000 and plan[0][1] == 72000
    with pytest.raises(ValueError, match="lookup shape"):
        rdma._lookup_plan({"op": "lookup", "layer": "1", "count": 72001}, tables, 72000)


@pytest.mark.parametrize(
    "backend,options,device_roce",
    [
        ("a2", ["--listen-port", "26666"], True),
        ("a2", ["--local-comm-res", ""], True),
        ("a2", ["--local-comm-res", "device.json"], False),
        ("a5", [], False),
        ("a5", ["--fabric", "ub"], False),
    ],
)
def test_owner_ready_file_failure_stops_service(rdma, monkeypatch, tmp_path, backend, options, device_roce):
    stop = threading.Event()
    calls = []
    constructed = []

    class Owner:
        generation = "test"
        metadata = {}
        shard = {"index": 0, "count": 1}
        tables = {}
        sessions = {}
        retained = []
        pending_handlers = 0
        lock = threading.Lock()

        def __init__(self, *args, **kwargs):
            constructed.append(kwargs.get("device_roce", False))

        def serve_forever(self):
            stop.wait()
            calls.append("thread exited")

        def shutdown(self):
            calls.append("shutdown")
            stop.set()

        def server_close(self):
            calls.append("server_close")

    for name in (
        "vllm_ascend",
        "vllm_ascend.models",
        "vllm_ascend.models.deepseek_v41",
        "vllm_ascend.models.deepseek_v41.engram",
        "vllm_ascend.ops",
        "torch_npu",
    ):
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys.modules["vllm_ascend"], "ops", sys.modules["vllm_ascend.ops"], raising=False)
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.models.deepseek_v41.engram.shared_pool",
        SimpleNamespace(has_ple_checkpoint=lambda _: False),
    )
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.models.deepseek_v41.engram.shared_rdma", SimpleNamespace(SharedOwner=Owner)
    )
    monkeypatch.setattr(torch, "npu", SimpleNamespace(set_device=lambda device: None), raising=False)
    monkeypatch.setattr(torch, "set_num_threads", lambda count: None)
    monkeypatch.setattr(signal, "signal", lambda *args: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "owner",
            "--backend",
            backend,
            *options,
            "--model",
            "model",
            "--endpoint",
            "a:1",
            "--engine-endpoint",
            "a:2",
            "--ready-file",
            str(tmp_path / "ready.json"),
        ],
    )
    cli_path = Path(rdma.__file__).resolve().parents[3] / "shared_engram_rdma.py"
    spec = importlib.util.spec_from_file_location("test_engram_owner_cli", cli_path)
    assert spec is not None and spec.loader is not None
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    def fail_write(path, *args, **kwargs):
        raise PermissionError("ready file cannot be written")

    monkeypatch.setattr(Path, "write_text", fail_write)
    with pytest.raises(PermissionError, match="ready file cannot be written"):
        cli.main()
    assert calls == ["shutdown", "thread exited", "server_close"]
    sys.argv[-1] = str(tmp_path / "missing" / "ready.json")
    with pytest.raises(FileNotFoundError, match="parent directory"):
        cli.main()
    assert constructed == [device_roce]


@pytest.mark.parametrize("close_fails", [False, True])
def test_owner_table_load_failure_closes_or_retains_engine(rdma, monkeypatch, tmp_path, close_fails):
    (tmp_path / "index.json").write_text(json.dumps({"weight_map": {}}))
    monkeypatch.setattr(
        rdma,
        "checkpoint_metadata",
        lambda model: {"index_file": "index.json", "tables": {"1": {"rows": 1, "row_bytes": 264}}},
    )
    monkeypatch.setattr(rdma, "_physical_device_id", lambda device: device)
    calls = []

    class Engine:
        def __init__(self, *args, **kwargs):
            pass

        def close(self):
            calls.append("close")
            if close_fails:
                raise OSError("engine cleanup failed")

    monkeypatch.setattr(rdma, "HixlEngine", Engine)
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: (_ for _ in ()).throw(MemoryError("table failed")))
    try:
        with pytest.raises(MemoryError, match="table failed"):
            rdma.SharedOwner(str(tmp_path), "127.0.0.1:0", "127.0.0.1:1")
        assert calls == ["close"]
        assert len(rdma._held_owners) == int(close_fails)
    finally:
        rdma._held_owners.clear()


def test_owner_bind_failure_closes_socket_and_engine(rdma, monkeypatch, tmp_path):
    (tmp_path / "index.json").write_text(json.dumps({"weight_map": {}}))
    monkeypatch.setattr(rdma, "checkpoint_metadata", lambda model: {"index_file": "index.json", "tables": {}})
    monkeypatch.setattr(rdma, "_physical_device_id", lambda device: device)
    closed, sockets = [], []
    monkeypatch.setattr(rdma, "HixlEngine", lambda *args, **kwargs: SimpleNamespace(close=lambda: closed.append(True)))

    def fail_bind(owner):
        sockets.append(owner.socket)
        raise OSError("bind failed")

    monkeypatch.setattr(rdma.socketserver.TCPServer, "server_bind", fail_bind)
    with pytest.raises(OSError, match="bind failed"):
        rdma.SharedOwner(str(tmp_path), "127.0.0.1:0", "127.0.0.1:1")
    assert closed == [True] and sockets[0].fileno() == -1


def test_ub_reader_reuses_owner_engine_without_second_npu(rdma, monkeypatch):
    owner = object.__new__(rdma.SharedOwner)
    owner.server_address = ("10.0.0.1", 29500)
    owner.device = 0
    owner.engine = object()
    owner.engine_endpoint = "10.0.0.1:29501"
    owner.fabric = "ub"
    monkeypatch.setattr(torch, "npu", SimpleNamespace(device_count=lambda: 1), raising=False)
    assert owner.engine_for_reader("10.0.0.1", 0) == (owner.engine, owner.engine_endpoint)


def test_both_layers_keep_token_and_head_order_in_one_copy(rdma):
    hashes = torch.tensor(
        [[[0, 10, -1, 13], [20, 21, 22, 23]], [[30, 31, 32, 33], [40, -1, 42, 43]]], dtype=torch.int32
    )
    copied = rdma.RemoteReader.copy_hashes(hashes, 1, 2)
    assert copied.dtype == np.int64
    np.testing.assert_array_equal(copied[:, 0], [[10, -1], [31, 32]])
    np.testing.assert_array_equal(copied[:, 1], [[21, 22], [-1, 42]])


def test_three_owner_routing_restores_order_and_masks_invalid_ids(rdma, monkeypatch):
    fake_kernel = ModuleType("vllm_ascend.ops.triton.engram_lookup")
    monkeypatch.setattr(
        fake_kernel,
        "dequantize_packed_engram",
        lambda packed, out, count, *_: out.copy_(packed[:count].view(-1, 1).expand_as(out)),
        raising=False,
    )
    monkeypatch.setitem(sys.modules, fake_kernel.__name__, fake_kernel)
    syncs = []
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            Event=lambda: SimpleNamespace(record=lambda stream: None, synchronize=lambda: syncs.append("sync")),
            current_stream=lambda: None,
        ),
        raising=False,
    )
    readers, transfers = [], []
    for owner_id in range(3):
        reader = object.__new__(rdma.RemoteReader)
        reader.shard = {"index": owner_id, "count": 3}
        reader.metadata = {
            "tables": {
                "1": {"rows": 10, "row_bytes": 1, "scale_dtype": "F32"},
                "14": {"rows": 10, "row_bytes": 1, "scale_dtype": "F32"},
            }
        }
        reader.capacity = 32
        reader.closed = reader.failed = False
        reader._operation_lock = threading.Lock()
        reader.buffer = torch.empty(32, dtype=torch.uint8)
        first, _ = rdma.shard_range(10, owner_id, 3)

        def transfer(request, ids, size, *, r=reader, start=first):
            transfers.append(r)
            values, offset = [], 0
            for entry in request["lookups"]:
                count = entry["count"]
                chunk = ids[offset : offset + count]
                offset += count
                base = 100 if entry["layer"] == "14" else 0
                values.append(torch.as_tensor(chunk + start + 1 + base, dtype=torch.uint8))
            r.buffer[:size].copy_(torch.cat(values))

        reader._transfer_rows = transfer
        readers.append(reader)
    sharded = object.__new__(rdma.ShardedRemoteReader)
    sharded.readers, sharded.capacity = readers, 32
    sharded._last_use = None
    sharded._operation_lock = threading.Lock()
    sharded._closing = False
    tables = [
        SimpleNamespace(
            _checkpoint_key=f"layers.{layer}.engram.embed.weight",
            num_embeddings=10,
            head_start=0,
            part_n_hash_cols=2,
            vocab_start_idx=1,
            vocab_end_idx=10,
            dim=2,
        )
        for layer in (1, 14)
    ]
    hashes = torch.tensor([[[0, 3], [9, 4]], [[6, 3], [-1, 7]]], dtype=torch.int64)
    outputs = sharded.lookup_layers(tables, hashes, hashes.numpy())
    torch.testing.assert_close(outputs[0][:, :, 0], torch.tensor([[0, 4], [7, 4]], dtype=torch.bfloat16))
    layer14 = torch.tensor([[10, 5], [0, 8]], dtype=torch.bfloat16)
    layer14 += torch.where(layer14 != 0, torch.tensor(100, dtype=torch.bfloat16), torch.tensor(0, dtype=torch.bfloat16))
    torch.testing.assert_close(outputs[1][:, :, 0], layer14)
    assert all(torch.equal(output[:, :, 0], output[:, :, 1]) for output in outputs)
    # Owners share one receive buffer: wait once before each overwrite, never per owner path.
    assert 1 < len(transfers) < len(readers)
    assert len(syncs) == len(transfers) - 1
    assert all(getattr(reader, "_last_use", None) is None for reader in readers)


def test_shard_ranges_cover_uneven_table(rdma):
    assert [rdma.shard_range(10, i, 3) for i in range(3)] == [(0, 3), (3, 6), (6, 10)]
    with pytest.raises(ValueError):
        rdma.shard_range(2, 0, 3)


@pytest.fixture
def reader_io(rdma, monkeypatch):
    """Drive real reader constructors with CPU buffers and simulated owner and HIXL I/O."""
    metadata = {"tables": {"2": {"row_bytes": 288}}}
    monkeypatch.setattr(rdma, "checkpoint_metadata", lambda model: metadata)
    monkeypatch.setattr(rdma, "_physical_device_id", lambda device: device)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_device=lambda: 0), raising=False)
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda shape, dtype, device: empty(shape, dtype=dtype))
    events: list[Any] = []
    wires = []
    replies = {}
    lib = Mock()

    def connect(address, timeout):
        wire = socket.socket()
        wire.bind(("127.0.0.1", 0))
        wires.append(wire)
        return wire

    def send(wire, message):
        index = wires.index(wire)
        events.append((message["op"], index))
        if message["op"] == "attach":
            replies[wire] = dict(
                metadata=message["metadata"],
                generation=str(index),
                engine=f"owner:{index}",
                address=1,
                shard={"index": index, "count": lib.owner_count},
                batch_lookup=True,
            )
        else:
            assert message == {"op": "close", "generation": str(index)}
            if lib.fail_send:
                raise OSError("connection lost")
            replies[wire] = {"closed": index != lib.fail_ack_at}

    def receive(wire):
        reply = replies.pop(wire)
        if "closed" in reply and lib.timeout_on_close:
            raise TimeoutError("owner did not reply")
        return reply

    def create(*args):
        args[-1]._obj.value = 1
        return 0

    def close(handle):
        events.append("engine-close")
        return int(lib.fail_close)

    lib.owner_count = 3
    lib.fail_close = False
    lib.fail_send = False
    lib.timeout_on_close = False
    lib.fail_ack_at = None
    lib.engram_hixl_create_roce.side_effect = lib.engram_hixl_create_v2.side_effect = create
    lib.engram_hixl_register.return_value = 0
    lib.engram_hixl_connect.return_value = 0
    lib.engram_hixl_close.side_effect = close
    lib.engram_hixl_error.return_value = b"close failed"
    monkeypatch.setattr(rdma.ctypes, "CDLL", lambda path: lib)
    monkeypatch.setattr(rdma.socket, "create_connection", connect)
    monkeypatch.setattr(rdma, "_send", send)
    monkeypatch.setattr(rdma, "_receive", receive)
    yield lib, events, wires
    for wire in wires:
        wire.close()
    rdma._held_readers.clear()


@pytest.mark.parametrize(
    "device,resource,ple,roce",
    [
        ("A2", None, False, True),
        ("A2", "dev.json", False, False),
        ("A5", None, False, False),
        ("A2", None, True, False),
    ],
)
def test_reader_selects_transport_before_registration(rdma, reader_io, monkeypatch, device, resource, ple, roce):
    from vllm_ascend.device import hardware_profile
    from vllm_ascend.device.hardware import AscendDeviceType

    lib, _, _ = reader_io
    profile = hardware_profile.get_hardware_profile(AscendDeviceType[device])
    monkeypatch.setattr(hardware_profile, "_CURRENT_HARDWARE_PROFILE", profile)
    metadata = {"tables": {"ple": {"row_bytes": 256}}} if ple else None
    reader = rdma.RemoteReader("model", "owner:1", capacity=1, local_comm_res=resource, metadata=metadata)
    reader.close()
    assert lib.engram_hixl_create_roce.called is roce
    assert lib.engram_hixl_create_v2.called is not roce
    if resource:
        assert lib.engram_hixl_create_v2.call_args.args[3] == resource.encode()


@pytest.mark.parametrize("stage", ["initialize", "register"])
@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("timeout_on_close", [False, True])
def test_engine_setup_failure_retires_first_lease(rdma, reader_io, stage, sharded, timeout_on_close):
    lib, events, wires = reader_io
    lib.owner_count = 2 if sharded else 1
    lib.timeout_on_close = timeout_on_close
    if stage == "register":
        lib.engram_hixl_register.return_value = 503900
        error = "HIXL RegisterMem rc=503900"
    else:
        for create in (lib.engram_hixl_create_roce, lib.engram_hixl_create_v2):
            create.side_effect = None
            create.return_value = 1
        error = "HIXL Initialize failed"
    lib.engram_hixl_error.return_value = error.encode()
    with pytest.raises(RuntimeError, match=error):
        if sharded:
            rdma.ShardedRemoteReader("model", ["a:1", "b:2"], capacity=1)
        else:
            rdma.RemoteReader("model", "a:1", capacity=1)
    lib.engram_hixl_connect.assert_not_called()
    cleanup = ["engine-close"] if stage == "register" else []
    assert events == [("attach", 0), *cleanup, ("close", 0)]
    assert wires[0].fileno() == -1 and not rdma._held_readers


@pytest.mark.parametrize("owners,cleanup_error", [(1, None), (2, None), (2, "close"), (2, "ack")])
def test_connect_failure_rolls_back_attached_leases(rdma, reader_io, owners, cleanup_error):
    lib, events, wires = reader_io
    lib.owner_count = owners
    lib.fail_close = cleanup_error == "close"
    lib.fail_ack_at = 0 if cleanup_error == "ack" else None
    lib.engram_hixl_connect.side_effect = [0] * (owners - 1) + [503900]
    lib.engram_hixl_error.side_effect = [b"HIXL Connect rc=503900", b"close failed"]
    with pytest.raises(RuntimeError, match="HIXL Connect rc=503900"):
        if owners == 1:
            rdma.RemoteReader("model", "owner:1", capacity=1)
        else:
            rdma.ShardedRemoteReader("model", ["owner:1", "owner:2"], capacity=1)
    expected = [] if lib.fail_close else [("close", i) for i in range(owners)]
    assert events == [("attach", i) for i in range(owners)] + ["engine-close", *expected]
    held = {reader.generation for reader in rdma._held_readers}
    assert held == ({"0", "1"} if cleanup_error == "close" else set())
    assert all(reader.failed and reader.buffer is not None for reader in rdma._held_readers)
    assert {str(i) for i, wire in enumerate(wires) if wire.fileno() != -1} == held


@pytest.mark.parametrize("timeout_seconds", [None, 300])
def test_multi_owner_reuses_transport_and_retires_all_leases(rdma, reader_io, timeout_seconds):
    lib, events, wires = reader_io
    multi = rdma.ShardedRemoteReader("model", ["a:1", "b:2", "c:3"], capacity=16, timeout_seconds=timeout_seconds)
    assert [wire.gettimeout() for wire in wires] == [timeout_seconds or 120] * 3
    assert all(r.engine is multi.readers[0].engine and r.buffer is multi.readers[0].buffer for r in multi.readers)
    assert lib.engram_hixl_register.call_count == 1
    multi.close()
    multi.close()
    assert events == [
        ("attach", 0),
        ("attach", 1),
        ("attach", 2),
        "engine-close",
        ("close", 0),
        ("close", 1),
        ("close", 2),
    ]
    assert all(wire.fileno() == -1 for wire in wires)


@pytest.mark.parametrize("code_dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("scale_dtype", [torch.float32, torch.float8_e8m0fnu])
def test_owner_loads_only_its_checkpoint_rows(rdma, tmp_path, monkeypatch, code_dtype, scale_dtype):
    config = {"text_config": {"engram_head_dim": 256, "engram_layer_ids": [1], "engram_num_embeddings": [10]}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    weight_key, scale_key = "layers.1.engram.embed.weight", "layers.1.engram.embed.scale"
    index = {"weight_map": {weight_key: "weights.safetensors", scale_key: "weights.safetensors"}}
    (tmp_path / "quant_model_weights.safetensors.index.json").write_text(json.dumps(index))
    weights = (torch.arange(10 * 256).reshape(10, 256).float() % 100).to(code_dtype)
    scales = torch.ones((10, 8), dtype=torch.float32).to(scale_dtype)
    save_file({weight_key: weights, scale_key: scales}, tmp_path / "weights.safetensors")
    monkeypatch.setattr(rdma, "_physical_device_id", lambda device: device)
    monkeypatch.setattr(rdma, "HixlEngine", lambda *args, **kwargs: SimpleNamespace(close=lambda: None))
    owner = rdma.SharedOwner(tmp_path, "127.0.0.1:0", "127.0.0.1:1", shard_index=1, shard_count=3)
    try:
        assert owner.shard == {"index": 1, "count": 3}
        assert owner.tables["1"].shape == (3, 256 + scales.element_size() * 8)
        torch.testing.assert_close(owner.tables["1"][:, :256], weights[3:6].view(torch.uint8))
        torch.testing.assert_close(owner.tables["1"][:, 256:], scales[3:6].contiguous().view(torch.uint8))
    finally:
        owner.server_close()


def test_batch_reader_falls_back_without_touching_transport(rdma):
    reader = object.__new__(rdma.RemoteReader)
    reader.closed = reader.failed = False
    reader._operation_lock = threading.Lock()
    reader.supports_batch = False
    tables = [SimpleNamespace(part_n_hash_cols=6)] * 2
    hashes = torch.empty((4, 2, 24), dtype=torch.int64)
    assert reader.lookup_layers(tables, hashes, None) is None
    reader.supports_batch = True
    reader.capacity = 47
    assert reader.lookup_layers(tables, hashes, None) is None


@pytest.mark.parametrize("fence_fails", [False, True])
def test_close_fences_only_owned_buffer_before_retiring_lease(rdma, reader_io, fence_fails):
    _, events, wires = reader_io
    reader = rdma.RemoteReader("model", "owner:1", capacity=1)

    def synchronize():
        events.append("last_use")
        if fence_fails:
            raise RuntimeError("buffer still in use")

    reader._last_use = SimpleNamespace(synchronize=synchronize)
    if fence_fails:
        with pytest.raises(RuntimeError, match="buffer still in use"):
            reader.close()
        assert events == [("attach", 0), "last_use"]
        assert reader in rdma._held_readers and reader.buffer is not None
        assert wires[0].fileno() != -1
        return
    reader.close()
    reader.close()
    assert events == [("attach", 0), "last_use", "engine-close", ("close", 0)]
    assert reader.closed and reader.buffer is None and wires[0].fileno() == -1


def test_failed_read_retains_buffer_and_rejects_reuse(rdma, monkeypatch):
    import weakref

    reader = object.__new__(rdma.RemoteReader)
    reader.closed = reader.failed = False
    reader._operation_lock = threading.Lock()
    reader.buffer = object()
    reader._lookup_ids = lambda *args: ("1", {"row_bytes": 264}, np.array([1], dtype=np.int64))
    reader._transfer_rows = lambda *args: (_ for _ in ()).throw(TimeoutError("READ may be in flight"))
    with pytest.raises(TimeoutError):
        reader.lookup(None, None, None)
    assert reader.failed and reader in rdma._held_readers and reader.buffer is not None
    with pytest.raises(RuntimeError, match="failed or closed"):
        reader.lookup(None, None, None)
    with pytest.raises(RuntimeError, match="external recovery"):
        reader.close()
    reference = weakref.ref(reader)
    del reader
    assert reference() is not None
    rdma._held_readers.clear()


@pytest.mark.parametrize(
    "lookups",
    [
        [],
        [{"layer": "missing", "count": 1}],
        [{"layer": "1", "count": True}],
        [{"layer": "1", "count": 2}, {"layer": "1", "count": 1}],
        [{"layer": "1", "count": 4}, {"layer": "14", "count": 3}],
    ],
)
def test_batch_plan_rejects_invalid_layout_before_ids(rdma, lookups):
    tables = {"1": torch.empty((4, 264), dtype=torch.uint8), "14": torch.empty((5, 288), dtype=torch.uint8)}
    with pytest.raises(ValueError):
        rdma._lookup_plan(dict(op="lookup_batch", lookups=lookups), tables, 6)


def test_worker_continues_cleanup_when_reader_close_fails(monkeypatch):
    from vllm.v1.worker import gpu_worker

    from vllm_ascend.worker import worker as worker_module

    events = []

    def fail_close():
        events.append("reader")
        raise RuntimeError("reader close failed")

    worker = worker_module.NPUWorker.__new__(worker_module.NPUWorker)
    worker._static_kernel_runtime_initialized = False
    model = torch.nn.Module()
    model.close_shared_engram = fail_close
    worker.model_runner = SimpleNamespace(
        model=model,
        shutdown=lambda: events.append("runner"),
    )
    worker.profiler = None
    worker.weight_transfer_engine = None
    worker.elastic_ep_executor = SimpleNamespace(shutdown=lambda: events.append("elastic_ep"))
    monkeypatch.setattr(gpu_worker, "ensure_kv_transfer_shutdown", lambda: events.append("kv"))
    monkeypatch.setattr(gpu_worker, "ensure_ec_transfer_shutdown", lambda: events.append("ec"))
    with pytest.raises(RuntimeError, match="reader close failed"):
        worker.shutdown()
    assert events == ["reader", "kv", "ec", "elastic_ep", "runner"]


def test_checkpoint_samples_detect_same_metadata_changed_weights(rdma, tmp_path):
    config = {"text_config": {"engram_head_dim": 256, "engram_layer_ids": [1], "engram_num_embeddings": [4]}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    weight_key, scale_key = "layers.1.engram.embed.weight", "layers.1.engram.embed.scale"
    index = {"weight_map": {weight_key: "weights.safetensors", scale_key: "weights.safetensors"}}
    (tmp_path / "quant_model_weights.safetensors.index.json").write_text(json.dumps(index))
    weights = torch.arange(4 * 256).reshape(4, 256).to(torch.int8)
    scales = torch.ones((4, 8), dtype=torch.float32)
    save_file({weight_key: weights, scale_key: scales}, tmp_path / "weights.safetensors")
    # Worker initialization supplies a non-CPU default device. Sampling must
    # not materialize the table there before selecting the requested rows.
    with torch.device("meta"):
        first = rdma.checkpoint_metadata(tmp_path)
    weights[0, 0] += 1
    save_file({weight_key: weights, scale_key: scales}, tmp_path / "weights.safetensors")
    second = rdma.checkpoint_metadata(tmp_path)
    assert first["protocol"] == second["protocol"] == 2
    assert first["identity"] == second["identity"]
    assert first["tables"]["1"]["samples"] != second["tables"]["1"]["samples"]
    assert second["tables"]["1"]["row_bytes"] == 288


@pytest.mark.parametrize("index_name", ["quant_model_weights.safetensors.index.json", "model.safetensors.index.json"])
def test_fp8_checkpoint_preserves_code_dtype_and_index(rdma, tmp_path, index_name):
    config = {"text_config": {"engram_head_dim": 256, "engram_layer_ids": [1], "engram_num_embeddings": [4]}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    weight_key, scale_key = "layers.1.engram.embed.weight", "layers.1.engram.embed.scale"
    index = {"weight_map": {weight_key: "weights.safetensors", scale_key: "weights.safetensors"}}
    (tmp_path / index_name).write_text(json.dumps(index))
    codes = torch.arange(-128, 128).float().div(8).repeat(4, 1).to(torch.float8_e4m3fn)
    save_file({weight_key: codes, scale_key: torch.ones(4, 8)}, tmp_path / "weights.safetensors")
    metadata = rdma.checkpoint_metadata(tmp_path)
    assert metadata["index_file"] == index_name
    assert metadata["tables"]["1"]["code_dtype"] == "F8_E4M3"
    # Equal raw bytes reinterpreted as INT8 must not attach as the same table.
    save_file({weight_key: codes.view(torch.int8), scale_key: torch.ones(4, 8)}, tmp_path / "weights.safetensors")
    assert metadata != rdma.checkpoint_metadata(tmp_path)


def test_sharded_reader_rejects_closed_or_failed_before_empty_lookup(rdma):
    for closed, failed in ((True, False), (False, True)):
        reader = object.__new__(rdma.ShardedRemoteReader)
        reader.readers = [SimpleNamespace(closed=closed, failed=failed)]
        reader._closing = False
        reader._operation_lock = threading.Lock()
        reader.capacity = 1
        with pytest.raises(RuntimeError, match="failed or closed"):
            reader._lookup([], [], [], [])
        with pytest.raises(RuntimeError, match="failed or closed"):
            reader.lookup_layers([], SimpleNamespace(shape=(2,)), None)


@pytest.mark.parametrize("endpoints", [[], ["owner:1"]])
def test_sharded_reader_rejects_fewer_than_two_endpoints(rdma, endpoints):
    with pytest.raises(ValueError, match="at least two owners"):
        rdma.ShardedRemoteReader("model", endpoints, capacity=1)


def test_sharded_reader_retires_later_owners_after_partial_close(rdma, reader_io):
    lib, events, wires = reader_io
    lib.fail_ack_at = 1
    reader = rdma.ShardedRemoteReader("model", ["a:1", "b:2", "c:3"], capacity=16)
    with pytest.raises(RuntimeError, match="owner did not retire"):
        reader.close()
    assert events[3:] == ["engine-close", ("close", 0), ("close", 1), ("close", 2)]
    assert reader.readers[0].closed and reader.readers[2].closed
    assert not reader.readers[1].closed and reader.readers[1].failed
    assert all(shard.buffer is None for shard in reader.readers)
    assert all(wire.fileno() == -1 for wire in wires) and not rdma._held_readers
    with pytest.raises(RuntimeError, match="external recovery"):
        reader.close()
    with pytest.raises(RuntimeError, match="failed or closed"):
        reader._lookup([], [], [], [])
