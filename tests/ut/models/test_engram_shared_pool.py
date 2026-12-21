# SPDX-License-Identifier: Apache-2.0
"""Real TCP lifecycle tests with a fake allocation backend; no NPU needed."""

import ast
import hashlib
import importlib
import importlib.util
import json
import socket
import sys
import threading
import types
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from vllm_ascend.ascend_config import SharedEngramConfig


@pytest.fixture
def pool_module(monkeypatch):
    package = types.ModuleType("_shared_pool_ut")
    package.__path__ = [str(Path(__file__).resolve().parents[3] / "vllm_ascend/models/deepseek_v41/engram")]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    module = importlib.import_module("_shared_pool_ut.shared_pool")

    class Buffer:
        def __init__(self, *args, **kwargs):
            self.closed = False
            self.fail_release = False

        def view(self, start, end):
            return types.SimpleNamespace(close=lambda: None)

        def close(self):
            if self.fail_release:
                raise RuntimeError("device release failed")
            self.closed = True

    monkeypatch.setattr(module, "MappedHostBuffer", Buffer)

    class Runtime:
        @staticmethod
        def acquire(*args, **kwargs):
            return types.SimpleNamespace(rank=0, close=lambda: None)

    monkeypatch.setattr(module, "MemfabricRuntime", Runtime)
    yield module
    for name in list(sys.modules):
        if name.startswith("_shared_pool_ut."):
            sys.modules.pop(name)


def free_endpoint():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return f"127.0.0.1:{sock.getsockname()[1]}"


@pytest.mark.parametrize(
    "indices",
    [
        ("quant_model_weights.safetensors.index.json",),
        ("model.safetensors.index.json",),
        ("model.safetensors.index.json", "quant_model_weights.safetensors.index.json"),
    ],
)
def test_legacy_checkpoint_identity_is_unchanged(pool_module, tmp_path, indices):
    expected = hashlib.sha256()
    for name in ("config.json", *indices):
        (tmp_path / name).write_bytes(b"{}")
        expected.update(name.encode())
        expected.update(b"{}")
    assert pool_module.checkpoint_identity(tmp_path) == expected.hexdigest()


def lifecycle_decorator():
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/deepseek_v41/engram_lifecycle.py"
    spec = importlib.util.spec_from_file_location("_engram_lifecycle_ut", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.close_engram_on_init_failure


@pytest.fixture
def owner(pool_module, tmp_path):
    owner = pool_module.SharedPoolOwner(free_endpoint(), "model-a", device="npu:0")
    owner.add("codes", 32, 256, torch.int8)
    owner.ready()
    yield owner
    owner.close(timeout=2)


def test_identity_rejection_does_not_hold_lease(pool_module, owner):
    with pytest.raises(ValueError, match="model-compatible"):
        pool_module.SharedPoolClient(owner.endpoint, "model-b", device="npu:0")
    owner.close(timeout=1)
    assert owner.closed


def test_endpoint_discovery_requires_ready_and_identity(pool_module, tmp_path):
    owner = pool_module.SharedPoolOwner(free_endpoint(), "model-a", device="npu:0")
    try:
        owner.add("codes", 32, 256, torch.int8)
        with pytest.raises(ValueError, match="not ready"):
            pool_module.SharedPoolClient(owner.endpoint, "model-a", device="npu:0")
        owner.ready()
        client = pool_module.SharedPoolClient(owner.endpoint, "model-a", device="npu:0")
        assert client.manifest["generation"] == owner.generation
        assert "token" not in client.manifest
        client.close()
    finally:
        owner.close(timeout=1)


def test_new_owner_has_new_generation(pool_module):
    endpoint = free_endpoint()
    owner = pool_module.SharedPoolOwner(endpoint, "model-a", device="npu:0")
    first = owner.generation
    owner.close(timeout=1)
    other = pool_module.SharedPoolOwner(free_endpoint(), "model-a", device="npu:0")
    try:
        assert other.generation != first
    finally:
        other.close(timeout=1)


def test_default_store_never_uses_control_port(pool_module, monkeypatch):
    endpoint = free_endpoint()
    control_port = int(endpoint.rsplit(":", 1)[1])
    real_socket = socket.socket

    class Socket:
        def __init__(self, *args, **kwargs):
            self.socket = real_socket(*args, **kwargs)

        def bind(self, address):
            if address[1] == 0:
                try:
                    return self.socket.bind((address[0], control_port))
                except OSError:
                    pass
            return self.socket.bind(address)

        def __getattr__(self, name):
            return getattr(self.socket, name)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.socket.close()

    monkeypatch.setattr(pool_module.socket, "socket", Socket)
    owner = pool_module.SharedPoolOwner(endpoint, "model-a", device="npu:0")
    try:
        assert owner.manifest["memfabric"]["store_url"] != f"tcp://{endpoint}"
    finally:
        owner.close(timeout=1)


def test_same_store_endpoint_rejected_without_leaking_listener(pool_module):
    endpoint = free_endpoint()
    with pytest.raises(ValueError, match="endpoints must differ"):
        pool_module.SharedPoolOwner(endpoint, "model-a", device="npu:0", store_url=f"tcp://{endpoint}")
    with socket.socket() as probe:
        probe.bind(pool_module.parse_endpoint(endpoint))


def test_failed_release_ack_wakes_draining_owner(pool_module, owner, monkeypatch):
    client = pool_module.SharedPoolClient(owner.endpoint, "model-a", device="npu:0")
    original_send = pool_module._send
    ack_attempted = threading.Event()
    completed = threading.Event()
    notified = threading.Event()
    waiting = threading.Event()
    original_wait = owner._condition.wait

    def wait(timeout):
        waiting.set()
        result = original_wait(timeout)
        if result:
            notified.set()
        return result

    def send(wire, message):
        if message == {"released": True}:
            ack_attempted.set()
            raise OSError("connection lost while acknowledging release")
        return original_send(wire, message)

    monkeypatch.setattr(pool_module, "_send", send)
    monkeypatch.setattr(owner._condition, "wait", wait)

    def close_owner():
        owner.close(timeout=2)
        completed.set()

    drain = threading.Thread(target=close_owner)
    drain.start()
    assert waiting.wait(1)
    pool_module._send(client._wire, {"op": "release", "generation": client.manifest["generation"]})
    assert ack_attempted.wait(1)
    assert notified.wait(1), "owner was not notified when release acknowledgement failed"
    assert completed.wait(2)
    drain.join()
    client._wire.close()
    client._conn.close()


def test_blocked_release_ack_does_not_hold_owner_lock(pool_module, owner, monkeypatch):
    client = pool_module.SharedPoolClient(owner.endpoint, "model-a", device="npu:0")
    original_send = pool_module._send
    ack_started = threading.Event()
    unblock_ack = threading.Event()

    def send(wire, message):
        if message == {"released": True}:
            ack_started.set()
            assert unblock_ack.wait(3)
        return original_send(wire, message)

    monkeypatch.setattr(pool_module, "_send", send)
    pool_module._send(client._wire, {"op": "release", "generation": client.manifest["generation"]})
    assert ack_started.wait(1)
    completed = threading.Event()

    def close_owner():
        owner.close(timeout=1)
        completed.set()

    drain = threading.Thread(target=close_owner)
    drain.start()
    try:
        assert completed.wait(1.5), "blocked acknowledgement held the owner lock"
    finally:
        unblock_ack.set()
        drain.join(timeout=2)
        client._wire.close()
        client._conn.close()


def test_stale_generation_release_does_not_retire_lease(pool_module, owner):
    client = pool_module.SharedPoolClient(owner.endpoint, "model-a", device="npu:0")
    pool_module._send(client._wire, {"op": "release", "generation": "stale"})
    with pytest.raises(ConnectionError):
        pool_module._receive(client._wire)
    with pytest.raises(TimeoutError):
        owner.close()
    client._wire.close()
    client._conn.close()
    # Fake-storage test only: the simulated reader never created a device mapping.
    with owner._condition:
        owner._leases.clear()
    owner.close(timeout=1)


def test_owner_cli_uses_shared_backend_and_endpoint(pool_module, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm_ascend.models.deepseek_v41.engram.shared_pool", pool_module)
    monkeypatch.setitem(sys.modules, "torch_npu", types.ModuleType("torch_npu"))
    package = types.ModuleType("vllm_ascend")
    package.__path__ = []
    ops = types.ModuleType("vllm_ascend.ops")
    monkeypatch.setattr(package, "ops", ops, raising=False)
    monkeypatch.setitem(sys.modules, "vllm_ascend", package)
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops", ops)
    monkeypatch.setattr(torch, "npu", types.SimpleNamespace(set_device=lambda _: None), raising=False)
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/shared_engram.py"
    spec = importlib.util.spec_from_file_location("_shared_engram_cli_ut", path)
    assert spec is not None and spec.loader is not None
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setattr(cli.signal, "signal", lambda *args: None)
    monkeypatch.setattr(cli, "threading", types.SimpleNamespace(Event=lambda: types.SimpleNamespace(wait=lambda: None)))
    monkeypatch.setattr(cli, "checkpoint_identity", lambda _: "model-a")
    monkeypatch.setattr(cli, "load_tables", lambda *args: None)
    captured = []

    class Owner:
        closed = False
        generation = "generation"

        def __init__(self, endpoint, identity, **kwargs):
            captured.append((endpoint, identity, kwargs))

        def ready(self):
            pass

        def close(self, timeout):
            self.closed = True

    monkeypatch.setattr(cli, "SharedPoolOwner", Owner)
    monkeypatch.setattr(
        sys, "argv", ["shared_engram", "--backend", "a3", "--model", "model", "--endpoint", "owner:29500"]
    )
    cli.main()
    assert captured == [
        (
            "owner:29500",
            "model-a",
            {
                "device": "npu:0",
                "store_url": None,
                "world_size": 65,
                "shard_index": 0,
                "shard_count": 1,
                "generation": None,
            },
        )
    ]
    monkeypatch.setattr(
        sys, "argv", ["shared_engram", "--backend", "a2", "--model", "model", "--endpoint", "owner:29500"]
    )
    with pytest.raises(SystemExit):
        cli.main()
    monkeypatch.setattr(sys, "argv", ["shared_engram", "--backend", "a3", "--model", "model"])
    with pytest.raises(SystemExit):
        cli.main()


def test_single_owner_load_tables_publishes_one_packed_object(pool_module, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm_ascend.models.deepseek_v41.engram.shared_pool", pool_module)
    monkeypatch.setitem(sys.modules, "torch_npu", types.ModuleType("torch_npu"))
    package = types.ModuleType("vllm_ascend")
    package.__path__ = []
    ops = types.ModuleType("vllm_ascend.ops")
    monkeypatch.setattr(package, "ops", ops, raising=False)
    monkeypatch.setitem(sys.modules, "vllm_ascend", package)
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops", ops)
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/shared_engram.py"
    monkeypatch.setattr(package, "ops", ops, raising=False)
    spec = importlib.util.spec_from_file_location("_shared_engram_load_ut", path)
    assert spec is not None and spec.loader is not None
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    width = 256
    layer_rows = {1: 8, 14: 6}
    settings = {
        "text_config": {
            "engram_head_dim": width,
            "engram_layer_ids": list(layer_rows),
            "engram_num_embeddings": list(layer_rows.values()),
        }
    }
    (tmp_path / "config.json").write_text(json.dumps(settings))
    weight_map, expected = {}, {}
    for layer, rows in layer_rows.items():
        weight_key = f"layers.{layer}.engram.embed.weight"
        scale_key = f"layers.{layer}.engram.embed.scale"
        codes = (torch.arange(rows * width, dtype=torch.int64).reshape(rows, width) % 127).to(torch.int8)
        scales = (torch.arange(rows * 8, dtype=torch.int64).reshape(rows, 8).float() + layer) / 4
        filename = f"weights-{layer}.safetensors"
        save_file({weight_key: codes, scale_key: scales}, str(tmp_path / filename))
        weight_map[weight_key] = filename
        weight_map[scale_key] = filename
        expected[weight_key] = codes.numpy().tobytes()
        expected[scale_key] = scales.numpy().tobytes()
    (tmp_path / "quant_model_weights.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

    class Packed:
        def __init__(self, owner, specs):
            metadata, _, _ = pool_module.packed_layout(specs, owner.shard_index, owner.shard_count)
            owner.manifest = {"tensors": metadata}
            self.parts = {}

        def publish(self, start, source):
            self.parts[start] = source.numpy().tobytes()

    class Owner:
        shard_index = 0
        shard_count = 1

        def __init__(self):
            self.joins = 0
            self.add_calls = 0
            self.manifest = {}
            self.packed = None

        def add(self, *args, **kwargs):
            self.add_calls += 1
            self.joins += 1
            raise AssertionError("single-owner Engram must publish one packed object")

        def add_packed(self, specs):
            self.joins += 1
            self.packed = Packed(self, specs)
            return self.packed

    owner = Owner()
    cli.load_tables(owner, str(tmp_path), threading.Event())
    assert owner.add_calls == 0
    assert owner.joins == 1
    assert set(owner.manifest["tensors"]) == set(expected)
    assert owner.packed is not None
    for key, data in expected.items():
        offset = owner.manifest["tensors"][key]["byte_offset"]
        assert owner.packed.parts[offset] == data


def test_drain_waits_for_consumer_and_rejects_new_attach(pool_module, owner):
    client = pool_module.SharedPoolClient(owner.endpoint, "model-a", device="npu:0")
    try:
        with pytest.raises(TimeoutError):
            owner.close()
        assert not owner.buffers["codes"].closed
        with pytest.raises(ValueError, match="not ready"):
            pool_module.SharedPoolClient(owner.endpoint, "model-a", device="npu:0")
    finally:
        client.close()
    owner.close(timeout=1)
    assert owner.buffers["codes"].closed


def test_failed_device_release_retains_lease_until_retry(pool_module, owner):
    client = pool_module.SharedPoolClient(owner.endpoint, "model-a", device="npu:0")
    client.view("codes", 0, 16, rows=32, width=256, dtype=torch.int8)
    buffer = client.buffers["codes"]
    try:
        buffer.fail_release = True
        with pytest.raises(RuntimeError, match="device release failed"):
            client.close()
        with pytest.raises(TimeoutError):
            owner.close()
        assert not owner.buffers["codes"].closed
    finally:
        buffer.fail_release = False
        client.close()
    owner.close(timeout=1)


def test_client_failure_releases_other_buffers_and_retries(pool_module, owner):
    client = pool_module.SharedPoolClient(owner.endpoint, "model-a", device="npu:0")
    client.view("codes", 0, 16, rows=32, width=256, dtype=torch.int8)
    failing = client.buffers["codes"]
    other = pool_module.MappedHostBuffer()
    client.buffers["other"] = other
    failing.fail_release = True
    with pytest.raises(RuntimeError, match="device release failed"):
        client.close()
    assert other.closed and not failing.closed and not client.closed
    with pytest.raises(TimeoutError):
        owner.close()
    failing.fail_release = False
    client.close()
    assert client.closed and failing.closed
    owner.close(timeout=1)


def test_failed_mapping_construction_keeps_client_lease_until_cleanup(pool_module, owner, monkeypatch):
    client = pool_module.SharedPoolClient(owner.endpoint, "model-a", device="npu:0")
    pending = pool_module.MappedHostBuffer()
    pending.fail_release = True

    def fail_mapping(*args, **kwargs):
        raise pool_module.MappingCleanupError(pending)

    monkeypatch.setattr(pool_module, "MappedHostBuffer", fail_mapping)
    with pytest.raises(pool_module.MappingCleanupError):
        client.view("codes", 0, 16, rows=32, width=256, dtype=torch.int8)
    with pytest.raises(RuntimeError, match="device release failed"):
        client.close()
    with pytest.raises(TimeoutError):
        owner.close()
    pending.fail_release = False
    client.close()
    owner.close(timeout=1)
    assert client.closed and owner.closed


def test_failed_owner_mapping_construction_is_retained_for_retry(pool_module, tmp_path, monkeypatch):
    owner = pool_module.SharedPoolOwner(free_endpoint(), "model-a", device="npu:0")
    pending = pool_module.MappedHostBuffer()
    pending.fail_release = True

    def fail_mapping(*args, **kwargs):
        raise pool_module.MappingCleanupError(pending)

    monkeypatch.setattr(pool_module, "MappedHostBuffer", fail_mapping)
    with pytest.raises(pool_module.MappingCleanupError):
        owner.add("codes", 32, 256, torch.int8)
    with pytest.raises(RuntimeError, match="device release failed"):
        owner.close()
    assert not owner.closed
    pending.fail_release = False
    owner.close()
    assert owner.closed and pending.closed


def test_owner_failure_releases_other_buffers_and_retries(pool_module, owner):
    failing = owner.buffers["codes"]
    other = pool_module.MappedHostBuffer()
    owner.buffers["other"] = other
    failing.fail_release = True
    with pytest.raises(RuntimeError, match="device release failed"):
        owner.close()
    assert other.closed and not failing.closed and not owner.closed
    failing.fail_release = False
    owner.close(timeout=1)
    assert owner.closed and failing.closed


def test_model_construction_rolls_back_first_layer_when_second_attach_fails(pool_module, owner):
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/deepseek_v41/model.py"
    model = next(
        n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "DeepseekV41Model"
    )
    init = next(n for n in model.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    block = next(
        n
        for n in init.body
        if isinstance(n, ast.With)
        and isinstance(n.items[0].context_expr, ast.Call)
        and isinstance(n.items[0].context_expr.func, ast.Name)
        and n.items[0].context_expr.func.id == "ExitStack"
    )
    code = ast.fix_missing_locations(ast.Module(body=[block], type_ignores=[]))
    calls = []

    class Embedding:
        def __init__(self, rows, dim, heads, slot, **kwargs):
            self.client = pool_module.SharedPoolClient(owner.endpoint, "model-a", device="npu:0")
            if slot == 1:
                self.client.close()
                raise RuntimeError("second attach failed")

        def bind_checkpoint(self, *args):
            pass

        def close_host_offload(self):
            calls.append("close first")
            self.client.close()

    layer = types.SimpleNamespace(engram=types.SimpleNamespace(embed_tokens=None))
    model_obj = types.SimpleNamespace(
        engram_layout=types.SimpleNamespace(primes=[[[32]], [[32]]]),
        engram_weight_root="unused",
        engram_dp_shared_memory=False,
        layers=[layer, layer],
        engram_offload_pool=None,
        local_engram_layer_ids=(0, 1),
    )
    config = types.SimpleNamespace(engram_layer_ids=[0, 1], engram_num_embeddings=[32, 32], engram_head_dim=256)
    vc = types.SimpleNamespace(load_config=types.SimpleNamespace(load_format="real"), quant_config=object())
    ns = dict(
        ExitStack=ExitStack,
        self=model_obj,
        config=config,
        vllm_config=vc,
        shared_pool_endpoint=["pool"],
        shared_pool_identity="model-a",
        shared_config=types.SimpleNamespace(timeout_seconds=None),
        should_use_deep_ep_host_offload=lambda *args, **kwargs: False,
        offload_config=None,
        cpu_offload=True,
        torch=torch,
        AscendParallelEngramEmbedding=Embedding,
        preflight_engram_checkpoint=lambda *args: None,
        engram_storage_dtype=lambda *args: torch.int8,
        get_current_hardware_profile=lambda: types.SimpleNamespace(supports=lambda _: False),
        HardwareCapability=types.SimpleNamespace(ENGRAM_MXFP8=object()),
        remote_reader=None,
        EngramSharedInitError=type("EngramSharedInitError", (RuntimeError,), {}),
        rollback_shared_engram=pool_module.rollback_shared_engram,
    )
    with pytest.raises(RuntimeError, match="second attach failed"):
        exec(compile(code, str(path), "exec"), ns)
    assert calls == ["close first"]
    owner.close(timeout=1)
    assert owner.closed


@pytest.mark.parametrize("dp_shared_memory", [False, True])
def test_no_pool_model_uses_uva_and_initializes_replay(dp_shared_memory):
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/deepseek_v41/model.py"
    model = next(
        n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "DeepseekV41Model"
    )
    init = next(n for n in model.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    block = next(
        n
        for n in init.body
        if isinstance(n, ast.With)
        and isinstance(n.items[0].context_expr, ast.Call)
        and isinstance(n.items[0].context_expr.func, ast.Name)
        and n.items[0].context_expr.func.id == "ExitStack"
    )
    tree = ast.fix_missing_locations(ast.Module(body=[block], type_ignores=[]))
    swa = object()
    attn = types.SimpleNamespace(dsa_attn=types.SimpleNamespace(swa_cache_layer=swa))
    layer = types.SimpleNamespace(engram=types.SimpleNamespace(embed_tokens=None), self_attn=attn)
    model_obj = types.SimpleNamespace(
        engram_layout=types.SimpleNamespace(primes=[[[32]]]),
        engram_weight_root="unused",
        engram_root="unused",
        engram_dp_shared_memory=dp_shared_memory,
        layers=[layer],
        engram_offload_pool=None,
        local_engram_layer_ids=(0,),
        has_engram=True,
        device="cpu",
        end_layer=1,
        _init_routing_input_ids_cache=lambda _: None,
    )
    model_obj.register_buffer = lambda name, value, **kwargs: setattr(model_obj, name, value)
    config = types.SimpleNamespace(
        engram_layer_ids=[0], engram_num_embeddings=[32], engram_head_dim=256, hidden_size=64
    )
    context: dict[str, object] = {}
    vc = types.SimpleNamespace(
        additional_config={},
        load_config=types.SimpleNamespace(load_format="real"),
        quant_config=object(),
        scheduler_config=types.SimpleNamespace(max_num_batched_tokens=64),
        compilation_config=types.SimpleNamespace(max_cudagraph_capture_size=32, static_forward_context=context),
    )
    rotation = torch.stack([torch.eye(32), -torch.eye(32)])
    replay = object()
    embedding_options = []

    class Embedding:
        def __init__(self, *args, **kwargs):
            embedding_options.append(kwargs)

        def bind_checkpoint(self, *args):
            pass

    ns = dict(
        ExitStack=ExitStack,
        self=model_obj,
        config=config,
        vllm_config=vc,
        shared_pool_endpoint=None,
        shared_pool_identity=None,
        shared_config=None,
        offload_config=None,
        cpu_offload=True,
        torch=torch,
        AscendParallelEngramEmbedding=Embedding,
        preflight_engram_checkpoint=lambda *args: None,
        engram_storage_dtype=lambda *args: torch.int8,
        get_current_hardware_profile=lambda: types.SimpleNamespace(
            supports=lambda capability: capability == "host_vmm"
        ),
        HardwareCapability=types.SimpleNamespace(ENGRAM_MXFP8="mxfp8", ENGRAM_LOCAL_HOST_VMM="host_vmm"),
        remote_reader=None,
        should_use_deep_ep_host_offload=lambda *args, **kwargs: False,
        get_ascend_config=lambda: types.SimpleNamespace(multistream_engram_overlap=False),
        EngramSharedInitError=type("EngramSharedInitError", (RuntimeError,), {}),
        get_rotation_path=lambda _: "rotation",
        load_engram_rotation_block=lambda *args: rotation,
        create_engram_hash_state=lambda *args, **kwargs: "hash",
        make_decoder_replay=lambda *args: replay,
        prefix="model",
        rollback_shared_engram=lambda fn: fn(),
    )
    exec(compile(tree, str(path), "exec"), ns)
    torch.testing.assert_close(model_obj.engram_rotation, rotation)
    assert model_obj.engram_hash == "hash" and model_obj.decoder_replay_layers is replay
    assert context == {"model.decoder_replay": replay}
    assert len(embedding_options) == 1
    options = embedding_options[0]
    assert options.get("local_vmm", False) is False
    assert options["deep_ep_offload"] is False
    assert options["dp_shared_memory"] is dp_shared_memory
    assert options["offload_pool"] is None
    assert options["remote_reader"] is None
    assert options["shared_pool_endpoint"] is None


def test_shutdown_retry_after_model_deletion_releases_tcp_lease(pool_module, owner):
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/worker/v2/model_runner.py"
    module = ast.parse(path.read_text())
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "NPUModelRunner")
    shutdown = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "shutdown")
    client = pool_module.SharedPoolClient(owner.endpoint, "model-a", device="npu:0")
    embedding = types.SimpleNamespace(_shared_pool_client=client, close_host_offload=client.close)

    class Parent:
        def shutdown(self):
            if hasattr(self, "model"):
                del self.model
                raise RuntimeError("empty cache failed")

    runner_class = ast.parse("class Runner(Parent):\n    pass").body[0]
    assert isinstance(runner_class, ast.ClassDef)
    runner_class.body = [shutdown]
    tree = ast.fix_missing_locations(ast.Module(body=[runner_class], type_ignores=[]))
    ns: dict[str, Any] = {"Parent": Parent}
    exec(compile(tree, str(path), "exec"), ns)
    runner = ns["Runner"]()
    runner.ascend_config = types.SimpleNamespace(
        ascend_compilation_config=types.SimpleNamespace(enable_static_kernel=False)
    )
    runner.model = types.SimpleNamespace(modules=lambda: [embedding])
    with pytest.raises(RuntimeError, match="empty cache failed"):
        runner.shutdown()
    assert not client.closed
    runner.shutdown()
    assert client.closed
    owner.close(timeout=1)
    assert owner.closed


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_outer_model_init_failure_releases_attached_engram(pool_module, owner, cleanup_fails):
    from vllm.config import AttentionConfig
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/deepseek_v41/model.py"
    module = ast.parse(path.read_text())
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "AscendDeepseekV41LLMForCausalLM")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    init.args.kwonlyargs[0].annotation = None
    runner_class = ast.parse("class Model(Base):\n    pass").body[0]
    assert isinstance(runner_class, ast.ClassDef)
    runner_class.body = [init]
    tree = ast.fix_missing_locations(ast.Module(body=[runner_class], type_ignores=[]))
    client = pool_module.SharedPoolClient(owner.endpoint, "model-a", device="npu:0")

    def close():
        if cleanup_fails:
            raise RuntimeError("cleanup failed")
        client.close()

    embedding = types.SimpleNamespace(_shared_pool_client=client, close_host_offload=close)
    inner = types.SimpleNamespace(modules=lambda: [embedding])

    def fail_head(*args, **kwargs):
        raise RuntimeError("head failed")

    ns = dict(
        Base=object,
        AttentionBackendEnum=AttentionBackendEnum,
        close_engram_on_init_failure=lifecycle_decorator(),
        get_ascend_config=lambda: types.SimpleNamespace(
            shared_engram=SharedEngramConfig(backend="a3", endpoint=owner.endpoint)
        ),
        SharedEngramConfig=SharedEngramConfig,
        normalize_deepseek_v41_config=lambda config: config,
        DeviceOperator=types.SimpleNamespace(get_dsv41_packed_cache_ops=lambda: None),
        maybe_prefix=lambda *args: "model",
        get_pp_group=lambda: types.SimpleNamespace(is_last_rank=True),
        ParallelLMHead=fail_head,
        ExitStack=ExitStack,
        rollback_shared_engram=pool_module.rollback_shared_engram,
    )
    exec(compile(tree, str(path), "exec"), ns)
    ns["Model"].model_cls = staticmethod(lambda **kwargs: inner)
    config = types.SimpleNamespace(vocab_size=1, hidden_size=1)
    vc = types.SimpleNamespace(
        attention_config=AttentionConfig(),
        model_config=types.SimpleNamespace(hf_config=config),
        quant_config=None,
    )
    try:
        with pytest.raises(RuntimeError, match="head failed"):
            ns["Model"](vllm_config=vc)
        if cleanup_fails:
            assert pool_module._failed_startup_cleanups[-1] is close
            with pytest.raises(TimeoutError):
                owner.close()
            pool_module._failed_startup_cleanups.clear()
        else:
            assert client.closed
    finally:
        client.close()


@pytest.mark.parametrize("failure", ["context_exit", "attribute"])
@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_vl_constructor_failure_releases_language_model_lease(pool_module, owner, failure, cleanup_fails):
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/deepseek_v41/vl_model.py"
    module = ast.parse(path.read_text())
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "AscendDeepseekV41ForCausalLM")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    runner_class = ast.parse("class VL(Base):\n    pass").body[0]
    assert isinstance(runner_class, ast.ClassDef)
    runner_class.body = [init]
    tree = ast.fix_missing_locations(ast.Module(body=[runner_class], type_ignores=[]))
    client = pool_module.SharedPoolClient(owner.endpoint, "model-a", device="npu:0")

    class Embedding(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._shared_pool_client = client

        def close_host_offload(self):
            if cleanup_fails:
                raise RuntimeError("cleanup failed")
            client.close()
            self._shared_pool_client = None

    class Language(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.embedding = Embedding()

        @property
        def requires_uncompiled_fallback(self):
            raise RuntimeError("attribute failed")

    class Base(torch.nn.Module):
        @contextmanager
        def _mark_tower_model(self, *args):
            yield

        @contextmanager
        def _mark_language_model(self, *args):
            yield
            if failure == "context_exit":
                raise RuntimeError("context_exit failed")

    ns = dict(
        Base=Base,
        close_engram_on_init_failure=lifecycle_decorator(),
        nn=torch.nn,
        torch=torch,
        maybe_prefix=lambda *args: "language_model",
        rollback_shared_engram=pool_module.rollback_shared_engram,
    )
    exec(compile(tree, str(path), "exec"), ns)
    ns["VL"].language_model_cls = Language
    config = types.SimpleNamespace(vision_n_layers=0)
    vc = types.SimpleNamespace(model_config=types.SimpleNamespace(hf_config=config, multimodal_config=None))
    try:
        with pytest.raises(RuntimeError, match=f"{failure} failed"):
            ns["VL"](vllm_config=vc)
        if cleanup_fails:
            assert isinstance(pool_module._failed_startup_cleanups[-1].__self__, Embedding)
            with pytest.raises(TimeoutError):
                owner.close()
            pool_module._failed_startup_cleanups.clear()
        else:
            assert client.closed
    finally:
        client.close()


def test_v2_shutdown_finds_shared_embedding_inside_vl_wrapper(pool_module, owner):
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/worker/v2/model_runner.py"
    module = ast.parse(path.read_text())
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "NPUModelRunner")
    shutdown = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "shutdown")
    client = pool_module.SharedPoolClient(owner.endpoint, "model-a", device="npu:0")

    class Embedding(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._shared_pool_client = client

        def close_host_offload(self):
            client.close()
            self._shared_pool_client = None

    wrapper = torch.nn.Module()
    language = torch.nn.Module()
    embedding = Embedding()
    language.add_module("embedding", embedding)
    wrapper.add_module("language_model", language)

    class Parent:
        def shutdown(self):
            pass

    runner_class = ast.parse("class Runner(Parent):\n    pass").body[0]
    assert isinstance(runner_class, ast.ClassDef)
    runner_class.body = [shutdown]
    tree = ast.fix_missing_locations(ast.Module(body=[runner_class], type_ignores=[]))
    ns: dict[str, Any] = {"Parent": Parent}
    exec(compile(tree, str(path), "exec"), ns)
    runner = ns["Runner"]()
    runner.ascend_config = types.SimpleNamespace(
        ascend_compilation_config=types.SimpleNamespace(enable_static_kernel=False)
    )
    runner.model = wrapper
    runner.shutdown()
    assert client.closed and embedding._shared_pool_client is None
    owner.close(timeout=1)


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_embedding_constructor_failure_after_mapping_releases_lease(pool_module, owner, cleanup_fails):
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/deepseek_v41/engram/embedding.py"
    module = ast.parse(path.read_text())
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "AscendParallelEngramEmbedding")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    cleanup_block = next(n for n in init.body if isinstance(n, ast.Try))
    tree = ast.fix_missing_locations(ast.Module(body=[cleanup_block], type_ignores=[]))
    client = pool_module.SharedPoolClient(owner.endpoint, "model-a", device="npu:0")

    def close():
        if cleanup_fails:
            raise RuntimeError("cleanup failed")
        client.close()

    embedding = types.SimpleNamespace(
        _shared_pool_client=types.SimpleNamespace(close=close), _weight_loader=None, vocab_start_idx=0
    )

    def fail_attributes(*args):
        raise RuntimeError("parameter setup failed")

    ns = dict(
        self=embedding,
        weight=torch.empty(1),
        scales=torch.empty(1),
        nn=torch.nn,
        set_weight_attrs=fail_attributes,
        cpu_offload=True,
        rollback_shared_engram=pool_module.rollback_shared_engram,
    )
    with pytest.raises(RuntimeError, match="parameter setup failed"):
        exec(compile(tree, str(path), "exec"), ns)
    if cleanup_fails:
        assert pool_module._failed_startup_cleanups[-1] is close
        with pytest.raises(TimeoutError):
            owner.close()
        pool_module._failed_startup_cleanups.clear()
        client.close()
    else:
        assert client.closed and embedding._shared_pool_client is None
    owner.close(timeout=1)


def test_layout_rejected_before_mapping(pool_module, owner):
    client = pool_module.SharedPoolClient(owner.endpoint, "model-a", device="npu:0")
    try:
        with pytest.raises(ValueError, match="layout mismatch"):
            client.view("codes", 0, 16, rows=33, width=256, dtype=torch.int8)
        assert not client.buffers
    finally:
        client.close()


def test_consumer_reattaches_without_reloading_owner(pool_module, owner):
    original = owner.buffers["codes"]
    for _ in range(2):
        client = pool_module.SharedPoolClient(owner.endpoint, "model-a", device="npu:0")
        client.close()
    assert owner.buffers["codes"] is original
    assert not original.closed


def test_old_schema_rejected_and_lease_released(pool_module, owner):
    owner.manifest["schema"] = 1
    with pytest.raises(ValueError, match="manifest"):
        pool_module.SharedPoolClient(owner.endpoint, "model-a", device="npu:0")
    owner.close(timeout=1)
    assert owner.closed


def test_invalid_bm_object_rejected_before_mapping(pool_module, owner):
    owner.manifest["tensors"]["codes"]["object_id"] = -1
    client = pool_module.SharedPoolClient(owner.endpoint, "model-a", device="npu:0")
    try:
        with pytest.raises(ValueError, match="object id"):
            client.view("codes", 0, 16, rows=32, width=256, dtype=torch.int8)
        assert not client.buffers
        assert client.runtime is None
    finally:
        client.close()


@pytest.mark.parametrize("timeout_seconds", [None, 300])
def test_sharded_clients_share_one_mapping_and_keep_leases_on_failed_last_close(
    pool_module, monkeypatch, timeout_seconds
):
    pool = pool_module
    monkeypatch.setattr(pool, "CHUNK_ROWS", 4)
    monkeypatch.setattr(pool, "GIB", 4)
    monkeypatch.setattr(
        torch,
        "npu",
        types.SimpleNamespace(device=lambda _: __import__("contextlib").nullcontext(), synchronize=lambda: None),
        raising=False,
    )
    events = []
    runtime = types.SimpleNamespace()
    monkeypatch.setattr(pool.MemfabricRuntime, "_lock", threading.RLock(), raising=False)
    monkeypatch.setattr(pool.MemfabricRuntime, "acquire", lambda *args, **kwargs: runtime)

    class Client:
        def __init__(self, endpoint, identity, *, device, timeout_seconds):
            self.timeout_seconds = timeout_seconds
            i = int(endpoint)
            rows = 4 if i == 0 else 7
            self.manifest = {
                "generation": "g",
                "memfabric": {"store_url": "url", "world_size": 3},
                "shard": {"index": i, "count": 2},
                "packing": "byte-v1",
                "packed": {
                    "owner_rank": i,
                    "rank_bytes": 2 * (4 if i == 0 else 8),
                    "space_bytes": 16,
                },
                "tensors": {
                    key: {
                        "total_rows": 11,
                        "first_row": 4 * i,
                        "rows": rows,
                        "width": 1,
                        "dtype": "int8",
                        "object_id": 0,
                        "byte_offset": j * (4 if i == 0 else 8),
                    }
                    for j, key in enumerate(("layer1", "layer2"))
                },
            }
            self.buffers, self.runtime = {}, None

        def close(self):
            events.append("lease released")

    class Buffer:
        def __init__(self, runtime, object_id, rows, width, dtype, **kwargs):
            self.rows, self.space_size, self.fail = rows, 16, False
            events.append("map")

        def device_pointer(self, offset, size, *, owner_rank):
            return 1000 * (owner_rank + 1) + offset

        def close(self):
            events.append("unmap")
            if self.fail:
                raise RuntimeError("mapping still live")

    monkeypatch.setattr(pool, "SharedPoolClient", Client)
    monkeypatch.setattr(pool, "MappedHostBuffer", Buffer)
    first = pool.ShardedPoolClient(["0", "1"], "model", device="cpu", timeout_seconds=timeout_seconds)
    second = pool.ShardedPoolClient(["0", "1"], "model", device="cpu", timeout_seconds=timeout_seconds)
    assert [client.timeout_seconds for client in first.clients] == [timeout_seconds] * 2
    assert first.clients[0] is second.clients[0]
    view = first.view("layer1", 3, 10, rows=11, width=1, dtype=torch.int8)
    other = second.view("layer2", 3, 10, rows=11, width=1, dtype=torch.int8)
    assert view.row_offset == other.row_offset == 3
    assert view.ptrs.tolist() == [1000, 2000, 2004]
    assert other.ptrs.tolist() == [1004, 2008, 2012]
    assert events == ["map"] and runtime._packed_refs == 2
    first.close()
    assert runtime._packed_refs == 1 and events == ["map"]
    second._packed_mapping.fail = True
    with pytest.raises(RuntimeError, match="mapping still live"):
        second.close()
    assert runtime._packed_refs == 1 and events[-1] == "unmap" and events.count("lease released") == 0
    second._packed_mapping.fail = False
    second.close()
    assert runtime._packed_refs == 0 and events.count("lease released") == 2
    with pytest.raises(RuntimeError, match="client is closed"):
        second.view("layer2", 3, 10, rows=11, width=1, dtype=torch.int8)
    assert runtime._packed_refs == 0


def test_sharded_client_rejects_wrong_group_and_releases_leases(pool_module, monkeypatch):
    pool = pool_module
    closed = []

    class Client:
        def __init__(self, endpoint, identity, *, device, timeout_seconds):
            i = int(endpoint)
            self.manifest = {"generation": str(i), "memfabric": {}, "shard": {"index": i, "count": 2}}

        def close(self):
            closed.append(True)

    monkeypatch.setattr(pool, "SharedPoolClient", Client)
    with pytest.raises(ValueError, match="different MemFabric groups"):
        pool.ShardedPoolClient(["0", "1"], "model", device="cpu")
    assert len(closed) == 2


def test_sharded_client_keeps_other_leases_if_common_mapping_cannot_close(pool_module):
    events = []

    def fail():
        events.append("mapping failed")
        raise RuntimeError("mapping still live")

    client = object.__new__(pool_module.ShardedPoolClient)
    client.views = []
    client.closed = False
    client._closing = False
    client._packed_mapping = None
    client.clients = [types.SimpleNamespace(close=fail), types.SimpleNamespace(close=lambda: events.append("released"))]
    with pytest.raises(RuntimeError, match="mapping still live"):
        client.close()
    assert events == ["mapping failed"]


def test_sharded_owners_use_common_object_id_and_release_real_leases(pool_module, monkeypatch):
    pool = pool_module
    monkeypatch.setattr(pool, "CHUNK_ROWS", 4)
    ranks = iter([0, 1])
    monkeypatch.setattr(
        pool.MemfabricRuntime,
        "acquire",
        lambda *args, **kwargs: types.SimpleNamespace(rank=next(ranks), close=lambda: None),
    )
    owners = [
        pool.SharedPoolOwner(
            free_endpoint(),
            "model",
            device="npu:0",
            store_url="tcp://127.0.0.1:12345",
            world_size=3,
            shard_index=i,
            shard_count=2,
            generation="group",
        )
        for i in range(2)
    ]
    try:
        for i, owner in enumerate(owners):
            owner.add_packed([("codes", 11, 256, torch.int8)])
            owner.ready()
            layout, rank_bytes, space_bytes = pool.packed_layout([("codes", 11, 256, torch.int8)], i, 2)
            assert owner.manifest["tensors"]["codes"] == dict(layout["codes"], object_id=0)
            assert owner.manifest["packed"] == dict(owner_rank=i, rank_bytes=rank_bytes, space_bytes=space_bytes)
        client = pool.ShardedPoolClient([owner.endpoint for owner in owners], "model", device="npu:0")
        assert [owner.manifest["tensors"]["codes"]["object_id"] for owner in owners] == [0, 0]
        assert [owner.manifest["packed"]["owner_rank"] for owner in owners] == [0, 1]
        assert all(
            "owner_rank" not in meta and "rank_bytes" not in meta and "space_bytes" not in meta
            for owner in owners
            for meta in owner.manifest["tensors"].values()
        )
        with pytest.raises(TimeoutError):
            owners[1].close()
        client.close()
    finally:
        for owner in reversed(owners):
            owner.close(timeout=2)


def test_packed_tensor_chunks_never_cross_gib_slabs(pool_module, monkeypatch):
    pool = pool_module
    monkeypatch.setattr(pool.MemfabricRuntime, "acquire", lambda *args, **kwargs: types.SimpleNamespace(rank=0))
    owner = pool.SharedPoolOwner(
        free_endpoint(),
        "model",
        device="npu:0",
        store_url="tcp://127.0.0.1:12345",
        world_size=3,
        shard_index=1,
        shard_count=2,
        generation="group",
    )
    specs = [
        ("codes1", pool.CHUNK_ROWS + 17, 256, torch.int8),
        ("scales1", pool.CHUNK_ROWS + 17, 8, torch.float32),
        ("codes2", 3 * pool.CHUNK_ROWS + 3, 256, torch.int8),
        ("scales2", 3 * pool.CHUNK_ROWS + 3, 8, torch.float32),
    ]
    try:
        owner.add_packed(specs)
        for meta in owner.manifest["tensors"].values():
            assert meta["byte_offset"] % pool.GIB == 0
            row_bytes = meta["width"] * (1 if meta["dtype"] == "int8" else 4)
            for row in range(0, meta["rows"], pool.CHUNK_ROWS):
                start = meta["byte_offset"] + row * row_bytes
                end = start + min(pool.CHUNK_ROWS, meta["rows"] - row) * row_bytes - 1
                assert start // pool.GIB == end // pool.GIB
    finally:
        owner.runtime = None
        owner.close(timeout=2)


def test_sharded_pool_rejects_empty_endpoints(pool_module):
    with pytest.raises(ValueError, match="at least one owner"):
        pool_module.ShardedPoolClient([], "model", device="cpu")


def test_sharded_pool_normalizes_single_endpoint_string(pool_module, monkeypatch):
    seen = []

    class Client:
        def __init__(self, endpoint, identity, *, device, timeout_seconds):
            seen.append(endpoint)
            self.manifest = {"generation": "g", "memfabric": {}, "shard": {"index": 0, "count": 2}}

        def close(self):
            pass

    monkeypatch.setattr(pool_module, "SharedPoolClient", Client)
    with pytest.raises(ValueError, match="shard layout mismatch"):
        pool_module.ShardedPoolClient("owner:1", "model", device="cpu")
    assert seen == ["owner:1"]


def test_partial_lease_close_releases_remaining_owners(pool_module, monkeypatch):
    events = []
    pending = [True]

    def release(key):
        if pending[0]:
            pending[0] = False
            raise RuntimeError("lease acknowledgement lost")
        events.append(key)

    client = object.__new__(pool_module.ShardedPoolClient)
    client.closed = False
    client._closing = False
    client.views = []
    client._packed_mapping = None
    client.clients = []
    client._shared_keys = ["owner-a", "owner-b"]
    monkeypatch.setattr(pool_module, "_release_shared_client", release)
    with pytest.raises(RuntimeError, match="acknowledgement lost"):
        client.close()
    # A lost acknowledgement must not skip the remaining owner leases.
    assert events == ["owner-b"]
    with pytest.raises(RuntimeError, match="closed or closing"):
        client.view("key", 0, 1, rows=1, width=1, dtype=torch.int8)
    client.close()
    assert client.closed
