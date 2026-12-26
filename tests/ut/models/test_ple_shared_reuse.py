# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the shared Qwen PLE checkpoint and lifetime contract."""

import ctypes
import json
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from safetensors.torch import save_file

import vllm_ascend.ops  # noqa: F401 - initialize operators before importing PLE
from vllm_ascend.models.host_offload import track_host_offload_owners
from vllm_ascend.models.qwen4_exp import ple_embedding as ple


@pytest.fixture
def checkpoint(tmp_path):
    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    data = torch.arange(5 * 160, dtype=torch.float32).reshape(5, 160).to(torch.bfloat16)
    mapping = {}
    for i, shard in enumerate((data[:3], data[3:])):
        key, filename = f"{prefix}.shard_{i}.weight", f"part-{i}.safetensors"
        save_file({key: shard.contiguous()}, str(tmp_path / filename))
        mapping[key] = filename
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {"ple_layer_ids": [2], "split_ngram_parts": 2}}))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    return tmp_path, data


@pytest.mark.parametrize(
    "index_name",
    ["model.safetensors.index.json", "quant_model_weights.safetensors.index.json"],
)
def test_checkpoint_supports_both_index_names(checkpoint, index_name):
    root, data = checkpoint
    default = root / "model.safetensors.index.json"
    if index_name != default.name:
        default.rename(root / index_name)
    from vllm_ascend.models.deepseek_v41.engram.shared_pool import has_ple_checkpoint

    assert has_ple_checkpoint(root)
    table = ple.PLECheckpoint(root)
    out = torch.empty(data.shape, dtype=torch.bfloat16)
    table.copy_rows(out, 0)
    assert torch.equal(out, data)


@pytest.mark.parametrize("dtype", [torch.float16, torch.int8])
def test_310p_ple_rejects_non_bf16_before_loading(checkpoint, dtype):
    from vllm_ascend._310p.models.qwen4_exp.ple_embedding import PLECheckpoint310

    root, data = checkpoint
    key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight"
    save_file({key: data[3:].to(dtype)}, str(root / "part-1.safetensors"))
    with pytest.raises(ValueError, match="Unsupported BF16 PLE shard"):
        PLECheckpoint310(root)


@pytest.fixture
def resident_rows(monkeypatch):
    from vllm_ascend._310p.models.qwen4_exp import ple_embedding as local

    # CI workers may not have permission to lock memory.
    monkeypatch.setattr(local, "_locked_rows", lambda rows, width, dtype: torch.empty((rows, width), dtype=dtype))
    return lambda: patch.object(local, "safe_open", side_effect=AssertionError("unexpected checkpoint read"))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rows_count", [2, 225])
def test_310p_ple_resident_lookup(checkpoint, dtype, rows_count, resident_rows):
    root, data = checkpoint
    from vllm_ascend._310p.models.qwen4_exp.ple_embedding import PLECheckpoint310

    table = PLECheckpoint310(root)
    source = torch.tensor([[4, 0, 3, 0, 3, 0, 5], [2, 0, 1, 0, 0, 0, -1]], dtype=torch.int32)
    ids = source.repeat((rows_count + 1) // 2, 1)[:rows_count, ::2]
    for start, end in ((0, 5), (1, 4), (0, 0), (3, 8)):
        owned = (ids >= start) & (ids < end) & (ids >= 0) & (ids < len(data))
        rows = torch.zeros((*ids.shape, table.width), dtype=dtype)
        rows[owned] = data[ids[owned]].to(dtype)
        table.load_local(start, end)
        with resident_rows():
            actual = table.lookup_cpu(ids, dtype)
        table.close()
        torch.testing.assert_close(actual, rows, rtol=0, atol=0)


@pytest.mark.parametrize(
    "available,lock_rc,error,match",
    [(0, 0, MemoryError, "requires 960 bytes"), (4096, -1, OSError, "Cannot lock 960 bytes")],
)
def test_310p_ple_requires_locked_memory(checkpoint, monkeypatch, available, lock_rc, error, match):
    from vllm_ascend._310p.models.qwen4_exp import ple_embedding as local

    root, data = checkpoint
    table = local.PLECheckpoint310(root)
    libc = Mock()
    libc.mlock.return_value = lock_rc
    monkeypatch.setattr(local.ctypes, "CDLL", lambda *args, **kwargs: libc)
    monkeypatch.setattr(local, "get_available_memory", lambda: available)
    with pytest.raises(error, match=match):
        table.load_local(1, 4)
    with pytest.raises(RuntimeError, match="not loaded"):
        table.lookup_cpu(torch.tensor([1]), data.dtype)


def test_checkpoint_inference_and_padded_bm_publication(checkpoint, monkeypatch):
    root, data = checkpoint
    from vllm_ascend.models.deepseek_v41.engram.shared_pool import has_ple_checkpoint

    assert has_ple_checkpoint(root)
    table = ple.PLECheckpoint(root)
    assert (table.rows, table.width) == (5, 160)
    assert table.rows_per_mapping == (1 << 30) // 320
    assert (1 << 30) % 320 == 64
    out = torch.empty((3, 160), dtype=torch.bfloat16)
    table.copy_rows(out, 2)
    assert torch.equal(out, data[2:])
    assert torch.equal(table.load_rdma()["ple"].view(torch.bfloat16), data)
    # A small stand-in mapping tests the same 64-byte gap without 1 GiB allocations.
    monkeypatch.setattr(ple, "GIB", 1024)
    storage = ctypes.create_string_buffer(table.allocation_bytes)
    address = ctypes.addressof(storage)
    buffer = SimpleNamespace(
        gva=0,
        handle=SimpleNamespace(gva_to_va=lambda offset, _: address + offset),
        runtime=SimpleNamespace(bm=SimpleNamespace(BmMemType=SimpleNamespace(LOCAL_HOST=0))),
    )
    owner = SimpleNamespace(add=lambda key, rows, width, dtype: buffer)
    table.load_bm(owner, SimpleNamespace(is_set=lambda: False))
    assert storage.raw[960:1024] == bytes(64)
    for row in range(5):
        offset = (row // 3) * 1024 + (row % 3) * 320
        assert storage.raw[offset : offset + 320] == data[row].view(torch.uint8).numpy().tobytes()


def test_checkpoint_rejects_multiple_tables_and_missing_shard(checkpoint):
    root, _ = checkpoint
    path = root / "model.safetensors.index.json"
    index = json.loads(path.read_text())
    item = next(iter(index["weight_map"]))
    del index["weight_map"][item]
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="shard indexes"):
        ple.PLECheckpoint(root)
    index["weight_map"][item.replace("layers.1", "layers.2")] = "part-0.safetensors"
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="exactly one checkpoint table"):
        ple.PLECheckpoint(root)


def test_shared_config_fails_closed_and_ignores_auto_dp_sharing(monkeypatch):
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    from vllm_ascend import ascend_config

    shared = SimpleNamespace(backend="a3", endpoints=["host:1"])
    monkeypatch.setattr(ascend_config, "get_ascend_config", lambda: SimpleNamespace(shared_engram=shared))
    config = SimpleNamespace(
        additional_config={"shared_engram": {"backend": "a3", "endpoints": ["host:1"]}},
        use_v2_model_runner=True,
        shutdown_timeout=30,
        load_config=SimpleNamespace(load_format="auto"),
        engram_config=SimpleNamespace(cpu_offload=True, dp_shared_memory=True),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(ple_layer_ids=[2])),
    )
    monkeypatch.setattr(DefaultModelLoader, "Source", type("Legacy", (), {"__dataclass_fields__": {}}))
    monkeypatch.setattr(DefaultModelLoader, "_ascend_external_weight_filter", False, raising=False)
    with pytest.raises(RuntimeError, match="per-tensor"):
        ple.shared_ple_config(config)
    monkeypatch.setattr(DefaultModelLoader, "_ascend_external_weight_filter", True)
    assert ple.shared_ple_config(config) is shared
    monkeypatch.setattr(DefaultModelLoader, "_ascend_external_weight_filter", False)
    monkeypatch.setattr(
        DefaultModelLoader,
        "Source",
        type("Filtering", (), {"__dataclass_fields__": {"filter_unused_per_tensor": None}}),
    )
    assert ple.shared_ple_config(config) is shared
    shared.endpoints = ["host:1", "host:2"]
    with pytest.raises(ValueError, match="exactly one owner endpoint"):
        ple.shared_ple_config(config)


def test_registered_owner_closes_after_later_model_failure(monkeypatch):
    monkeypatch.setattr(ple, "get_current_vllm_config", lambda: SimpleNamespace(engram_config=None))
    monkeypatch.setattr(ple, "shared_ple_config", lambda _: SimpleNamespace(backend="a3"))
    monkeypatch.setattr(
        ple.Qwen4ExpPLEEmbedding, "__init__", lambda self, *args, **kwargs: torch.nn.Module.__init__(self)
    )
    client = Mock()
    monkeypatch.setattr(
        ple.AscendPLEHostEmbedding, "_attach_shared", lambda self, *args: setattr(self, "_shared_client", client)
    )
    with track_host_offload_owners() as owners:
        obj = ple.AscendPLEHostEmbedding()
        assert owners == [obj]
        # Runner uses this same tracked cleanup on later model construction failure.
        owners[0].close_host_offload()
    client.close.assert_called_once()


def test_failed_attach_cleanup_uses_tracker_or_standalone_retention(monkeypatch):
    from vllm_ascend.models.deepseek_v41.engram import shared_pool

    retained: list[Callable[[], None]] = []
    monkeypatch.setattr(shared_pool, "_failed_startup_cleanups", retained)
    monkeypatch.setattr(ple, "get_current_vllm_config", lambda: SimpleNamespace(engram_config=None))
    monkeypatch.setattr(ple, "shared_ple_config", lambda _: SimpleNamespace(backend="a3"))
    monkeypatch.setattr(
        ple.Qwen4ExpPLEEmbedding, "__init__", lambda self, *args, **kwargs: torch.nn.Module.__init__(self)
    )
    client = Mock()
    client.close.side_effect = [RuntimeError("close failed"), None, RuntimeError("close failed"), None]

    def fail(self, *args):
        self._shared_client = client
        raise ValueError("attach failed")

    monkeypatch.setattr(ple.AscendPLEHostEmbedding, "_attach_shared", fail)
    with track_host_offload_owners() as owners:
        with pytest.raises(ValueError, match="attach failed"):
            ple.AscendPLEHostEmbedding()
        assert len(owners) == 1 and client.close.call_count == 0 and not retained
        # Model runner retains a failed tracked owner and retries it at shutdown.
        with pytest.raises(RuntimeError, match="close failed"):
            owners[0].close_host_offload()
        owners[0].close_host_offload()
        assert client.close.call_count == 2 and not retained

    with pytest.raises(ValueError, match="attach failed"):
        ple.AscendPLEHostEmbedding()
    assert len(retained) == 1 and client.close.call_count == 3
    retained[0]()
    assert client.close.call_count == 4


def test_bm_global_row_lookup_uses_existing_kernel(monkeypatch):
    from vllm_ascend.ops.triton.qwen4_exp import ple_lookup

    obj = object.__new__(ple.AscendPLEHostEmbedding)
    torch.nn.Module.__init__(obj)
    obj._shared = SimpleNamespace(backend="a3")
    obj._quantized = False
    obj._shared_ptrs = torch.tensor([1, 2])
    obj._shared_checkpoint = SimpleNamespace(rows=12, rows_per_mapping=3)
    obj._closing = False
    obj.embedding_dim = 160
    obj.shard_indices = SimpleNamespace(org_vocab_start_index=4, org_vocab_end_index=16)
    ids = torch.tensor([[4, 8, 12, -1]])
    output = torch.empty((1, 4, 160), dtype=torch.bfloat16)
    lookup = Mock()
    monkeypatch.setattr(ple_lookup, "lookup", lookup, raising=False)
    assert obj._lookup(ids, output) is output
    lookup.assert_called_once_with(obj._shared_ptrs, ids, output, 4, 12, 3, global_rows=True)


def test_external_names_filter_preserves_parent_predicate():
    class Base(torch.nn.Module):
        def is_unused_checkpoint_weight(self, name):
            return name == "parent.weight"

    class Model(ple.ExternalPLEWeightsMixin, Base):
        pass

    model = Model()
    model.embedding = torch.nn.Identity()
    assert not model.filter_unused_checkpoint_weights
    model.embedding.ple_external_checkpoint_names = frozenset({"ple.shard_0.weight"})
    assert model.filter_unused_checkpoint_weights
    assert model.is_unused_checkpoint_weight("ple.shard_0.weight")
    assert model.is_unused_checkpoint_weight("parent.weight")
    assert not model.is_unused_checkpoint_weight("ple.shard_1.weight")


def test_remote_model_state_prepares_rows_before_graph(monkeypatch):
    from vllm.models.qwen4_exp.common.ops import ple as ple_ops

    from vllm_ascend.models.qwen4_exp import model_state

    class Remote(ple.AscendPLEHostEmbedding):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.bound = False
            self.prepared = []
            self.cleared = 0

        def bind_preparation(self):
            self.bound = True

        def prepare_rows(self, ids):
            self.prepared.append(ids)

        def clear_prepared_rows(self):
            self.cleared += 1

    monkeypatch.setattr(ple, "shared_ple_config", lambda _: SimpleNamespace(backend="a2"))
    monkeypatch.setattr(model_state, "Qwen4ExpPreparedInputAdapter", Mock())

    def fake_upstream_init(self, *args, **kwargs):
        self.uses_ngram_embedding = False
        self.max_num_tokens = 8

    monkeypatch.setattr(model_state.Qwen4ExpModelState, "__init__", fake_upstream_init)
    inputs = {"query_start_loc": "starts", "ngram_context": "context"}
    monkeypatch.setattr(model_state.Qwen4ExpModelState, "prepare_inputs", lambda *args: inputs)
    monkeypatch.setattr(model_state.Qwen4ExpModelState, "prepare_dummy_inputs", lambda *args: {})
    captured = []

    def make_ids(**kwargs):
        captured.append(kwargs)
        return torch.tensor([[4, 8]])

    monkeypatch.setattr(ple_ops, "ple_ngram_ids", make_ids)
    embedding = Remote()
    layer = torch.nn.Module()
    layer.ngram_embedding = embedding
    layer.layer_multipliers, layer.ngram_heads_vocab_sizes, layer.ngram_heads_offsets = "m", "v", "o"
    layer.eos_token_id, layer.heads_per_ngram = 9, 2
    model = torch.nn.Module()
    model.layer = layer
    cfg = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={}, max_cudagraph_capture_size=None),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    state = model_state.AscendQwen4ExpModelState(cfg, model, None, torch.device("cpu"))
    batch = SimpleNamespace(num_reqs=1, input_ids=torch.tensor([[1, 2]]), positions=None, num_tokens_after_padding=1)
    assert state.prepare_inputs(batch, None) is inputs
    assert embedding.bound and torch.equal(embedding.prepared[0], torch.tensor([[4, 8]]))
    assert captured[0]["input_ids"] is batch.input_ids and captured[0]["ngram_context"] == "context"
    state.prepare_inputs(SimpleNamespace(num_reqs=0, positions=None, num_tokens_after_padding=0), None)
    state.prepare_dummy_inputs(1, 1)
    assert embedding.cleared == 2


def test_hixl_owner_uses_common_constructor_with_qwen_tables(checkpoint, monkeypatch):
    from vllm_ascend.models.deepseek_v41.engram import shared_rdma

    root, data = checkpoint
    table = ple.PLECheckpoint(root)
    engine = Mock()
    monkeypatch.setattr(shared_rdma, "HixlEngine", lambda *args, **kwargs: engine)
    monkeypatch.setattr(shared_rdma, "_physical_device_id", lambda device: device)
    owner = shared_rdma.SharedOwner(
        root, "127.0.0.1:0", "127.0.0.1:12345", metadata=table.metadata(), table_loader=table.load_rdma
    )
    try:
        assert owner.metadata == table.metadata()
        assert torch.equal(owner.tables["ple"].view(torch.bfloat16), data)
    finally:
        owner.server_close()
    engine.close.assert_called_once()


@pytest.mark.parametrize("backend", ["a3", "a2"])
def test_existing_owner_cli_selects_qwen_checkpoint(checkpoint, monkeypatch, backend):
    import importlib
    import sys
    import threading
    import types

    from vllm_ascend.models.deepseek_v41.engram import shared_rdma

    root, data = checkpoint
    monkeypatch.setitem(sys.modules, "torch_npu", types.ModuleType("torch_npu"))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(set_device=lambda _: None), raising=False)
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    events = []

    class Event:
        def set(self):
            pass

        def wait(self, *args):
            return True

        def is_set(self):
            return False

    class PoolOwner:
        closed = False
        generation = "g"

        def __init__(self, endpoint, identity, **kwargs):
            assert identity == ple.PLECheckpoint(root).identity
            events.append("construct")

        def ready(self):
            events.append("ready")

        def close(self, timeout):
            self.closed = True
            events.append("close")

    class RDMAOwner:
        generation = "g"
        sessions = {}
        retained = []
        pending_handlers = 0
        lock = threading.Lock()
        shard = {"index": 0, "count": 1}

        def __init__(self, *args, metadata, table_loader, **kwargs):
            assert metadata == ple.PLECheckpoint(root).metadata()
            assert torch.equal(table_loader()["ple"].view(torch.bfloat16), data)
            self.metadata, self.tables = metadata, {"ple": torch.empty(1)}
            events.append("construct")

        def serve_forever(self):
            pass

        def shutdown(self):
            events.append("shutdown")

        def server_close(self):
            events.append("close")

    class Thread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

        def join(self):
            pass

    if backend == "a3":
        cli = importlib.import_module("vllm_ascend.shared_engram")
        monkeypatch.setattr(cli, "SharedPoolOwner", PoolOwner)
        monkeypatch.setattr(ple.PLECheckpoint, "load_bm", lambda self, owner, stop: events.append("load"))
        extra = []
    else:
        cli = importlib.import_module("vllm_ascend.shared_engram_rdma")
        monkeypatch.setattr(shared_rdma, "SharedOwner", RDMAOwner)
        extra = ["--engine-endpoint", "127.0.0.1:12346"]
    monkeypatch.setattr(cli, "threading", SimpleNamespace(Event=Event, Thread=Thread))
    monkeypatch.setattr(cli, "signal", SimpleNamespace(SIGINT=2, SIGTERM=15, signal=lambda *args: None))
    monkeypatch.setattr(
        sys,
        "argv",
        ["shared_engram", "--model", str(root), "--backend", backend, "--endpoint", "127.0.0.1:12345", *extra],
    )
    cli.main()
    assert events == (
        ["construct", "load", "ready", "close"] if backend == "a3" else ["construct", "shutdown", "close"]
    )
    events.clear()
    sys.argv += ["--shard-count", "2"]
    with pytest.raises(ValueError, match="does not support sharded owners"):
        cli.main()
    assert events == []


def test_remote_preparation_rejects_capture_before_fence_or_transfer(monkeypatch):
    obj = object.__new__(ple.AscendPLEHostEmbedding)
    torch.nn.Module.__init__(obj)
    obj._preparation_bound, obj._closing = True, False
    obj._shared_client = SimpleNamespace(failed=False)
    obj._shared_checkpoint = SimpleNamespace(rows=12)
    obj.prepared_rows = torch.zeros((2, 2, 160), dtype=torch.bfloat16)
    obj.shard_indices = SimpleNamespace(org_vocab_start_index=4, org_vocab_end_index=14)
    calls = []
    npu = SimpleNamespace(is_current_stream_capturing=lambda: True, synchronize=lambda _: calls.append("fence"))
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(ple, "_fetch_ple_rows", lambda *args: calls.append("transfer"))
    ids = torch.tensor([[4, 11]])
    with pytest.raises(RuntimeError, match="outside graph capture"):
        obj.prepare_rows(ids)
    assert not obj._shared_client.failed and calls == []
    npu.is_current_stream_capturing = lambda: False
    obj.prepare_rows(ids)
    assert calls == ["fence", "transfer"]


def test_hixl_reader_attaches_with_qwen_metadata(checkpoint, monkeypatch):
    import socket
    import threading

    from vllm_ascend.models.deepseek_v41.engram import shared_rdma

    table = ple.PLECheckpoint(checkpoint[0])
    client, server = socket.socketpair()
    monkeypatch.setattr(shared_rdma.socket, "create_connection", lambda *args, **kwargs: client)
    monkeypatch.setattr(shared_rdma, "_configure_socket", lambda wire, timeout=120: None)
    monkeypatch.setattr(shared_rdma, "_physical_device_id", lambda _: 7)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_device=lambda: 0), raising=False)
    received = []

    def server_thread():
        try:
            received.append(shared_rdma._receive(server))
            shared_rdma._send(server, {"error": "stop after attach"})
        finally:
            server.close()

    thread = threading.Thread(target=server_thread)
    thread.start()
    try:
        with pytest.raises(RuntimeError, match="stop after attach"):
            shared_rdma.RemoteReader("unused", "owner:123", capacity=5, metadata=table.metadata())
    finally:
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert received[0]["metadata"] == table.metadata()
    assert received[0]["physical_device"] == 7


def test_shared_quantized_ple_rejected_before_registering_owner(monkeypatch):
    from vllm_ascend.models.qwen4_exp.ple_quant import AscendPLEQuantizedEmbeddingMethod

    monkeypatch.setattr(ple, "get_etp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(ple, "get_tp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(ple, "get_current_vllm_config", lambda: SimpleNamespace())
    monkeypatch.setattr(ple, "shared_ple_config", lambda _: SimpleNamespace(backend="a3"))
    register = Mock()
    monkeypatch.setattr(ple, "register_host_offload_owner", register)
    with pytest.raises(ValueError, match="Shared PLE requires BF16"):
        ple.AscendPLEHostEmbedding(
            embedding_method=AscendPLEQuantizedEmbeddingMethod(mxfp8=False), params_dtype=torch.bfloat16
        )
    register.assert_not_called()


def test_310p_ple_local_tables_are_isolated_by_layer(checkpoint, resident_rows):
    from vllm_ascend._310p.models.qwen4_exp.ple_embedding import PLECheckpoint310

    root, data = checkpoint
    index = root / "model.safetensors.index.json"
    mapping = json.loads(index.read_text())["weight_map"]
    other = -data
    for i, shard in enumerate((other[:3], other[3:])):
        key = f"model.language_model.layers.11.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
        filename = f"other-{i}.safetensors"
        save_file({key: shard.contiguous()}, str(root / filename))
        mapping[key] = filename
    index.write_text(json.dumps({"weight_map": mapping}))
    (root / "config.json").write_text(json.dumps({"ple_layer_ids": [2, 12], "split_ngram_parts": 2}))
    with pytest.raises(ValueError, match="exactly one"):
        ple.PLECheckpoint(root)
    first = PLECheckpoint310(root, prefix="layers.1.ple.ple_embedding.ngram_embedding")
    second = PLECheckpoint310(root, prefix="model.layers.11.ple.ple_embedding.ngram_embedding")
    assert first.weight_names.isdisjoint(second.weight_names)
    assert first.weight_names | second.weight_names == set(mapping)
    assert first.identity != second.identity
    ids = torch.tensor([4, 0, 3, 1])
    for table, expected in [(first, data), (second, other)]:
        table.load_local(0, 5)
        assert torch.equal(table.lookup_cpu(ids, data.dtype), expected[ids])
    (root / "config.json").write_text(json.dumps({"ple_layer_ids": [2], "split_ngram_parts": 2}))
    with pytest.raises(ValueError, match="one-based"):
        PLECheckpoint310(root, prefix="layers.11.ple.ple_embedding.ngram_embedding")


@pytest.mark.parametrize("mxfp8", [False, True])
@pytest.mark.parametrize("defect", ["none", "missing", "dtype", "shape"])
def test_310p_ple_quantized_shards(tmp_path, mxfp8, defect, monkeypatch, resident_rows):
    from vllm_ascend._310p.models.qwen4_exp.ple_embedding import QuantizedPLECheckpoint310
    from vllm_ascend.models.qwen4_exp.ple_quant import AscendPLEQuantizedEmbeddingMethod

    method = AscendPLEQuantizedEmbeddingMethod(mxfp8=mxfp8)
    prefix = "model.layers.1.ple.ple_embedding.ngram_embedding"
    codes = (torch.arange(320).reshape(5, 64) % 17 - 8).to(method.weight_dtype)
    scales = torch.arange(10).reshape(5, 2) % 5
    scales = (scales + 125).byte() if mxfp8 else (scales + 1).float() / 8
    mapping = {}
    for i, span in enumerate([slice(0, 3), slice(3, 5)]):
        for suffix, source in [(".weight", codes), (method.scale_suffix, scales)]:
            tensor = source[span]
            key = f"{prefix}.shard_{i}{suffix}"
            if i == 1 and suffix == method.scale_suffix:
                if defect == "missing":
                    continue
                if defect == "dtype":
                    tensor = tensor.half()
                if defect == "shape":
                    tensor = tensor[:1]
            mapping[key] = f"{key}.safetensors"
            save_file({key: tensor}, str(tmp_path / mapping[key]))
    (tmp_path / "config.json").write_text(json.dumps({"ple_layer_ids": [2], "split_ngram_parts": 2}))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    if defect != "none":
        with pytest.raises(ValueError, match="PLE scale shard"):
            QuantizedPLECheckpoint310(tmp_path, prefix=prefix, method=method)
        return
    reader = QuantizedPLECheckpoint310(tmp_path, prefix=prefix, method=method)
    assert reader.weight_names == set(mapping)
    ids = torch.tensor([[4, 1, 0, 3], [2, 1, -1, 5]])
    factor = 2.0 ** (scales.float() - 127) if mxfp8 else scales
    reference = codes.float() * factor.repeat_interleave(32, dim=1)
    for start, end in [(0, 5), (1, 4), (5, 5)]:
        expected = torch.zeros(2, 4, 64)
        live = (ids >= start) & (ids < end)
        expected[live] = reference[ids[live]]
        reader.load_local(start, end)
        with resident_rows():
            actual = reader.lookup_cpu(ids, torch.float16)
        reader.close()
        torch.testing.assert_close(actual, expected.half(), rtol=0, atol=0)

    from vllm.models.qwen4_exp.common import ngram_embedding

    from vllm_ascend._310p.models.qwen4_exp import ple_embedding as local
    from vllm_ascend.models.qwen4_exp.ple_quant import load_ple_quantized_weights

    group = SimpleNamespace(rank_in_group=0, world_size=1)
    monkeypatch.setattr(ngram_embedding, "get_etp_group", lambda: group)
    monkeypatch.setattr(ngram_embedding, "get_tp_group", lambda: group)
    config = SimpleNamespace(model_config=SimpleNamespace(model=str(tmp_path)), additional_config={})
    monkeypatch.setattr(local, "get_current_vllm_config", lambda: config)
    layer = local.Ascend310PPLEHostEmbedding(
        5, 64, params_dtype=torch.float16, padding_size=1, prefix=prefix, embedding_method=method
    )
    assert layer.weight.is_meta and layer.weight_scale.is_meta
    assert layer._cpu_checkpoint._resident is not None
    assert layer.ple_external_checkpoint_names == set(mapping)
    owner = SimpleNamespace(ngram_embedding=layer)
    assert load_ple_quantized_weights(owner, iter(()), lambda _, rest: set(rest)) == set()
    method.process_weights_after_loading(layer)
    layer.init_310p_graph_rows(2, 4, torch.device("cpu"))
    layer.stage_310p_graph_rows(ids)
    assert torch.equal(layer.graph_rows_310p[0], reference[ids[0]].half())
    layer.close_host_offload()
    with pytest.raises(RuntimeError, match="closed"):
        layer.lookup_host_rows(ids)
