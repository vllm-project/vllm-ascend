# SPDX-License-Identifier: Apache-2.0
"""Backend dispatch tests using the real model initialization statements."""

import ast
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from vllm_ascend import shared_engram
from vllm_ascend.ascend_config import EngramOffloadConfig, SharedEngramConfig

ROOT = Path(__file__).resolve().parents[3] / "vllm_ascend/models/deepseek_v41"


@pytest.mark.parametrize("backend", ["a2", "a5"])
def test_tcp_owner_still_requires_hixl_engine(monkeypatch, capsys, backend):
    cli = ["shared_engram", "--backend", backend, "--model", "model", "--endpoint", "127.0.0.1:29500"]
    monkeypatch.setattr(sys, "argv", cli)
    with pytest.raises(SystemExit) as exc:
        shared_engram.dispatch()
    assert exc.value.code == 2
    assert "--engine-endpoint" in capsys.readouterr().err


@pytest.mark.parametrize(
    "backend,sharded",
    [(backend, sharded) for backend in (None, "a2", "a3", "a5") for sharded in (False, True)] + [("local", False)],
)
@pytest.mark.parametrize("local_sharing", [False, True])
def test_model_selects_exactly_one_backend(monkeypatch, backend, sharded, local_sharing):
    module = ast.parse((ROOT / "model.py").read_text())
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "DeepseekV41Model")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    start = next(
        i
        for i, n in enumerate(init.body)
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "shared_config" for t in n.targets)
    )
    end = next(i for i in range(start, len(init.body)) if isinstance(init.body[i], ast.With))
    tree = ast.fix_missing_locations(
        ast.Module(
            body=[ast.parse("from __future__ import annotations").body[0], *init.body[start:end]],
            type_ignores=[],
        )
    )
    calls = []
    package = types.ModuleType("_unified_test")
    package.__path__ = []
    engram = types.ModuleType("_unified_test.engram")
    engram.__path__ = []
    rdma = types.ModuleType("_unified_test.engram.shared_rdma")
    pool = types.ModuleType("_unified_test.engram.shared_pool")

    def create_reader(*args, **kwargs):
        calls.append("hixl")
        return types.SimpleNamespace(shard={"index": 0, "count": 1})

    def create_sharded_reader(*args, **kwargs):
        calls.append("hixl-sharded")
        return object()

    def identity(*args):
        calls.append("gva")
        return "identity"

    def resolve(endpoint, fingerprint, *, rpc_timeout):
        calls.append("uva")
        return {"endpoint": endpoint, "fingerprint": fingerprint, "generation": "g", "rpc_timeout": rpc_timeout}

    monkeypatch.setattr(rdma, "RemoteReader", create_reader, raising=False)
    monkeypatch.setattr(rdma, "ShardedRemoteReader", create_sharded_reader, raising=False)
    monkeypatch.setattr(rdma, "capacity_for_batch", lambda *args: 32, raising=False)
    monkeypatch.setattr(pool, "checkpoint_identity", identity, raising=False)
    for name, item in [
        (package.__name__, package),
        (engram.__name__, engram),
        (rdma.__name__, rdma),
        (pool.__name__, pool),
    ]:
        monkeypatch.setitem(sys.modules, name, item)
    config = (
        None
        if backend is None
        else SharedEngramConfig(backend="a5", endpoints=["/run/engram.sock"], timeout_seconds=45)
        if backend == "local"
        else SharedEngramConfig(
            backend=backend,
            endpoints=["owner0:29500", "owner1:29500"] if sharded else ["owner:29500"],
            capacity=65536,
            library_path=None,
            listen_port=None,
            local_comm_res=None,
        )
    )
    model = types.SimpleNamespace(
        has_engram=True,
        engram_layout=types.SimpleNamespace(primes=[[[1]]]),
        engram_dp_shared_memory=local_sharing,
        engram_weight_root="model",
    )
    vc = types.SimpleNamespace(
        engram_config=types.SimpleNamespace(dp_shared_memory=True),
        load_config=types.SimpleNamespace(load_format="auto", safetensors_load_strategy="lazy"),
        scheduler_config=types.SimpleNamespace(max_num_batched_tokens=1),
        compilation_config=types.SimpleNamespace(max_cudagraph_capture_size=1),
    )
    ns = dict(
        __package__=package.__name__,
        self=model,
        vllm_config=vc,
        cpu_offload=True,
        checkpoint_layout=lambda _: {"fingerprint": "hash", "tables": {"layer": {"codes": {"name": "weight"}}}},
        resolve_node_table=resolve,
        get_ascend_config=lambda: types.SimpleNamespace(shared_engram=config),
        get_tensor_model_parallel_world_size=lambda: 1,
        checkpoint_identity=identity,
        EngramOffloadConfig=EngramOffloadConfig,
        SharedEngramConfig=SharedEngramConfig,
    )
    if backend in ("a2", "a5") and not local_sharing:
        with pytest.raises(ValueError, match="local DP sharing enabled"):
            exec(compile(tree, str(ROOT / "model.py"), "exec"), ns)
        assert not calls
        return
    exec(compile(tree, str(ROOT / "model.py"), "exec"), ns)
    hixl = "hixl-sharded" if sharded else "hixl"
    assert calls == ({None: [], "a2": [hixl], "a3": ["gva"], "a5": [hixl], "local": ["uva"]}[backend])
    if backend == "local":
        assert model.engram_dp_shared_memory
        assert model.engram_node_shared == {
            "endpoint": "/run/engram.sock",
            "fingerprint": "hash",
            "generation": "g",
            "rpc_timeout": 45,
        }
        assert model.node_shared_engram_weight_names == {"weight"}
    assert (model._engram_remote_reader is not None) == (backend in ("a2", "a5"))
    if backend in ("a2", "a5"):
        assert model.engram_dp_shared_memory
    assert (ns["shared_pool_endpoint"] is not None) == (backend == "a3")


@pytest.mark.parametrize(
    "options,message",
    [
        ({"remote_reader": object(), "shared_pool_endpoint": ["owner:1"]}, "mutually exclusive"),
        ({"remote_reader": object(), "cpu_offload": True}, "dp_shared_memory"),
        ({"remote_reader": object(), "dp_shared_memory": True}, "cpu_offload"),
        (
            {
                "remote_reader": object(),
                "cpu_offload": True,
                "dp_shared_memory": True,
                "storage_dtype": torch.bfloat16,
            },
            "INT8 or FP8",
        ),
    ],
)
def test_embedding_rejects_invalid_backend_options(options, message):
    module = ast.parse((ROOT / "engram/embedding.py").read_text())
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "AscendParallelEngramEmbedding")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    tree = ast.fix_missing_locations(
        ast.Module(body=[ast.parse("from __future__ import annotations").body[0], init], type_ignores=[])
    )
    ns: dict[str, Any] = {"torch": torch}
    exec(compile(tree, str(ROOT / "engram/embedding.py"), "exec"), ns)
    with pytest.raises(ValueError, match=message):
        ns["__init__"](types.SimpleNamespace(), 32, 256, (32,), 0, **options)


@pytest.mark.parametrize("backend", [None, "a2", "a3", "a5"])
def test_checkpoint_loading_routes_by_backend(backend):
    module = ast.parse((ROOT / "engram/embedding.py").read_text())
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "AscendParallelEngramEmbedding")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "load_checkpoint")
    tree = ast.fix_missing_locations(
        ast.Module(body=[ast.parse("from __future__ import annotations").body[0], method], type_ignores=[])
    )
    ns: dict[str, Any] = {}
    exec(compile(tree, str(ROOT / "engram/embedding.py"), "exec"), ns)
    calls = []
    embedding = types.SimpleNamespace(
        _offload_pool=None,
        _remote_reader=object() if backend in ("a2", "a5") else None,
        _shared_pool_client=object() if backend == "a3" else None,
        _shared_pool_spec=(None, None, "layers.1.engram.embed"),
        _shared_group=None,
        _load_into_storage=lambda *args: calls.append(args),
    )
    ns["load_checkpoint"](embedding, "model", "layers.1.engram.embed.weight")
    assert bool(calls) == (backend is None)
    if backend == "a3":
        with pytest.raises(ValueError, match="checkpoint key mismatch"):
            ns["load_checkpoint"](embedding, "model", "layers.2.engram.embed.weight")


def test_node_shared_load_is_single_use(tmp_path):
    module = ast.parse((ROOT / "model.py").read_text())
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "AscendDeepseekV41LLMForCausalLM")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "load_weights")
    tree = ast.Module(body=[ast.parse("from __future__ import annotations").body[0], method], type_ignores=[])
    ns: dict[str, Any] = {"AscendParallelEngramEmbedding": types.SimpleNamespace, "EngramSharedLoadError": RuntimeError}
    exec(compile(tree, str(ROOT / "model.py"), "exec"), ns)
    shard = tmp_path / "model.safetensors"
    table_key = "layers.0.engram.embed.weight"
    save_file({table_key: torch.zeros(1), "other.weight": torch.ones(1)}, shard)
    consumed = []

    def weights():
        # The lazy loader omits the owner-backed tensor in both checkpoints.
        with safe_open(shard, framework="pt") as f:
            tensor = f.get_tensor("other.weight")
            consumed.append(tensor.item())
            yield "other.weight", tensor

    table = types.SimpleNamespace(_node_lease=object())
    model = types.SimpleNamespace(
        model=types.SimpleNamespace(has_engram=True, engram_node_shared={"generation": "old"}),
        _node_shared_load_started=False,
        _is_milestone_weight=lambda _: True,
        _load_model_weights=lambda pairs: {name for name, _ in pairs},
        named_modules=lambda: [("table", table)],
    )
    assert ns["load_weights"](model, weights()) == {"other.weight", "table.weight", "table.weight_scale_inv"}
    save_file({table_key: torch.ones(1), "other.weight": torch.zeros(1)}, shard)
    with pytest.raises(RuntimeError, match="Node-shared Engram"):
        ns["load_weights"](model, weights())
    assert consumed == [1]


@pytest.mark.parametrize("backend", [None, "a2", "a3", "a5"])
def test_checkpoint_filter_for_external_tables(backend):
    module = ast.parse((ROOT / "model.py").read_text())
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "AscendDeepseekV41LLMForCausalLM")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    assignment = next(
        n
        for n in init.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Attribute) and t.attr == "filter_unused_checkpoint_weights" for t in n.targets)
    )
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "is_unused_checkpoint_weight")
    shared_assignment = next(
        n
        for n in init.body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "shared_config" for t in n.targets)
    )
    tree = ast.fix_missing_locations(
        ast.Module(
            body=[ast.parse("from __future__ import annotations").body[0], shared_assignment, assignment, method],
            type_ignores=[],
        )
    )
    shared = None if backend is None else SharedEngramConfig(backend=backend, endpoint="owner:29500")
    model = types.SimpleNamespace(
        config=types.SimpleNamespace(engram_layer_ids=[1]),
        model=types.SimpleNamespace(node_shared_engram_weight_names=set()),
    )
    ns: dict[str, Any] = dict(
        self=model,
        get_ascend_config=lambda: types.SimpleNamespace(shared_engram=shared),
        SharedEngramConfig=SharedEngramConfig,
    )
    exec(compile(tree, str(ROOT / "model.py"), "exec"), ns)
    assert ns["is_unused_checkpoint_weight"](model, "model.layers.1.engram.embed.weight") == (backend in ("a2", "a5"))
    assert not ns["is_unused_checkpoint_weight"](model, "model.layers.2.engram.embed.weight")
    if backend == "a5":
        model.model.node_shared_engram_weight_names = {"layers.1.engram.embed.weight", "layers.1.engram.embed.scale"}
        assert ns["is_unused_checkpoint_weight"](model, "layers.1.engram.embed.scale")
        assert not ns["is_unused_checkpoint_weight"](model, "other.layers.1.engram.embed.weight")
