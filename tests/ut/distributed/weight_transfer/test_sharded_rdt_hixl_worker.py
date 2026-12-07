"""CPU contract tests; these do not establish CANN/NPU correctness."""

import ast
import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[4]
MODULE_DIR = ROOT / "vllm_ascend/distributed/weight_transfer"


def test_shared_wrapper_maps_upstream_event_and_stream_factories():
    path = ROOT / "vllm_ascend/worker/v2/utils.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    wrapper = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "torch_cuda_wrapper"
    )
    # Execute the real wrapper in isolation from graph/compiler imports.
    torch = MagicMock()
    namespace: dict[str, Any] = {
        "contextmanager": contextmanager,
        "torch": torch,
        **{
            name: MagicMock()
            for name in (
                "UpdatableGraph",
                "torch_npu_graph_wrapper",
                "breakable_cudagraph",
                "weak_ref_tensor",
                "weak_ref_tensors",
                "logger",
            )
        },
    }
    exec(compile(ast.Module(body=[wrapper], type_ignores=[]), str(path), "exec"), namespace)
    with namespace["torch_cuda_wrapper"]():
        assert torch.Event is torch.npu.Event
        assert torch.cuda.Event is torch.npu.Event
        assert torch.cuda.Stream is torch.npu.Stream
        assert torch.cuda.stream is torch.npu.stream
        assert torch.cuda.current_stream is torch.npu.current_stream
    # Existing wrapper semantics are process-wide, including after exit.
    assert torch.Event is torch.npu.Event


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_worker_shutdown_rpc_propagates_engine_failure():
    from vllm_ascend.worker.worker import NPUWorker

    worker = object.__new__(NPUWorker)
    engine = MagicMock()
    engine.shutdown.side_effect = RuntimeError("HIXL close failed")
    worker.weight_transfer_engine = engine
    worker._weight_update_active = False

    with pytest.raises(RuntimeError, match="HIXL close failed"):
        worker.shutdown_weight_transfer_engine()

    assert worker.weight_transfer_engine is engine
    engine.shutdown.assert_called_once_with()


@pytest.mark.parametrize("platform", ["cuda", "npu"])
def test_public_backend_name_dispatches_both_factories(monkeypatch, platform):
    worker: Any = type("WorkerFactory", (), {})
    trainer: Any = type("TrainerFactory", (), {})
    original_worker, original_trainer = object(), object()
    worker._registry = {"sharded_rdt": lambda: original_worker}
    trainer._registry = {"sharded_rdt": lambda: original_trainer}
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.weight_transfer.factory",
        SimpleNamespace(WeightTransferEngineFactory=worker, WeightTransferTrainerFactory=trainer),
    )
    monkeypatch.setitem(
        sys.modules, "vllm.platforms", SimpleNamespace(current_platform=SimpleNamespace(device_type=platform))
    )
    new_worker, new_trainer = object(), object()
    for suffix, symbol, result in (
        ("engine", "ShardedRDTHixlWeightTransferEngine", new_worker),
        ("trainer", "ShardedRDTHixlTrainerWeightTransferEngine", new_trainer),
    ):
        name = f"vllm_ascend.distributed.weight_transfer.sharded_rdt_{suffix}"
        module = ModuleType(name)
        setattr(module, symbol, result)
        monkeypatch.setitem(sys.modules, name, module)
    module = load_file("sharded_factory_test", MODULE_DIR / "__init__.py")
    module._register_sharded_rdt()
    module._register_sharded_rdt()
    assert list(worker._registry) == ["sharded_rdt"]
    assert list(trainer._registry) == ["sharded_rdt"]
    assert worker._registry["sharded_rdt"]() is (new_worker if platform == "npu" else original_worker)
    assert trainer._registry["sharded_rdt"]() is (new_trainer if platform == "npu" else original_trainer)


def test_registered_in_trainer_factory(monkeypatch):
    from vllm.distributed.weight_transfer import WeightTransferTrainerFactory
    from vllm_ascend.distributed.weight_transfer.sharded_rdt_trainer import (
        ShardedRDTHixlTrainerWeightTransferEngine as ShardedRDTTrainerWeightTransferEngine,
    )

    from vllm_ascend.distributed.weight_transfer import _register_sharded_rdt

    monkeypatch.setattr(WeightTransferTrainerFactory, "_registry", dict(WeightTransferTrainerFactory._registry))
    from vllm.distributed.weight_transfer import WeightTransferEngineFactory

    monkeypatch.setattr(WeightTransferEngineFactory, "_registry", dict(WeightTransferEngineFactory._registry))
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "device_type", "npu")
    _register_sharded_rdt()
    cls = WeightTransferTrainerFactory._registry["sharded_rdt"]()
    assert cls is ShardedRDTTrainerWeightTransferEngine
