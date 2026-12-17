"""CPU contract tests; these do not establish CANN/NPU correctness."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[4]
MODULE_DIR = ROOT / "vllm_ascend/distributed/weight_transfer"


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("platform", ["cuda", "npu"])
@pytest.mark.parametrize("missing", [None, "worker", "trainer", "both"])
def test_public_backend_name_dispatches_both_factories(monkeypatch, platform, missing):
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
    for factory, name in ((worker, "worker"), (trainer, "trainer")):
        if missing in (name, "both"):
            factory._registry.clear()
        factory.register_engine = lambda key, *args, f=factory: f._registry.update({key: args})
    module.register_engine()
    module._register_sharded_rdt()
    for factory in (worker, trainer):
        assert "hccl" in factory._registry
    if missing:
        for factory, name, original in ((worker, "worker", original_worker), (trainer, "trainer", original_trainer)):
            if missing in (name, "both"):
                assert "sharded_rdt" not in factory._registry
            elif platform == "cuda":
                assert factory._registry["sharded_rdt"]() is original
            else:
                with pytest.raises(RuntimeError, match="both"):
                    factory._registry["sharded_rdt"]()
        return
    assert worker._registry["sharded_rdt"]() is (new_worker if platform == "npu" else original_worker)
    assert trainer._registry["sharded_rdt"]() is (new_trainer if platform == "npu" else original_trainer)
