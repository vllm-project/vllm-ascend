"""CPU contract tests; these do not establish CANN/NPU correctness."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any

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
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.distributed.weight_transfer.sharded_rdt_compat",
        SimpleNamespace(require_backend=lambda: None),
    )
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


def test_real_factory_capability_and_hccl(monkeypatch):
    from vllm import platforms
    from vllm.distributed.weight_transfer.factory import WeightTransferEngineFactory, WeightTransferTrainerFactory

    from vllm_ascend.distributed import weight_transfer
    from vllm_ascend.distributed.weight_transfer.sharded_rdt_compat import SPLIT, missing_api

    factories = (WeightTransferEngineFactory, WeightTransferTrainerFactory)
    for factory in factories:
        registry = dict(factory._registry)
        for key in ("hccl", "npu_ipc", "sparse_hccl", "sharded_rdt_hixl"):
            registry.pop(key, None)
        monkeypatch.setattr(factory, "_registry", registry)
    weight_transfer.register_engine()
    for factory in factories:
        assert factory._resolve_engine("hccl").__name__.startswith("HCCL")
    monkeypatch.setattr(platforms, "current_platform", SimpleNamespace(device_type="npu"))
    for factory in factories:
        assert factory._registry["sharded_rdt_hixl"] is factory._registry["sharded_rdt"]
        if missing_api():
            with pytest.raises(RuntimeError, match="vllm-main-verified.commit"):
                factory._resolve_engine("sharded_rdt")
        elif not TYPE_CHECKING and not SPLIT:
            from vllm.distributed.weight_transfer.sharded_rdt_common import check_ray_rdt_version

            try:
                check_ray_rdt_version()
            except ValueError:
                with pytest.raises(ValueError, match="requires Ray"):
                    factory._resolve_engine("sharded_rdt")
            else:
                assert factory._resolve_engine("sharded_rdt").__name__.startswith("ShardedRDTHixl")
        else:
            assert factory._resolve_engine("sharded_rdt").__name__.startswith("ShardedRDTHixl")
