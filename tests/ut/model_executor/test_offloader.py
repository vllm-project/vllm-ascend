from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.model_executor.offloader import base, prefetch
from vllm.model_executor.offloader.base import NoopOffloader
from vllm.model_executor.offloader.prefetch import StaticBufferPool, _CpuParamOffloader

from vllm_ascend.model_executor.offloader.base import create_offloader
from vllm_ascend.model_executor.offloader.prefetch import _is_using_nz_weight, _ModuleOffloader
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
from vllm_ascend.quantization.nz import NzCastSpec


def test_create_offloader_without_config_returns_noop():
    offloader = create_offloader(None)

    assert isinstance(offloader, NoopOffloader)


def test_create_offloader_for_non_prefetch_backend_returns_noop():
    offload_config = SimpleNamespace(
        offload_backend=None,
        prefetch=None,
    )

    offloader = create_offloader(offload_config)

    assert isinstance(offloader, NoopOffloader)


def test_is_using_nz_weight_handles_invalid_npu_format(monkeypatch):
    param = SimpleNamespace(
        data=SimpleNamespace(device=SimpleNamespace(type="npu")),
    )

    monkeypatch.setattr(
        "vllm_ascend.model_executor.offloader.prefetch.torch_npu.get_npu_format",
        lambda _: object(),
        raising=False,
    )

    assert not _is_using_nz_weight(param)


def test_mxfp4_prefetch_reuses_padded_nz_slot(monkeypatch):
    monkeypatch.setattr("vllm.model_executor.offloader.prefetch.should_pin_memory", lambda: False)
    monkeypatch.setattr(
        "vllm_ascend.model_executor.offloader.prefetch.torch_npu.get_storage_size",
        lambda t: t.untyped_storage().nbytes(),
        raising=False,
    )

    def padded_cast(self, tensor):
        flat = tensor.flatten()
        storage = torch.cat((flat, flat[:4]))
        return storage[: flat.numel()].view_as(tensor)

    monkeypatch.setattr(NzCastSpec, "cast", padded_cast)
    shape = (2, 16, 32)
    modules = []
    for value in (17, 93):
        layer = AscendRoutedExperts.__new__(AscendRoutedExperts)
        torch.nn.Module.__init__(layer)
        layer.layer_name = "model.experts"
        layer.w13_weight = param = torch.nn.Parameter(torch.full(shape, value, dtype=torch.uint8), requires_grad=False)
        module = object.__new__(_ModuleOffloader)
        module.module = layer
        module._param_offloaders = {"w13_weight": _CpuParamOffloader(layer, "w13_weight")}
        module._mxfp4_layouts = {}
        param._mxfp4_nz_spec = NzCastSpec()
        param.data = param._mxfp4_nz_spec.cast(param.data)
        module._capture_static_buffer_formats_from_npu_params()
        param.data = param.data.clone()  # Copy the exported bytes into host storage.
        module.sync_cpu_storage()
        modules.append(module)

    infos = [info for module in modules for info in module.get_param_infos()]
    pool = StaticBufferPool(infos, slot_capacity=1, device=torch.device("cpu"))
    active = object.__new__(prefetch.PrefetchOffloader)
    active.module_offloaders = modules
    monkeypatch.setattr(base, "_instance", active)
    for module in modules:
        module.assign_buffer_slot(pool, 0)
        with pytest.raises(NotImplementedError, match="Cannot reload prefetched MXFP4"):
            module.module.validate_weight_reload()

    for index, value in ((0, 17), (1, 93), (0, 17)):
        offloader = modules[index]._param_offloaders["w13_weight"]
        offloader._gpu_buffer.copy_(offloader._cpu_storage)
        assert offloader._gpu_buffer[-4:].tolist() == [value] * 4
        for module in modules:
            weight = module._param_offloaders["w13_weight"]._param
            assert weight.data_ptr() == offloader._gpu_buffer.data_ptr()
            assert torch.equal(weight, torch.full(shape, value, dtype=torch.uint8))


def _assign_prefetch_slot(monkeypatch, backend, model, key):
    monkeypatch.setattr(torch.cuda, "Stream", lambda: None)
    config = SimpleNamespace(
        offload_backend=backend,
        uva=None,
        prefetch=SimpleNamespace(
            offload_group_size=1, offload_num_in_group=1, offload_prefetch_step=1, offload_params={key}
        ),
    )
    active = base.create_offloader(config) if backend == "auto" else create_offloader(config)
    monkeypatch.setattr(base, "_instance", active)
    monkeypatch.setattr("vllm.model_executor.offloader.prefetch.should_pin_memory", lambda: False)
    module = object.__new__(prefetch._ModuleOffloader if backend == "auto" else _ModuleOffloader)
    active.module_offloaders = [module]
    module.module = model
    offloader = _CpuParamOffloader(module.module, key)
    module._param_offloaders = {key: offloader}
    module._mxfp4_layouts = {}
    module.sync_cpu_storage()
    pool = StaticBufferPool(module.get_param_infos(), slot_capacity=1, device=torch.device("cpu"))
    module.assign_buffer_slot(pool, 0)
    return offloader


@pytest.mark.parametrize("backend", ["auto", "prefetch"])
@pytest.mark.parametrize("name", ["w13_weight_scale", "w2_weight_scale"])
def test_mxfp4_scale_only_prefetch_rejects_reload(monkeypatch, backend, name):
    layer = AscendRoutedExperts.__new__(AscendRoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.layer_name = "model.experts"
    layer.w13_weight = torch.nn.Parameter(torch.ones(2, 64, 32), requires_grad=False)
    layer.w13_weight._mxfp4_nz_spec = NzCastSpec()
    layer.register_parameter(
        name, torch.nn.Parameter(torch.full((2, 64, 2), 17, dtype=torch.uint8), requires_grad=False)
    )
    model = torch.nn.Module()
    model.experts = layer
    offloader = _assign_prefetch_slot(monkeypatch, backend, model, f"experts.{name}")
    with pytest.raises(NotImplementedError, match=f"Cannot reload prefetched MXFP4.*{name}"):
        layer.validate_weight_reload()
    assert torch.all(offloader._cpu_storage == 17)


@pytest.mark.parametrize("backend", ["auto", "prefetch"])
@pytest.mark.parametrize("name", ["weight", "weight_scale"])
def test_mxfp4_linear_prefetch_rejects_reload_before_writes(monkeypatch, backend, name):
    from vllm_ascend.worker.worker import NPUWorker

    model = torch.nn.Module()
    linear = model.o_proj = torch.nn.Module()
    linear._mxfp4_original_shapes = {"weight": (64, 32), "weight_scale": (64, 2)}
    for key, shape in (("weight", (32, 64)), ("weight_scale", (1, 64, 2))):
        linear.register_parameter(
            key, torch.nn.Parameter(torch.full(shape, 17, dtype=torch.uint8), requires_grad=False)
        )
    offloader = _assign_prefetch_slot(monkeypatch, backend, model, f"o_proj.{name}")
    worker = NPUWorker.__new__(NPUWorker)
    worker.model_runner = MagicMock()
    worker.model_runner.get_model.return_value = model
    worker._check_nz_disabled = MagicMock()
    worker._weight_update_active = False
    worker._incomplete_weight_updates = set()
    worker.model_config = SimpleNamespace(sleep_preserve_parameter_names=[])
    error = f"Cannot reload prefetched MXFP4 Linear parameter: o_proj.{name}"
    with pytest.raises(NotImplementedError, match=error):
        worker._start_weight_update()
    with pytest.raises(NotImplementedError, match=error):
        worker.reload_weights()
    with pytest.raises(NotImplementedError, match=error):
        worker.reload_weights(iter(()))
    worker.model_runner.reload_weights.assert_not_called()
    assert torch.all(offloader._cpu_storage == 17)
