from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.offloader.base import NoopOffloader
from vllm.model_executor.offloader.prefetch import StaticBufferPool, _CpuParamOffloader

from vllm_ascend.model_executor.offloader.base import create_offloader
from vllm_ascend.model_executor.offloader.prefetch import _is_using_nz_weight, _ModuleOffloader
from vllm_ascend.quantization.nz import NzCastSpec
from vllm_ascend.quantization.quant_type import QuantType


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


@pytest.mark.parametrize(
    ("quant_type", "dtype", "transposed"),
    [
        (QuantType.W4A8MXFP, torch.uint8, True),
        (QuantType.W4A8MXFP, torch.uint8, False),
        (QuantType.W8A8MXFP, torch.float8_e4m3fn, False),
    ],
)
def test_mxfp_prefetch_reuses_padded_nz_slot(monkeypatch, quant_type, dtype, transposed):
    monkeypatch.setattr("vllm_ascend.model_executor.offloader.prefetch.is_internal_npu_format", lambda t: True)
    monkeypatch.setattr("vllm.model_executor.offloader.prefetch.should_pin_memory", lambda: False)
    monkeypatch.setattr(
        "vllm_ascend.model_executor.offloader.prefetch.torch_npu.get_storage_size",
        lambda t: t.untyped_storage().nbytes(),
        raising=False,
    )

    def padded_cast(self, tensor):
        flat = tensor.view(torch.uint8).flatten()
        storage = torch.cat((flat, flat[:4]))
        return storage[: flat.numel()].view(dtype).view_as(tensor)

    monkeypatch.setattr(NzCastSpec, "cast", padded_cast)
    shape = (2, 16, 32)
    modules = []
    for value in (17, 93):
        layer = torch.nn.Module()
        layer.quant_type = quant_type
        data = torch.full(shape, value, dtype=torch.uint8).view(dtype)
        layer.w13_weight = param = torch.nn.Parameter(data, requires_grad=False)
        module = object.__new__(_ModuleOffloader)
        module.module = layer
        module._param_offloaders = {"w13_weight": _CpuParamOffloader(layer, "w13_weight")}
        module._mx_layouts = {}
        nz = NzCastSpec().cast(param.data)
        param.data = nz.transpose(1, 2) if transposed else nz
        if quant_type == QuantType.W8A8MXFP:
            layer._mxfp8_moe_buffers = {"w13_weight": (nz, None)}
        param_stride = param.stride()
        module._capture_static_buffer_formats_from_npu_params()
        if quant_type == QuantType.W8A8MXFP:
            assert "w13_weight" not in layer._mxfp8_moe_buffers
        param.data = param.data.clone()  # Copy the exported bytes into host storage.
        module.sync_cpu_storage()
        modules.append(module)

    infos = [info for module in modules for info in module.get_param_infos()]
    pool = StaticBufferPool(infos, slot_capacity=1, device=torch.device("cpu"))
    for module in modules:
        module.assign_buffer_slot(pool, 0)

    for index, value in ((0, 17), (1, 93), (0, 17)):
        offloader = modules[index]._param_offloaders["w13_weight"]
        offloader._gpu_buffer.copy_(offloader._cpu_storage)
        assert offloader._gpu_buffer[-4:].tolist() == [value] * 4
        for module in modules:
            weight = module._param_offloaders["w13_weight"]._param
            assert weight.data_ptr() == offloader._gpu_buffer.data_ptr()
            assert weight.dtype == dtype
            assert weight.stride() == param_stride
            assert torch.equal(weight.view(torch.uint8), torch.full(weight.shape, value, dtype=torch.uint8))
