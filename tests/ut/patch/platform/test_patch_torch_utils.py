import sys
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch
from vllm.config import OffloadConfig, UVAOffloadConfig
from vllm.model_executor.offloader import UVAOffloader, create_offloader
from vllm.utils import torch_utils as upstream_torch_utils

import vllm_ascend.patch.platform.patch_weight_offload as patch_weight_offload
from vllm_ascend.platform import NPUPlatform


def test_upstream_uva_helper_uses_npu_platform(monkeypatch) -> None:
    import vllm.platforms

    platform = Mock(spec=NPUPlatform)
    tensor = torch.empty(1)
    monkeypatch.setattr(vllm.platforms, "current_platform", platform)
    assert upstream_torch_utils.get_accelerator_view_from_cpu_tensor(tensor) is (
        platform.get_accelerator_view_from_cpu_tensor.return_value
    )
    platform.get_accelerator_view_from_cpu_tensor.assert_called_once_with(tensor)


def test_npu_weight_offload_uses_pinned_cpu_copies(monkeypatch) -> None:
    monkeypatch.setenv("VLLM_WEIGHT_OFFLOADING_DISABLE_UVA", "0")
    offloader = create_offloader(OffloadConfig(uva=UVAOffloadConfig(cpu_offload_gb=1)))

    assert isinstance(offloader, UVAOffloader)
    assert offloader.pin_memory
    assert not offloader.uva_offloading


@pytest.mark.parametrize("pinned", [False, True])
def test_offload_stages_non_persistent_cpu_buffers(monkeypatch, pinned) -> None:
    class Module(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(2), requires_grad=False)
            self.register_buffer("_derived_gamma", torch.zeros(2), persistent=False)

    module = Module()
    tensor_to = torch.Tensor.to
    transfers = []

    def record_transfer(tensor, *args, **kwargs):
        transfers.append(kwargs["non_blocking"])
        return tensor_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: pinned)
    monkeypatch.setattr(torch.Tensor, "to", record_transfer)
    staged = patch_weight_offload._stage_parameter_restorations(module, {}, torch.device("cpu"))

    assert "_derived_gamma" in staged
    assert torch.equal(staged["_derived_gamma"], module._derived_gamma)
    assert transfers == [pinned]


def test_offload_format_query_failure_is_not_silenced(monkeypatch) -> None:
    import vllm_ascend.utils as ascend_utils

    tensor = Mock(spec=torch.Tensor)
    tensor.device = Mock(type="npu")
    monkeypatch.setattr(ascend_utils, "is_internal_npu_format", Mock(side_effect=RuntimeError("format query failed")))
    with pytest.raises(RuntimeError, match="format query failed"):
        patch_weight_offload._internal_npu_format(tensor)


def test_offload_restores_recorded_npu_internal_format(monkeypatch) -> None:
    import torch_npu

    class Module(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(2), requires_grad=False)

    module = Module()
    tensor = torch.ones(2)
    monkeypatch.setattr(
        torch_npu,
        "npu_format_cast",
        lambda value, fmt: ("formatted", value, fmt),
    )
    assert patch_weight_offload._stage_tensor_with_npu_format(module, "weight", tensor) is tensor

    setattr(module.weight, patch_weight_offload._OFFLOAD_NPU_FORMAT_ATTR, 29)
    assert patch_weight_offload._stage_tensor_with_npu_format(module, "weight", tensor) == (
        "formatted",
        tensor,
        29,
    )


def test_npu_uva_helper_requires_pinned_memory() -> None:
    cpu_tensor = Mock()
    cpu_tensor.is_pinned.return_value = False

    with pytest.raises(RuntimeError, match="pinned host memory"):
        NPUPlatform.get_accelerator_view_from_cpu_tensor(cpu_tensor)


@pytest.mark.parametrize("view_available", [False, True])
def test_npu_uva_helper_uses_ascend_operator(monkeypatch, view_available) -> None:
    monkeypatch.setitem(sys.modules, "vllm_ascend.vllm_ascend_C", ModuleType("vllm_ascend_C"))
    cpu_tensor = Mock()
    cpu_tensor.is_pinned.return_value = True
    view = torch.empty(1) if view_available else None
    operator = Mock(return_value=view)
    monkeypatch.setattr(torch.ops._C_ascend, "get_npu_view_from_cpu_tensor", operator, raising=False)

    if view_available:
        assert NPUPlatform.get_accelerator_view_from_cpu_tensor(cpu_tensor) is view
    else:
        with pytest.raises(RuntimeError, match="pinned_mem_register:True"):
            NPUPlatform.get_accelerator_view_from_cpu_tensor(cpu_tensor)
    operator.assert_called_once_with(cpu_tensor)
