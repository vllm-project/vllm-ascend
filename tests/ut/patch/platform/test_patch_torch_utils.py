import sys
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch
from vllm.utils import torch_utils as upstream_torch_utils

from vllm_ascend.patch.platform import patch_torch_utils  # noqa: F401
from vllm_ascend.platform import NPUPlatform
from vllm_ascend.utils import vllm_version_is


def test_upstream_uva_helper_uses_npu_platform(monkeypatch) -> None:
    if vllm_version_is("0.34.0"):
        assert upstream_torch_utils.get_accelerator_view_from_cpu_tensor == (
            NPUPlatform.get_accelerator_view_from_cpu_tensor
        )
    else:
        import vllm.platforms

        platform = Mock(spec=NPUPlatform)
        tensor = torch.empty(1)
        monkeypatch.setattr(vllm.platforms, "current_platform", platform)
        assert upstream_torch_utils.get_accelerator_view_from_cpu_tensor(tensor) is (
            platform.get_accelerator_view_from_cpu_tensor.return_value
        )
        platform.get_accelerator_view_from_cpu_tensor.assert_called_once_with(tensor)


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
