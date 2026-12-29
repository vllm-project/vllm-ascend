# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.patch.worker import patch_uva
from vllm_ascend.patch.worker.patch_uva import _int64_storage, _zeros_on_npu


def test_uint64_npu_zeros_view_int64_storage(monkeypatch):
    viewed = {}

    class _FakeStorage:
        def view(self, dtype):
            viewed["dtype"] = dtype
            return "uint64-view"

    def _zeros(*args, **kwargs):
        viewed["zeros"] = (args, kwargs)
        return _FakeStorage()

    monkeypatch.setattr(torch, "zeros", _zeros)
    cpu = torch.empty(4, dtype=torch.uint64)

    assert _zeros_on_npu(cpu) == "uint64-view"
    assert viewed["zeros"] == ((cpu.shape,), {"dtype": torch.int64, "device": "npu"})
    assert viewed["dtype"] == torch.uint64


def test_supported_dtype_uses_zeros_like(monkeypatch):
    monkeypatch.setattr(torch, "zeros_like", lambda cpu, device: ("zeros_like", device, cpu.dtype))
    cpu = torch.empty(2, dtype=torch.int32)

    assert _zeros_on_npu(cpu) == ("zeros_like", "npu", torch.int32)


def test_uint64_int64_storage_keeps_pointer_bits():
    high_bit = torch.tensor([0, 2**63 + 3], dtype=torch.uint64)
    storage = torch.zeros(2, dtype=torch.int64)
    viewed = storage.view(torch.uint64)

    _int64_storage(viewed).copy_(_int64_storage(high_bit))

    assert viewed.tolist() == high_bit.tolist()
    assert _int64_storage(torch.zeros(2, dtype=torch.int32)).dtype == torch.int32


@pytest.fixture(autouse=True)
def _clear_uva_probe_cache():
    patch_uva._probe_pinned_mem_register_supported.cache_clear()
    yield
    patch_uva._probe_pinned_mem_register_supported.cache_clear()


@pytest.mark.parametrize(
    "alloc_conf",
    [
        None,
        "",
        "expandable_segments:True",
        "pinned_mem_register:False",
        "expandable_segments:True,pinned_mem_register:false",
    ],
)
def test_is_uva_available_disabled_without_pinned_mem_register(monkeypatch, alloc_conf):
    if alloc_conf is None:
        monkeypatch.delenv("PYTORCH_NPU_ALLOC_CONF", raising=False)
    else:
        monkeypatch.setenv("PYTORCH_NPU_ALLOC_CONF", alloc_conf)
    assert patch_uva.is_uva_available() is False


@pytest.mark.parametrize(
    "alloc_conf",
    [
        "pinned_mem_register:True",
        "expandable_segments:True,pinned_mem_register:true",
        "expandable_segments:True, pinned_mem_register : True",
    ],
)
def test_is_uva_available_probe_succeeds(monkeypatch, alloc_conf):
    monkeypatch.setenv("PYTORCH_NPU_ALLOC_CONF", alloc_conf)
    fake_probe = MagicMock(name="pinned_probe")
    fake_view = MagicMock(name="npu_view")
    with (
        patch.object(patch_uva, "check_triton_ascend_version_valid", return_value=True),
        patch.object(patch_uva, "import_module") as load_extension,
        patch.object(torch, "empty", return_value=fake_probe),
        patch.object(torch.ops, "_C_ascend", create=True) as ops,
    ):
        ops.get_npu_view_from_cpu_tensor.return_value = fake_view
        assert patch_uva.is_uva_available() is True
        # Cached probe should not re-run on subsequent calls.
        assert patch_uva.is_uva_available() is True
        load_extension.assert_called_once_with("vllm_ascend.vllm_ascend_C")
        ops.get_npu_view_from_cpu_tensor.assert_called_once_with(fake_probe)


def test_is_uva_available_falls_back_when_driver_rejects_pinned_mem_register(monkeypatch):
    monkeypatch.setenv("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True,pinned_mem_register:True")
    warned: list[str] = []
    monkeypatch.setattr(patch_uva.logger, "warning_once", lambda msg, *args: warned.append(msg % args if args else msg))
    with (
        patch.object(patch_uva, "check_triton_ascend_version_valid", return_value=True),
        patch.object(patch_uva, "import_module"),
        patch.object(torch, "empty", return_value=MagicMock()),
        patch.object(torch.ops, "_C_ascend", create=True) as ops,
    ):
        ops.get_npu_view_from_cpu_tensor.return_value = None
        assert patch_uva.is_uva_available() is False
    assert warned and "pinned_mem_register" in warned[0]


def test_is_uva_available_falls_back_on_probe_exception(monkeypatch):
    monkeypatch.setenv("PYTORCH_NPU_ALLOC_CONF", "pinned_mem_register:True")
    warned: list[str] = []
    monkeypatch.setattr(patch_uva.logger, "warning_once", lambda msg, *args: warned.append(msg % args if args else msg))
    with (
        patch.object(patch_uva, "check_triton_ascend_version_valid", return_value=True),
        patch.object(patch_uva, "import_module"),
        patch.object(torch, "empty", side_effect=RuntimeError("no npu")),
    ):
        assert patch_uva.is_uva_available() is False
    assert warned and "no npu" in warned[0]
