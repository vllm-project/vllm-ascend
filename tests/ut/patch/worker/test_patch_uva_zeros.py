# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import numpy as np
import torch

from vllm_ascend.patch.worker import patch_uva


def test_uint64_init_uses_int64_device_zeros(monkeypatch):
    recorded = {}

    class _DeviceStorage:
        def view(self, dtype):
            recorded["view_dtype"] = dtype
            return "uint64-view"

    real_zeros = torch.zeros

    def fake_zeros(size, *, dtype=None, device=None, pin_memory=False):
        if device == "cpu":
            return real_zeros(size, dtype=dtype)
        recorded["zeros"] = (size, dtype, device)
        return _DeviceStorage()

    monkeypatch.setattr(torch, "zeros", fake_zeros)
    monkeypatch.setattr(patch_uva, "is_pin_memory_available", lambda: True)
    monkeypatch.setattr(patch_uva, "current_platform", SimpleNamespace(device_type="npu"))

    buf = patch_uva.AscendNonUvaBuffer(4, torch.uint64)

    assert buf._uva == "uint64-view"
    assert buf.cpu.dtype == torch.uint64
    assert buf.np.dtype == np.uint64
    assert recorded["zeros"] == (4, torch.int64, "npu")
    assert recorded["view_dtype"] == torch.uint64


def test_non_uint64_init_delegates_to_base(monkeypatch):
    recorded = {}

    def fake_init(self, size, dtype):
        recorded["init"] = (size, dtype)

    monkeypatch.setattr(patch_uva.NonUvaBuffer, "__init__", fake_init)
    patch_uva.AscendNonUvaBuffer(2, torch.int32)

    assert recorded["init"] == (2, torch.int32)


def test_non_uint64_uva_delegates_to_base(monkeypatch):
    monkeypatch.setattr(patch_uva.NonUvaBuffer, "uva", lambda self, n=None: ("base", n))
    buf = patch_uva.AscendNonUvaBuffer.__new__(patch_uva.AscendNonUvaBuffer)
    buf._uva = torch.zeros(2, dtype=torch.int32)

    assert buf.uva(1) == ("base", 1)


def test_uint64_uva_copies_through_int64_view():
    buf = patch_uva.AscendNonUvaBuffer.__new__(patch_uva.AscendNonUvaBuffer)
    buf.cpu = torch.zeros(4, dtype=torch.uint64)
    buf.np = buf.cpu.numpy()
    buf._uva = torch.zeros(4, dtype=torch.int64).view(torch.uint64)
    buf.np[:2] = np.array([2**63 + 3, 2**64 - 1], dtype=np.uint64)

    prefix = buf.uva(2)
    assert prefix.dtype == torch.uint64
    assert prefix.tolist() == [2**63 + 3, 2**64 - 1]

    buf.np[2:] = 5
    assert buf.uva().tolist() == [2**63 + 3, 2**64 - 1, 5, 5]


def test_uint64_int64_storage_keeps_pointer_bits():
    high_bit = torch.tensor([0, 2**63 + 3], dtype=torch.uint64)
    storage = torch.zeros(2, dtype=torch.int64)
    viewed = storage.view(torch.uint64)

    patch_uva._int64_storage(viewed).copy_(patch_uva._int64_storage(high_bit))

    assert viewed.tolist() == high_bit.tolist()
    assert patch_uva._int64_storage(torch.zeros(2, dtype=torch.int32)).dtype == torch.int32


def test_non_uva_buffer_binding():
    from vllm.v1.worker.gpu import buffer_utils

    assert buffer_utils.NonUvaBuffer is patch_uva.AscendNonUvaBuffer
