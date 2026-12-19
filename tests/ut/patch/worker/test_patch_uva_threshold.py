# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The UVA size floor keeps scalar-accessed buffers off host memory.

Ascend kernels reach UVA host memory only with block-wide accesses; a scalar
access or an atomic to host memory faults the AI core and can hang the device.
The sampler reads per-request state one element at a time, so only buffers above
the configured floor may be mapped.
"""

import pytest
import torch

from vllm_ascend.patch.worker import patch_uva


@pytest.fixture
def no_device_fallback(monkeypatch):
    """Keep the wrapper constructible on a CPU-only unit-test host."""
    monkeypatch.setattr(patch_uva, "_zeros_on_npu", lambda cpu: torch.zeros_like(cpu))


def test_buffer_nbytes_handles_int_and_tuple_sizes():
    assert patch_uva._buffer_nbytes(1024, torch.int32) == 4096
    assert patch_uva._buffer_nbytes((64, 128), torch.int32) == 64 * 128 * 4
    assert patch_uva._buffer_nbytes((2, 3, 4), torch.float32) == 24 * 4


def test_small_buffer_stays_device_resident(monkeypatch, no_device_fallback):
    """Per-request state must not be mapped even when UVA is enabled."""
    monkeypatch.setattr(patch_uva, "is_uva_available", lambda: True)
    monkeypatch.setattr(patch_uva, "_real_uva_min_bytes", lambda: 1 << 30)

    mapped = []
    monkeypatch.setattr(patch_uva, "_map_real_uva", lambda cpu: mapped.append(cpu))

    buf = patch_uva.UvaBufferWrapper(256, torch.int32)  # 1 KiB, below the floor

    assert buf._use_real_uva is False
    assert mapped == []


def test_large_buffer_is_mapped(monkeypatch, no_device_fallback):
    """The dense all-token-id table is the class the floor is meant to admit."""
    monkeypatch.setattr(patch_uva, "is_uva_available", lambda: True)
    monkeypatch.setattr(patch_uva, "_real_uva_min_bytes", lambda: 1 << 10)

    def fake_map(cpu):
        return torch.zeros_like(cpu)

    monkeypatch.setattr(patch_uva, "_map_real_uva", fake_map)

    buf = patch_uva.UvaBufferWrapper(1024, torch.int32)  # 4 KiB, above the floor

    assert buf._use_real_uva is True


def test_zero_floor_maps_every_buffer(monkeypatch, no_device_fallback):
    monkeypatch.setattr(patch_uva, "is_uva_available", lambda: True)
    monkeypatch.setattr(patch_uva, "_real_uva_min_bytes", lambda: 0)
    monkeypatch.setattr(patch_uva, "_map_real_uva", lambda cpu: torch.zeros_like(cpu))

    buf = patch_uva.UvaBufferWrapper(8, torch.int32)

    assert buf._use_real_uva is True


def test_min_bytes_rejects_invalid_values(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_UVA_MIN_BYTES", "not-a-number")
    assert patch_uva._real_uva_min_bytes() == patch_uva._DEFAULT_UVA_MIN_BYTES


def test_min_bytes_accepts_zero_and_positive(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_UVA_MIN_BYTES", "0")
    assert patch_uva._real_uva_min_bytes() == 0
    monkeypatch.setenv("VLLM_ASCEND_UVA_MIN_BYTES", "8388608")
    assert patch_uva._real_uva_min_bytes() == 8 << 20
