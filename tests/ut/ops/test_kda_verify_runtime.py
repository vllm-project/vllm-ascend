# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packaged native kernel bindings; no runtime toolchain dependency."""

from contextlib import contextmanager
from types import SimpleNamespace

import torch

from vllm_ascend.ops.ascendc import kda_verify_runtime as runtime


def test_prepare_initializes_selected_context_before_capture(monkeypatch):
    entered = []

    @contextmanager
    def device_context(device):
        entered.append(device)
        yield

    monkeypatch.setattr(torch.npu, "device", device_context)
    monkeypatch.setattr(torch.ops._C_ascend, "kda_recoverssm_verify_prepare", lambda: 36, raising=False)
    monkeypatch.setattr(torch.ops._C_ascend, "kda_recoverssm_verify", lambda *_args: None, raising=False)
    device = torch.device("cpu")
    assert runtime.get_cube_core_count(device) == 36
    assert entered == [device]
    assert runtime.native_available()


def test_missing_native_extension_selects_fallback(monkeypatch):
    monkeypatch.setattr(torch.ops, "_C_ascend", SimpleNamespace())
    assert not runtime.native_available()


def test_launch_uses_registered_op_and_unchanged_tensor_arguments(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.ops._C_ascend, "kda_recoverssm_verify", lambda *args: calls.append(args), raising=False)
    tensors = tuple(object() for _ in range(17))
    executable = runtime.NativeVerifyExecutable(4, True, False)
    executable(*tensors, -5.0, 0)
    assert calls == [tensors + (4, True, False, -5.0, 0)]
