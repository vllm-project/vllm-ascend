# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Ensure 310P MRV2 follows the shared sampling capability dispatch."""

import importlib
import importlib.util
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile


@pytest.mark.parametrize(
    "device_type", [AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5, AscendDeviceType._310P, None]
)
def test_top_k_top_p_capability_dispatch(device_type, monkeypatch):
    # Load an isolated module to exercise import-time selection without changing
    # the implementation already imported by other samplers in this process.
    shared = importlib.import_module("vllm_ascend.worker.v2.sample.apply_top_k_top_p")
    spec = importlib.util.spec_from_file_location("_top_k_top_p_dispatch_test", shared.__file__)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    profile = (
        get_hardware_profile(device_type) if device_type is not None else SimpleNamespace(supports=lambda _: False)
    )
    with patch("vllm_ascend.device.hardware_profile.get_current_hardware_profile", return_value=profile):
        spec.loader.exec_module(module)

    # The public entry wraps the two backends to honor the upstream ``mask_value``
    # contract, so it is never identical to either backend object. Verify the
    # routing instead: swap both backends for recording doubles and observe
    # which one a plain, default-mask_value call reaches, matching how
    # production samplers invoke the entry positionally.
    fake_npu = Mock()
    fake_pytorch = Mock()
    monkeypatch.setattr(module, "_apply_top_k_top_p_npu", fake_npu)
    monkeypatch.setattr(module, "_apply_top_k_top_p_pytorch", fake_pytorch)

    module.apply_top_k_top_p(torch.zeros(2, 8), torch.tensor([4, 4]), None)

    if device_type is None:
        fake_pytorch.assert_called_once()
        fake_npu.assert_not_called()
    else:
        fake_npu.assert_called_once()
        fake_pytorch.assert_not_called()


def test_310p_reexports_shared_top_k_top_p():
    shared = importlib.import_module("vllm_ascend.worker.v2.sample.apply_top_k_top_p")
    compatibility = importlib.import_module("vllm_ascend._310p.worker.v2.sample")
    assert compatibility.apply_top_k_top_p is shared.apply_top_k_top_p
