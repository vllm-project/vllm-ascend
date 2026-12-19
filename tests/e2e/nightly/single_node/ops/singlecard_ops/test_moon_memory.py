# SPDX-License-Identifier: Apache-2.0

import importlib

import pytest
import torch

from vllm_ascend.device.hardware_profile import get_current_hardware_profile
from vllm_ascend.utils import bootstrap_custom_op_env


@pytest.mark.parametrize(("name", "k_value"), [("_moon_device", 20), ("_moon_wide", 128)])
@torch.inference_mode()
def test_moon_releases_queued_outputs(name, k_value):
    if not get_current_hardware_profile().supports_moon_sampling(torch.npu.get_device_name()):
        pytest.skip("Moon targets Ascend 910B3 or 910_9382")
    bootstrap_custom_op_env()
    importlib.import_module("vllm_ascend.vllm_ascend_C")
    op = getattr(torch.ops._C_ascend, name)
    logits = torch.randn(8, 248320, device="npu", dtype=torch.float32)
    logits[0].zero_()
    k = torch.full((8,), k_value, dtype=torch.int32, device="npu")
    p = torch.full((8,), 0.95, dtype=torch.float32, device="npu")

    def burst():
        for _ in range(8):
            op(logits, k, None)
            op(logits, k, p)
        torch.npu.synchronize()
        return torch.npu.memory_allocated()

    baseline = burst()
    for _ in range(4):
        assert burst() - baseline < logits.numel() * logits.element_size()
