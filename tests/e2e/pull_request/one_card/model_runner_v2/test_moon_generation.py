# SPDX-License-Identifier: Apache-2.0

import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests.e2e.conftest import wait_until_npu_memory_free
from vllm_ascend.device.hardware_profile import get_current_hardware_profile
from vllm_ascend.utils import AscendDeviceType, bootstrap_custom_op_env, get_ascend_device_type


@wait_until_npu_memory_free()
def test_moon_worker_dispatch(tmp_path):
    """Run the generation observer in a fresh V2 engine with the installed ops."""
    if not (
        get_current_hardware_profile().supports_moon_sampling(torch.npu.get_device_name())
        or get_ascend_device_type() == AscendDeviceType.A5
    ):
        pytest.skip("Moon sampling is unavailable on this hardware profile")
    if get_ascend_device_type() == AscendDeviceType.A5:
        bootstrap_custom_op_env()
        importlib.import_module("vllm_ascend.vllm_ascend_C")
        if not all(hasattr(torch.ops._C_ascend, name) for name in ("_moon_device", "_moon_wide")):
            pytest.skip("Moon kernels are not installed; use the experimental A5 benchmark build")
    script = Path(__file__).resolve().parents[5] / "benchmarks" / "benchmark_moon_generation.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--check-only",
            "--model",
            "Qwen/Qwen3.5-0.8B",
            "--output",
            str(tmp_path / "dispatch.jsonl"),
        ],
        env={**os.environ, "VLLM_USE_V2_MODEL_RUNNER": "1"},
        check=True,
        timeout=900,
    )
