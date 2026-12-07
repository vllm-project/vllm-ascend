# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch one four-device job in the repository's four-card CI partition."""

import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType


def test_pcp_c2_overlap_hccl_and_aclgraph_replay():
    if get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5):
        pytest.skip("Requires Ascend A2/A3/A5")
    if torch.npu.device_count() < 4:
        pytest.skip("Requires four visible NPUs")
    worker = Path(__file__).with_name("_dsa_v41_pcp_c2_overlap_worker.py")
    command = [
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
        "--nproc-per-node=4", str(worker),
    ]
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        start_new_session=os.name == "posix",
    ) as process:
        try:
            output, _ = process.communicate(timeout=900)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
            output, _ = process.communicate()
            pytest.fail(f"Four-rank C2 overlap test timed out:\n{output}")
        assert process.returncode == 0, output
    assert "PASS width=128:" in output, output
    assert "PASS width=512:" in output, output
