# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Single-card NPU precision tests for Ascend EPLB ``copy_rows``."""

from unittest.mock import patch

import pytest
import torch
import torch_npu

from vllm_ascend.device.hardware_profile import WeightFormat, get_current_hardware_profile
from vllm_ascend.distributed.eplb import copy_rows
from vllm_ascend.distributed.eplb.copy_rows import npu_copy_rows
from vllm_ascend.distributed.eplb.eplb_communicator import _group_receive_buffers
from vllm_ascend.ops.fused_moe.routed_experts import EplbExpertTensorList
from vllm_ascend.quantization.nz import fp4_packed_nz
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ


@pytest.fixture
def internal_format_enabled():
    previous = getattr(torch.npu.config, "allow_internal_format", False)
    torch.npu.config.allow_internal_format = True
    yield
    torch.npu.config.allow_internal_format = previous


def _nz(values):
    return torch_npu.npu_format_cast(values.npu(), ACL_FORMAT_FRACTAL_NZ)


def _nd(tensor):
    return torch_npu.npu_format_cast(tensor, ACL_FORMAT_FRACTAL_ND).cpu()


@pytest.mark.parametrize("backend", ["triton", "sdma"])
@pytest.mark.parametrize("nz", [False, True])
def test_stacked_weights_and_duplicate_reads(internal_format_enabled, backend, nz):
    values = torch.randn(16, 256, 128, dtype=torch.bfloat16)
    expected = torch.zeros_like(values)
    src = _nz(values) if nz else values.npu()
    dst = _nz(expected) if nz else expected.npu()
    weights = [dst.view(16, -1)]
    buffer = [src.view(16, -1)]

    npu_copy_rows(weights, [0], weights, [0])
    npu_copy_rows(weights, [0, 2, 3], buffer, [0, 2, 0], backend=backend)
    expected[[0, 2, 3]] = values[[0, 2, 0]]
    assert torch.equal(_nd(dst) if nz else dst.cpu(), expected)


@pytest.mark.parametrize("backend", ["triton", "sdma"])
def test_per_expert_nz(internal_format_enabled, backend):
    values = torch.randint(256, (4, 256, 128), dtype=torch.uint8)
    expected = torch.zeros_like(values)
    src = EplbExpertTensorList(_nz(row) for row in values)
    dst = EplbExpertTensorList(_nz(row) for row in expected)
    assert torch_npu.get_npu_format(dst[0]) == ACL_FORMAT_FRACTAL_NZ

    with patch.object(copy_rows, "_serial_copy", wraps=copy_rows._serial_copy) as serial:
        npu_copy_rows([dst], [0, 2], [src], [0, 2], backend=backend)
        serial.assert_not_called()

    expected[[0, 2]] = values[[0, 2]]
    for tensor, row in zip(dst, expected):
        assert torch.equal(_nd(tensor), row)


@pytest.mark.skipif(
    not copy_rows.can_launch_triton_copy_rows()
    or not get_current_hardware_profile().supports_weight_format(WeightFormat.MXFP4),
    reason="Requires Triton and MXFP4",
)
def test_registered_fp4_and_scales_share_one_launch(internal_format_enabled):
    spec = fp4_packed_nz()
    weights = EplbExpertTensorList(
        (spec.cast(torch.randint(256, (1024, 256), dtype=torch.uint8).npu()) for _ in range(3)), spec
    )
    scales = EplbExpertTensorList(torch.randint(256, (128, 64), dtype=torch.uint8).npu() for _ in range(3))
    src = [weights, scales]
    dst = [torch.empty_like(view) for view in src]
    (buffer,), _ = _group_receive_buffers(src, [dst])
    assert isinstance(buffer, copy_rows.RegisteredExpertBuffer)
    with patch.object(copy_rows, "launch_packed_copy_rows", wraps=copy_rows.launch_packed_copy_rows) as launch:
        npu_copy_rows(dst, [0, 2, 1], buffer, [0, 2, 0])
        launch.assert_called_once()
    for target, source in zip(dst, src):
        for got, row in zip(target, [0, 0, 2]):
            assert torch.equal(_nd(got), _nd(source[row]))
