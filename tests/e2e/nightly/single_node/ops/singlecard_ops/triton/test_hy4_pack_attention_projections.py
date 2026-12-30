# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 rotary packing across Decode batch sizes."""

import pytest
import torch

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.triton_test_utils import assert_same_kernel
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.hy_v4_flash import pack_attention_projections

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


def test_decode_rotary_noncontiguous_rows():
    generator = torch.Generator().manual_seed(418)
    with assert_same_kernel(pack_attention_projections._pack_decode_rotary_inputs, 3):
        for rows in (12, 24, 48):
            query = torch.randn(rows, 32, 256, generator=generator).bfloat16().npu()[..., -64:]
            key = torch.randn(rows, 576, generator=generator).bfloat16().npu()[..., -64:]
            packed = pack_attention_projections.pack_decode_rotary_inputs(query, key)
            assert packed is not None
            torch.testing.assert_close(packed, (query.reshape(rows, -1), key), atol=0, rtol=0)
