# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ops.triton.qwen4_exp.hc import gather_mtp_step0_rows

pytestmark = pytest.mark.skipif(not HAS_TRITON, reason="Triton is not available")


@pytest.mark.parametrize("strided", [False, True])
def test_qwen4_mtp_step0_selected_rows(strided):
    generator = torch.Generator().manual_seed(321)
    inputs = [torch.randn(80, width, dtype=torch.bfloat16, generator=generator).to("npu") for width in (8192, 2048, 4)]
    indices = torch.arange(80, device="npu", dtype=torch.int32)[3::4]
    if not strided:
        indices = indices.contiguous()
    outputs = gather_mtp_step0_rows(*inputs, indices)
    for full, selected in zip(inputs, outputs):
        torch.testing.assert_close(selected, full.index_select(0, indices.long()), rtol=0, atol=0)
