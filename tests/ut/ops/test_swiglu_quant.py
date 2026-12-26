# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.ops.triton.activation.swiglu_quant import swiglu_quant


@pytest.mark.parametrize(("rows", "width"), [(1, 5), (1, 1), (0, 5)])
def test_swiglu_quant_rejects_odd_gate_up_width(rows, width):
    with pytest.raises(ValueError, match="even"):
        swiglu_quant(torch.empty(rows, width, dtype=torch.bfloat16), torch.tensor([rows]), 0)
