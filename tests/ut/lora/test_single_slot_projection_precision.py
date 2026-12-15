# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm_ascend.lora.utils import _single_slot_projection


def test_active_rows_round_after_adding_delta():
    x = torch.tensor([[1.0, 0.003], [1.0, 0.003]], dtype=torch.bfloat16)
    weight = torch.ones(1, 2, dtype=x.dtype)
    a = torch.tensor([[0.0, 1.0]], dtype=x.dtype)
    b = torch.ones(1, 1, dtype=x.dtype)
    fallback = torch.tensor([[1.0], [3.0]], dtype=x.dtype)
    active = torch.tensor([[True], [False]])
    actual = _single_slot_projection(x, weight, a, b, active, fallback)
    expected = ((x.float() @ weight.float().T) + (x.float() @ a.float().T) @ b.float().T).to(x.dtype)
    assert actual[0].item() == expected[0].item() != fallback[0].item()
    assert actual[1].item() == fallback[1].item()
    torch.testing.assert_close(_single_slot_projection(x, weight, a, b * 0, active, fallback), fallback)
