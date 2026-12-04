# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.ops.triton.decoder_replay import build_replay_swa_slots


@pytest.mark.parametrize("num_tokens", [0, 1, 128, 257, 1025])
def test_replay_swa_slots(num_tokens):
    # Physical group order differs from the replay builder order.
    specs = torch.tensor([[2, 128], [0, 64]], dtype=torch.int32, device="npu")
    source = torch.arange(3 * num_tokens * 2, dtype=torch.int64).reshape(3, 2 * num_tokens)
    source[2] += 2**32
    source[:, ::8] = -1
    source[0, 2::8] = -5
    slots = source.to("npu")[:, ::2]
    if num_tokens:
        build_replay_swa_slots(slots[:, :1], specs, warmup=True)
    coords, flat = build_replay_swa_slots(slots, specs)
    wanted = source[[2, 0], ::2]
    valid = wanted >= 0
    sizes = torch.tensor([[128], [64]])
    expected_coords = torch.stack((wanted // sizes, wanted % sizes), dim=-1)
    expected_coords = torch.where(valid.unsqueeze(-1), expected_coords, -1).int()
    torch.testing.assert_close(coords.cpu(), expected_coords, rtol=0, atol=0)
    torch.testing.assert_close(flat.cpu(), torch.where(valid, wanted, -1), rtol=0, atol=0)
