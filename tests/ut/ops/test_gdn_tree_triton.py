# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.ops import gdn_tree_triton


@pytest.mark.parametrize(
    "invalid_input, error",
    [
        pytest.param("g", "gate must be FP32", id="bf16-gate"),
        pytest.param("state", "state must be dense", id="transposed-state"),
    ],
)
def test_tree_kernel_validates_each_launch(monkeypatch, invalid_input, error):
    kernel = MagicMock()
    monkeypatch.setattr(gdn_tree_triton, "recurrent_gated_delta_rule_tree_kernel", kernel)
    launch = kernel.__getitem__.return_value

    qkv = torch.zeros((1, 1, 4), dtype=torch.bfloat16)
    state = torch.zeros((2, 1, 4, 4), dtype=torch.float32)
    gate = torch.zeros((1, 1), dtype=torch.float32)
    indices = torch.zeros((1, 1), dtype=torch.int32)
    kwargs = dict(
        query=qkv,
        key=qkv,
        value=qkv,
        state=state,
        beta=torch.zeros((1, 1), dtype=torch.bfloat16),
        g=gate,
        scale=0.5,
        actual_seq_lengths=torch.tensor([0, 1], dtype=torch.int32),
        ssm_state_indices=indices,
        init_state_columns=indices,
    )

    run = gdn_tree_triton.npu_recurrent_gated_delta_rule_tree_triton
    run(**kwargs)
    run(**kwargs)
    assert launch.call_count == 2
    assert launch.call_args.kwargs["B"] == 1

    # Even on a warm specialization, validate gate dtype and page layout before launching.
    kwargs[invalid_input] = gate.to(torch.bfloat16) if invalid_input == "g" else state.transpose(-2, -1)
    with pytest.raises(AssertionError, match=error):
        run(**kwargs)

    assert launch.call_count == 2
