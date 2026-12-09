# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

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
def test_cached_tree_kernel_validates_current_inputs(monkeypatch, invalid_input, error):
    cache = {}
    compiled = SimpleNamespace(run=Mock(), function=None, packed_metadata=None)
    warmup = Mock(return_value=compiled)
    monkeypatch.setattr(gdn_tree_triton, "_CK_CACHE", cache)
    monkeypatch.setattr(gdn_tree_triton, "recurrent_gated_delta_rule_tree_kernel", SimpleNamespace(warmup=warmup))
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(gdn_tree_triton, "_raw_stream", lambda device: 0)

    qkv = torch.zeros((1, 1, 4), dtype=torch.bfloat16)
    state = torch.zeros((2, 1, 4, 4), dtype=torch.float32)
    gate = torch.zeros((1, 1), dtype=torch.float32)
    indices = torch.zeros(1, dtype=torch.int32)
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
        init_state_indices=indices,
    )

    run = gdn_tree_triton.npu_recurrent_gated_delta_rule_tree_triton
    run(**kwargs)
    run(**kwargs)
    assert len(cache) == 1
    assert compiled.run.call_count == 2

    # Both changes preserve the dispatch key, including the innermost transpose's page stride.
    kwargs[invalid_input] = gate.to(torch.bfloat16) if invalid_input == "g" else state.transpose(-2, -1)
    with pytest.raises(AssertionError, match=error):
        run(**kwargs)

    warmup.assert_called_once()
    assert compiled.run.call_count == 2
