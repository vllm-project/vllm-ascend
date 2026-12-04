# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ops.triton.pad_rows import pad_rows


@pytest.mark.skipif(not HAS_TRITON, reason="Requires Triton")
@pytest.mark.parametrize(
    ("num_tokens", "hidden_size", "tp_size"),
    [pytest.param(40, 7168, 16, id="kimi-shared-expert"), pytest.param(5, 768, 8, id="partial-block")],
)
@torch.inference_mode()
def test_shared_expert_padding_matches_reference_in_eager_and_aclgraph(num_tokens, hidden_size, tp_size):
    num_pad_rows = -num_tokens % tp_size
    hidden_states = torch.randn(num_tokens, hidden_size, device="npu", dtype=torch.bfloat16)
    padding = (0, 0, 0, num_pad_rows)
    expected = F.pad(hidden_states, padding)

    with patch("vllm_ascend.ops.triton.pad_rows.F.pad", side_effect=AssertionError("Unexpected padding fallback")):
        eager_output = pad_rows(hidden_states, num_pad_rows)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            captured_output = pad_rows(hidden_states, num_pad_rows)

    torch.testing.assert_close(eager_output, expected, rtol=0, atol=0)
    for _ in range(2):
        hidden_states.normal_()
        expected = F.pad(hidden_states, padding)
        graph.replay()
        torch.testing.assert_close(captured_output, expected, rtol=0, atol=0)
