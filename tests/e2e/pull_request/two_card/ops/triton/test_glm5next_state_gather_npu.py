# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch_npu  # noqa: F401

from vllm_ascend.models.glm5next.ops.state_ops import gather_initial_states


def test_gather_graph_replay_observes_changed_history_mask_and_poison():
    state = torch.full((4, 1, 4, 4), float("nan"), device="npu")
    state[2] = 5.0
    indices = torch.tensor([-1, 2], device="npu", dtype=torch.int32)
    mask = torch.tensor([False, True], device="npu")
    gather_initial_states(state, indices, mask)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = gather_initial_states(state, indices, mask)
    graph.replay()
    expected = torch.zeros((2, 1, 4, 4))
    expected[1] = 5.0
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
    # Reuse graph/storage while the active history and poisoned pool row change.
    state[0] = float("inf")
    state[3] = 9.0
    indices.copy_(torch.tensor([3, 100], device="npu", dtype=torch.int32))
    mask.copy_(torch.tensor([True, False], device="npu"))
    graph.replay()
    expected[0] = 9.0
    expected[1] = 0.0
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
