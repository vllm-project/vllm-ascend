# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import torch

from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.draft_early_exit import should_continue_drafting


def test_draft_predicate_replay():
    """Replay one ACL graph with changing step and budget on the same buffers."""
    confidences = torch.tensor([[1.0, 0.5, 0.25], [0.5, 0.0, 0.0]], device="npu")
    slots = torch.tensor([7, 2], dtype=torch.int32, device="npu")
    step = torch.ones((), dtype=torch.int32, device="npu")
    params = torch.tensor([0.5, 2.0], device="npu")
    for _ in range(3):
        should_continue_drafting(confidences, slots, step, params)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        keep = should_continue_drafting(confidences, slots, step, params)

    for position, budget, expected in [(1, 2, True), (1, 1, False), (2, 4, False), (1, 2, True)]:
        step.fill_(position)
        params[1].fill_(budget)
        graph.replay()
        assert keep.item() is expected
