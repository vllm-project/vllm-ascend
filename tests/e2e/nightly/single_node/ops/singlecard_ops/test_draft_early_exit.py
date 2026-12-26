# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import pytest
import torch

try:
    from vllm_ascend.utils import supports_aclgraph_if_node
    from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.draft_early_exit import (
        AscendDraftEarlyExit,
    )
except ImportError:
    AscendDraftEarlyExit = None
    supports_aclgraph_if_node = None


@pytest.mark.skipif(AscendDraftEarlyExit is None, reason="requires upstream draft early exit")
def test_if_node_chain_long_short_long():
    if not torch.npu.is_available() or not supports_aclgraph_if_node():
        pytest.skip("requires torch_npu ACL Graph if-node support")

    num_reqs, num_steps = 4, 4
    conf_base = torch.tensor(
        [
            [0.9, 0.8, 0.7, 0.6],
            [0.5, 0.4, 0.3, 0.2],
            [0.7, 0.6, 0.5, 0.4],
            [0.3, 0.2, 0.1, 0.05],
        ],
        dtype=torch.float32,
        device="npu",
    )
    idx_mapping = torch.arange(num_reqs, dtype=torch.int32, device="npu")
    early_exit = AscendDraftEarlyExit(num_reqs, num_steps, torch.device("npu"))
    confidences = torch.empty_like(conf_base)
    draft_tokens = torch.full((num_reqs, num_steps), -1, dtype=torch.int64, device="npu")
    counter = torch.zeros((), dtype=torch.int32, device="npu")
    last_step = torch.zeros((), dtype=torch.int32, device="npu")

    def draft_step(step):
        counter.add_(1)
        last_step.fill_(step)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        early_exit.capture_loop(
            draft_step,
            confidences=confidences,
            draft_tokens=draft_tokens,
            idx_mapping=idx_mapping,
            num_reqs=num_reqs,
            num_speculative_steps=num_steps,
        )
    torch.npu.synchronize()

    # threshold=0, budget=1 drafts every step; threshold=0.05, budget=2 stops
    # after one step. Long -> Short -> Long must reset the IF-chain state.
    for threshold, budget, expected_bodies in [(0.0, 1.0, 3), (0.05, 2.0, 1), (0.0, 1.0, 3)]:
        early_exit.stop_params.copy_(torch.tensor([threshold, budget], dtype=torch.float32))
        confidences.copy_(conf_base)
        draft_tokens.fill_(-1)
        counter.zero_()
        last_step.zero_()
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()

        num_drafted = expected_bodies + 1
        assert counter.item() == expected_bodies
        assert last_step.item() == expected_bodies
        assert early_exit.num_drafted.item() == num_drafted
        assert torch.equal(confidences[:, num_drafted:], torch.zeros_like(confidences[:, num_drafted:]))
        assert torch.equal(draft_tokens[:, num_drafted:], torch.zeros_like(draft_tokens[:, num_drafted:]))
        assert torch.equal(confidences[:, :num_drafted], conf_base[:, :num_drafted])
