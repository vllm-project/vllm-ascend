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


@pytest.mark.skipif(AscendDraftEarlyExit is None, reason="requires upstream draft early exit")
def test_if_node_chain_ignores_padded_rows():
    """A max-shape capture pads the batch with idx_mapping == -1 rows.

    The drafter's confidence buffer is not written for those rows; an earlier
    propose can leave NaN there. They must not contribute to the stop decision
    or let NaN force every branch to run.
    """
    if not torch.npu.is_available() or not supports_aclgraph_if_node():
        pytest.skip("requires torch_npu ACL Graph if-node support")

    num_reqs, num_steps = 4, 4
    idx_mapping = torch.tensor([0, 1, -1, -1], dtype=torch.int32, device="npu")
    confidences = torch.tensor(
        [
            [0.05, 0.05, 0.05, 0.05],
            [0.05, 0.05, 0.05, 0.05],
            [float("nan")] * num_steps,
            [float("nan")] * num_steps,
        ],
        dtype=torch.float32,
        device="npu",
    )
    draft_tokens = torch.full((num_reqs, num_steps), -1, dtype=torch.int64, device="npu")
    counter = torch.zeros((), dtype=torch.int32, device="npu")
    early_exit = AscendDraftEarlyExit(num_reqs, num_steps, torch.device("npu"))

    def draft_step(step):
        counter.add_(1)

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

    # Two real rows at 0.05 give a predicted gain far below 0.5. If the NaN
    # padding rows participated, gain would be NaN and the kernel would keep
    # drafting ("NaN keeps drafting" is deliberate for a real row).
    early_exit.stop_params.copy_(torch.tensor([0.5, 8.0], dtype=torch.float32))
    draft_tokens.fill_(-1)
    counter.zero_()
    torch.npu.synchronize()
    graph.replay()
    torch.npu.synchronize()

    assert counter.item() == 0
    assert early_exit.num_drafted.item() == 1


@pytest.mark.skipif(AscendDraftEarlyExit is None, reason="requires upstream draft early exit")
def test_if_node_chain_updates_fia_params_for_resumed_branches():
    """Replay 3/1/3/1/3 steps with per-step FIA parameters via graph update."""
    if not torch.npu.is_available() or not supports_aclgraph_if_node():
        pytest.skip("requires torch_npu ACL Graph if-node support")

    import torch_npu

    from vllm_ascend.compilation.updatable_graph import UpdatableGraph, register_task

    num_heads, num_kv_heads, head_dim = 4, 2, 64
    block_size, num_blocks = 128, 2
    num_reqs = 2
    q = torch.randn(num_reqs, num_heads, 1, head_dim, dtype=torch.float16, device="npu")
    k_cache = torch.randn(num_blocks, block_size, num_kv_heads * head_dim, dtype=torch.float16, device="npu")
    v_cache = torch.randn_like(k_cache)
    block_table = torch.tensor([[0], [1]], dtype=torch.int32, device="npu")
    actual_seq_kvlen_cpu = torch.tensor([7, 7], dtype=torch.int32)
    scale = head_dim**-0.5

    def eager(seq_len: int) -> torch.Tensor:
        out, _ = torch_npu.npu_fused_infer_attention_score_v2(
            q,
            k_cache,
            v_cache,
            block_table=block_table,
            actual_seq_kvlen=[seq_len, seq_len],
            num_query_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            input_layout="BNSD",
            softmax_scale=scale,
            block_size=block_size,
            sparse_mode=0,
        )
        return out

    outputs = [torch.zeros(num_reqs, num_heads, 1, head_dim, dtype=torch.float16, device="npu") for _ in range(3)]
    lse = [torch.empty(1, dtype=torch.float16, device="npu") for _ in range(3)]
    remaining = torch.zeros((), dtype=torch.int32, device="npu")
    keep = torch.tensor(True, device="npu")
    executed = torch.zeros((), dtype=torch.int32, device="npu")

    class LayerProvider:
        layer_name = "draft_layer"

    class PerStepSource:
        def __init__(self, step_seqs):
            self.params = [{"actual_seq_kvlen": [seq, seq]} for seq in step_seqs]

        def get(self, _provider):
            return self.params

    provider = LayerProvider()
    graph = UpdatableGraph()
    with torch.npu.graph(graph):
        for index in range(3):
            graph.begin_capture_to_if_node(keep)
            executed.add_(1)
            register_task(
                torch_npu.npu_fused_infer_attention_score_v2.out,
                {
                    "query": q,
                    "key": k_cache,
                    "value": v_cache,
                    "block_table": block_table,
                    "actual_seq_kvlen": actual_seq_kvlen_cpu,
                    "num_query_heads": num_heads,
                    "num_key_value_heads": num_kv_heads,
                    "input_layout": "BNSD",
                    "softmax_scale": scale,
                    "block_size": block_size,
                    "sparse_mode": 0,
                    "out": [outputs[index], lse[index]],
                },
                provider,
            )
            remaining.sub_(1)
            keep.copy_(remaining > 0)
            graph.end_capture_to_conditional_node()
    torch.npu.synchronize()

    update_stream = torch.npu.Stream()
    rounds = [
        ([5, 6, 7], 3),
        ([4, 6, 7], 1),
        ([2, 3, 4], 3),
        ([6, 5, 7], 1),
        ([7, 8, 6], 3),
    ]
    for step_seqs, expected_steps in rounds:
        for output in outputs:
            output.zero_()
        executed.zero_()
        remaining.fill_(expected_steps)
        keep.copy_(remaining > 0)
        torch.npu.synchronize()
        resolved = graph.resolve_tasks(PerStepSource(step_seqs))
        update_stream.wait_stream(torch.npu.current_stream())
        graph.update(update_stream, resolved)
        graph.replay()
        torch.npu.synchronize()

        assert executed.item() == expected_steps
        for index in range(3):
            if index < expected_steps:
                assert torch.allclose(outputs[index].float(), eager(step_seqs[index]).float(), atol=2e-2, rtol=2e-2)
            else:
                assert torch.count_nonzero(outputs[index]).item() == 0
