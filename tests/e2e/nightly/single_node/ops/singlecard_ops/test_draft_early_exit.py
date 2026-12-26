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
def test_if_node_replayed_long_short_long():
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
    current_draft_step = torch.zeros((), dtype=torch.int64, device="npu")
    counter = torch.zeros((), dtype=torch.int32, device="npu")
    last_step = torch.zeros((), dtype=torch.int32, device="npu")

    def draft_step():
        counter.add_(1)
        last_step.copy_(current_draft_step)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        early_exit.capture_step(
            draft_step,
            current_draft_step=current_draft_step,
            confidences=confidences,
            idx_mapping=idx_mapping,
            num_reqs=num_reqs,
            num_speculative_steps=num_steps,
        )
    torch.npu.synchronize()

    # threshold=0, budget=1 drafts every step; threshold=0.05, budget=2 stops
    # after one step.  The host replays a fixed K-1 times; the device predicate
    # skips the body after the stopping point.
    for threshold, budget, expected_bodies in [(0.0, 1.0, 3), (0.05, 2.0, 1), (0.0, 1.0, 3)]:
        early_exit.stop_params.copy_(torch.tensor([threshold, budget], dtype=torch.float32))
        confidences.copy_(conf_base)
        draft_tokens.fill_(-1)
        counter.zero_()
        last_step.zero_()
        early_exit.begin_loop(
            current_draft_step,
            confidences=confidences,
            idx_mapping=idx_mapping,
            num_reqs=num_reqs,
            num_speculative_steps=num_steps,
        )
        for _ in range(num_steps - 1):
            graph.replay()
        early_exit.finish_loop(
            current_draft_step,
            confidences=confidences,
            draft_tokens=draft_tokens,
            num_reqs=num_reqs,
        )
        torch.npu.synchronize()

        num_drafted = expected_bodies + 1
        assert counter.item() == expected_bodies
        assert last_step.item() == expected_bodies
        assert early_exit.num_drafted.item() == num_drafted
        assert torch.equal(confidences[:, num_drafted:], torch.zeros_like(confidences[:, num_drafted:]))
        assert torch.equal(draft_tokens[:, num_drafted:], torch.zeros_like(draft_tokens[:, num_drafted:]))
        assert torch.equal(confidences[:, :num_drafted], conf_base[:, :num_drafted])


@pytest.mark.skipif(AscendDraftEarlyExit is None, reason="requires upstream draft early exit")
def test_if_node_replays_update_fia_params():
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

    output = torch.zeros(num_reqs, num_heads, 1, head_dim, dtype=torch.float16, device="npu")
    lse = torch.empty(1, dtype=torch.float16, device="npu")
    remaining = torch.zeros((), dtype=torch.int32, device="npu")
    keep = torch.tensor(True, device="npu")
    executed = torch.zeros((), dtype=torch.int32, device="npu")

    class LayerProvider:
        layer_name = "draft_layer"

    class PerStepSource:
        def __init__(self, seq_len: int):
            self.params = [{"actual_seq_kvlen": [seq_len, seq_len]}]

        def get(self, _provider):
            return self.params

    provider = LayerProvider()
    graph = UpdatableGraph()
    with torch.npu.graph(graph):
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
                "out": [output, lse],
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
        output.zero_()
        executed.zero_()
        remaining.fill_(expected_steps)
        keep.copy_(remaining > 0)
        torch.npu.synchronize()
        for step_seq in step_seqs:
            resolved = graph.resolve_tasks(PerStepSource(step_seq))
            update_stream.wait_stream(torch.npu.current_stream())
            graph.update(update_stream, resolved)
            graph.replay()
        torch.npu.synchronize()

        assert executed.item() == expected_steps
        # The last executed replay uses the last of the round's step params.
        assert torch.allclose(
            output.float(),
            eager(step_seqs[expected_steps - 1]).float(),
            atol=2e-2,
            rtol=2e-2,
        )
