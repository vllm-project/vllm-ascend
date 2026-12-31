# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from vllm_ascend.ops.triton.qwen4_exp.moe_expert_mask import moe_expert_mask_weights


@pytest.mark.parametrize(
    ("rows", "topk"),
    [(0, 8), (1, 8), (16, 8), (128, 8), (2048, 8), (3, 1)],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@torch.inference_mode()
def test_moe_expert_mask_weights_matches_reference(rows, topk, dtype):
    torch.manual_seed(20261231)
    num_experts = 256
    topk_weights = torch.randn(rows, topk, device="npu", dtype=dtype)
    topk_ids = torch.randint(0, num_experts, (rows, topk), device="npu", dtype=torch.int32)
    expert_map = torch.arange(num_experts, device="npu", dtype=torch.int32)
    expert_map[1::3] = -1

    actual = moe_expert_mask_weights(topk_weights, topk_ids, expert_map)
    expected = topk_weights * (expert_map[topk_ids] != -1)

    assert actual.shape == topk_weights.shape
    assert actual.dtype == topk_weights.dtype
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_moe_expert_mask_weights_handles_invalid_ids_and_special_values():
    expert_map = torch.tensor([0, -1, 2, 3], dtype=torch.int32, device="npu")
    topk_ids = torch.tensor([[-1, 0, 3, 4], [1, 2, 3, 5]], dtype=torch.int32, device="npu")
    topk_weights = torch.tensor(
        [[float("nan"), 1.0, float("inf"), -2.0], [2.0, -3.0, float("-inf"), float("nan")]],
        device="npu",
        dtype=torch.float32,
    )
    valid_ids = topk_ids.clamp(0, expert_map.numel() - 1)
    keep = (topk_ids >= 0) & (topk_ids < expert_map.numel()) & (expert_map[valid_ids] != -1)
    expected = topk_weights * keep

    actual = moe_expert_mask_weights(topk_weights, topk_ids, expert_map)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


@torch.inference_mode()
def test_moe_expert_mask_weights_graph_replay_updates_outputs():
    torch.manual_seed(7)
    num_experts = 128
    expert_map = torch.arange(num_experts, device="npu", dtype=torch.int32)
    expert_map[::4] = -1
    topk_weights = torch.randn(17, 8, device="npu", dtype=torch.bfloat16)
    topk_ids = torch.randint(0, num_experts, (17, 8), device="npu", dtype=torch.int32)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = moe_expert_mask_weights(topk_weights, topk_ids, expert_map)
    torch.npu.synchronize()
    graph.replay()
    torch.npu.synchronize()
    expected = topk_weights * (expert_map[topk_ids] != -1)
    torch.testing.assert_close(captured, expected, rtol=0, atol=0)

    topk_weights.copy_(torch.randn_like(topk_weights))
    topk_ids.copy_(torch.randint(0, num_experts, topk_ids.shape, device="npu", dtype=torch.int32))
    graph.replay()
    torch.npu.synchronize()
    expected = topk_weights * (expert_map[topk_ids] != -1)
    torch.testing.assert_close(captured, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_moe_expert_mask_weights_dynamic_compile_reuses_graph():
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(moe_expert_mask_weights, backend=backend, fullgraph=True, dynamic=True)
    expert_map = torch.arange(64, device="npu", dtype=torch.int32)
    expert_map[::5] = -1
    for rows in (1, 128):
        topk_weights = torch.randn(rows, 8, device="npu", dtype=torch.bfloat16)
        topk_ids = torch.randint(0, expert_map.numel(), topk_weights.shape, device="npu", dtype=torch.int32)
        actual = compiled(topk_weights, topk_ids, expert_map)
        expected = topk_weights * (expert_map[topk_ids] != -1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(graphs) == 1, "Dynamic shapes must reuse one compiled graph"
