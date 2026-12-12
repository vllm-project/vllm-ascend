# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ops.triton.qwen4_exp.moe_gate_add import (
    shared_expert_gate_add,
    shared_expert_gate_add_shard,
)


@pytest.mark.parametrize(
    "rows,width,dtype",
    [
        (0, 2560, torch.bfloat16),
        (3, 0, torch.bfloat16),
        (1, 128, torch.float16),
        (1, 2560, torch.bfloat16),
        (7, 129, torch.float32),
        (8, 2560, torch.bfloat16),
        (9, 2560, torch.bfloat16),
        (32, 2560, torch.float32),
        (1792, 2560, torch.bfloat16),
        (2048, 2560, torch.bfloat16),
    ],
)
@torch.inference_mode()
def test_shared_expert_gate_add(rows, width, dtype):
    # Unequal row strides catch accidental assumptions about packed inputs.
    shared = torch.randn(rows, width + 16, device="npu", dtype=dtype)[:, :width]
    routed = torch.randn(rows, width + 32, device="npu", dtype=dtype)[:, :width]
    gate = torch.randn(rows, 3, device="npu", dtype=dtype)[:, 1:2]
    expected = torch.sigmoid(gate) * shared + routed
    actual = shared_expert_gate_add(shared, gate, routed)
    tolerance = 1e-5 if dtype == torch.float32 else 2e-3 if dtype == torch.float16 else 2e-2
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize(
    "tp_size,rows,width",
    [
        (2, 1, 128),
        (4, 1, 128),
        (2, 7, 2560),
        (4, 127, 2560),
        (2, 128, 2560),
        (4, 128, 10240),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_shared_expert_gate_add_shard_before_gather(tp_size, rows, width, dtype):
    local_rows = (rows + tp_size - 1) // tp_size
    shared = torch.randn(local_rows * tp_size, width + 16, device="npu", dtype=dtype)[:, :width]
    routed = torch.randn(rows, width + 32, device="npu", dtype=dtype)[:, :width]
    gate = torch.randn(local_rows * tp_size, 3, device="npu", dtype=dtype)[:, 1:2]
    shards = []
    for rank in range(tp_size):
        offset = rank * local_rows
        shards.append(
            shared_expert_gate_add_shard(
                shared[offset : offset + local_rows],
                gate[offset : offset + local_rows],
                routed,
                offset,
            )
        )
    actual = torch.cat(shards)[:rows]
    expected = torch.sigmoid(gate[:rows]) * shared[:rows] + routed
    tolerance = 1e-5 if dtype == torch.float32 else 2e-3 if dtype == torch.float16 else 2e-2
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("rows,width", [(1, 129), (2, 2560), (3, 2560), (8, 2560), (16, 2560), (32, 2560)])
@pytest.mark.parametrize("graph_mode", [False, True])
@torch.inference_mode()
def test_shard_bf16_preserves_intermediate_rounding(rows, width, graph_mode):
    torch.manual_seed(1021)
    shared = torch.randn(rows, width + 16, device="npu", dtype=torch.bfloat16)[:, :width]
    routed = torch.randn(rows + 1, width + 32, device="npu", dtype=torch.bfloat16)[:, :width]
    gate = torch.ones(rows, 3, device="npu", dtype=torch.bfloat16)[:, 1:2]
    # This value fails if the rounded sigmoid or product is promoted away.
    shared[:, 0] = 0.5546875
    routed[1:, 0] = -0.234375
    expected = torch.sigmoid(gate) * shared + routed[1:]
    actual = shared_expert_gate_add_shard(shared, gate, routed, 1)
    if graph_mode:
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            actual = shared_expert_gate_add_shard(shared, gate, routed, 1)
        graph.replay()
        torch.npu.synchronize()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("chunk_rows", [512, None])
@torch.inference_mode()
def test_shard_sigmoid_all_finite_bf16_values(chunk_rows):
    gate = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    gate = gate[torch.isfinite(gate)].reshape(-1, 1).npu()
    shared = torch.ones_like(gate)
    routed = torch.zeros_like(gate)
    if chunk_rows is None:
        actual = shared_expert_gate_add_shard(shared, gate, routed, 0)
    else:
        actual = torch.cat(
            [
                shared_expert_gate_add_shard(shared_part, gate_part, routed_part, 0)
                for shared_part, gate_part, routed_part in zip(
                    shared.split(chunk_rows), gate.split(chunk_rows), routed.split(chunk_rows)
                )
            ]
        )
    torch.testing.assert_close(actual, torch.sigmoid(gate), rtol=0, atol=0)


@pytest.mark.parametrize("rows", [1, 7, 16, 26, 32])
@pytest.mark.parametrize("local_mode", ["SEQUENCE_PARALLEL_SEDP", "TENSOR_PARALLEL"])
@torch.inference_mode()
def test_a5_model_local_gate_preserves_bf16_rounding(rows, local_mode):
    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.ops.fused_moe.shared_experts import AscendSharedExperts, SharedExpertParallelMode

    if get_ascend_device_type() is not AscendDeviceType.A5:
        pytest.skip("A5-specific model dispatch regression")
    torch.manual_seed(1021)
    shared = torch.randn(rows, 2560, device="npu", dtype=torch.bfloat16)
    routed = torch.randn_like(shared)
    gate = torch.ones(rows, 1, device="npu", dtype=torch.bfloat16)
    shared[:, 0] = 0.5546875
    routed[:, 0] = -0.234375
    expert = AscendSharedExperts.__new__(AscendSharedExperts)
    expert.layer = SimpleNamespace(expert_gate=lambda hidden: (gate, None))
    expert.parallel_mode = lambda: getattr(SharedExpertParallelMode, local_mode)
    ready = torch.npu.current_stream().record_event()
    actual = expert._apply_output_gate(shared, shared, (routed, ready))
    expected = torch.sigmoid(gate) * shared + routed
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("sharded", [False, True])
@torch.inference_mode()
def test_variable_rows_reuse_compiled_kernel(sharded):
    from vllm_ascend.ops.triton.qwen4_exp.moe_gate_add import _shared_expert_gate_add_kernel

    kernel = _shared_expert_gate_add_kernel
    cache_sizes = []
    for rows in (32, 33, 48, 127, 129, 511, 512):
        shared = torch.randn(rows, 2560, device="npu", dtype=torch.bfloat16)
        routed = torch.randn(rows + int(sharded), 2560, device="npu", dtype=torch.bfloat16)
        gate = torch.randn(rows, 1, device="npu", dtype=torch.bfloat16)
        if sharded:
            actual = shared_expert_gate_add_shard(shared, gate, routed, 1)
            expected = torch.sigmoid(gate) * shared + routed[1:]
        else:
            actual = shared_expert_gate_add(shared, gate, routed)
            expected = torch.sigmoid(gate) * shared + routed
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
        cache_sizes.append(len(kernel.device_caches[torch.npu.current_device()][0]))
    assert len(set(cache_sizes)) == 1, f"Token counts introduced new compiled variants: {cache_sizes}"
    large_cache_sizes = []
    for rows in (513, 1024, 2048):
        shared = torch.randn(rows, 2560, device="npu", dtype=torch.bfloat16)
        routed = torch.randn(rows + int(sharded), 2560, device="npu", dtype=shared.dtype)
        gate = torch.randn(rows, 1, device="npu", dtype=shared.dtype)
        offset = int(sharded)
        actual = (
            shared_expert_gate_add_shard(shared, gate, routed, offset)
            if sharded
            else shared_expert_gate_add(shared, gate, routed)
        )
        expected = torch.sigmoid(gate) * shared + routed[offset:]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        large_cache_sizes.append(len(kernel.device_caches[torch.npu.current_device()][0]))
    assert len(set(large_cache_sizes)) == 1
    assert large_cache_sizes[0] - cache_sizes[-1] <= 1


@torch.inference_mode()
def test_shard_registered_op_fullgraph_npu():
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(shared_expert_gate_add_shard, backend=backend, fullgraph=True)
    shared = torch.randn(17, 2560, device="npu", dtype=torch.bfloat16)
    gate = torch.randn(17, 1, device="npu", dtype=shared.dtype)
    routed = torch.randn(20, 2560, device="npu", dtype=shared.dtype)
    actual = compiled(shared, gate, routed, 3)
    expected = torch.sigmoid(gate) * shared + routed[3:]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert any(
        node.op == "call_function" and node.target == torch.ops.vllm.ascend_shared_expert_gate_add_shard
        for graph in graphs
        for node in graph.graph.nodes
    )
