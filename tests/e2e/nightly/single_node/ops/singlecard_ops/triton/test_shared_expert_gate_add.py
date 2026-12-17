# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.dcp_test_utils import assert_dcp_close
from vllm_ascend.ops.triton.qwen4_exp.moe_gate_add import shared_expert_gate_add
from vllm_ascend.ops.triton.shared_expert_gate_add import shared_expert_gate_add_shard


def _assert_accuracy(actual, expected):
    """Apply the dtype-specific contribution quality bar to finite outputs."""
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert_dcp_close(actual, expected)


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
    _assert_accuracy(actual, expected)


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
    backing = torch.randn(local_rows * tp_size, width + 32, device="npu", dtype=dtype)
    backing[rows:].fill_(42)
    routed = backing[:rows, :width]
    gate = torch.randn(local_rows * tp_size, 3, device="npu", dtype=dtype)[:, 1:2]
    shards = []
    for rank in range(tp_size):
        offset = rank * local_rows
        shards.append(
            shared_expert_gate_add(
                shared[offset : offset + local_rows],
                gate[offset : offset + local_rows],
                routed,
                offset,
            )
        )
    gathered = torch.cat(shards)
    if gathered.shape[0] > rows:
        _assert_accuracy(gathered[rows:], torch.sigmoid(gate[rows:]) * shared[rows:])
    actual = gathered[:rows]
    expected = torch.sigmoid(gate[:rows]) * shared[:rows] + routed
    _assert_accuracy(actual, expected)


@pytest.mark.parametrize("rows,width,offset", [(1, 129, None), (3, 2560, 1), (32, 2560, 0)])
@torch.inference_mode()
def test_bf16_rounding_and_changed_inputs_on_graph_replay(rows, width, offset):
    torch.manual_seed(1021)
    shared = torch.randn(rows, width + 16, device="npu", dtype=torch.bfloat16)[:, :width]
    routed = torch.randn(rows + (offset or 0), width + 32, device="npu", dtype=torch.bfloat16)[:, :width]
    gate = torch.ones(rows, 3, device="npu", dtype=torch.bfloat16)[:, 1:2]
    # This value fails if the rounded sigmoid or product is promoted away.
    shared[:, 0] = 0.5546875
    routed[offset or 0 :, 0] = -0.234375
    expected = torch.sigmoid(gate) * shared + routed[offset or 0 :]
    actual = shared_expert_gate_add(shared, gate, routed, offset)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = shared_expert_gate_add(shared, gate, routed, offset)
    gate.copy_(torch.randn_like(gate))
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(actual, torch.sigmoid(gate) * shared + routed[offset or 0 :], rtol=0, atol=0)


@torch.inference_mode()
def test_sigmoid_all_finite_bf16_values():
    gate = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    gate = gate[torch.isfinite(gate)].reshape(-1, 1).npu()
    shared = torch.ones_like(gate)
    routed = torch.zeros_like(gate)
    actual = shared_expert_gate_add(shared, gate, routed)
    torch.testing.assert_close(actual, torch.sigmoid(gate), rtol=0, atol=0)


@pytest.mark.parametrize("rows,local_mode", [(1, "SEQUENCE_PARALLEL_SEDP"), (26, "TENSOR_PARALLEL")])
@torch.inference_mode()
def test_model_local_gate_preserves_bf16_rounding(rows, local_mode):
    from vllm_ascend.ops.fused_moe.shared_experts import AscendSharedExperts, SharedExpertParallelMode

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


@torch.inference_mode()
def test_variable_rows_reuse_compiled_kernel(monkeypatch):
    from unittest.mock import Mock

    from vllm.triton_utils import triton

    from vllm_ascend.ops.triton.qwen4_exp import moe_gate_add

    original = moe_gate_add._shared_expert_gate_add_kernel
    kernel = triton.jit(original.fn, do_not_specialize=original.do_not_specialize)
    compile_spy = Mock(wraps=kernel._do_compile)
    monkeypatch.setattr(kernel, "_do_compile", compile_spy)
    monkeypatch.setattr(moe_gate_add, "_shared_expert_gate_add_kernel", kernel)
    shared = torch.randn(2048, 2560, device="npu", dtype=torch.bfloat16)
    routed = torch.randn(2051, 2560, device="npu", dtype=torch.bfloat16)
    gate = torch.randn(2048, 1, device="npu", dtype=torch.bfloat16)
    for rows, offset in ((32, 0), (32, 1), (32, 3), (33, 0), (127, 1), (512, 3), (513, 0), (1024, 1), (2048, 3)):
        actual = shared_expert_gate_add(shared[:rows], gate[:rows], routed[: rows + offset], offset)
        expected = torch.sigmoid(gate[:rows]) * shared[:rows] + routed[offset : offset + rows]
        _assert_accuracy(actual, expected)
        assert compile_spy.call_count == 1, (rows, offset)


@torch.inference_mode()
def test_shard_direct_triton_fullgraph_npu():
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(shared_expert_gate_add, backend=backend, fullgraph=True)
    shared = torch.randn(17, 2560, device="npu", dtype=torch.bfloat16)
    gate = torch.randn(17, 1, device="npu", dtype=shared.dtype)
    routed = torch.randn(20, 2560, device="npu", dtype=shared.dtype)
    actual = compiled(shared, gate, routed, 3)
    expected = torch.sigmoid(gate) * shared + routed[3:]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert graphs, "Direct Triton path must compile without a graph break"


@pytest.mark.parametrize("rows,width", [(0, 129), (3, 0), (1, 127), (17, 513)])
@torch.inference_mode()
def test_strided_features_and_vector_gate(rows, width):
    shared = torch.randn(rows, width * 2, device="npu", dtype=torch.bfloat16)[:, ::2]
    routed = torch.randn(rows + 2, width * 3, device="npu", dtype=shared.dtype)[:, ::3]
    gate = torch.randn(rows * 2, device="npu", dtype=shared.dtype)[::2]
    actual = shared_expert_gate_add(shared, gate, routed, 2)
    expected = torch.sigmoid(gate[:, None]) * shared + routed[2:]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not HAS_TRITON, reason="Triton is not available")
@pytest.mark.parametrize("rows", [5, 20, 1024])
def test_shared_expert_gate_add_shard(rows: int) -> None:
    # Qwen4-35B TP4, MTP3, BS20: draft, target verification and prefill shards.
    generator = torch.Generator().manual_seed(321)
    routed, shared, gate = [
        torch.randn(rows, width, dtype=torch.bfloat16, generator=generator).to("npu") for width in (2048, 2048, 1)
    ]
    expected = routed + torch.sigmoid(gate) * shared
    actual = shared_expert_gate_add_shard(routed, shared, gate)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
