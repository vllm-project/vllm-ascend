# SPDX-License-Identifier: Apache-2.0
"""Single-card NPU accuracy and graph-replay tests for fused shared-expert decode gate."""

import pytest
import torch
import torch.nn.functional as F

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.dcp_test_utils import assert_dcp_close
from vllm_ascend.ops.triton.fused_shared_expert_gate import (
    fused_shared_expert_gate_mul,
    fused_shared_expert_gate_mul_add,
)


def _assert_accuracy(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert_dcp_close(actual, expected)


@pytest.mark.parametrize(
    "rows,width,dtype",
    [
        (1, 2048, torch.bfloat16),
        (2, 2048, torch.bfloat16),
        (16, 2048, torch.bfloat16),
        (64, 2048, torch.bfloat16),
        (128, 2048, torch.bfloat16),
        (8, 2560, torch.bfloat16),
        (32, 4096, torch.float16),
        (7, 129, torch.float32),
        # Prefill fallback (> _FUSED_GATE_MAX_ROWS=128) must match reference identically.
        (160, 2048, torch.bfloat16),
    ],
)
@torch.inference_mode()
def test_fused_shared_expert_gate_mul(rows: int, width: int, dtype: torch.dtype) -> None:
    torch.manual_seed(42)
    # Unequal row strides validate do_not_specialize stride handling.
    hidden = (torch.randn(rows, width + 16, device="npu", dtype=dtype) * 0.05)[:, :width]
    weight = torch.randn(1, width, device="npu", dtype=dtype) * 0.05
    shared = torch.randn(rows, width + 32, device="npu", dtype=dtype)[:, :width]

    expected = F.sigmoid(F.linear(hidden, weight)) * shared
    actual = fused_shared_expert_gate_mul(hidden, weight, shared)
    _assert_accuracy(actual, expected)


@pytest.mark.parametrize(
    "tp_size,rows,width,dtype",
    [
        (1, 2, 2048, torch.bfloat16),
        (1, 64, 2048, torch.bfloat16),
        (2, 7, 2560, torch.bfloat16),
        (4, 127, 2560, torch.bfloat16),
        (2, 32, 2048, torch.float16),
        (2, 16, 129, torch.float32),
        # Prefill sharded fallback (> 128 rows) with trailing padding.
        (2, 165, 2048, torch.bfloat16),
    ],
)
@torch.inference_mode()
def test_fused_shared_expert_gate_mul_add_and_shards(tp_size: int, rows: int, width: int, dtype: torch.dtype) -> None:
    torch.manual_seed(123)
    local_rows = (rows + tp_size - 1) // tp_size
    padded_rows = local_rows * tp_size
    hidden = (torch.randn(padded_rows, width + 16, device="npu", dtype=dtype) * 0.05)[:, :width]
    weight = torch.randn(1, width, device="npu", dtype=dtype) * 0.05
    shared = torch.randn(padded_rows, width + 32, device="npu", dtype=dtype)[:, :width]
    backing = torch.randn(padded_rows, width + 24, device="npu", dtype=dtype)
    backing[rows:].fill_(42)
    routed = backing[:rows, :width]

    if tp_size == 1:
        actual = fused_shared_expert_gate_mul_add(hidden, weight, shared, routed, None)
        expected = F.sigmoid(F.linear(hidden, weight)) * shared + routed
        _assert_accuracy(actual, expected)
        return

    shards = []
    for rank in range(tp_size):
        offset = rank * local_rows
        shards.append(
            fused_shared_expert_gate_mul_add(
                hidden[offset : offset + local_rows],
                weight,
                shared[offset : offset + local_rows],
                routed,
                offset,
            )
        )
    gathered = torch.cat(shards)
    if gathered.shape[0] > rows:
        _assert_accuracy(gathered[rows:], F.sigmoid(F.linear(hidden[rows:], weight)) * shared[rows:])
    expected = F.sigmoid(F.linear(hidden[:rows], weight)) * shared[:rows] + routed
    _assert_accuracy(gathered[:rows], expected)


@pytest.mark.parametrize("rows,width", [(2, 2048), (64, 2048)])
@torch.inference_mode()
def test_fused_shared_expert_gate_npugraph_replay(rows: int, width: int) -> None:
    torch.manual_seed(7)
    hidden = torch.randn(rows, width, device="npu", dtype=torch.bfloat16) * 0.05
    weight = torch.randn(1, width, device="npu", dtype=torch.bfloat16) * 0.05
    shared = torch.randn(rows, width, device="npu", dtype=torch.bfloat16)
    routed = torch.randn(rows, width, device="npu", dtype=torch.bfloat16)

    # Warmup once before capture.
    _ = fused_shared_expert_gate_mul_add(hidden, weight, shared, routed, None)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = fused_shared_expert_gate_mul_add(hidden, weight, shared, routed, None)

    hidden.copy_(torch.randn_like(hidden) * 0.05)
    shared.copy_(torch.randn_like(shared))
    routed.copy_(torch.randn_like(routed))
    graph.replay()
    torch.npu.synchronize()

    expected = F.sigmoid(F.linear(hidden, weight)) * shared + routed
    _assert_accuracy(actual, expected)
