# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ops.triton.moe_cumsum import triton_cumsum_1d

pytestmark = [
    pytest.mark.skipif(not HAS_TRITON, reason="Triton is not available"),
]


@pytest.mark.parametrize("length", [257, 1024])
@torch.inference_mode()
def test_triton_cumsum_1d_matches_cpu_reference(length: int) -> None:
    torch.manual_seed(0)
    x = torch.randint(-100, 1000, (length,), device="npu", dtype=torch.int64)
    actual = triton_cumsum_1d(x)
    torch.npu.synchronize()

    expected = x.cpu().cumsum(dim=0)
    assert actual.dtype == torch.int64
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@torch.inference_mode()
def test_triton_cumsum_1d_int64_accumulation() -> None:
    # Each count fits in int32, but the prefix sum exceeds INT32_MAX.
    counts = torch.tensor([2**30, 2**30, 0, 1], dtype=torch.int64)
    actual = triton_cumsum_1d(counts.to("npu"))
    torch.testing.assert_close(actual.cpu(), counts.cumsum(dim=0), atol=0, rtol=0)


@torch.inference_mode()
def test_triton_cumsum_1d_fallback_at_1025(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(1)
    x = torch.randint(0, 50, (1025,), device="npu", dtype=torch.int64)

    def fail_custom_op(_tensor: torch.Tensor) -> torch.Tensor:
        raise AssertionError("ascend_triton_cumsum_1d should not be called for length > 1024")

    monkeypatch.setattr(torch.ops.vllm, "ascend_triton_cumsum_1d", fail_custom_op)
    actual = triton_cumsum_1d(x)
    torch.npu.synchronize()

    expected = x.cpu().cumsum(dim=0)
    assert actual.dtype == torch.int64
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@torch.inference_mode()
def test_triton_cumsum_1d_repeated_launches_and_npugraph_replay() -> None:
    torch.manual_seed(2)
    length = 257
    x = torch.randint(0, 100, (length,), device="npu", dtype=torch.int64)

    # Repeated eager launches guard against nondeterminism / vector core traps.
    for step in range(30):
        x.copy_(torch.randint(0, 100, (length,), dtype=torch.int64), non_blocking=False)
        actual = triton_cumsum_1d(x)
        torch.npu.synchronize()
        torch.testing.assert_close(actual.cpu(), x.cpu().cumsum(dim=0), atol=0, rtol=0, msg=f"eager step {step}")

    # NPUGraph capture and replay with refreshed inputs.
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        captured = triton_cumsum_1d(x)

    for step in range(5):
        x.copy_(torch.randint(0, 100, (length,), dtype=torch.int64), non_blocking=False)
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(captured.cpu(), x.cpu().cumsum(dim=0), atol=0, rtol=0, msg=f"graph step {step}")
