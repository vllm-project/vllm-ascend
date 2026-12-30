# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.dcp_test_utils import assert_dcp_close
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.qwen4_exp.indexed_expert_mv import indexed_expert_mv

pytestmark = pytest.mark.skipif(
    not HAS_TRITON or not get_current_hardware_profile().supports(HardwareCapability.QWEN4EXP_INDEXED_EXPERT_MV),
    reason="Indexed BF16 expert projections require Triton on A3",
)


@pytest.mark.parametrize("tokens", [1, 2, 3, 4])
@pytest.mark.parametrize("k,n,fan_out", [(2048, 256, 8), (128, 2048, 1)])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_indexed_expert_mv(tokens, k, n, fan_out, dtype):
    generator = torch.Generator().manual_seed(1024)
    sentinel = 2**32 + 1 if dtype == torch.int64 else 256
    ids = torch.tensor([[255, 0, 3, 0, -1, sentinel, 1, 255]], dtype=dtype).repeat(tokens, 1)
    x = torch.randn(tokens * 8 // fan_out, k, generator=generator).bfloat16()
    weights = torch.zeros((256, k, n), dtype=torch.bfloat16, device="npu")
    reference = torch.zeros((tokens * 8, n), dtype=torch.bfloat16)
    for expert in (0, 1, 3, 255):
        w = (torch.randn(k, n, generator=generator) / k**0.5).bfloat16()
        weights[expert].copy_(w)
        routes = (ids.flatten() == expert).nonzero().flatten()
        reference[routes] = (x[routes // fan_out].float() @ w.float()).bfloat16()

    actual = indexed_expert_mv(x.npu(), weights, ids.npu())
    assert actual.shape == reference.shape and actual.dtype == reference.dtype
    assert_dcp_close(actual, reference)
    assert torch.count_nonzero(actual.cpu().view(tokens, 8, n)[:, 4:6]) == 0


@torch.inference_mode()
@pytest.mark.parametrize("tokens", [1, 2, 3, 4])
def test_indexed_expert_mv_graph_reads_updated_routes(tokens):
    x = torch.ones((tokens, 2048), dtype=torch.bfloat16, device="npu")
    weights = torch.zeros((256, 2048, 256), dtype=x.dtype, device=x.device)
    weights[255].fill_(1.0 / 2048)
    ids = torch.zeros((tokens, 8), dtype=torch.int32, device=x.device)
    for _ in range(3):
        indexed_expert_mv(x, weights, ids)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        out = indexed_expert_mv(x, weights, ids)
    for expert, expected in ((255, 1.0), (0, 0.0)):
        ids.fill_(expert)
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(out, torch.full_like(out, expected), rtol=0, atol=0)
