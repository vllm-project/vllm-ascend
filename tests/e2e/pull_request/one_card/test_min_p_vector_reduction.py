# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import MagicMock, Mock

import pytest
import torch

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton
from vllm_ascend.worker.v2.sample import min_p as min_p_module
from vllm_ascend.worker.v2.sample.min_p import _min_p_kernel, apply_min_p


def _run_scalar_min_p(logits, mapping, min_p):
    num_tokens, vocab_size = logits.shape
    _min_p_kernel[(min(num_tokens, get_vectorcore_num()),)](
        logits,
        logits,
        logits.stride(0),
        mapping,
        min_p,
        vocab_size,
        num_tokens,
        BLOCK_SIZE=8192,
        VECTOR_REDUCTION=False,
        multibuffer=False,
    )


@pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.MIN_P_VECTOR_REDUCTION),
    reason="Requires Min-P vector reduction support",
)
@pytest.mark.parametrize("width", [8192, 8193, 32000, 151936])
def test_vector_min_p_reduction(width):
    init_device_properties_triton()
    torch.manual_seed(91)
    # Padded rows exercise the explicit row stride and odd vocabulary tails.
    source = torch.randn(6, width + 11)
    source[0, :width] = 0.0
    source[0, width - 1] = 7.0
    source[2, :width] = -torch.inf
    source[3, 17] = torch.inf
    source[4, 8192] = 9.0
    source[4, 0] = 9.0
    mapping = torch.tensor([2, 0, 1, 2, 3, 2], dtype=torch.int32, device="npu")
    min_p = torch.tensor([0.0, 0.25, 0.12, 1.0], device="npu")
    baseline = source.npu()
    candidate = source.npu()
    _run_scalar_min_p(baseline[:, :width], mapping, min_p)
    apply_min_p(candidate[:, :width], mapping, min_p)
    torch.testing.assert_close(candidate, baseline, rtol=0, atol=0)
    assert torch.equal(candidate.cpu()[1], source[1])
    assert torch.equal(candidate.cpu()[:, width:], source[:, width:])


@pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.MIN_P_VECTOR_REDUCTION),
    reason="Requires Min-P vector reduction support",
)
def test_vector_min_p_graph_replay():
    init_device_properties_triton()
    width = 151936
    logits = torch.randn(4, width, device="npu")
    mapping = torch.tensor([0, 1, 1, 2], dtype=torch.int32, device="npu")
    min_p = torch.tensor([0.0, 0.12, 1.0], device="npu")
    apply_min_p(logits, mapping, min_p)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        apply_min_p(logits, mapping, min_p)
    for seed in (101, 102):
        torch.manual_seed(seed)
        fresh = torch.randn_like(logits)
        logits.copy_(fresh)
        mapping.copy_(torch.tensor([2, 0, 0, 1], dtype=torch.int32, device="npu"))
        min_p.copy_(torch.tensor([0.3, 0.0, 1.0], device="npu"))
        expected = fresh.clone()
        _run_scalar_min_p(expected, mapping, min_p)
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.MIN_P_VECTOR_REDUCTION),
    reason="Requires Min-P vector reduction support",
)
def test_vector_min_p_nan_matches_scalar():
    init_device_properties_triton()
    logits = torch.zeros(2, 16384, device="npu")
    logits[0, 0] = torch.nan
    logits[0, 8192] = 5.0
    logits[1, 8192] = torch.nan
    logits[1, 0] = 5.0
    mapping = torch.tensor([0, 0], dtype=torch.int32, device="npu")
    min_p = torch.tensor([0.5], device="npu")
    expected = logits.clone()
    _run_scalar_min_p(expected, mapping, min_p)
    apply_min_p(logits, mapping, min_p)
    torch.testing.assert_close(logits, expected, rtol=0, atol=0, equal_nan=True)


def test_min_p_dispatch_checks_current_profile(monkeypatch):
    profile = Mock()
    profile.supports.side_effect = [True, False]
    kernel = MagicMock()
    monkeypatch.setattr(min_p_module, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(min_p_module, "get_vectorcore_num", lambda: 1)
    monkeypatch.setattr(min_p_module, "_min_p_kernel", kernel)
    logits = torch.empty((1, 8193), dtype=torch.float32)
    mapping = torch.empty(1, dtype=torch.int32)
    min_p = torch.empty(1)
    apply_min_p(logits, mapping, min_p)
    apply_min_p(logits, mapping, min_p)
    calls = kernel.__getitem__.return_value.call_args_list
    assert [call.kwargs["VECTOR_REDUCTION"] for call in calls] == [True, False]
    profile.supports.assert_called_with(HardwareCapability.MIN_P_VECTOR_REDUCTION)
