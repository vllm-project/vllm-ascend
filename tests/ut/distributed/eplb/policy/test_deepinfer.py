# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import numpy as np
import pytest
import torch

from vllm_ascend.ascend_config import StairConfig
from vllm_ascend.distributed.eplb.policy import PreparedLoadStats
from vllm_ascend.distributed.eplb.policy.deepinfer import DeepInferEplbPolicy
from vllm_ascend.distributed.eplb.policy.factory import create_eplb_policy


def test_factory_selects_deepinfer_without_changing_default():
    assert isinstance(create_eplb_policy("deepinfer", StairConfig()), DeepInferEplbPolicy)
    assert type(create_eplb_policy("default", StairConfig())).__name__ == "DefaultEplbPolicy"
    assert type(create_eplb_policy("stair", StairConfig())).__name__ == "StairEplbPolicy"


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_policy_preserves_step_axis_and_current_mapping_dtype(dtype):
    history = torch.tensor([[[10, 10, 0, 0]], [[0, 0, 10, 10]]])
    original_history = history.clone()
    current = torch.tensor([[0, 1, 2, 3]], dtype=dtype)
    original_mapping = current.clone()
    prepared = DeepInferEplbPolicy.prepare_local_load_stats(history)
    assert prepared.values is history
    assert prepared.sample_counts is None

    result = DeepInferEplbPolicy.rebalance_experts(
        prepared,
        4,
        1,
        2,
        2,
        current,
        last_committed_mean_ratios=np.array([2.0]),
        rank_node_ids=np.array([0, 1]),
    )
    assert result.dtype == dtype
    assert result.device.type == "cpu"
    assert result.tolist() == [[0, 2, 1, 3]]
    torch.testing.assert_close(history, original_history)
    torch.testing.assert_close(current, original_mapping)


def test_policy_accepts_upstream_single_sample_interface():
    result = DeepInferEplbPolicy.rebalance_experts(torch.tensor([[10, 10, 0, 0]]), 4, 1, 1, 2)
    assert result.shape == (1, 4)
    assert result.dtype == torch.int64
    assert sorted(result[0].tolist()) == [0, 1, 2, 3]


def test_policy_rejects_binned_history():
    with pytest.raises(ValueError, match="individual step samples"):
        DeepInferEplbPolicy.rebalance_experts(PreparedLoadStats(torch.ones((2, 1, 4)), np.array([2, 3])), 4, 1, 1, 2)


@pytest.mark.parametrize("non_cpu_input", ["load", "mapping"])
def test_policy_rejects_device_inputs_before_any_host_copy(non_cpu_input):
    # Meta tensors exercise the device guard on CPU CI without an NPU runtime.
    load = torch.ones((2, 1, 4), device="meta" if non_cpu_input == "load" else "cpu")
    current = torch.arange(4, device="meta" if non_cpu_input == "mapping" else "cpu").unsqueeze(0)
    with pytest.raises(ValueError, match="requires a CPU"):
        DeepInferEplbPolicy.rebalance_experts(load, 4, 1, 1, 2, current)
