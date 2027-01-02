# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import torch

from vllm_ascend.ops.gate_up_swiglu import can_use_gate_up_swiglu


def _make_inputs(hidden=1536, intermediate=4608, t=1):
    x = torch.empty(t, hidden, dtype=torch.bfloat16)
    weight = torch.empty(2 * intermediate, hidden, dtype=torch.bfloat16)
    return x, weight


def test_can_use_gate_up_swiglu_accepts_supported_shapes():
    x, weight = _make_inputs()
    assert can_use_gate_up_swiglu(x, weight)

    x2, weight2 = _make_inputs(hidden=2048, intermediate=6144)
    assert can_use_gate_up_swiglu(x2, weight2)


def test_can_use_gate_up_swiglu_rejects_unsupported_inputs():
    x, weight = _make_inputs()
    assert not can_use_gate_up_swiglu(x.float(), weight)
    assert not can_use_gate_up_swiglu(x, weight.float())

    x_t2, _ = _make_inputs(t=2)
    assert not can_use_gate_up_swiglu(x_t2, weight)

    x_bad, weight_bad = _make_inputs(hidden=1537)
    assert not can_use_gate_up_swiglu(x_bad, weight_bad)

    x_big, weight_big = _make_inputs(hidden=2064)
    assert not can_use_gate_up_swiglu(x_big, weight_big)

    assert not can_use_gate_up_swiglu(x, weight[: weight.shape[0] - 1].contiguous())
    assert not can_use_gate_up_swiglu(x, torch.empty(2 * 6144, 2048, dtype=torch.bfloat16)[::2])
    assert not can_use_gate_up_swiglu(x, weight.to("meta"))
