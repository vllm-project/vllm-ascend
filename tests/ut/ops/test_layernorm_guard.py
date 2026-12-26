# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU contract tests for the Triton fla/layernorm_guard kernel launcher."""

import contextlib

import pytest
import torch

from vllm_ascend.ops.triton.fla import layernorm_guard


class _CaptureKernel:
    def __init__(self):
        self.grid = None
        self.args = None
        self.kwargs = None

    def __getitem__(self, grid):
        self.grid = grid
        return self.launch

    def launch(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs


@pytest.mark.parametrize(
    ("activation", "expected_is_sigmoid"),
    [
        ("swish", False),
        ("silu", False),
        ("sigmoid", True),
    ],
)
@pytest.mark.parametrize("norm_before_gate", [True, False])
@pytest.mark.parametrize("is_rms_norm", [False, True])
def test_layer_norm_fn_forwards_activation_to_kernel(
    monkeypatch, activation, expected_is_sigmoid, norm_before_gate, is_rms_norm
):
    capture = _CaptureKernel()
    monkeypatch.setattr(layernorm_guard, "layer_norm_fwd_kernel", capture)
    monkeypatch.setattr(torch.npu, "device", lambda _idx: contextlib.nullcontext(), raising=False)

    # Non-power-of-two width (96) exercises padded BLOCK_N=128 lanes.
    x = torch.randn(3, 96, dtype=torch.float32)
    z = torch.randn_like(x)
    weight = torch.ones(96, dtype=torch.float32)
    bias = torch.zeros(96, dtype=torch.float32)

    out = layernorm_guard.LayerNormFn.apply(
        x,
        weight,
        bias,
        z,
        1e-6,
        96,
        norm_before_gate,
        is_rms_norm,
        activation,
    )

    assert out.shape == x.shape
    assert capture.grid == (3, 1)
    assert capture.kwargs["BLOCK_N"] == 128
    assert capture.kwargs["NORM_BEFORE_GATE"] is norm_before_gate
    assert capture.kwargs["IS_RMS_NORM"] is is_rms_norm
    assert capture.kwargs["IS_SIGMOID"] is expected_is_sigmoid


def test_layer_norm_fn_rejects_unsupported_activation():
    x = torch.randn(2, 16, dtype=torch.float32)
    weight = torch.ones(16, dtype=torch.float32)

    with pytest.raises(ValueError, match="Unsupported activation"):
        layernorm_guard.LayerNormFn.apply(
            x,
            weight,
            None,
            None,
            1e-6,
            None,
            True,
            False,
            "relu",
        )
