# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Use the real warmup wrapper and registry; do not launch device kernels."""

from unittest.mock import patch

import pytest
import torch

from tests.ut.model_executor.warmup.helpers import make_registry
from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel
from vllm_ascend.ops.triton.compressor.pcp_pool_warmup import (
    _PROJECTED_C2_POOL_KERNEL,
    register_projected_c2_pool_warmup,
)


@pytest.mark.parametrize("width", [128, 512])
def test_c2_warmup_keys_cover_both_phases(width):
    keys = _PROJECTED_C2_POOL_KERNEL.get_warmup_keys(width)
    assert [(key.width, key.phase) for key in keys] == [(width, 1), (width, 2)]
    for key in keys:
        assert _PROJECTED_C2_POOL_KERNEL.dispatch(HEAD_DIM=width, POOL_PHASE=key.phase) == key


@pytest.mark.parametrize("width", [0, -1, 3])
def test_c2_warmup_rejects_invalid_width(width):
    with pytest.raises(ValueError, match="power of two"):
        _PROJECTED_C2_POOL_KERNEL.get_warmup_keys(width)


def test_c2_registration_requires_active_window_and_deduplicates_layers():
    registry = make_registry()
    register_projected_c2_pool_warmup(512)
    assert len(registry) == 0
    with registry.activate():
        register_projected_c2_pool_warmup(512)
        register_projected_c2_pool_warmup(512)
        register_projected_c2_pool_warmup(128)
    assert len(registry) == 2
    assert isinstance(_PROJECTED_C2_POOL_KERNEL, AscendTritonJitKernel)


@pytest.mark.parametrize("width", [128, 512])
def test_c2_warmup_inputs_bind_to_the_runtime_kernel(width):
    kernel = _PROJECTED_C2_POOL_KERNEL
    for key in kernel.get_warmup_keys(width):
        inputs = kernel.warmup_inputs(key)
        assert inputs["kv_ptr"].dtype == torch.float32
        assert inputs["score_ptr"].dtype == torch.float32
        assert inputs["cache_ptr"].dtype == torch.float32
        assert inputs["out_ptr"].dtype == torch.bfloat16
        assert inputs["prev_row_indices_ptr"].dtype == torch.int64
        assert inputs["meta_ptr"].dtype == torch.int32
        assert inputs["out_ptr"] is inputs["norm_w_ptr"]
        captured = []

        def capture_launch(spec, runtime_inputs):
            grid, extras = spec
            kwargs = kernel._prepare_launch_kwargs(tuple(runtime_inputs), tuple(runtime_inputs.values()), dict(extras))
            captured.append((grid, kwargs))

        with patch.object(kernel, "launch", side_effect=capture_launch):
            kernel(**inputs)
        assert len(captured) == 1
        grid, kwargs = captured[0]
        assert grid == (1,)
        assert set(kwargs) == set(kernel._kernel_arg_names)
        assert kwargs["HEAD_DIM"] == width
        assert kwargs["POOL_PHASE"] == key.phase
        assert kwargs["TOKEN_ALIGNED"] is True
        assert kwargs["HAS_PREV_ROWS"] is True
