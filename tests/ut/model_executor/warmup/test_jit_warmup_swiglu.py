# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the dense SwiGLU ``SwiGluKernel`` warmup wrapper."""

from types import SimpleNamespace

import torch

from tests.ut.model_executor.warmup.helpers import make_registry
from vllm_ascend.ops.triton.activation import swiglu


def _make_config(
    dtype=torch.bfloat16,
    intermediate_size=9216,
    shared_expert_intermediate_size=None,
    moe_intermediate_size=None,
):
    hf_text_config = SimpleNamespace(
        intermediate_size=intermediate_size,
        shared_expert_intermediate_size=shared_expert_intermediate_size,
        moe_intermediate_size=moe_intermediate_size,
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(dtype=dtype, hf_text_config=hf_text_config),
    )


def test_warmup_keys_cover_dense_mlp_widths():
    config = _make_config(intermediate_size=9216, shared_expert_intermediate_size=12288)
    keys = swiglu._SWIGLU_KERNEL.get_warmup_keys(vllm_config=config)

    assert [(key.dtype, key.half, key.block_m, key.block_n) for key in keys] == [
        (torch.bfloat16, 9216, swiglu.BLOCK_M, swiglu.BLOCK_N),
        (torch.bfloat16, 12288, swiglu.BLOCK_M, swiglu.BLOCK_N),
    ]


def test_warmup_keys_cover_moe_intermediate_size():
    config = _make_config(intermediate_size=None, moe_intermediate_size=1408)
    keys = swiglu._SWIGLU_KERNEL.get_warmup_keys(vllm_config=config)

    assert [(key.dtype, key.half, key.block_m, key.block_n) for key in keys] == [
        (torch.bfloat16, 1408, swiglu.BLOCK_M, swiglu.BLOCK_N),
    ]


def test_warmup_inputs_cover_full_block_m():
    key = swiglu.SwiGluKernel.CompileKey(
        dtype=torch.bfloat16,
        half=9216,
        block_m=swiglu.BLOCK_M,
        block_n=swiglu.BLOCK_N,
    )
    inputs = swiglu._SWIGLU_KERNEL.warmup_inputs(key)
    assert inputs["x"].shape == (swiglu.BLOCK_M, 2 * 9216)
    assert inputs["out"].shape == (swiglu.BLOCK_M, 9216)


def test_warmup_keys_skip_unsupported_configs():
    assert swiglu._SWIGLU_KERNEL.get_warmup_keys(vllm_config=_make_config(dtype=torch.float32)) == []
    assert swiglu._SWIGLU_KERNEL.get_warmup_keys(vllm_config=_make_config(intermediate_size=None)) == []
    assert swiglu._SWIGLU_KERNEL.get_warmup_keys(vllm_config=SimpleNamespace(model_config=None)) == []


def test_registration_only_collects_inside_window():
    from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel

    config = _make_config()
    registry = make_registry(config)

    # Outside a window the registration is a no-op.
    swiglu.register_swiglu_warmup()
    assert len(registry) == 0

    with registry.activate():
        swiglu.register_swiglu_warmup()
    assert len(registry) == 1
    assert isinstance(swiglu._SWIGLU_KERNEL, AscendTritonJitKernel)
