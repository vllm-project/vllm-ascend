# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU tests for MoE expert-mask warmup registration, keys, and launches."""

import inspect
from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor

from tests.ut.model_executor.warmup.helpers import make_registry
from vllm_ascend.ops.fused_moe import token_dispatcher as token_dispatcher_module
from vllm_ascend.ops.triton.qwen4_exp import moe_expert_mask as expert_mask


@pytest.fixture
def mask_kernel(monkeypatch):
    wrapper = expert_mask.MoeExpertMaskWeightsKernel()
    definition = expert_mask.MoeExpertMaskWeightsKernel.kernel
    arg_names = list(inspect.signature(getattr(definition, "fn", definition)).parameters)
    jit_kernel = Mock(arg_names=arg_names)
    jit_kernel.__getitem__ = Mock(return_value=Mock())
    wrapper.kernel = jit_kernel
    monkeypatch.setattr(expert_mask, "_MOE_EXPERT_MASK_WEIGHTS_KERNEL", wrapper)
    return wrapper


def test_dispatcher_registers_warmup_in_active_window(mask_kernel):
    registry = make_registry()
    dispatcher_cls = token_dispatcher_module.TokenDispatcherWithAllGather

    dispatcher_cls(top_k=8, num_local_experts=4)
    assert len(registry) == 0

    with registry.activate():
        dispatcher_cls(top_k=8, num_local_experts=4)
        dispatcher_cls(top_k=8, num_local_experts=4)

    assert registry._registrations[mask_kernel] == [((), {})]
    mask_kernel.kernel.warmup.assert_not_called()


def test_warmup_binds_all_dtypes_without_launching(mask_kernel):
    keys = mask_kernel.get_warmup_keys()
    assert len(keys) == len(set(keys)) == 3
    assert {key.weights_dtype for key in keys} == {torch.float16, torch.bfloat16, torch.float32}

    for key in keys:
        mask_kernel.compile(key)
        args = mask_kernel.kernel.warmup.call_args.kwargs
        assert args["grid"] == (1,)
        assert args["n_elements"] == 1
        assert args["num_experts"] == 1
        assert args["BLOCK_SIZE"] == expert_mask._EXPERT_MASK_BLOCK_SIZE
        for ptr, dtype, shape in (
            ("weights_ptr", key.weights_dtype, (1, 1)),
            ("ids_ptr", torch.int32, (1, 1)),
            ("map_ptr", torch.int32, (1,)),
            ("out_ptr", key.weights_dtype, (1, 1)),
        ):
            assert isinstance(args[ptr], TritonWarmupTensor)
            assert args[ptr].dtype == dtype
            assert args[ptr].shape == shape
            assert args[ptr].data_ptr() == 0

    assert mask_kernel.kernel.warmup.call_count == 3
    mask_kernel.kernel.__getitem__.assert_not_called()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(("rows", "topk"), [(0, 8), (1, 8), (17, 4), (300, 8)])
def test_runtime_dispatch_is_covered_by_warmup(mask_kernel, dtype, rows, topk):
    weights = torch.empty((rows, topk), dtype=dtype)
    ids = torch.empty((rows, topk), dtype=torch.int32)
    expert_map = torch.empty(8, dtype=torch.int32)

    out = expert_mask.moe_expert_mask_weights(weights, ids, expert_map)

    if rows == 0:
        mask_kernel.kernel.__getitem__.assert_not_called()
        return

    numel = rows * topk
    block = expert_mask._EXPERT_MASK_BLOCK_SIZE
    mask_kernel.kernel.__getitem__.assert_called_once_with(((numel + block - 1) // block,))
    mask_kernel.kernel.__getitem__.return_value.assert_called_once_with(
        weights_ptr=weights,
        ids_ptr=ids,
        map_ptr=expert_map,
        out_ptr=out,
        n_elements=numel,
        num_experts=8,
        BLOCK_SIZE=block,
    )
    key = mask_kernel.dispatch(weights_dtype=dtype)
    assert key in mask_kernel.get_warmup_keys()
