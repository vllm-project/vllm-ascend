# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU interpreter unit tests for `vllm_ascend/ops/triton/mamba/postprocess.py`."""

from __future__ import annotations

import pytest
import torch

from tests.ut.ops.triton.mamba._mamba_triton_test_utils import as_ptr, load_kernel_module


@pytest.mark.parametrize("skip_temporal", [False, True])
@pytest.mark.parametrize("temporal_tiles", [1, 2])
def test_postprocess_positional_state_ignores_accept_token_bias_cpu(skip_temporal, temporal_tiles):
    """Positional states (conv_width == -1) ignore accept_token_bias and survive ReplaySSM."""
    mod = load_kernel_module("vllm_ascend/ops/triton/mamba/postprocess.py")
    kernel = mod["postprocess_mamba_fused_kernel"]

    torch.manual_seed(202)
    state_bytes = 261
    guard_bytes = 11
    num_blocks = 12
    pos_state = torch.randint(0, 256, (num_blocks, state_bytes + guard_bytes), dtype=torch.uint8)
    tmp_state = torch.randint(0, 256, (num_blocks, state_bytes + guard_bytes), dtype=torch.uint8)
    pos_ref = pos_state.clone()
    tmp_ref = tmp_state.clone()

    # req 0: src=1 -> dst=0, accept_token_bias=2 (running=126, new_computed=129, accepted=4)
    # req 1: src=0 == dst=0, accept_token_bias=2 -> positional self-copy no-op, accepted_out=1
    block_table = torch.tensor([[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11]], dtype=torch.int32)
    pos_ref[0, :state_bytes] = pos_ref[1, :state_bytes].clone()
    if not skip_temporal:
        tmp_ref[0, :state_bytes] = tmp_ref[3, :state_bytes].clone()
        tmp_ref[6, :state_bytes] = tmp_ref[8, :state_bytes].clone()

    accepted = torch.tensor([4, 4], dtype=torch.int32)
    state_idx = torch.tensor([1, 0], dtype=torch.int32)
    new_computed = torch.tensor([129, 129], dtype=torch.int32)
    bt_ptrs = torch.tensor([block_table.data_ptr()], dtype=torch.int64)
    base = torch.tensor([pos_state.data_ptr(), tmp_state.data_ptr()], dtype=torch.int64)
    stride = torch.tensor([pos_state.stride(0), tmp_state.stride(0)], dtype=torch.int64)
    elem_size = torch.tensor([1, 1], dtype=torch.int32)
    inner_size = torch.tensor([state_bytes, state_bytes], dtype=torch.int64)
    conv_width = torch.tensor([-1, 0], dtype=torch.int32)
    group = torch.zeros(2, dtype=torch.int32)
    zeros_i32 = torch.zeros(2, dtype=torch.int32)
    zeros_i64 = torch.zeros(2, dtype=torch.int64)
    accepted_out = torch.tensor([99, 99], dtype=torch.int32)

    kernel[(2, 2, temporal_tiles)](
        as_ptr(accepted),
        as_ptr(state_idx),
        None,
        as_ptr(new_computed),
        None,
        as_ptr(bt_ptrs),
        block_table.stride(0),
        as_ptr(base),
        as_ptr(stride),
        as_ptr(elem_size),
        as_ptr(inner_size),
        as_ptr(conv_width),
        as_ptr(group),
        as_ptr(zeros_i32),
        as_ptr(zeros_i64),
        as_ptr(accepted_out),
        None,
        2,
        block_size=128,
        COPY_BLOCK_SIZE=16,
        CONV_STATE_DIM_FIRST=False,
        HAS_IDX_MAPPING=False,
        PRECOMPUTED_NEW_COMPUTED=True,
        SKIP_TEMPORAL_STATE_COPY=skip_temporal,
        TEMPORAL_TILES=temporal_tiles,
    )
    assert torch.equal(pos_state, pos_ref)
    assert torch.equal(tmp_state, tmp_ref)
    assert torch.equal(accepted_out, torch.tensor([99, 1], dtype=torch.int32))
