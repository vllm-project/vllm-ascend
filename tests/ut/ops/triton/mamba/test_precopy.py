# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU interpreter unit tests for `vllm_ascend/ops/triton/mamba/precopy.py`."""

from __future__ import annotations

import pytest
import torch

from tests.ut.ops.triton.mamba._mamba_triton_test_utils import as_ptr, load_kernel_module


@pytest.mark.parametrize("zero_temporal_bias", [False, True])
@pytest.mark.parametrize("temporal_tiles", [1, 2])
def test_precopy_positional_state_ignores_token_bias_cpu(zero_temporal_bias, temporal_tiles):
    """Positional states (conv_width == -1) must read block_table[req, src_col]."""
    mod = load_kernel_module("vllm_ascend/ops/triton/mamba/precopy.py")
    kernel = mod["precopy_mamba_align_fused_kernel"]

    torch.manual_seed(101)
    num_reqs = 4
    max_cols = 6
    state_bytes = 259  # exercises both uint64 body and uint8 tail
    guard_bytes = 13
    num_blocks = num_reqs * max_cols + 1

    block_table = torch.arange(1, num_blocks, dtype=torch.int32).reshape(num_reqs, max_cols)
    src_col = torch.tensor([-1, 1, 1, 2], dtype=torch.int32)
    dst_col = torch.tensor([0, 1, 0, 0], dtype=torch.int32)
    bias = torch.tensor([0, 2, 2, 3], dtype=torch.int32)

    pos_state = torch.randint(0, 256, (num_blocks, state_bytes + guard_bytes), dtype=torch.uint8)
    tmp_state = torch.randint(0, 256, (num_blocks, state_bytes + guard_bytes), dtype=torch.uint8)
    pos_ref = pos_state.clone()
    tmp_ref = tmp_state.clone()
    for r in range(num_reqs):
        sc, dc, tb = int(src_col[r]), int(dst_col[r]), int(bias[r])
        if sc < 0 or sc == dc:
            continue
        pos_ref[int(block_table[r, dc]), :state_bytes] = pos_ref[int(block_table[r, sc]), :state_bytes].clone()
        tmp_src_col = sc if zero_temporal_bias else sc + tb
        tmp_ref[int(block_table[r, dc]), :state_bytes] = tmp_ref[int(block_table[r, tmp_src_col]), :state_bytes].clone()

    block_table_ptrs = torch.tensor([block_table.data_ptr()], dtype=torch.int64)
    base = torch.tensor([pos_state.data_ptr(), tmp_state.data_ptr()], dtype=torch.int64)
    stride = torch.tensor([pos_state.stride(0), tmp_state.stride(0)], dtype=torch.int64)
    elem_size = torch.tensor([1, 1], dtype=torch.int32)
    inner_size = torch.tensor([state_bytes, state_bytes], dtype=torch.int64)
    conv_width = torch.tensor([-1, 0], dtype=torch.int32)
    group = torch.zeros(2, dtype=torch.int32)
    zeros_i32 = torch.zeros(2, dtype=torch.int32)
    zeros_i64 = torch.zeros(2, dtype=torch.int64)

    kernel[(num_reqs, 2, temporal_tiles)](
        as_ptr(dst_col),
        as_ptr(src_col),
        as_ptr(bias),
        as_ptr(block_table_ptrs),
        block_table.stride(0),
        as_ptr(base),
        as_ptr(stride),
        as_ptr(elem_size),
        as_ptr(inner_size),
        as_ptr(conv_width),
        as_ptr(group),
        as_ptr(zeros_i32),
        as_ptr(zeros_i64),
        None,
        num_reqs,
        COPY_BLOCK_SIZE=16,
        CONV_STATE_DIM_FIRST=False,
        HAS_IDX_MAPPING=False,
        ZERO_TEMPORAL_TOKEN_BIAS=zero_temporal_bias,
        TEMPORAL_TILES=temporal_tiles,
    )
    assert torch.equal(pos_state, pos_ref)
    assert torch.equal(tmp_state, tmp_ref)
