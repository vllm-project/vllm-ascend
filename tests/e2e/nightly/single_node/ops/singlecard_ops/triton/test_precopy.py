# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.mamba.precopy import precopy_mamba_align_fused_kernel

NUM_LAYERS = 2
CONV_WIDTH = 4
CONV_DIM = 64
SSM_SHAPE = (4, 16, 16)
MAX_COLS = 8
NUM_REQUEST_SLOTS = 8


def _build_states(num_blocks, device, conv_dim_first):
    conv_shape = (num_blocks, CONV_DIM, CONV_WIDTH) if conv_dim_first else (num_blocks, CONV_WIDTH, CONV_DIM)
    convs = [torch.randn(conv_shape, dtype=torch.bfloat16, device=device) for _ in range(NUM_LAYERS)]
    ssms = [torch.randn((num_blocks, *SSM_SHAPE), dtype=torch.float32, device=device) for _ in range(NUM_LAYERS)]
    return convs, ssms


def _build_meta(convs, ssms, device, conv_dim_first):
    base: list[int] = []
    block_stride: list[int] = []
    elem_size: list[int] = []
    inner_size: list[int] = []
    conv_width: list[int] = []
    row_count: list[int] = []
    row_stride: list[int] = []
    for conv, ssm in zip(convs, ssms):
        base.extend((conv.data_ptr(), ssm.data_ptr()))
        block_stride.extend((conv.stride(0) * conv.element_size(), ssm.stride(0) * ssm.element_size()))
        elem_size.extend((conv.element_size(), ssm.element_size()))
        inner_size.extend((1 if conv_dim_first else conv.stride(1), ssm[0].numel()))
        conv_width.extend((CONV_WIDTH, 0))
        row_count.extend((CONV_DIM if conv_dim_first else 0, 0))
        row_stride.extend((conv.stride(1) * conv.element_size() if conv_dim_first else 0, 0))
    tensor = lambda values, dtype: torch.tensor(values, dtype=dtype, device=device)
    state_count = NUM_LAYERS * 2
    return (
        tensor(base, torch.int64),
        tensor(block_stride, torch.int64),
        tensor(elem_size, torch.int32),
        tensor(inner_size, torch.int64),
        tensor(conv_width, torch.int32),
        torch.zeros(state_count, dtype=torch.int32, device=device),
        tensor(row_count, torch.int32),
        tensor(row_stride, torch.int64),
    )


def _reference(convs, ssms, block_table, src_col, dst_col, bias, conv_dim_first, request_slots, zero_bias=False):
    conv_before, ssm_before = [state.cpu() for state in convs], [state.cpu() for state in ssms]
    conv_ref, ssm_ref = [state.clone() for state in conv_before], [state.clone() for state in ssm_before]
    for req_idx in request_slots:
        if req_idx < 0:
            continue
        src, dst, token_bias = int(src_col[req_idx]), int(dst_col[req_idx]), int(bias[req_idx])
        if src < 0 or src == dst:
            continue
        src_block, dst_block = int(block_table[req_idx, src]), int(block_table[req_idx, dst])
        # ZERO_TEMPORAL_TOKEN_BIAS zeroes the bias only for pure SSM states
        # (conv_width == 0): their temporal source column becomes src itself,
        # while conv states keep the token bias for the in-block offset.
        ssm_bias = 0 if zero_bias else token_bias
        temporal_block = int(block_table[req_idx, src + ssm_bias])
        for layer in range(NUM_LAYERS):
            if conv_dim_first:
                conv_ref[layer][dst_block, :, : CONV_WIDTH - token_bias] = conv_before[layer][src_block, :, token_bias:]
            else:
                conv_ref[layer][dst_block, : CONV_WIDTH - token_bias] = conv_before[layer][src_block, token_bias:]
            ssm_ref[layer][dst_block] = ssm_before[layer][temporal_block]
    return conv_ref, ssm_ref


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("conv_dim_first", [False, True])
@pytest.mark.parametrize(
    ("has_idx_mapping", "request_slots", "temporal_tiles"),
    [
        pytest.param(False, (0, 1, 2, 3), 4, id="v1-batch-order"),
        pytest.param(True, (0, 1, 2, 3), 1, id="identity-single-tile"),
        pytest.param(True, (0, 1, 2, 3), 4, id="identity-multi-tile"),
        pytest.param(True, (2, 0, 3, 1), 1, id="permuted"),
        pytest.param(True, (3, 7), 4, id="sparse-request-slots"),
        pytest.param(True, (5, -1, 2, -1), 4, id="filtered-padding"),
    ],
)
@pytest.mark.parametrize(
    "zero_bias",
    [
        # False passes the kwarg explicitly, like run_fused_precopy does.
        pytest.param(False, id="bias-live"),
        # Exercises the kernel's ZERO_TEMPORAL_TOKEN_BIAS branch.
        pytest.param(True, id="ssm-bias-zeroed"),
    ],
)
@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")
def test_precopy_matches_reference(conv_dim_first, has_idx_mapping, request_slots, temporal_tiles, zero_bias):
    device = torch.device("npu:0")
    torch.manual_seed(0)
    num_reqs = len(request_slots)
    num_blocks = NUM_REQUEST_SLOTS * MAX_COLS + 1
    # State and block-table rows belong to persistent request slots, while
    # the launch grid and idx_mapping describe only this step's active batch.
    block_table = torch.arange(1, num_blocks, dtype=torch.int32, device=device).reshape(NUM_REQUEST_SLOTS, MAX_COLS)
    src_col = torch.tensor([-1, 1, 1, 1, 1, 1, 1, 1], dtype=torch.int32, device=device)
    dst_col = torch.tensor([0, 1, 0, 0, 0, 0, 0, 0], dtype=torch.int32, device=device)
    bias = torch.tensor([0, 0, 1, 2, 3, 1, 2, 3], dtype=torch.int32, device=device)
    convs, ssms = _build_states(num_blocks, device, conv_dim_first)
    conv_ref, ssm_ref = _reference(
        convs,
        ssms,
        block_table.cpu(),
        src_col.cpu(),
        dst_col.cpu(),
        bias.cpu(),
        conv_dim_first,
        request_slots,
        zero_bias,
    )
    base, block_stride, elem_size, inner_size, conv_width, group, row_count, row_stride = _build_meta(
        convs, ssms, device, conv_dim_first
    )
    block_table_ptrs = torch.tensor([block_table.data_ptr()], dtype=torch.int64, device=device)
    idx_mapping = torch.tensor(request_slots, dtype=torch.int32, device=device)
    precopy_mamba_align_fused_kernel[(num_reqs, base.shape[0], temporal_tiles)](
        dst_col,
        src_col,
        bias,
        block_table_ptrs,
        block_table.stride(0),
        base,
        block_stride,
        elem_size,
        inner_size,
        conv_width,
        group,
        row_count,
        row_stride,
        idx_mapping if has_idx_mapping else None,
        num_reqs,
        COPY_BLOCK_SIZE=128,
        CONV_STATE_DIM_FIRST=conv_dim_first,
        HAS_IDX_MAPPING=has_idx_mapping,
        TEMPORAL_TILES=temporal_tiles,
        ZERO_TEMPORAL_TOKEN_BIAS=zero_bias,
    )
    torch.accelerator.synchronize()
    for layer in range(NUM_LAYERS):
        # Compare every block, including inactive slots and the null block,
        # so writing another request's state cannot pass this check.
        torch.testing.assert_close(convs[layer].cpu(), conv_ref[layer], rtol=0, atol=0)
        torch.testing.assert_close(ssms[layer].cpu(), ssm_ref[layer], rtol=0, atol=0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("zero_temporal_bias", [False, True])
@pytest.mark.parametrize("temporal_tiles", [1, 4])
def test_precopy_positional_state_ignores_token_bias(zero_temporal_bias, temporal_tiles):
    """Positional states (conv_width < 0) copy from src_col regardless of token_bias."""
    device = torch.device("npu:0")
    torch.manual_seed(7)
    num_reqs = 4
    num_blocks = num_reqs * MAX_COLS + 1
    block_table = torch.arange(1, num_blocks, dtype=torch.int32, device=device).reshape(num_reqs, MAX_COLS)
    src_col = torch.tensor([-1, 1, 1, 2], dtype=torch.int32, device=device)
    dst_col = torch.tensor([0, 1, 0, 0], dtype=torch.int32, device=device)
    bias = torch.tensor([0, 2, 2, 3], dtype=torch.int32, device=device)

    pos_state = torch.randn((num_blocks, *SSM_SHAPE), dtype=torch.float32, device=device)
    tmp_state = torch.randn((num_blocks, *SSM_SHAPE), dtype=torch.float32, device=device)
    pos_ref = pos_state.cpu().clone()
    tmp_ref = tmp_state.cpu().clone()
    bt_cpu = block_table.cpu()
    for req_idx in range(num_reqs):
        sc, dc, tb = int(src_col[req_idx]), int(dst_col[req_idx]), int(bias[req_idx])
        if sc < 0 or sc == dc:
            continue
        pos_ref[int(bt_cpu[req_idx, dc])] = pos_ref[int(bt_cpu[req_idx, sc])].clone()
        tmp_src_col = sc if zero_temporal_bias else sc + tb
        tmp_ref[int(bt_cpu[req_idx, dc])] = tmp_ref[int(bt_cpu[req_idx, tmp_src_col])].clone()

    def _t(values, dtype):
        return torch.tensor(values, dtype=dtype, device=device)

    base = _t([pos_state.data_ptr(), tmp_state.data_ptr()], torch.int64)
    block_stride = _t(
        [pos_state.stride(0) * pos_state.element_size(), tmp_state.stride(0) * tmp_state.element_size()],
        torch.int64,
    )
    elem_size = _t([pos_state.element_size(), tmp_state.element_size()], torch.int32)
    inner_size = _t([pos_state[0].numel(), tmp_state[0].numel()], torch.int64)
    conv_width = _t([-1, 0], torch.int32)
    group = torch.zeros(2, dtype=torch.int32, device=device)
    zeros_i32 = torch.zeros(2, dtype=torch.int32, device=device)
    zeros_i64 = torch.zeros(2, dtype=torch.int64, device=device)
    block_table_ptrs = _t([block_table.data_ptr()], torch.int64)

    precopy_mamba_align_fused_kernel[(num_reqs, 2, temporal_tiles)](
        dst_col,
        src_col,
        bias,
        block_table_ptrs,
        block_table.stride(0),
        base,
        block_stride,
        elem_size,
        inner_size,
        conv_width,
        group,
        zeros_i32,
        zeros_i64,
        None,
        num_reqs,
        COPY_BLOCK_SIZE=128,
        CONV_STATE_DIM_FIRST=False,
        HAS_IDX_MAPPING=False,
        ZERO_TEMPORAL_TOKEN_BIAS=zero_temporal_bias,
        TEMPORAL_TILES=temporal_tiles,
    )
    torch.accelerator.synchronize()
    torch.testing.assert_close(pos_state.cpu(), pos_ref, rtol=0, atol=0)
    torch.testing.assert_close(tmp_state.cpu(), tmp_ref, rtol=0, atol=0)
