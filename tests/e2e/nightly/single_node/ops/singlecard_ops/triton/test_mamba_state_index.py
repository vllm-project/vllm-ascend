# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.mamba.state_index import (
    STATE_IO_BLOCK_SIZE,
    fused_gather_conv_ssm,
    fused_scatter_conv_ssm_,
    gather_ssm_states,
    scatter_ssm_states_,
)

pytestmark = pytest.mark.skipif(
    not hasattr(torch, "npu") or not torch.npu.is_available(),
    reason="Mamba state index tests require an Ascend NPU",
)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(
    "state_shape,index_dtype,padding",
    [
        pytest.param(shape, index_dtype, padding, id=f"state_shape{shape_id}-index_dtype{dtype_id}-{padding}")
        for shape_id, (shape, paddings) in enumerate(
            [
                ((1, 1, STATE_IO_BLOCK_SIZE - 1), (13,)),
                ((1, 1, STATE_IO_BLOCK_SIZE), (0,)),
                ((1, 1, STATE_IO_BLOCK_SIZE + 1), (0, 13)),
                ((8, 128, 128), (0, 13)),
            ]
        )
        for dtype_id, index_dtype in enumerate((torch.int32, torch.int64))
        for padding in paddings
    ],
)
def test_gather_and_scatter_ssm_states(
    padding: int,
    index_dtype: torch.dtype,
    state_shape: tuple[int, ...],
) -> None:
    num_states = 5
    row_size = math.prod(state_shape)
    state_stride = row_size + padding
    storage_size = (num_states - 1) * state_stride + row_size
    inner_strides = []
    running_stride = 1
    for dim in reversed(state_shape):
        inner_strides.append(running_stride)
        running_stride *= dim
    inner_strides.reverse()

    storage = torch.full(
        (storage_size,),
        -1.0,
        dtype=torch.float32,
        device="npu",
    )
    state = torch.as_strided(
        storage,
        size=(num_states, *state_shape),
        stride=(state_stride, *inner_strides),
    )
    for state_idx in range(num_states):
        state[state_idx].fill_(state_idx + 0.25)

    indices = torch.tensor([3, 0, 2], dtype=index_dtype, device="npu")
    has_initial_state = torch.tensor([True, False, True], device="npu")

    gathered = gather_ssm_states(
        state,
        indices,
        has_initial_state,
        output_dtype=torch.bfloat16,
    )
    expected_gather = torch.stack([state[3], torch.zeros_like(state[0]), state[2]]).to(torch.bfloat16)
    torch.testing.assert_close(gathered, expected_gather, rtol=0, atol=0)

    source = (
        torch.arange(
            indices.numel() * row_size,
            dtype=torch.float32,
            device="npu",
        )
        .reshape(indices.numel(), *state_shape)
        .to(torch.bfloat16)
    )
    scatter_ssm_states_(state, indices, source)

    for source_idx, state_idx in enumerate((3, 0, 2)):
        torch.testing.assert_close(
            state[state_idx],
            source[source_idx].to(state.dtype),
            rtol=0,
            atol=0,
        )
    torch.testing.assert_close(
        state[1],
        torch.full_like(state[1], 1.25),
        rtol=0,
        atol=0,
    )

    if padding:
        storage_cpu = storage.cpu()
        for state_idx in range(num_states - 1):
            padding_start = state_idx * state_stride + row_size
            padding_end = (state_idx + 1) * state_stride
            torch.testing.assert_close(
                storage_cpu[padding_start:padding_end],
                torch.full((padding,), -1.0),
                rtol=0,
                atol=0,
            )


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_rejects_empty_state_cache() -> None:
    state = torch.empty((0, 8), dtype=torch.float32, device="npu")
    indices = torch.empty((0,), dtype=torch.int32, device="npu")
    has_initial_state = torch.empty((0,), dtype=torch.bool, device="npu")

    with pytest.raises(ValueError, match="at least one row"):
        gather_ssm_states(state, indices, has_initial_state)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_rejects_overlapping_state_rows() -> None:
    row_size = 8
    storage = torch.zeros((2 * row_size,), dtype=torch.float32, device="npu")
    state = torch.as_strided(
        storage,
        size=(2, row_size),
        stride=(row_size - 1, 1),
    )
    indices = torch.tensor([0], dtype=torch.int32, device="npu")
    has_initial_state = torch.tensor([True], device="npu")

    with pytest.raises(ValueError, match=r"stride\(0\)"):
        gather_ssm_states(state, indices, has_initial_state)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("ssm_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("padding", [0, 19])
def test_fused_gather_and_scatter_conv_ssm(ssm_dtype: torch.dtype, padding: int) -> None:
    num_slots, hist, c, v = 6, 6, 256, 2
    conv_row, ssm_row = hist * c, v * 128 * 128
    conv_stride, ssm_stride = conv_row + padding, ssm_row + padding
    conv_buf = torch.full(((num_slots - 1) * conv_stride + conv_row,), -7.0, dtype=torch.bfloat16, device="npu")
    ssm_buf = torch.full(((num_slots - 1) * ssm_stride + ssm_row,), -3.0, dtype=ssm_dtype, device="npu")
    conv_cache = torch.as_strided(conv_buf, size=(num_slots, hist, c), stride=(conv_stride, c, 1))
    ssm_cache = torch.as_strided(ssm_buf, size=(num_slots, v, 128, 128), stride=(ssm_stride, 16384, 128, 1))

    for i in range(num_slots):
        conv_cache[i, :3].fill_(i + 1.5)
        conv_cache[i, 3:].fill_(i + 20.0)
        ssm_cache[i].fill_(i + 0.5)
    conv_cache[0].fill_(9.0)
    ssm_cache[0].fill_(11.0)

    slots = torch.tensor([0, -1, num_slots, 2, 4], dtype=torch.int32, device="npu")
    warm = torch.tensor([True, True, True, False, True], dtype=torch.bool, device="npu")
    conv_ws = torch.full((slots.numel(), 3, c), 99.0, dtype=torch.bfloat16, device="npu")
    ssm_ws = torch.full((slots.numel(), v, 128, 128), 99.0, dtype=torch.float32, device="npu")

    fused_gather_conv_ssm(conv_cache[:, :3], ssm_cache, conv_ws, ssm_ws, slots, warm)
    for req_idx in (0, 1, 2, 3):
        torch.testing.assert_close(conv_ws[req_idx], torch.zeros_like(conv_ws[req_idx]), rtol=0, atol=0)
        torch.testing.assert_close(ssm_ws[req_idx], torch.zeros_like(ssm_ws[req_idx]), rtol=0, atol=0)
    torch.testing.assert_close(conv_ws[4], conv_cache[4, :3], rtol=0, atol=0)
    torch.testing.assert_close(ssm_ws[4], ssm_cache[4].float(), rtol=0, atol=0)

    for req_idx in range(slots.numel()):
        conv_ws[req_idx].fill_(req_idx + 3.25)
        ssm_ws[req_idx].fill_(req_idx + 4.5)
    fused_scatter_conv_ssm_(conv_cache[:, :3], ssm_cache, conv_ws, ssm_ws, slots)

    torch.testing.assert_close(conv_cache[0], torch.full_like(conv_cache[0], 9.0), rtol=0, atol=0)
    torch.testing.assert_close(ssm_cache[0], torch.full_like(ssm_cache[0], 11.0), rtol=0, atol=0)
    for req_idx, slot in ((3, 2), (4, 4)):
        torch.testing.assert_close(conv_cache[slot, :3], conv_ws[req_idx], rtol=0, atol=0)
        torch.testing.assert_close(
            conv_cache[slot, 3:], torch.full_like(conv_cache[slot, 3:], slot + 20.0), rtol=0, atol=0
        )
        torch.testing.assert_close(ssm_cache[slot], ssm_ws[req_idx].to(ssm_dtype), rtol=0, atol=0)
    for slot in (1, 3, 5):
        torch.testing.assert_close(
            conv_cache[slot, :3], torch.full_like(conv_cache[slot, :3], slot + 1.5), rtol=0, atol=0
        )
        torch.testing.assert_close(
            conv_cache[slot, 3:], torch.full_like(conv_cache[slot, 3:], slot + 20.0), rtol=0, atol=0
        )
        torch.testing.assert_close(ssm_cache[slot], torch.full_like(ssm_cache[slot], slot + 0.5), rtol=0, atol=0)

    if padding:
        c_cpu, s_cpu = conv_buf.cpu(), ssm_buf.cpu()
        for i in range(num_slots - 1):
            torch.testing.assert_close(
                c_cpu[i * conv_stride + conv_row : (i + 1) * conv_stride],
                torch.full((padding,), -7.0, dtype=torch.bfloat16),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                s_cpu[i * ssm_stride + ssm_row : (i + 1) * ssm_stride],
                torch.full((padding,), -3.0, dtype=ssm_dtype),
                rtol=0,
                atol=0,
            )
