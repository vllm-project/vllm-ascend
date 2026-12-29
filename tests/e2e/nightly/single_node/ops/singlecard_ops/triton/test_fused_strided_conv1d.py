# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from itertools import accumulate

import pytest
import torch

pytest.importorskip("torch_npu")

from vllm_ascend.ops.triton.gdn.fused_strided_conv1d import HAS_SLICE_OPS, fused_strided_conv1d  # noqa: E402


@pytest.mark.parametrize(
    "lengths,slots,capacity",
    [
        pytest.param([4, 4], [2, 1], 8, id="uniform-spec4"),
        pytest.param([1, 3, 2, 4], [3, 1, 4, 2], 10, id="ragged"),
        pytest.param([4, 2, 0], [1, 0, 2], 12, id="graph-padding"),
    ],
)
def test_fused_strided_conv1d(lengths, slots, capacity):
    if not torch.npu.is_available() or not HAS_SLICE_OPS:
        pytest.skip("requires an Ascend NPU with CANN register slices")

    channels, z_width = 8192, 4096  # Qwen4 TP1
    generator = torch.Generator().manual_seed(419)

    def samples(*shape):
        # Dyadic samples keep the four products and their sum exact in FP32.
        return torch.randint(-16, 17, shape, generator=generator).bfloat16() / 8

    packed = samples(capacity, channels + z_width)
    weights = samples(4, channels)
    state = samples(max(slots) + 1, 6, channels)
    state[0].fill_(31)
    expected_state = state.clone()
    expected = torch.zeros(capacity, channels)
    starts = list(accumulate(lengths, initial=0))
    for slot, begin, end in zip(slots, starts, starts[1:]):
        if slot > 0 and begin < end:
            history = torch.cat((state[slot, :3], packed[begin:end, :channels]))
            windows = history.float().unfold(0, 4, 1)
            expected[begin:end] = torch.nn.functional.silu((windows * weights.T.float()).sum(-1))
            expected_state[slot, : end - begin + 2] = history[1:]

    # Slice after transfer so the kernel receives the packed projection's row stride.
    qkv = packed.to("npu")[:, :channels]
    device_state = state.to("npu")
    scratch = torch.full((1, capacity, 32, 128), 19, dtype=torch.bfloat16, device="npu")
    out = fused_strided_conv1d(
        qkv,
        device_state,
        weights.to("npu"),
        torch.tensor(slots, dtype=torch.int32, device="npu"),
        torch.tensor(starts, dtype=torch.int32, device="npu"),
        scratch,
        window=4,
        silu=True,
    )
    # One BF16 spacing covers the FP32 SiLU approximation and final rounding.
    # Zero absolute tolerance also requires exact zeros for slot 0 and the graph tail.
    torch.testing.assert_close(out.cpu().float(), expected, rtol=2**-7, atol=0)
    torch.testing.assert_close(device_state.cpu(), expected_state, rtol=0, atol=0)
    scratch = scratch.cpu()
    assert (scratch[:, : starts[-1]] == 19).all()
    assert (scratch[:, starts[-1] :] == 0).all()
