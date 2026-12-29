# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from itertools import accumulate

import pytest
import torch

pytest.importorskip("torch_npu")

from vllm_ascend.ops.triton.gdn.fused_strided_conv1d import HAS_SLICE_OPS, fused_strided_conv1d  # noqa: E402

_CASES = [
    pytest.param([4, 4], [2, 1], 8, id="uniform-spec4"),
    pytest.param([1, 3, 2, 4], [3, 1, 4, 2], 10, id="ragged"),
    pytest.param([4, 2, 0], [1, 0, 2], 12, id="graph-padding"),
]


@pytest.mark.parametrize("lengths,slots,capacity", _CASES)
def test_fused_strided_conv1d(lengths, slots, capacity):
    if not torch.npu.is_available() or not HAS_SLICE_OPS:
        pytest.skip("requires an Ascend NPU with CANN register slices")

    channels, z_width = 8192, 4096  # Qwen4 TP1
    gen = torch.Generator().manual_seed(419)

    def sample(*shape):
        return torch.randint(-16, 17, shape, generator=gen).bfloat16() / 8

    packed, weights = sample(capacity, channels + z_width), sample(4, channels)
    state = sample(max(slots) + 1, 6, channels)
    state[0].fill_(31)
    expected_state, expected = state.clone(), torch.zeros(capacity, channels)
    starts = list(accumulate(lengths, initial=0))
    for slot, begin, end in zip(slots, starts, starts[1:]):
        if slot > 0 and begin < end:
            hist = torch.cat((state[slot, :3], packed[begin:end, :channels]))
            expected[begin:end] = torch.nn.functional.silu((hist.float().unfold(0, 4, 1) * weights.T.float()).sum(-1))
            expected_state[slot, : end - begin + 2] = hist[1:]

    qkv, device_state = packed.to("npu")[:, :channels], state.to("npu")
    scratch = torch.full((1, capacity, 32, 128), 19, dtype=torch.bfloat16, device="npu")
    slots_t = torch.tensor(slots, dtype=torch.int32, device="npu")
    starts_t = torch.tensor(starts, dtype=torch.int32, device="npu")
    out = fused_strided_conv1d(qkv, device_state, weights.to("npu"), slots_t, starts_t, scratch, window=4, silu=True)
    torch.testing.assert_close(out.cpu().float(), expected, rtol=2**-7, atol=0)
    torch.testing.assert_close(device_state.cpu(), expected_state, rtol=0, atol=0)
    scratch_cpu = scratch.cpu()
    assert (scratch_cpu[:, : starts[-1]] == 19).all() and (scratch_cpu[:, starts[-1] :] == 0).all()
