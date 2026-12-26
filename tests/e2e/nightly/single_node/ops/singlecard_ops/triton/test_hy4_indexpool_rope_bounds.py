# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.hy_v4_flash.indexpool_rope import apply_indexpool_rope_factors

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


def _groups(segments):
    # Each segment contains the cached length and the number of new tokens.
    indices = []
    start = history = 0
    for context, size in segments:
        past = context % 4
        for i in range((past + size) // 4):
            if i == 0 and past:
                history += 1
                indices.append(-history)
            else:
                indices.append(start + 4 * i - past)
        start += size
    return indices


_MIXED = [(15, 4130), (3052, 82), (15, 3029), (15, 2567), (15, 3233)] + [(0, 15)] * 5
_CASES = [
    _groups(_MIXED),
    _groups([_MIXED[i] for i in (4, 5, 6, 1, 7, 8, 0, 9, 3, 2)]),
    [-1],
    [-1, 0, 4480, 13115, -2],
    [-1, -2, -3, -4],
    [0, 1, 8, 32],
    *[([-1, 1, 4480, 0] * ((n + 3) // 4))[:n] for n in (31, 32, 33, 127, 128, 129, 4096, 32769)],
]


@pytest.mark.parametrize("indices", _CASES)
@pytest.mark.parametrize("mode", ["bf16", "fp32", "norm"])
@torch.inference_mode()
def test_rotate_mixed_groups(indices, mode):
    rng = torch.Generator().manual_seed(27484)
    n = len(indices)
    x = torch.randn(n, 128, generator=rng)
    if mode == "bf16":
        x = x.bfloat16()
    mapping = torch.tensor(indices, dtype=torch.int32)
    current = max(1, max(indices) + 1)
    past = max(0, -min(indices))
    angles = torch.randn(current + past, 32, generator=rng)
    # Place history in reverse order so Python negative indexing selects it.
    cos, sin = angles.cos(), angles.sin()
    factors = (cos[:current].npu(), sin[:current].npu())
    history = (cos[current:].flip(0).npu(), sin[current:].flip(0).npu()) if past else None
    norm = None
    ref = x.float()
    if mode == "norm":
        weight = torch.rand(128, generator=rng)
        inverse = torch.rand(n, generator=rng)
        norm = (weight.npu(), inverse.npu())
        ref = (ref * inverse[:, None] * weight).bfloat16().float()
    even, odd = ref[:, 64::2], ref[:, 65::2]
    c, s = cos[mapping.long()], sin[mapping.long()]
    expected = torch.cat([ref[:, :64], even * c - odd * s, odd * c + even * s], dim=1)
    actual = apply_indexpool_rope_factors(
        x.npu(), factors, group_map=mapping.npu(), history_factors=history, normalization=norm
    )
    expected = expected if mode == "fp32" else expected.bfloat16()
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
