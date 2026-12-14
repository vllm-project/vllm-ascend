# SPDX-License-Identifier: Apache-2.0
"""Bit-preserving transpose for FC3 expert descriptors. Applying twice is the inverse."""

import torch
import torch_npu
from vllm.triton_utils import tl, triton


@triton.jit
def _swap4(x, y, half_rows: tl.constexpr, half_cols: tl.constexpr, B: tl.constexpr):
    program = tl.program_id(0)
    r = (program // (half_cols // B)) * B + tl.arange(0, B)
    c = (program % (half_cols // B)) * B + tl.arange(0, B)
    p = r[:, None] * 2 * half_cols + c[None, :]
    even = tl.load(x + p).to(tl.int32)
    odd = tl.load(x + p + half_cols).to(tl.int32)
    first = (even & 15) | ((odd & 15) << 4)
    second = ((even >> 4) & 15) | (odd & 240)
    q = c[:, None] * 2 * half_rows + r[None, :]
    tl.store(y + q, tl.trans(first).to(tl.int8))
    tl.store(y + q + half_rows, tl.trans(second).to(tl.int8))


def swap4(t):
    x = torch_npu.npu_format_cast(t, 2).contiguous()
    rows, n = x.shape
    assert rows % 64 == 0 and n % 32 == 0 and x.dtype == torch.int8
    y = torch.empty((2 * n, rows // 2), device=x.device, dtype=x.dtype)
    _swap4[(rows * n // 2048,)](x, y, rows // 2, n, 32)
    return torch_npu.npu_format_cast(y, 29)


def swap8(t):
    return torch_npu.npu_format_cast(torch_npu.npu_format_cast(t, 2).T.contiguous(), 29)


def convert(layer, w):
    # Called once per layer during the startup profile after static placement.
    # Replace one tensor at a time. No permanent copy of any expert.
    for items, swap in (
        (w.w1, swap4),
        (w.w2, swap4),
        (w.shared_w1, swap8),
        (w.shared_w2, swap8),
    ):
        for i in range(len(items)):
            # The shared tensor is also held in _megamoe_shared_parts.
            # Preserve tensor identity so its original storage can be released.
            t = items[i]
            t.data = swap(t)
    layer._m31_tpacked = True


def native_weights(w, kwargs):
    # Verification and unsupported CANN calls only. The active path returns earlier.
    kwargs["shared_l1_weights"] = [swap8(t) for t in w.shared_w1]
    kwargs["shared_l2_weights"] = [swap8(t) for t in w.shared_w2]
    return [swap4(t) for t in w.w1], [swap4(t) for t in w.w2]
