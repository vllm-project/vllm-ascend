# SPDX-License-Identifier: Apache-2.0
"""ModelSlim MXFP4 packing for local and distributed Qwen routed experts."""

import torch
from vllm.triton_utils import tl, triton

from .mxfp4 import _mxfp4_grid, _pack_mxfp4_values
from .qsa_layout import MX_GROUP_SIZE, MX_SCALE_PACK_SIZE, MXFP4_VALUES_PER_BYTE

_CHANNELS = tl.constexpr(MX_GROUP_SIZE)
_VALUES_PER_BYTE = tl.constexpr(MXFP4_VALUES_PER_BYTE)


@triton.jit(do_not_specialize=("rows",))
def _pack_moe_rows(
    x,
    packed,
    scales,
    group_list,
    rows,
    WIDTH: tl.constexpr,
    EXPERTS: tl.constexpr,
    CUMULATIVE: tl.constexpr,
):
    # EP buffers have capacity for more rows than GMM1 wrote. Read the live
    # count on device so a captured graph can replay with different routing.
    if EXPERTS:
        if CUMULATIVE:
            valid = tl.load(group_list + EXPERTS - 1).to(tl.int32)
        else:
            ids = tl.arange(0, triton.next_power_of_2(EXPERTS))
            valid = tl.sum(tl.load(group_list + ids, ids < EXPERTS, other=0).to(tl.int32), axis=0)
        rows = tl.minimum(rows, valid)

    GROUPS: tl.constexpr = WIDTH // _CHANNELS
    PADDED: tl.constexpr = triton.next_power_of_2(GROUPS)
    PAIRS: tl.constexpr = _CHANNELS // _VALUES_PER_BYTE
    stride: tl.constexpr = WIDTH * 2 if EXPERTS else WIDTH
    cols = tl.arange(0, PADDED * _CHANNELS)
    groups = tl.arange(0, PADDED)
    pairs = groups[:, None] * PAIRS + tl.arange(0, PAIRS)[None, :]
    for idx in range(tl.program_id(0), rows, tl.num_programs(0)):
        row = idx.to(tl.int64)
        src = x + row * stride + cols
        values = tl.load(src, cols < WIDTH, other=0).to(tl.float32)
        if EXPERTS:
            up = tl.load(src + WIDTH, cols < WIDTH, other=0).to(tl.float32)
            # Match the BF16 SiLU and multiply boundaries of the EP reference.
            silu = tl.div_rn(values, 1.0 + tl.exp(-values)).to(tl.bfloat16).to(tl.float32)
            values = (silu * up).to(tl.bfloat16).to(tl.float32)
        even, odd = tl.split(tl.reshape(values, (PADDED, PAIRS, _VALUES_PER_BYTE)))
        data, exponents = _pack_mxfp4_values(even, odd, tl.bfloat16, True)
        tl.store(packed + row * (WIDTH // _VALUES_PER_BYTE) + pairs, data, groups[:, None] < GROUPS)
        tl.store(scales + row * GROUPS + groups, exponents, groups < GROUPS)


def pack_activation(
    x: torch.Tensor, group_list: torch.Tensor | None = None, group_list_type: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack BF16 rows, or apply SwiGLU to valid EP Gate/Up rows before packing."""
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError(f"Expected a BF16 activation matrix, got {x.shape} {x.dtype}")
    rows, width = x.shape
    experts = 0
    if group_list is not None:
        experts = group_list.numel()
        if not experts or group_list_type not in (0, 1) or width % 2:
            raise ValueError("Expected Gate/Up pairs and cumulative or per-expert token counts")
        width //= 2
    if not width or width % (MX_GROUP_SIZE * MX_SCALE_PACK_SIZE):
        raise ValueError("MXFP4 expert width must contain complete pairs of scale groups")
    packed = x.new_empty((rows, width // MXFP4_VALUES_PER_BYTE), dtype=torch.uint8)
    scales = x.new_empty((rows, width // MX_GROUP_SIZE // MX_SCALE_PACK_SIZE, MX_SCALE_PACK_SIZE), dtype=torch.uint8)
    if rows:
        _pack_moe_rows[_mxfp4_grid(rows)](
            x.contiguous(),
            packed,
            scales,
            group_list,
            rows,
            WIDTH=width,
            EXPERTS=experts,
            CUMULATIVE=group_list_type == 0,
        )
    return packed, scales
