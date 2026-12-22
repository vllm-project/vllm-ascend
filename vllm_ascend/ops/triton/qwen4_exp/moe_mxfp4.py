# SPDX-License-Identifier: Apache-2.0
"""ModelSlim MXFP4 packing for local and distributed Qwen routed experts."""

import torch
from vllm.triton_utils import tl, triton

from .mxfp4 import _mxfp4_grid, _pack_mxfp4_values
from .qsa_layout import MX_GROUP_SIZE, MX_SCALE_PACK_SIZE, MXFP4_VALUES_PER_BYTE

_CHANNELS = tl.constexpr(MX_GROUP_SIZE)
_VALUES_PER_BYTE = tl.constexpr(MXFP4_VALUES_PER_BYTE)
_PAIRS_PER_GROUP = tl.constexpr(MX_GROUP_SIZE // MXFP4_VALUES_PER_BYTE)
_GROUPS_PER_TILE = 256  # 16 KiB of contiguous BF16 inputs on Ascend 950.


@triton.jit(do_not_specialize=("num_groups",))
def _pack_moe_input(words, packed, scales, num_groups, BLOCK: tl.constexpr):
    # Every row contains whole MX groups, so a tile can cross row boundaries.
    BF16_BITS: tl.constexpr = 16
    PAIRS: tl.constexpr = BLOCK * _PAIRS_PER_GROUP
    pairs = tl.arange(0, PAIRS)
    groups = tl.arange(0, BLOCK)
    for tile in range(tl.program_id(0), tl.cdiv(num_groups, BLOCK), tl.num_programs(0)):
        start = tile.to(tl.int64) * BLOCK
        remaining = num_groups - start
        offsets = start * _PAIRS_PER_GROUP + pairs
        mask = pairs < remaining * _PAIRS_PER_GROUP
        values = tl.load(words + offsets, mask, other=0)
        values = tl.reshape(values, (BLOCK, _PAIRS_PER_GROUP))
        # Each output byte uses adjacent BF16 values. Reconstruct their FP32
        # bit patterns directly from the low and high halves of one input word.
        even = (values << BF16_BITS).to(tl.float32, bitcast=True)
        odd = (values & (-1 << BF16_BITS)).to(tl.float32, bitcast=True)
        data, exponents = _pack_mxfp4_values(even, odd, tl.bfloat16, True)
        tl.store(packed + offsets, tl.reshape(data, (PAIRS,)), mask)
        tl.store(scales + start + groups, exponents, groups < remaining)


@triton.jit(do_not_specialize=("rows",))
def _pack_moe_swiglu(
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
    if CUMULATIVE:
        valid = tl.load(group_list + EXPERTS - 1).to(tl.int32)
    else:
        ids = tl.arange(0, triton.next_power_of_2(EXPERTS))
        valid = tl.sum(tl.load(group_list + ids, ids < EXPERTS, other=0).to(tl.int32), axis=0)
    rows = tl.minimum(rows, valid)

    GROUPS: tl.constexpr = WIDTH // _CHANNELS
    PADDED: tl.constexpr = triton.next_power_of_2(GROUPS)
    cols = tl.arange(0, PADDED * _CHANNELS)
    groups = tl.arange(0, PADDED)
    pairs = groups[:, None] * _PAIRS_PER_GROUP + tl.arange(0, _PAIRS_PER_GROUP)[None, :]
    for idx in range(tl.program_id(0), rows, tl.num_programs(0)):
        row = idx.to(tl.int64)
        src = x + row * (2 * WIDTH) + cols
        gate = tl.load(src, cols < WIDTH, other=0).to(tl.float32)
        up = tl.load(src + WIDTH, cols < WIDTH, other=0).to(tl.float32)
        # Match the BF16 SiLU and multiply boundaries of the EP reference.
        silu = tl.div_rn(gate, 1.0 + tl.exp(-gate)).to(tl.bfloat16).to(tl.float32)
        values = (silu * up).to(tl.bfloat16).to(tl.float32)
        even, odd = tl.split(tl.reshape(values, (PADDED, _PAIRS_PER_GROUP, _VALUES_PER_BYTE)))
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
        if not experts or group_list_type not in (0, 1) or width % 2 or group_list.ndim != 1:
            raise ValueError("Expected Gate/Up pairs and cumulative or per-expert token counts")
        if group_list.device != x.device or group_list.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expert counts must be int32 or int64 on the activation device")
        width //= 2
    if not width or width % (MX_GROUP_SIZE * MX_SCALE_PACK_SIZE):
        raise ValueError("MXFP4 expert width must contain complete pairs of scale groups")
    packed = x.new_empty((rows, width // MXFP4_VALUES_PER_BYTE), dtype=torch.uint8)
    scales = x.new_empty((rows, width // MX_GROUP_SIZE // MX_SCALE_PACK_SIZE, MX_SCALE_PACK_SIZE), dtype=torch.uint8)
    if not rows:
        return packed, scales
    if group_list is None:
        values = x.contiguous().view(-1)
        if values.storage_offset() % MXFP4_VALUES_PER_BYTE:
            values = values.clone()
        num_groups = rows * (width // MX_GROUP_SIZE)
        tiles = triton.cdiv(num_groups, _GROUPS_PER_TILE)
        _pack_moe_input[_mxfp4_grid(tiles)](
            values.view(torch.int32), packed, scales, num_groups, BLOCK=_GROUPS_PER_TILE
        )
    else:
        _pack_moe_swiglu[_mxfp4_grid(rows)](
            x.contiguous(),
            packed,
            scales,
            group_list.contiguous(),
            rows,
            WIDTH=width,
            EXPERTS=experts,
            CUMULATIVE=group_list_type == 0,
        )
    return packed, scales
