# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import LaunchSpec, TritonWarmupTensor
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel

DSA_SLOT_BLOCK_SIZES = (8, 16, 32, 64, 128, 256)
_TILE_SIZE = 64


@triton.jit(do_not_specialize=["num_slots"])
def _format_dsa_slots_kernel(slots_ptr, pairs_ptr, num_slots, BLOCK_SHIFT: tl.constexpr, TILE_SIZE: tl.constexpr):
    tile = tl.program_id(0)
    offsets = tile * TILE_SIZE + tl.arange(0, TILE_SIZE)
    slots = tl.load(slots_ptr + offsets, offsets < num_slots, other=-1)

    block_ids = (slots >> BLOCK_SHIFT).to(tl.int32)
    block_offsets = slots.to(tl.int32) & ((1 << BLOCK_SHIFT) - 1)
    if slots.dtype == tl.int64:
        # Compare the high word so the int64 path uses a vector int32 predicate.
        valid_slots = (slots >> 32).to(tl.int32) >= 0
    else:
        valid_slots = slots >= 0
    pairs = tl.interleave(tl.where(valid_slots, block_ids, -1), tl.where(valid_slots, block_offsets, -1))

    output_offsets = tile * (2 * TILE_SIZE) + tl.arange(0, 2 * TILE_SIZE)
    tl.store(pairs_ptr + output_offsets, pairs, output_offsets < 2 * num_slots)


class FormatDsaSlotsKernel(AscendTritonJitKernel["FormatDsaSlotsKernel.CompileKey"]):
    kernel = _format_dsa_slots_kernel

    @dataclass(frozen=True)
    class CompileKey:
        block_size: int
        dtype: torch.dtype
        aligned: bool

    def dispatch(self, block_size: int, dtype: torch.dtype, aligned: bool) -> "FormatDsaSlotsKernel.CompileKey":
        return self.CompileKey(block_size, dtype, aligned)

    def get_warmup_keys(self, block_size: int) -> list["FormatDsaSlotsKernel.CompileKey"]:
        if block_size not in DSA_SLOT_BLOCK_SIZES:
            return []
        # Contiguous views can start at an unaligned storage offset.
        return [
            self.dispatch(block_size, dtype, aligned)
            for dtype in (torch.int32, torch.int64)
            for aligned in (True, False)
        ]

    def warmup_inputs(self, compile_key: "FormatDsaSlotsKernel.CompileKey") -> dict[str, Any]:
        return {
            "slots": TritonWarmupTensor(compile_key.dtype, aligned=compile_key.aligned),
            "pairs": TritonWarmupTensor(torch.int32, shape=(1, 2)),
            "num_slots": 1,
            "block_size": compile_key.block_size,
        }

    @kernel_launcher
    def __call__(self, slots: torch.Tensor, pairs: torch.Tensor, num_slots: int, block_size: int) -> LaunchSpec:
        return (triton.cdiv(num_slots, _TILE_SIZE),), {
            "BLOCK_SHIFT": block_size.bit_length() - 1,
            "TILE_SIZE": _TILE_SIZE,
        }


DSA_SLOT_FORMAT_KERNEL = FormatDsaSlotsKernel()


def format_dsa_slots(slots: torch.Tensor, block_size: int) -> torch.Tensor:
    """Pack contiguous NPU int32/int64 slots using a power-of-two block size."""
    num_slots = slots.numel()
    pairs = slots.new_empty((num_slots, 2), dtype=torch.int32)
    if num_slots:
        DSA_SLOT_FORMAT_KERNEL(slots, pairs, num_slots, block_size)
    return pairs
