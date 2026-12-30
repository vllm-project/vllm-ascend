# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Move split SFA cache rows between paged storage and owner-major wire planes."""

import torch
from vllm.triton_utils import triton

try:
    from triton.language.extra import tla
except ImportError:
    # TODO: Drop this capability check when all supported Triton versions
    # expose scalar UB addressing through the TLA frontend.
    tla = None


# A batch occupies 72 KiB of the 192 KiB A3 UB, leaving room for indices
# and a second payload while the preceding store is in flight.
_BATCH = 64


if tla is not None:

    @tla.jit(do_not_specialize=["rows", "live", "capacity", "main_page", "rope_page", "tiles", "tasks", "programs"])
    def _copy_split_kernel(
        main_ptr,
        rope_ptr,
        slots_ptr,
        wire_ptr,
        rows,
        live,
        capacity,
        main_page,
        rope_page,
        tiles,
        tasks,
        programs,
        BATCH: tla.constexpr,
        PACK: tla.constexpr,
        DENSE: tla.constexpr,
    ):
        """Stage each wire plane once, then issue row or run copies at exact slot addresses."""
        with tla.scope.vector():
            indices = tla.alloc((BATCH,), tla.int64 if PACK else tla.int32)
            main = tla.alloc((BATCH * 512,), tla.bfloat16)
            rope = tla.alloc((BATCH * 64,), tla.bfloat16)
            for task in range(tla.program_id(0), tasks, programs):
                owner = task // tiles
                start = (task % tiles) * BATCH
                count = tla.minimum(rows - start, BATCH)
                base = tla.cast(owner, tla.int64) * rows
                wire_main = base * 576 + tla.cast(start, tla.int64) * 512
                wire_rope = base * 576 + tla.cast(rows, tla.int64) * 512 + tla.cast(start, tla.int64) * 64
                src = tla.view(slots_ptr, (count,), offsets=(base + start,))
                tla.load_gm_to_ub(src, tla.subview(indices, (0,), (count,)))
                if PACK:
                    # Clear stale bytes for padding and for invalid addresses
                    # inside the live prefix before any cache DMA.
                    tla.fill(main, 0)
                    tla.fill(rope, 0)
                    n = tla.minimum(count, tla.maximum(live - start, 0))
                else:
                    n = count
                    tla.load_gm_to_ub(
                        tla.view(wire_ptr, (count * 512,), offsets=(wire_main,)),
                        tla.subview(main, (0,), (count * 512,)),
                    )
                    tla.load_gm_to_ub(
                        tla.view(wire_ptr, (count * 64,), offsets=(wire_rope,)),
                        tla.subview(rope, (0,), (count * 64,)),
                    )

                # Three pairs only choose the loop. Never assume that unseen
                # interior slots are valid, consecutive, or even in order.
                merge = False
                if n > 2:
                    left = tla.load_scalar(tla.subview(indices, (0,), (1,)))
                    second = tla.load_scalar(tla.subview(indices, (1,), (1,)))
                    mid = n >> 1
                    prev = tla.load_scalar(tla.subview(indices, (mid - 1,), (1,)))
                    center = tla.load_scalar(tla.subview(indices, (mid,), (1,)))
                    penult = tla.load_scalar(tla.subview(indices, (n - 2,), (1,)))
                    right = tla.load_scalar(tla.subview(indices, (n - 1,), (1,)))
                    merge = (left + 1 == second) | (prev + 1 == center) | (penult + 1 == right)
                if merge:
                    begin = start * 0
                    first = tla.load_scalar(tla.subview(indices, (0,), (1,)))
                    for i in range(1, n + 1):
                        pos = tla.minimum(i, n - 1)
                        slot = tla.load_scalar(tla.subview(indices, (pos,), (1,)))
                        valid = (first >= 0) & (first < capacity)
                        length = i - begin
                        adjacent = valid & (slot >= 0) & (slot < capacity) & (slot == first + length)
                        if not DENSE:
                            adjacent = adjacent & ((slot & 127) != 0)
                        if (i == n) | (~adjacent):
                            if valid:
                                if DENSE:
                                    main_offset = tla.cast(first, tla.int64) * 512
                                    rope_offset = tla.cast(first, tla.int64) * 64
                                else:
                                    page = tla.cast(first >> 7, tla.int64)
                                    main_offset = page * main_page + (first & 127) * 512
                                    rope_offset = page * rope_page + (first & 127) * 64
                                field_main = tla.view(main_ptr, (length * 512,), offsets=(main_offset,))
                                field_rope = tla.view(rope_ptr, (length * 64,), offsets=(rope_offset,))
                                ub_main = tla.subview(main, (begin * 512,), (length * 512,))
                                ub_rope = tla.subview(rope, (begin * 64,), (length * 64,))
                                if PACK:
                                    tla.load_gm_to_ub(field_main, ub_main)
                                    tla.load_gm_to_ub(field_rope, ub_rope)
                                else:
                                    tla.store_ub_to_gm(ub_main, field_main)
                                    tla.store_ub_to_gm(ub_rope, field_rope)
                            begin = i
                            first = slot
                else:
                    # Independent fixed-size transfers avoid dynamic DMA
                    # lengths and loop-carried dependencies for sparse hits.
                    for j in range(0, n):
                        index = tla.load_scalar(tla.subview(indices, (j,), (1,)))
                        if (index >= 0) & (index < capacity):
                            if DENSE:
                                main_row = tla.cast(index, tla.int64) * 512
                                rope_row = tla.cast(index, tla.int64) * 64
                            else:
                                block = tla.cast(index >> 7, tla.int64)
                                main_row = block * main_page + (index & 127) * 512
                                rope_row = block * rope_page + (index & 127) * 64
                            row_main = tla.view(main_ptr, (512,), offsets=(main_row,))
                            row_rope = tla.view(rope_ptr, (64,), offsets=(rope_row,))
                            buf_main = tla.subview(main, (j * 512,), (512,))
                            buf_rope = tla.subview(rope, (j * 64,), (64,))
                            if PACK:
                                tla.load_gm_to_ub(row_main, buf_main)
                                tla.load_gm_to_ub(row_rope, buf_rope)
                            else:
                                tla.store_ub_to_gm(buf_main, row_main)
                                tla.store_ub_to_gm(buf_rope, row_rope)
                if PACK:
                    tla.store_ub_to_gm(
                        tla.subview(main, (0,), (count * 512,)),
                        tla.view(wire_ptr, (count * 512,), offsets=(wire_main,)),
                    )
                    tla.store_ub_to_gm(
                        tla.subview(rope, (0,), (count * 64,)),
                        tla.view(wire_ptr, (count * 64,), offsets=(wire_rope,)),
                    )


def try_copy_split(
    fields: tuple[torch.Tensor, ...],
    slots: torch.Tensor,
    wire: torch.Tensor,
    pack: bool,
    owners: int,
    live: int | None,
    cores: int,
) -> bool:
    """Copy validated 512+64 planes with dense rows, declining before any writes otherwise."""
    if (
        tla is None
        or wire.dtype not in (torch.bfloat16, torch.float16)
        or any(
            x.stride(1) != x.shape[-1] or x.stride(0) < 128 * x.shape[-1] or x.stride(0) % 16 or x.data_ptr() % 32
            for x in fields
        )
    ):
        return False
    main, rope = fields
    rows = slots.numel() // owners
    tiles = triton.cdiv(rows, _BATCH)
    tasks = tiles * owners
    programs = min(cores, tasks)
    # Both formats are moved as raw 16-bit words. Only zero is synthesized.
    if wire.dtype == torch.float16:
        main, rope, wire = main.view(torch.bfloat16), rope.view(torch.bfloat16), wire.view(torch.bfloat16)
    _copy_split_kernel[(programs,)](
        main,
        rope,
        slots,
        wire,
        rows,
        rows if live is None else live,
        main.shape[0] * 128,
        main.stride(0),
        rope.stride(0),
        tiles,
        tasks,
        programs,
        _BATCH,
        pack,
        main.is_contiguous() and rope.is_contiguous(),
    )
    return True
