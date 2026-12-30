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
    ):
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

                if n > 0:
                    # Coalesce only verified runs. Even an interior swap or a
                    # physical page gap must split an otherwise dense batch.
                    begin = start * 0
                    first = tla.load_scalar(tla.subview(indices, (0,), (1,)))
                    for i in range(1, n + 1):
                        pos = tla.minimum(i, n - 1)
                        slot = tla.load_scalar(tla.subview(indices, (pos,), (1,)))
                        valid = (first >= 0) & (first < capacity)
                        length = i - begin
                        adjacent = valid & (slot >= 0) & (slot < capacity) & (slot == first + length)
                        if (i == n) | (~adjacent) | ((slot & 127) == 0):
                            if valid:
                                page = tla.cast(first >> 7, tla.int64)
                                row = first & 127
                                src_main = tla.view(main_ptr, (length * 512,), offsets=(page * main_page + row * 512,))
                                src_rope = tla.view(rope_ptr, (length * 64,), offsets=(page * rope_page + row * 64,))
                                ub_main = tla.subview(main, (begin * 512,), (length * 512,))
                                ub_rope = tla.subview(rope, (begin * 64,), (length * 64,))
                                if PACK:
                                    tla.load_gm_to_ub(src_main, ub_main)
                                    tla.load_gm_to_ub(src_rope, ub_rope)
                                else:
                                    tla.store_ub_to_gm(ub_main, src_main)
                                    tla.store_ub_to_gm(ub_rope, src_rope)
                            begin = i
                            first = slot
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
    )
    return True
