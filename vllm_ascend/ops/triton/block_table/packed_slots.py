# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.triton_utils import tl, triton


@triton.jit
def _store_packed(coordinates, flat, tokens, slot_ids, positions, page_shift, compressed, mask):
    complete = ((slot_ids & 1) == 1) & ((positions & 1) == 1)
    valid = (slot_ids >= 0) & ((compressed == 0) | complete)
    physical = slot_ids >> compressed
    page = physical >> page_shift
    row = physical - (page << page_shift)
    tl.store(flat + tokens, tl.where(valid, physical, -1).to(flat.dtype.element_ty), mask=mask)
    tl.store(coordinates + tokens * 2, tl.where(valid, page, -1), mask=mask)
    tl.store(coordinates + tokens * 2 + 1, tl.where(valid, row, -1), mask=mask)
