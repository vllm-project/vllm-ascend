# SPDX-License-Identifier: Apache-2.0
"""Decode adapter for the single-tile segment-parallel kernel at PR #23 (0247fd4)."""

import torch
import triton
import triton.language as tl


@triton.jit
def _write_controls(ring, packed, B: tl.constexpr, T: tl.constexpr, BLOCKS: tl.constexpr, V: tl.constexpr):
    i = tl.arange(0, V)
    live = i < B
    start = tl.load(ring + i, mask=live, other=0)
    block = tl.load(ring + 4 * B + i, mask=live, other=0)
    used = tl.load(ring + B + i, mask=live, other=0)
    used = tl.where((block > 0) & (block < BLOCKS), used, 0)
    base = tl.load(ring + 3 * B + i, mask=live, other=0)
    end = tl.load(ring + 3 * B + i + 1, mask=i + 1 < B, other=T)
    parity = start % 2
    tl.store(packed + i, base, mask=live)
    tl.store(packed + B + i, used, mask=live)
    tl.store(packed + 2 * B + i, start, mask=live)
    tl.store(packed + 3 * B + i, (parity + used) // 2, mask=live)
    tl.store(packed + 4 * B + i, base, mask=live)
    tl.store(packed + 5 * B + i, end - base, mask=live)
    tl.store(packed + 6 * B + i, ((parity != 0) & (used > 0)).to(tl.int32), mask=live)


class PreparedSP:
    def __init__(self, x, state, ring):
        from flashinfer.catlass_dsl.compressor.mega_compressor import kernels

        b = ring.shape[1]
        t = x.shape[0]
        if t != 256 or b != 64:
            raise ValueError("only tested with T256, B64")
        self.k = kernels
        plan = kernels._plan(x, state, 2, ring[4], list(range(0, t + 1, 4)), None, None)
        self.plan = {**plan, "ent": list(plan["ent"])}
        ent = self.plan["ent"]
        assert ent[11] and ent[0] == 1 and ent[1] == 32
        # One segment per vector core. The tail is a permutation for scheduling.
        # Keep that schedule stable and fill request-dependent words on the device.
        ent[9] = torch.tensor(ent[5], dtype=torch.int32, device=x.device)
        self.meta = ent[9]

    def run(self, x, wkv, wgate, state, gamma, ring, eps):
        b = ring.shape[1]
        _write_controls[(1,)](ring, self.meta, b, x.shape[0], state.shape[0], triton.next_power_of_2(b))
        out = x.new_empty((x.shape[0], 512))
        plan = {**self.plan, "table_dev": ring[4]}
        self.k._launch(self.k._desc(x, wkv, wgate, state, gamma, out, plan, eps=eps))
        return out
