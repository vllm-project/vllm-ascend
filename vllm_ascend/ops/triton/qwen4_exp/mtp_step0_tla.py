# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""A3 TLA DMA specialization for the validated BF16 Step 0 inputs in hc.py."""

from vllm.triton_utils import tl

tla = tl.extra.tla


@tla.jit
def _gather_step0_kernel(x, a, w, idx, xo, ao, wo):
    dst = tla.program_id(0)
    with tla.scope.vector():
        src = tla.load_scalar(tla.view(idx, (1,), offsets=(dst,)))
        xu = tla.alloc((8192,), tl.bfloat16)
        au = tla.alloc((2048,), tl.bfloat16)
        # Reserve 32 UB bytes for the 8-byte injection load. Copy only the valid elements.
        wu = tla.alloc((16,), tl.bfloat16)
        weights = tla.subview(wu, (0,), (4,))
        tla.load_gm_to_ub(tla.view(x, (8192,), offsets=(src * 8192,)), xu)
        tla.load_gm_to_ub(tla.view(a, (2048,), offsets=(src * 2048,)), au)
        tla.load_gm_to_ub(tla.view(w, (4,), offsets=(src * 4,)), weights)
        tla.store_ub_to_gm(xu, tla.view(xo, (8192,), offsets=(dst * 8192,)))
        tla.store_ub_to_gm(au, tla.view(ao, (2048,), offsets=(dst * 2048,)))
        tla.store_ub_to_gm(weights, tla.view(wo, (4,), offsets=(dst * 4,)))
