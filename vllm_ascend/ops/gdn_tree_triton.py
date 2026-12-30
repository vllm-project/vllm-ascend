# SPDX-License-Identifier: Apache-2.0
"""GDN tree recurrence. Resolve the parent column against this group's pages in the kernel."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend import _build_info  # type: ignore


@triton.jit(do_not_specialize=["B"])
def recurrent_gated_delta_rule_tree_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    state_ptr,
    out_ptr,
    offsets,
    pages,
    columns,
    page_stride,
    slots,
    scale,
    NK,
    DK,
    NV,
    DV,
    PAGE_STRIDE,
    GQA,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
    B,
):
    pid_v = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)
    head64 = head.to(tl.int64)
    khead = head // GQA

    seq_start = tl.load(offsets + batch)
    T = tl.load(offsets + batch + 1) - seq_start
    table = pages + batch * page_stride
    parent = columns + batch * slots

    v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    k_offs = tl.arange(0, BLOCK_K)
    m_v = v_offs < DV
    m_k = k_offs < DK
    v_offs64 = v_offs.to(tl.int64)
    k_offs64 = k_offs.to(tl.int64)
    page_in = head64 * (DV * DK) + v_offs64[:, None] * DK + k_offs64[None, :]

    # Root token's initial state page
    if T > 0:
        init0 = tl.load(table + tl.load(parent))
        state = tl.load(
            state_ptr + init0.to(tl.int64) * PAGE_STRIDE + page_in,
            mask=(m_v[:, None] & m_k[None, :]),
            other=0.0,
        ).to(tl.float32)
        m_vk = m_v[:, None] & m_k[None, :]

        ssm_prev = tl.full((), -1, tl.int32)

        for t in range(0, T):
            # Direct scalar reads (independent of the recurrence chain, pipelinable)
            tok_t = seq_start + t
            ssm_t = tl.load(table + t)
            init_t = tl.load(table + tl.load(parent + t))
            src_t = tok_t
            dst_t = tok_t
            src_t64 = src_t.to(tl.int64)
            dst_t64 = dst_t.to(tl.int64)
            beta_t = tl.load(beta_ptr + src_t * NV + head).to(tl.float32)

            # Tree branch: parent page != previous token's write page -> reload from parent
            if (t > 0) & (init_t != ssm_prev):
                tl.debug_barrier()
                state = tl.load(
                    state_ptr + init_t.to(tl.int64) * PAGE_STRIDE + page_in,
                    mask=m_vk,
                    other=0.0,
                ).to(tl.float32)
            ssm_prev = ssm_t

            # Current token's q/k/v vectors
            qk_base = src_t64 * (NK * DK) + khead * DK
            q_t = tl.load(q_ptr + qk_base + k_offs64, mask=m_k, other=0.0).to(tl.float32) * scale
            k_t = tl.load(k_ptr + qk_base + k_offs64, mask=m_k, other=0.0).to(tl.float32)
            v_t = tl.load(
                v_ptr + src_t64 * (NV * DV) + head64 * DV + v_offs64,
                mask=m_v,
                other=0.0,
            ).to(tl.float32)

            # ---- GDN recurrence (all fp32) ----
            g_t = tl.exp(tl.load(g_ptr + src_t * NV + head))
            state = state * g_t
            kS = tl.sum(state * k_t[None, :], axis=1)
            delta = (v_t - kS) * beta_t
            state = state + delta[:, None] * k_t[None, :]
            o_t = tl.sum(state * q_t[None, :], axis=1)

            # Write out
            tl.store(
                out_ptr + dst_t64 * (NV * DV) + head64 * DV + v_offs64,
                o_t.to(out_ptr.dtype.element_ty),
                mask=m_v,
            )
            tl.store(
                state_ptr + ssm_t.to(tl.int64) * PAGE_STRIDE + page_in,
                state.to(state_ptr.dtype.element_ty),
                mask=m_vk,
            )


def tree_recurrent(q, k, v, g, beta, state, offsets, pages, columns):
    """Use packed query offsets and a fixed-width page table, including for short rows."""
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    heads, dk = q.shape[-2:]
    nv, dv = v.shape[-2:]
    rows = offsets.numel() - 1
    block_v = 32 if rows == 1 and dk == 128 and dv == 128 and _build_info.__device_type__ == "A5" else 64
    assert pages.stride(1) == 1 and columns.is_contiguous()
    assert pages.shape[1] >= columns.shape[1] and pages.shape[0] >= rows
    out = torch.empty_like(v)
    recurrent_gated_delta_rule_tree_kernel[(triton.cdiv(dv, block_v), nv, rows)](
        q,
        k,
        v,
        g.contiguous(),
        beta.contiguous(),
        state,
        out,
        offsets,
        pages,
        columns,
        pages.stride(0),
        columns.shape[1],
        dk**-0.5,
        heads,
        dk,
        nv,
        dv,
        state.stride(0),
        nv // heads,
        block_v,
        triton.next_power_of_2(dk),
        rows,
    )
    return out
