# SPDX-License-Identifier: Apache-2.0
"""GDN tree recurrence. Resolve the parent column against this group's pages in the kernel."""

from dataclasses import dataclass
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    LaunchSpec,
    TritonWarmupTensor,
)
from vllm.triton_utils import tl, triton

from vllm_ascend import _build_info  # type: ignore
from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel


@triton.jit(do_not_specialize=["page_stride", "slots"])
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
            g_t = tl.exp(tl.load(g_ptr + src_t * NV + head).to(tl.float32))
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


class TreeRecurrentKernel(AscendTritonJitKernel["TreeRecurrentKernel.CompileKey"]):
    kernel = recurrent_gated_delta_rule_tree_kernel

    @dataclass(frozen=True)
    class CompileKey:
        heads: int
        nv: int
        dk: int
        dv: int
        slots: int
        state_page_stride: int
        block_v: int
        block_k: int
        dtype: torch.dtype
        state_dtype: torch.dtype
        g_dtype: torch.dtype
        beta_dtype: torch.dtype

    def dispatch(
        self,
        *,
        heads: int,
        nv: int,
        dk: int,
        dv: int,
        slots: int,
        state_page_stride: int,
        block_v: int,
        block_k: int,
        dtype: torch.dtype,
        state_dtype: torch.dtype,
        g_dtype: torch.dtype,
        beta_dtype: torch.dtype,
    ) -> "TreeRecurrentKernel.CompileKey":
        return self.CompileKey(
            heads=heads,
            nv=nv,
            dk=dk,
            dv=dv,
            slots=slots,
            state_page_stride=state_page_stride,
            block_v=block_v,
            block_k=block_k,
            dtype=dtype,
            state_dtype=state_dtype,
            g_dtype=g_dtype,
            beta_dtype=beta_dtype,
        )

    def get_warmup_keys(
        self,
        *,
        heads: int,
        nv: int,
        dk: int,
        dv: int,
        slots: int,
        state_page_stride: int,
        dtype: torch.dtype,
        state_dtype: torch.dtype,
        g_dtype: torch.dtype,
        beta_dtype: torch.dtype,
    ) -> list["TreeRecurrentKernel.CompileKey"]:
        # Single-request batches select BLOCK_V=32 on A5 with the GDN head
        # shape; every other batch uses 64, so both variants are reachable.
        block_v_values = (32, 64) if _build_info.__device_type__ == "A5" and dk == 128 and dv == 128 else (64,)
        return self._trace_dispatch(self.dispatch)(
            heads=int(heads),
            nv=int(nv),
            dk=int(dk),
            dv=int(dv),
            slots=int(slots),
            state_page_stride=int(state_page_stride),
            block_v=tuple(block_v_values),
            block_k=triton.next_power_of_2(int(dk)),
            dtype=dtype,
            state_dtype=state_dtype,
            g_dtype=g_dtype,
            beta_dtype=beta_dtype,
        )

    def warmup_inputs(self, compile_key: "TreeRecurrentKernel.CompileKey") -> dict[str, Any]:
        return dict(
            q=TritonWarmupTensor(compile_key.dtype, shape=(1, compile_key.heads, compile_key.dk)),
            k=TritonWarmupTensor(compile_key.dtype, shape=(1, compile_key.dk)),
            v=TritonWarmupTensor(compile_key.dtype, shape=(compile_key.dv,)),
            g=TritonWarmupTensor(compile_key.g_dtype, shape=(compile_key.nv,)),
            beta=TritonWarmupTensor(compile_key.beta_dtype, shape=(compile_key.nv,)),
            state=TritonWarmupTensor(
                compile_key.state_dtype, shape=(1, compile_key.nv, compile_key.dv, compile_key.dk)
            ),
            out=TritonWarmupTensor(compile_key.dtype, shape=(compile_key.dv,)),
            offsets=TritonWarmupTensor(torch.int32, shape=(2,)),
            pages=TritonWarmupTensor(torch.int32, shape=(1, compile_key.slots), strides=(compile_key.slots, 1)),
            columns=TritonWarmupTensor(torch.int32, shape=(1, compile_key.slots), strides=(compile_key.slots, 1)),
            # B is grid-only; the kernel reads the batch from program ids.
            page_stride=compile_key.slots,
            slots=compile_key.slots,
            scale=1.0,
            NK=compile_key.heads,
            DK=compile_key.dk,
            NV=compile_key.nv,
            DV=compile_key.dv,
            PAGE_STRIDE=compile_key.state_page_stride,
            GQA=compile_key.nv // compile_key.heads,
            BLOCK_V=compile_key.block_v,
            BLOCK_K=compile_key.block_k,
            rows=1,
        )

    @kernel_launcher
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        state: torch.Tensor,
        out: torch.Tensor,
        offsets: torch.Tensor,
        pages: torch.Tensor,
        columns: torch.Tensor,
        *,
        page_stride: int,
        slots: int,
        scale: float,
        NK: int,
        DK: int,
        NV: int,
        DV: int,
        PAGE_STRIDE: int,
        GQA: int,
        BLOCK_V: int,
        BLOCK_K: int,
        rows: int,
    ) -> LaunchSpec:
        return (triton.cdiv(DV, BLOCK_V), NV, rows), {}


_TREE_RECURRENT_KERNEL = TreeRecurrentKernel()


def register_tree_recurrent_warmup(
    *,
    heads: int,
    nv: int,
    dk: int,
    dv: int,
    slots: int,
    state_page_stride: int,
    dtype: torch.dtype,
    state_dtype: torch.dtype,
    g_dtype: torch.dtype = torch.float32,
    beta_dtype: torch.dtype = torch.bfloat16,
) -> bool:
    """Register the GDN tree recurrence kernel for one target layout.

    The state-page geometry follows the allocated mamba spec, so this runs
    from ``kernel_warmup`` once the caches exist, inside its own activation
    window. No-op outside an active window.
    """
    _TREE_RECURRENT_KERNEL.register_warmup(
        heads=heads,
        nv=nv,
        dk=dk,
        dv=dv,
        slots=slots,
        state_page_stride=state_page_stride,
        dtype=dtype,
        state_dtype=state_dtype,
        g_dtype=g_dtype,
        beta_dtype=beta_dtype,
    )
    return True


def _tree_block_v(rows: int, dk: int, dv: int) -> int:
    """Single-request 950 verification runs the narrower V tile."""
    return 32 if rows == 1 and dk == 128 and dv == 128 and _build_info.__device_type__ == "A5" else 64


def tree_recurrent(q, k, v, g, beta, state, offsets, pages, columns):
    """Use packed query offsets and a fixed-width page table, including for short rows."""
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    heads, dk = q.shape[-2:]
    nv, dv = v.shape[-2:]
    rows = offsets.numel() - 1
    if not offsets.is_contiguous() or pages.stride(1) != 1 or not columns.is_contiguous():
        raise ValueError("offsets, page rows and columns must be contiguous")
    if nv % heads != 0:
        raise ValueError(f"value heads ({nv}) must be a multiple of key heads ({heads})")
    if pages.shape[1] < columns.shape[1] or pages.shape[0] < rows:
        raise ValueError("page table must cover every request's columns")
    out = torch.empty_like(v)
    _TREE_RECURRENT_KERNEL(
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
        page_stride=pages.stride(0),
        slots=columns.shape[1],
        scale=dk**-0.5,
        NK=heads,
        DK=dk,
        NV=nv,
        DV=dv,
        PAGE_STRIDE=state.stride(0),
        GQA=nv // heads,
        BLOCK_V=_tree_block_v(rows, dk, dv),
        BLOCK_K=triton.next_power_of_2(dk),
        rows=rows,
    )
    return out
