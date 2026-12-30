# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import LaunchSpec, TritonWarmupTensor
from vllm.triton_utils import tl, triton

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

_PROGRAMS_PER_VECTOR_CORE = 2


@triton.jit
def _rms_norm(x, w, eps, HIDDEN_SIZE: tl.constexpr):
    x = x.to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / HIDDEN_SIZE
    rrms = tl.rsqrt(mean_sq + eps)
    w = w.to(tl.float32)
    return (x * rrms) * w


@triton.jit
def _fused_eh_norm_kernel(
    pos_ptr,
    embeds_ptr,
    embeds_stride,
    prev_ptr,
    prev_stride,
    enorm_w_ptr,
    hnorm_w_ptr,
    eps,
    out_ptr,
    out_stride,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    EMBEDS_COL_STRIDE: tl.constexpr,
    PREV_COL_STRIDE: tl.constexpr,
    HAS_POSITIONS: tl.constexpr,
    hidden_eps,
):
    """MTP input fusion: zero embeds at position 0, RMSNorm(embeds) with enorm
    and RMSNorm(prev_hidden) with hnorm, written side-by-side into ``out``
    ([N, 2H]) ready for the eh_proj GEMM. Replaces where + 2x RMSNorm + cat."""
    tok = tl.program_id(0)
    off = tl.arange(0, BLOCK)
    mask = off < H

    e = tl.load(embeds_ptr + tok * embeds_stride + off * EMBEDS_COL_STRIDE, mask=mask, other=0.0)
    if HAS_POSITIONS:
        pos = tl.load(pos_ptr + tok)
        e = tl.where(pos == 0, 0.0, e.to(tl.float32))
    ew = tl.load(enorm_w_ptr + off, mask=mask)
    e_normed = _rms_norm(e, ew, eps, H)
    tl.store(out_ptr + tok * out_stride + off, e_normed, mask=mask)

    p = tl.load(prev_ptr + tok * prev_stride + off * PREV_COL_STRIDE, mask=mask, other=0.0)
    hw = tl.load(hnorm_w_ptr + off, mask=mask)
    p_normed = _rms_norm(p, hw, hidden_eps, H)
    tl.store(out_ptr + tok * out_stride + H + off, p_normed, mask=mask)


@triton.jit(do_not_specialize=["num_tokens"])
def _dense_mtp_norm_kernel(
    pos_ptr,
    embeds_ptr,
    prev_ptr,
    enorm_w_ptr,
    hnorm_w_ptr,
    eps,
    out_ptr,
    num_tokens,
    H: tl.constexpr,
):
    """Reuse both weight vectors across dense, full-width rows."""
    cols = tl.arange(0, H)
    ew = tl.load(enorm_w_ptr + cols).to(tl.float32)
    hw = tl.load(hnorm_w_ptr + cols).to(tl.float32)
    for row in range(tl.program_id(0), num_tokens, tl.num_programs(0)):
        # Offsets in the concatenated output can exceed INT32_MAX.
        offset = tl.cast(row, tl.int64) * H
        pos = tl.load(pos_ptr + row)
        embeds = tl.load(embeds_ptr + offset + cols)
        prev = tl.load(prev_ptr + offset + cols)
        embeds = tl.where(pos == 0, 0.0, embeds.to(tl.float32))
        tl.store(out_ptr + 2 * offset + cols, _rms_norm(embeds, ew, eps, H))
        tl.store(out_ptr + 2 * offset + H + cols, _rms_norm(prev, hw, eps, H))


class PersistentEhNormKernel(AscendTritonJitKernel[torch.dtype]):
    """A model's explicit opt-in, shared by JIT warmup and forward."""

    kernel = _dense_mtp_norm_kernel
    bind_launch_inputs = False

    def __init__(self, *, hidden_size: int, min_tokens: int) -> None:
        super().__init__()
        # The unmasked tl.arange spans exactly one row.
        if hidden_size <= 0 or hidden_size & (hidden_size - 1):
            raise ValueError("Persistent EH norm requires a power-of-two hidden size")
        if min_tokens <= 0:
            raise ValueError("Persistent EH norm requires a positive token cutoff")
        self.hidden_size = hidden_size
        self.min_tokens = min_tokens

    def supports(self, hidden_size: int, dtype: torch.dtype, num_tokens: int) -> bool:
        return (
            num_tokens >= self.min_tokens
            and hidden_size == self.hidden_size
            and dtype == torch.bfloat16
            and get_ascend_device_type() == AscendDeviceType.A2
        )

    def get_warmup_keys(self, hidden_size: int, dtype: torch.dtype, max_tokens: int) -> list[torch.dtype]:
        if not self.supports(hidden_size, dtype, max_tokens):
            return []
        # The runner uses an aligned INT64 positions buffer.
        return [torch.int64]

    def warmup_inputs(self, compile_key: torch.dtype) -> dict[str, Any]:
        n, h = self.min_tokens, self.hidden_size
        return dict(
            pos=TritonWarmupTensor(compile_key, shape=(n,)),
            embeds=TritonWarmupTensor(torch.bfloat16, shape=(n, h)),
            prev=TritonWarmupTensor(torch.bfloat16, shape=(n, h)),
            enorm_w=TritonWarmupTensor(torch.bfloat16, shape=(h,)),
            hnorm_w=TritonWarmupTensor(torch.bfloat16, shape=(h,)),
            eps=1e-5,
            out=TritonWarmupTensor(torch.bfloat16, shape=(n, 2 * h)),
            num_tokens=n,
            programs=1,
        )

    @kernel_launcher
    def __call__(self, pos, embeds, prev, enorm_w, hnorm_w, eps, out, num_tokens, programs) -> LaunchSpec:
        return (programs,), dict(
            pos_ptr=pos,
            embeds_ptr=embeds,
            prev_ptr=prev,
            enorm_w_ptr=enorm_w,
            hnorm_w_ptr=hnorm_w,
            eps=eps,
            out_ptr=out,
            num_tokens=num_tokens,
            H=self.hidden_size,
        )


def fused_eh_norm(
    positions: torch.Tensor | None,
    inputs_embeds: torch.Tensor,
    previous_hidden: torch.Tensor,
    enorm_w: torch.Tensor,
    hnorm_w: torch.Tensor,
    eps: float,
    *,
    hidden_eps: float | None = None,
    enable_fp_fusion: bool = True,
    persistent_kernel: PersistentEhNormKernel | None = None,
) -> torch.Tensor:
    """Concatenate two weighted RMSNorms, masking embeds only with positions.

    None positions leave both inputs unchanged, as required by HY4 DFly.
    The general kernel is the default. A model may pass the same persistent
    kernel it registered for warmup. HY4 keeps its distinct epsilons and
    unfused FP32 arithmetic.
    """
    if inputs_embeds.shape != previous_hidden.shape:
        raise ValueError("RMSNorm concatenation inputs must have matching shapes")
    # Both kernels index these vectors with unit stride. Normal model buffers
    # already have this layout, so contiguous() returns them without a copy.
    if positions is not None:
        positions = positions.contiguous()
    enorm_w = enorm_w.contiguous()
    hnorm_w = hnorm_w.contiguous()
    n, h = inputs_embeds.shape
    out = torch.empty(n, 2 * h, dtype=inputs_embeds.dtype, device=inputs_embeds.device)
    if (
        persistent_kernel is not None
        and not torch.compiler.is_compiling()
        and persistent_kernel.supports(h, inputs_embeds.dtype, n)
        and positions is not None
        and hidden_eps is None
        and enable_fp_fusion
        and inputs_embeds.dtype == previous_hidden.dtype == enorm_w.dtype == hnorm_w.dtype
        and inputs_embeds.is_contiguous()
        and previous_hidden.is_contiguous()
    ):
        init_device_properties_triton()
        programs = _PROGRAMS_PER_VECTOR_CORE * get_vectorcore_num()
        persistent_kernel(positions, inputs_embeds, previous_hidden, enorm_w, hnorm_w, eps, out, n, programs)
        return out
    _fused_eh_norm_kernel[(n,)](
        positions,
        inputs_embeds,
        inputs_embeds.stride(0),
        previous_hidden,
        previous_hidden.stride(0),
        enorm_w,
        hnorm_w,
        eps,
        out,
        out.stride(0),
        h,
        triton.next_power_of_2(h),
        inputs_embeds.stride(1),
        previous_hidden.stride(1),
        positions is not None,
        eps if hidden_eps is None else hidden_eps,
        enable_fp_fusion=enable_fp_fusion,
    )
    return out
