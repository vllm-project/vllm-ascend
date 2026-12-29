# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""DeepGEMM and FlashInfer MegaMHC for the DeepSeek V4.1 shifted-mix contract."""

from functools import cache
from types import ModuleType

import torch
from vllm.utils.math_utils import round_up

from vllm_ascend.device.device_config import is_28_cube_core_device
from vllm_ascend.third_party.deepgemm import load_deepgemm
from vllm_ascend.third_party.flashinfer import load_flashinfer_mega_mhc


@cache
def _load_deepgemm_pod() -> ModuleType:
    import deep_gemm_pod  # type: ignore[import-not-found]

    return deep_gemm_pod


def _flashinfer_gemm_scale_storage(scale: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    # FlashInfer takes contiguous physical storage, then exposes its logical
    # column-major [T, H/64] view. empty_strided alone omits the last column's tail.
    padded = round_up(rows, 4)
    if (
        scale.dtype != torch.int16
        or scale.shape != (rows, cols)
        or scale.stride() != (1, padded)
        or scale.untyped_storage().nbytes() < (scale.storage_offset() + padded * cols) * scale.element_size()
    ):
        raise ValueError(
            f"FlashInfer MegaMHC needs int16 GEMM scales of shape ({rows}, {cols}) "
            f"with stride (1, {padded}) and storage for {padded} rows"
        )
    return scale.as_strided((padded, cols), (cols, 1))


def _new_row_scale_fp8_inputs(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, hidden = x.shape
    activation = torch.empty_like(x, dtype=torch.float8_e4m3fn, memory_format=torch.contiguous_format)
    scale = torch.empty((rows, hidden // 64), dtype=torch.int16, device=x.device)
    return activation, scale


def _run_flashinfer_mega_mhc(
    x: torch.Tensor,
    residual: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    projection: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
    iterations: int,
    new_residual: torch.Tensor,
    y: torch.Tensor,
    new_post: torch.Tensor,
    new_comb: torch.Tensor,
    new_pre: torch.Tensor,
    *,
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
    out_gemm_scale: torch.Tensor | None = None,
    out_fp4: torch.Tensor | None = None,
    out_fp4_scale: torch.Tensor | None = None,
) -> None:
    """Write the public FlashInfer outputs directly into QKV or DeepEP storage."""
    mega_mhc_op = load_flashinfer_mega_mhc()
    emit_fp8 = out_fp8 is not None
    if not emit_fp8:
        # The public out tuple includes both FP8 buffers even when stores are disabled.
        out_fp8, out_scale = _new_row_scale_fp8_inputs(x)
    elif out_gemm_scale is not None:
        out_scale = _flashinfer_gemm_scale_storage(out_gemm_scale, x.shape[0], x.shape[1] // 64)

    outputs: tuple = (new_residual, new_post.unsqueeze(-1), new_comb, y, new_pre, out_fp8, out_scale)
    if out_fp4 is not None and out_fp4_scale is not None:
        # DeepEP may expose its packed E2M1 and scale pairs as raw bytes or E8M0 views.
        if out_fp4.dtype == torch.uint8:
            out_fp4 = out_fp4.view(torch.int8)
        if out_fp4_scale.dtype in (torch.uint8, getattr(torch, "float8_e8m0fnu", None)):
            out_fp4_scale = out_fp4_scale.view(torch.uint8).view(torch.int16)
        outputs += (out_fp4, out_fp4_scale)
    # Pass the entire batch once. Capacity checks belong to the operator.
    mega_mhc_op(
        x.contiguous(),
        residual.contiguous(),
        pre.contiguous(),
        post.contiguous().unsqueeze(-1),
        comb.contiguous(),
        projection,
        scale,
        base,
        gamma,
        sinkhorn_iters=iterations,
        rmsnorm_eps=norm_eps,
        hc_norm_eps=norm_eps,
        hc_pre_eps=hc_eps,
        hc_post_scale=2.0,
        sinkhorn_eps=hc_eps,
        rmsnorm_scale=1.0,
        y_sf_layout="col" if out_gemm_scale is not None else "row",
        y_bf16=True,
        y_fp8=emit_fp8,
        y_fp4=out_fp4 is not None,
        y_fp4_sf_layout="row",
        out=outputs,
    )


@torch.library.custom_op("vllm_ascend::dsv41_deepgemm_mhc", mutates_args=())
def mega_mhc(
    x: torch.Tensor,
    residual: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    projection: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return mega_mhc_into(x, residual, pre, post, comb, projection, scale, base, gamma, norm_eps, hc_eps, iterations)


def mega_mhc_into(
    x: torch.Tensor,
    residual: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    projection: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
    iterations: int,
    *,
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
    out_gemm_scale: torch.Tensor | None = None,
    out_fp4: torch.Tensor | None = None,
    out_fp4_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Write optional MXFP8 and MXFP4 activations into the caller's buffers.

    Provide one int16 scale buffer for FP8 output: contiguous `out_scale`
    for routing or column-major `out_gemm_scale` for GEMM. The GEMM buffer
    needs row stride 1 and column stride divisible by 4 and at least the
    token count. FlashInfer requires exactly round_up(tokens, 4) rows of
    physical storage per column. Both layouts pack two E8M0 bytes per 64
    input channels.
    A caller using graph capture must declare both writes in its outer custom op.
    """
    if out_scale is not None and out_gemm_scale is not None:
        raise ValueError("MegaMHC FP8 output accepts only one scale destination")
    if (out_fp8 is None) != (out_scale is None and out_gemm_scale is None):
        raise ValueError("MegaMHC FP8 output requires both activation and scale destinations")
    if (out_fp4 is None) != (out_fp4_scale is None):
        raise ValueError("MegaMHC FP4 output requires both activation and scale destinations")
    new_residual, y, new_post, new_comb, new_pre = _new_outputs(residual, x, post, comb, pre)
    if is_28_cube_core_device():
        _run_flashinfer_mega_mhc(
            x,
            residual,
            pre,
            post,
            comb,
            projection,
            scale,
            base,
            gamma,
            norm_eps,
            hc_eps,
            iterations,
            new_residual,
            y,
            new_post,
            new_comb,
            new_pre,
            out_fp8=out_fp8,
            out_scale=out_scale,
            out_gemm_scale=out_gemm_scale,
            out_fp4=out_fp4,
            out_fp4_scale=out_fp4_scale,
        )
        return new_residual, y, new_post, new_comb, new_pre
    if out_fp4 is not None:
        runtime = _load_deepgemm_pod()
        quant = dict(
            y_fp8=out_fp8,
            y_fp8_routed_sf=out_scale,
            y_fp8_gemm_sf=out_gemm_scale,
            y_fp4=out_fp4,
            y_routed_sf=out_fp4_scale,
        )
    else:
        runtime = load_deepgemm()
        quant = dict(y_fp8=out_fp8, y_routed_sf=out_scale, y_gemm_sf=out_gemm_scale)
    runtime.mega_mhc(
        x.contiguous(),
        residual.contiguous(),
        pre.contiguous().unsqueeze(-1),
        post.contiguous().unsqueeze(-1),
        comb.contiguous(),
        projection,
        scale,
        base,
        residual.shape[-2],
        norm_eps,
        hc_eps,
        2.0,
        hc_eps,
        iterations,
        gamma,
        norm_eps,
        1.0,
        new_residual,
        new_pre.unsqueeze(-1),
        new_post.unsqueeze(-1),
        new_comb,
        y_bf16=y,
        **quant,
    )
    return new_residual, y, new_post, new_comb, new_pre


@mega_mhc.register_fake
def _fake_mega_mhc(x, residual, pre, post, comb, projection, scale, base, gamma, norm_eps, hc_eps, iterations):
    return _new_outputs(residual, x, post, comb, pre)


@torch.library.custom_op("vllm_ascend::dsv41_deepgemm_mhc_qkv", mutates_args=())
def mega_mhc_qkv(
    x: torch.Tensor,
    residual: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    projection: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    activation, gemm_scale = _new_qkv_inputs(x)
    outputs = mega_mhc_into(
        x,
        residual,
        pre,
        post,
        comb,
        projection,
        scale,
        base,
        gamma,
        norm_eps,
        hc_eps,
        iterations,
        out_fp8=activation,
        out_gemm_scale=gemm_scale,
    )
    return (*outputs, activation, gemm_scale)


@mega_mhc_qkv.register_fake
def _fake_mega_mhc_qkv(x, residual, pre, post, comb, projection, scale, base, gamma, norm_eps, hc_eps, iterations):
    return (*_new_outputs(residual, x, post, comb, pre), *_new_qkv_inputs(x))


def _new_qkv_inputs(x):
    rows, hidden = x.shape
    activation = torch.empty_like(x, dtype=torch.float8_e4m3fn, memory_format=torch.contiguous_format)
    if is_28_cube_core_device():
        padded = round_up(rows, 4)
        storage = torch.empty((padded, hidden // 64), dtype=torch.int16, device=x.device)
        return activation, storage.as_strided((rows, hidden // 64), (1, padded))
    # Align the scale column stride while keeping the actual GEMM row count.
    gemm_scale = torch.empty_strided((rows, hidden // 64), (1, round_up(rows, 32)), dtype=torch.int16, device=x.device)
    return activation, gemm_scale


def _new_outputs(residual, x, post, comb, pre):
    return (
        torch.empty_like(residual, memory_format=torch.contiguous_format),
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty_like(post, memory_format=torch.contiguous_format),
        torch.empty_like(comb, memory_format=torch.contiguous_format),
        torch.empty_like(pre, memory_format=torch.contiguous_format),
    )
