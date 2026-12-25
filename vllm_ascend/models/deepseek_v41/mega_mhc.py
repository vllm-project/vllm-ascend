# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""DeepGEMM MegaMHC for the DeepSeek V4.1 shifted-mix contract."""

from functools import cache
from types import ModuleType

import torch
from vllm.utils.math_utils import round_up

from vllm_ascend.third_party.deepgemm import (
    get_npu_cube_core_num,
    is_deepgemm_mega_mhc_supported_for_device,
    load_deepgemm,
    supports_flashinfer_mega_mhc,
)

_MAX_FLASHINFER_MHC_TOKENS = 8192
_FLASHINFER_SCRATCH_POOL: dict[tuple, torch.Tensor] = {}


@cache
def _load_deepgemm_pod() -> ModuleType:
    import deep_gemm_pod  # type: ignore[import-not-found]

    return deep_gemm_pod


@cache
def _load_flashinfer_mega_mhc():
    from flashinfer.ascendc.models.deepseek_v4_1.mega_mhc import shape_jit

    return shape_jit._extension()


def _pooled_flashinfer_buf(
    key: tuple,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    buf = _FLASHINFER_SCRATCH_POOL.get(key)
    if buf is None:
        with torch.inference_mode(False):
            buf = torch.empty(shape, dtype=dtype, device=device)
        _FLASHINFER_SCRATCH_POOL[key] = buf
    return buf


def _should_use_flashinfer_mega_mhc(
    x: torch.Tensor,
    residual: torch.Tensor,
    *,
    out_fp4: torch.Tensor | None = None,
) -> bool:
    if out_fp4 is not None or not supports_flashinfer_mega_mhc():
        return False
    rows, hidden = x.shape
    if rows <= 0 or rows > _MAX_FLASHINFER_MHC_TOKENS or residual.shape[-2] != 4:
        return False
    if hidden < 2048 or hidden > 7168 or hidden % 512 != 0:
        return False
    cube_cores = get_npu_cube_core_num()
    if cube_cores is None:
        return False
    return cube_cores == 28 or not is_deepgemm_mega_mhc_supported_for_device(cube_cores)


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
) -> None:
    ext = _load_flashinfer_mega_mhc()
    rows, hidden = x.shape
    device = x.device
    scale_cols = hidden // 64
    pad_rows = round_up(rows, 4)
    emit_fp8 = out_fp8 is not None
    direct_col_sf = False

    if emit_fp8 and out_gemm_scale is not None:
        sf_layout = "col"
        fp8_buf = out_fp8
        if (
            out_gemm_scale.dtype == torch.int16
            and out_gemm_scale.shape == (rows, scale_cols)
            and out_gemm_scale.stride() == (1, pad_rows)
            and out_gemm_scale.storage_offset() == 0
            and out_gemm_scale.untyped_storage().nbytes() >= scale_cols * pad_rows * 2
        ):
            # Zero-copy view of column-major (rows, scale_cols) as contiguous (scale_cols, pad_rows).
            sf_storage = out_gemm_scale.as_strided((scale_cols, pad_rows), (pad_rows, 1))
            direct_col_sf = True
        else:
            sf_storage = _pooled_flashinfer_buf(
                ("col_sf", device.index, pad_rows, hidden), (scale_cols, pad_rows), torch.int16, device
            )
    elif emit_fp8 and out_scale is not None:
        sf_layout = "row"
        fp8_buf = out_fp8
        sf_storage = out_scale
    else:
        sf_layout = "row"
        fp8_buf = _pooled_flashinfer_buf(
            ("dummy_fp8", device.index, rows, hidden), (rows, hidden), torch.float8_e4m3fn, device
        )
        sf_storage = _pooled_flashinfer_buf(
            ("dummy_sf", device.index, rows, hidden), (rows, scale_cols), torch.int16, device
        )

    outputs = (
        new_residual,
        new_post.unsqueeze(-1),
        new_comb,
        y,
        new_pre,
        fp8_buf,
        sf_storage,
    )
    ext.launch(
        x.contiguous(),
        residual.contiguous(),
        pre.contiguous(),
        post.contiguous().unsqueeze(-1),
        comb.contiguous(),
        projection,
        scale,
        base,
        gamma,
        int(iterations),
        float(norm_eps),
        float(norm_eps),
        float(hc_eps),
        2.0,
        float(hc_eps),
        1.0,
        sf_layout,
        True,
        emit_fp8,
        outputs,
    )
    if emit_fp8 and out_gemm_scale is not None and not direct_col_sf:
        if (
            out_gemm_scale.dtype == torch.int16
            and out_gemm_scale.shape == (rows, scale_cols)
            and out_gemm_scale.stride(0) == 1
            and out_gemm_scale.stride(1) >= rows
        ):
            out_gemm_scale.transpose(0, 1).copy_(sf_storage[:, :rows])
        else:
            out_gemm_scale.copy_(sf_storage.as_strided((rows, scale_cols), (1, pad_rows)))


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
    token count. Both layouts pack two E8M0 bytes per 64 input channels.
    A caller using graph capture must declare both writes in its outer custom op.
    """
    if out_scale is not None and out_gemm_scale is not None:
        raise ValueError("MegaMHC FP8 output accepts only one scale destination")
    if (out_fp8 is None) != (out_scale is None and out_gemm_scale is None):
        raise ValueError("MegaMHC FP8 output requires both activation and scale destinations")
    new_residual, y, new_post, new_comb, new_pre = _new_outputs(residual, x, post, comb, pre)
    if _should_use_flashinfer_mega_mhc(x, residual, out_fp4=out_fp4):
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
    row_scale: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    activation, scale_out = _new_qkv_inputs(x, row_scale=row_scale)
    scale_kwargs = {"out_scale": scale_out} if row_scale else {"out_gemm_scale": scale_out}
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
        **scale_kwargs,
    )
    return (*outputs, activation, scale_out)


@mega_mhc_qkv.register_fake
def _fake_mega_mhc_qkv(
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
    row_scale: bool = False,
):
    return (*_new_outputs(residual, x, post, comb, pre), *_new_qkv_inputs(x, row_scale=row_scale))


def _new_qkv_inputs(x, *, row_scale: bool = False):
    rows, hidden = x.shape
    activation = torch.empty_like(x, dtype=torch.float8_e4m3fn, memory_format=torch.contiguous_format)
    if row_scale:
        scale = torch.empty((rows, hidden // 64), dtype=torch.int16, device=x.device)
        return activation, scale
    # Align the scale column stride to 4 while keeping the actual GEMM row count.
    gemm_scale = torch.empty_strided((rows, hidden // 64), (1, round_up(rows, 4)), dtype=torch.int16, device=x.device)
    return activation, gemm_scale


def _new_outputs(residual, x, post, comb, pre):
    return (
        torch.empty_like(residual, memory_format=torch.contiguous_format),
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty_like(post, memory_format=torch.contiguous_format),
        torch.empty_like(comb, memory_format=torch.contiguous_format),
        torch.empty_like(pre, memory_format=torch.contiguous_format),
    )
