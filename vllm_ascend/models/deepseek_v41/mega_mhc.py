# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""DeepGEMM and FlashInfer MegaMHC for the DeepSeek V4.1 shifted-mix contract."""

from collections.abc import Callable
from functools import cache
from importlib import import_module
from importlib.util import find_spec
from types import ModuleType
from typing import Literal

import torch
from vllm.logger import logger
from vllm.utils.math_utils import round_up

from vllm_ascend.ascend_config import is_deepep_mega_moe_requested
from vllm_ascend.device.device_config import get_npu_cube_core_num
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.third_party.deepgemm import load_deepgemm, supports_deepgemm_mega_mhc


@cache
def _get_flashinfer_mega_mhc() -> Callable | None:
    if find_spec("flashinfer") is None:
        return None
    try:
        module = import_module("flashinfer.deepseek_v4_1")
    except (ImportError, OSError) as exc:
        if not isinstance(exc, ModuleNotFoundError) or exc.name != "flashinfer.deepseek_v4_1":
            logger.warning("Could not import flashinfer.deepseek_v4_1: %s", exc)
        return None
    mega_mhc_op = getattr(module, "mega_mhc", None)
    return mega_mhc_op if callable(mega_mhc_op) else None


def has_flashinfer_mega_mhc() -> bool:
    return _get_flashinfer_mega_mhc() is not None


def load_flashinfer_mega_mhc() -> Callable:
    mega_mhc_op = _get_flashinfer_mega_mhc()
    if mega_mhc_op is None:
        raise RuntimeError("FlashInfer MegaMHC requires flashinfer.deepseek_v4_1.mega_mhc")
    return mega_mhc_op


@cache
def _resolve_mega_mhc_backend(prefer_flashinfer: bool) -> Literal["flashinfer", "deepgemm"] | None:
    if not get_current_hardware_profile().supports(HardwareCapability.DEEPGEMM_MEGA_MHC):
        return None
    cube_cores = get_npu_cube_core_num()
    if cube_cores not in (28, 32, 36):
        return None
    if cube_cores == 28:
        return "flashinfer" if has_flashinfer_mega_mhc() else None
    if prefer_flashinfer:
        if has_flashinfer_mega_mhc():
            return "flashinfer"
        return "deepgemm" if supports_deepgemm_mega_mhc() else None
    if supports_deepgemm_mega_mhc():
        return "deepgemm"
    return "flashinfer" if has_flashinfer_mega_mhc() else None


def resolve_mega_mhc_backend() -> Literal["flashinfer", "deepgemm"] | None:
    return _resolve_mega_mhc_backend(is_deepep_mega_moe_requested())


def supports_mega_mhc() -> bool:
    return resolve_mega_mhc_backend() is not None


def use_flashinfer_mega_mhc() -> bool:
    return resolve_mega_mhc_backend() == "flashinfer"


@cache
def _load_deepgemm_pod() -> ModuleType:
    import deep_gemm_pod  # type: ignore[import-not-found]

    return deep_gemm_pod


def _build_flashinfer_outputs(
    x: torch.Tensor,
    base_outputs: tuple[torch.Tensor, ...],
    out_fp8: torch.Tensor | None,
    out_scale: torch.Tensor | None,
    out_gemm_scale: torch.Tensor | None,
    out_fp4: torch.Tensor | None,
    out_fp4_scale: torch.Tensor | None,
) -> tuple[torch.Tensor, ...]:
    rows, hidden = x.shape
    if out_fp8 is None:
        out_fp8 = torch.empty_like(x, dtype=torch.float8_e4m3fn, memory_format=torch.contiguous_format)
        out_scale = torch.empty((rows, hidden // 64), dtype=torch.int16, device=x.device)
    elif out_gemm_scale is not None:
        padded = round_up(rows, 4)
        cols = hidden // 64
        out_scale = out_gemm_scale.as_strided((padded, cols), (cols, 1))
    assert out_scale is not None

    new_residual, y, new_post, new_comb, new_pre = base_outputs
    outputs: tuple[torch.Tensor, ...] = (
        new_residual,
        new_post.unsqueeze(-1),
        new_comb,
        y,
        new_pre,
        out_fp8,
        out_scale,
    )
    if out_fp4 is not None and out_fp4_scale is not None:
        outputs = (*outputs, out_fp4, out_fp4_scale)
    return outputs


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

    Provide one int16 destination for the FP8 scale values: contiguous
    `out_scale` for routing or column-major `out_gemm_scale` for GEMM. These
    are two layouts of the same scale data, rather than two independent
    outputs. The GEMM buffer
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
    base_outputs = _new_outputs(residual, x, post, comb, pre)
    new_residual, y, new_post, new_comb, new_pre = base_outputs
    if use_flashinfer_mega_mhc():
        outputs = _build_flashinfer_outputs(x, base_outputs, out_fp8, out_scale, out_gemm_scale, out_fp4, out_fp4_scale)
        load_flashinfer_mega_mhc()(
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
            y_fp8=out_fp8 is not None,
            y_fp4=out_fp4 is not None,
            y_fp4_sf_layout="row",
            out=outputs,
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
    if use_flashinfer_mega_mhc():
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
