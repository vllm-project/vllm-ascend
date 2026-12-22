# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Ascend 950DT (dav-3510) fused TP-MoE MLP kernel (GMM1 + ClippedSwiGLU +
# MXFP8 Quant + GMM2) with zero-padding I=288 support for DeepSeek-V4.1
# (EP=0, pure TP MoE). Strictly gated to DeepSeek-V4.1 models.

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch
import torch_npu
from vllm.config import get_current_vllm_config_or_none
from vllm.logger import logger

from vllm_ascend.ascend_forward_context import use_cann_megamoe
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import is_deepseek_v41_vllm_config


@lru_cache(maxsize=1)
def _get_flashinfer_tp_fused_mlp_op() -> Any:
    try:
        # Optional dependency: flashinfer-ascend is only installed on A5 builds.
        import flashinfer

        return getattr(getattr(flashinfer, "deepseek_v4_1", None), "tp_moe_fused_mlp", None)
    except Exception:
        return None


def _has_tp_fused_mlp_op() -> bool:
    return _get_flashinfer_tp_fused_mlp_op() is not None


def _invoke_tp_fused_mlp(
    x: torch.Tensor,
    x_sf: torch.Tensor,
    counts: torch.Tensor,
    w13: torch.Tensor,
    w13_sf: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    inter_fp8: torch.Tensor,
    inter_sf: torch.Tensor,
    meta_buf: torch.Tensor,
    clamp_val: float,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, str]:
    fi_op = _get_flashinfer_tp_fused_mlp_op()
    if fi_op is None:
        raise RuntimeError("flashinfer.deepseek_v4_1.tp_moe_fused_mlp is not available")
    if out is None:
        out = torch.empty((x.shape[0], x.shape[1]), dtype=torch.bfloat16, device=x.device)
    w2_sf_3d = w2_sf.reshape(w2_sf.shape[0], 20, 1280) if w2_sf.ndim == 4 else w2_sf
    fi_op(
        x,
        x_sf,
        counts,
        w13,
        w13_sf,
        w2,
        w2_sf_3d,
        inter_fp8,
        inter_sf,
        meta_buf,
        activation_clamp=clamp_val,
        out=out,
    )
    return out, "flashinfer"


_SUPPORTED_HIDDEN = 5120
_SUPPORTED_INTER = 288
_MAX_EXPERTS = 512
_MAX_ACTIVE_BLOCKS = 2048
_BLOCK_M = 32
_MAX_N1_BLOCKS = 5
_META_BUF_U64 = 230912
_MAX_SINGLE_ROW_START = 65535

# Process-lifetime per-device workspace cache. Pre-allocated during single-threaded
# weight loading so ACLGraph capture references fixed device addresses without
# workspace allocation or meta_buf zeroing; each worker process owns one NPU device
# and executes layers sequentially on its main stream.
_WORKSPACES: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def is_tp_fused_mlp_enabled(vllm_config: Any = None) -> bool:
    if vllm_config is None:
        try:
            vllm_config = get_current_vllm_config_or_none()
        except Exception:
            vllm_config = None
    if not is_deepseek_v41_vllm_config(vllm_config):
        return False
    return _has_tp_fused_mlp_op()


def _check_vllm_config_eligible() -> bool:
    try:
        vllm_config = get_current_vllm_config_or_none()
    except Exception:
        vllm_config = None
    if vllm_config is None:
        return True
    if getattr(vllm_config, "lora_config", None) is not None:
        return False
    try:
        if use_cann_megamoe(vllm_config):
            return False
    except Exception:
        pass
    return True


def can_allow_unpadded_tp_fused_mlp_for_layer(
    layer: torch.nn.Module,
    quant_type: QuantType,
    intermediate_size_per_partition: int,
) -> bool:
    """Return True when W4A8-MXFP4 shape validation may allow unpadded I=288
    because DSV4.1 tp_moe_fused_mlp will handle this layer."""
    if not is_tp_fused_mlp_enabled() or quant_type != QuantType.W4A8MXFP:
        return False
    if intermediate_size_per_partition != _SUPPORTED_INTER:
        return False
    if getattr(layer, "apply_router_weight_on_input", False):
        return False
    moe_config = getattr(layer, "moe_config", None)
    if moe_config is None or getattr(moe_config, "deepgemm_mega_moe", False) is True:
        return False
    for act in (getattr(layer, "activation", None), getattr(moe_config, "activation", None)):
        act_val = getattr(act, "value", act)
        if act_val is not None and act_val != "silu":
            return False
    hidden_size = getattr(layer, "hidden_size", getattr(moe_config, "hidden_dim", 0))
    if hidden_size != _SUPPORTED_HIDDEN:
        return False
    num_experts = getattr(moe_config, "num_experts", 0)
    if num_experts <= 0 or num_experts > _MAX_EXPERTS:
        return False
    moe_parallel_config = getattr(moe_config, "moe_parallel_config", moe_config)
    if getattr(moe_parallel_config, "ep_size", 1) != 1 or getattr(moe_parallel_config, "tp_size", 1) <= 1:
        return False
    if not _check_vllm_config_eligible():
        return False
    logger.info_once(
        "[TP_FUSED_MLP] Allowing unpadded W4A8-MXFP4 I=%d (H=%d, E=%d, tp=%d, ep=%d)",
        intermediate_size_per_partition,
        hidden_size,
        getattr(moe_config, "num_experts", 0),
        getattr(moe_parallel_config, "tp_size", 1),
        getattr(moe_parallel_config, "ep_size", 1),
    )
    return True


def can_use_tp_fused_mlp_for_layer(layer: torch.nn.Module, quant_type: QuantType) -> bool:
    """Return True if this MoE layer should transform weights for tp_moe_fused_mlp."""
    if not is_tp_fused_mlp_enabled():
        return False
    if quant_type != QuantType.W4A8MXFP:
        return False
    if getattr(layer, "apply_router_weight_on_input", False):
        return False
    moe_config = getattr(layer, "moe_config", None)
    if moe_config is None:
        return False
    if getattr(moe_config, "deepgemm_mega_moe", False) is True:
        return False
    if getattr(moe_config, "ep_size", 1) != 1 or getattr(moe_config, "tp_size", 1) <= 1:
        return False
    act = getattr(moe_config, "activation", None)
    act_val = getattr(act, "value", act)
    if act_val is not None and act_val != "silu":
        return False
    if not _check_vllm_config_eligible():
        return False

    w13 = getattr(layer, "w13_weight", None)
    s13 = getattr(layer, "w13_weight_scale", None)
    w2 = getattr(layer, "w2_weight", None)
    s2 = getattr(layer, "w2_weight_scale", None)
    if w13 is None or s13 is None or w2 is None or s2 is None:
        return False
    if w13.ndim != 3 or w2.ndim != 3 or s13.ndim != 3 or s2.ndim != 3:
        return False

    E, two_inter, half_H = w13.shape
    H = half_H * 2
    inter_size = two_inter // 2
    if E <= 0 or E > _MAX_EXPERTS or H != _SUPPORTED_HIDDEN or inter_size != _SUPPORTED_INTER:
        return False
    if two_inter != 2 * inter_size:
        return False
    if tuple(w2.shape) != (E, H, inter_size // 2):
        return False
    if tuple(s13.shape) != (E, 2 * inter_size, H // 32):
        return False
    return tuple(s2.shape) == (E, H, inter_size // 32)


def _ensure_workspace(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ws = _WORKSPACES.get(device)
    if ws is None:
        inter_fp8 = torch.empty(
            (_MAX_ACTIVE_BLOCKS * _MAX_N1_BLOCKS * _BLOCK_M * 64,),
            dtype=torch.uint8,
            device=device,
        )
        inter_sf = torch.empty(
            (_MAX_ACTIVE_BLOCKS * _MAX_N1_BLOCKS * 64,),
            dtype=torch.int16,
            device=device,
        )
        meta_buf = torch.zeros((_META_BUF_U64,), dtype=torch.int64, device=device)
        ws = (inter_fp8, inter_sf, meta_buf)
        _WORKSPACES[device] = ws
    return ws


def _scale_fp4_weight_sf_plus6_u8(sf_u8: torch.Tensor) -> torch.Tensor:
    exp = sf_u8.view(torch.uint8)
    valid = (exp <= 248) | (exp == 255)
    # Weight-loading validation only (executed once per layer off the inference hot path).
    if not valid.all().item():
        raise ValueError("FP4 weight scale exponent must be in [0..248, 255]")
    return torch.where(exp == 255, exp, exp + 6)


def _transform_weights_i288(
    w13_nd: torch.Tensor,
    w13_sf_u8: torch.Tensor,
    w2_nd: torch.Tensor,
    w2_sf_u8: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    E, two_inter, half_H = w13_nd.shape
    inter_size = two_inter // 2
    if inter_size != 288 or half_H != 2560:
        raise ValueError(f"Expected TP-MoE I=288 and half_H=2560, got I={inter_size}, half_H={half_H}")

    gate = w13_nd[:, :inter_size, :]
    up = w13_nd[:, inter_size:, :]
    g_full = gate[:, :256, :].reshape(E, 4, 64, half_H)
    u_full = up[:, :256, :].reshape(E, 4, 64, half_H)
    w13_full = torch.stack((g_full, u_full), dim=2).reshape(E, 4, 128, half_H // 16, 16).transpose(-3, -2).contiguous()
    w13_tail = (
        torch.cat((gate[:, 256:, :], up[:, 256:, :]), dim=1)
        .reshape(E, 64, half_H // 16, 16)
        .transpose(-3, -2)
        .contiguous()
    )
    w13_nz = torch.cat((w13_full.reshape(E, -1), w13_tail.reshape(E, -1)), dim=1).contiguous()
    del g_full, u_full, w13_full, w13_tail
    w13_nz = w13_nz.view(E, two_inter, half_H)

    w13_sf_i16 = _scale_fp4_weight_sf_plus6_u8(w13_sf_u8).contiguous().view(torch.int16)
    sf_g = w13_sf_i16[:, :inter_size, :]
    sf_u = w13_sf_i16[:, inter_size:, :]
    sf_full = (
        torch.stack(
            (sf_g[:, :256, :].reshape(E, 4, 64, 80), sf_u[:, :256, :].reshape(E, 4, 64, 80)),
            dim=2,
        )
        .reshape(E, 4, 128, 80)
        .transpose(-1, -2)
        .contiguous()
    )
    sf_tail = torch.cat((sf_g[:, 256:, :], sf_u[:, 256:, :]), dim=1).transpose(-1, -2).contiguous()
    w13_sf_nz = torch.cat((sf_full.reshape(E, -1), sf_tail.reshape(E, -1)), dim=1).contiguous()
    del w13_sf_i16, sf_g, sf_u, sf_full, sf_tail
    w13_sf_nz = w13_sf_nz.view(E, two_inter, 80)

    w2_nz = w2_nd.reshape(E, 20, 256, 9, 16).transpose(-3, -2).contiguous().view(E, 5120, inter_size // 2)

    w2_sf_p6 = _scale_fp4_weight_sf_plus6_u8(w2_sf_u8)
    pad_byte = torch.full((E, 5120, 1), 0x7F, dtype=torch.uint8, device=w2_sf_u8.device)
    w2_sf_nz = (
        torch.cat((w2_sf_p6, pad_byte), dim=-1)
        .contiguous()
        .view(torch.int16)
        .reshape(E, 20, 256, 5)
        .transpose(-1, -2)
        .contiguous()
        .reshape(E, 20, 1280)
    )
    del w2_sf_p6, pad_byte
    if w13_nz.device.type == "npu":
        w13_nz = torch_npu.npu_format_cast(w13_nz, 2)
        w13_sf_nz = torch_npu.npu_format_cast(w13_sf_nz, 2)
        w2_nz = torch_npu.npu_format_cast(w2_nz, 2)
        w2_sf_nz = torch_npu.npu_format_cast(w2_sf_nz, 2)
    return w13_nz, w13_sf_nz, w2_nz, w2_sf_nz


def prepare_tp_fused_mlp_weights(layer: torch.nn.Module) -> None:
    """Transform layer FP4 weights & E8M0 scales in-place for tp_moe_fused_mlp."""
    w13_nd = layer.w13_weight.data.contiguous().view(torch.uint8)
    w13_sf_u8 = layer.w13_weight_scale.data.contiguous().view(torch.uint8)
    w2_nd = layer.w2_weight.data.contiguous().view(torch.uint8)
    w2_sf_u8 = layer.w2_weight_scale.data.contiguous().view(torch.uint8)

    E, two_inter, half_H = w13_nd.shape
    H = half_H * 2
    inter_size = two_inter // 2

    if inter_size != _SUPPORTED_INTER:
        raise ValueError(f"Unsupported intermediate size for tp_moe_fused_mlp: {inter_size}")
    w13_nz, w13_sf_nz, w2_nz, w2_sf_nz = _transform_weights_i288(w13_nd, w13_sf_u8, w2_nd, w2_sf_u8)

    layer.w13_weight.data = w13_nz
    layer.w13_weight_scale.data = w13_sf_nz
    layer.w2_weight.data = w2_nz
    layer.w2_weight_scale.data = w2_sf_nz
    layer._tp_fused_mlp_cfg = (E, H, inter_size)

    # Pre-allocate persistent per-device workspace now (outside ACLGraph capture).
    _ensure_workspace(w13_nz.device)

    logger.info_once(
        "[TP_FUSED_MLP] TRANSFORMED E=%d H=%d I=%d w13_mib=%.2f w2_mib=%.2f",
        E,
        H,
        inter_size,
        w13_nz.nbytes / (1024 * 1024),
        w2_nz.nbytes / (1024 * 1024),
    )


def run_tp_fused_mlp(mlp_compute_input: Any) -> torch.Tensor:
    """Execute fused GMM1 + ClippedSwiGLU + MXFP8 Quant + GMM2 on Ascend 950DT."""
    layer = mlp_compute_input.layer
    E, H, inter_size = layer._tp_fused_mlp_cfg
    x = mlp_compute_input.hidden_states
    num_tokens = x.shape[0]
    device = x.device

    if num_tokens == 0:
        return torch.empty((0, H), dtype=torch.bfloat16, device=device)

    dyn_scale = mlp_compute_input.dynamic_scale
    if dyn_scale is None or x.dtype != torch.float8_e4m3fn:
        x, dyn_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
    if not x.is_contiguous():
        x = x.contiguous()
    if not dyn_scale.is_contiguous():
        dyn_scale = dyn_scale.contiguous()
    x_sf_i16 = dyn_scale.view(torch.uint8).reshape(num_tokens, H // 32).view(torch.int16)

    group_list = mlp_compute_input.group_list
    if mlp_compute_input.group_list_type == 0:
        zero = torch.zeros(1, dtype=torch.int64, device=device)
        counts = torch.diff(group_list.to(torch.int64), prepend=zero)
    else:
        counts = group_list if group_list.dtype == torch.int64 else group_list.to(torch.int64)
    if not counts.is_contiguous():
        counts = counts.contiguous()

    clamp_val = float(mlp_compute_input.swiglu_limit or 0.0)
    if clamp_val <= 0.0:
        clamp_val = 1e30

    w13 = layer.w13_weight.data
    w13_sf = layer.w13_weight_scale.data
    w2 = layer.w2_weight.data
    w2_sf = layer.w2_weight_scale.data

    inter_fp8, inter_sf, meta_buf = _ensure_workspace(device)

    # Any window with M <= max_chunk_rows satisfies both M <= _MAX_SINGLE_ROW_START
    # (uint16 row_start limit) and worst-case ActiveBlocks E + (M - 1) // _BLOCK_M
    # <= _MAX_ACTIVE_BLOCKS for arbitrary expert routing distributions.
    max_chunk_rows = min(_MAX_SINGLE_ROW_START, (_MAX_ACTIVE_BLOCKS - E + 1) * _BLOCK_M)

    # Fast single-shot path (Decode & standard prefill chunks): zero host sync, 100% ACLGraph-safe.
    if num_tokens <= max_chunk_rows:
        output, backend = _invoke_tp_fused_mlp(
            x,
            x_sf_i16,
            counts,
            w13,
            w13_sf,
            w2,
            w2_sf,
            inter_fp8,
            inter_sf,
            meta_buf,
            clamp_val,
        )
        logger.info_once(
            "[TP_FUSED_MLP] ENABLED backend=%s E=%d H=%d I=%d clamp=%s mode=single",
            backend,
            E,
            H,
            inter_size,
            clamp_val,
        )
        return output

    # Device-only chunked fallback: slice sorted rows into fixed windows of at most
    # max_chunk_rows and compute per-expert window intersections entirely on device
    # without any host-device synchronization. The kernel skips zero-count experts
    # and computes each token row independently across window boundaries.
    output = torch.empty((num_tokens, H), dtype=torch.bfloat16, device=device)
    backend = "none"
    cum_end = torch.cumsum(counts, dim=0)
    cum_start = cum_end - counts
    for row_start in range(0, num_tokens, max_chunk_rows):
        row_end = min(row_start + max_chunk_rows, num_tokens)
        chunk_counts = (cum_end.clamp(max=row_end) - cum_start.clamp(min=row_start)).clamp(min=0)
        _, backend = _invoke_tp_fused_mlp(
            x[row_start:row_end],
            x_sf_i16[row_start:row_end],
            chunk_counts,
            w13,
            w13_sf,
            w2,
            w2_sf,
            inter_fp8,
            inter_sf,
            meta_buf,
            clamp_val,
            output[row_start:row_end],
        )

    logger.info_once(
        "[TP_FUSED_MLP] ENABLED backend=%s E=%d H=%d I=%d clamp=%s mode=chunked",
        backend,
        E,
        H,
        inter_size,
        clamp_val,
    )
    return output
