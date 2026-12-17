# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Ascend 950DT (dav-3510) fused TP-MoE MLP kernel (GMM1 + ClippedSwiGLU +
# MXFP8 Quant + GMM2) with zero-padding I=288 support for DeepSeek-V4.1
# (EP=0, pure TP MoE). Strictly gated to DeepSeek-V4.1 models.

from __future__ import annotations

import importlib
import os
from typing import Any

import torch
import torch_npu

from vllm_ascend.ops.triton.moe_init_routing_triton import is_dsv41_model
from vllm_ascend.quantization.quant_type import QuantType

_CUSTOM_OP_LOAD_TRIED = False


def _has_tp_fused_mlp_op() -> bool:
    global _CUSTOM_OP_LOAD_TRIED
    ns = getattr(torch.ops, "_C_ascend", None)
    if ns is not None and hasattr(ns, "npu_tp_moe_fused_mlp"):
        return True
    if not _CUSTOM_OP_LOAD_TRIED and not torch.compiler.is_compiling():
        _CUSTOM_OP_LOAD_TRIED = True
        try:
            from vllm_ascend.utils import bootstrap_custom_op_env

            bootstrap_custom_op_env()
            importlib.import_module("vllm_ascend.vllm_ascend_C")
        except Exception:
            return False
        ns = getattr(torch.ops, "_C_ascend", None)
        return ns is not None and hasattr(ns, "npu_tp_moe_fused_mlp")
    return False

_SUPPORTED_HIDDEN = 5120
_SUPPORTED_INTER = 288
_MAX_EXPERTS = 512
_MAX_ACTIVE_BLOCKS = 2048
_BLOCK_M = 32
_MAX_N1_BLOCKS = 5
_META_BUF_U64 = 230912
_MAX_SINGLE_ROW_START = 65535

# Persistent per-device workspace (pre-allocated at weight-loading time so
# ACLGraph capture never captures workspace creation or meta_buf zeroing).
_WORKSPACES: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_LOGGED_TRANSFORM: set[tuple[int, int]] = set()
_LOGGED_RUN: set[tuple[int, int, str]] = set()


def is_tp_fused_mlp_enabled() -> bool:
    if os.environ.get("VLLM_ASCEND_DISABLE_TP_FUSED_MLP", "0") == "1":
        return False
    if not is_dsv41_model():
        return False
    return _has_tp_fused_mlp_op()


def _check_vllm_config_eligible() -> bool:
    try:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
    except Exception:
        vllm_config = None
    if vllm_config is None:
        return True
    if getattr(vllm_config, "lora_config", None) is not None:
        return False
    try:
        from vllm_ascend.ascend_forward_context import use_cann_megamoe

        if use_cann_megamoe(vllm_config):
            return False
    except Exception:
        pass
    return True


_LOGGED_ALLOW_UNPADDED = False


def can_allow_unpadded_tp_fused_mlp_for_layer(
    layer: torch.nn.Module,
    quant_type: QuantType,
    intermediate_size_per_partition: int,
) -> bool:
    """Return True when W4A8-MXFP4 shape validation may allow unpadded I=288
    because DSV4.1 tp_moe_fused_mlp will handle this layer."""
    global _LOGGED_ALLOW_UNPADDED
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
    ok = True
    if ok and not _LOGGED_ALLOW_UNPADDED:
        _LOGGED_ALLOW_UNPADDED = True
        print(
            f"[TP_FUSED_MLP] Allowing unpadded W4A8-MXFP4 I={intermediate_size_per_partition} "
            f"(H={hidden_size}, E={getattr(moe_config, 'num_experts', 0)}, "
            f"tp={getattr(moe_parallel_config, 'tp_size', 1)}, ep={getattr(moe_parallel_config, 'ep_size', 1)})",
            flush=True,
        )
    return ok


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

    E, two_I, half_H = w13.shape
    H = half_H * 2
    I = two_I // 2
    if E <= 0 or E > _MAX_EXPERTS or H != _SUPPORTED_HIDDEN or I != _SUPPORTED_INTER:
        return False
    if two_I != 2 * I:
        return False
    if tuple(w2.shape) != (E, H, I // 2):
        return False
    if tuple(s13.shape) != (E, 2 * I, H // 32):
        return False
    if tuple(s2.shape) != (E, H, I // 32):
        return False
    return True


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
    if not valid.all().item():
        raise ValueError("FP4 weight scale exponent must be in [0..248, 255]")
    return torch.where(exp == 255, exp, exp + 6)


def _transform_weights_i288(
    w13_nd: torch.Tensor,
    w13_sf_u8: torch.Tensor,
    w2_nd: torch.Tensor,
    w2_sf_u8: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    E, two_I, half_H = w13_nd.shape
    I = two_I // 2
    assert I == 288 and half_H == 2560

    gate = w13_nd[:, :I, :]
    up = w13_nd[:, I:, :]
    g_full = gate[:, :256, :].reshape(E, 4, 64, half_H)
    u_full = up[:, :256, :].reshape(E, 4, 64, half_H)
    w13_full = (
        torch.stack((g_full, u_full), dim=2)
        .reshape(E, 4, 128, half_H // 16, 16)
        .transpose(-3, -2)
        .contiguous()
    )
    w13_tail = (
        torch.cat((gate[:, 256:, :], up[:, 256:, :]), dim=1)
        .reshape(E, 64, half_H // 16, 16)
        .transpose(-3, -2)
        .contiguous()
    )
    w13_nz = torch.cat((w13_full.reshape(E, -1), w13_tail.reshape(E, -1)), dim=1).contiguous()
    del g_full, u_full, w13_full, w13_tail
    w13_nz = w13_nz.view(E, two_I, half_H)

    w13_sf_i16 = _scale_fp4_weight_sf_plus6_u8(w13_sf_u8).contiguous().view(torch.int16)
    sf_g = w13_sf_i16[:, :I, :]
    sf_u = w13_sf_i16[:, I:, :]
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
    w13_sf_nz = w13_sf_nz.view(E, two_I, 80)

    w2_nz = w2_nd.reshape(E, 20, 256, 9, 16).transpose(-3, -2).contiguous().view(E, 5120, I // 2)

    w2_sf_p6 = _scale_fp4_weight_sf_plus6_u8(w2_sf_u8)
    pad_byte = torch.full((E, 5120, 1), 0x7F, dtype=torch.uint8, device=w2_sf_u8.device)
    w2_sf_nz = (
        torch.cat((w2_sf_p6, pad_byte), dim=-1)
        .contiguous()
        .view(torch.int16)
        .reshape(E, 20, 256, 5)
        .transpose(-1, -2)
        .contiguous()
    )
    del w2_sf_p6, pad_byte
    return w13_nz, w13_sf_nz, w2_nz, w2_sf_nz


def prepare_tp_fused_mlp_weights(layer: torch.nn.Module) -> None:
    """Transform layer FP4 weights & E8M0 scales in-place for tp_moe_fused_mlp."""
    w13_nd = layer.w13_weight.data.contiguous().view(torch.uint8)
    w13_sf_u8 = layer.w13_weight_scale.data.contiguous().view(torch.uint8)
    w2_nd = layer.w2_weight.data.contiguous().view(torch.uint8)
    w2_sf_u8 = layer.w2_weight_scale.data.contiguous().view(torch.uint8)

    E, two_I, half_H = w13_nd.shape
    H = half_H * 2
    I = two_I // 2

    if I != _SUPPORTED_INTER:
        raise ValueError(f"Unsupported intermediate size for tp_moe_fused_mlp: {I}")
    w13_nz, w13_sf_nz, w2_nz, w2_sf_nz = _transform_weights_i288(w13_nd, w13_sf_u8, w2_nd, w2_sf_u8)

    layer.w13_weight.data = w13_nz
    layer.w13_weight_scale.data = w13_sf_nz
    layer.w2_weight.data = w2_nz
    layer.w2_weight_scale.data = w2_sf_nz
    layer._tp_fused_mlp_cfg = (E, H, I)

    # Pre-allocate persistent per-device workspace now (outside ACLGraph capture).
    _ensure_workspace(w13_nz.device)

    key = (E, I)
    if key not in _LOGGED_TRANSFORM:
        _LOGGED_TRANSFORM.add(key)
        print(
            f"[TP_FUSED_MLP] TRANSFORMED E={E} H={H} I={I} "
            f"w13_mib={w13_nz.nbytes / (1024 * 1024):.2f} w2_mib={w2_nz.nbytes / (1024 * 1024):.2f}",
            flush=True,
        )


def run_tp_fused_mlp(mlp_compute_input: Any) -> torch.Tensor:
    """Execute fused GMM1 + ClippedSwiGLU + MXFP8 Quant + GMM2 on Ascend 950DT."""
    layer = mlp_compute_input.layer
    E, H, I = layer._tp_fused_mlp_cfg
    x = mlp_compute_input.hidden_states
    N = x.shape[0]
    device = x.device

    if N == 0:
        return torch.empty((0, H), dtype=torch.bfloat16, device=device)

    dyn_scale = mlp_compute_input.dynamic_scale
    if dyn_scale is None or x.dtype != torch.float8_e4m3fn:
        x, dyn_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
    if not x.is_contiguous():
        x = x.contiguous()
    if not dyn_scale.is_contiguous():
        dyn_scale = dyn_scale.contiguous()
    x_sf_i16 = dyn_scale.view(torch.uint8).reshape(N, H // 32).view(torch.int16)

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

    # Fast single-shot path (Decode & small/medium batches): zero host sync, 100% ACLGraph-safe.
    # Upper bound on ActiveBlocks for any routing distribution is E + (N - 1) // BLOCK_M.
    if (E + (N - 1) // _BLOCK_M) <= _MAX_ACTIVE_BLOCKS and N <= _MAX_SINGLE_ROW_START:
        output = torch.ops._C_ascend.npu_tp_moe_fused_mlp(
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
        key = (E, I, "single")
        if key not in _LOGGED_RUN:
            _LOGGED_RUN.add(key)
            print(
                f"[TP_FUSED_MLP] ENABLED E={E} H={H} I={I} N={N} clamp={clamp_val} mode=single",
                flush=True,
            )
        return output

    # Chunked Eager Prefill path: splits arbitrary large N into contiguous expert/row
    # chunks within _MAX_ACTIVE_BLOCKS and _MAX_SINGLE_ROW_START, reusing the same op & workspace.
    output = torch.empty((N, H), dtype=torch.bfloat16, device=device)
    counts_cpu = counts.cpu().tolist()
    max_single_expert_rows = _MAX_ACTIVE_BLOCKS * _BLOCK_M
    row_off = 0
    e_idx = 0
    while e_idx < E:
        c0 = int(counts_cpu[e_idx])
        if c0 == 0:
            e_idx += 1
            continue
        if c0 > max_single_expert_rows:
            rem = c0
            while rem > 0:
                sub = min(rem, max_single_expert_rows)
                sub_counts = torch.tensor([sub], dtype=torch.int64, device=device)
                torch.ops._C_ascend.npu_tp_moe_fused_mlp(
                    x[row_off : row_off + sub],
                    x_sf_i16[row_off : row_off + sub],
                    sub_counts,
                    w13[e_idx : e_idx + 1],
                    w13_sf[e_idx : e_idx + 1],
                    w2[e_idx : e_idx + 1],
                    w2_sf[e_idx : e_idx + 1],
                    inter_fp8,
                    inter_sf,
                    meta_buf,
                    clamp_val,
                    output[row_off : row_off + sub],
                )
                row_off += sub
                rem -= sub
            e_idx += 1
            continue

        # Greedily pack contiguous experts [e_start, e_end) within block and row limits.
        e_start = e_idx
        chunk_blocks = 0
        chunk_rows = 0
        while e_idx < E:
            c = int(counts_cpu[e_idx])
            if c == 0:
                e_idx += 1
                continue
            b = (c + _BLOCK_M - 1) // _BLOCK_M
            if chunk_blocks + b > _MAX_ACTIVE_BLOCKS or chunk_rows + c > _MAX_SINGLE_ROW_START:
                break
            chunk_blocks += b
            chunk_rows += c
            e_idx += 1

        if chunk_rows > 0:
            e_end = e_idx
            torch.ops._C_ascend.npu_tp_moe_fused_mlp(
                x[row_off : row_off + chunk_rows],
                x_sf_i16[row_off : row_off + chunk_rows],
                counts[e_start:e_end],
                w13[e_start:e_end],
                w13_sf[e_start:e_end],
                w2[e_start:e_end],
                w2_sf[e_start:e_end],
                inter_fp8,
                inter_sf,
                meta_buf,
                clamp_val,
                output[row_off : row_off + chunk_rows],
            )
            row_off += chunk_rows

    key = (E, I, "chunked")
    if key not in _LOGGED_RUN:
        _LOGGED_RUN.add(key)
        print(
            f"[TP_FUSED_MLP] ENABLED E={E} H={H} I={I} N={N} clamp={clamp_val} mode=chunked",
            flush=True,
        )
    return output
