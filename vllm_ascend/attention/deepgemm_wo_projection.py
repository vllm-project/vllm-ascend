# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-layout output weights for DeepSeek V4.1 FlashMLA PD Decode."""

from functools import cache

import torch

from vllm_ascend.models.deepseek_v41.input_projections import (
    MX_GROUP_SIZE,
    WO_MAX_ROWS,
    load_deepgemm,
    scan_projection_kernels,
)

_WO_CUBE_CORES = 32
_WO_GROUPS = 8
_WO_GROUP_IN = 4096
_WO_GROUP_OUT = 1024
_WO_HIDDEN = 5120
_WO_MID = _WO_GROUPS * _WO_GROUP_OUT


@cache
def _require_wo_cache(device) -> None:
    dg = load_deepgemm()
    with torch.npu.device(device):
        if dg._C.get_num_sms() != _WO_CUBE_CORES:
            raise RuntimeError("FlashMLA fused Wo on PD Decode requires 32 Cube cores")
    try:
        scan_projection_kernels(dg, device, cache_only=True, c2_rows=0, qkv_rows=0, wo=True)
    except dg._C.ProjectionCacheMiss as exc:
        raise RuntimeError(
            "FlashMLA fused Wo on PD Decode requires the matching cache. "
            "Install an Ascend 950 wheel built with --precompile-flashmla-projections."
        ) from exc


def prepare_wo_weight(layer, block_size: int) -> None:
    """Keep the checkpoint's FP8 storage and install its packed DeepGEMM scale."""
    weight, scale = layer.weight.detach(), layer.weight_scale.detach()
    if weight.device.type == "npu":
        _require_wo_cache(weight.device)
    if scale.dtype == torch.int16:
        # Postprocessing can be called on a layer that is already prepared.
        return
    is_wo_a = layer.prefix.endswith(".wo_a")
    rows, cols = (_WO_MID, _WO_GROUP_IN) if is_wo_a else (_WO_HIDDEN, _WO_MID)
    if (
        weight.shape != (rows, cols)
        or weight.dtype != torch.float8_e4m3fn
        or not weight.is_contiguous()
        or block_size <= 0
        or block_size % MX_GROUP_SIZE
        or scale.shape != (rows // block_size, cols // block_size)
        or layer.bias is not None
    ):
        raise ValueError(f"Unsupported FlashMLA fused Wo checkpoint layout for {layer.prefix}")
    if scale.dtype == torch.float8_e8m0fnu:
        scale = scale.view(torch.uint8)
    elif scale.dtype == torch.float32:
        scale = ((scale.view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
    elif scale.dtype != torch.uint8:
        raise ValueError(f"Unsupported FlashMLA fused Wo scale dtype for {layer.prefix}: {scale.dtype}")

    if block_size != MX_GROUP_SIZE:
        scale = scale.repeat_interleave(block_size, dim=0).repeat_interleave(block_size // MX_GROUP_SIZE, dim=1)
    if is_wo_a:
        weight = weight.view(_WO_GROUPS, _WO_GROUP_OUT, _WO_GROUP_IN)
        scale = scale.reshape(_WO_GROUPS, _WO_GROUP_OUT, cols // MX_GROUP_SIZE)
    scale = scale.contiguous().view(torch.int16).transpose(-1, -2).contiguous().transpose(-1, -2)
    layer.weight.data = weight
    layer.weight_scale.data = scale


def project_wo(projector, values: torch.Tensor, scale: torch.Tensor, out: torch.Tensor) -> None:
    project = load_deepgemm().experimental.v41f_wv_o_proj
    wa = (projector.wo_a.weight, projector.wo_a.weight_scale)
    wb = (projector.wo_b.weight, projector.wo_b.weight_scale)
    rows = values.shape[0]
    if rows <= WO_MAX_ROWS:
        project((values, scale), wa, wb, out)
        return
    for start in range(0, rows, WO_MAX_ROWS):
        stop = start + WO_MAX_ROWS
        # Preserve the parent's scale pitch in the chunk views.
        project((values[start:stop], scale[start:stop]), wa, wb, out[start:stop])
