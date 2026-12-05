# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional DeepGEMM output projection for DeepSeek V4.1."""

from functools import cache

import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.logger import logger
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from vllm_ascend.utils import is_deepseek_v41


@cache
def _wo_cache_ready(device):
    from vllm_ascend.models.deepseek_v41.input_projections import load_deepgemm, scan_projection_kernels
    from vllm_ascend.third_party.deepgemm import has_bundled_deepgemm

    if not has_bundled_deepgemm():
        return False
    dg = load_deepgemm()
    try:
        scan_projection_kernels(dg, device, cache_only=True, c2_rows=0, qkv_rows=0, wo=True)
    except dg._C.ProjectionCacheMiss as exc:
        logger.warning("FlashMLA WoA/WoB is using standard projections: %s", exc)
        return False
    return True


def prepare_wo_weight(layer) -> None:
    """Keep packed weight addresses stable across reloads after graph capture."""
    config = get_current_vllm_config_or_none()
    if (
        config is None
        or config.attention_config.backend is not AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41
        or not is_deepseek_v41(config.model_config.hf_config)
        or layer.bias is not None
    ):
        return
    weight, scale = layer.weight.detach(), layer.weight_scale.detach()
    if weight.device.type != "npu" or weight.dtype != torch.float8_e4m3fn or scale.dtype != torch.uint8:
        return
    if layer.prefix.endswith(".wo_a") and weight.shape == (8, 4096, 1024) and scale.shape == (8, 64, 1024, 2):
        dims = (1, 2)
    elif layer.prefix.endswith(".wo_b") and weight.shape == (8192, 5120) and scale.shape == (128, 5120, 2):
        dims = (0, 1)
    else:
        return

    if not _wo_cache_ready(weight.device):
        return
    weight = weight.transpose(*dims)
    scale = scale.contiguous().view(torch.int16).squeeze(-1).transpose(*dims)
    if hasattr(layer, "_deepgemm_wo_weight"):
        # Graphs retain the original addresses across an in-place weight reload.
        layer._deepgemm_wo_weight[0].copy_(weight)
        layer._deepgemm_wo_weight[1].copy_(scale)
    else:
        layer._deepgemm_wo_weight = (weight.contiguous(), scale)


def try_project_wo(projector, x: torch.Tensor, out: torch.Tensor, *, packed_scale: torch.Tensor | None) -> bool:
    """Project native FlashMLA FP8 activations into the caller's output."""
    from vllm_ascend.models.deepseek_v41.input_projections import WO_MAX_ROWS

    m = x.shape[0]
    if (
        packed_scale is None
        or not 0 < m <= WO_MAX_ROWS
        or x.device.type != "npu"
        or not projector.support_fp8_attention
        or projector.enable_pcp_o_proj_weight_sharding
        or not x.is_contiguous()
        or out.dtype != torch.bfloat16
        or out.shape != (m, 5120)
        or not out.is_contiguous()
        or out.storage_offset() % 16
    ):
        return False
    wo_a = getattr(projector.wo_a, "_deepgemm_wo_weight", None)
    wo_b = getattr(projector.wo_b, "_deepgemm_wo_weight", None)
    if wo_a is None or wo_b is None or any(t.device != x.device for t in (out, *wo_a, *wo_b)):
        return False

    from vllm_ascend.third_party.deepgemm import load_deepgemm

    if (
        x.dtype != torch.float8_e4m3fn
        or x.shape != (m, 8, 4096)
        or packed_scale.device != x.device
        or packed_scale.dtype != torch.int16
        or packed_scale.shape != (m, 8, 64)
        or packed_scale.stride(0) != 1
        or packed_scale.stride(2) < m
        or packed_scale.stride(1) != 64 * packed_scale.stride(2)
    ):
        return False
    dg = load_deepgemm()
    try:
        dg.experimental.v41f_wv_o_proj((x, packed_scale), wo_a, wo_b, out)
    except dg._C.ProjectionCacheMiss as exc:
        logger.warning_once("FlashMLA WoA/WoB is using standard projections: %s", exc)
        return False
    return True
