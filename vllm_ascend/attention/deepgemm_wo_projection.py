# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional DeepGEMM output projection for DeepSeek V4.1."""

import os
from functools import cache
from pathlib import Path

import torch
import torch_npu
from filelock import FileLock
from vllm.config import get_current_vllm_config

from vllm_ascend.utils import is_deepseek_v41, oproj_tp_enable, use_deepgemm_output_projection

# DeepGEMM specializes one single-tile kernel per 16 rows and passes the actual M at launch.
_WO_TILE_ROWS = 16
_WO_MAX_ROWS = 256


@cache
def _warmup_wo_kernels(device: torch.device) -> None:
    """Populate the vendor disk cache before graph capture or eager traffic starts."""
    from vllm_ascend.third_party.deepgemm import load_deepgemm

    dg = load_deepgemm()
    # The loader sets DG_JIT_CACHE_DIR when neither vendor override is present.
    cache_root = Path(os.environ.get("DG_JIT_CACHE_DIR") or os.environ["DJ_JIT_CACHE_DIR"])
    with torch.npu.device(device), FileLock(cache_root / "v41f_wv_o_proj.warmup.lock"):
        dry_run = dg._C.get_dry_run()
        try:
            dg._C.set_dry_run(True)
            # Upstream's compile-only API checks the usual shapes/strides on meta tensors.
            with torch.device("meta"):
                wa = (
                    torch.empty((8, 1024, 4096), dtype=torch.float8_e4m3fn),
                    torch.empty((8, 64, 1024), dtype=torch.int16).transpose(1, 2),
                )
                wb = (
                    torch.empty((5120, 8192), dtype=torch.float8_e4m3fn),
                    torch.empty((128, 5120), dtype=torch.int16).T,
                )
                for rows in range(_WO_TILE_ROWS, _WO_MAX_ROWS + 1, _WO_TILE_ROWS):
                    x = (
                        torch.empty((rows, 8, 4096), dtype=torch.float8_e4m3fn),
                        torch.empty((8, 64, rows), dtype=torch.int16).permute(2, 0, 1),
                    )
                    dg.experimental.v41f_wv_o_proj(x, wa, wb, torch.empty((rows, 5120), dtype=torch.bfloat16))
        finally:
            dg._C.set_dry_run(dry_run)


def prepare_wo_weight(layer) -> None:
    """Prepare native weight views after the official MXFP8 weights are loaded."""
    config = get_current_vllm_config()
    parallel = config.parallel_config
    if (
        not is_deepseek_v41(config.model_config.hf_config)
        or not use_deepgemm_output_projection(config)
        or parallel.tensor_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.use_sequence_parallel_moe
        or oproj_tp_enable()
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

    _warmup_wo_kernels(weight.device)
    weight = weight.transpose(*dims)
    scale = scale.contiguous().view(torch.int16).squeeze(-1).transpose(*dims)
    if hasattr(layer, "_deepgemm_wo_weight"):
        # Graphs retain the original addresses across an in-place weight reload.
        layer._deepgemm_wo_weight[0].copy_(weight)
        layer._deepgemm_wo_weight[1].copy_(scale)
    else:
        layer._deepgemm_wo_weight = (weight.contiguous(), scale)


def pack_activation_scale(scale: torch.Tensor) -> torch.Tensor:
    """Pack adjacent E8M0 bytes with the token dimension at stride one."""
    words = scale.view(torch.uint8).view(torch.int16).squeeze(-1)
    return words.permute(1, 2, 0).contiguous().permute(2, 0, 1)


def try_project_wo(projector, x: torch.Tensor, out: torch.Tensor, *, packed_scale: torch.Tensor | None = None) -> bool:
    """Project BF16 or native FlashMLA FP8 activations into the caller's output."""
    m = x.shape[0]
    if (
        not 0 < m <= _WO_MAX_ROWS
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

    if packed_scale is None:
        if x.dtype != torch.bfloat16 or x.shape != (m, 64, 512):
            return False
        fp8, scale = torch_npu.npu_dynamic_mx_quant(x.view(m, 8, 4096), dst_type=torch.float8_e4m3fn)
        operands = fp8, pack_activation_scale(scale)
    else:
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
        operands = x, packed_scale
    load_deepgemm().experimental.v41f_wv_o_proj(operands, wo_a, wo_b, out)
    return True
