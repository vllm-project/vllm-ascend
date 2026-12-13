# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adapt the shared MXFP QFA call sites to the FlashInfer Ascend C4A4 API."""

import inspect
from importlib import import_module

import torch
import torch_npu

from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND


def validate_static_v_scale_support() -> None:
    try:
        qfa = import_module("flashinfer").quant_flash_attn
        if "v_descale_mode" in inspect.signature(qfa).parameters:
            return
    except (AttributeError, ImportError, TypeError, ValueError) as exc:
        raise RuntimeError("mxfp4_static_v_scale requires FlashInfer Ascend QFA with v_descale_mode") from exc
    raise RuntimeError("mxfp4_static_v_scale requires FlashInfer Ascend QFA with v_descale_mode")


def metadata_supports_graph_capture() -> bool:
    try:
        runtime = import_module("flashinfer.runtime")
        capability, _ = runtime.get_global_registry().graph_requirements(
            "ascendc/attention/quant_flash_attn_metadata/native/Ascend950"
        )
        return capability == runtime.GraphCapability.CAPTURE_SAFE
    except (AttributeError, ImportError, KeyError):
        # Older wheels may not declare a graph-safe metadata implementation.
        return False


def _nd_query_bytes(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.device.type != "npu" or int(torch_npu.get_npu_format(tensor)) == ACL_FORMAT_FRACTAL_ND:
        return tensor
    # TorchNPU may tag contiguous MX scale tensors as NCHW. Allocate flat
    # bytes first for ND and preserve the FP4 or E8M0 payload exactly.
    packed = tensor.view(torch.uint8)
    flat_bytes = packed.new_empty((packed.numel(),)).view(packed.shape)
    return flat_bytes.copy_(packed).view(tensor.dtype)


def quant_flash_attn_metadata(
    num_heads_q, num_heads_kv, head_dim, quant_mode, *, cu_seqlens_kv, win_left, win_right, **kwargs
):
    if cu_seqlens_kv is not None or (win_left, win_right) != (-1, -1):
        raise ValueError("FlashInfer C4A4 requires paged KV and unrestricted windows")
    return import_module("flashinfer").quant_flash_attn_metadata(
        num_heads_q, num_heads_kv, head_dim, quant_mode=quant_mode, backend="ascendc", **kwargs
    )


def quant_flash_attn(q, k, v, q_descale, k_descale, v_descale, quant_mode, *, p_scale, cu_seqlens_kv, sinks, **kwargs):
    if p_scale is not None or cu_seqlens_kv is not None or sinks is not None:
        raise ValueError("FlashInfer C4A4 requires paged KV and internal P scaling")
    return import_module("flashinfer").quant_flash_attn(
        _nd_query_bytes(q),
        k,
        v,
        _nd_query_bytes(q_descale),
        k_descale,
        v_descale,
        quant_mode=quant_mode,
        backend="ascendc",
        **kwargs,
    )
