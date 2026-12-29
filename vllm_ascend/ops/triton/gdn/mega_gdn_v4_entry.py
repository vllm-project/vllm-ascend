# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Select the packed Triton front end only for #27162 Chunked Verify."""

import torch
from vllm.logger import logger

from vllm_ascend.models.qwen_gdn_recoverssm import is_qwen3_5_moe_gdn_target
from vllm_ascend.ops.tilelang.gdn_recoverssm_adapter import _resolve_ops, uses_tilelang_gdn_recovery


def eligible_layer(layer) -> bool:
    """Check static conditions at model construction, before JIT registration."""
    config = layer.vllm_config
    return (
        layer.use_gdn_recoverssm
        and is_qwen3_5_moe_gdn_target(config)
        and uses_tilelang_gdn_recovery(config)
        and layer.tp_size == 1
        and layer.num_spec == 3
        and (layer.num_k_heads, layer.num_v_heads, layer.head_k_dim, layer.head_v_dim) == (16, 32, 128, 128)
        and layer.conv_kernel_size == 4
        and layer.conv1d.bias is None
        and layer.activation in ("silu", "swish")
        and getattr(layer, "beta_scale", 1.0) == 1.0
        and not layer.gqa_interleaved_layout
        and not hasattr(layer, "in_proj_qkv")
        and getattr(layer.out_proj, "pcp_group", None) is None
        and not getattr(layer, "_ascend_internal_checkpoint_enabled", False)
        and not getattr(config.speculative_config, "enable_adaptive_verification", False)
        and getattr(config.parallel_config, "prefill_context_parallel_size", 1) == 1
        and layer.norm.norm_before_gate
        and layer.norm.group_size in (None, 128)
        and layer.norm.activation in ("swish", "silu")
        and layer.norm.bias is None
    )


def _page_layout(tensor, shape, dtype):
    # Permit a shared KV pool with padding between pages.
    if tensor.shape != shape or tensor.dtype != dtype:
        return False
    span = 1
    for axis in range(len(shape) - 1, 0, -1):
        if tensor.stride(axis) != span:
            return False
        span *= shape[axis]
    return tensor.stride(0) >= span


def try_verify(layer, meta, proj, ba, weights, out) -> bool:
    """The caller owns connector hooks. Return False only before the first cache write."""
    if (
        not meta.num_spec_decodes
        or meta.num_decodes
        or meta.num_prefills
        or meta.checkpoint is not None
        or getattr(meta, "recoverssm_commit", None) is None
        or meta.spec_decode_metadata.use_upstream_conv
        or len(layer.kv_cache) != 3
        or not eligible_layer(layer)
    ):
        return False

    # RecoverSSM's builder supplies a shared checkpoint column, one-token
    # history shifts, cumulative offsets starting at zero and unique live pages.
    # Keep the live token count on device when the captured graph is replayed.
    desc = meta.spec_decode_metadata.spec_causal_conv1d
    offsets, ids = desc.query_start_loc, desc.cache_indices
    states = meta.spec_state_indices_tensor
    if ids is None or offsets is None or states is None or ids.ndim != 1 or states.ndim != 2:
        return False
    rows, tokens = ids.numel(), proj.shape[0]
    conv, checkpoint, replay = layer.kv_cache
    pages = conv.shape[0]
    if (
        not 0 < meta.num_actual_tokens <= tokens <= rows * 4
        or pages < 2
        or offsets.shape != (rows + 1,)
        or ids.dtype != torch.int32
        or offsets.dtype != torch.int32
        or ids.stride() != (1,)
        or offsets.stride() != (1,)
        or states.shape[0] < rows
        or states.shape[1] != 1
        or states.data_ptr() != ids.data_ptr()
        or states.stride(0) != 1
        or proj.device.type != "npu"
        or proj.device.index != torch.npu.current_device()
        or proj.stride() != (12288, 1)
        or ba.stride() != (64, 1)
    ):
        return False
    for tensor, shape in (
        (proj, (tokens, 12288)),
        (ba, (tokens, 64)),
        (out, (tokens, 32, 128)),
        (weights, (4, 8192)),
        (layer.norm.weight, (128,)),
    ):
        if tensor.shape != shape or tensor.dtype != torch.bfloat16 or not tensor.is_contiguous():
            return False
        if tensor.device != proj.device:
            return False
    for gate in (layer.A_log, layer.dt_bias):
        if gate.shape != (32,) or gate.stride() != (1,) or gate.dtype not in (torch.float32, torch.bfloat16):
            return False
        if gate.device != proj.device:
            return False
    if (
        any(t.device != proj.device for t in (conv, checkpoint, replay, offsets, ids))
        or not _page_layout(conv, (pages, 6, 8192), torch.bfloat16)
        or not _page_layout(checkpoint, (pages, 32, 128, 128), torch.bfloat16)
        or not _page_layout(replay, (pages, 32, 4, 257), torch.float32)
        or conv.stride(0) % 16
        or any(t.data_ptr() % 32 for t in (conv, checkpoint, proj, weights))
        or any(t.data_ptr() % 16 for t in (ids, offsets, out, layer.norm.weight))
    ):
        return False

    from vllm_ascend.ops.tilelang.gdn_recoverssm.verify import supports_chunked_verify
    from vllm_ascend.ops.triton.gdn.mega_gdn_v4 import is_ready, run_packed

    if torch.npu.is_current_stream_capturing() and not is_ready(conv, checkpoint, replay, layer.A_log, layer.dt_bias):
        return False
    kernels = _resolve_ops(checkpoint, 16, 4)
    if kernels is None or not supports_chunked_verify(
        4, "bfloat16", 2, tuple(checkpoint.stride()), checkpoint.storage_offset()
    ):
        return False

    run_packed(
        kernels,
        proj,
        ba,
        conv,
        checkpoint,
        replay,
        weights,
        offsets,
        ids,
        layer.A_log,
        layer.dt_bias,
        layer.norm,
        out,
    )
    logger.info_once("A5 MegaGDN V4 selected with TileLang Chunked Verify")
    return True
