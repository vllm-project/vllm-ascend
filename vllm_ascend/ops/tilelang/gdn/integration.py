# SPDX-License-Identifier: Apache-2.0
"""Automatic pure-prefill dispatch for precompiled A3 ChunkGDN."""

import math
from pathlib import Path

import torch
from vllm.logger import logger

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

from .compiler import find_bundle, load_specification
from .runtime import WorkspaceUnavailable, get_runtime
from .specification import Specification, validate_boundaries

HEAD_DIM = 128


def can_use_fused_prefill_mode(vllm_config) -> bool:
    transfer = vllm_config.kv_transfer_config
    return (
        vllm_config.parallel_config.prefill_context_parallel_size == 1
        and (transfer is None or transfer.is_kv_producer)
        and get_current_hardware_profile().supports(HardwareCapability.TILELANG_FUSED_GDN_PREFILL)
    )


def find_layer_bundle(layer) -> Path | None:
    """Keep the startup selection on the layer, including a missing bundle."""
    if not hasattr(layer, "_ascend_chunkgdn_bundle"):
        bundle = None
        gate = getattr(getattr(layer, "norm", None), "activation", None)
        if (
            gate in ("silu", "swish", "sigmoid")
            and layer.head_k_dim == layer.head_v_dim == HEAD_DIM
            and layer.num_k_heads % layer.tp_size == layer.num_v_heads % layer.tp_size == 0
        ):
            key_heads = layer.num_k_heads // layer.tp_size
            value_heads = layer.num_v_heads // layer.tp_size
            activation = "silu" if gate == "swish" else gate
            bundle = find_bundle(key_heads, value_heads, activation)
            if bundle is None:
                logger.info_once(
                    "No installed A3 ChunkGDN bundle for K=%d V=%d gate=%s; using framework GDN",
                    key_heads,
                    value_heads,
                    activation,
                )
        layer._ascend_chunkgdn_bundle = bundle
    return layer._ascend_chunkgdn_bundle


def prepare_fused_prefill_workspace(device, vllm_config):
    """Reserve the shared core/norm workspace once per installed specialization."""
    if not can_use_fused_prefill_mode(vllm_config):
        return

    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention

    from vllm_ascend.ops.gdn_checkpoint import uses_gdn_checkpoint_prefill

    bundles = set()
    for layer in vllm_config.compilation_config.static_forward_context.values():
        if not isinstance(layer, QwenGatedDeltaNetAttention) or uses_gdn_checkpoint_prefill(layer):
            continue
        bundle = find_layer_bundle(layer)
        if bundle is not None and bundle not in bundles:
            bundles.add(bundle)
            stream = torch.npu.current_stream(device).stream_id
            get_runtime(True, bundle).prepare_workspace(device, stream)
            logger.info("Prepared fused ChunkGDN workspace for %s on stream %s", bundle, stream)


def try_fused_prefill(layer, q, k, v, g, beta, initial, meta, output, z):
    is_a3 = get_current_hardware_profile().supports(HardwareCapability.TILELANG_FUSED_GDN_PREFILL)
    if not is_a3:
        return None
    bundle = find_layer_bundle(layer)
    if bundle is None:
        return None
    spec = load_specification(bundle)
    scale = k.shape[-1] ** -0.5
    supported, reason = is_supported(q, k, v, g, beta, initial, scale, meta, is_a3=is_a3, spec=spec)
    if not supported:
        logger.warning_once("Fused ChunkGDN prefill fallback: %s", reason)
        return None
    norm = layer.norm
    fuse_norm = (
        z is not None
        and norm.eps == 1e-6
        and norm.norm_before_gate
        and norm.group_size is None
        and (norm.activation == spec.activation or (spec.activation == "silu" and norm.activation == "swish"))
    )
    if fuse_norm:
        fuse_norm, _ = is_supported(
            q,
            k,
            v,
            g,
            beta,
            initial,
            scale,
            meta,
            is_a3=is_a3,
            post_norm=True,
            z=z,
            weight=norm.weight,
            spec=spec,
        )
    runtime = get_runtime(fuse_norm, bundle)
    try:
        result, state = runtime(
            q,
            k,
            v,
            g,
            beta,
            initial,
            scale,
            meta,
            output=output,
            z=z if fuse_norm else None,
            weight=norm.weight if fuse_norm else None,
            # The projections, state and destination are on this execution stream.
            stream_ordered=True,
        )
    except WorkspaceUnavailable as exc:
        logger.info_once("Using framework GDN on this stream: %s", exc)
        return None
    return result, state, fuse_norm


def is_supported(
    q, k, v, g, beta, initial_state, scale, meta, *, is_a3, post_norm=False, z=None, weight=None, spec=None
):
    spec = spec or Specification()
    key_heads, value_heads = spec.key_heads, spec.value_heads
    if not is_a3:
        return False, "requires_A3"
    if q.device.type != "npu" or any(t.device != q.device for t in [k, v, g, beta, initial_state]):
        return False, "device"
    if any(t.dtype != torch.bfloat16 for t in [q, k, v, beta]) or g.dtype != torch.float32:
        return False, "input_dtype"
    if meta is None or getattr(meta, "head_sharded_pcp", False):
        return False, "metadata_or_PCP"
    cu = getattr(meta, "cu_seqlens_host", None)
    if not isinstance(cu, (tuple, list)) or len(cu) < 2:
        return False, "host_boundaries"
    if cu[0] != 0 or any(a > b for a, b in zip(cu, cu[1:])):
        return False, "invalid_boundaries"
    sequences, tokens = len(cu) - 1, int(cu[-1])
    try:
        validate_boundaries(cu, spec)
    except ValueError:
        return False, "capacity"
    if not isinstance(scale, (int, float)) or not math.isclose(scale, HEAD_DIM**-0.5, rel_tol=1e-7):
        return False, "scale"
    for tensor, heads, dimension in [
        (q, key_heads, HEAD_DIM),
        (k, key_heads, HEAD_DIM),
        (v, value_heads, HEAD_DIM),
        (g, value_heads, None),
        (beta, value_heads, None),
    ]:
        shape = tuple(tensor.shape)
        rank = 3 if dimension else 2
        if len(shape) == rank + 1 and shape[0] == 1:
            shape = shape[1:]
        expected = (tokens, heads, dimension) if dimension else (tokens, heads)
        if shape != expected:
            return False, "heads_or_shape"
        strides = tuple(tensor.stride())[-rank:]
        span = 1 + sum((n - 1) * stride for n, stride in zip(shape, strides))
        if any(stride <= 0 or stride >= 2**31 for stride in strides):
            return False, "stride"
        if dimension and strides[-1] != 1:
            return False, "last_stride"
        if tokens and not 0 < span < 2**31:
            return False, "span"
    if (
        initial_state.dtype != torch.float32
        or not initial_state.is_contiguous()
        or tuple(initial_state.shape) != (sequences, value_heads, HEAD_DIM, HEAD_DIM)
    ):
        return False, "state_contract"
    if post_norm:
        if z is None or weight is None or z.device != q.device or weight.device != q.device:
            return False, "norm_inputs"
        if z.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
            return False, "norm_dtype"
        shape = tuple(z.shape)
        if len(shape) == 4 and shape[0] == 1:
            shape = shape[1:]
        if shape != (tokens, value_heads, HEAD_DIM) or tuple(weight.shape) != (HEAD_DIM,) or not weight.is_contiguous():
            return False, "norm_shape"
        strides = tuple(z.stride())[-3:]
        span = 1 + sum((n - 1) * s for n, s in zip(shape, strides))
        if strides[-1] != 1 or any(s <= 0 or s >= 2**31 for s in strides) or (tokens and not 0 < span < 2**31):
            return False, "norm_stride"
    return True, "supported"
