# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dispatch projected GLM-5.3-Flash gates and QKV to the fused KDA core."""

import torch
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import ForwardContext
from vllm.logger import logger
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from vllm_ascend.attention.utils import (
    maybe_save_kv_layer_to_connector,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.tilelang import HAS_TILELANG

_PACKED_INPUTS_KEY = "glm53_flash_fused_kda_inputs"
_MAX_BATCH = 10
_MAX_VERIFY_TOKENS = 8


def supports_fused_kda(layer, config: VllmConfig) -> bool:
    return (
        HAS_TILELANG
        and get_current_hardware_profile().supports(HardwareCapability.TILELANG_KDA_VERIFY)
        and layer.use_recoverssm
        and layer.tp_size == layer.pcp_size == 1
        and layer.projection_tp is None
        and (layer.hidden_size, layer.num_heads, layer.head_dim, layer.conv_size) == (4096, 64, 128, 4)
        and config.lora_config is None
    )


def try_fused_kda(
    layer,
    projected: torch.Tensor,
    f_gate: torch.Tensor,
    g_gate: torch.Tensor,
    out: torch.Tensor,
    metadata: GDNAttentionMetadata | None,
    context: ForwardContext,
) -> bool:
    if (
        context.cudagraph_runtime_mode != CUDAGraphMode.NONE
        or not isinstance(metadata, GDNAttentionMetadata)
        or metadata.num_prefills
        or metadata.num_decodes
        or not 1 <= metadata.num_spec_decodes <= _MAX_BATCH
        or metadata.num_actual_tokens != projected.shape[0]
        or projected.device.type != "npu"
        or layer._merged_conv_weight is None
        or torch.npu.is_current_stream_capturing()
    ):
        return False

    batch = metadata.num_spec_decodes
    tokens, remainder = divmod(metadata.num_actual_tokens, batch)
    if remainder or not 2 <= tokens <= min(layer.num_spec + 1, _MAX_VERIFY_TOKENS):
        return False
    records = layer.recoverssm_records
    assert records is not None
    decay_cache, normalized_key_cache = records.decay_cache, records.normalized_key_cache
    if decay_cache is None or normalized_key_cache is None:
        return False
    conv, state = layer.kv_cache
    history = conv.size(-1 if layer._conv_state_dim_first else -2)
    max_accepted = history - 2
    if (
        tokens > min(max_accepted, records.correction.size(2), records.key_gate.size(2))
        or batch > min(records.correction.size(0), records.key_gate.size(0))
        or not records.key_gate.is_contiguous()
        or not decay_cache.is_contiguous()
        or not normalized_key_cache.is_contiguous()
    ):
        return False
    rows = metadata.num_actual_tokens
    if (
        projected.shape != (rows, 24896)
        or f_gate.shape != (1, rows, 64, 128)
        or g_gate.shape != (rows, 64, 128)
        or out.shape != (1, rows, 64, 128)
        or any(
            t.dtype != torch.bfloat16 or t.device != conv.device or not t.is_contiguous()
            for t in (projected, f_gate, g_gate, out)
        )
    ):
        return False

    from vllm_ascend.ops.tilelang.megaKda.kda import FusedKDAVerify

    binding = layer._fused_kda_binding
    needs_binding = binding is None or binding[0] is not conv or binding[1] is not state or binding[2] is not records
    if needs_binding and not FusedKDAVerify.supports_tuned_device(projected.device):
        layer._enable_fused_kda = False
        return False

    cache_bounds = (conv.size(0), state.size(0), max_accepted)
    packed = _get_fused_kda_inputs(context, metadata, tokens, cache_bounds)
    if packed is None:
        return False

    if needs_binding:
        try:
            verify = FusedKDAVerify(layer, records_by_request=True)
        except ValueError as exc:
            logger.warning_once("GLM KDA TileLang cache binding rejected: %s", exc)
            layer._enable_fused_kda = False
            return False
        binding = layer._fused_kda_binding = (conv, state, records, verify)

    wait_for_kv_layer_from_connector(layer.prefix)
    binding[3](projected, f_gate.view(rows, -1), g_gate.view(rows, -1), packed, out.view(rows, -1))
    maybe_save_kv_layer_to_connector(layer.prefix, [])
    return True


def _get_fused_kda_inputs(
    context: ForwardContext, metadata: GDNAttentionMetadata, tokens: int, cache_bounds: tuple[int, int, int]
) -> torch.Tensor | None:
    # ForwardContext is recreated for each step, even when metadata buffers are reused.
    cache = context.additional_kwargs.setdefault(_PACKED_INPUTS_KEY, {})
    key = (id(metadata), tokens, cache_bounds)
    if key not in cache:
        cache[key] = _prepare_fused_kda_inputs(metadata, tokens, cache_bounds)
    return cache[key]


def _prepare_fused_kda_inputs(
    metadata: GDNAttentionMetadata, tokens: int, cache_bounds: tuple[int, int, int]
) -> torch.Tensor | None:
    batch = metadata.num_spec_decodes
    indices = metadata.spec_state_indices_tensor
    spec = getattr(metadata, "spec_decode_metadata", None)
    if indices is None or spec is None:
        return None
    conv = spec.spec_causal_conv1d
    pages = conv.cache_indices
    if pages.ndim == 2:
        pages = pages[:, 0]
    positions = metadata.spec_query_start_loc
    if (
        positions is None
        or positions.numel() != batch + 1
        or indices.size(0) != batch
        or pages.numel() != batch
        or conv.num_accepted_tokens.numel() != batch
    ):
        return None
    checkpoint = indices[:, 0]
    accepted = conv.num_accepted_tokens
    max_conv, max_state, max_accepted = cache_bounds
    # Only real, uniform requests with allocated pages can enter this kernel.
    # Check once per cache group, whose metadata is shared across its layers.
    valid = (
        ((pages > 0) & (pages < max_conv)).all()
        & ((checkpoint > 0) & (checkpoint < max_state)).all()
        & ((accepted >= 1) & (accepted <= max_accepted)).all()
        & (positions[0] == 0)
        & ((positions[1:] - positions[:-1]) == tokens).all()
    )
    if not valid.item():
        return None
    return torch.stack((pages, checkpoint, accepted)).to(torch.int32)
