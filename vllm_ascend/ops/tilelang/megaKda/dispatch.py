# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Substitute WholeKDA at the GLM-5.3-Flash KDA operator boundary."""

import torch
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import ForwardContext
from vllm.logger import logger
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from vllm_ascend.attention.utils import (
    maybe_save_kv_layer_to_connector,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.triton.kda.recoverssm import _kda_gate, _kda_l2_normalize

_PACKED_INPUTS_KEY = "glm53_flash_whole_kda_inputs"
_MAX_BATCH = 10
_MAX_VERIFY_TOKENS = 8


def supports_whole_kda(layer, config: VllmConfig) -> bool:
    return (
        HAS_TILELANG
        and layer.use_recoverssm
        and layer.tp_size == layer.pcp_size == 1
        and layer.projection_tp is None
        and (layer.hidden_size, layer.num_heads, layer.head_dim, layer.conv_size) == (4096, 64, 128, 4)
        and config.lora_config is None
    )


def try_whole_kda(
    layer, hidden_states: torch.Tensor, metadata: GDNAttentionMetadata | None, context: ForwardContext
) -> torch.Tensor | None:
    if (
        context.cudagraph_runtime_mode != CUDAGraphMode.NONE
        or not isinstance(metadata, GDNAttentionMetadata)
        or metadata.num_prefills
        or metadata.num_decodes
        or not 1 <= metadata.num_spec_decodes <= _MAX_BATCH
        or metadata.num_actual_tokens != hidden_states.shape[0]
        or hidden_states.device.type != "npu"
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
        or layer._merged_conv_weight is None
        or torch.npu.is_current_stream_capturing()
    ):
        return None

    batch = metadata.num_spec_decodes
    tokens, remainder = divmod(metadata.num_actual_tokens, batch)
    if remainder or not 2 <= tokens <= min(layer.num_spec + 1, _MAX_VERIFY_TOKENS):
        return None
    records = layer.recoverssm_records
    assert records is not None
    decay_cache, normalized_key_cache = records.decay_cache, records.normalized_key_cache
    if decay_cache is None or normalized_key_cache is None:
        return None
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
        return None
    weights = (
        (layer.in_proj_qkvbfg_a, (24896, 4096)),
        (layer.f_b_proj, (8192, 128)),
        (layer.g_b_proj, (8192, 128)),
        (layer.o_proj, (4096, 8192)),
    )
    if any(
        not isinstance(module.quant_method, UnquantizedLinearMethod)
        or module.weight.shape != shape
        or module.weight.dtype != torch.bfloat16
        for module, shape in weights
    ):
        return None

    from vllm_ascend.ops.tilelang.megaKda.kda import WholeKDA

    binding = layer._whole_kda_binding
    needs_binding = binding is None or binding[0] is not conv or binding[1] is not state or binding[2] is not records
    if needs_binding and not WholeKDA.supports_tuned_device(hidden_states.device):
        layer._enable_whole_kda = False
        return None

    cache_bounds = (conv.size(0), state.size(0), max_accepted)
    packed = _get_whole_kda_inputs(context, metadata, tokens, cache_bounds)
    if packed is None:
        return None

    if needs_binding:
        try:
            verify = WholeKDA(layer, vendor_gemm=True, records_by_request=True)
        except ValueError as exc:
            logger.warning_once("GLM KDA TileLang cache binding rejected: %s", exc)
            layer._enable_whole_kda = False
            return None
        binding = layer._whole_kda_binding = (conv, state, records, verify)

    wait_for_kv_layer_from_connector(layer.prefix)
    output = binding[3](hidden_states, packed)
    _write_commit_caches(
        records.key_gate,
        decay_cache,
        normalized_key_cache,
        layer.A_log,
        layer.dt_bias,
        layer.kda_lower_bound,
        batch,
        tokens,
    )
    maybe_save_kv_layer_to_connector(layer.prefix, [])
    return output


def _get_whole_kda_inputs(
    context: ForwardContext, metadata: GDNAttentionMetadata, tokens: int, cache_bounds: tuple[int, int, int]
) -> torch.Tensor | None:
    # ForwardContext is recreated for each step, even when metadata buffers are reused.
    cache = context.additional_kwargs.setdefault(_PACKED_INPUTS_KEY, {})
    key = (id(metadata), tokens, cache_bounds)
    if key not in cache:
        cache[key] = _prepare_whole_kda_inputs(metadata, tokens, cache_bounds)
    return cache[key]


def _prepare_whole_kda_inputs(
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

@triton.jit
def _write_commit_caches_kernel(
    key_gate,
    decay,
    normalized_key,
    a_log,
    dt_bias,
    lower_bound,
    HEADS: tl.constexpr,
    CAPACITY: tl.constexpr,
    DIM: tl.constexpr,
):
    request, head, token = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    dims = tl.arange(0, DIM)
    base = ((request * HEADS + head) * CAPACITY + token) * DIM
    k = tl.load(key_gate + 2 * base + dims).to(tl.float32)
    g = tl.load(key_gate + 2 * base + DIM + dims).to(tl.float32)
    bias = tl.load(dt_bias + head * DIM + dims)
    scale = tl.exp(tl.load(a_log + head))
    tl.store(normalized_key + base + dims, _kda_l2_normalize(k))
    tl.store(decay + base + dims, tl.exp(_kda_gate(g, bias, scale, lower_bound, True)))


def _write_commit_caches(
    key_gate: torch.Tensor,
    decay: torch.Tensor,
    normalized_key: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float,
    batch: int,
    tokens: int,
) -> None:
    """Write the normalized key and decay expected by the existing RecoverSSM commit."""
    _, heads, capacity, width = key_gate.shape
    _write_commit_caches_kernel[(batch, heads, tokens)](
        key_gate, decay, normalized_key, a_log, dt_bias, lower_bound, heads, capacity, width // 2
    )
