# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Eager context KV projection for the five-layer MiniMax Flash DSpark draft."""

from typing import TYPE_CHECKING, NamedTuple

import torch
from torch import nn

if TYPE_CHECKING:
    from vllm.config import VllmConfig

_NUM_LAYERS = 5
_GROUP_SIZE = 32


class _DSparkKV(NamedTuple):
    hidden: int
    heads: int
    dim: int
    sources: tuple


def can_build_dspark_kv(config: "VllmConfig") -> bool:
    """Require static, resident weights. Inference tensors have no mutation counter."""
    # Keep worker-only dependencies out of checkpoint header inspection.
    from vllm.model_executor.offloader.base import NoopOffloader, get_offloader

    from vllm_ascend.utils import is_rl_weight_update_enabled

    return (
        config.lora_config is None
        and not config.model_config.enable_sleep_mode
        and not is_rl_weight_update_enabled(config)
        and isinstance(get_offloader(), NoopOffloader)
    )


def _sources(projections: list[nn.Module]) -> tuple:
    # A Parameter can survive storage replacement, and ordinary in-place
    # updates can retain its address. Reload hooks also cover inference tensors.
    return tuple(
        (id(t), t.data_ptr(), None if t.is_inference() else t._version)
        for proj in projections
        for t in (proj.weight, proj.weight_scale)
    )


def _is_native_mxfp8(proj: nn.Module) -> bool:
    # Import the device methods only in the worker, after loading the draft.
    from vllm_ascend.quantization.method_adapters import AscendLinearMethod
    from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod

    return (
        type(proj.quant_method) is AscendLinearMethod
        and type(proj.quant_method.quant_method) is AscendW8A8MXFP8DynamicLinearMethod
        and proj.weight.device.type == "npu"
    )


def build_dspark_kv(model: nn.Module) -> _DSparkKV | None:
    """Validate after every post-load pass. Clear model._dspark_kv before reloading.

    DFlash's checkpoint loader already shards and stacks the K/V rows and
    their scales into a local ReplicatedLinear. Keep only metadata here so
    the loader owns the packed weights, their NZ format and their lifetime.
    """
    merged = getattr(model, "_context_kv_proj", None)
    if (
        not getattr(model, "_can_build_dspark_kv", False)
        or merged is None
        or model.quant_config is None
        or len(model.layers) != _NUM_LAYERS
        or not merged.disable_tp
        or merged.return_bias
    ):
        return None
    attns = [layer.self_attn for layer in model.layers]
    first = attns[0]
    heads, dim, q = first.num_kv_heads, first.head_dim, first.q_size
    kv = heads * dim
    offsets = [i * 2 * kv for i in range(_NUM_LAYERS + 1)]
    if min(heads, dim, q, merged.input_size) <= 0 or getattr(model, "_context_kv_offsets", None) != offsets:
        return None
    for attn in attns:
        if (
            (attn.q_size, attn.kv_size, attn.num_kv_heads, attn.head_dim) != (q, kv, heads, dim)
            or attn.qkv_proj.gather_output
            or attn.rotary_emb is not first.rotary_emb
        ):
            return None

    hidden = merged.input_size
    pair_width = 2 * _GROUP_SIZE
    scale_rows = (hidden + pair_width - 1) // pair_width
    projections = [merged, *(a.qkv_proj for a in attns)]
    for proj in projections:
        # A custom parallel op can change row ownership. Only unpadded native
        # QMM has the same activation quantization for all five local layers.
        if (
            not _is_native_mxfp8(proj)
            or getattr(proj, "custom_op", None) is not None
            or proj.bias is not None
            or not getattr(proj, "_already_called_process_weights_after_loading", False)
            or proj._mxfp8_gmm_nz_layout
            or any(proj.mxfp8_tp_padding)
        ):
            return None
        scheme = proj.quant_method.quant_method
        width = 2 * _NUM_LAYERS * kv if proj is merged else q + 2 * kv
        # Post-load scales pair two E8M0 group bytes per output column.
        if (
            scheme.group_size != _GROUP_SIZE
            or scheme.dynamic_mx_quant_scale_alg != merged.quant_method.quant_method.dynamic_mx_quant_scale_alg
            or proj.weight.shape != (hidden, width)
            or proj.weight.dtype != torch.float8_e4m3fn
            or proj.weight.device != merged.weight.device
            or proj.weight_scale.shape != (scale_rows, width, 2)
            or proj.weight_scale.dtype != torch.uint8
            or proj.weight_scale.device != merged.weight.device
        ):
            return None
    return _DSparkKV(hidden, heads, dim, _sources(projections))


def try_store_dspark_kv(
    model: nn.Module,
    normalized: torch.Tensor,
    context_positions: torch.Tensor,
    context_slot_mapping: torch.Tensor | list[torch.Tensor | None] | tuple[torch.Tensor | None, ...] | None,
    *,
    is_full_batch: bool = False,
) -> bool:
    """Return False before any writes unless the caller confirmed a real, unpadded full prefill."""
    packed = getattr(model, "_dspark_kv", None)
    if not is_full_batch or packed is None or torch.compiler.is_compiling() or torch.npu.is_current_stream_capturing():
        return False
    merged = model._context_kv_proj
    if (
        merged is None
        or normalized.ndim != 2
        or normalized.dtype != torch.bfloat16
        or normalized.device != merged.weight.device
        or normalized.shape[1] != packed.hidden
        or len(model.layers) != _NUM_LAYERS
    ):
        return False
    n = normalized.shape[0]
    slots = context_slot_mapping
    if not isinstance(slots, (list, tuple)):
        slots = (slots,) * _NUM_LAYERS
    if (
        not n
        or len(slots) != _NUM_LAYERS
        or any(
            not isinstance(t, torch.Tensor)
            or t.device != normalized.device
            or t.shape != (n,)
            or t.dtype not in (torch.int32, torch.int64)
            for t in (context_positions, *slots)
        )
    ):
        return False

    attns = [layer.self_attn for layer in model.layers]
    if packed.sources != _sources([merged, *(a.qkv_proj for a in attns)]):
        model._dspark_kv = None
        return False
    heads, dim = packed.heads, packed.dim
    rope = attns[0].rotary_emb
    table = getattr(rope, "cos_sin_cache", None)
    if (
        any(a.rotary_emb is not rope for a in attns)
        or table is None
        or table.device != normalized.device
        or table.ndim != 2
        or table.stride(1) != 1
        or table.shape[1] != rope.rotary_dim
        or rope.head_size != dim
        or not rope.is_neox_style
        or not 0 < rope.rotary_dim <= dim
        or rope.rotary_dim % 2
    ):
        return False

    # One native call quantizes the shared BF16 input once and projects
    # [K0, V0, ..., K4, V4]. Keep each Gemma norm's own weight and rounding.
    kv = merged(normalized).view(n, _NUM_LAYERS, 2, heads, dim)
    keys = torch.cat([a.k_norm(kv[:, i, 0]) for i, a in enumerate(attns)], dim=1)
    # Pack heads within tokens. Query-only Ascend RoPE can return a fresh tensor.
    rotated, _ = rope(context_positions.contiguous(), keys.view(n, -1), None)
    keys = rotated.view(n, _NUM_LAYERS, heads, dim).transpose(0, 1).contiguous()
    for i, attn in enumerate(attns):
        inner = attn.attn
        inner.impl.do_kv_cache_update(inner, keys[i], kv[:, i, 1], inner.kv_cache, slots[i])
    return True
