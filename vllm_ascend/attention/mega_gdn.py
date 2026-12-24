# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A3 Qwen3.8-27B TP2 fused GDN. Preserve the native mixed-batch path."""

import torch
import torch.nn.functional as F
import torch_npu
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.attention.utils import maybe_save_kv_layer_to_connector, wait_for_kv_layer_from_connector
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op

_ND = 2
_FRACTAL_NZ = 29
_NZ_K = 16
_NZ_N = 32


def _supported_projection(proj, shape):
    # At construction time weights are [out, in]. Dynamic INT8 transposes
    # them after loading. Static INT8 has a different activation contract.
    weight = getattr(proj, "weight", None)
    if weight is None or tuple(weight.shape) != shape or getattr(proj, "bias", None) is not None:
        return False
    if weight.dtype == torch.bfloat16:
        return True
    if weight.dtype != torch.int8:
        return False
    from vllm_ascend.quantization.methods import AscendW8A8DynamicLinearMethod

    scheme = getattr(getattr(proj, "quant_method", None), "quant_method", None)
    scale = getattr(proj, "weight_scale", None)
    return isinstance(scheme, AscendW8A8DynamicLinearMethod) and scale is not None and scale.numel() == shape[0]


def configure_mega_gdn(layer):
    """Select each available kernel without changing the configured GDN state layout."""
    if getattr(layer, "tp_size", None) != 2 or getattr(layer, "hidden_size", None) != 5120:
        return
    config = layer.vllm_config
    parallel = config.parallel_config
    if not (
        get_ascend_device_type() is AscendDeviceType.A3
        and parallel.pipeline_parallel_size
        == parallel.prefill_context_parallel_size
        == parallel.decode_context_parallel_size
        == 1
        and (layer.use_gdn_recoverssm or not config.cache_config.use_replayssm)
        and config.model_config.dtype == torch.bfloat16
        and config.model_config.hf_text_config.model_type == "qwen3_5_text"
        and (layer.num_k_heads, layer.num_v_heads) == (16, 48)
        and (layer.head_k_dim, layer.head_v_dim, layer.conv_kernel_size) == (128, 128, 4)
        and not layer.gqa_interleaved_layout
        and not hasattr(layer, "in_proj_qkv")
        and not getattr(layer, "disable_tp_for_ba_proj", False)
        and getattr(layer.out_proj, "pcp_group", None) is None
        and config.lora_config is None
        and config.weight_transfer_config is None
        and not config.model_config.enable_sleep_mode
        and _supported_projection(layer.in_proj_qkvz, (8192, 5120))
        and _supported_projection(layer.in_proj_ba, (48, 5120))
        and _supported_projection(layer.out_proj, (5120, 3072))
    ):
        return

    conv, ssm = layer.get_state_dtype()[:2]
    if conv != torch.bfloat16 or ssm not in (torch.float32, torch.bfloat16):
        return
    # Pure KV consumers do not need dense Prefill weights. A colocated
    # server or a bidirectional connector can use both paths.
    transfer = config.kv_transfer_config
    prefill = ssm == torch.float32 and (transfer is None or transfer.is_kv_producer)
    decode = layer.use_gdn_recoverssm and (transfer is None or transfer.is_kv_consumer)
    if not (prefill or decode):
        return
    try:
        from flashinfer import qwen
    except (ImportError, OSError):
        return

    prefill = prefill and callable(getattr(qwen, "mega_gdn_prefill", None))
    decode = decode and callable(getattr(qwen, "mega_gdn_decode", None))
    if not (prefill or decode):
        return
    layer._use_mega_gdn = True
    layer._mega_prefill = prefill
    layer._mega_decode = decode
    logger.info_once("MegaGDN A3 TP2 enabled: prefill=%s decode=%s", prefill, decode)


def _nd(x):
    return x if torch_npu.get_npu_format(x) == _ND else torch_npu.npu_format_cast(x, _ND)


def pack_decode_weight(weight):
    """Pack [I,O] into NZ. The logical 48-channel BA scale stays unpadded."""
    i, o = weight.shape
    if o % _NZ_N or i % _NZ_K:
        weight = F.pad(weight, (0, -o % _NZ_N, 0, -i % _NZ_K))
    return weight.view(weight.shape[0] // _NZ_K, _NZ_K, -1, _NZ_N).permute(2, 0, 1, 3).contiguous()


def _decode_alias(weight):
    if torch_npu.get_npu_format(weight) != _FRACTAL_NZ or not enable_custom_op():
        return None
    # Older wheels may lack this op. Pack a copy if the native storage cannot be shared.
    op = getattr(torch.ops._C_ascend, "mega_gdn_nz_alias", None)
    return op(weight) if op is not None else None


def _projection(proj, i, o, decode, prefill):
    weight = proj.weight
    if weight.dtype == torch.int8:
        if tuple(weight.shape) != (i, o):
            raise ValueError(f"MegaGDN expected dynamic INT8 [{i},{o}], got {weight.shape}")
        scale = _nd(proj.weight_scale.to(torch.bfloat16).reshape(o).contiguous())
        packed = _decode_alias(weight) if decode else None
        dense = _nd(weight).contiguous() if prefill or packed is None else None
        if decode and packed is None:
            packed = _nd(pack_decode_weight(dense))
        return dense if prefill else None, packed, scale
    weight = _nd(weight)
    if weight.dtype != torch.bfloat16:
        raise TypeError(f"MegaGDN requires BF16 or dynamic INT8, got {weight.dtype}")
    if tuple(weight.shape) == (i, o):
        weight = weight.t()
    if tuple(weight.shape) != (o, i):
        raise ValueError(f"MegaGDN expected BF16 [{o},{i}], got {weight.shape}")
    weight = weight.contiguous()
    return weight, weight, None


def _weights(layer):
    if hasattr(layer, "_mega_weights"):
        return layer._mega_weights
    if torch.npu.is_current_stream_capturing():
        raise RuntimeError("Prepare MegaGDN projections in the memory profiling run before capture")
    k, v = layer.num_k_heads // layer.tp_size, layer.num_v_heads // layer.tp_size
    h, z = layer.hidden_size, v * layer.head_v_dim
    c = 2 * k * layer.head_k_dim + z
    q = _projection(layer.in_proj_qkvz, h, c + z, layer._mega_decode, layer._mega_prefill)
    ba = _projection(layer.in_proj_ba, h, 2 * v, layer._mega_decode, layer._mega_prefill)
    o = _projection(layer.out_proj, z, h, layer._mega_decode, layer._mega_prefill)
    params = (
        _nd(layer.conv1d.weight.reshape(c, layer.conv_kernel_size).t().contiguous()),
        _nd(layer.A_log.float().contiguous()),
        _nd(layer.dt_bias.float().contiguous()),
        _nd(layer.norm.weight.to(torch.bfloat16).contiguous()),
    )
    layer._mega_weights = q, ba, o, params
    if layer._mega_decode:
        shared = sum(
            packed is not None and packed.data_ptr() == proj.weight.data_ptr()
            for (_, packed, _), proj in zip((q, ba, o), (layer.in_proj_qkvz, layer.in_proj_ba, layer.out_proj))
        )
        logger.info_once("MegaGDN Decode shared projections: %d/3", shared)
    return layer._mega_weights


def _prefill_args(meta, tokens, capacity):
    # The metadata object is shared across layers of an attention group.
    # Validate page IDs once. Never write vLLM's null page on dummy batches.
    key = (
        tokens,
        capacity,
        id(meta.prefill_state_indices),
        id(meta.prefill_query_start_loc),
        id(meta.prefill_has_initial_state),
    )
    if getattr(meta, "_mega_page_key", None) != key:
        slots = meta.prefill_state_indices.reshape(-1).to(torch.int32).contiguous()
        starts = meta.prefill_query_start_loc.to(torch.int32).contiguous()
        pages, offsets = slots.tolist(), starts.tolist()
        if (
            len(pages) == meta.num_prefills == meta.prefill_has_initial_state.numel()
            and len(set(pages)) == len(pages)
            and all(0 < p < capacity for p in pages)
            and len(offsets) == len(pages) + 1
            and offsets[0] == 0
            and offsets[-1] == tokens
            and all(a < b for a, b in zip(offsets, offsets[1:]))
        ):
            meta._mega_pages = slots, meta.prefill_has_initial_state.bool().contiguous(), starts
        else:
            meta._mega_pages = None
        meta._mega_page_key = key
    return meta._mega_pages


def _phase(layer, meta, x):
    if x.dtype != torch.bfloat16 or meta.num_decodes:
        return None
    if meta.num_prefills:
        if (
            layer._mega_prefill
            and not meta.num_spec_decodes
            and meta.non_spec_token_indx is None
            and getattr(meta, "checkpoint", None) is None
            and len(layer.kv_cache) in (2, 3)
            and layer.kv_cache[0].dtype == torch.bfloat16
            and layer.kv_cache[1].dtype == torch.float32
            and 0 < meta.num_prefill_tokens <= x.shape[0]
            and not torch.npu.is_current_stream_capturing()
        ):
            return "prefill"
    elif (
        layer._mega_decode
        and meta.num_spec_decodes
        and len(layer.kv_cache) == 3
        and meta.num_spec_decode_tokens == x.shape[0]
    ):
        return "decode"
    return None


def _mega_gdn(hidden_states: torch.Tensor, layer_name: str) -> torch.Tensor:
    ctx = get_forward_context()
    layer = ctx.no_compile_layers[layer_name]
    meta = (ctx.attn_metadata or {}).get(layer_name)
    if meta is None:
        _weights(layer)
        return layer.forward(hidden_states, _native_only=True)
    phase = _phase(layer, meta, hidden_states)
    if phase is None:
        return layer.forward(hidden_states, _native_only=True)
    cache = layer.kv_cache
    if phase == "prefill":
        tokens = meta.num_prefill_tokens
        pages = _prefill_args(meta, tokens, min(cache[0].shape[0], cache[1].shape[0]))
        if pages is None:
            return layer.forward(hidden_states, _native_only=True)

    from flashinfer import qwen

    q, ba, o, params = _weights(layer)
    wait_for_kv_layer_from_connector(layer_name)
    x = _nd(hidden_states.contiguous())
    if phase == "prefill":
        result = qwen.mega_gdn_prefill(
            x[:tokens],
            q[0],
            q[2],
            ba[0],
            ba[2],
            *params,
            o[0],
            o[2],
            cache[0],
            cache[1],
            *pages,
            num_k_heads=layer.num_k_heads // layer.tp_size,
            num_v_heads=layer.num_v_heads // layer.tp_size,
            qkvz_layout="flat",
            eps=layer.layer_norm_epsilon,
            backend="ascendc",
            validate_request_metadata=False,
        )
        if tokens < x.shape[0]:
            result = F.pad(result, (0, 0, 0, x.shape[0] - tokens))
        logger.info_once("MegaGDN Prefill executed: tokens=%s", tokens)
    else:
        # The RecoverSSM builder copies these pages into its persistent column
        # before every graph replay. Commit consumes only the accepted prefix.
        n = meta.num_spec_decodes
        slots = meta.spec_state_indices_tensor[:n, 0]
        starts = meta.spec_decode_metadata.spec_causal_conv1d.query_start_loc[: n + 1]
        result = qwen.mega_gdn_decode(
            x,
            q[1],
            ba[1],
            o[1],
            *params,
            cache[0],
            cache[1],
            cache[2],
            starts,
            slots,
            qkvz_scale=q[2],
            ba_scale=ba[2],
            o_scale=o[2],
            gated_eps=layer.layer_norm_epsilon,
            backend="ascendc",
        )
        if torch.npu.is_current_stream_capturing():
            logger.info_once("MegaGDN Decode captured with persistent RecoverSSM pages")
        else:
            logger.info_once("MegaGDN Decode executed on NPU")
    maybe_save_kv_layer_to_connector(layer_name, [])
    # Under sequence parallelism the decoder owns the reduce-scatter instead.
    return tensor_model_parallel_all_reduce(result) if layer.out_proj.reduce_results else result


def _fake(hidden_states: torch.Tensor, layer_name: str) -> torch.Tensor:
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="ascend_mega_gdn_tp2",
    op_func=_mega_gdn,
    mutates_args=[],
    fake_impl=_fake,
)
