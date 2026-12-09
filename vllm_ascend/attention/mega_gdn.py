# SPDX-License-Identifier: Apache-2.0
"""Eager Qwen GDN integration for the A3 FlashInfer mega operators."""

import torch
import torch_npu
import triton
import triton.language as tl
from flashinfer import mega_gdn_prefill
from flashinfer.attention import mega_gdn_decode
from vllm.forward_context import get_forward_context

from vllm_ascend.attention.utils import maybe_save_kv_layer_to_connector, wait_for_kv_layer_from_connector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import record_attention_compute_start


@triton.jit
def _rows(
    src,
    dst,
    ids,
    src_stride: tl.constexpr,
    dst_stride: tl.constexpr,
    width: tl.constexpr,
    shift: tl.constexpr,
    scatter: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.program_id(1) * B + tl.arange(0, B)
    page = tl.load(ids + row)
    local = row + shift
    if scatter:
        value = tl.load(src + local * src_stride + offsets, offsets < width, 0)
        tl.store(dst + page * dst_stride + offsets, value, (offsets < width) & (page > 0))
    else:
        value = tl.load(src + page * src_stride + offsets, (offsets < width) & (page >= 0), 0)
        tl.store(dst + local * dst_stride + offsets, value, offsets < width)


def _nd(tensor):
    return tensor if torch_npu.get_npu_format(tensor) == 2 else torch_npu.npu_format_cast(tensor, 2)


def _check_rows(tensor):
    expected = 1
    for size, stride in zip(reversed(tensor.shape[1:]), reversed(tensor.stride()[1:])):
        if size > 1 and stride != expected:
            raise ValueError("Mega GDN requires contiguous inner cache rows")
        expected *= size
    return expected


def _gather(cache, ids, *, shift=0, dtype=None):
    width = _check_rows(cache)
    out = _nd(torch.empty((ids.numel() + shift, *cache.shape[1:]), dtype=dtype or cache.dtype, device=cache.device))
    _rows[(ids.numel(), triton.cdiv(width, 1024))](
        cache, out, ids, cache.stride(0), out.stride(0), width, shift, False, 1024
    )
    return out


def _scatter(source, cache, ids, *, shift=0):
    width = _check_rows(cache)
    _rows[(ids.numel(), triton.cdiv(width, 1024))](
        source, cache, ids, source.stride(0), cache.stride(0), width, shift, True, 1024
    )


def _projection(layer, inputs, outputs):
    weight = _nd(layer.weight)
    if weight.dtype == torch.int8:
        if tuple(weight.shape) != (inputs, outputs):
            raise ValueError("Unexpected dynamic INT8 projection layout")
        scale = _nd(layer.weight_scale.to(torch.bfloat16).reshape(outputs).contiguous())
        packed = _nd(weight.reshape(inputs // 16, 16, outputs // 32, 32).permute(2, 0, 1, 3).contiguous())
        return weight, packed, scale
    if tuple(weight.shape) == (inputs, outputs):
        weight = weight.t()
    if tuple(weight.shape) != (outputs, inputs):
        raise ValueError("Unexpected BF16 projection layout")
    weight = _nd(weight.to(torch.bfloat16).contiguous())
    return weight, weight, None


def prepare_weights(layer):
    if hasattr(layer, "_mega_gdn_weights"):
        return layer._mega_gdn_weights
    if (layer.hidden_size, layer.num_k_heads, layer.num_v_heads, layer.tp_size) != (2048, 16, 32, 1):
        raise ValueError("This Mega GDN integration is validated for Qwen3.6-35B TP1")
    if layer.gqa_interleaved_layout or hasattr(layer, "in_proj_qkv"):
        raise ValueError("This integration requires the flat fused QKVZ projection")
    h, c, z = layer.hidden_size, 8192, 4096
    q = _projection(layer.in_proj_qkvz, h, c + z)
    ba = _projection(layer.in_proj_ba, h, 64)
    o = _projection(layer.out_proj, z, h)
    conv = _nd(layer.conv1d.weight.reshape(c, 4).t().contiguous())
    params = (
        q,
        ba,
        o,
        conv,
        _nd(layer.A_log.float().contiguous()),
        _nd(layer.dt_bias.float().contiguous()),
        _nd(layer.norm.weight.to(torch.bfloat16).contiguous()),
    )
    layer._mega_gdn_weights = params
    return params


def forward_mega_gdn(layer, hidden_states, output=None):
    if torch.npu.is_current_stream_capturing():
        raise ValueError("Mega GDN requires eager execution")
    params = prepare_weights(layer)
    metadata = get_forward_context().attn_metadata
    if metadata is None or layer.prefix not in metadata:
        result = torch.zeros_like(hidden_states)
        if output is not None:
            output[: result.shape[0]].copy_(result)
        return result
    meta = metadata[layer.prefix]
    if not getattr(layer, "use_gdn_recoverssm", False):
        raise ValueError("Mega GDN decode requires --use-replayssm")
    if meta.checkpoint is not None:
        raise ValueError("Internal prefill checkpoints are not supported by Mega GDN")
    wait_for_kv_layer_from_connector(layer.prefix)
    record_attention_compute_start()
    q, ba, o, conv_weight, a_log, dt_bias, norm = params
    cache = layer.kv_cache

    def prefill(x, slots, starts, initial, host_metadata=None):
        slots = slots.reshape(-1).contiguous()
        conv = _gather(cache[0], slots)
        state = _gather(cache[1], slots, dtype=torch.float32)
        if host_metadata is None:
            local_slots = torch.arange(slots.numel(), dtype=torch.int32, device=x.device)
            query_starts = starts.to(torch.int32).contiguous()
        else:
            local_slots, query_starts = host_metadata
        out = mega_gdn_prefill(
            _nd(x.contiguous()),
            q[0],
            q[2],
            ba[0],
            ba[2],
            conv_weight,
            a_log,
            dt_bias,
            norm,
            o[0],
            o[2],
            conv,
            state,
            local_slots,
            initial.bool().contiguous(),
            query_starts,
            num_k_heads=16,
            num_v_heads=32,
            qkvz_layout="flat",
            eps=layer.layer_norm_epsilon,
            backend="ascendc",
        )
        _scatter(conv, cache[0], slots)
        _scatter(state, cache[1], slots)
        return out

    def decode(x):
        n = meta.num_spec_decodes
        slots = meta.spec_state_indices_tensor[:n, 0].contiguous()
        starts = meta.spec_decode_metadata.spec_causal_conv1d.query_start_loc[: n + 1].contiguous()
        history = _gather(cache[0], slots, shift=1)
        state = _gather(cache[1], slots, shift=1)
        replay = _gather(cache[2], slots, shift=1)
        local_slots = getattr(meta, "mega_decode_local_slots", None)
        if local_slots is None:
            local_slots = torch.where(slots > 0, torch.arange(1, n + 1, device=x.device, dtype=torch.int32), 0)
        out = mega_gdn_decode(
            _nd(x),
            q[1],
            ba[1],
            o[1],
            conv_weight,
            a_log,
            dt_bias,
            norm,
            history,
            state,
            replay,
            starts,
            local_slots,
            qkvz_scale=q[2],
            ba_scale=ba[2],
            o_scale=o[2],
            gated_eps=layer.layer_norm_epsilon,
            backend="ascendc",
        )
        _scatter(history, cache[0], slots, shift=1)
        _scatter(replay, cache[2], slots, shift=1)
        return out

    # Without speculative or ordinary decode rows, the metadata builder keeps
    # prefill tokens in their original order (non_spec_token_indx is None).
    # Preserve the generic path for indexed/mixed batches and any padding.
    if (
        meta.num_prefills > 0
        and meta.num_decodes == 0
        and meta.num_spec_decodes == 0
        and meta.num_decode_tokens == 0
        and meta.num_spec_decode_tokens == 0
        and meta.non_spec_token_indx is None
        and meta.num_prefill_tokens == hidden_states.shape[0]
    ):
        host_slots = getattr(meta, "mega_prefill_state_indices_cpu", None)
        host_starts = getattr(meta, "mega_prefill_query_start_loc_cpu", None)
        host_metadata = (host_slots, host_starts) if host_slots is not None and host_starts is not None else None
        result = prefill(
            hidden_states,
            meta.prefill_state_indices,
            meta.prefill_query_start_loc,
            meta.prefill_has_initial_state,
            host_metadata,
        )
        maybe_save_kv_layer_to_connector(layer.prefix, [])
        if output is not None:
            output[: result.shape[0]].copy_(result)
        return result

    # The builder proves identity token ordering from the CPU request layout.
    # Keep indexed, mixed, padded and non-contiguous batches on the generic path.
    if (
        getattr(meta, "mega_decode_tokens_contiguous", False)
        and meta.num_spec_decodes > 0
        and meta.num_prefills == 0
        and meta.num_decodes == 0
        and meta.num_prefill_tokens == 0
        and meta.num_decode_tokens == 0
        and meta.num_spec_decode_tokens == hidden_states.shape[0]
        and hidden_states.is_contiguous()
    ):
        result = decode(hidden_states)
        maybe_save_kv_layer_to_connector(layer.prefix, [])
        if output is not None:
            output[: result.shape[0]].copy_(result)
        return result

    result = torch.zeros_like(hidden_states)
    if meta.num_spec_decodes:
        token_ids = meta.spec_token_indx[: meta.num_spec_decode_tokens]
        x = hidden_states.index_select(0, token_ids).contiguous()
        out = decode(x)
        result.index_copy_(0, token_ids, out)
    non_spec_tokens = meta.num_decode_tokens + meta.num_prefill_tokens
    if non_spec_tokens:
        ids = meta.non_spec_token_indx
        if ids is None:
            ids = torch.arange(non_spec_tokens, device=hidden_states.device)
        ids = ids[:non_spec_tokens]
        x = hidden_states.index_select(0, ids)
        if meta.num_decodes:
            n = meta.num_decodes
            out = prefill(
                x[: meta.num_decode_tokens],
                meta.non_spec_state_indices_tensor[:n],
                torch.arange(n + 1, dtype=torch.int32, device=x.device),
                torch.ones(n, dtype=torch.bool, device=x.device),
            )
            result.index_copy_(0, ids[: meta.num_decode_tokens], out)
        if meta.num_prefills:
            out = prefill(
                x[meta.num_decode_tokens :],
                meta.prefill_state_indices,
                meta.prefill_query_start_loc,
                meta.prefill_has_initial_state,
            )
            result.index_copy_(0, ids[meta.num_decode_tokens :], out)
    maybe_save_kv_layer_to_connector(layer.prefix, [])
    if output is not None:
        output[: result.shape[0]].copy_(result)
    return result
