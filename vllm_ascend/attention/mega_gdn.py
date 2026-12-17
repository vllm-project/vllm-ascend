# SPDX-License-Identifier: Apache-2.0
"""FlashInfer Mega GDN for A3 Qwen speculative decode."""

import torch
import torch_npu
from flashinfer.attention import mega_gdn_decode
from vllm.forward_context import get_forward_context
from vllm.logger import logger

from vllm_ascend.attention.utils import maybe_save_kv_layer_to_connector, wait_for_kv_layer_from_connector


def _nd(tensor):
    return tensor if torch_npu.get_npu_format(tensor) == 2 else torch_npu.npu_format_cast(tensor, 2)


def _can_write_output(hidden_states, output) -> bool:
    # FlashInfer requires a contiguous ND destination disjoint from the input.
    return (
        output is not None
        and output.shape == hidden_states.shape
        and output.dtype == hidden_states.dtype
        and output.device == hidden_states.device
        and output.is_contiguous()
        and torch_npu.get_npu_format(output) == 2
        and output.untyped_storage().data_ptr() != hidden_states.untyped_storage().data_ptr()
    )


def _projection(layer, inputs, outputs):
    weight = _nd(layer.weight)
    if weight.dtype == torch.int8:
        if tuple(weight.shape) != (inputs, outputs):
            raise ValueError("Unexpected dynamic INT8 projection layout")
        scale = _nd(layer.weight_scale.to(torch.bfloat16).reshape(outputs).contiguous())
        packed = _nd(weight.reshape(inputs // 16, 16, outputs // 32, 32).permute(2, 0, 1, 3).contiguous())
        return packed, scale
    if tuple(weight.shape) == (inputs, outputs):
        weight = weight.t()
    if tuple(weight.shape) != (outputs, inputs):
        raise ValueError("Unexpected BF16 projection layout")
    weight = _nd(weight.to(torch.bfloat16).contiguous())
    return weight, None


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
    # Resolve metadata inside the opaque op to avoid specializing a shared graph on the first batch.
    meta = (get_forward_context().attn_metadata or {}).get(layer.prefix)
    capturing = torch.npu.is_current_stream_capturing()
    if meta is None:
        if capturing:
            raise RuntimeError("Cannot capture Mega GDN without layer metadata")
        # Account for the packed weights in the memory profiling run.
        prepare_weights(layer)
        return layer._forward_native(hidden_states, output)
    if meta.num_prefills or meta.num_decodes or not meta.num_spec_decodes:
        return layer._forward_native(hidden_states, output)
    if capturing and not hasattr(layer, "_mega_gdn_weights"):
        raise RuntimeError("Mega GDN requires weight preparation before capture")
    if meta.spec_decode_metadata is None:
        raise RuntimeError("Missing Mega GDN speculative decode metadata")
    if capturing and meta.num_spec_decode_tokens != hidden_states.shape[0]:
        raise ValueError("Mega GDN graph capture requires uniform speculative decode")
    params = prepare_weights(layer)
    wait_for_kv_layer_from_connector(layer.prefix)
    q, ba, o, conv_weight, a_log, dt_bias, norm = params
    cache = layer.kv_cache

    def decode(x, *, target=None):
        # The metadata builder refreshes these shared global page IDs before replay.
        slots = meta.mega_decode_page_ids
        if slots is None:
            raise RuntimeError("Missing Mega GDN decode page IDs")
        starts = meta.spec_decode_metadata.spec_causal_conv1d.query_start_loc[: slots.numel() + 1]
        out = mega_gdn_decode(
            _nd(x),
            q[0],
            ba[0],
            o[0],
            conv_weight,
            a_log,
            dt_bias,
            norm,
            cache[0],
            cache[1],
            cache[2],
            starts,
            slots,
            qkvz_scale=q[1],
            ba_scale=ba[1],
            o_scale=o[1],
            gated_eps=layer.layer_norm_epsilon,
            out=target,
            backend="ascendc",
        )
        if capturing:
            logger.info_once(
                "Mega GDN Decode captured with direct paged KV cache and shared page IDs.", scope="process"
            )
        return out

    # The builder proves identity token ordering from the CPU request layout.
    # Keep indexed, padded and non-contiguous batches on the generic path.
    if (
        # A uniform capture contains only ordered decode rows.
        (capturing or meta.mega_decode_tokens_contiguous)
        and meta.num_prefill_tokens == 0
        and meta.num_decode_tokens == 0
        and meta.num_spec_decode_tokens == hidden_states.shape[0]
        and hidden_states.is_contiguous()
    ):
        target = output if _can_write_output(hidden_states, output) else None
        result = decode(hidden_states, target=target)
        maybe_save_kv_layer_to_connector(layer.prefix, [])
        if output is not None and target is None:
            output[: result.shape[0]].copy_(result)
        return result

    result = torch.zeros_like(hidden_states)
    token_ids = meta.spec_token_indx[: meta.num_spec_decode_tokens]
    x = hidden_states.index_select(0, token_ids).contiguous()
    out = decode(x)
    result.index_copy_(0, token_ids, out)
    maybe_save_kv_layer_to_connector(layer.prefix, [])
    if output is not None:
        output[: result.shape[0]].copy_(result)
    return result
