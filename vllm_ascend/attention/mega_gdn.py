# SPDX-License-Identifier: Apache-2.0
"""Qwen GDN prefill and speculative decode for the A3 FlashInfer mega operators."""

from collections.abc import Callable
from dataclasses import dataclass

import flashinfer
import torch
import torch_npu
from flashinfer import mega_gdn_prefill
from flashinfer.attention import mega_gdn_decode
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.logger import logger

from vllm_ascend.attention.gdn_recoverssm_metadata import MegaPrefillGraphMetadata
from vllm_ascend.attention.utils import maybe_save_kv_layer_to_connector, wait_for_kv_layer_from_connector

_VALIDATE_PREFILL_METADATA = getattr(flashinfer, "validate_mega_gdn_prefill_metadata", None)


def _nd(tensor):
    return tensor if torch_npu.get_npu_format(tensor) == 2 else torch_npu.npu_format_cast(tensor, 2)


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


@dataclass
class MegaPrefillGraph:
    graph: torch.npu.NPUGraph
    inputs: tuple[torch.Tensor, ...]
    addresses: tuple[int, ...]


def _run_prefill_graph(
    layer,
    hidden_states: torch.Tensor,
    output: torch.Tensor,
    meta,
    prefill: Callable,
) -> bool:
    batch = meta.mega_prefill_graph[hidden_states.shape[0]]
    buffers = batch.buffers
    caches = layer.kv_cache[:2]
    if not hidden_states.is_contiguous() or torch_npu.get_npu_format(hidden_states) != 2:
        return False
    if any(max(batch.max_slot + 1, buffers.slots.numel()) > cache.shape[0] for cache in caches):
        return False
    key = (hidden_states.shape[0], buffers.slots.numel())
    if not hasattr(layer, "_mega_prefill_graphs"):
        layer._mega_prefill_graphs = {}
    graphs = layer._mega_prefill_graphs
    inputs = (hidden_states, output, *caches, buffers.slots, buffers.starts, buffers.initial)
    addresses = tuple(t.data_ptr() for t in inputs)
    entry = graphs.get(key)
    if entry is not None and entry.addresses != addresses:
        # A different outer piecewise graph may own different activations.
        return False
    if not batch.uploaded:
        requests = meta.num_prefills
        if buffers.slots.numel() > requests:
            buffers.slots[requests:].fill_(-1)
            buffers.starts[requests + 1 :].fill_(meta.num_prefill_tokens)
            buffers.initial[requests:].zero_()
        buffers.slots[:requests].copy_(meta.mega_prefill_pages.slots, non_blocking=True)
        buffers.starts[: requests + 1].copy_(meta.mega_prefill_pages.starts, non_blocking=True)
        buffers.initial[:requests].copy_(meta.prefill_has_initial_state)
        batch.uploaded = True
    if entry is None:
        # Keep the outer split so the per-batch connector callbacks run outside
        # capture. Only the tensor operation is in this subgraph.
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            prefill(hidden_states, buffers.initial, buffers, target=output)
        entry = MegaPrefillGraph(graph, inputs, addresses)
        graphs[key] = entry
        logger.info_once("Captured pure Mega GDN Prefill ACL graphs.", scope="process")
    else:
        logger.info_once("Replayed a cached pure Mega GDN Prefill ACL graph.", scope="process")
    entry.graph.replay()
    if meta.num_prefill_tokens < output.shape[0]:
        # The native op only defines output for real tokens. Preserve the
        # generic fallback's zero-filled tail for the next graph segment.
        output[meta.num_prefill_tokens :].zero_()
    return True


def forward_mega_gdn(layer, hidden_states, output=None):
    capturing = torch.npu.is_current_stream_capturing()
    if capturing and not hasattr(layer, "_mega_gdn_weights"):
        raise RuntimeError("Mega GDN requires weight preparation before capture")
    params = prepare_weights(layer)
    context = get_forward_context()
    metadata = context.attn_metadata
    if metadata is None or layer.prefix not in metadata:
        if capturing:
            raise RuntimeError("Cannot capture Mega GDN without layer metadata")
        result = torch.zeros_like(hidden_states)
        if output is not None:
            output[: result.shape[0]].copy_(result)
        return result
    meta = metadata[layer.prefix]
    if capturing and (
        meta.num_prefills
        or meta.num_decodes
        or not meta.num_spec_decodes
        or meta.num_spec_decode_tokens != hidden_states.shape[0]
        or meta.spec_decode_metadata is None
    ):
        raise ValueError("Mega GDN graph capture requires uniform speculative decode")
    if not getattr(layer, "use_gdn_recoverssm", False):
        raise ValueError("Mega GDN decode requires --use-replayssm")
    if meta.checkpoint is not None:
        raise ValueError("Internal prefill checkpoints are not supported by Mega GDN")
    wait_for_kv_layer_from_connector(layer.prefix)
    q, ba, o, conv_weight, a_log, dt_bias, norm = params
    cache = layer.kv_cache

    def prefill(x, initial, pages, *, target=None):
        if pages is None:
            raise RuntimeError("Missing Mega GDN prefill page metadata")
        if pages.slots.numel() == 0:
            return torch.zeros_like(x)
        original = x
        if isinstance(pages, MegaPrefillGraphMetadata):
            token_indices = None
        else:
            token_indices = pages.token_indices
        if token_indices is not None:
            x = x.index_select(0, token_indices)
            initial = initial.index_select(0, pages.request_indices)
        slots, starts = pages.slots, pages.starts
        options = {}
        if _VALIDATE_PREFILL_METADATA is not None and not isinstance(pages, MegaPrefillGraphMetadata):
            # Include the actual capacity and token count in the batch cache
            # key. Some groups share metadata across layers with different views.
            capacity = min(cache[0].shape[0], cache[1].shape[0])
            key = (id(pages), x.shape[0], capacity, x.device)
            prepared = meta.mega_prefill_eager_metadata.get(key)
            if prepared is None:
                prepared = _VALIDATE_PREFILL_METADATA(
                    slots, starts, num_tokens=x.shape[0], num_cache_slots=capacity, device=x.device
                )
                meta.mega_prefill_eager_metadata[key] = prepared
            slots, starts = prepared
            options["validate_request_metadata"] = False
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
            cache[0],
            cache[1],
            slots,
            initial.bool().contiguous(),
            starts,
            num_k_heads=16,
            num_v_heads=32,
            qkvz_layout="flat",
            eps=layer.layer_norm_epsilon,
            out=target,
            backend="ascendc",
            **options,
        )
        if token_indices is None:
            return out
        return torch.zeros_like(original).index_copy_(0, token_indices, out)

    def decode(x):
        # The metadata builder refreshes these shared global page IDs before replay.
        slots = meta.mega_decode_page_ids
        if slots is None:
            raise RuntimeError("Missing Mega GDN decode page IDs")
        starts = meta.spec_decode_metadata.spec_causal_conv1d.query_start_loc[: slots.numel() + 1]
        out = mega_gdn_decode(
            _nd(x),
            q[1],
            ba[1],
            o[1],
            conv_weight,
            a_log,
            dt_bias,
            norm,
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
        if capturing:
            logger.info_once(
                "Mega GDN Decode captured with direct paged KV cache and shared page IDs.", scope="process"
            )
        return out

    # Without speculative or ordinary decode rows, the metadata builder keeps
    # prefill tokens in their original order (non_spec_token_indx is None).
    # Only this ordered path can use the Prefill subgraph.
    if (
        meta.num_prefills > 0
        and meta.num_decodes == 0
        and meta.num_spec_decodes == 0
        and meta.num_decode_tokens == 0
        and meta.num_spec_decode_tokens == 0
        and meta.non_spec_token_indx is None
    ):
        pages = meta.mega_prefill_pages
        # The caller owns the output consumed by the next graph segment.
        # The graph path also clears its padding tail before returning.
        target = None
        if (
            pages is not None
            and pages.token_indices is None
            and pages.slots.numel() > 0
            and output is not None
            and output.shape == hidden_states.shape
            and output.dtype == hidden_states.dtype
            and output.device == hidden_states.device
            and output.is_contiguous()
            and torch_npu.get_npu_format(output) == 2
            and output.untyped_storage().data_ptr() != hidden_states.untyped_storage().data_ptr()
        ):
            target = output
        if (
            target is not None
            and not capturing
            and hidden_states.shape[0] in meta.mega_prefill_graph
            and (
                _VALIDATE_PREFILL_METADATA is not None
                or (
                    meta.num_prefill_tokens == hidden_states.shape[0]
                    and meta.num_prefills == meta.mega_prefill_graph[hidden_states.shape[0]].buffers.slots.numel()
                )
            )
            and context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE
            and _run_prefill_graph(layer, hidden_states, target, meta, prefill)
        ):
            maybe_save_kv_layer_to_connector(layer.prefix, [])
            return target
        if meta.num_prefill_tokens == hidden_states.shape[0]:
            result = prefill(hidden_states, meta.prefill_has_initial_state, pages, target=target)
            maybe_save_kv_layer_to_connector(layer.prefix, [])
            if output is not None and target is None:
                output[: result.shape[0]].copy_(result)
            return result

    # The builder proves identity token ordering from the CPU request layout.
    # Keep indexed, mixed, padded and non-contiguous batches on the generic path.
    if (
        # A uniform capture contains only ordered decode rows.
        (capturing or getattr(meta, "mega_decode_tokens_contiguous", False))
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
                torch.ones(n, dtype=torch.bool, device=x.device),
                meta.mega_non_spec_decode_pages,
            )
            result.index_copy_(0, ids[: meta.num_decode_tokens], out)
        if meta.num_prefills:
            out = prefill(
                x[meta.num_decode_tokens :],
                meta.prefill_has_initial_state,
                meta.mega_prefill_pages,
            )
            result.index_copy_(0, ids[meta.num_decode_tokens :], out)
    maybe_save_kv_layer_to_connector(layer.prefix, [])
    if output is not None:
        output[: result.shape[0]].copy_(result)
    return result
