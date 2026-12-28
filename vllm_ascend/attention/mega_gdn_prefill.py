# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen GDN prefill for the A3 FlashInfer fused operator."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch_npu
from flashinfer.qwen import mega_gdn_prefill, validate_mega_gdn_prefill_metadata
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.logger import logger

from vllm_ascend.attention.gdn_recoverssm_metadata import MegaPrefillGraphMetadata, PendingMegaPrefillPages
from vllm_ascend.attention.utils import maybe_save_kv_layer_to_connector, wait_for_kv_layer_from_connector
from vllm_ascend.ops.mega_gdn_prefill import refresh_cached_tensors, supports_mega_gdn_weights

_VALIDATE_PREFILL_METADATA = validate_mega_gdn_prefill_metadata


def _nd(tensor):
    return tensor if torch_npu.get_npu_format(tensor) == 2 else torch_npu.npu_format_cast(tensor, 2)


def _projection(layer, inputs, outputs):
    weight = _nd(layer.weight)
    if weight.dtype == torch.int8:
        if tuple(weight.shape) != (inputs, outputs):
            raise ValueError("Unexpected dynamic INT8 projection layout")
        scale = _nd(layer.weight_scale.to(torch.bfloat16).reshape(outputs).contiguous())
        return weight, scale
    if tuple(weight.shape) == (inputs, outputs):
        weight = weight.t()
    if tuple(weight.shape) != (outputs, inputs):
        raise ValueError("Unexpected BF16 projection layout")
    weight = _nd(weight.to(torch.bfloat16).contiguous())
    return weight, None


def _pack_weights(layer):
    if not supports_mega_gdn_weights(layer):
        return None
    h, c, z = layer.hidden_size, 8192, 4096
    q = _projection(layer.in_proj_qkvz, h, c + z)
    ba = _projection(layer.in_proj_ba, h, 64)
    o = _projection(layer.out_proj, z, h)
    conv = _nd(layer.conv1d.weight.reshape(c, 4).t().contiguous())
    return (
        q,
        ba,
        o,
        conv,
        _nd(layer.A_log.float().contiguous()),
        _nd(layer.dt_bias.float().contiguous()),
        _nd(layer.norm.weight.to(torch.bfloat16).contiguous()),
    )


def prepare_weights(layer):
    if not hasattr(layer, "_mega_gdn_prefill_weights"):
        params = _pack_weights(layer)
        if params is None:
            return None
        layer._mega_gdn_prefill_weights = params
    return layer._mega_gdn_prefill_weights


def refresh_weights(layer):
    """Keep graph addresses stable across same-layout reloads."""
    updated = _pack_weights(layer)
    if not refresh_cached_tensors(layer._mega_gdn_prefill_weights, updated):
        # A changed projection layout requires a fresh capture.
        vars(layer).pop("_mega_prefill_graphs", None)
        del layer._mega_gdn_prefill_weights


@dataclass
class MegaPrefillGraph:
    graph: torch.npu.NPUGraph
    addresses: tuple[int, ...]
    pool: tuple[int, int]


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
    pool = buffers.pool.acquire(hidden_states.device)
    if pool is None:
        return False
    key = (hidden_states.shape[0], buffers.slots.numel())
    if not hasattr(layer, "_mega_prefill_graphs"):
        layer._mega_prefill_graphs = {}
    graphs = layer._mega_prefill_graphs
    inputs = (hidden_states, output, *caches, buffers.slots, buffers.starts, buffers.initial)
    addresses = tuple(t.data_ptr() for t in inputs)
    entry = graphs.get(key)
    if entry is not None and (entry.addresses != addresses or entry.pool != pool):
        # The outer graph was recaptured. Its activation storage belongs to
        # the caller, so keep only addresses and rebuild this bucket.
        del graphs[key]
        entry = None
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
        # Inputs and outputs live outside the capture. Only temporary storage
        # can alias across layers and buckets on the same replay stream.
        with torch.npu.graph(graph, pool=pool):
            prefill(hidden_states, buffers.initial, buffers, target=output)
        entry = MegaPrefillGraph(graph, addresses, pool)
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


def try_mega_gdn_prefill(layer, hidden_states: torch.Tensor, output: torch.Tensor) -> bool:
    context = get_forward_context()
    meta = (context.attn_metadata or {}).get(layer.prefix)
    if meta is None:
        return False
    pages = getattr(meta, "mega_prefill_pages", None)
    if pages is None or torch.npu.is_current_stream_capturing():
        return False

    cache = layer.kv_cache
    tokens = meta.num_prefill_tokens
    if cache[1].dtype != torch.float32 or tokens > hidden_states.shape[0]:
        return False
    if isinstance(pages, PendingMegaPrefillPages):
        pages = pages.finish(meta)
    weights = prepare_weights(layer)
    if weights is None:
        return False
    q, ba, o, conv_weight, a_log, dt_bias, norm = weights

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
                _VALIDATE_PREFILL_METADATA(slots, starts, num_tokens=x.shape[0], num_cache_slots=capacity)
                prepared = (slots.to(x.device, non_blocking=True), starts.to(x.device, non_blocking=True))
                meta.mega_prefill_eager_metadata[key] = prepared
            slots, starts = prepared
            options["validate_request_metadata"] = False
        out = mega_gdn_prefill(
            _nd(x.contiguous()),
            q[0],
            q[1],
            ba[0],
            ba[1],
            conv_weight,
            a_log,
            dt_bias,
            norm,
            o[0],
            o[1],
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

    wait_for_kv_layer_from_connector(layer.prefix)
    # The caller owns the output consumed by the next graph segment.
    # The graph path also clears its padding tail before returning.
    target = None
    if (
        pages.token_indices is None
        and pages.slots.numel() > 0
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
        return True

    result = prefill(
        hidden_states[:tokens],
        meta.prefill_has_initial_state,
        pages,
        target=target[:tokens] if target is not None else None,
    )
    if target is None:
        output[:tokens].copy_(result)
    output[tokens:].zero_()
    maybe_save_kv_layer_to_connector(layer.prefix, [])
    return True
