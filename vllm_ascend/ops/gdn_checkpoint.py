# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""GDN recurrent-state and convolution-history export at prefill boundaries."""

from dataclasses import dataclass
from functools import lru_cache

import torch
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ops.triton.fla.chunk import chunk_gated_delta_rule_checkpoint
from vllm_ascend.utils import get_mamba_cache_mode

GDN_CHECKPOINT_ALIGNMENT = 64


def _supports_checkpoint_boundary_policy(config) -> bool:
    # Connector split rules can diverge from the upstream checkpoint planner.
    return config.kv_transfer_config is None


def initialize_gdn_checkpoints(layer) -> None:
    if not get_ascend_config().gdn_internal_prefill_checkpoints:
        return
    # Do not advertise unsupported layers: the upstream all-layer capability
    # check keeps the scheduler's split fallback when any layer cannot export.
    config = layer.vllm_config
    if (
        get_mamba_cache_mode(config.cache_config) != "align"
        or config.parallel_config.prefill_context_parallel_size != 1
        or config.model_config.dtype != torch.bfloat16
        or config.parallel_config.use_ubatching
        or layer.head_k_dim != 128
        or layer.head_v_dim != 128
    ):
        return
    if not _supports_checkpoint_boundary_policy(config):
        logger.warning_once("GDN internal prefill checkpoints use existing prefill scheduling with KV transfer.")
        return
    from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointExporter

    layer._ascend_internal_checkpoint_enabled = True
    layer.register_buffer("_ascend_checkpoint_workspace", None, persistent=False)
    layer._checkpoint_alignment = GDN_CHECKPOINT_ALIGNMENT
    layer._max_num_batched_tokens = config.scheduler_config.max_num_batched_tokens
    layer._checkpoint_exporter = MambaPrefillCheckpointExporter(state_len=layer.conv_kernel_size - 1)


def ensure_gdn_checkpoint_workspace(layer, tensor):
    if getattr(layer, "_exports_checkpoints", False) and layer._ascend_checkpoint_workspace is None:
        # Allocate during the profiling forward, including when its metadata is
        # None, so KV-cache sizing accounts for the persistent FP32 snapshots.
        shape = (
            layer.vllm_config.scheduler_config.max_num_seqs,
            layer.num_v_heads // layer.tp_size,
            layer.head_v_dim,
            layer.head_k_dim,
        )
        # With ubatching excluded, layer export is ordered before the next
        # layer's recurrence on the worker stream. Share scratch, not KV state.
        context = getattr(layer.vllm_config.compilation_config, "static_forward_context", None) or {}
        for candidate in context.values():
            workspace = getattr(candidate, "_ascend_checkpoint_workspace", None)
            if (
                workspace is not None
                and getattr(candidate, "vllm_config", None) is layer.vllm_config
                and tuple(workspace.shape) == shape
                and workspace.dtype == torch.float32
                and workspace.device == tensor.device
            ):
                layer._ascend_checkpoint_workspace = workspace
                return
        layer._ascend_checkpoint_workspace = tensor.new_empty(shape, dtype=torch.float32)


def run_gdn_checkpoint_prefill(layer, metadata, raw_qkv, q, k, v, g, beta, initial_state):
    checkpoint = metadata.checkpoint
    cu_seqlens = metadata.prefill_query_start_loc
    states = None if checkpoint is None else layer._ascend_checkpoint_workspace[: initial_state.shape[0]]
    output, final_state = chunk_gated_delta_rule_checkpoint(
        q,
        k,
        v,
        g,
        beta,
        initial_state.transpose(-1, -2),
        cu_seqlens,
        metadata.non_spec_prefill_metadata.chunk,
        states,
        None if checkpoint is None else checkpoint.checkpoint_offsets,
        checkpoint_state_dtype=layer.kv_cache[1].dtype,
    )
    if checkpoint is not None:
        # Ascend's conv state is [page, history, channel]; the shared exporter
        # accepts [page, channel, history]. Preserve its padded page strides.
        layer._checkpoint_exporter.export(
            checkpoint,
            raw_qkv=raw_qkv,
            conv_state=layer.kv_cache[0].transpose(-1, -2),
            recurrent_checkpoint=states,
            recurrent_state=layer.kv_cache[1],
            cu_seqlens=cu_seqlens,
        )
    return output, final_state.transpose(-1, -2).contiguous()


@dataclass(frozen=True)
class _FusedSegment:
    cu_seqlens_host: tuple[int, int]
    chunk_indices_chunk64_host: tuple[int, ...]
    keep_meta: None = None


@lru_cache(maxsize=64)
def _fused_segment(length: int) -> _FusedSegment:
    # Each native call sees one sequence starting at zero.
    alignment = GDN_CHECKPOINT_ALIGNMENT
    indices = tuple(x for i in range((length + alignment - 1) // alignment) for x in (0, i))
    return _FusedSegment((0, length), indices)


def run_fused_checkpoint_prefill(layer, metadata, raw_qkv, inputs, initial_state, fla):
    """Run the same native recurrence on both sides of the cache boundary."""
    cut = metadata.non_spec_prefill_metadata.chunk.checkpoint_plan.cut
    starts = metadata.prefill_query_start_loc
    scale = inputs[1].shape[-1] ** -0.5
    # Preserve the baseline's BNSD kernel selection across token slices.
    head_first = all(t.transpose(1, 2).is_contiguous() for t in inputs[:3])

    def run(start, end, state):
        q, k, v, g, beta = (x[:, start:end] for x in inputs)
        if head_first:
            q, k, v = (x.transpose(1, 2).contiguous().transpose(1, 2) for x in (q, k, v))
        return fla(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=state,
            scale=scale,
            prebuilt_meta=_fused_segment(end - start),
        )

    prefix, state = run(0, cut, initial_state)
    # The suffix and a later cache hit must start from exactly the same
    # cache-precision [request, head, value, key] state.
    state = state.to(layer.kv_cache[1].dtype).contiguous()
    layer._checkpoint_exporter.export(
        metadata.checkpoint,
        raw_qkv=raw_qkv,
        conv_state=layer.kv_cache[0].transpose(-1, -2),
        recurrent_checkpoint=state,
        recurrent_state=layer.kv_cache[1],
        cu_seqlens=starts,
    )
    suffix, final = run(cut, inputs[0].shape[1], state)
    return torch.cat((prefix, suffix), dim=1), final
