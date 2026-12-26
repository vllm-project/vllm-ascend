# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Export GDN recurrent states at planned prefix-cache boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ops.triton.fla.chunk import chunk_gated_delta_rule_checkpoint
from vllm_ascend.utils import get_mamba_cache_mode

if TYPE_CHECKING:
    from vllm_ascend.attention.gdn_attn_builder import GDNChunkedPrefillMetadata

GDN_CHECKPOINT_ALIGNMENT = 64


@dataclass
class GDNFLACheckpointPlan:
    """Two-stage FLA prefill plan when at least one row has an internal checkpoint."""

    first: GDNChunkedPrefillMetadata
    second: GDNChunkedPrefillMetadata
    first_tokens: int
    pack: torch.Tensor | None
    restore: torch.Tensor | None
    tail_rows: torch.Tensor | slice | None


def plan_fla_checkpoints(
    builder,
    lengths: list[int],
    offsets: list[int],
    device: torch.device,
) -> GDNFLACheckpointPlan | None:
    """Build a two-stage FLA plan, or return None when single-stage chunk metadata suffices."""
    from vllm_ascend.attention.gdn_attn_builder import _build_non_spec_chunked_prefill_metadata

    first_cu, second_cu = [0], [0]
    first_ranges, second_ranges, rows = [], [], []
    start = 0
    for row, (length, offset) in enumerate(zip(lengths, offsets, strict=True)):
        if length <= 0 or not 0 <= offset <= length:
            raise ValueError("Expected compacted GDN rows with in-range checkpoint offsets")
        cut = offset or length
        first_cu.append(first_cu[-1] + cut)
        first_ranges.append((start, start + cut))
        if cut < length:
            second_cu.append(second_cu[-1] + length - cut)
            second_ranges.append((start + cut, start + length))
            rows.append(row)
        start += length

    if not rows:
        return None

    def chunks(cu):
        return _build_non_spec_chunked_prefill_metadata(
            builder, torch.tensor(cu, dtype=torch.int32, device="cpu"), device, build_device_metadata=False
        )

    # The common single-request case only needs slices. The same holds when
    # only the last row is split. Never read a device scalar in this planner.
    pack = restore = None
    tail_rows: torch.Tensor | slice | None = None
    if rows[0] != len(lengths) - 1:
        order = torch.cat([torch.arange(a, b, device="cpu") for a, b in first_ranges + second_ranges])
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(start, device="cpu")
        pack = order.to(device, non_blocking=True)
        restore = inverse.to(device, non_blocking=True)
    if len(rows) != len(lengths):
        # A contiguous run can resume from a view and copy back directly.
        # Skipped rows in the middle still require an explicit row map.
        if rows[-1] - rows[0] + 1 == len(rows):
            tail_rows = slice(rows[0], rows[-1] + 1)
        else:
            tail_rows = torch.tensor(rows, dtype=torch.long, device="cpu").to(device, non_blocking=True)
    return GDNFLACheckpointPlan(chunks(first_cu), chunks(second_cu), first_cu[-1], pack, restore, tail_rows)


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

    from vllm_ascend.attention.gdn import use_fla_checkpoint_prefill

    # Cache storage is not bound during profiling. Slot 1 is the SSM state
    # even when RecoverSSM appends a replay buffer after it.
    layer._ascend_fla_checkpoint_prefill = use_fla_checkpoint_prefill(layer.get_state_dtype()[1])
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


def _write_gdn_checkpoint(layer, checkpoint, raw_qkv, states, cu_seqlens) -> None:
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


def run_fla_checkpoint_prefill(layer, metadata, raw_qkv, q, k, v, g, beta, initial_state, fused_fwd):
    """Restart CHUNK32/64 at the BF16 state written to the checkpoint page."""
    from vllm_ascend.device.device_op import DeviceOperator

    prefill_meta = metadata.non_spec_prefill_metadata
    plan = prefill_meta.fla_checkpoint_plan
    scale = k.shape[-1] ** -0.5

    if plan is None:
        first, final_state_cache = DeviceOperator.fla_gdn_prefill(
            q, k, v, g, beta, initial_state, scale, prefill_meta.chunk, fused_fwd
        )
        final_state_cache = final_state_cache.contiguous()
        _write_gdn_checkpoint(layer, metadata.checkpoint, raw_qkv, final_state_cache, metadata.prefill_query_start_loc)
        return first, final_state_cache

    if plan.pack is not None:
        q, k, v, g, beta = (x.index_select(1, plan.pack) for x in (q, k, v, g, beta))
    else:
        # Slicing head-first views makes each FLA call materialize its own
        # sequence-major Q/K/V. Pack once so both token ranges are views.
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()

    def prefill(span, state, chunks):
        result = DeviceOperator.fla_gdn_prefill(
            q[:, span], k[:, span], v[:, span], g[:, span], beta[:, span], state, scale, chunks, fused_fwd
        )
        # The adaptor already verifies the cache dtype. Keep rows dense for
        # both the checkpoint exporter and the final scatter.
        return result[0], result[1].contiguous()

    first, final_state_cache = prefill(slice(plan.first_tokens), initial_state, plan.first)
    # First-stage rows retain their original order. The convolution window
    # always addresses the original tokens, not the packed FLA inputs.
    _write_gdn_checkpoint(layer, metadata.checkpoint, raw_qkv, final_state_cache, metadata.prefill_query_start_loc)

    rows = plan.tail_rows
    if rows is None:
        tail_state = final_state_cache
    elif isinstance(rows, slice):
        tail_state = final_state_cache[rows]
    else:
        tail_state = final_state_cache.index_select(0, rows)
    second, final = prefill(slice(plan.first_tokens, None), tail_state, plan.second)
    if isinstance(rows, slice):
        tail_state.copy_(final)
        final = final_state_cache
    elif rows is not None:
        final_state_cache.index_copy_(0, rows, final)
        final = final_state_cache
    del tail_state, final_state_cache
    output = torch.cat((first, second), dim=1)
    if plan.restore is not None:
        output = output.index_select(1, plan.restore)
    return output, final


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
        _write_gdn_checkpoint(layer, checkpoint, raw_qkv, states, cu_seqlens)
    return output, final_state.transpose(-1, -2).contiguous()
