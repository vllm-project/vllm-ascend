# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Resident decode eligibility and DSpark SWA preparation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from vllm.forward_context import get_forward_context, is_forward_context_available

from vllm_ascend.attention import dsa_v41 as dsa
from vllm_ascend.ops import rope_dsv4
from vllm_ascend.worker.device_metadata import (
    DeviceMetadataStage,
    get_device_metadata_submission,
    wait_for_device_metadata,
)

from . import DecodeShape, active_shape, ops
from .shape import MX_GROUP_SIZE, DraftStepPlan

_DRAFT_LOCAL_HEADS = 8
_DRAFT_NOPE_HEAD_DIM = 448
_DRAFT_HEAD_DIM = 512
_ROPE_DIM = 64
_A5_SMLA_METADATA_ELEMS = 1024
_DRAFT_SWA_WINDOW_SIZE = 128
_DRAFT_SWA_INDEX_WIDTH = 256


def _native_smla_cache_key(window_size: int, mask_key: int, ratio: int) -> str:
    return f"smla:a5:native:w{window_size}:mask{mask_key}:c{ratio}"


def decode_rows(swa: Any, shape: DecodeShape) -> int:
    """Return active row count (target or draft) for an unsharded single-request decode."""
    if (
        swa.num_reqs != shape.max_reqs
        or swa.num_actual_reqs != shape.max_reqs
        or swa.num_prefills != 0
        or (swa.causal is True and swa.num_decodes != shape.max_reqs)
        or swa.global_metadata is not None
        or swa.dcp_read_layout is not None
        or swa.replay_block_table is not None
        or swa.is_runtime_idle_dp
        or swa.num_actual_tokens != swa.num_input_tokens
    ):
        return 0
    rows = swa.num_actual_tokens
    return (
        rows
        if (rows == shape.target_rows and swa.causal is True) or (rows == shape.draft_rows and swa.causal is False)
        else 0
    )


class MetadataExtension:
    def __init__(self, builder: Any, shape: DecodeShape, *, draft_w4a8: bool = False) -> None:
        self.shape = shape
        self.draft_w4a8 = draft_w4a8
        base = dsa.AscendDSAV41MetadataBuilder
        self.smla = type(builder) in (base, dsa.AscendDSAV41SWAMetadataBuilder)
        self.plan: DraftStepPlan | None = None

    def draft_inputs(self, builder: Any, common: Any, req: Any, **kwargs) -> bool:
        if not (
            self.smla
            and self.plan
            and builder._build_query_metadata
            and req.cache_kind == "swa"
            and decode_rows(req, self.shape) == self.shape.draft_rows
        ):
            return False
        if not maybe_build_draft_swa_inputs(rope_dsv4.snapshot_default_rope, self.plan, builder, common, req, **kwargs):
            return False
        if self.draft_w4a8 or not req.native_smla_plans:
            dsa.AscendDSAV41AttentionMetadataBuilder._build_smla_metadata(
                builder, common, req, max_ori_seq_len=req.max_seq_len, **kwargs
            )
        return True

    def native_only(self, builder: Any, req: Any, heads: int, dim: int) -> bool:
        return (
            self.smla
            and not self.draft_w4a8
            and builder._device_metadata_in_graph
            and decode_rows(req, self.shape) == self.shape.draft_rows
            and (heads, dim, builder._a5_smla_metadata.numel())
            == (_DRAFT_LOCAL_HEADS, _DRAFT_HEAD_DIM, _A5_SMLA_METADATA_ELEMS)
        )

    def build_plans(self, builder: Any, common: Any, req: Any, ratios, tokens, noncausal, topk, mask) -> None:
        if self.smla and decode_rows(req, self.shape) == self.shape.draft_rows:
            build_native_smla_plans(builder, common, req, ratios, tokens, noncausal, topk, mask)


def decode_metadata(layer: Any) -> tuple[Any, Any] | None:
    if not is_forward_context_available():
        return None
    ctx = get_forward_context()
    if ctx.attn_metadata is None:
        return None
    meta = layer.self_attn.v41_impl._get_layer_metadata(ctx.attn_metadata)
    return (ctx, meta) if decode_rows(meta.swa, active_shape()) else None


def wait_metadata(stage: str, key: int) -> None:
    wait_for_device_metadata(DeviceMetadataStage[stage], key)


@dataclass(frozen=True)
class QKVLaunchPlan:
    args: tuple[Any, ...]
    scale_stride: int


def prepare_decode_qkv_weights(attn: Any) -> tuple[torch.Tensor, ...] | None:
    impl = attn.dsa_attn.dsa_attn.impl
    modules = (impl.cv_wq_a, impl.cv_wkv, impl.cv_wq_b)
    if any(
        w._has_communication or w._mxfp8_quant_method is None or w._mxfp8_quant_method.group_size != MX_GROUP_SIZE
        for w in modules
    ):
        return None
    return ops.prepare_decode_qkv_weights_cached(
        [(w.linear.weight, w.linear.weight_scale) for w in modules], cache_owner=attn
    )


def try_prepare_qkv(
    shape: DecodeShape,
    attn: Any,
    hidden: torch.Tensor,
    swa: Any,
    cos: torch.Tensor,
    sin: torch.Tensor,
    packed_input=None,
) -> QKVLaunchPlan | None:
    rows = hidden.shape[0]
    if (
        rows != shape.draft_rows
        or attn.packed_cache_ops is None
        or (attn.n_local_heads, attn.nope_head_dim, attn.head_dim)
        != (_DRAFT_LOCAL_HEADS, _DRAFT_NOPE_HEAD_DIM, _DRAFT_HEAD_DIM)
    ):
        return None
    weights = prepare_decode_qkv_weights(attn)
    if weights is None:
        return None
    prepared = ops.prepare_decode_qkv_buffers(
        hidden,
        attn.dsa_attn.swa_cache_layer.kv_cache,
        swa.flat_slot_mapping,
        cos,
        sin,
        attn.q_norm.weight,
        float(attn.q_norm.variance_epsilon),
        attn.kv_norm.weight,
        float(attn.kv_norm.variance_epsilon),
        weights,
        packed_input=packed_input,
        per_token_cast_fn=None,
    )
    return None if prepared is None else QKVLaunchPlan(args=prepared[0], scale_stride=prepared[1])


def _get_or_cache_draft_rope(cache: dict[str, Any], collect_rope_pairs, rows: int, device: torch.device):
    if "draft_rope" in cache:
        return cache["draft_rope"]
    if torch.npu.is_current_stream_capturing():
        return None
    rope_views = collect_rope_pairs(rows)
    if rope_views is None:
        return None
    proxy, sources, views = rope_views
    if (
        len(sources) != 4
        or len(views) != 4
        or any(t.dtype != torch.float32 or t.device != device or not t.is_contiguous() for t in (*sources, *views))
        or any(t.ndim != 4 or t.shape[1:] != (1, 1, _ROPE_DIM) or t.shape != sources[0].shape for t in sources)
        or any(t.shape != (rows, 1, 1, _ROPE_DIM) for t in views)
    ):
        return None
    cached = (proxy, [t.view(-1, _ROPE_DIM) for t in sources], [t.view(rows, _ROPE_DIM) for t in views])
    cache["draft_rope"] = cached
    return cached


def maybe_build_draft_swa_inputs(
    collect_rope_pairs, plan: DraftStepPlan, builder: Any, common: Any, req: Any, **kwargs
) -> bool:
    """Fused 5-row or 7-row DSpark SWA metadata + RoPE + plan + Markov RNG/meta preparation."""
    if (
        not builder._uses_a5_packed_cache
        or not plan.full_graph
        or builder._window_size != _DRAFT_SWA_WINDOW_SIZE
        or builder._dspark_num_query_per_req != req.num_actual_tokens
        or req.storage_block_size <= 0
        or kwargs.get("replay_start") is not None
        or kwargs.get("rope_views") is not None
        or kwargs.get("ori_sparse_indices") is not None
        or builder.common_v41_batch_metadata.get("rope") is not None
        or req.positions is None
        or req.positions.device.type != "npu"
    ):
        return False
    rows = req.num_actual_tokens
    if builder._dspark_swa_indices is None or builder._dspark_swa_lengths is None:
        if torch.npu.is_current_stream_capturing():
            return False
        builder._dspark_swa_indices = torch.empty(
            (builder._max_tokens, 1, _DRAFT_SWA_INDEX_WIDTH), dtype=torch.int32, device=req.positions.device
        )
        builder._dspark_swa_lengths = torch.empty(
            (builder._max_tokens, 1), dtype=torch.int32, device=req.positions.device
        )
    cache = ops.cache_for(builder)
    cached_rope = _get_or_cache_draft_rope(cache, collect_rope_pairs, rows, req.positions.device)
    if cached_rope is None:
        return False
    rope, tables, outputs = cached_rope
    indices = builder._dspark_swa_indices[:rows]
    lengths = builder._dspark_swa_lengths[:rows]
    prepared: list[Any] = []
    coords, flat = builder._packed_slot_replay_views.get((builder._slot_mapping_2d, builder._flat_slot_mapping), rows)
    ok, native_plan = ops.run_draft_swa_inputs_checked(
        req.positions,
        common.slot_mapping[:rows],
        req.query_start_loc,
        req.seq_lens,
        coords,
        flat,
        indices,
        lengths,
        tables,
        outputs,
        req.storage_block_size,
        device_metadata_enabled=builder._device_metadata_enabled,
        a5_smla_metadata=builder._a5_smla_metadata,
        native_smla_buffers=cache.setdefault("smla", {}),
        cache_owner=builder,
        markov_prep=plan.markov,
        prepared_out=prepared,
    )
    if not ok:
        return False
    plan.prepared |= bool(prepared)
    if native_plan is not None:
        req.a5_smla_plans = {}
        req.native_smla_plans = {0: native_plan}
        req.smla_metadata = native_plan
        # Publish under the builder's batch cache so downstream layers sharing `lengths` can reuse it.
        builder.common_v41_smla_metadata[_native_smla_cache_key(builder._window_size, id(lengths), 0)] = native_plan
    suffix = f"c{req.compress_ratio}:b{req.storage_block_size}"
    req.slot_mapping = coords
    req.flat_slot_mapping = flat
    builder.common_v41_metadata[f"slot:coordinates:{suffix}"] = coords
    builder.common_v41_metadata[f"slot:flat:{suffix}"] = flat
    builder.common_v41_batch_metadata["rope"] = rope
    req.cos, req.sin = rope
    req.ori_sparse_indices = indices
    req.ori_topk_length = lengths
    req.ori_mask_mode = 0
    req.ori_win_left = builder._window_size - 1
    req.ori_win_right = 0
    return True


def build_native_smla_plans(builder, common, req, ratios, metadata_tokens, noncausal, index_topk, mask_key) -> None:
    req.native_smla_plans = {}
    buffers = ops.cache_for(builder).setdefault("smla", {})
    plans = builder.common_v41_smla_metadata
    for plan_ratio in ratios:
        native_key = _native_smla_cache_key(builder._window_size, mask_key, plan_ratio)
        if native_key in plans:
            req.native_smla_plans[plan_ratio] = plans[native_key]
            continue
        buffer_key = (plan_ratio, metadata_tokens)
        native_plan = buffers.get(buffer_key)
        if native_plan is None:
            native_plan = torch.empty_like(builder._a5_smla_metadata)
            buffers[buffer_key] = native_plan

        def build_native_plan(plan_ratio=plan_ratio, native_plan=native_plan) -> None:
            ops.run_native_smla_plan_checked(
                native_plan,
                plan_ratio,
                metadata_tokens,
                noncausal,
                builder._window_size,
                index_topk,
                req.num_reqs,
                req.num_prefills,
                req.positions,
                req.ori_topk_length,
                req.seq_lens,
                common.query_start_loc,
                req.query_start_loc,
                builder._a5_smla_length_rows[:metadata_tokens],
                submission=get_device_metadata_submission(),
                cache_owner=builder,
            )

        req.native_smla_plans[plan_ratio] = builder._publish_task(
            plans, native_key, native_plan, DeviceMetadataStage.ATTENTION, build_native_plan
        )
    if req.smla_metadata is None:
        req.smla_metadata = req.native_smla_plans.get(0)
