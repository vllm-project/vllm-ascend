# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Fused decoder-layer strategy, group launcher, and HC boot."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import torch
from vllm.distributed import get_tp_group

from vllm_ascend.attention.utils import maybe_save_kv_layer_to_connector, wait_for_kv_layer_from_connector
from vllm_ascend.ops.fused_moe.router.fused_topk_router import (
    DEEPSEEK_V4_IMAGE_SENTINEL_BASE_ID,
    DEEPSEEK_V4_IMAGE_SENTINEL_COUNT,
)

from . import ops
from .attention import (
    QKVLaunchPlan,
    decode_metadata,
    prepare_decode_qkv_weights,
    try_prepare_qkv,
    wait_metadata,
)
from .moe import bind_moe_weights, get_tp8_window, run_tp8_fp4_moe
from .shape import DRAFT_LAYERS, HIDDEN, MX_GROUP_SIZE, DecodeShape, DeferredTail

_BOOT_MODE_HIDDEN = 1
_BOOT_MODE_EMBEDDING = 2
_STANDALONE_DRAFT_ROWS = 5
_MXFP8_SCALE_INT16_COLS = HIDDEN // (2 * MX_GROUP_SIZE)
_FUSED_SCALE_ROW_PITCH = 32
_W4B_MHC_FUSED_MODE = 2


class Mixes(NamedTuple):
    pre: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor


@dataclass(slots=True)
class LayerState:
    image_token_mask: torch.Tensor | None
    attention_inputs: tuple[torch.Tensor, Mixes] | None = None
    attention_qkv: tuple[torch.Tensor, torch.Tensor] | None = None
    fuse_tail_post_collapse: bool = False
    tail_post_collapsed: bool = False
    defer_tail_lmhead: bool = False
    deferred_tail_lmhead: DeferredTail | None = None


@dataclass(frozen=True, slots=True)
class BoundLayerOperands:
    spec: Any
    mla: Any
    current_mhc: Any
    next_mhc: Any
    front: Any
    window: Any
    w4a: Any
    weights: Any
    qkv_plan: QKVLaunchPlan


class _GroupLayerEntry(NamedTuple):
    w4a: Any
    mla: Any
    current_mhc: Any
    next_mhc: Any
    moe: Any
    front: Any


def _mhc_weights(layer: Any, *, attn: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if attn:
        return layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, layer.input_layernorm.weight
    return layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, layer.post_attention_layernorm.weight


def _cached_sinks_f32(attn: Any) -> torch.Tensor:
    cache = ops.cache_for(attn)
    sinks = cache.get("sinks")
    if sinks is None:
        sinks = attn.attn_sink.detach().float().contiguous()
        cache["sinks"] = sinks
    return sinks


def try_hc_boot_layer(
    shape: DecodeShape,
    model: Any,
    first_layer: Any,
    input_ids: torch.Tensor | None,
    *,
    rows: int,
    hidden_states: torch.Tensor | None = None,
):
    """Fuse embedding, HC-Pre, RMSNorm and QKV MXFP8 boot for target and draft."""
    image_base = (
        getattr(model.config, "image_sentinel_base_id", DEEPSEEK_V4_IMAGE_SENTINEL_BASE_ID)
        if getattr(model.config, "vision_n_layers", 0)
        else None
    )
    if rows == shape.draft_rows:
        if not model.tp8_draft_embedding or input_ids is None or input_ids.shape != (rows,):
            return None
        source = model.embed_tokens.weight
        initial_mode = _BOOT_MODE_EMBEDDING
    else:
        if hidden_states is None or hidden_states.shape != (rows, HIDDEN) or first_layer.engram is not None:
            return None
        source = hidden_states
        initial_mode = _BOOT_MODE_HIDDEN
    boot = ops.try_hc_boot(
        source,
        input_ids,
        _mhc_weights(first_layer, attn=True),
        first_layer.norm_eps,
        first_layer.hc_eps,
        num_tokens=rows,
        emit_qkv=True,
        initial_mode=initial_mode,
        supplied=None,
        use_table=None,
        image_base=image_base or 0,
        image_count=DEEPSEEK_V4_IMAGE_SENTINEL_COUNT if image_base is not None else 0,
    )
    if boot is None:
        if rows == shape.draft_rows:
            return (
                ops.run_draft_embedding_hc5(
                    input_ids,
                    model.embed_tokens.weight.detach(),
                    image_base=image_base,
                    image_count=DEEPSEEK_V4_IMAGE_SENTINEL_COUNT,
                ),
                None,
                None,
            )
        return None
    res, pre_mix, mask, y, new_pre, new_post, new_comb, fp8, gemm_sf = boot
    return (
        (res, pre_mix, mask if image_base is not None else None),
        (y, Mixes(pre=new_pre, post=new_post, comb=new_comb)),
        (fp8, gemm_sf),
    )


def finish_tail_handoff(strategy, layer, output, y_res, y_post, y_comb, y_pre, state: LayerState):
    if state.defer_tail_lmhead:
        state.deferred_tail_lmhead = DeferredTail(output, y_res, y_post, y_comb, y_pre)
        state.tail_post_collapsed = True
        return output, y_pre
    vector_cores = strategy.vector_cores
    collapsed = ops.post_collapse_hc(output, y_res, y_post, y_comb, y_pre, vector_cores=vector_cores)
    if collapsed is not None:
        state.tail_post_collapsed = True
        return collapsed, y_pre
    return layer.hc_post(output, y_res, y_post, y_comb), y_pre


class FusedDecodeLayerStrategy:
    """Fused SWA decode strategy for the 3-layer DSpark draft group and single-layer fallback."""

    def __init__(self, shape: DecodeShape) -> None:
        self.shape = shape
        self.vector_cores = torch.npu.get_device_properties(torch.npu.current_device()).vector_core_num

    def prepare_input(self, layer: Any, residual: torch.Tensor, pre_mix: torch.Tensor):
        if decode_metadata(layer) is None:
            return None

        out = ops.initial_hc_pre_norm(residual, pre_mix, *_mhc_weights(layer, attn=True), layer.norm_eps, layer.hc_eps)
        return None if out is None else (out[0], Mixes(pre=out[3], post=out[1], comb=out[2]))

    def bind_layer_operands(
        self, layer, following, x, residual, mixes, packed, state, metadata, rows, *, grouped: bool = False
    ) -> BoundLayerOperands | None:
        attn, swa = layer.self_attn, metadata.swa
        plans = swa.native_smla_plans
        if not plans or 0 not in plans:
            return None
        cos, sin = metadata.rope(attn.rotary_emb.layername, rows)
        wo_a, wo_b = attn.wo_a, attn.wo_b
        w4a = ops.bind_w4a_inputs(
            x, cos, sin, wo_a.weight, wo_a.weight_scale, wo_b.weight, wo_b.weight_scale, cache_owner=attn
        )
        window = get_tp8_window(x)
        weights = (
            bind_moe_weights(layer.mlp, x, state.image_token_mask) if w4a is not None and window is not None else None
        )
        # Standalone draft accepts W4A4 only. Decline before preparing an
        # unpacked QKV input, which has no standalone draft MX entry.
        if weights is None or (weights.w4a8 and not grouped):
            return None
        if weights.w4a8:
            # The HC boot pack uses ceil scales. Match the standalone W4A8
            # max-exponent quantizer and the 32-row fused layer scale pitch.
            import torch_npu

            q, sf = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
            scales = x.new_empty((_MXFP8_SCALE_INT16_COLS, _FUSED_SCALE_ROW_PITCH), dtype=torch.int16).T[:rows]
            scales.copy_(sf.view(torch.int16).reshape(rows, _MXFP8_SCALE_INT16_COLS))
            packed = (q, scales)
        qkv_plan = try_prepare_qkv(self.shape, attn, x, swa, cos, sin, packed)
        if qkv_plan is None:
            return None
        plan = plans[0]
        wait_metadata("ATTENTION", id(plan))
        prepared = ops.prepare_fused_layer_launch(
            rows=rows,
            kind="r21_mla",
            ratio=0,
            plan=plan,
            original_cache=attn.dsa_attn.swa_cache_layer.kv_cache,
            compressed_cache=None,
            ori_sparse_indices=swa.ori_sparse_indices,
            ori_topk_length=swa.ori_topk_length,
            swa_block_table=swa.block_table,
            swa_query_start_loc=swa.query_start_loc,
            cmp_indices=None,
            cmp_lengths=None,
            cmp_table=None,
            attn_sink=attn.attn_sink,
            softmax_scale=float(attn.softmax_scale),
            args=qkv_plan.args,
            stride=qkv_plan.scale_stride,
            residual=residual,
            pre=mixes.pre,
            post=mixes.post,
            comb=mixes.comb,
            cur_mhc_weights=_mhc_weights(layer, attn=False),
            cur_eps=(layer.norm_eps, layer.hc_eps),
            next_mhc_weights=None if following is None else _mhc_weights(following, attn=True),
            next_eps=None if following is None else (following.norm_eps, following.hc_eps),
            consumer_info=None,
            fuse_boundary_moe=following is None,
        )
        if prepared is None:
            return None
        spec, mla, current_mhc, next_mhc, front = prepared
        return BoundLayerOperands(spec, mla, current_mhc, next_mhc, front, window, w4a, weights, qkv_plan)

    def try_forward(
        self, layer: Any, next_layer, x, residual, mixes, packed, state: LayerState
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        rows = self.shape.draft_rows
        # Only the five-row draft has a standalone layer kernel.
        if rows != _STANDALONE_DRAFT_ROWS or layer.mlp.tp8_decode_shard is None:
            return None
        runtime = decode_metadata(layer)
        if runtime is None or runtime[1].swa.num_actual_tokens != rows:
            return None
        _, metadata = runtime
        bound = self.bind_layer_operands(layer, next_layer, x, residual, mixes, packed, state, metadata, rows)
        if bound is None:
            return None
        attn = layer.self_attn
        wait_for_kv_layer_from_connector(attn.v41_layer_name)
        result = ops.launch_fused_layer(
            bound.spec,
            bound.window,
            bound.w4a,
            bound.mla,
            bound.current_mhc,
            bound.next_mhc,
            bound.weights,
            bound.front,
            x,
            cpu_group=get_tp_group().cpu_group,
            return_expert_output=True,
        )
        if len(result) != 3:
            raise RuntimeError("Expected decoder expert output slot")
        y, next_out, expert_output = result
        maybe_save_kv_layer_to_connector(attn.v41_layer_name, attn.dsa_attn.swa_cache_layer.kv_cache)
        if next_out is not None:
            state.attention_inputs = (next_out.hidden, Mixes(next_out.pre, next_out.post, next_out.comb))
            state.attention_qkv = (
                next_out.fp8,
                next_out.fp8_scale.view(torch.int16).view(_MXFP8_SCALE_INT16_COLS, rows).T,
            )
            return next_out.residual, y.pre

        output = (
            expert_output
            if expert_output is not None
            else run_tp8_fp4_moe(y.hidden, bound.weights, bound.window, packed=(y.fp8, y.fp8_scale))
        )
        if state.fuse_tail_post_collapse:
            return finish_tail_handoff(self, layer, output, y.residual, y.post, y.comb, y.pre, state)
        return layer.hc_post(output, y.residual, y.post, y.comb), y.pre


def _entry_identity(entry: _GroupLayerEntry) -> tuple[int, ...]:
    return (
        entry.front.qkv_weight.data_ptr(),
        entry.mla.ori_kv.data_ptr(),
        entry.mla.ori_table.data_ptr(),
        entry.front.slots.data_ptr(),
        entry.w4a.woa.data_ptr(),
        entry.moe.w13.data_ptr(),
        0 if entry.next_mhc is None else entry.next_mhc.projection.data_ptr(),
    )


def _get_or_build_group_desc(model, key, entries: list[_GroupLayerEntry], identity: tuple[tuple[int, ...], ...]):
    descs = ops.cache_for(model).setdefault("groups", {})
    cached = descs.get(key)
    if cached is not None and cached[0] == identity:
        return cached[1]
    if torch.npu.is_current_stream_capturing():
        return None

    device = entries[0].w4a.woa.device
    desc = ops.build_fused_group_descriptor(entries, device)
    descs[key] = (identity, desc)
    return desc


def _bind_group_entries(
    layers, next_for, context, rope, image_mask, x, residual, mixes, head_entry: _GroupLayerEntry
) -> list[_GroupLayerEntry] | None:
    cos, sin = rope

    def bind_mhc(layer, *, attn: bool):
        weights = (w.detach() for w in _mhc_weights(layer, attn=attn))
        return ops.MHCInputs(residual, *mixes, *weights, float(layer.norm_eps), float(layer.hc_eps))

    entries: list[_GroupLayerEntry] = [head_entry]
    for layer_obj, next_layer in zip(layers[1:], next_for[1:], strict=True):
        attn = layer_obj.self_attn
        meta = attn.v41_impl._get_layer_metadata(context.attn_metadata)
        if meta is None or meta.swa.flat_slot_mapping is None:
            return None
        wo_a, wo_b = attn.wo_a, attn.wo_b
        w4a = ops.bind_w4a_inputs(
            x, cos, sin, wo_a.weight, wo_a.weight_scale, wo_b.weight, wo_b.weight_scale, cache_owner=attn
        )
        moe = bind_moe_weights(layer_obj.mlp, x, image_mask) if w4a is not None else None
        qkv_w = prepare_decode_qkv_weights(attn) if moe is not None else None
        ori_kv = attn.dsa_attn.swa_cache_layer.kv_cache
        cache_view_and_gap = ops.attention.swa_cache_view_and_gap(ori_kv) if qkv_w is not None else None
        if w4a is None or moe is None or qkv_w is None or cache_view_and_gap is None:
            return None
        cache_view, gap_units = cache_view_and_gap
        mla = replace(head_entry.mla, ori_kv=ori_kv, ori_table=meta.swa.block_table, sinks=_cached_sinks_f32(attn))
        current_mhc = bind_mhc(layer_obj, attn=False)
        next_mhc = None if next_layer is None else bind_mhc(next_layer, attn=True)
        # All layers use the head's activation, RoPE and scratch bindings.
        front = replace(
            head_entry.front,
            qkv_weight=qkv_w[0],
            qkv_scale=qkv_w[1],
            q_gamma=attn.q_norm.weight.detach(),
            kv_gamma=attn.kv_norm.weight.detach(),
            qb_weight=qkv_w[2],
            qb_scale=qkv_w[3],
            slots=meta.swa.flat_slot_mapping,
            cache=cache_view,
            gap_units=gap_units,
            q_eps=float(attn.q_norm.variance_epsilon),
            kv_eps=float(attn.kv_norm.variance_epsilon),
        )
        entries.append(_GroupLayerEntry(w4a, mla, current_mhc, next_mhc, moe, front))
    return entries


def _prepare_draft_group_entries(
    strategy: FusedDecodeLayerStrategy, model, layers, hidden_states, mhc_state: LayerState
):
    runtime = decode_metadata(layers[0])
    if runtime is None or runtime[1].swa.num_actual_tokens != strategy.shape.draft_rows:
        return None
    next_for = [*layers[1:], None]
    context, metadata = runtime
    rows = metadata.swa.num_actual_tokens
    head_layer = layers[0]
    head_attn = head_layer.self_attn
    rope = metadata.rope(head_attn.rotary_emb.layername, rows)
    x, mixes = mhc_state.attention_inputs
    head_bound = strategy.bind_layer_operands(
        head_layer,
        layers[1],
        x,
        hidden_states,
        mixes,
        mhc_state.attention_qkv,
        mhc_state,
        metadata,
        rows,
        grouped=True,
    )
    if head_bound is None:
        return None
    scale_stride = head_bound.qkv_plan.scale_stride
    if head_bound.next_mhc is None or scale_stride not in (rows, _FUSED_SCALE_ROW_PITCH):
        return None
    if head_bound.weights.w4a8 and (
        scale_stride != _FUSED_SCALE_ROW_PITCH or ops.stream_grid(torch.npu.current_stream(x.device)) != ops.DECODE_GRID
    ):
        return None
    head_front = ops.R21FrontBundle(*head_bound.qkv_plan.args)
    head_entry = _GroupLayerEntry(
        w4a=head_bound.w4a,
        mla=replace(head_bound.mla, sinks=_cached_sinks_f32(head_attn)),
        current_mhc=head_bound.current_mhc,
        next_mhc=head_bound.next_mhc,
        moe=head_bound.weights,
        front=head_front,
    )
    entries = _bind_group_entries(
        layers,
        next_for,
        context,
        rope,
        mhc_state.image_token_mask,
        x,
        hidden_states,
        mixes,
        head_entry,
    )
    if entries is None or any(entry.moe.w4a8 != head_entry.moe.w4a8 for entry in entries[1:]):
        return None
    desc_gm = _get_or_build_group_desc(model, len(layers), entries, tuple(map(_entry_identity, entries)))
    if desc_gm is None:
        return None
    return rows, x, scale_stride, head_bound.window, head_entry, desc_gm


def try_forward_draft_group(strategy: FusedDecodeLayerStrategy, model, layers, hidden_states, mhc_state: LayerState):
    """Bind all three SWA layers and reuse their descriptor on graph replay."""
    if (
        len(layers) != DRAFT_LAYERS
        or mhc_state.attention_inputs is None
        or mhc_state.attention_qkv is None
        or any(layer.mlp.tp8_decode_shard is None for layer in layers)
    ):
        return None
    prepared = _prepare_draft_group_entries(strategy, model, layers, hidden_states, mhc_state)
    if prepared is None:
        return None
    rows, x, stride, window, head_entry, desc_gm = prepared
    for layer in layers:
        wait_for_kv_layer_from_connector(layer.self_attn.v41_layer_name)

    head_layer = layers[0]
    head_eps = (float(head_layer.norm_eps), float(head_layer.hc_eps))
    layer_spec = ops.FusedLayerSpec(
        rows,
        ops.FrontEndKind.R21_MLA,
        ops.BackEndKind.W4A_N1_FULL,
        swa_only=True,
        quant_mode=0,
        projection_stride=stride,
        w4b_mhc_mode=_W4B_MHC_FUSED_MODE,
        w4b_gsf_stride=stride,
    )
    group_spec = ops.FusedGroupSpec(layer_spec, head_mla_only=False, w4a8=head_entry.moe.w4a8, tail_boundary_moe=True)
    res = ops.launch_fused_decode_group(
        group_spec,
        desc_gm,
        len(layers),
        window,
        head_entry.w4a,
        head_entry.mla,
        head_entry.current_mhc,
        head_eps,
        head_entry.moe,
        head_entry.front,
        x,
        cpu_group=get_tp_group().cpu_group,
    )
    if res is None:
        return None
    mhc_state.attention_inputs = None
    mhc_state.attention_qkv = None
    for layer in layers:
        attn = layer.self_attn
        maybe_save_kv_layer_to_connector(attn.v41_layer_name, attn.dsa_attn.swa_cache_layer.kv_cache)
    tail_y, expert_output, _, _, _ = res
    return finish_tail_handoff(
        strategy,
        layers[-1],
        expert_output,
        tail_y.residual,
        tail_y.post,
        tail_y.comb,
        tail_y.pre,
        mhc_state,
    )
