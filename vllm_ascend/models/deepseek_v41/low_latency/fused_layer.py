# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Fused decoder-layer strategy, Track F superkernel launcher, and HC boot."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch
from vllm.config import CUDAGraphMode

from . import DeferredEngramPost, TailAuxCollector, TargetEmbedBootSlot
from .attention import (
    decode_rows,
    prepare_decode_qkv_weights,
    publish_source_layer,
    try_prepare_qkv,
    try_project_consumer,
)
from .moe import bind_moe_weights, get_tp8_window, run_tp8_fp4_moe

_STANDALONE_MOE_LAYERS = frozenset({0, 13, 39})


def select_layer_front(role: Any, cpu_upper_bound: int | None, *, short_graph: bool) -> str | None:
    if role.is_kv_source:
        return "mla_only"
    if role.is_index_source:
        if role.compress_ratio == 1 and role.uses_candidate_filter:
            if not short_graph:
                return "mla_only"
            if cpu_upper_bound is not None and 6 <= cpu_upper_bound <= 512:
                return "consumer_short"
        return None
    return "r21_mla"


def _decode_metadata(layer: Any) -> tuple[Any, Any] | None:
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return None
    ctx = get_forward_context()
    if ctx.attn_metadata is None:
        return None
    meta = layer.self_attn.v41_impl._get_layer_metadata(ctx.attn_metadata)
    return (ctx, meta) if decode_rows(meta.swa) and meta.swa.dcp_read_layout is None else None


def _mhc_weights(layer: Any, *, attn: bool):
    if attn:
        return layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, layer.input_layernorm.weight
    return layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, layer.post_attention_layernorm.weight


def _cached_sinks_f32(attn: Any) -> torch.Tensor:
    sinks = getattr(attn, "_tp8_sinks_f32", None)
    src = attn.attn_sink.detach()
    if sinks is None or sinks.device != src.device or sinks.shape != src.shape:
        sinks = src.float().contiguous()
        attn._tp8_sinks_f32 = sinks
    return sinks


def try_hc_boot_layer(model: Any, first_layer: Any, input_ids: torch.Tensor | None, *, rows: int, hidden_states=None, inputs_embeds=None):
    """Fused initial embedding/residual -> HC-Pre -> RMSNorm -> QKV MXFP8 boot for Target (6) or Draft (5)."""
    from dsv41_kernels.fused_layer import try_hc_boot

    from vllm_ascend.ops.fused_moe.router.fused_topk_router import (
        DEEPSEEK_V4_IMAGE_SENTINEL_BASE_ID,
        DEEPSEEK_V4_IMAGE_SENTINEL_COUNT,
    )

    from ..model import MHCMixes

    image_base = getattr(model.config, "image_sentinel_base_id", DEEPSEEK_V4_IMAGE_SENTINEL_BASE_ID) if getattr(model.config, "vision_n_layers", 0) else None
    if rows == 5:
        if not getattr(model, "tp8_draft_embedding", False) or input_ids is None or input_ids.shape != (5,):
            return None
        source, initial_mode, supplied, use_table = model.embed_tokens.weight, 2, None, None
    else:
        if hidden_states is None or hidden_states.shape != (6, 5120) or first_layer.engram is not None:
            return None
        source, initial_mode, supplied, use_table = hidden_states, 1, None, None
        slot: TargetEmbedBootSlot | None = getattr(model, "_tp8_embed_slot", None)
        if slot is not None and inputs_embeds is not None and inputs_embeds.data_ptr() == slot.dummy_embeds_ptr and getattr(model, "tp8_target_embedding", False):
            source, initial_mode, supplied, use_table = model.embed_tokens.weight, 3, inputs_embeds, slot.use_table_flag

    boot = try_hc_boot(
        source, input_ids, _mhc_weights(first_layer, attn=True), first_layer.norm_eps, first_layer.hc_eps,
        num_tokens=rows, emit_qkv=True, initial_mode=initial_mode, supplied=supplied, use_table=use_table,
        image_base=image_base or 0, image_count=DEEPSEEK_V4_IMAGE_SENTINEL_COUNT if image_base is not None else 0,
    )
    if boot is None:
        if rows == 5:
            from dsv41_kernels.spec_decode import run_draft_embedding_hc5

            return run_draft_embedding_hc5(input_ids, model.embed_tokens.weight.detach(), image_base=image_base, image_count=DEEPSEEK_V4_IMAGE_SENTINEL_COUNT), None, None
        return None
    if initial_mode == 3 and input_ids is not None and torch.npu.is_current_stream_capturing():
        model._tp8_embed_slot.captured_input_ids_ptr = input_ids.data_ptr()
    res, pre_mix, mask, y, new_pre, new_post, new_comb, fp8, gemm_sf = boot
    return (res, pre_mix, mask if image_base is not None else None), (y, MHCMixes(pre=new_pre, post=new_post, comb=new_comb)), (fp8, gemm_sf)


def finish_tail_handoff(layer, output, y_res, y_post, y_comb, y_pre, state, *, draft: bool, aux_res=None, aux_out=None):
    """Unified tail collapse or deferred MIX BF16 LMHead handoff."""
    if getattr(state, "defer_tail_lmhead", False):
        if draft:
            state.deferred_tail_lmhead = (output, y_res, y_post, y_comb, y_pre, None)
            state.tail_post_collapsed = True
            return output, y_pre
        if aux_res is not None and len(aux_res) == 3:
            state.deferred_tail_lmhead = (output, y_res, y_post, y_comb, y_pre, tuple(aux_res))
            state.tail_aux = None
            state.tail_post_collapsed = True
            return output, y_pre

    from dsv41_kernels.spec_decode import collapse_with_aux, post_collapse_hc

    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

    vc = get_vectorcore_num()
    if not draft and aux_res is not None and len(aux_res) == 3:
        fused = collapse_with_aux(output, y_res, y_post, y_comb, y_pre, tuple(aux_res), vector_cores=vc)
        if fused is not None:
            if aux_out is not None:
                aux_out.extend(fused[1])
            state.tail_aux = None
            state.tail_post_collapsed = True
            return fused[0], y_pre
    if not draft and aux_res and aux_out is not None:
        aux_out.extend(t.mean(dim=1) for t in aux_res)
        state.tail_aux = None
    collapsed = post_collapse_hc(output, y_res, y_post, y_comb, y_pre, vector_cores=vc)
    if collapsed is not None:
        state.tail_post_collapsed = True
        return collapsed, y_pre
    return layer.hc_post(output, y_res, y_post, y_comb), y_pre


class FusedDecodeLayerStrategy:
    """Single-layer fused strategy for L0, L1, Short Graph consumer_short, and fallbacks."""

    def __init__(self, *, draft: bool) -> None:
        self.draft = draft

    def prepare_input(self, layer: Any, residual: torch.Tensor, pre_mix: torch.Tensor):
        if residual.shape[:1] != (5 if self.draft else 6,) or _decode_metadata(layer) is None:
            return None
        from dsv41_kernels.fused_layer import initial_hc_pre_norm

        from ..model import MHCMixes

        out = initial_hc_pre_norm(residual, pre_mix, *_mhc_weights(layer, attn=True), layer.norm_eps, layer.hc_eps)
        return None if out is None else (out[0], MHCMixes(pre=out[3], post=out[1], comb=out[2]))

    def try_engram_boundary(self, layer: Any, hidden, pre_mix, lookup, mask, state):
        engram = layer.engram
        if engram is None or not getattr(engram, "_tp8_wkv", False) or state.attention_inputs is not None or _decode_metadata(layer) is None:
            return None
        from dsv41_kernels.fused_layer import engram_gate_hc, is_valid_engram_post, validate_engram_gate_inputs
        from vllm.distributed import tensor_model_parallel_all_gather

        from ..model import MHCMixes

        weights = (engram.q_weight, engram.k_weight, *_mhc_weights(layer, attn=True))
        if not validate_engram_gate_inputs(hidden, pre_mix, lookup, mask, weights):
            return None
        kv = tensor_model_parallel_all_gather(lookup)
        deferred: DeferredEngramPost | None = getattr(state, "engram_post", None)
        post_tuple = (deferred.output, deferred.post, deferred.comb) if deferred is not None else None
        post_ok = is_valid_engram_post(post_tuple, hidden.device)
        if deferred is not None and not post_ok:
            hidden = layer.hc_post(deferred.output, hidden, deferred.post, deferred.comb)
        state.engram_post = None
        residual, x, pre, post, comb, fp8, scale = engram_gate_hc(
            hidden, pre_mix, kv, mask, *weights, engram.eps, layer.norm_eps, layer.hc_eps,
            post_inputs=post_tuple if post_ok else None,
        )
        state.attention_inputs = (x, MHCMixes(pre=pre, post=post, comb=comb))
        state.attention_qkv = fp8, scale.view(torch.int16).view(80, 32).T[:6]
        return residual

    def bind_layer_operands(self, layer, following, x, residual, mixes, packed, state, context, metadata, rows):
        from dsv41_kernels.fused_layer import bind_w4a_inputs, prepare_fused_layer_launch

        from vllm_ascend.worker.device_metadata import DeviceMetadataStage, wait_for_device_metadata

        attn, impl, swa = layer.self_attn, layer.self_attn.v41_impl, metadata.swa
        opts = context.additional_kwargs
        upper = opts.get("dsv41_short_replay_upper_bound")
        short_graph = context.cudagraph_runtime_mode == CUDAGraphMode.FULL and opts.get("dsv41_short_graph") is True
        kind = "r21_mla" if self.draft else select_layer_front(impl.role, upper if type(upper) is int else None, short_graph=short_graph)
        if following is None and kind == "consumer_short":
            kind = "mla_only"
        ratio = impl.role.compress_ratio if impl.role.has_long_context else 0
        plans = swa.native_smla_plans
        if kind is None or not plans or ratio not in plans:
            return None
        cos, sin = metadata.rope(attn.rotary_emb.layername, rows)
        a, b = attn.wo_a, attn.wo_b
        w4a = bind_w4a_inputs(x, cos, sin, a.weight, a.weight_scale, b.weight, b.weight_scale, cache_owner=attn)
        window = get_tp8_window(x)
        weights = bind_moe_weights(layer.mlp, x, state.image_token_mask) if w4a is not None and window is not None else None
        qkv_plan = try_prepare_qkv(attn, x, swa, cos, sin, packed) if weights is not None else None
        if qkv_plan is None:
            return None
        plan = plans[ratio]
        wait_for_device_metadata(DeviceMetadataStage.ATTENTION, id(plan))
        consumer_info = None
        if kind == "consumer_short" and metadata.indexer is not None:
            source_cache, idx = impl._read_index_cache(attn, metadata.indexer.cache)
            consumer_info = (source_cache[0], metadata.positions[:6], idx.query_start_loc, idx.cache_seq_lens, idx.block_table, upper)
        shared = attn.shared_state if ratio else None
        prepared = prepare_fused_layer_launch(
            rows=rows, kind=kind, ratio=ratio, plan=plan,
            original_cache=attn.dsa_attn.swa_cache_layer.kv_cache,
            compressed_cache=None if not ratio else context.no_compile_layers[impl.long_kv_source_prefix].kv_cache,
            ori_sparse_indices=swa.ori_sparse_indices, ori_topk_length=swa.ori_topk_length,
            swa_block_table=swa.block_table, swa_query_start_loc=swa.query_start_loc,
            cmp_indices=None if shared is None else shared.topk_indices,
            cmp_lengths=None if shared is None else shared.topk_lengths,
            cmp_table=None if not ratio else metadata.attention.block_table,
            attn_sink=attn.attn_sink, softmax_scale=float(attn.softmax_scale),
            args=qkv_plan.args, stride=qkv_plan.scale_stride,
            residual=residual, pre=mixes.pre, post=mixes.post, comb=mixes.comb,
            cur_mhc_weights=_mhc_weights(layer, attn=False), cur_eps=(layer.norm_eps, layer.hc_eps),
            next_mhc_weights=None if following is None else _mhc_weights(following, attn=True),
            next_eps=None if following is None else (following.norm_eps, following.hc_eps),
            consumer_info=consumer_info, fuse_boundary_moe=following is None,
        )
        if prepared is None:
            return None
        return prepared[0], window, w4a, prepared[1], prepared[2], prepared[3], weights, prepared[4], kind, short_graph, qkv_plan

    def try_forward(self, layer: Any, next_layer, x, residual, mixes, packed, state) -> tuple[torch.Tensor, torch.Tensor] | None:
        rows = 5 if self.draft else 6
        boundary = (next_layer is None) if self.draft else (layer.layer_idx in _STANDALONE_MOE_LAYERS)
        following = None if boundary else next_layer
        if state is None or layer.mlp.tp8_decode_shard is None or (not boundary and (following is None or following.engram is not None)):
            return None
        runtime = _decode_metadata(layer)
        if runtime is None or runtime[1].swa.num_actual_tokens != rows:
            return None
        context, metadata = runtime
        bound = self.bind_layer_operands(layer, following, x, residual, mixes, packed, state, context, metadata, rows)
        if bound is None:
            return None
        spec, window, w4a, mla, current_mhc, next_mhc, weights, front, kind, short_graph, qkv_plan = bound

        attn, impl = layer.self_attn, layer.self_attn.v41_impl
        if kind == "mla_only" and impl.role.is_kv_source:
            if not publish_source_layer(layer, x, metadata, qkv_plan, *metadata.rope(attn.rotary_emb.layername, rows), short_graph=short_graph):
                return None
        else:
            from vllm_ascend.attention.utils import wait_for_kv_layer_from_connector

            wait_for_kv_layer_from_connector(attn.v41_layer_name)
            if kind == "mla_only":
                query = try_project_consumer(impl, attn, x, metadata, qkv_plan)
                if query is None:
                    return None
                mla = replace(mla, query=query)

        from dsv41_kernels.fused_layer import launch_fused_layer
        from vllm.distributed import get_tp_group

        from vllm_ascend.attention.utils import maybe_save_kv_layer_to_connector

        from ..model import MHCMixes

        y, next_out, expert_output = launch_fused_layer(
            spec, window, w4a, mla, current_mhc, next_mhc, weights, front, x,
            cpu_group=getattr(get_tp_group(), "cpu_group", None), return_expert_output=True,
        )
        maybe_save_kv_layer_to_connector(attn.v41_layer_name, attn.dsa_attn.swa_cache_layer.kv_cache)
        if next_out is not None:
            state.attention_inputs = (next_out.hidden, MHCMixes(pre=next_out.pre, post=next_out.post, comb=next_out.comb))
            state.attention_qkv = (next_out.fp8, next_out.fp8_scale.view(torch.int16).view(80, rows).T)
            return next_out.residual, y.pre

        output = expert_output if expert_output is not None else run_tp8_fp4_moe(y.hidden, weights, window, draft=self.draft, packed=(y.fp8, y.fp8_scale))
        if getattr(state, "fuse_next_engram_post", False):
            state.engram_post = DeferredEngramPost(output=output, post=y.post, comb=y.comb)
            return y.residual, y.pre
        if getattr(state, "defer_tail_lmhead", False) or getattr(state, "fuse_tail_post_collapse", False):
            ta = getattr(state, "tail_aux", None)
            return finish_tail_handoff(layer, output, y.residual, y.post, y.comb, y.pre, state, draft=self.draft, aux_res=None if ta is None else list(ta.residuals), aux_out=None if ta is None else ta.outputs)
        return layer.hc_post(output, y.residual, y.post, y.comb), y.pre


def _entry_identity(entry) -> tuple[int, ...]:
    w4a, mla, _, nxt_mhc, moe, front = entry
    return (front.qkv_weight.data_ptr(), mla.ori_kv.data_ptr(), mla.ori_table.data_ptr(), front.slots.data_ptr(), w4a.woa.data_ptr(), moe.w13.data_ptr(), 0 if nxt_mhc is None else nxt_mhc.projection.data_ptr())


def _is_inline_c1_consumer(layer_obj: Any, metadata: Any, upper_int: int | None, *, short_graph: bool) -> bool:
    attn = layer_obj.self_attn
    impl, role = attn.v41_impl, attn.v41_impl.role
    return (
        not short_graph and select_layer_front(role, upper_int, short_graph=short_graph) == "mla_only"
        and role.uses_candidate_filter and not role.is_kv_source and role.compress_ratio == 1
        and not impl.use_deepselect_indexer and metadata.indexer is not None and attn.shared_state is not None
    )


def _bind_inline_c1_consumers(group_layers: list[Any], stage1_kinds: list[int], metadata: Any, head_cu: torch.Tensor | None = None):
    from dsv41_kernels.fused_layer import bind_c1_consumer_context

    from .attention import _prepare_index_weights

    slots: list[tuple[Any, Any, Any, Any, Any] | None] = []
    for layer_obj, kind in zip(group_layers, stage1_kinds, strict=True):
        if kind != 1:
            slots.append(None)
            continue
        attn = layer_obj.self_attn
        if attn.shared_state is None or metadata.indexer is None:
            return None
        cache, read = attn.v41_impl._read_index_cache(attn, metadata.indexer.cache)
        slots.append((cache, read, attn.shared_state, _prepare_index_weights(attn.indexer), read.qli_metadata))
    return bind_c1_consumer_context(slots, metadata.positions, head_cu)


def _get_or_build_group_desc(owner: Any, attr: str, key: Any, entries: list[Any], identity: tuple[Any, ...], device: torch.device, *, stage1_kinds: list[int] | None = None, consumer_weights: list[Any] | None = None):
    descs = getattr(owner, attr, None)
    if descs is None:
        descs = {}
        setattr(owner, attr, descs)
    cached = descs.get(key)
    if cached is not None and cached[0] == identity:
        return cached[1]
    if torch.npu.is_current_stream_capturing():
        return None
    from dsv41_kernels.fused_layer import build_fused_group_descriptor

    desc = build_fused_group_descriptor(entries, device, stage1_kinds=stage1_kinds, consumer_weights=consumer_weights)
    descs[key] = (identity, desc)
    return desc


def _bind_group_entries(layers, next_for, *, rows: int, x, residual, pre, post, comb, context, cos, sin, image_mask, head_entry=None, head_mla=None, head_front=None):
    from dsv41_kernels.attention import swa_cache_view_and_gap
    from dsv41_kernels.fused_layer import MHCInputs, MLATensors, R21FrontBundle, bind_w4a_inputs

    dummy_t = None if head_mla is not None else torch.empty((1,), dtype=torch.uint8, device=x.device)
    scratch, body_front = None, head_front
    entries, identities = [], []
    for pos, (layer_obj, nxt_layer) in enumerate(zip(layers, next_for, strict=True)):
        if pos == 0 and head_entry is not None:
            entries.append(head_entry)
            identities.append(_entry_identity(head_entry))
            continue
        l_attn = layer_obj.self_attn
        l_meta = l_attn.v41_impl._get_layer_metadata(context.attn_metadata)
        if l_meta is None or l_meta.swa.flat_slot_mapping is None:
            return None
        a, b = l_attn.wo_a, l_attn.wo_b
        l_w4a = bind_w4a_inputs(x, cos, sin, a.weight, a.weight_scale, b.weight, b.weight_scale, cache_owner=l_attn)
        l_moe = bind_moe_weights(layer_obj.mlp, x, image_mask) if l_w4a is not None else None
        qkv_w = prepare_decode_qkv_weights(l_attn) if l_moe is not None else None
        ori_kv = l_attn.dsa_attn.swa_cache_layer.kv_cache
        cv = swa_cache_view_and_gap(ori_kv) if qkv_w is not None else None
        if l_w4a is None or l_moe is None or qkv_w is None or cv is None:
            return None
        l_mla = (
            replace(head_mla, ori_kv=ori_kv, ori_table=l_meta.swa.block_table, sinks=_cached_sinks_f32(l_attn))
            if head_mla is not None
            else MLATensors(None, ori_kv, dummy_t, l_meta.swa.block_table, dummy_t, _cached_sinks_f32(l_attn), dummy_t, dummy_t, dummy_t, None, None, None, None, 1.0, 1, dummy_t)
        )
        l_cur_mhc = MHCInputs(residual, pre, post, comb, *(w.detach() for w in _mhc_weights(layer_obj, attn=False)), float(layer_obj.norm_eps), float(layer_obj.hc_eps))
        l_nxt_mhc = None if nxt_layer is None else MHCInputs(residual, pre, post, comb, *(w.detach() for w in _mhc_weights(nxt_layer, attn=True)), float(nxt_layer.norm_eps), float(nxt_layer.hc_eps))
        if scratch is None:
            if head_front is not None and rows == 5:
                scratch = (head_front.activation, head_front.activation_scale, head_front.combined, head_front.scale_staging, head_front.quantized_q, head_front.q_scale, head_front.normalized_q, head_front.query)
            elif head_front is not None:
                scratch = (head_front.activation, head_front.activation_scale, x.new_empty((2, rows, 1792), dtype=torch.float32), x.new_empty((rows, 64), dtype=torch.uint8), x.new_empty((rows, 1280), dtype=torch.float8_e4m3fn), x.new_empty((rows, 40), dtype=torch.uint8), x.new_empty((rows, 1280)), x.new_empty((rows, 4096)))
            else:
                scratch = (dummy_t,) * 8
        l_front = R21FrontBundle(
            scratch[0], scratch[1], qkv_w[0], qkv_w[1], l_attn.q_norm.weight.detach(), l_attn.kv_norm.weight.detach(), qkv_w[2], qkv_w[3],
            cos.view(rows, 64), sin.view(rows, 64), l_meta.swa.flat_slot_mapping, cv[0],
            scratch[2], scratch[3], scratch[4], scratch[5], scratch[6], scratch[7],
            cv[1], float(l_attn.q_norm.variance_epsilon), float(l_attn.kv_norm.variance_epsilon),
        )
        if pos == 1 and rows == 6:
            body_front = l_front
        entry = (l_w4a, l_mla, l_cur_mhc, l_nxt_mhc, l_moe, l_front)
        entries.append(entry)
        identities.append(_entry_identity(entry))
    return entries, tuple(identities), body_front


def _launch_track_f_group(strategy: FusedDecodeLayerStrategy, model: Any, group_layers: list[Any], next_for: list[Any | None], hidden_states, mhc_state, context, metadata, *, rows: int, desc_attr: str, desc_key: Any, tail_boundary_moe: bool, short_graph: bool = False, stage1_kinds: list[int] | None = None):
    """Shared Track F superkernel binder & launcher for Target (T=6) and Draft (T=5) groups."""
    head_layer = group_layers[0]
    head_attn, head_impl = head_layer.self_attn, head_layer.self_attn.v41_impl
    head_cos, head_sin = metadata.rope(head_attn.rotary_emb.layername, rows)
    head_eps = (float(head_layer.norm_eps), float(head_layer.hc_eps))
    x, mixes = mhc_state.attention_inputs
    head_bound = strategy.bind_layer_operands(head_layer, group_layers[1], x, hidden_states, mixes, mhc_state.attention_qkv, mhc_state, context, metadata, rows)
    if head_bound is None:
        return None
    _, window, head_w4a, head_mla, head_mhc, head_next_mhc, head_moe, _, _, _, head_qkv_plan = head_bound
    if head_next_mhc is None or (rows == 5 and head_qkv_plan.scale_stride not in (5, 32)):
        return None

    from dsv41_kernels.fused_layer import BackEndKind, FrontEndKind, FusedGroupSpec, FusedLayerSpec, R21FrontBundle, launch_fused_decode_group
    from vllm.distributed import get_tp_group

    from vllm_ascend.attention.utils import maybe_save_kv_layer_to_connector, wait_for_kv_layer_from_connector

    head_front = R21FrontBundle(*head_qkv_plan.args)
    head_entry = (head_w4a, replace(head_mla, sinks=_cached_sinks_f32(head_attn)), head_mhc, head_next_mhc, head_moe, head_front)
    built = _bind_group_entries(
        group_layers, next_for, rows=rows, x=x, residual=hidden_states, pre=mixes.pre, post=mixes.post, comb=mixes.comb,
        context=context, cos=head_cos, sin=head_sin, image_mask=mhc_state.image_token_mask,
        head_entry=head_entry, head_mla=head_mla, head_front=head_front,
    )
    if built is None:
        return None
    entries, id_tuple, body_front = built
    base_id_tuple = id_tuple
    has_inline_c1 = stage1_kinds is not None and any(k == 1 for k in stage1_kinds)
    consumer_weights = c1_ctx = c1_meta_id = None
    if has_inline_c1:
        c1_bound = _bind_inline_c1_consumers(group_layers, stage1_kinds, metadata, head_mla.cu)
        if c1_bound is None:
            return None
        consumer_weights, weight_ids, c1_ctx, c1_meta_id = c1_bound
        id_tuple = id_tuple + (tuple(stage1_kinds), weight_ids)
    desc_gm = _get_or_build_group_desc(model, desc_attr, desc_key, entries, id_tuple, x.device, stage1_kinds=stage1_kinds if has_inline_c1 else None, consumer_weights=consumer_weights)
    if desc_gm is None:
        return None
    if has_inline_c1 and not torch.npu.is_current_stream_capturing() and isinstance(desc_key, tuple) and len(desc_key) == 4:
        _get_or_build_group_desc(model, desc_attr, (desc_key[0], desc_key[1], desc_key[2], False), entries, base_id_tuple, x.device)

    if rows == 6:
        if head_impl.role.is_kv_source:
            if not publish_source_layer(head_layer, x, metadata, head_qkv_plan, head_cos, head_sin, short_graph=short_graph):
                return None
        else:
            wait_for_kv_layer_from_connector(head_attn.v41_layer_name)
            query = try_project_consumer(head_impl, head_attn, x, metadata, head_qkv_plan)
            if query is None:
                return None
            head_mla = replace(head_mla, query=query)
        for body_layer in group_layers[1:]:
            wait_for_kv_layer_from_connector(body_layer.self_attn.v41_layer_name)
    else:
        for l in group_layers:
            wait_for_kv_layer_from_connector(l.self_attn.v41_layer_name)

    mhc_state.attention_inputs = mhc_state.attention_qkv = None
    stride = head_qkv_plan.scale_stride if rows == 5 else 6
    layer_spec = FusedLayerSpec(rows, FrontEndKind.R21_MLA, BackEndKind.W4A_N1_FULL, swa_only=(rows == 5), quant_mode=(0 if rows == 5 else 1), projection_stride=stride, w4b_mhc_mode=2, w4b_gsf_stride=stride)
    if has_inline_c1 and c1_meta_id is not None:
        from vllm_ascend.worker.device_metadata import DeviceMetadataStage, wait_for_device_metadata

        wait_for_device_metadata(DeviceMetadataStage.INDEXER, c1_meta_id)
    group_spec = FusedGroupSpec(
        layer_spec, head_mla_only=(rows == 6), tail_boundary_moe=tail_boundary_moe, inline_c1_consumer=has_inline_c1,
        consumer_pages=1 if has_inline_c1 and c1_ctx is not None else 0,
        consumer_pitch=int(c1_ctx.key.stride(0)) if has_inline_c1 and c1_ctx is not None else 0,
        consumer_capacity=1 if has_inline_c1 and c1_ctx is not None else 0,
        consumer_dtype=c1_ctx.positions.dtype if has_inline_c1 and c1_ctx is not None else None,
    )
    res = launch_fused_decode_group(
        group_spec, desc_gm, len(group_layers), window, head_w4a, head_mla, head_mhc, head_eps, head_moe, body_front if rows == 6 else head_front, x,
        cpu_group=getattr(get_tp_group(), "cpu_group", None), consumer_context=c1_ctx,
    )
    for l in group_layers:
        maybe_save_kv_layer_to_connector(l.self_attn.v41_layer_name, l.self_attn.dsa_attn.swa_cache_layer.kv_cache)
    return res


def try_forward_target_group(strategy: FusedDecodeLayerStrategy, model: Any, start_idx: int, fusion_end: int, hidden_states, pre_mix, mhc_state, aux_hidden_states):
    """Scan maximal target Track F group (L2..L7, L8..L13, L14..L19, L20..L23, ..., L36..L39) and launch."""
    del pre_mix
    if mhc_state is None or start_idx + 1 >= fusion_end:
        return None
    head_layer = model.layers[start_idx]
    if head_layer.layer_idx in _STANDALONE_MOE_LAYERS or head_layer.mlp.tp8_decode_shard is None:
        return None
    runtime = _decode_metadata(head_layer)
    if runtime is None or runtime[1].swa.num_actual_tokens != 6:
        return None
    context, metadata = runtime
    opts = context.additional_kwargs
    upper = opts.get("dsv41_short_replay_upper_bound")
    upper_int = upper if type(upper) is int else None
    short_graph = context.cudagraph_runtime_mode == CUDAGraphMode.FULL and opts.get("dsv41_short_graph") is True
    head_attn, head_impl = head_layer.self_attn, head_layer.self_attn.v41_impl
    head_ratio = head_impl.role.compress_ratio if head_impl.role.has_long_context else 0
    if select_layer_front(head_impl.role, upper_int, short_graph=short_graph) != "mla_only" or head_ratio <= 0 or head_attn.shared_state is None:
        return None

    head_cos, head_sin = metadata.rope(head_attn.rotary_emb.layername, 6)
    idx_bt = getattr(getattr(metadata.indexer, "cache", None), "block_table", None)
    allow_inline_c1 = head_impl.role.is_kv_source and head_ratio == 1 and not short_graph and idx_bt is not None and idx_bt.ndim == 2 and idx_bt.shape[1] <= 8208
    group_layers, stage1_kinds, tail_boundary_moe, first_aux_off = [head_layer], [2], False, None
    for j in range(start_idx + 1, fusion_end):
        cand = model.layers[j]
        nxt = model.layers[j + 1] if j + 1 < fusion_end else None
        is_tail = cand.layer_idx in _STANDALONE_MOE_LAYERS
        if cand.engram is not None or cand.mlp.tp8_decode_shard is None or (not is_tail and (nxt is None or nxt.engram is not None)):
            break
        c_attn, c_impl = cand.self_attn, cand.self_attn.v41_impl
        c_cos, c_sin = metadata.rope(c_attn.rotary_emb.layername, 6)
        if (c_impl.role.compress_ratio if c_impl.role.has_long_context else 0) != head_ratio or c_attn.shared_state is not head_attn.shared_state or c_impl.long_kv_source_prefix != head_impl.long_kv_source_prefix or c_cos.data_ptr() != head_cos.data_ptr() or c_sin.data_ptr() != head_sin.data_ptr():
            break
        front_kind = select_layer_front(c_impl.role, upper_int, short_graph=short_graph)
        if front_kind == "r21_mla" or (
            front_kind == "consumer_short"
            and short_graph
            and head_impl.role.is_kv_source
            and head_impl.role.is_candidate_source
            and head_ratio == 1
        ):
            s1_kind = 0
        elif allow_inline_c1 and _is_inline_c1_consumer(cand, metadata, upper_int, short_graph=short_graph):
            s1_kind = 1
        else:
            break
        off = j - start_idx
        if cand.layer_idx in model.aux_hidden_state_layers and first_aux_off is None:
            first_aux_off = off
        if first_aux_off is not None and (off - first_aux_off) > (2 if is_tail else 1):
            break
        group_layers.append(cand)
        stage1_kinds.append(s1_kind)
        if is_tail:
            tail_boundary_moe = True
            break
        if first_aux_off is not None and (off - first_aux_off) == 1 and not (j + 1 < fusion_end and model.layers[j + 1].layer_idx in _STANDALONE_MOE_LAYERS):
            break

    n_layers = len(group_layers)
    if n_layers < 2:
        return None
    has_inline_c1 = any(k == 1 for k in stage1_kinds)
    next_for = [None if (tail_boundary_moe and p == n_layers - 1) else model.layers[l.layer_idx + 1] for p, l in enumerate(group_layers)]
    desc_key = (start_idx, n_layers, tail_boundary_moe, has_inline_c1)

    if mhc_state.attention_inputs is None:
        if not torch.npu.is_current_stream_capturing() and desc_key not in getattr(model, "_tp8_group_descs", ()):
            dev = hidden_states.device
            built = _bind_group_entries(
                group_layers, next_for, rows=6, x=torch.empty((6, 5120), dtype=torch.bfloat16, device=dev),
                residual=torch.empty((6, 4, 5120), dtype=torch.bfloat16, device=dev), pre=torch.empty((6, 4), dtype=torch.float32, device=dev),
                post=torch.empty((6, 4), dtype=torch.float32, device=dev), comb=torch.empty((6, 4, 4), dtype=torch.float32, device=dev),
                context=context, cos=head_cos, sin=head_sin, image_mask=mhc_state.image_token_mask,
            )
            if built is not None:
                c1_weights, base_id_tup = None, built[1]
                id_tup = base_id_tup
                if has_inline_c1:
                    c1_bound = _bind_inline_c1_consumers(group_layers, stage1_kinds, metadata)
                    if c1_bound is None:
                        return None
                    c1_weights, weight_ids, _, _ = c1_bound
                    id_tup = id_tup + (tuple(stage1_kinds), weight_ids)
                _get_or_build_group_desc(model, "_tp8_group_descs", desc_key, built[0], id_tup, dev, stage1_kinds=stage1_kinds if has_inline_c1 else None, consumer_weights=c1_weights)
                if has_inline_c1:
                    _get_or_build_group_desc(model, "_tp8_group_descs", (start_idx, n_layers, tail_boundary_moe, False), built[0], base_id_tup, dev)
        return None

    res = _launch_track_f_group(strategy, model, group_layers, next_for, hidden_states, mhc_state, context, metadata, rows=6, desc_attr="_tp8_group_descs", desc_key=desc_key, tail_boundary_moe=tail_boundary_moe, short_graph=short_graph, stage1_kinds=stage1_kinds if has_inline_c1 else None)
    if res is None:
        return None

    if tail_boundary_moe:
        tail_y, expert_output, res_ping, res_pong, out_res = res
        last_obj = group_layers[-1]
        even_base = (n_layers - 4) % 2 == 0
        tail_bufs = ((n_layers - 3, res_ping if even_base else res_pong), (n_layers - 2, res_pong if even_base else res_ping), (n_layers - 1, out_res))
        aux_res = [r for off, r in tail_bufs if 0 < off < n_layers and group_layers[off].layer_idx in model.aux_hidden_state_layers]
        next_after = model.layers[last_obj.layer_idx + 1] if last_obj.layer_idx + 1 < fusion_end else None
        if next_after is None:
            all_aux = (list(mhc_state.tail_aux.residuals) if mhc_state.tail_aux is not None else []) + aux_res
            out_h, out_pre = finish_tail_handoff(last_obj, expert_output, tail_y.residual, tail_y.post, tail_y.comb, tail_y.pre, mhc_state, draft=False, aux_res=all_aux, aux_out=aux_hidden_states)
            return n_layers, out_h, out_pre
        for inter_res in aux_res:
            (mhc_state.tail_aux.residuals.append(inter_res) if mhc_state.tail_aux is not None else aux_hidden_states.append(inter_res.mean(dim=1)))
        if next_after.engram is not None:
            mhc_state.engram_post = DeferredEngramPost(output=expert_output, post=tail_y.post, comb=tail_y.comb)
            return n_layers, tail_y.residual, tail_y.pre
        return n_layers, last_obj.hc_post(expert_output, tail_y.residual, tail_y.post, tail_y.comb), tail_y.pre

    from ..model import MHCMixes

    next_out, last_y_pre, res_ping, res_pong = res
    for off, inter_res in ((1, res_ping), (2, res_pong)):
        if off < n_layers and group_layers[off].layer_idx in model.aux_hidden_state_layers:
            (mhc_state.tail_aux.residuals.append(inter_res) if mhc_state.tail_aux is not None else aux_hidden_states.append(inter_res.mean(dim=1)))
    mhc_state.attention_inputs = (next_out.hidden, MHCMixes(pre=next_out.pre, post=next_out.post, comb=next_out.comb))
    mhc_state.attention_qkv = (next_out.fp8, next_out.fp8_scale.view(torch.int16).view(80, 6).T)
    return n_layers, next_out.residual, last_y_pre


def try_forward_draft_group(strategy: FusedDecodeLayerStrategy, model: Any, layers: tuple[Any, ...], hidden_states, pre_mix, mhc_state):
    """Execute all 3 DSpark draft layers (L0..L2, T=5 SWA) in a single Track F superkernel."""
    del pre_mix
    if len(layers) < 2 or mhc_state is None or mhc_state.attention_inputs is None or mhc_state.attention_qkv is None or any(l.mlp.tp8_decode_shard is None for l in layers):
        return None
    runtime = _decode_metadata(layers[0])
    if runtime is None or runtime[1].swa.num_actual_tokens != 5:
        return None
    n_layers = len(layers)
    next_for = [None if p == n_layers - 1 else layers[p + 1] for p in range(n_layers)]
    res = _launch_track_f_group(strategy, model, list(layers), next_for, hidden_states, mhc_state, runtime[0], runtime[1], rows=5, desc_attr="_tp8_draft_group_descs", desc_key=n_layers, tail_boundary_moe=True)
    if res is None:
        return None
    tail_y, expert_output, _, _, _ = res
    return finish_tail_handoff(layers[-1], expert_output, tail_y.residual, tail_y.post, tail_y.comb, tail_y.pre, mhc_state, draft=True)
