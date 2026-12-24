# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""TP8 specialized attention weight packing, source/consumer publish, and metadata builders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from vllm.config.compilation import CUDAGraphMode


@dataclass(frozen=True)
class QKVLaunchPlan:
    args: tuple[Any, ...]
    scale_stride: int


def decode_rows(swa: Any) -> int:
    """Return active row count (6 target / 5 draft) for an unsharded single-request decode."""
    if (
        swa.num_reqs != 1
        or swa.num_actual_reqs != 1
        or swa.num_prefills != 0
        or (swa.causal is True and swa.num_decodes != 1)
        or swa.global_metadata is not None
        or swa.dcp_read_layout is not None
        or swa.replay_block_table is not None
        or swa.is_runtime_idle_dp
        or swa.num_actual_tokens != swa.num_input_tokens
    ):
        return 0
    rows = swa.num_actual_tokens
    return rows if (rows == 6 and swa.causal is True) or (rows == 5 and swa.causal is False) else 0


def short_graph_eligible(swa: Any, cpu_upper_bound: int, *, full_graph: bool) -> bool:
    return full_graph and decode_rows(swa) == 6 and 6 <= cpu_upper_bound <= 512


def short_graph_bound(batch: Any, metadata: dict[str, Any], mode: CUDAGraphMode) -> int | None:
    if (
        mode != CUDAGraphMode.FULL
        or batch.is_dummy
        or batch.has_prefill
        or (batch.num_reqs, batch.num_reqs_after_padding, batch.num_tokens, batch.num_tokens_after_padding) != (1, 1, 6, 6)
        or batch.is_prefilling_np[0]
        or batch.num_draft_tokens_per_req is None
        or batch.num_draft_tokens_per_req[0] != 5
        or batch.query_start_loc_np[0] != 0
        or batch.query_start_loc_np[1] != 6
    ):
        return None
    upper = batch.seq_lens_cpu_upper_bound
    if not isinstance(upper, torch.Tensor) or upper.device.type != "cpu" or upper.shape != (1,) or upper.dtype not in (torch.int32, torch.int64):
        return None
    bound = int(upper[0])
    swa = next((m for m in metadata.values() if getattr(m, "cache_kind", None) == "swa"), None)
    return bound if swa is not None and short_graph_eligible(swa, bound, full_graph=True) else None


def collect_rope_pairs(rows: int, *, device: torch.device | None = None):
    """Collect cached RoPE (tables, outputs) views and optional proxy from ``rope_dsv4._ROPE_STATE``."""
    from vllm_ascend.ops import rope_dsv4

    state = rope_dsv4._ROPE_STATE
    tables: list[torch.Tensor] = []
    outputs: list[torch.Tensor] = []
    by_config: dict[Any, Any] = {}
    for key, groups in state.registry_summary.items():
        if "default" not in groups or key not in state.full_rope_cache:
            continue
        pair = state.runtime_buffer.get(key, {}).get("default")
        if pair is None:
            return None
        sources = state.full_rope_cache[key]
        views = tuple(t[:rows] for t in pair)
        if device is not None:
            if any(t.dtype != torch.float32 or t.device != device or not t.is_contiguous() for t in (*sources, *views)):
                return None
            if any(t.ndim != 4 or t.shape[1:] != (1, 1, 64) for t in sources) or any(t.shape != (rows, 1, 1, 64) for t in views):
                return None
            tables.extend(t.view(-1, 64) for t in sources)
            outputs.extend(t.view(rows, 64) for t in views)
        else:
            tables.extend(sources)
            outputs.extend(views)
        by_config[key] = {"default": views}
    if device is not None and (len(tables) != 4 or not all(t.shape == tables[0].shape for t in tables)):
        return None
    proxy = (rope_dsv4.RopeDataProxy(by_config, is_cos=True), rope_dsv4.RopeDataProxy(by_config, is_cos=False))
    return proxy, tables, outputs


def prepare_decode_qkv_weights(attn: Any) -> tuple[torch.Tensor, ...] | None:
    from dsv41_kernels.attention import prepare_decode_qkv_weights_cached

    impl = attn.dsa_attn.dsa_attn.impl
    modules = (impl.cv_wq_a, impl.cv_wkv, impl.cv_wq_b)
    if any(w._has_communication or w._mxfp8_quant_method is None or w._mxfp8_quant_method.group_size != 32 for w in modules):
        return None
    return prepare_decode_qkv_weights_cached([(w.linear.weight, w.linear.weight_scale) for w in modules], cache_owner=attn)


def _prepare_index_weights(indexer: Any):
    from dsv41_kernels.attention import prepare_decode_index_weights_cached

    if getattr(indexer, "fused_prologue_qw", None) is None or (indexer.n_heads, indexer.width, indexer.rope_width) != (32, 128, 64):
        return None
    return prepare_decode_index_weights_cached(indexer.wq_b.weight, indexer.wq_b.weight_scale, indexer.weights_proj.weight, cache_owner=indexer)


def _bind_source_projection(compressor: Any, hidden: torch.Tensor, state: Any):
    if state is not None:
        from dsv41_kernels.attention import bind_c2_decode_tensors

        weights = compressor.wgate.weight, compressor.wkv.weight
        identity = tuple((id(w), w.device, w.data_ptr(), None if w.is_inference() else w._version) for w in weights)
        if getattr(compressor, "_decode_c2_weight_identity", None) != identity:
            if torch.npu.is_current_stream_capturing():
                return None
            compressor.refresh_c2_projection_weight()
            compressor._decode_c2_weight_identity = identity
        bound = bind_c2_decode_tensors(
            hidden, state.max_query_len, state.c2_ring_metadata, compressor.state_cache.kv_cache.squeeze(-2),
            compressor.norm.weight, compressor.c2_projection_weight, float(compressor.norm.variance_epsilon),
        )
        if bound is None:
            return None
        weight, gamma, meta, ring, eps = bound
        return weight, hidden.new_empty((6, 1024), dtype=torch.float32), gamma, (meta, ring), ring.shape[0] // 32, eps
    from dsv41_kernels.attention import validate_c1_source_projection

    return validate_c1_source_projection(hidden, compressor.wkv.weight, compressor.norm.weight, float(compressor.norm.variance_epsilon))


def try_prepare_qkv(attn: Any, hidden: torch.Tensor, swa: Any, cos: torch.Tensor, sin: torch.Tensor, packed_input=None) -> QKVLaunchPlan | None:
    from dsv41_kernels.attention import prepare_decode_qkv_buffers

    rows = hidden.shape[0]
    if rows not in (5, 6) or getattr(attn, "packed_cache_ops", None) is None or (attn.n_local_heads, attn.nope_head_dim, attn.head_dim) != (8, 448, 512):
        return None
    weights = prepare_decode_qkv_weights(attn)
    if weights is None:
        return None
    cast_fn = None
    if packed_input is None and rows == 6:
        from tile_kernels.quant import per_token_cast  # type: ignore[import-not-found]

        cast_fn = per_token_cast
    prepared = prepare_decode_qkv_buffers(
        hidden, attn.dsa_attn.swa_cache_layer.kv_cache, swa.flat_slot_mapping, cos, sin,
        attn.q_norm.weight, float(attn.q_norm.variance_epsilon), attn.kv_norm.weight, float(attn.kv_norm.variance_epsilon),
        weights, packed_input=packed_input, per_token_cast_fn=cast_fn,
    )
    return None if prepared is None else QKVLaunchPlan(args=prepared[0], scale_stride=prepared[1])


def try_project_consumer(impl: Any, attn: Any, hidden: torch.Tensor, metadata: Any, plan: QKVLaunchPlan) -> torch.Tensor | None:
    from dsv41_kernels.attention import run_qkv_source_consumer_checked

    from vllm_ascend.worker.device_metadata import DeviceMetadataStage, wait_for_device_metadata

    role = impl.role
    if not role.uses_candidate_filter or role.is_kv_source or role.compress_ratio != 1 or impl.use_deepselect_indexer or metadata.indexer is None:
        return None
    shared = attn.shared_state
    tensors = shared.candidates, shared.candidate_lengths, shared.topk_indices, shared.topk_lengths
    cache, read = impl._read_index_cache(attn, metadata.indexer.cache)
    weights = _prepare_index_weights(attn.indexer) if read.qli_metadata is not None and all(t is not None for t in tensors) else None
    if weights is None:
        return None
    if read.block_table.shape[1] > 8208:
        from dsv41_kernels.attention.long_consumer import project_indexed
        from vllm_ascend.attention.dsa_v41 import DeepseekV41PreparedIndexer

        query, iq, scales, head = project_indexed(plan.args, plan.scale_stride, hidden, weights)
        impl._select_sparse_indices(attn, metadata.positions[:6], metadata, prepared_indexer=DeepseekV41PreparedIndexer(query=iq, weights=head, quantized_query=iq, query_scale=scales))
        return query
    return run_qkv_source_consumer_checked(
        plan.args, plan.scale_stride, hidden, weights, cache, read.block_table, metadata.positions[:6],
        read.query_start_loc, read.cache_seq_lens, *(t[:6] for t in tensors),
        wait_fn=lambda: wait_for_device_metadata(DeviceMetadataStage.INDEXER, id(read.qli_metadata)),
    )


def publish_source_layer(layer: Any, hidden: torch.Tensor, metadata: Any, plan: QKVLaunchPlan, cos, sin, *, short_graph: bool) -> bool:
    """Publish source C1/C2 KV cache and sparse indices (short-graph, C2 reindex, or L20 QLI)."""
    from dsv41_kernels.attention import run_short_candidate_source_checked, run_source_cache_publish_checked, try_publish_full_index
    from vllm.forward_context import get_forward_context, is_forward_context_available

    from vllm_ascend.attention.dsa_v41 import DeepseekV41PreparedIndexer
    from vllm_ascend.attention.utils import wait_for_kv_layer_from_connector
    from vllm_ascend.models.deepseek_v41.mixed_quant_attention import _common
    from vllm_ascend.ops import packaged_attention as ops
    from vllm_ascend.worker.device_metadata import DeviceMetadataStage, wait_for_device_metadata

    attn = layer.self_attn
    impl, role, indexer = attn.v41_impl, attn.v41_impl.role, attn.indexer
    wait_for_kv_layer_from_connector(attn.v41_layer_name)
    ratio = role.compress_ratio
    if not role.is_kv_source or ratio not in (1, 2) or metadata.indexer is None or metadata.compressor is None or not indexer.owns_k:
        return False
    state = metadata.compressor.state if ratio == 2 else None
    if ratio == 2:
        if state is None:
            return False
        cos, sin = state.c2_source_cos, state.c2_source_sin
    index_weights = _prepare_index_weights(indexer)
    source = _bind_source_projection(attn.compressor, hidden, state) if index_weights is not None else None
    if index_weights is None or source is None:
        return False
    read, shared = metadata.indexer.cache, attn.shared_state
    key, scale = indexer.k_cache.kv_cache
    fold = indexer.k_cache_folded.kv_cache if indexer.k_cache_folded is not None else None

    if short_graph and role.is_candidate_source and ratio == 1 and run_short_candidate_source_checked(
        plan.args, plan.scale_stride, hidden, index_weights, indexer.wk.weight, indexer.k_norm.weight, float(indexer.k_norm.variance_epsilon),
        cos, sin, read.slot_mapping[:6], metadata.compressor.cache.flat_slot_mapping, metadata.positions[:6], read.cache_seq_lens,
        key, scale, fold, attn.long_kv_cache.kv_cache, source, shared.topk_indices, shared.topk_lengths, shared.candidates, shared.candidate_lengths,
    ):
        return True

    reindex_info = None
    cp8 = not short_graph and 256 < read.block_table.shape[1] <= 8208 and (ratio == 2 or role.is_candidate_source) and not impl.use_deepselect_indexer
    if not cp8 and read.block_table.shape[1] <= 256 and ratio == 2 and read.max_cache_seq_len > 0 and read.qli_metadata is not None and shared is not None and shared.candidates is not None:
        reindex_info = (metadata.positions[:6], read.block_table, read.query_start_loc, read.cache_seq_lens, read.cmp_residual, shared.candidates[:6], shared.topk_indices[:6], shared.topk_lengths[:6])
    raw = run_source_cache_publish_checked(
        plan.args, plan.scale_stride, hidden, ratio, index_weights, indexer.wk.weight, indexer.k_norm.weight, float(indexer.k_norm.variance_epsilon),
        cos, sin, read.slot_mapping[:6], metadata.compressor.cache.flat_slot_mapping, key, scale, fold, attn.long_kv_cache.kv_cache, source,
        reindex_info=reindex_info,
        wait_compressor_fn=(lambda: wait_for_device_metadata(DeviceMetadataStage.COMPRESSOR, state.c2_metadata_group_id)) if state is not None and state.c2_metadata_group_id is not None else None,
        wait_reindex_fn=(lambda: wait_for_device_metadata(DeviceMetadataStage.INDEXER, id(read.qli_metadata))) if reindex_info is not None else None,
    )
    if raw is None:
        return False
    _, idx_q, idx_s, idx_w, indexed = raw
    if indexed:
        return True
    if cp8:
        from dsv41_kernels.attention.qli_cp8 import run_qli_cp8_for_layer
        from .moe import get_tp8_window

        ctx = get_tp8_window(hidden)
        if ctx is None:
            raise RuntimeError("QLI-CP8 requires a TP8 window")
        wait_for_device_metadata(DeviceMetadataStage.INDEXER, id(read.qli_metadata))
        run_qli_cp8_for_layer(
            idx_q, idx_s, idx_w, key, scale, read.block_table, metadata.positions[:6],
            read.query_start_loc, read.cache_seq_lens, read.cmp_residual if ratio == 2 else None,
            shared.topk_indices[:6].view(6, 512), shared.topk_lengths[:6], ratio=ratio,
            cand_out=shared.candidates[:6] if ratio == 1 else None, cand_lengths=shared.candidate_lengths[:6] if ratio == 1 else None,
            ubmem_window=ctx.window, rank=ctx.rank,
        )
        return True
    if role.is_candidate_source and ratio == 1 and not impl.use_deepselect_indexer:
        source_cache, read_meta = impl._read_index_cache(attn, metadata.indexer.cache)
        q, qs, w, k, ks, common = _common(idx_q, idx_w, source_cache, read_meta, 1, idx_q, idx_s)
        common["layout_k"] = "PA_BBND"
        indices, _, cand_out, cand_len = ops.quant_lightning_indexer(q, k, w, qs, ks, 512, 5, candidate_topk_blocks=2048, candidate_block_size=8, **common)
        full_graph = is_forward_context_available() and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
        if try_publish_full_index(indices, metadata.positions[:6], cand_out, cand_len, common, shared.topk_indices[:6], shared.topk_lengths[:6], shared.candidates[:6], shared.candidate_lengths[:6], short=short_graph_eligible(read_meta, read_meta.max_seq_len, full_graph=full_graph)):
            return True
    impl._select_sparse_indices(attn, metadata.positions[:6], metadata, prepared_indexer=DeepseekV41PreparedIndexer(query=idx_q, weights=idx_w, quantized_query=idx_q, query_scale=idx_s))
    return True


def maybe_build_draft_swa_inputs(builder: Any, common: Any, req: Any, **kwargs) -> bool:
    """Fused 5-row DSpark SWA metadata + RoPE + plan + Markov RNG/meta preparation."""
    if (
        not builder._uses_a5_packed_cache
        or not getattr(builder, "_draft_full_graph", False)
        or builder._window_size != 128
        or builder._dspark_num_query_per_req != 5
        or decode_rows(req) != 5
        or req.storage_block_size <= 0
        or kwargs.get("replay_start") is not None
        or kwargs.get("rope_views") is not None
        or kwargs.get("ori_sparse_indices") is not None
        or builder.common_v41_batch_metadata.get("rope") is not None
        or req.positions is None
        or req.positions.device.type != "npu"
    ):
        return False
    if builder._dspark_swa_indices is None or builder._dspark_swa_lengths is None:
        if torch.npu.is_current_stream_capturing():
            return False
        builder._dspark_swa_indices = torch.empty((builder._max_tokens, 1, 256), dtype=torch.int32, device=req.positions.device)
        builder._dspark_swa_lengths = torch.empty((builder._max_tokens, 1), dtype=torch.int32, device=req.positions.device)
    from dsv41_kernels.attention import run_draft_swa_inputs_checked

    rope_args = collect_rope_pairs(5, device=req.positions.device)
    if rope_args is None:
        return False
    rope, tables, outputs = rope_args
    indices, lengths = builder._dspark_swa_indices[:5], builder._dspark_swa_lengths[:5]
    coords, flat = builder._packed_slot_replay_views.get((builder._slot_mapping_2d, builder._flat_slot_mapping), 5)
    ok, native_plan = run_draft_swa_inputs_checked(
        req.positions, common.slot_mapping[:5], req.query_start_loc, req.seq_lens, coords, flat, indices, lengths, tables, outputs, req.storage_block_size,
        device_metadata_enabled=builder._device_metadata_enabled, a5_smla_metadata=builder._a5_smla_metadata, native_smla_buffers=builder._native_smla_buffers,
        cache_owner=builder, markov_prep=getattr(builder, "_pending_markov_prep", None), prepared_out=getattr(builder, "_pending_markov_prepared_out", None),
    )
    if not ok:
        return False
    if native_plan is not None:
        req.a5_smla_plans, req.native_smla_plans, req.smla_metadata = {}, {0: native_plan}, native_plan
        builder.common_v41_smla_metadata[f"smla:a5:native:w{builder._window_size}:mask{id(lengths)}:c0"] = native_plan
    suffix = f"c{req.compress_ratio}:b{req.storage_block_size}"
    builder.common_v41_metadata[f"slot:coordinates:{suffix}"] = req.slot_mapping = coords
    builder.common_v41_metadata[f"slot:flat:{suffix}"] = req.flat_slot_mapping = flat
    builder.common_v41_batch_metadata["rope"] = rope
    req.cos, req.sin = rope
    req.ori_sparse_indices, req.ori_topk_length = indices, lengths
    req.ori_mask_mode, req.ori_win_left, req.ori_win_right = 0, 127, 0
    return True


def build_native_smla_plans(builder: Any, common: Any, req: Any, ratios: tuple[int, ...], *, metadata_tokens: int, noncausal: bool, index_topk: int, mask_key: int) -> None:
    if not (builder._native_smla and decode_rows(req)):
        return
    from vllm_ascend.worker.device_metadata import DeviceMetadataStage, get_device_metadata_submission

    req.native_smla_plans, owned_plans = {}, {}
    five_batch = (
        builder.common_v41_batch_metadata
        if builder._device_metadata_in_graph and builder._device_metadata_enabled and not noncausal and metadata_tokens == 6
        and builder.common_v41_smla_metadata is builder.common_v41_batch_metadata and builder._window_size == 128 and index_topk == 512
        else None
    )
    for plan_ratio in ratios:
        native_key = f"smla:a5:native:w{builder._window_size}:mask{mask_key}:c{plan_ratio}"
        if native_key in builder.common_v41_smla_metadata:
            req.native_smla_plans[plan_ratio] = builder.common_v41_smla_metadata[native_key]
            continue
        native_plan = builder._native_smla_buffers.setdefault((plan_ratio, metadata_tokens), torch.empty_like(builder._a5_smla_metadata))
        if five_batch is not None and native_plan.numel() == 1024:
            owned_plans[plan_ratio] = native_plan

        def build_native_plan(plan_ratio=plan_ratio, native_plan=native_plan) -> None:
            from dsv41_kernels.attention import run_native_smla_plan_checked

            run_native_smla_plan_checked(
                native_plan, plan_ratio, metadata_tokens, noncausal, builder._window_size, index_topk, req.num_reqs, req.num_prefills,
                req.positions, req.ori_topk_length, req.seq_lens, common.query_start_loc, req.query_start_loc,
                builder._a5_smla_length_rows[:metadata_tokens], five_batch=five_batch, owned_plans=owned_plans,
                submission=get_device_metadata_submission(), cache_owner=builder,
            )

        req.native_smla_plans[plan_ratio] = builder._publish_task(builder.common_v41_smla_metadata, native_key, native_plan, DeviceMetadataStage.ATTENTION, build_native_plan)
    if req.smla_metadata is None:
        req.smla_metadata = req.native_smla_plans.get(0)


def prepare_qli_decode_table_hook(builder: Any, common: Any, req: Any, index_topk: int, candidate_blocks: int, candidate_block_size: int, residual: torch.Tensor | None):
    if not (builder._native_qli and decode_rows(req) == 6 and builder.vllm_config.model_config.max_model_len <= 32768 and index_topk == 512):
        return None
    from dsv41_kernels.attention import can_use_qli_decode_table, get_or_build_qli_table, try_copy_qli_plan

    from vllm_ascend.worker.device_metadata import get_device_metadata_submission

    if not can_use_qli_decode_table(builder._qli_metadata, req.cache_seq_lens, common.query_start_loc, req.compress_ratio, candidate_blocks, candidate_block_size, residual):
        return None
    batch_meta = builder.common_v41_batch_metadata
    if builder._device_metadata_in_graph and builder._device_metadata_enabled:
        table = get_or_build_qli_table(builder._qli_metadata.device, req.compress_ratio, builder._device_backend.quant_lightning_indexer_metadata, cache_owner=builder)
        if table is not None:
            batch_meta.setdefault("qli:decode_table_inputs", {})[req.compress_ratio] = (builder._qli_metadata, table, common.query_start_loc, req.cache_seq_lens, residual, None)

    def _try_copy() -> bool:
        sub = get_device_metadata_submission()
        if sub is not None and batch_meta.get("qli:decode_table_submission") is sub:
            return True
        return try_copy_qli_plan(builder._qli_metadata, req.compress_ratio, builder._device_backend.quant_lightning_indexer_metadata, common.query_start_loc, req.cache_seq_lens, residual, cache_owner=builder)

    return _try_copy
