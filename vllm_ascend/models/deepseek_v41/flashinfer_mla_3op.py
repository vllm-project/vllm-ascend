# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""FlashInfer MLA for DeepSeek V4.1 prefill, decode and DSpark with paged KV."""

import torch
import torch_npu
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.triton_utils import tl, triton

from vllm_ascend.device.device_config import get_npu_cube_core_num, is_28_cube_core_device
from vllm_ascend.models.deepseek_v41.input_projections import (
    MX_GROUP_SIZE,
    Q_A_WIDTH,
    QKV_INPUT_WIDTH,
    SWA_KV_WIDTH,
    e8m0_bytes,
)
from vllm_ascend.third_party.flashinfer import load_flashinfer_mla_3op


@triton.jit
def _zero_tail_rows_kernel(
    out_ptr,
    cu_q_ptr,
    num_reqs,
    total_rows,
    row_elems,
    BLOCK_ELEMS: tl.constexpr,
):
    last = tl.load(cu_q_ptr + num_reqs)
    if last >= total_rows:
        return
    pid = tl.program_id(0)
    n_progs = tl.num_programs(0)
    tail_rows = total_rows - last
    blocks_per_row = tl.cdiv(row_elems, BLOCK_ELEMS)
    total_blocks = tail_rows * blocks_per_row
    offs = tl.arange(0, BLOCK_ELEMS)
    zeros = tl.zeros((BLOCK_ELEMS,), dtype=tl.bfloat16)
    for b in range(pid, total_blocks, n_progs):
        r = last + b // blocks_per_row
        c0 = (b % blocks_per_row) * BLOCK_ELEMS
        cols = c0 + offs
        mask = cols < row_elems
        tl.store(out_ptr + r * row_elems + cols, zeros, mask=mask)


def _zero_tail_rows(out: torch.Tensor, cu_seqlens_q: torch.Tensor, num_reqs: int) -> None:
    total_rows = out.shape[0]
    row_elems = out.numel() // total_rows
    _zero_tail_rows_kernel[(28,)](out, cu_seqlens_q, num_reqs, total_rows, row_elems, BLOCK_ELEMS=4096)


def should_use_flashinfer_mla_3op(cube_core_num: int | None = None) -> bool:
    if cube_core_num is None:
        cube_core_num = get_npu_cube_core_num()
    if cube_core_num is None or cube_core_num <= 0:
        raise RuntimeError("Cannot select DeepSeek V4.1 MLA operators without the NPU Cube core count")
    if not is_28_cube_core_device(cube_core_num):
        return False
    load_flashinfer_mla_3op()
    return True


def _get_step_cache():
    if is_forward_context_available():
        return get_forward_context().additional_kwargs.setdefault("_fi3op_step_cache", {})
    return {}


def _cached_step_value(step_cache, key, builder):
    if key not in step_cache:
        step_cache[key] = builder()
    return step_cache[key]


def _key(tag, src, count):
    stream = torch_npu.npu.current_stream(src.device).stream_id if src.device.type == "npu" else None
    return tag, src.device, stream, src.data_ptr(), count


def _contiguous(tensor):
    if tensor.is_contiguous() and tensor.storage_offset() == 0:
        return tensor
    return tensor.clone(memory_format=torch.contiguous_format)


def _get_int32_prefix(tag, src, count, step_cache):
    def build():
        view = src[:count]
        if view.dtype == torch.int32 and view.is_contiguous():
            return view
        return view.int().contiguous()

    return _cached_step_value(step_cache, _key(tag, src, count), build)


def _get_query_lens(cu, num_reqs, step_cache):
    return _cached_step_value(
        step_cache, _key("q", cu, num_reqs), lambda: (cu[1 : num_reqs + 1] - cu[:num_reqs]).clamp_min_(0)
    )


def _get_cu_seqlens(src, num_reqs, step_cache, *, min_lens=None):
    def build():
        lengths = src[:num_reqs].int().contiguous()
        if min_lens is not None:
            lengths = torch.maximum(lengths, min_lens)
        cu = lengths.new_zeros(num_reqs + 1)
        torch.cumsum(lengths, 0, dtype=torch.int32, out=cu[1:])
        return cu, lengths

    key = _key("kv", src, num_reqs), None if min_lens is None else min_lens.data_ptr()
    return _cached_step_value(step_cache, key, build)


def _get_slots_native(slots, tokens, step_cache):
    def build():
        index = slots[:tokens]
        return _contiguous(index if index.dtype in (torch.int32, torch.int64) else index.int())

    return _cached_step_value(step_cache, _key("slots", slots, tokens), build)


def _get_rope_f32(tensor, tokens, step_cache):
    return _cached_step_value(
        step_cache, _key("rope", tensor, tokens), lambda: _contiguous(tensor[:tokens].float()).view(tokens, -1)
    )


def _materialize_normal(tensor):
    # Weight views passed to the operators must be regular zero-offset tensors.
    with torch.inference_mode(False):
        if tensor.is_inference():
            return tensor.detach().clone(memory_format=torch.contiguous_format)
        return _contiguous(tensor.detach())


def _extract_weight_and_scale(linear, out_dim, in_dim):
    weight = linear.weight
    if weight.shape == (in_dim, out_dim):
        weight = weight.T
    if weight.shape != (out_dim, in_dim):
        raise ValueError(f"Unexpected weight shape {weight.shape}, expected ({out_dim}, {in_dim})")
    groups = in_dim // MX_GROUP_SIZE
    scale = e8m0_bytes(_materialize_normal(linear.weight_scale))
    if scale.shape == (groups // 2, out_dim, 2):
        scale = scale.transpose(0, 1)
    elif scale.ndim == 2 and out_dim % scale.size(0) == groups % scale.size(1) == 0:
        for axis, size in enumerate((out_dim, groups)):
            if scale.size(axis) != size:
                scale = scale.repeat_interleave(size // scale.size(axis), dim=axis)
        scale = scale.view(out_dim, groups // 2, 2)
    if scale.shape != (out_dim, groups // 2, 2):
        raise ValueError(f"Unexpected scale shape {scale.shape} for ({out_dim}, {in_dim})")
    return _materialize_normal(weight).view(torch.float8_e4m3fn), _materialize_normal(scale).view(torch.float8_e8m0fnu)


def prepare_qkv_weights(attn):
    with torch.inference_mode(False):
        qb_width = attn.wq_b.weight.numel() // Q_A_WIDTH
        attn._fi3op_wqa, attn._fi3op_sa = _extract_weight_and_scale(attn.wq_a, Q_A_WIDTH, QKV_INPUT_WIDTH)
        attn._fi3op_wkv, attn._fi3op_skv = _extract_weight_and_scale(attn.wkv, SWA_KV_WIDTH, QKV_INPUT_WIDTH)
        attn._fi3op_wqb, attn._fi3op_sb = _extract_weight_and_scale(attn.wq_b, qb_width, Q_A_WIDTH)
        attn._fi3op_gamma_qr = _materialize_normal(attn.q_norm.weight.detach().to(torch.bfloat16))
        attn._fi3op_gamma_kv = _materialize_normal(attn.kv_norm.weight.detach().to(torch.bfloat16))
        attn._fi3op_norm_eps = float(getattr(attn.q_norm, "variance_epsilon", 1e-6))
        attn._fi3op_sinks = _materialize_normal(attn.attn_sink.detach().float())


def prepare_wo_scale(layer, row_major_scale_u8: torch.Tensor, cols: int) -> None:
    """Store row-major E8M0 scale alongside packed Wo scales for ``mla_epilogue_950``."""
    with torch.inference_mode(False):
        scale = row_major_scale_u8.reshape(-1, cols // MX_GROUP_SIZE)
        layer._fi3op_wo_scale = _materialize_normal(scale).view(torch.float8_e8m0fnu)


def project_qkv(impl, attn, hidden_states, cos, sin, swa_metadata, *, packed_input=None):
    """Project query rows and write SWA KV for the same token positions."""
    tokens = hidden_states.shape[0]
    if tokens <= 0 or getattr(swa_metadata, "is_runtime_idle_dp", False):
        return None
    is_idx = impl.role.is_index_source
    if is_idx and getattr(attn.indexer, "shared_q_projection", None) is None:
        raise RuntimeError("FlashInfer MLA requires an indexer that shares MXFP8 QR on index source layers.")
    prolog, _, _ = load_flashinfer_mla_3op()
    step_cache = _get_step_cache()
    if packed_input is not None and packed_input[0].shape[0]:
        x_fp8, scale = (_contiguous(t[:tokens]) for t in packed_input)
    else:
        x_fp8, scale = torch_npu.npu_dynamic_mx_quant(
            _contiguous(hidden_states),
            dst_type=torch.float8_e4m3fn,
            scale_alg=attn.dsa_attn.dsa_attn.impl.cv_wq_a._mxfp8_quant_method.dynamic_mx_quant_scale_alg,
        )
    groups = hidden_states.shape[-1] // MX_GROUP_SIZE
    descale_x = _contiguous(scale).view(torch.float8_e8m0fnu).view(tokens, groups // 2, 2)
    slots = swa_metadata.flashmla_write_slots
    if getattr(attn, "is_native_flashmla_draft", False):
        if swa_metadata.causal or slots is None:
            raise RuntimeError("FlashInfer DSpark requires noncausal SWA and flashmla_write_slots")
    elif slots is None:
        slots = swa_metadata.flat_slot_mapping
    index = _get_slots_native(slots, tokens, step_cache)
    cache = attn.dsa_attn.swa_cache_layer.kv_cache.view(torch.float8_e4m3fn)
    rope = (_get_rope_f32(t, tokens, step_cache).view(tokens, 1, 1, -1) for t in (sin, cos))
    weights = attn._fi3op_wqa, attn._fi3op_wqb, attn._fi3op_wkv
    scales = attn._fi3op_sa, attn._fi3op_sb, attn._fi3op_skv
    norms = attn._fi3op_gamma_qr, attn._fi3op_gamma_kv
    q, qr, descale_qr = prolog(
        x_fp8,
        descale_x,
        *weights,
        *scales,
        *norms,
        *rope,
        index,
        cache,
        norm_eps=getattr(attn, "_fi3op_norm_eps", 1e-6),
    )
    if not is_idx:
        return q, None
    if qr.dtype != torch.float8_e4m3fn:
        raise RuntimeError("FlashInfer mla_prolog_950 must return FP8 QR for the indexer.")
    return q, (qr, descale_qr.view(torch.uint8).unflatten(-1, (-1, 2)))


def sparse_attention(impl, attn, q, metadata, swa_cache, long_cache, selected, lengths, *, o_rope_sin=None, o_rope_cos=None):
    """Use device offsets and both original paged caches, including for replay."""
    _, sparse_mla, _ = load_flashinfer_mla_3op()
    step_cache = _get_step_cache()
    swa = metadata.swa
    tokens = q.shape[0]
    num_reqs = swa.num_reqs
    # Clamp each request using its own device offsets, including during graph replay.
    cu_seqlens_q = _get_int32_prefix("cu_q", swa.query_start_loc, num_reqs + 1, step_cache)
    swa_table = _get_int32_prefix("swa_bt", swa.block_table, num_reqs, step_cache)
    q_lens = _get_query_lens(cu_seqlens_q, num_reqs, step_cache)
    ori_cu, ori_lens = _get_cu_seqlens(swa.seq_lens, num_reqs, step_cache, min_lens=q_lens)
    cmp_table = cmp_cu = cmp_lens = indices = topk = None
    if long_cache is not None:
        meta = metadata.attention
        cmp_table = _get_int32_prefix("cmp_bt", meta.block_table, num_reqs, step_cache)
        cmp_cu, cmp_lens = _get_cu_seqlens(meta.cache_seq_lens, num_reqs, step_cache)
        idx_src = selected[:tokens].reshape(tokens, -1)
        if idx_src.dtype == torch.int32 and idx_src.is_contiguous():
            indices = idx_src
        else:
            idx_key = (_key("idx", selected, tokens), impl.role.index_source_layer)
            indices = _cached_step_value(step_cache, idx_key, lambda: idx_src.int().contiguous())
        if lengths is not None:
            topk_src = lengths[:tokens].reshape(tokens)
            if topk_src.dtype == torch.int32 and topk_src.is_contiguous():
                topk = topk_src
            else:
                topk_key = (_key("topk", lengths, tokens), impl.role.index_source_layer)
                topk = _cached_step_value(step_cache, topk_key, lambda: topk_src.int().contiguous())

    # Every DSpark row sees the same context and the entire draft block.
    # Causal replay instead caps each row at its own right-aligned visible length.
    draft = getattr(attn, "is_native_flashmla_draft", False)
    visible = None if draft else getattr(swa, "ori_topk_length", None)
    if visible is not None:
        vis_src = visible[:tokens].reshape(tokens, 1)
        if vis_src.dtype == torch.int32 and vis_src.is_contiguous():
            visible = vis_src
        else:
            visible = _cached_step_value(step_cache, _key("vis", visible, tokens), lambda: vis_src.int().contiguous())
    if o_rope_sin is not None and o_rope_cos is not None:
        from flashinfer.catlass_dsl.models.deepseek_v4_1.mixed_quant_sparse_flash_mla import kernels as mqk
        q_c = q.contiguous()
        out_scale = torch.empty((tokens, q_c.shape[1], q_c.shape[2] // 32), dtype=torch.uint8, device=q_c.device)
        sin_f32 = _get_rope_f32(o_rope_sin, tokens, step_cache)
        cos_f32 = _get_rope_f32(o_rope_cos, tokens, step_cache)
        with torch.npu.device(q_c.device):
            prepared = mqk.prepare_run_records(
                q_c,
                ori_kv=swa_cache.view(torch.uint8),
                cmp_kv=None if long_cache is None else long_cache.view(torch.uint8),
                cmp_sparse_indices=indices,
                ori_block_table=swa_table,
                cmp_block_table=cmp_table,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_ori_kv=ori_cu,
                cu_seqlens_cmp_kv=cmp_cu,
                seqused_q=None,
                seqused_ori_kv=ori_lens,
                seqused_cmp_kv=cmp_lens,
                cmp_topk_length=topk,
                sinks=attn._fi3op_sinks,
                cmp_ratio=impl.role.compress_ratio if long_cache is not None else 1,
                ori_mask_mode=5 if draft else 4,
                cmp_mask_mode=0,
                ori_win_left=attn.window_size if draft else attn.window_size - 1,
                ori_win_right=0,
                ori_topk_length=visible,
                layout_q="TND",
                layout_kv="PA_BBND",
                softmax_scale=attn.softmax_scale,
                return_softmax_lse=False,
                o_rope_sin=sin_f32,
                o_rope_cos=cos_f32,
                out_scale=out_scale,
            )
        attn_out = prepared.output
        if attn_out.dtype == torch.float8_e4m3fn:
            if draft or not swa.num_prefills:
                _zero_tail_rows(attn_out.view(torch.uint8), cu_seqlens_q, num_reqs)
                _zero_tail_rows(out_scale, cu_seqlens_q, num_reqs)
            return attn_out, out_scale
        if draft or not swa.num_prefills:
            _zero_tail_rows(attn_out, cu_seqlens_q, num_reqs)
        return attn_out, None
    attn_out, _ = sparse_mla(
        q.contiguous(),
        swa_cache.view(torch.uint8),
        None if long_cache is None else long_cache.view(torch.uint8),
        indices,
        swa_table,
        cmp_table,
        cu_seqlens_q,
        ori_cu,
        cmp_cu,
        None,
        ori_lens,
        cmp_lens,
        topk,
        attn._fi3op_sinks,
        cmp_ratio=impl.role.compress_ratio if long_cache is not None else 1,
        ori_mask_mode=5 if draft else 4,
        cmp_mask_mode=0,
        ori_win_left=attn.window_size if draft else attn.window_size - 1,
        ori_win_right=0,
        ori_topk_length=visible,
        layout_q="TND",
        layout_kv="PA_BBND",
        softmax_scale=attn.softmax_scale,
        backend="catlass_dsl",
        return_softmax_lse=False,
    )
    if draft or not swa.num_prefills:
        _zero_tail_rows(attn_out, cu_seqlens_q, num_reqs)
    return attn_out


def project_wo(projector, attn_out, cos, sin, out):
    _, _, epilogue = load_flashinfer_mla_3op()
    step_cache = _get_step_cache()
    tokens = attn_out.shape[0]
    epilogue(
        attn_out.contiguous(),
        projector.wo_a.weight,
        projector.wo_b.weight,
        projector.wo_a._fi3op_wo_scale,
        projector.wo_b._fi3op_wo_scale,
        _get_rope_f32(sin, tokens, step_cache),
        _get_rope_f32(cos, tokens, step_cache),
        out=out,
        backend="catlass_dsl",
    )
