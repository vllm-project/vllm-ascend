# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""FlashInfer Ascend 3-op MLA decode path for DeepSeek V4.1 on Ascend 950.

Provides an optional runtime path using FlashInfer Ascend's 28-core-ready
``mla_prolog_950``, ``mixed_quant_sparse_flash_mla``, and ``mla_epilogue_950``
operators on the 528B/288B E8M0 packed KV cache layout shared with
``FLASHMLA_MEGA_ATTN_DSV41``, while preserving the DeepInfer FlashMLA path.
"""

from __future__ import annotations

from functools import cache
from importlib.util import find_spec

import torch
import torch_npu

from vllm_ascend.third_party.deepgemm import get_npu_cube_core_num

MX_GROUP_SIZE = 32
_PROLOG_MODULE = "flashinfer.catlass_dsl.models.deepseek_v4_1.mla_prolog_950.kernels"
_ATTN_KERNELS_MODULE = "flashinfer.catlass_dsl.models.deepseek_v4_1.mixed_quant_sparse_flash_mla.kernels"
_ATTN_RUNNER_MODULE = "flashinfer.catlass_dsl.models.deepseek_v4_1.mixed_quant_sparse_flash_mla.runner"
_EPILOGUE_MODULE = "flashinfer.catlass_dsl.models.deepseek_v4_1.mla_epilogue_950.mla_epilogue_950"

_RUNTIME_PATCHED = False
_STEP_BUF_POOL: dict[tuple, torch.Tensor] = {}


@cache
def is_flashinfer_mla_3op_available() -> bool:
    """Return True when all three FlashInfer DeepSeek V4.1 MLA operators are importable."""
    try:
        if find_spec("flashinfer") is None:
            return False
        return all(
            find_spec(module) is not None
            for module in (_PROLOG_MODULE, _ATTN_KERNELS_MODULE, _ATTN_RUNNER_MODULE, _EPILOGUE_MODULE)
        )
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def should_use_flashinfer_mla_3op(
    cube_core_num: int | None = None,
    *,
    flashmla_available: bool | None = None,
    deepgemm_fused_wo_supported: bool | None = None,
) -> bool:
    """Select the FlashInfer 3-op path on 28-core NPUs or when DeepInfer kernels are unavailable."""
    if not is_flashinfer_mla_3op_available():
        return False
    if cube_core_num is None:
        cube_core_num = get_npu_cube_core_num()
    return cube_core_num == 28 or flashmla_available is False or deepgemm_fused_wo_supported is False


def _get_step_cache() -> dict | None:
    try:
        from vllm.forward_context import get_forward_context, is_forward_context_available

        if is_forward_context_available():
            ctx = get_forward_context()
            cache_dict = getattr(ctx, "_fi3op_step_cache", None)
            if cache_dict is None:
                cache_dict = {}
                ctx._fi3op_step_cache = cache_dict
            return cache_dict
    except Exception:
        return None
    return None


def _patch_runtime_stream_id() -> None:
    global _RUNTIME_PATCHED
    if _RUNTIME_PATCHED:
        return
    from flashinfer.catlass_dsl.models.deepseek_v4_1.mixed_quant_sparse_flash_mla import (
        kernels as mla_kernels,
    )

    if not getattr(mla_kernels, "_vllm_ascend_stream_id_patched", False):

        def _safe_stream_id(device):
            if device.type == "npu":
                return torch_npu.npu.current_stream(device).stream_id
            return None

        mla_kernels._stream_id = _safe_stream_id
        mla_kernels._vllm_ascend_stream_id_patched = True

    _RUNTIME_PATCHED = True


def _materialize_normal(tensor: torch.Tensor) -> torch.Tensor:
    with torch.inference_mode(False):
        if tensor.is_inference() or not tensor.is_contiguous() or tensor.storage_offset() != 0:
            return tensor.detach().clone().contiguous()
        return tensor.detach()


def _as_i32_contig(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dtype == torch.int32 and tensor.is_contiguous():
        return tensor
    return tensor.to(torch.int32).contiguous()


def _as_contig_zero_offset(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.is_contiguous() and tensor.storage_offset() == 0:
        return tensor
    return tensor.contiguous().clone()


def _current_stream_id(device: torch.device) -> int:
    if device.type == "npu":
        return int(torch_npu.npu.current_stream(device).stream_id)
    return 0


def _is_stream_capturing() -> bool:
    is_capturing = getattr(getattr(torch_npu, "npu", None), "is_current_stream_capturing", None)
    return bool(is_capturing()) if callable(is_capturing) else False


def _get_cu_seqlens_q(
    swa,
    tokens: int,
    num_reqs: int,
    step_cache: dict | None,
    mla_kernels,
) -> torch.Tensor:
    """Return cached int32 cu_seqlens_q and seed _INT_LIST_CACHE during uniform ACLGraph capture."""
    src = swa.query_start_loc
    device = src.device
    sid = _current_stream_id(device)
    key = ("cu_q", device.index, sid, src.data_ptr(), num_reqs, tokens)
    cu_q = step_cache.get(key) if step_cache is not None else None
    if cu_q is None:
        cu_q = _as_i32_contig(src[: num_reqs + 1])
        if step_cache is not None:
            step_cache[key] = cu_q

    if num_reqs > 0 and tokens > 0 and tokens % num_reqs == 0 and _is_stream_capturing():
        q_span = tokens // num_reqs
        max_q = getattr(swa, "max_query_len", None)
        if max_q is None or int(max_q) == q_span:
            ckey = mla_kernels._metadata_cache_key(cu_q)
            hit = mla_kernels._INT_LIST_CACHE.get(ckey)
            if hit is None or hit[0] is not cu_q:
                if len(mla_kernels._INT_LIST_CACHE) >= 64:
                    mla_kernels._INT_LIST_CACHE.clear()
                mla_kernels._INT_LIST_CACHE[ckey] = (
                    cu_q,
                    [i * q_span for i in range(num_reqs + 1)],
                )
    return cu_q


def _get_cu_seqlens(
    src: torch.Tensor,
    num_reqs: int,
    step_cache: dict | None,
    min_val: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    src_i32 = _as_i32_contig(src[:num_reqs])
    device = src_i32.device
    sid = _current_stream_id(device)
    key = ("cu", device.index, sid, src_i32.data_ptr(), num_reqs, min_val)
    if step_cache is not None and key in step_cache:
        return step_cache[key]

    buf = _STEP_BUF_POOL.get(key)
    if buf is None:
        with torch.inference_mode(False):
            buf = torch.zeros(num_reqs + 1, dtype=torch.int32, device=device)
        _STEP_BUF_POOL[key] = buf

    if min_val > 0:
        ckey = ("clamp", device.index, sid, src_i32.data_ptr(), num_reqs, min_val)
        eff = _STEP_BUF_POOL.get(ckey)
        if eff is None:
            with torch.inference_mode(False):
                eff = torch.empty(num_reqs, dtype=torch.int32, device=device)
            _STEP_BUF_POOL[ckey] = eff
        torch.clamp(src_i32, min=min_val, out=eff)
    else:
        eff = src_i32

    if num_reqs == 1:
        buf[1:].copy_(eff)
    else:
        torch.cumsum(eff, 0, dtype=torch.int32, out=buf[1:])

    result = (buf, eff)
    if step_cache is not None:
        step_cache[key] = result
    return result


def _get_slots_native(
    slots: torch.Tensor,
    tokens: int,
    step_cache: dict | None,
) -> torch.Tensor:
    slot_slice = slots[:tokens]
    if (
        slot_slice.dtype in (torch.int32, torch.int64)
        and slot_slice.is_contiguous()
        and slot_slice.storage_offset() == 0
    ):
        return slot_slice
    device = slot_slice.device
    sid = _current_stream_id(device)
    key = ("idx_i32", device.index, sid, slot_slice.data_ptr(), tokens)
    if step_cache is not None and key in step_cache:
        return step_cache[key]

    buf = _STEP_BUF_POOL.get(key)
    if buf is None:
        with torch.inference_mode(False):
            buf = torch.empty((tokens,), dtype=torch.int32, device=device)
        _STEP_BUF_POOL[key] = buf
    buf.copy_(slot_slice)
    if step_cache is not None:
        step_cache[key] = buf
    return buf


def _get_rope_f32(
    tensor: torch.Tensor,
    tokens: int,
    shape: tuple[int, ...],
    step_cache: dict | None,
    tag: str,
) -> torch.Tensor:
    rope_slice = tensor[:tokens]
    if rope_slice.dtype == torch.float32 and rope_slice.is_contiguous() and rope_slice.storage_offset() == 0:
        return rope_slice.view(shape)
    device = rope_slice.device
    sid = _current_stream_id(device)
    key = (tag, device.index, sid, rope_slice.data_ptr(), tokens)
    if step_cache is not None and key in step_cache:
        return step_cache[key].view(shape)

    buf = _STEP_BUF_POOL.get(key)
    if buf is None:
        with torch.inference_mode(False):
            buf = torch.empty((tokens, 64), dtype=torch.float32, device=device)
        _STEP_BUF_POOL[key] = buf
    buf.copy_(rope_slice.reshape(tokens, 64))
    if step_cache is not None:
        step_cache[key] = buf
    return buf.view(shape)


def _extract_weight_and_scale(linear_layer, out_dim: int, in_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.inference_mode(False):
        weight = linear_layer.weight.detach()
        scale = linear_layer.weight_scale.detach()
        if weight.shape == (in_dim, out_dim):
            weight = weight.transpose(0, 1).contiguous()
        elif weight.shape == (out_dim, in_dim):
            weight = weight.contiguous()
        else:
            raise ValueError(f"Unexpected weight shape {tuple(weight.shape)}, expected ({out_dim}, {in_dim})")
        if weight.dtype != torch.float8_e4m3fn:
            weight = weight.view(torch.float8_e4m3fn)
        weight = _materialize_normal(weight)

        k_groups = in_dim // MX_GROUP_SIZE
        if scale.dtype == torch.float32:
            scale_u8 = ((scale.view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
        elif scale.dtype == torch.float8_e8m0fnu:
            scale_u8 = scale.view(torch.uint8)
        elif scale.dtype == torch.uint8:
            scale_u8 = scale
        else:
            raise ValueError(f"Unsupported scale dtype {scale.dtype}")

        if scale_u8.ndim == 3 and scale_u8.shape == (k_groups // 2, out_dim, 2):
            scale_u8 = scale_u8.transpose(0, 1).contiguous()
        elif scale_u8.ndim == 3 and scale_u8.shape == (out_dim, k_groups // 2, 2):
            scale_u8 = scale_u8.contiguous()
        elif scale_u8.ndim == 2 and scale_u8.shape == (out_dim, k_groups):
            scale_u8 = scale_u8.reshape(out_dim, k_groups // 2, 2).contiguous()
        elif scale_u8.ndim == 2 and out_dim % scale_u8.shape[0] == 0 and k_groups % scale_u8.shape[1] == 0:
            row_repeat = out_dim // scale_u8.shape[0]
            col_repeat = k_groups // scale_u8.shape[1]
            scale_u8 = (
                scale_u8.repeat_interleave(row_repeat, dim=0)
                .repeat_interleave(col_repeat, dim=1)
                .reshape(out_dim, k_groups // 2, 2)
                .contiguous()
            )
        else:
            raise ValueError(f"Unexpected scale shape {tuple(scale_u8.shape)} for ({out_dim}, {in_dim})")
        scale_e8m0 = _materialize_normal(scale_u8).view(torch.float8_e8m0fnu)
        return weight, scale_e8m0


def prepare_qkv_weights(attn) -> None:
    """Cache contiguous FP8/E8M0 QKV weights for FlashInfer ``mla_prolog_950``."""
    if getattr(attn, "is_native_flashmla_draft", False):
        return
    with torch.inference_mode(False):
        wqa, sa = _extract_weight_and_scale(attn.wq_a, 1280, 5120)
        wkv, skv = _extract_weight_and_scale(attn.wkv, 512, 5120)
        wqb, sb = _extract_weight_and_scale(attn.wq_b, 32768, 1280)
        attn._fi3op_wqa = wqa
        attn._fi3op_sa = sa
        attn._fi3op_wkv = wkv
        attn._fi3op_skv = skv
        attn._fi3op_wqb = wqb
        attn._fi3op_sb = sb
        attn._fi3op_gamma_qr = _materialize_normal(attn.q_norm.weight.detach().to(torch.bfloat16))
        attn._fi3op_gamma_kv = _materialize_normal(attn.kv_norm.weight.detach().to(torch.bfloat16))
        attn._fi3op_norm_eps = float(getattr(attn.q_norm, "variance_epsilon", 1e-6))


def prepare_wo_scale(layer, row_major_scale_u8: torch.Tensor, cols: int) -> None:
    """Store row-major E8M0 scale alongside packed Wo scales for ``mla_epilogue_950``."""
    with torch.inference_mode(False):
        layer._fi3op_wo_scale = _materialize_normal(
            row_major_scale_u8.reshape(-1, cols // MX_GROUP_SIZE).contiguous()
        ).view(torch.float8_e8m0fnu)


def project_decode_qkv(impl, attn, hidden_states, cos, sin, swa_metadata, *, packed_input=None):
    """Run FlashInfer ``mla_prolog_950`` for fused decode QKV projection and SWA KV write."""
    tokens = hidden_states.shape[0]
    if tokens <= 0 or not hasattr(attn, "_fi3op_wqa") or getattr(swa_metadata, "is_runtime_idle_dp", False):
        return None

    _patch_runtime_stream_id()
    from flashinfer.catlass_dsl.models.deepseek_v4_1.mla_prolog_950 import kernels as prolog_kernels

    step_cache = _get_step_cache()

    if packed_input is not None and packed_input[0].shape[0] > 0:
        x_fp8 = _as_contig_zero_offset(packed_input[0][:tokens])
        descale_x = (
            _as_contig_zero_offset(packed_input[1][:tokens])
            .view(torch.uint8)
            .view(torch.float8_e8m0fnu)
            .view(tokens, 80, 2)
        )
    else:
        scale_alg = attn.dsa_attn.dsa_attn.impl.cv_wq_a._mxfp8_quant_method.dynamic_mx_quant_scale_alg
        x_fp8, x_sc = torch_npu.npu_dynamic_mx_quant(
            _as_contig_zero_offset(hidden_states),
            dst_type=torch.float8_e4m3fn,
            scale_alg=scale_alg,
        )
        descale_x = _as_contig_zero_offset(x_sc).view(torch.uint8).view(torch.float8_e8m0fnu).view(tokens, 80, 2)

    slots = swa_metadata.flashmla_write_slots
    if slots is None:
        slots = swa_metadata.flat_slot_mapping
    index = _get_slots_native(slots, tokens, step_cache)
    cache = attn.dsa_attn.swa_cache_layer.kv_cache.view(torch.float8_e4m3fn)
    sin_c = _get_rope_f32(sin, tokens, (tokens, 1, 1, 64), step_cache, "rope_sin")
    cos_c = _get_rope_f32(cos, tokens, (tokens, 1, 1, 64), step_cache, "rope_cos")

    is_idx = bool(impl.role.is_index_source)
    fused_indexer = is_idx and attn.indexer.fused_prologue_qw is not None
    q, qr, _ = prolog_kernels.run(
        x_fp8,
        descale_x,
        attn._fi3op_wqa,
        attn._fi3op_wqb,
        attn._fi3op_wkv,
        attn._fi3op_sa,
        attn._fi3op_sb,
        attn._fi3op_skv,
        attn._fi3op_gamma_qr,
        attn._fi3op_gamma_kv,
        sin_c,
        cos_c,
        index,
        cache,
        norm_eps=getattr(attn, "_fi3op_norm_eps", 1e-6),
        skip_qr_bf16=not is_idx,
        return_qr_quant=fused_indexer,
    )
    return q, qr


def decode_attention(impl, attn, q, metadata, swa_cache, long_cache, selected, lengths):
    """Run FlashInfer ``CatlassMixedQuantSparseFlashMlaRunner`` on 528B/288B E8M0 caches."""
    _patch_runtime_stream_id()
    from flashinfer.catlass_dsl.models.deepseek_v4_1.mixed_quant_sparse_flash_mla import (
        kernels as mla_kernels,
    )
    from flashinfer.catlass_dsl.models.deepseek_v4_1.mixed_quant_sparse_flash_mla.runner import (
        CatlassMixedQuantSparseFlashMlaRunner,
    )

    step_cache = _get_step_cache()
    swa = metadata.swa
    tokens = q.shape[0]
    num_reqs = swa.num_reqs
    cu_seqlens_q = _get_cu_seqlens_q(swa, tokens, num_reqs, step_cache, mla_kernels)
    ori_block_table = _as_i32_contig(swa.block_table[:num_reqs])

    min_ori_len = max(1, tokens // num_reqs) if num_reqs > 0 else 1
    cu_seqlens_ori_kv, seqused_ori_kv = _get_cu_seqlens(swa.seq_lens, num_reqs, step_cache, min_val=min_ori_len)

    has_cmp = long_cache is not None
    if has_cmp:
        long_meta = metadata.attention
        cmp_block_table = _as_i32_contig(long_meta.block_table[:num_reqs])
        cu_seqlens_cmp_kv, seqused_cmp_kv = _get_cu_seqlens(long_meta.cache_seq_lens, num_reqs, step_cache)
        cmp_ratio = impl.role.compress_ratio
        idx_slice = selected[:tokens]
        if idx_slice.ndim != 2:
            idx_slice = idx_slice.reshape(tokens, -1)
        cmp_sparse_indices = _as_i32_contig(idx_slice)
        if lengths is not None:
            len_slice = lengths[:tokens]
            if len_slice.ndim != 1:
                len_slice = len_slice.reshape(tokens)
            cmp_topk_length = _as_i32_contig(len_slice)
        else:
            cmp_topk_length = None
    else:
        cmp_block_table = None
        cu_seqlens_cmp_kv = None
        seqused_cmp_kv = None
        cmp_ratio = 1
        cmp_sparse_indices = None
        cmp_topk_length = None

    sinks = getattr(attn, "_fi3op_sinks", None)
    if sinks is None:
        with torch.inference_mode(False):
            sinks = _materialize_normal(attn.attn_sink.detach().float())
        attn._fi3op_sinks = sinks

    ori_mask_mode = getattr(swa, "ori_mask_mode", 4)
    ori_win_left = getattr(swa, "ori_win_left", attn.window_size - 1)
    ori_win_right = getattr(swa, "ori_win_right", 0)

    runner = CatlassMixedQuantSparseFlashMlaRunner(None)
    q_in = q if q.is_contiguous() else q.contiguous()
    return runner(
        q_in,
        swa_cache,
        long_cache,
        cmp_sparse_indices,
        ori_block_table,
        cmp_block_table,
        cu_seqlens_q,
        cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv,
        None,
        seqused_ori_kv,
        seqused_cmp_kv,
        cmp_topk_length,
        sinks,
        cmp_ratio=cmp_ratio,
        ori_mask_mode=ori_mask_mode,
        cmp_mask_mode=0,
        ori_win_left=ori_win_left,
        ori_win_right=ori_win_right,
        layout_q="TND",
        layout_kv="PA_BBND",
        softmax_scale=attn.softmax_scale,
        topk_value_mode=1,
        return_softmax_lse=False,
    )


def project_wo(
    projector,
    attn_out: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Run FlashInfer ``mla_epilogue_950`` in-place onto ``out``."""
    _patch_runtime_stream_id()
    from flashinfer.catlass_dsl.models.deepseek_v4_1.mla_epilogue_950 import mla_epilogue_950

    step_cache = _get_step_cache()
    tokens = attn_out.shape[0]
    attn_in = attn_out if attn_out.is_contiguous() else attn_out.contiguous()
    rope_sin = _get_rope_f32(sin, tokens, (tokens, 64), step_cache, "rope_sin")
    rope_cos = _get_rope_f32(cos, tokens, (tokens, 64), step_cache, "rope_cos")
    mla_epilogue_950.run(
        attn_in,
        projector.wo_a.weight,
        projector.wo_b.weight,
        projector.wo_a._fi3op_wo_scale,
        projector.wo_b._fi3op_wo_scale,
        rope_sin,
        rope_cos,
        out=out,
    )
