# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Static per-channel V and packed MXFP4 paged cache for QFA mode 5."""

import math
from dataclasses import replace

import torch
import torch_npu
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.attention_c8_mxfp import (
    MXFP_KV_NZ_DIM_FRAG,
    QFA_LAYOUT_N2TGD,
    QFA_LAYOUT_PA_NZ,
    QFA_LAYOUT_TND,
    QFA_MASK_MODE_CAUSAL,
    QFA_MASK_MODE_NO_MASK,
    QFA_QSCALE_N2TGD_MAX_G_TIMES_QS,
    AscendC8MXFPAttentionBackend,
    AscendC8MXFPAttentionBackendImpl,
    mxfp_k_scale_cache_shape,
    mxfp_v_scale_cache_shape,
)
from vllm_ascend.attention.attention_v1 import AscendMetadata
from vllm_ascend.attention.utils import is_dcp_enabled, is_pcp_enabled, notify_kv_cache_written, round_up
from vllm_ascend.quantization.methods.kv_cache.mxfp_c4 import C4_HEAD_SIZE
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND

MXFP4_CACHE_PAGE_AXES = {QFA_LAYOUT_PA_NZ: 3, "PA_BBND": 1, "PA_BNBD": 2}
MXFP4_CUBE_PAGE_SIZES = (128, 256, 512, 1024)


def _rotate_c4_heads(tensor: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    return torch.mm(tensor.reshape(-1, matrix.shape[0]), matrix).reshape(tensor.shape)


def _nd_query_bytes(tensor: torch.Tensor) -> torch.Tensor:
    # TorchNPU can tag contiguous MX scales as NCHW. Preserve packed bytes in ND storage.
    if tensor.device.type != "npu" or torch_npu.get_npu_format(tensor) == ACL_FORMAT_FRACTAL_ND:
        return tensor
    packed = tensor.view(torch.uint8)
    return packed.new_empty((packed.numel(),)).view_as(packed).copy_(packed).view(tensor.dtype)


def mxfp4_packet_section_sizes(heads, block_size, k_dim, v_dim, *, static_v_scale: bool = False):
    if heads <= 0 or block_size <= 0 or block_size % 64 or k_dim != v_dim or k_dim not in (128, 256):
        raise ValueError("MXFP4 requires H>0, S divisible by 64, and D=Dv in {128,256}")
    return (
        heads * block_size * k_dim // 2,
        heads * block_size * k_dim // 32,
        heads * block_size * v_dim // 2,
        0 if static_v_scale else heads * block_size * v_dim // 32,
    )


def mxfp4_cache_spec(spec, *, static_v_scale: bool = False):
    # Upstream hybrid alignment asks for a synthetic one-token page before
    # model loading. Physical cache views still require blocks divisible by 64.
    mxfp4_packet_section_sizes(
        spec.num_kv_heads, 64 if spec.block_size == 1 else spec.block_size, spec.head_size, spec.head_size_v
    )
    if spec.tokens_per_state != 1 or spec.num_heads != spec.num_kv_heads:
        raise ValueError("MXFP4 requires one state per token and KV head")
    width = spec.head_size + spec.head_size_v
    scale_width = spec.head_size if static_v_scale else width
    result = replace(spec, dtype=torch.uint8, state_content_bytes=width // 2 + scale_width // 32)
    if result.page_size_padded is not None and result.page_size_padded < result.unpadded_page_size_bytes:
        raise ValueError("MXFP4 padded page is smaller than its payload")
    return result


def mxfp4_paged_cache_views(
    raw,
    blocks,
    heads,
    k_dim,
    v_dim,
    block_size,
    *,
    page_stride_bytes=None,
    layout=QFA_LAYOUT_PA_NZ,
    static_v_scale=False,
):
    """Return K, V, K scale and, only for paged V scales, a fourth byte view."""
    if raw.ndim != 1 or raw.dtype != torch.int8 or raw.stride(0) != 1 or blocks <= 0:
        raise ValueError("MXFP4 needs a contiguous 1-D int8 allocation and positive block count")
    kb, ksb, vb, vsb = mxfp4_packet_section_sizes(heads, block_size, k_dim, v_dim, static_v_scale=static_v_scale)
    payload = kb + ksb + vb + vsb
    pitch = payload if page_stride_bytes is None else page_stride_bytes
    if pitch < payload or raw.numel() < blocks * pitch:
        raise ValueError("MXFP4 allocation/page pitch is smaller than the payload")
    if layout == QFA_LAYOUT_PA_NZ:
        fragment = MXFP_KV_NZ_DIM_FRAG
        shapes = (
            (blocks, heads, k_dim // (2 * fragment), block_size, fragment),
            (blocks, heads, v_dim // (2 * fragment), block_size, fragment),
            mxfp_k_scale_cache_shape(blocks, block_size, heads, k_dim),
            mxfp_v_scale_cache_shape(blocks, block_size, heads, v_dim),
        )
    elif layout in ("PA_BBND", "PA_BNBD"):
        if layout == "PA_BBND":
            rows = (blocks, block_size, heads)
            pairs = (blocks, block_size // 64, heads)
        else:
            rows = (blocks, heads, block_size)
            pairs = (blocks, heads, block_size // 64)
        shapes = ((*rows, k_dim // 2), (*rows, v_dim // 2), (*rows, k_dim // 64, 2), (*pairs, v_dim, 2))
    else:
        raise ValueError(f"Unsupported MXFP4 cache layout: {layout}")
    offsets = (0, kb + ksb, kb, kb + ksb + vb)
    if static_v_scale:
        shapes, offsets = shapes[:3], offsets[:3]
    return tuple(
        torch.as_strided(
            raw.view(torch.uint8),
            shape,
            (pitch, *(math.prod(shape[i + 1 :]) for i in range(1, len(shape)))),
            storage_offset=raw.storage_offset() + offset,
        )
        for shape, offset in zip(shapes, offsets)
    )


def mxfp_blocks_per_page(block_size: int, kernel_block_size: int) -> int:
    if kernel_block_size <= 0 or block_size <= 0 or block_size % kernel_block_size:
        raise ValueError(f"MXFP page size {block_size} must contain whole kernel blocks of size {kernel_block_size}")
    return block_size // kernel_block_size


def align_mxfp4_page_size(page_size_bytes: int, block_size: int) -> int:
    # Each kernel block must retain an NZ-aligned stride after hybrid page padding.
    kernel_size = AscendC4MXFPAttentionBackend.get_supported_kernel_block_sizes()[0]
    blocks_per_page = mxfp_blocks_per_page(block_size, kernel_size)
    return round_up(page_size_bytes, blocks_per_page * MXFP_KV_NZ_DIM_FRAG)


def mxfp4_cache_views_for_spec(raw, spec, kernel_block_size, *, layout=QFA_LAYOUT_PA_NZ):
    ratio = mxfp_blocks_per_page(spec.block_size, kernel_block_size)
    if spec.page_size_bytes % ratio or raw.numel() % spec.page_size_bytes:
        raise ValueError("MXFP4 allocation/pitch must contain whole pages")
    return mxfp4_paged_cache_views(
        raw,
        raw.numel() // spec.page_size_bytes * ratio,
        spec.num_kv_heads,
        spec.head_size,
        spec.head_size_v,
        kernel_block_size,
        page_stride_bytes=spec.page_size_bytes // ratio,
        layout=layout,
        # Hybrid padding can make both modes have the same physical stride.
        static_v_scale=spec.state_content_bytes == spec.head_size + spec.head_size // 32,
    )


class AscendC4MXFPAttentionBackend(AscendC8MXFPAttentionBackend):
    @classmethod
    def customize_spec(cls, spec):
        return mxfp4_cache_spec(spec, static_v_scale=get_ascend_config().mxfp4_static_v_scale)

    @staticmethod
    def get_impl_cls():
        if is_pcp_enabled() or is_dcp_enabled():
            raise NotImplementedError("MXFP4 QFA does not support PCP/DCP")
        return AscendC4MXFPAttentionBackendImpl


class AscendC4MXFPAttentionBackendImpl(AscendC8MXFPAttentionBackendImpl):
    qfa_quant_mode = 5
    qfa_kv_layout = QFA_LAYOUT_PA_NZ
    qfa_data_dtype = torch.float4_e2m1fn_x2

    def _qfa_query_scale_layout(self, q_heads: int, max_seqlen_q: int) -> str:
        if not self.num_kv_heads or q_heads % self.num_kv_heads:
            return QFA_LAYOUT_TND
        if q_heads // self.num_kv_heads * max_seqlen_q > QFA_QSCALE_N2TGD_MAX_G_TIMES_QS:
            return QFA_LAYOUT_TND
        return QFA_LAYOUT_N2TGD

    def _begin_qfa_layer(self, attn_metadata: AscendMetadata) -> None:
        # NPUGraph EX can discard a compilation graph without executing it.
        # Recompute lengths and the schedule when this layer starts a new pass.
        cache = self._qfa_step_cache(attn_metadata)
        seen = cache.setdefault("_qfa_layers", set())
        if id(self) in seen:
            cache.clear()
            seen = cache["_qfa_layers"] = set()
        seen.add(id(self))

    def _forward_mxfp4_attention(
        self,
        quant_query: torch.Tensor,
        query_scale: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
        *,
        copy_output: bool,
        query_scale_layout: str | None,
        static_v_descale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        import flashinfer

        if not attn_metadata.causal or self.sliding_window is not None:
            raise NotImplementedError("C4A4 requires causal attention without a sliding window")
        num_tokens = quant_query.shape[0]
        if num_tokens <= 0:
            return output
        if attn_metadata.query_start_loc_gpu is None or attn_metadata.seq_lens_gpu is None:
            raise RuntimeError("C4A4 requires query_start_loc_gpu and seq_lens_gpu on AscendMetadata")

        cu_seqlens_q, seqused_kv = self._qfa_step_lengths(attn_metadata, num_tokens)
        max_seqlen_q = attn_metadata.max_query_len or num_tokens
        mask_mode = QFA_MASK_MODE_NO_MASK if max_seqlen_q == 1 else QFA_MASK_MODE_CAUSAL
        if query_scale_layout is None:
            query_scale, query_scale_layout = self._qfa_query_scale_for_layout(query_scale, max_seqlen_q)
        options = dict(
            backend="ascendc",
            quant_mode=self.qfa_quant_mode,
            cu_seqlens_q=cu_seqlens_q,
            seqused_kv=seqused_kv,
            max_seqlen_q=max_seqlen_q,
            mask_mode=mask_mode,
            layout_q_descale=query_scale_layout,
            layout_kv=self.qfa_kv_layout,
        )
        cache = self._qfa_step_cache(attn_metadata)
        plan_key = (
            self.qfa_quant_mode,
            self.qfa_kv_layout,
            self.num_heads,
            self.num_kv_heads,
            self.head_size,
            max_seqlen_q,
            mask_mode,
            query_scale_layout,
        )
        if plan_key not in cache:
            cache[plan_key] = flashinfer.quant_flash_attn_metadata(
                self.num_heads, self.num_kv_heads, self.head_size, **options
            )

        logger.info_once("Using FlashInfer Ascend QFA for C4A4 attention.")
        key, value, key_scale = kv_cache[:3]
        value_scale = static_v_descale if static_v_descale is not None else kv_cache[3].view(torch.float8_e8m0fnu)
        attn_output, _ = flashinfer.quant_flash_attn(
            _nd_query_bytes(quant_query.view(self.qfa_data_dtype)),
            key.view(self.qfa_data_dtype),
            value.view(self.qfa_data_dtype),
            _nd_query_bytes(query_scale.view(torch.float8_e8m0fnu)),
            key_scale.view(torch.float8_e8m0fnu),
            value_scale,
            block_table=attn_metadata.block_tables,
            attn_mask=None if mask_mode == QFA_MASK_MODE_NO_MASK else self._qfa_int8_mask(attn_metadata),
            metadata=cache[plan_key],
            softmax_scale=self.scale,
            quant_schema=self.qfa_quant_schema,
            v_descale_mode="static" if static_v_descale is not None else "paged",
            **options,
        )
        if not copy_output:
            return attn_output
        output[:num_tokens] = attn_output
        return output

    def forward(
        self, layer, query, key, value, kv_cache, attn_metadata, output=None, output_scale=None, output_block_scale=None
    ):
        if output is None:
            raise ValueError("MXFP4 requires an output buffer")
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("MXFP4 output quantization is unsupported")
        if attn_metadata is None:
            return output.fill_(0)
        if self.vllm_config.kv_transfer_config is not None or getattr(self, "enable_hamming_sparse", False):
            raise NotImplementedError("MXFP4 currently requires local dense GQA cache")
        static_v_descale = getattr(layer, "_mxfp_static_v_descale", None)
        static_v_scale = static_v_descale is not None
        expected_views = 3 if static_v_scale else 4
        if kv_cache is None or len(kv_cache) != expected_views:
            raise ValueError(f"MXFP4 requires {expected_views} cache views with mxfp4_static_v_scale={static_v_scale}")
        if static_v_scale and self.kv_sharing_target_layer_name is not None:
            raise ValueError("mxfp4_static_v_scale does not support cross-layer KV sharing")
        v_rotation_t = getattr(layer, "_mxfp_v_rotation_t", None)
        self._begin_qfa_layer(attn_metadata)
        count = attn_metadata.num_actual_tokens
        query = query[:count]
        own_kv = key is not None and value is not None and self.kv_sharing_target_layer_name is None
        slots = attn_metadata.slot_mapping[:count] if own_kv else None
        kv_layout = self.qfa_kv_layout
        page_axis = MXFP4_CACHE_PAGE_AXES[kv_layout]
        direct_cache = (
            own_kv
            and count > 0
            and self.use_fused_prepare
            and slots.is_contiguous()
            and self.head_size == C4_HEAD_SIZE
            and kv_cache[0].shape[page_axis] in MXFP4_CUBE_PAGE_SIZES
        )
        query_scale_layout = None
        if direct_cache:
            logger.info_once("Running qkv_rotate_quant_cache for MXFP4 attention.")
            query_scale_layout = self._qfa_query_scale_layout(self.num_heads, attn_metadata.max_query_len or count)
            q, qs = torch.ops._C_ascend.qkv_rotate_quant_cache(
                query,
                key[:count],
                value[:count],
                layer._mxfp_qk_rotation_t,
                layer.v_cache_scale_float_reciprocal,
                None if static_v_scale else layer.v_cache_scale,
                slots,
                *kv_cache[:3],
                None if static_v_scale else kv_cache[3],
                query_scale_layout == QFA_LAYOUT_N2TGD,
                kv_layout,
                v_rotation_t=v_rotation_t,
                write_v_scale=not static_v_scale,
            )
        else:
            qk_rotation = getattr(layer, "_mxfp_qk_rotation", None)
            if qk_rotation is not None:
                query = _rotate_c4_heads(query, qk_rotation)
            q, qs = torch_npu.npu_dynamic_mx_quant(query, dst_type=torch_npu.float4_e2m1fn_x2, **self.qk_quant_options)
            if own_kv:
                from vllm_ascend.ops.triton.mxfp4_cache import scatter_v_scales, write_mxfp4_cache

                key, value = key[:count], value[:count]
                if qk_rotation is not None:
                    key = _rotate_c4_heads(key, qk_rotation)
                if v_rotation_t is not None:
                    value = _rotate_c4_heads(value, layer._mxfp_v_rotation)
                k, ks = torch_npu.npu_dynamic_mx_quant(
                    key, dst_type=torch_npu.float4_e2m1fn_x2, **self.qk_quant_options
                )
                write_mxfp4_cache(
                    k, value, ks, layer.v_cache_scale_float_reciprocal, kv_cache, slots, kv_layout=kv_layout
                )
                if not static_v_scale:
                    scatter_v_scales(layer.v_cache_scale, kv_cache[3], slots, kv_layout=kv_layout)
        if own_kv:
            notify_kv_cache_written()
        active_output = output[:count]
        direct_inverse = v_rotation_t is not None and count > 0 and active_output.is_contiguous()
        result = self._forward_mxfp4_attention(
            q,
            qs,
            kv_cache,
            attn_metadata,
            output,
            copy_output=not direct_inverse,
            query_scale_layout=query_scale_layout,
            static_v_descale=static_v_descale,
        )
        if v_rotation_t is None:
            return output
        # ModelSlim stores v_rot == o_rot.T, the inverse for the output matmul.
        if direct_inverse:
            # Read QFA's result directly and restore channels in the caller's
            # buffer before Qwen's elementwise gate and o_proj.
            rows = count * self.num_heads
            torch.mm(result.view(rows, self.head_size), v_rotation_t, out=active_output.view(rows, self.head_size))
        else:
            active_output.copy_(_rotate_c4_heads(active_output, v_rotation_t))
        return output
