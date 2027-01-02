# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP4 QFA with static per-channel V scales (mode 14)."""

import math
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
import torch_npu
from vllm.logger import logger
from vllm.v1.kv_cache_layout import KVCacheLayout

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
)
from vllm_ascend.attention.attention_v1 import AscendMetadata
from vllm_ascend.attention.utils import KVCacheRuntimeShapes, is_dcp_enabled, is_pcp_enabled, notify_kv_cache_written
from vllm_ascend.quantization.methods.kv_cache.mxfp_c4 import C4_HEAD_SIZES
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import AttentionSpec

MXFP4_STATIC_QUANT_MODE = 14
C4_QUANT_SCHEMA = 2
C4_SCALE_GROUP_SIZE = 32
C4_SCALE_ALGORITHM = 2
C4_QUANT_MAX = 7.25
_C4_QK_QUANT_OPTIONS = {
    "block_size": C4_SCALE_GROUP_SIZE,
    "scale_alg": C4_SCALE_ALGORITHM,
    "dst_type_max": C4_QUANT_MAX,
}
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


def mxfp4_packet_section_sizes(heads, block_size, k_dim, v_dim):
    if heads <= 0 or block_size <= 0 or block_size % 64 or k_dim != v_dim or k_dim not in C4_HEAD_SIZES:
        raise ValueError("MXFP4 requires H>0, S divisible by 64, and D=Dv in {128,256}")
    return (
        heads * block_size * k_dim // 2,
        heads * block_size * k_dim // 32,
        heads * block_size * v_dim // 2,
    )


def mxfp4_cache_spec(spec):
    # Upstream hybrid alignment asks for a synthetic one-token page before
    # model loading. Physical cache views still require blocks divisible by 64.
    mxfp4_packet_section_sizes(
        spec.num_kv_heads, 64 if spec.block_size == 1 else spec.block_size, spec.head_size, spec.head_size_v
    )
    if spec.tokens_per_state != 1 or spec.num_heads != spec.num_kv_heads:
        raise ValueError("MXFP4 requires one state per token and KV head")
    width = spec.head_size + spec.head_size_v
    result = replace(spec, dtype=torch.uint8, state_content_bytes=width // 2 + spec.head_size // 32)
    if result.page_size_padded is not None and result.page_size_padded < result.unpadded_page_size_bytes:
        raise ValueError("MXFP4 padded page is smaller than its payload")
    return result


def _mxfp4_nz_packet_shapes(blocks: int, heads: int, dim: int, block_size: int) -> KVCacheRuntimeShapes:
    # The allocator lays out components consecutively in physical packet order.
    fragment = MXFP_KV_NZ_DIM_FRAG
    packed = (blocks, heads, dim // (2 * fragment), block_size, fragment)
    return packed, mxfp_k_scale_cache_shape(blocks, block_size, heads, dim), packed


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
):
    """Return the packed K, V and per-token K scale views."""
    if raw.ndim != 1 or raw.dtype != torch.int8 or raw.stride(0) != 1 or blocks <= 0:
        raise ValueError("MXFP4 needs a contiguous 1-D int8 allocation and positive block count")
    kb, ksb, vb = mxfp4_packet_section_sizes(heads, block_size, k_dim, v_dim)
    payload = kb + ksb + vb
    pitch = payload if page_stride_bytes is None else page_stride_bytes
    if pitch < payload or raw.numel() < blocks * pitch:
        raise ValueError("MXFP4 allocation/page pitch is smaller than the payload")
    shapes: tuple[tuple[int, ...], ...]
    if layout == QFA_LAYOUT_PA_NZ:
        k, ks, v = _mxfp4_nz_packet_shapes(blocks, heads, k_dim, block_size)
        shapes = (k, v, ks)
    elif layout in ("PA_BBND", "PA_BNBD"):
        rows = (blocks, block_size, heads) if layout == "PA_BBND" else (blocks, heads, block_size)
        shapes = ((*rows, k_dim // 2), (*rows, v_dim // 2), (*rows, k_dim // 64, 2))
    else:
        raise ValueError(f"Unsupported MXFP4 cache layout: {layout}")
    offsets = (0, kb + ksb, kb)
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


def _mxfp4_page_geometry(spec: "AttentionSpec", kernel_block_size: int) -> tuple[int, int]:
    ratio = mxfp_blocks_per_page(spec.block_size, kernel_block_size)
    pitch, remainder = divmod(spec.page_size_bytes, ratio)
    if remainder or pitch % MXFP_KV_NZ_DIM_FRAG:
        raise ValueError("MXFP4 pages must split into whole kernel blocks with a 32-byte aligned stride")
    return ratio, pitch


def mxfp4_cache_views_for_spec(raw, spec, kernel_block_size, *, layout=QFA_LAYOUT_PA_NZ):
    """Match the unified allocator's K, K scale, V order on the split allocation path."""
    ratio, pitch = _mxfp4_page_geometry(spec, kernel_block_size)
    if raw.numel() % spec.page_size_bytes:
        raise ValueError("MXFP4 allocation/pitch must contain whole pages")
    k, v, ks = mxfp4_paged_cache_views(
        raw,
        raw.numel() // spec.page_size_bytes * ratio,
        spec.num_kv_heads,
        spec.head_size,
        spec.head_size_v,
        kernel_block_size,
        page_stride_bytes=pitch,
        layout=layout,
    )
    return k, ks, v


class AscendC4MXFPAttentionBackend(AscendC8MXFPAttentionBackend):
    @classmethod
    def customize_spec(cls, spec):
        return mxfp4_cache_spec(spec)

    @classmethod
    def get_runtime_shapes_and_dtypes(
        cls,
        spec: "AttentionSpec",
        num_blocks: int,
        layout: KVCacheLayout = KVCacheLayout.LBNHC,
        kernel_block_size: int | None = None,
    ) -> tuple[KVCacheRuntimeShapes, tuple[torch.dtype, ...]]:
        """Both compact pool layouts store PA_NZ packets with a layer-owned V scale."""
        del layout
        block_size = spec.block_size if kernel_block_size is None else kernel_block_size
        mxfp4_packet_section_sizes(spec.num_kv_heads, block_size, spec.head_size, spec.head_size_v)
        ratio, _ = _mxfp4_page_geometry(spec, block_size)
        shapes = _mxfp4_nz_packet_shapes(num_blocks * ratio, spec.num_kv_heads, spec.head_size, block_size)
        return shapes, (torch.uint8, torch.uint8, torch.uint8)

    @staticmethod
    def get_impl_cls():
        if is_pcp_enabled() or is_dcp_enabled():
            raise NotImplementedError("MXFP4 QFA does not support PCP/DCP")
        return AscendC4MXFPAttentionBackendImpl


class AscendC4MXFPAttentionBackendImpl(AscendC8MXFPAttentionBackendImpl):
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
        static_v_descale: torch.Tensor,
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
            quant_mode=MXFP4_STATIC_QUANT_MODE,
            cu_seqlens_q=cu_seqlens_q,
            seqused_kv=seqused_kv,
            max_seqlen_q=max_seqlen_q,
            mask_mode=mask_mode,
            layout_q_descale=query_scale_layout,
            layout_kv=self.qfa_kv_layout,
        )
        cache = self._qfa_step_cache(attn_metadata)
        plan_key = (
            MXFP4_STATIC_QUANT_MODE,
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
        key, value, key_scale = kv_cache
        attn_output, _ = flashinfer.quant_flash_attn(
            _nd_query_bytes(quant_query.view(self.qfa_data_dtype)),
            key.view(self.qfa_data_dtype),
            value.view(self.qfa_data_dtype),
            _nd_query_bytes(query_scale.view(torch.float8_e8m0fnu)),
            key_scale.view(torch.float8_e8m0fnu),
            static_v_descale,
            block_table=attn_metadata.block_tables,
            attn_mask=None if mask_mode == QFA_MASK_MODE_NO_MASK else self._qfa_int8_mask(attn_metadata),
            metadata=cache[plan_key],
            softmax_scale=self.scale,
            quant_schema=C4_QUANT_SCHEMA,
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
        if kv_cache is None or len(kv_cache) != 3:
            raise ValueError("MXFP4 requires three cache views: K, K scale and V")
        # QFA and both writers take K, V, K scale in operator argument order.
        key_cache, key_scale_cache, value_cache = kv_cache
        kv_cache = (key_cache, value_cache, key_scale_cache)
        if self.kv_sharing_target_layer_name is not None:
            raise ValueError("MXFP4 static V scales do not support cross-layer KV sharing")
        v_rotation_t = getattr(layer, "_mxfp_v_rotation_t", None)
        self._begin_qfa_layer(attn_metadata)
        count = attn_metadata.num_actual_tokens
        query = query[:count]
        own_kv = key is not None and value is not None
        slots = attn_metadata.slot_mapping[:count] if own_kv else None
        kv_layout = self.qfa_kv_layout
        page_axis = MXFP4_CACHE_PAGE_AXES[kv_layout]
        direct_cache = (
            own_kv
            and count > 0
            and self.use_tilelang_qkv
            and slots.is_contiguous()
            and self.head_size in C4_HEAD_SIZES
            and kv_cache[0].shape[page_axis] in MXFP4_CUBE_PAGE_SIZES
        )
        query_scale_layout = None
        if direct_cache:
            from vllm_ascend.ops.tilelang.qkv_rotate_quant_cache import qkv_rotate_quant_cache

            logger.info_once("Running tilelang qkv_rotate_quant_cache for MXFP4 attention.")
            query_scale_layout = self._qfa_query_scale_layout(self.num_heads, attn_metadata.max_query_len or count)
            q, qs = qkv_rotate_quant_cache(
                query,
                key[:count],
                value[:count],
                layer._mxfp_qk_rotation_t,
                layer.v_cache_scale_float_reciprocal,
                slots,
                *kv_cache,
                query_scale_layout == QFA_LAYOUT_N2TGD,
                kv_layout,
                v_rotation_t=v_rotation_t,
            )
        else:
            qk_rotation = getattr(layer, "_mxfp_qk_rotation", None)
            if qk_rotation is not None:
                query = _rotate_c4_heads(query, qk_rotation)
            q, qs = torch_npu.npu_dynamic_mx_quant(query, dst_type=torch_npu.float4_e2m1fn_x2, **_C4_QK_QUANT_OPTIONS)
            if own_kv:
                from vllm_ascend.ops.triton.mxfp4_cache import write_mxfp4_cache

                key, value = key[:count], value[:count]
                if qk_rotation is not None:
                    key = _rotate_c4_heads(key, qk_rotation)
                if v_rotation_t is not None:
                    value = _rotate_c4_heads(value, layer._mxfp_v_rotation)
                k, ks = torch_npu.npu_dynamic_mx_quant(key, dst_type=torch_npu.float4_e2m1fn_x2, **_C4_QK_QUANT_OPTIONS)
                write_mxfp4_cache(
                    k, value, ks, layer.v_cache_scale_float_reciprocal, kv_cache, slots, kv_layout=kv_layout
                )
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
            static_v_descale=layer._mxfp_static_v_descale,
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
