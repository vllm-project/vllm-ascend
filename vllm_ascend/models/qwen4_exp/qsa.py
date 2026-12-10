# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ascend QSA owner for Qwen3.8-Flash-Next with unified C8 format dispatch."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias, cast

import torch
from vllm.config import VllmConfig
from vllm.config.vllm import get_current_vllm_config_or_none
from vllm.distributed import (
    get_pcp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.forward_context import get_forward_context
from vllm.logger import logger

# Upstream model and QSA import each other; initialize the model first when
# this submodule is imported directly, independently of lazy package exports.
from vllm.models.qwen4_exp.amd import model as _upstream_model  # noqa: F401
from vllm.models.qwen4_exp.amd import qsa as upstream_qsa
from vllm.utils.torch_utils import (
    canonicalize_singleton_dim_strides,
    get_dtype_size,
)
from vllm.v1.attention.backend import AttentionBackend, AttentionCGSupport, AttentionImplBase, CommonAttentionMetadata
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec, MLAAttentionSpec, SparseCacheRole
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.attention.attention_c8_mxfp import fill_mxfp_v_scale_cache
from vllm_ascend.attention.context_parallel.sfa_dcp_utils import get_sfa_pcp_global_metadata
from vllm_ascend.attention.utils import (
    maybe_save_kv_layer_to_connector,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import attention_transfer_window
from vllm_ascend.distributed.utils import all_gather_async
from vllm_ascend.ops.triton.linearnorm import qsa_rmsnorm_mrope as _qsa_rmsnorm_mrope  # noqa: F401
from vllm_ascend.ops.triton.qwen4_exp.c8 import store_qsa_c8_kv_rows, store_qsa_c8_rows
from vllm_ascend.ops.triton.qwen4_exp.qsa import (
    can_fuse_qsa_compress_norm_store,
    qsa_compress_groups_with_ratio,
    qsa_store_cache_rows,
    store_qsa_mxfp8_kv,
)
from vllm_ascend.ops.triton.qwen4_exp.union_cache import materialize_prepared_pages
from vllm_ascend.quantization.methods.kv_cache.mxfp_c8 import _quant_weight_loader, normalize_mxfp_v_scale

from .attention_dispatch import QSARequestPlan, build_qsa_request_plan, dispatch_qsa_attention
from .c8_formats import (
    INT8_C8_SCALE_BYTES,
    QSAIndexerFormat,
    QSAInt8C8Spec,
    QSAKVCacheFormat,
    QSAMXFP8Spec,
    QSAStaticInt8VParameters,
    layer_kv_format,
    resolve_qsa_indexer_format,
    resolve_qsa_kv_cache_format,
    uses_qsa_int8_c8_target_layers,
    validate_qsa_format_hardware_support,
)
from .cache_config import is_qsa_hisparse_enabled
from .gbsa import (
    C8_PROBABILITY_QUANT_SCALE,
    GBSA_PAGE_SIZE,
    MXFP8_HEAD_DIM,
    qsa_gbsa_attention,
    qsa_int8_c8_attention,
    resolve_qsa_kv_layout,
)
from .lightning_indexer import (
    QSAIndexerMetadataProtocol,
    indexer_cache_views,
    qsa_select_paged_tokens_lightning_v2,
    quantize_indexer_rows,
)
from .topk_buffer import share_topk_buffer
from .union_layout import UnionPageLayout, active_superset_page_bounds, fits_dense_page_budget, prepare_union_layout

if TYPE_CHECKING:
    import vllm.models.qwen4_exp.amd.qsa_indexer as upstream_indexer
    import vllm.models.qwen4_exp.common.qsa_indexer as qsa_indexer
    from vllm.models.qwen4_exp.common.qsa import Qwen4ExpQSAMetadata
    from vllm.models.qwen4_exp.common.qsa_indexer import (
        QSAIndexerBackend,
        QSAIndexerMetadataBuilder,
        QSARawKeyCache,
    )
    from vllm.v1.hisparse.runtime import HiSparseCacheHandle

    from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext

    class _PCPQSAIndexerMetadata(QSAIndexerMetadataProtocol, Protocol):
        write_metadata: QSAIndexerMetadataProtocol

else:
    import vllm.models.qwen4_exp.amd.qsa_indexer as upstream_indexer  # type: ignore[import-not-found]
    import vllm.models.qwen4_exp.common.qsa_indexer as qsa_indexer  # type: ignore[import-not-found]

    QSAIndexerBackend = qsa_indexer.QSAIndexerBackend
    QSAIndexerMetadataBuilder = qsa_indexer.QSAIndexerMetadataBuilder
    QSARawKeyCache = qsa_indexer.QSARawKeyCache

try:
    import torch_npu
except ImportError:  # pragma: no cover - CPU-only import environments
    torch_npu = None

# The upstream backend class is renamed per tree; the class definition below
# carries the resulting valid-type/misc ignores.
UpstreamQSABackend = upstream_qsa.Qwen4ExpQSABackend  # type: ignore[attr-defined]

QSA_INDEXER_KERNEL_BLOCK_SIZE = 512
# Single-request TND grouped-query tiling bounds for A2/A3 CANN INT8 GBSA (`quant_mode=7`).
# Below 512 query tokens per-row GBSA dispatch avoids grouped-tiling overhead; above
# 10,240 KV tokens the prefill-only producer runs Union BF16 pages (or per-row fallback).
_INT8_C8_GROUPED_PREFILL_MIN_TOKENS = 512
_INT8_C8_GROUPED_PREFILL_MAX_KV_LEN = 10240
QSAKVCache: TypeAlias = tuple[torch.Tensor, ...]


def int8_c8_prefill_kv_length(
    request_plan: QSARequestPlan | None,
    tokens: int,
    lengths_cpu: torch.Tensor | None,
) -> int | None:
    """Return grouped KV upper bound for A2/A3 single-request INT8 prefill chunks, or None."""
    if (
        request_plan is None
        or request_plan.decode_spans
        or len(request_plan.requests) != 1
        or not (_INT8_C8_GROUPED_PREFILL_MIN_TOKENS <= tokens <= _INT8_C8_GROUPED_PREFILL_MAX_KV_LEN)
        or lengths_cpu is None
        or lengths_cpu.numel() < 1
    ):
        return None
    kv_len = int(lengths_cpu[0].item())
    return kv_len if tokens <= kv_len <= _INT8_C8_GROUPED_PREFILL_MAX_KV_LEN else None


def _gather_pcp_cache_rows(
    rows: torch.Tensor, pcp_context: "AscendPCPAttentionContext", num_write_tokens: int
) -> torch.Tensor:
    if rows.shape[0] != pcp_context.local_num_tokens:
        raise ValueError("QSA PCP cache input must include the rank-local padding")
    gathered, _ = all_gather_async(rows.contiguous(), get_pcp_group(), async_op=False)
    return gathered.index_select(0, pcp_context.hidden_restore_idx[:num_write_tokens])


def _store_qsa_cache_rows(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
    *,
    is_hnd: bool = False,
) -> None:
    """Store rows with the fused kernel without compacting a strided cache."""
    flat_slots = slot_mapping.reshape(-1)
    # Quantized values are already encoded; copy bytes so the Triton store
    # never casts padding literals to an unsupported FP8 arithmetic type.
    if cache.dtype == torch.float8_e4m3fn:
        cache = cache.view(torch.uint8)
        rows = rows.view(torch.uint8)
    qsa_store_cache_rows(cache, flat_slots, rows, is_hnd=is_hnd)


def _qsa_cache_is_bound(kv_cache: QSAKVCache) -> bool:
    return isinstance(kv_cache, tuple) and all(cache.numel() for cache in kv_cache)


def apply_qsa_rope(
    rotary_emb: torch.nn.Module,
    positions: torch.Tensor,
    tensor: torch.Tensor,
) -> torch.Tensor:
    """Apply RoPE using the QSA head width rather than the main Q/K width."""
    rotary_dim = int(rotary_emb.rotary_dim)
    cache = rotary_emb._match_cos_sin_cache_dtype(tensor)  # noqa: SLF001
    sections = list(getattr(rotary_emb, "mrope_section", None) or ())
    # Keep the materialized normalization/RoPE boundary portable on Ascend.
    # The CUDA/ROCm variants use a Triton MRoPE gather here; advanced indexing
    # has identical semantics and is graph-capturable by the NPU backend.
    safe_positions = positions.clamp(0, cache.shape[0] - 1).contiguous()
    cos_sin = cache[safe_positions]
    cos, sin = cos_sin.chunk(2, dim=-1)

    if positions.ndim == 2:
        if getattr(rotary_emb, "mrope_interleaved", False):
            merged_cos = cos[0].clone()
            merged_sin = sin[0].clone()
            merged_cos[..., 1 : sections[1] * 3 : 3] = cos[1, ..., 1 : sections[1] * 3 : 3]
            merged_cos[..., 2 : sections[2] * 3 : 3] = cos[2, ..., 2 : sections[2] * 3 : 3]
            merged_sin[..., 1 : sections[1] * 3 : 3] = sin[1, ..., 1 : sections[1] * 3 : 3]
            merged_sin[..., 2 : sections[2] * 3 : 3] = sin[2, ..., 2 : sections[2] * 3 : 3]
            cos, sin = merged_cos, merged_sin
        else:
            cos = torch.cat(
                [part[i] for i, part in enumerate(cos.split(sections, dim=-1))],
                dim=-1,
            )
            sin = torch.cat(
                [part[i] for i, part in enumerate(sin.split(sections, dim=-1))],
                dim=-1,
            )

    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    rotary = tensor[..., :rotary_dim]
    if getattr(rotary_emb, "is_neox_style", False):
        first, second = rotary.chunk(2, dim=-1)
        rotated = torch.cat(
            (first * cos - second * sin, second * cos + first * sin),
            dim=-1,
        )
    else:
        even = rotary[..., ::2]
        odd = rotary[..., 1::2]
        rotated = torch.stack(
            (even * cos - odd * sin, odd * cos + even * sin),
            dim=-1,
        ).flatten(-2)
    return torch.cat((rotated, tensor[..., rotary_dim:]), dim=-1)


class AscendQSAIndexer(upstream_indexer.QSAIndexer):
    """QSA indexer using NPU-compatible cache, RoPE and top-k operators."""

    if TYPE_CHECKING:
        raw_key_cache: QSARawKeyCache
        compressed_key_cache: qsa_indexer.QSACompressedKeyCache

    def configure_cache_format(self, indexer_format: QSAIndexerFormat) -> None:
        """Apply the format resolved by the owning QSA layer before cache planning."""
        self.qsa_indexer_format = indexer_format
        if indexer_format is QSAIndexerFormat.FP8_E4M3:
            self.compressed_key_cache.dtype = torch.uint8
            self.compressed_key_cache.head_size = self.index_head_dim + get_dtype_size(torch.float32)
        elif indexer_format is QSAIndexerFormat.INT8_DYNAMIC:
            if self.index_head_dim != 128 or not 0 < self.index_n_heads <= 64:
                raise ValueError("QSA INT8 indexer requires head_dim=128 and 1..64 query heads")
            self.compressed_key_cache.dtype = torch.int8
            self.compressed_key_cache.head_size = self.index_head_dim + INT8_C8_SCALE_BYTES
            self.indexer_dtype = torch.bfloat16
            # Upstream's fused pre-indexer writes BF16 compressed keys directly and
            # does not emit packed INT8 codes + FP16 scales into [P, 32, 1, 132] pages.
            # TODO(qwen4_exp): re-enable once the fused pre-indexer kernel supports INT8 C8 pages.
            self.use_fused_pre_indexer = False

    def configure_pcp_cache_backends(self, vllm_config: VllmConfig) -> None:
        # Only the cache owners need new backends. Keep upstream's indexer
        # projection, cache dtype and ring configuration.
        raw = self.raw_key_cache
        compressed = self.compressed_key_cache
        static_context = vllm_config.compilation_config.static_forward_context
        del static_context[raw.prefix], static_context[compressed.prefix]
        self.raw_key_cache = AscendPCPQSARawKeyCache(
            vllm_config=vllm_config,
            head_size=raw.key_head_size,
            dtype=raw.dtype,
            cache_rope_positions=raw.cache_rope_positions,
            cache_config=raw.cache_config,
            prefix=raw.prefix,
            compress_ratio=raw.compress_ratio,
        )
        self.compressed_key_cache = AscendPCPQSACompressedKeyCache(
            vllm_config=vllm_config,
            head_size=compressed.head_size,
            dtype=compressed.dtype,
            cache_config=compressed.cache_config,
            prefix=compressed.prefix,
            compress_ratio=compressed.compress_ratio,
        )

    def _metadata(
        self,
    ) -> tuple[QSAIndexerMetadataProtocol, QSAIndexerMetadataProtocol] | None:
        """Read paired QSA metadata without a graph-breaking host sync."""
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            return None
        raw = cast(QSAIndexerMetadataProtocol, metadata[self.raw_key_cache.prefix])
        compressed = cast(
            QSAIndexerMetadataProtocol,
            metadata[self.compressed_key_cache.prefix],
        )
        if raw.num_actual_tokens != compressed.num_actual_tokens:
            raise RuntimeError("QSA side-cache metadata token counts disagree")
        return raw, compressed

    def _fused_norm_rope_eligible(
        self,
        tensor: torch.Tensor,
        positions: torch.Tensor,
        compressed_cache: torch.Tensor | None = None,
    ) -> bool:
        if compressed_cache is not None:
            tensor_eligible = can_fuse_qsa_compress_norm_store(tensor, self.k_layernorm.weight, compressed_cache)
        else:
            tensor_eligible = (
                tensor.dtype == torch.bfloat16
                and tensor.ndim == 3
                and tensor.shape[-1] == 128
                and self.k_layernorm.weight.dtype == tensor.dtype
            )
        return bool(
            tensor_eligible
            and self.index_head_dim == 128
            and getattr(self.rotary_emb, "rotary_dim", None) == 64
            and getattr(self.rotary_emb, "is_neox_style", False)
            and (
                positions.ndim == 1
                or (
                    positions.ndim == 2
                    and positions.shape[0] == 3
                    and getattr(self.rotary_emb, "mrope_interleaved", False)
                    and list(getattr(self.rotary_emb, "mrope_section", None) or ()) == [11, 11, 10]
                )
            )
        )

    def _fused_norm_rope(
        self,
        tensor: torch.Tensor,
        norm: torch.nn.Module,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        logger.info_once("QSA indexer is using fused RMSNorm + MRoPE.")
        cache = self.rotary_emb._match_cos_sin_cache_dtype(tensor)  # noqa: SLF001
        return torch.ops.vllm.triton_qsa_rmsnorm_mrope(
            tensor=tensor,
            weight=norm.weight,
            cos_sin=cache,
            positions=positions,
            eps=norm.variance_epsilon,
            mrope_section=list(self.rotary_emb.mrope_section) if positions.ndim == 2 else [],
            rope_dim=self.rotary_emb.rotary_dim,
        )

    def normalize_compressed_keys(
        self,
        pooled: torch.Tensor,
        first_positions: torch.Tensor,
    ) -> torch.Tensor:
        """Normalize and rotate compressed Indexer keys."""
        original_pooled = pooled
        original_positions = first_positions
        if getattr(self.rotary_emb, "mrope_section", None):
            first_positions = first_positions.transpose(0, 1)
        else:
            first_positions = first_positions[:, 0]
        pooled = pooled.reshape(-1, 1, self.index_head_dim)
        if not self._fused_norm_rope_eligible(pooled, first_positions):
            return super().normalize_compressed_keys(
                original_pooled,
                original_positions,
            )
        return self._fused_norm_rope(
            pooled,
            self.k_layernorm,
            first_positions,
        )

    def forward(  # type: ignore[misc, override]
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        out: torch.Tensor | None = None,
        *,
        attn: object,
        qkv: torch.Tensor | None = None,
        slot_mapping: torch.Tensor | None = None,
        gate_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Run separate Ascend preparation with main's packed-input ABI."""
        del attn, qkv, slot_mapping, gate_out
        metadata = self._metadata()
        if metadata is None:
            if self.skip_topk and out is not None:
                return out, None
            if out is not None:
                out.fill_(-1)
                return out, None
            return torch.full(
                (hidden_states.shape[0], self.output_width),
                -1,
                dtype=torch.int32,
                device=hidden_states.device,
            ), None

        raw_metadata, compressed_metadata = metadata
        num_tokens = raw_metadata.num_actual_tokens
        pcp_active = getattr(raw_metadata, "pcp_context", None) is not None
        if not pcp_active:
            hidden_states = hidden_states[:num_tokens]
            positions = positions[..., :num_tokens]
        query, token_k = self.project_qk(hidden_states, positions)
        self._update_and_compress(
            token_k,
            positions,
            raw_metadata,
            compressed_metadata,
        )

        if self.skip_topk:
            if out is None:
                raise RuntimeError("QSA top-k reuse requires an output buffer")
            return out, None
        return self._select(query[:num_tokens] if pcp_active else query, compressed_metadata, out), None

    def project_qk(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        qk, _ = self.index_qk_proj(hidden_states)
        q_raw, token_k = qk.split(
            (
                self.index_n_heads * self.index_head_dim,
                self.index_kv_heads * self.index_head_dim,
            ),
            dim=-1,
        )
        q = q_raw.reshape(-1, self.index_n_heads, self.index_head_dim)
        if not self._fused_norm_rope_eligible(q, positions):
            return super().project_qk(hidden_states, positions)
        q = self._fused_norm_rope(q, self.q_layernorm, positions)
        return q, token_k.reshape(-1, 1, self.index_head_dim)

    def _update_and_compress(
        self,
        token_k: torch.Tensor,
        positions: torch.Tensor,
        raw_metadata: QSAIndexerMetadataProtocol,
        compressed_metadata: QSAIndexerMetadataProtocol,
    ) -> None:
        pcp_context = getattr(raw_metadata, "pcp_context", None)
        if pcp_context is not None:
            if TYPE_CHECKING:
                raw_metadata = cast(_PCPQSAIndexerMetadata, raw_metadata)
                compressed_metadata = cast(_PCPQSAIndexerMetadata, compressed_metadata)
            raw_metadata = raw_metadata.write_metadata
            compressed_metadata = compressed_metadata.write_metadata
            num_write_tokens = raw_metadata.num_actual_tokens
            token_k = _gather_pcp_cache_rows(token_k, pcp_context, num_write_tokens)
            if self.raw_key_cache.rope_position_cache is not None:
                gathered_positions = _gather_pcp_cache_rows(positions.movedim(-1, 0), pcp_context, num_write_tokens)
                positions = gathered_positions.movedim(0, -1)
        num_tokens = raw_metadata.num_actual_tokens
        raw_key_cache = self.raw_key_cache.key_cache
        rope_position_cache = self.raw_key_cache.rope_position_cache
        if rope_position_cache is None:
            position_rows = raw_metadata.logical_positions.view(-1, 1, 1).expand(-1, 1, 3)
        else:
            position_rows = qsa_indexer.canonical_qsa_rope_positions(positions)[:num_tokens].to(
                device=raw_key_cache.device
            )
        compressed_cache = self.compressed_key_cache.kv_cache
        fp8_quantized = isinstance(compressed_cache, tuple) or compressed_cache.dtype == torch.uint8
        int8_quantized = not fp8_quantized and compressed_cache.dtype == torch.int8
        if not fp8_quantized and self._fused_norm_rope_eligible(token_k, positions, compressed_cache):
            rotary_cache = self.rotary_emb._match_cos_sin_cache_dtype(token_k)  # noqa: SLF001
            qsa_compress_groups_with_ratio(
                token_k[:num_tokens],
                position_rows,
                raw_key_cache,
                raw_metadata.block_table,
                raw_metadata.token_to_req,
                raw_metadata.query_start_loc,
                raw_metadata.logical_positions,
                compressed_metadata.slot_mapping,
                self.compress_ratio,
                rope_position_cache,
                norm_weight=self.k_layernorm.weight,
                rotary_cache=rotary_cache,
                compressed_cache=compressed_cache,
                norm_eps=self.k_layernorm.variance_epsilon,
            )
        else:
            result = qsa_compress_groups_with_ratio(
                token_k[:num_tokens],
                position_rows,
                raw_key_cache,
                raw_metadata.block_table,
                raw_metadata.token_to_req,
                raw_metadata.query_start_loc,
                raw_metadata.logical_positions,
                compressed_metadata.slot_mapping,
                self.compress_ratio,
                rope_position_cache,
            )
            assert result is not None
            pooled, first_positions = result
            normalized = self.normalize_compressed_keys(
                pooled,
                first_positions,
            )
            if fp8_quantized:
                keys, scales = indexer_cache_views(compressed_cache)
                key_rows, scale_rows = quantize_indexer_rows(normalized)
                _store_qsa_cache_rows(keys, compressed_metadata.slot_mapping, key_rows)
                _store_qsa_cache_rows(scales.unsqueeze(-1), compressed_metadata.slot_mapping, scale_rows)
            elif int8_quantized:
                store_qsa_c8_rows(compressed_cache, compressed_metadata.slot_mapping, normalized)
            else:
                _store_qsa_cache_rows(compressed_cache, compressed_metadata.slot_mapping, normalized)
        # Keep ring writes after the fused launch: other rows can still read
        # the previous ring contents while producing compressed groups.
        _store_qsa_cache_rows(raw_key_cache, raw_metadata.slot_mapping, token_k[:num_tokens])
        if rope_position_cache is not None:
            _store_qsa_cache_rows(
                rope_position_cache,
                raw_metadata.slot_mapping,
                position_rows,
            )

    def _select(
        self,
        query: torch.Tensor,
        metadata: QSAIndexerMetadataProtocol,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        keys = self.compressed_key_cache.kv_cache
        indexer_format = getattr(self, "qsa_indexer_format", None)
        if indexer_format is None:
            selected = qsa_select_paged_tokens_lightning_v2(
                query,
                keys,
                metadata,
                self.token_topk,
                self.compress_ratio,
                out,
            )
        else:
            selected = qsa_select_paged_tokens_lightning_v2(
                query,
                keys,
                metadata,
                self.token_topk,
                self.compress_ratio,
                out,
                indexer_format=indexer_format,
            )
        if isinstance(keys, tuple) or keys.dtype == torch.uint8:
            logger.info_once("QSA QuantLightningIndexerV2 executed: FP8 E4M3, per-token FP32 scale, mode 1.")
        return selected


def _compact_qsa_indices(layer, num_tokens: int) -> torch.Tensor:
    ratio = layer.indexer.compress_ratio
    width = layer.indexer.token_topk // ratio + ratio - 1
    return layer.topk_indices_buffer[:num_tokens, :width]


def _prepare_step_union_layout(
    metadata,
    num_pages: int,
    indices: torch.Tensor,
    positions: torch.Tensor,
    lengths: torch.Tensor,
    token_to_req: torch.Tensor,
) -> UnionPageLayout:
    """Use identical page bounds and cache keys for metadata priming and forward."""
    rows = metadata.num_actual_tokens
    return prepare_union_layout(
        num_pages,
        metadata.slot_mapping,
        indices,
        positions[:rows],
        lengths,
        token_to_req[:rows],
        metadata.block_table,
        metadata.qsa_request_plan,
        getattr(metadata, "qsa_dense_page_layouts", None),
        step_layouts=getattr(metadata, "qsa_step_union_layouts", None),
        packed_prefill=getattr(metadata, "qsa_packed_prefill", False),
        single_seq_len_bound=getattr(metadata, "qsa_single_seq_len_bound", None),
        active_table_cols=getattr(metadata, "qsa_step_union_active_cols", 0),
        superset_page_budget_ok=getattr(metadata, "qsa_step_union_superset_ok", False),
    )


class AscendQSAImpl(AttentionImplBase[Any]):
    """Minimal QSA attention implementation independent of FlashAttention."""

    supports_dcp = False
    supports_pcp = False

    def __init__(  # type: ignore[misc]
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        kv_cache_dtype: str,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.attn_type = None
        self.alibi_slopes = None
        self.sinks = None
        self.sliding_window = (-1, -1)
        self.supports_quant_query_input = False

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: QSAKVCache,
        slot_mapping: torch.Tensor,
    ) -> None:
        key_cache, value_cache = kv_cache[:2]
        kv_format = layer_kv_format(layer, getattr(self, "kv_cache_dtype", "auto"))
        if kv_format is QSAKVCacheFormat.MXFP8_C8:
            key, key_scale = torch_npu.npu_dynamic_mx_quant(key.contiguous(), dst_type=torch.float8_e4m3fn)
            value = torch_npu.npu_quantize(
                value.flatten(1), layer.v_cache_scale_reciprocal, None, torch.float8_e4m3fn, -1, False
            ).view_as(value)
            key_scale = key_scale.view(torch.uint8).flatten(-2)
            store_qsa_mxfp8_kv(key, value, key_scale, key_cache, value_cache, kv_cache[2], slot_mapping)
            return
        if kv_format is QSAKVCacheFormat.INT8_C8:
            if len(kv_cache) != 3:
                raise ValueError("QSA INT8 C8 cache requires K, V and K scales")
            store_qsa_c8_kv_rows(key_cache, value_cache, kv_cache[2], slot_mapping, key, value, layer.fa_v.scale)
            return
        is_hnd = resolve_qsa_kv_layout(key_cache)[1] == "PA_BNBD"
        _store_qsa_cache_rows(key_cache, slot_mapping, key, is_hnd=is_hnd)
        _store_qsa_cache_rows(value_cache, slot_mapping, value, is_hnd=is_hnd)

    def forward(  # type: ignore[misc]
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache: QSAKVCache,
        attn_metadata: "Qwen4ExpQSAMetadata",
        output: torch.Tensor,
        *,
        token_to_req: torch.Tensor,
        logical_positions: torch.Tensor | None = None,
        seq_lens: torch.Tensor | None = None,
        current_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if logical_positions is None or seq_lens is None:
            raise NotImplementedError(
                "Ascend QSA GBSA attention needs the indexer metadata; call it through AscendQwen4ExpQSAAttention."
            )
        return self._dispatch_qsa(
            layer,
            query,
            kv_cache,
            attn_metadata,
            output,
            token_to_req,
            logical_positions,
            seq_lens,
            current_kv,
        )

    def _dispatch_qsa(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache: QSAKVCache,
        attn_metadata: "Qwen4ExpQSAMetadata",
        output: torch.Tensor,
        token_to_req: torch.Tensor,
        logical_positions: torch.Tensor,
        seq_lens: torch.Tensor,
        current_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Run Union for planned prefill batches and format-specific GBSA otherwise."""
        num_tokens = attn_metadata.num_actual_tokens
        output.zero_()
        if num_tokens == 0:
            return output
        compact_indices = _compact_qsa_indices(layer, num_tokens)
        key_cache, value_cache = kv_cache[:2]
        key_cache = canonicalize_singleton_dim_strides(key_cache)
        value_cache = canonicalize_singleton_dim_strides(value_cache)
        request_plan = getattr(attn_metadata, "qsa_request_plan", None)
        kv_format = layer_kv_format(layer, getattr(self, "kv_cache_dtype", "auto"))

        if request_plan is not None:
            table = attn_metadata.block_table
            if kv_format in (QSAKVCacheFormat.MXFP8_C8, QSAKVCacheFormat.INT8_C8):
                if current_kv is None:
                    raise ValueError("C8 Union prefill requires current K/V")
                layout = _prepare_step_union_layout(
                    attn_metadata, kv_cache[0].shape[0], compact_indices, logical_positions, seq_lens, token_to_req
                )
                table, request_plan = layout.block_table, layout.request_plan
                v_scale = layer.fa_v.scale if kv_format is QSAKVCacheFormat.INT8_C8 else None
                key_cache, value_cache = materialize_prepared_pages(
                    kv_cache,
                    current_kv,
                    layout.pages,
                    layout.current_destinations,
                    v_scale=v_scale,
                    restore_indices=layout.restore_indices,
                )
                logger.info_once("QSA Union prefill uses step-local BF16 pages from the C8 cache.")
            return dispatch_qsa_attention(
                query[:num_tokens],
                key_cache,
                value_cache,
                compact_indices,
                table,
                token_to_req[:num_tokens],
                logical_positions[:num_tokens],
                seq_lens,
                output[:num_tokens],
                request_plan,
            )

        if kv_format is QSAKVCacheFormat.INT8_C8:
            if len(kv_cache) != 3:
                raise ValueError("QSA INT8 C8 cache requires K, V and K scales")
            return qsa_int8_c8_attention(
                query[:num_tokens],
                key_cache,
                value_cache,
                compact_indices,
                attn_metadata.block_table,
                token_to_req[:num_tokens],
                logical_positions[:num_tokens],
                seq_lens,
                output[:num_tokens],
                layer.fa_v.scale,
                layer.c8_p_scale,
                key_scales=kv_cache[2],
                prefill_kv_length=getattr(attn_metadata, "c8_prefill_kv_length", None),
                layer=layer,
                attn_metadata=attn_metadata,
            )
        scales: dict[str, torch.Tensor] = {}
        query = query[:num_tokens]
        if kv_format is QSAKVCacheFormat.MXFP8_C8:
            # Idle ranks need the downstream MoE collectives, but consume no
            # attention result. Never specialize a reusable graph to dummy data.
            if getattr(attn_metadata, "qsa_idle_eager", False):
                return output
            query, q_scale = torch_npu.npu_dynamic_mx_quant(query.contiguous(), dst_type=torch.float8_e4m3fn)
            scales = dict(
                q_scale=q_scale.view(torch.float8_e8m0fnu),
                k_scale=kv_cache[2].view(torch.float8_e8m0fnu).unflatten(-1, (self.head_size // 64, 2)),
                v_scale=kv_cache[3].view(torch.float8_e8m0fnu).unflatten(-1, (self.head_size, 2)),
            )
        cu_q = getattr(attn_metadata, "qsa_request_cu_q", None)
        # A draft step can reuse earlier top-k indices while its positions advance.
        # Preserve the saved residual visibility with the per-row kernel output.
        reuse_selection = getattr(layer.indexer, "skip_topk", False)
        saved_row_lengths = (
            bool(scales)
            and reuse_selection
            and (attn_metadata.max_query_len == 1 and query.shape[0] == attn_metadata.block_table.shape[0])
        )
        if saved_row_lengths:
            cu_q = torch.arange(query.shape[0] + 1, device=query.device, dtype=torch.int64)
        elif reuse_selection:
            cu_q = None
        if not scales:
            logger.info_once("QSA attention is using the CANN GBSA backend.")
        extra_kwargs: dict[str, Any] = {}
        if cu_q is not None:
            extra_kwargs["query_start_loc"] = cu_q
            extra_kwargs["max_query_len"] = max(attn_metadata.max_query_len, 1)
        if saved_row_lengths:
            extra_kwargs["saved_row_lengths"] = True
        prepared_meta = (
            None
            if reuse_selection
            else getattr(
                attn_metadata,
                "qsa_mxfp8_gbsa_metadata" if scales else "qsa_gbsa_metadata",
                None,
            )
        )
        if prepared_meta is not None:
            extra_kwargs["prepared_metadata"] = prepared_meta
        result = qsa_gbsa_attention(
            query,
            key_cache,
            value_cache,
            compact_indices,
            attn_metadata.block_table,
            token_to_req[:num_tokens],
            logical_positions[:num_tokens],
            seq_lens,
            output[:num_tokens],
            **extra_kwargs,
            **scales,
        )
        if getattr(attn_metadata, "pcp_full_graph", False):
            result.masked_fill_(logical_positions[:num_tokens, None, None] < 0, 0)
        if scales and getattr(layer, "is_mtp_qsa", False):
            logger.info_once("MTP QSA executed ordinary GBSA with MXFP8 KV, mode 6.")
        return result

    @staticmethod
    def update_graph_params(
        update_stream,
        forward_context,
        num_tokens,
        vllm_config,
        speculative_config=None,
        draft_attn_metadatas=None,
    ):
        """QSA replay parameters live in persistent buffers; nothing to rebind."""


_qsa_full_graph_replay = ContextVar("qsa_full_graph_replay", default=False)


@contextmanager
def qsa_metadata_build_scope(*, full_graph: bool) -> Iterator[None]:
    """Expose the Qwen model state's replay mode during the parent metadata build."""
    token = _qsa_full_graph_replay.set(full_graph)
    try:
        yield
    finally:
        _qsa_full_graph_replay.reset(token)


class AscendQSAMetadataBuilder(upstream_qsa.Qwen4ExpQSAMetadataBuilder):
    # A replacement table invalidates the Union plan and its physical page IDs.
    supports_update_block_table = False

    # FULL_DECODE_ONLY captures the standard GBSA path.
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH

    def uses_c8_cache(self) -> bool:
        return isinstance(self.kv_cache_spec, (QSAMXFP8Spec, QSAInt8C8Spec))

    def uses_prefill_union(self) -> bool:
        if not self.uses_c8_cache():
            return False
        transfer = self.vllm_config.kv_transfer_config
        return transfer is not None and transfer.is_kv_producer and not transfer.is_kv_consumer

    def prepare_step_metadata(
        self,
        attn_metadata: dict[str, Any],
        layer_names: list[str],
        rows: int,
        prepared_metadata_ids: set[int],
    ) -> None:
        """Prepare shared QSA inputs after all cache metadata has been built."""
        from vllm_ascend.models.qwen4_exp.attention_dispatch import prepare_qsa_union_batches
        from vllm_ascend.ops.triton.qwen4_exp.prepare_qsa_visible_lengths_triton import prepare_qsa_visible_lengths

        if not layer_names:
            return
        main_metadata = attn_metadata.get(layer_names[0])
        if main_metadata is None:
            return
        request_plan = getattr(main_metadata, "qsa_request_plan", None)
        if request_plan is None:
            return
        layer = self.vllm_config.compilation_config.static_forward_context.get(layer_names[0])
        if not hasattr(layer, "indexer"):
            return
        compressed_metadata = attn_metadata.get(layer.indexer.compressed_key_cache.prefix)
        if compressed_metadata is None:
            return
        if id(main_metadata) in prepared_metadata_ids:
            return
        device = compressed_metadata.seq_lens.device
        max_tokens = self.vllm_config.scheduler_config.max_num_batched_tokens
        signature = (device, max_tokens)
        buffer_cache = getattr(self, "_qsa_visible_length_buffers", None)
        if buffer_cache is None:
            buffer_cache = {}
            self._qsa_visible_length_buffers = buffer_cache
        visible_lengths = buffer_cache.get(signature)
        if visible_lengths is None:
            visible_lengths = torch.empty(max_tokens, dtype=torch.int32, device=device)
            buffer_cache[signature] = visible_lengths

        prepare_qsa_visible_lengths(
            compressed_metadata.logical_positions,
            compressed_metadata.seq_lens,
            compressed_metadata.token_to_req,
            visible_lengths,
            rows,
        )
        main_metadata.qsa_request_plan = prepare_qsa_union_batches(
            request_plan,
            visible_lengths,
            compressed_metadata.seq_lens,
            main_metadata.block_table,
        )
        self._prepare_request_layout(layer, main_metadata, attn_metadata)
        prepared_metadata_ids.add(id(main_metadata))

    @staticmethod
    def _prepare_request_layout(layer, metadata, attn_metadata) -> None:
        """Prime the dispatch cache only when indices are irrelevant to page selection."""
        from vllm_ascend.ops.triton.qwen4_exp.union_cache import uses_request_superset_pages

        dense = getattr(metadata, "qsa_dense_page_layouts", None)
        step = getattr(metadata, "qsa_step_union_layouts", None)
        cols = getattr(metadata, "qsa_step_union_active_cols", 0)
        if not cols or (dense is None and step is None):
            return
        cache = getattr(layer, "kv_cache", None)
        if cache is None or not _qsa_cache_is_bound(cache) or not cache:
            return
        # Match the raw indexer lengths used by _run_qsa, including their storage identity.
        side = attn_metadata.get(layer.indexer.raw_key_cache.prefix)
        if side is None:
            return
        indices = _compact_qsa_indices(layer, metadata.num_actual_tokens)
        table = metadata.block_table
        bounded = getattr(metadata, "qsa_step_union_superset_ok", False)
        if dense is None and not uses_request_superset_pages(indices, table, superset_page_budget_ok=bounded):
            return
        _prepare_step_union_layout(
            metadata, cache[0].shape[0], indices, side.logical_positions, side.seq_lens, side.token_to_req
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
        *,
        for_capture: bool = False,
    ):
        full_graph_mode = _qsa_full_graph_replay.get()
        pcp_context = getattr(common_attn_metadata, "pcp_context", None)
        full_pcp_graph = pcp_context is not None and common_attn_metadata.graph_pad_size >= 0
        if full_pcp_graph:
            common_attn_metadata = common_attn_metadata.replace(num_actual_tokens=common_attn_metadata.graph_pad_size)
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build or full_pcp_graph)
        metadata.pcp_full_graph = full_pcp_graph
        if pcp_context is not None and (full_pcp_graph or pcp_context.local_token_indices is not None):
            group = common_attn_metadata.pcp_cache_group_idx
            batch = pcp_context.global_batch
            num_write_tokens = batch.num_tokens_after_padding if full_pcp_graph else batch.num_tokens
            metadata.slot_mapping = pcp_context.global_slot_mappings[group, :num_write_tokens]
        metadata.qsa_request_plan = None
        if pcp_context is None and (for_capture or full_graph_mode):
            if for_capture:
                metadata.qsa_graph_query_offsets = common_attn_metadata.query_start_loc
            else:
                n = common_attn_metadata.num_reqs
                starts = common_attn_metadata.query_start_loc_cpu[: n + 1].tolist()
                if (
                    n > 0
                    and n == metadata.block_table.shape[0]
                    and len(starts) == n + 1
                    and starts[0] == 0
                    and starts[-1] == metadata.num_actual_tokens
                    and all(end >= start for start, end in zip(starts, starts[1:]))
                ):
                    metadata.qsa_graph_query_offsets = common_attn_metadata.query_start_loc
        # The HiSparse target uses its own builder. Its dense MTP layers use standard GBSA.
        if for_capture or full_pcp_graph or self.vllm_config.attention_config.hisparse_config is not None:
            return metadata
        from vllm_ascend.worker.v2.attn_utils import ring_state_update_skipped

        # MRV2 scopes ring-state suppression to execute_dummy_batch on idle DP ranks.
        metadata.qsa_idle_eager = ring_state_update_skipped() and not full_graph_mode
        phases = common_attn_metadata.is_prefilling
        if phases is None or phases.device.type != "cpu":
            raise ValueError("QSA phase dispatch requires scheduler CPU is_prefilling metadata")
        is_c8 = self.uses_c8_cache()
        has_prefill = any(phases.tolist())
        if has_prefill and (not is_c8 or self.uses_prefill_union()):
            metadata.qsa_request_plan = build_qsa_request_plan(
                common_attn_metadata.query_start_loc_cpu,
                common_attn_metadata.num_actual_tokens,
                phases,
            )
            if not is_c8:
                return metadata
            # For dense prefill, materialize a bounded superset of the selected
            # pages. The indexer and the Union mask still select the exact groups.
            n = common_attn_metadata.num_reqs
            lengths_bound = common_attn_metadata.seq_lens_cpu_upper_bound
            if pcp_context is None:
                metadata.qsa_step_union_layouts = {}
            if n == metadata.block_table.shape[0]:
                active_cols, superset_ok = active_superset_page_bounds(
                    lengths_bound,
                    n,
                    metadata.block_table.shape[1],
                )
                if active_cols > 0:
                    metadata.qsa_step_union_active_cols = active_cols
                if superset_ok:
                    metadata.qsa_step_union_superset_ok = True
            plan = metadata.qsa_request_plan
            # Only complete prefill suffixes can replace every current row.
            # PCP and mixed batches retain the general restore path.
            if (
                pcp_context is None
                and n > 0
                and n == metadata.block_table.shape[0]
                and len(plan.requests) == n
                and not plan.decode_spans
                and plan.requests[0].query_start == 0
                and plan.requests[-1].query_end == metadata.num_actual_tokens
                and lengths_bound is not None
                and lengths_bound.device.type == "cpu"
            ):
                total_bound = int(lengths_bound[:n].sum())
                metadata.qsa_packed_prefill = True
                if n == 1:
                    metadata.qsa_single_seq_len_bound = total_bound
                if fits_dense_page_budget(n, metadata.num_actual_tokens, total_bound):
                    metadata.qsa_dense_page_layouts = {}
        else:
            if has_prefill and isinstance(self.kv_cache_spec, QSAInt8C8Spec) and metadata.block_table.shape[0] == 1:
                single_plan = build_qsa_request_plan(
                    common_attn_metadata.query_start_loc_cpu,
                    common_attn_metadata.num_actual_tokens,
                    phases,
                )
                metadata.c8_prefill_kv_length = int8_c8_prefill_kv_length(
                    single_plan,
                    common_attn_metadata.num_actual_tokens,
                    getattr(common_attn_metadata, "seq_lens_cpu_upper_bound", None),
                )
            # A packed query segment is the causal suffix of its request. Graph
            # padding, PCP sharding, and single-token draft loops must not freeze a
            # temporary int64 `query_start_loc` tensor.
            if (
                getattr(metadata, "c8_prefill_kv_length", None) is None
                and not full_graph_mode
                and pcp_context is None
                and getattr(common_attn_metadata, "graph_pad_size", -1) < 0
            ):
                n = common_attn_metadata.num_reqs
                starts = common_attn_metadata.query_start_loc_cpu[: n + 1].tolist()
                if (
                    # With nonempty segments, extra tokens imply at least one multi-query request.
                    0 < n < metadata.num_actual_tokens
                    and n == metadata.block_table.shape[0]
                    and len(starts) == n + 1
                    and starts[0] == 0
                    and starts[-1] == metadata.num_actual_tokens
                    and all(end > start for start, end in zip(starts, starts[1:]))
                ):
                    metadata.qsa_request_cu_q = common_attn_metadata.query_start_loc[: n + 1].to(torch.int64)
        return metadata

    def build_for_cudagraph_capture(self, common_attn_metadata: CommonAttentionMetadata):
        # Capture dummy metadata need not carry live phase flags. Explicitly
        # bypass the prefill planner for the decode-only graph contract.
        return self.build(0, common_attn_metadata, fast_build=True, for_capture=True)


class AscendQSABackend(UpstreamQSABackend):  # type: ignore[valid-type, misc]
    uses_descriptor_cache_view = True
    uses_qsa_page_major_kv_view = True

    @staticmethod
    def get_name() -> str:
        return "QWEN4_EXP_QSA_ASCEND"

    @classmethod
    def supports_pcp(cls) -> bool:
        return True

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int]:
        return [GBSA_PAGE_SIZE]

    @staticmethod
    def get_impl_cls() -> type[AscendQSAImpl]:
        return AscendQSAImpl

    @staticmethod
    def get_builder_cls() -> type[AscendQSAMetadataBuilder]:
        return AscendQSAMetadataBuilder

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        """Store main K/V in two page-major slots of one descriptor page."""
        if spec.head_size != spec.head_size_v:
            raise ValueError("QSA page-major K/V slots require symmetric head sizes")
        if isinstance(spec, QSAMXFP8Spec):
            return spec
        if (
            spec.block_size == 1
            and not isinstance(spec, QSAInt8C8Spec)
            and spec.head_size % INT8_C8_SCALE_BYTES == 0
            and (vllm_config := get_current_vllm_config_or_none()) is not None
            and getattr(getattr(vllm_config, "cache_config", None), "cache_dtype", "auto") == "auto"
            and uses_qsa_int8_c8_target_layers(getattr(vllm_config, "quant_config", None))
        ):
            return QSAInt8C8Spec(
                block_size=1,
                num_kv_heads=spec.num_kv_heads,
                head_size=spec.head_size,
                head_size_v=spec.head_size_v,
                dtype=torch.int8,
            )
        storage_head_size = spec.storage_head_size if isinstance(spec, QSAInt8C8Spec) else spec.head_size
        slot_bytes = spec.num_kv_heads * storage_head_size * get_dtype_size(spec.dtype)
        if spec.num_head_slots == 2 and spec.state_content_bytes == slot_bytes:
            return spec
        return replace(
            spec,
            num_head_slots=2,
            state_content_bytes=slot_bytes,
        )

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.BLNHC, KVCacheLayout.BLHNC)


class AscendQSACompressedKeyBackend(QSAIndexerBackend):
    selects_kernel_blocks_per_attention_group = True

    @staticmethod
    def get_name() -> str:
        return "QWEN4_EXP_QSA_COMPRESSED_KEY_ASCEND"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int]:
        # HiSparse first negotiates a shared 128-token source page and then
        # selects the largest compatible page for the compressed indexer.
        return [QSA_INDEXER_KERNEL_BLOCK_SIZE, GBSA_PAGE_SIZE]


def _large_indexer_pages_allowed(vllm_config: VllmConfig | None) -> bool:
    """Whether the 512-token LightningIndexerV2 page may be selected.

    Each role settles its manager block size from its own mamba page geometry,
    so prefill and decode can end up with different blocks (e.g. 512 on
    prefill and 896 on decode). Mooncake requires every transferred layer to
    report the same kernel block size on both sides, so the enlarged indexer
    page is only safe without KV transfer, or when the user explicitly opted
    in with ``--block-size`` on every role and picked a multiple of the
    512-token compressed-key page.
    """
    if vllm_config is None or getattr(vllm_config, "kv_transfer_config", None) is None:
        return True
    cache_config = vllm_config.cache_config
    return bool(cache_config is not None and getattr(cache_config, "user_specified_block_size", False))


class AscendQSACompressedKeyCache(qsa_indexer.QSACompressedKeyCache):
    def __init__(self, *, vllm_config: VllmConfig, **kwargs) -> None:
        self.large_indexer_pages = _large_indexer_pages_allowed(vllm_config)
        super().__init__(vllm_config=vllm_config, **kwargs)

    def get_attn_backend(self) -> type[AttentionBackend]:
        block_size = self.cache_config.block_size
        if block_size and block_size % QSA_INDEXER_KERNEL_BLOCK_SIZE == 0 and self.large_indexer_pages:
            return AscendQSACompressedKeyBackend
        return super().get_attn_backend()


def _customize_qsa_indexer_spec(cls: type[AttentionBackend], spec: AttentionSpec) -> AttentionSpec:
    """Delegate 1-token hybrid block-size probing to AscendQSABackend without altering MLA indexer specs."""
    if (
        isinstance(spec, AttentionSpec)
        and not isinstance(spec, MLAAttentionSpec)
        and spec.block_size == 1
        and spec.head_size_v == spec.head_size
    ):
        return AscendQSABackend.customize_spec(spec)
    return spec


upstream_indexer.apply_qsa_rope = apply_qsa_rope
upstream_indexer.QSACompressedKeyCache = AscendQSACompressedKeyCache
upstream_qsa.QSAIndexer = AscendQSAIndexer
upstream_qsa.Qwen4ExpQSAImpl = AscendQSAImpl  # type: ignore[attr-defined]
upstream_qsa.Qwen4ExpQSABackend = AscendQSABackend  # type: ignore[attr-defined]

QSAIndexerBackend.uses_descriptor_cache_view = True
QSAIndexerBackend.customize_spec = classmethod(_customize_qsa_indexer_spec)  # type: ignore[method-assign, assignment]
qsa_indexer.build_qsa_metadata = qsa_indexer._build_qsa_metadata_torch


class AscendPCPQSAIndexerMetadataBuilder(QSAIndexerMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        local_config = copy(vllm_config)
        local_config.scheduler_config = copy(vllm_config.scheduler_config)
        local_config.scheduler_config.max_num_seqs *= 2
        super().__init__(kv_cache_spec, layer_names, local_config, device)
        self.write_builder = QSAIndexerMetadataBuilder(kv_cache_spec, layer_names, vllm_config, device)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        context = common_attn_metadata.pcp_context
        full_pcp_graph = context is not None and common_attn_metadata.graph_pad_size >= 0
        if full_pcp_graph:
            query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu
            if common_attn_metadata.num_actual_tokens == 0:
                query_start_loc_cpu = torch.zeros_like(query_start_loc_cpu)
            common_attn_metadata = common_attn_metadata.replace(
                num_actual_tokens=common_attn_metadata.graph_pad_size,
                query_start_loc_cpu=query_start_loc_cpu,
                _token_to_req_indices_cache=None,
            )
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        if context is not None and (full_pcp_graph or context.local_token_indices is not None):
            group = common_attn_metadata.pcp_cache_group_idx
            batch = context.global_batch
            num_write_tokens = batch.num_tokens_after_padding if full_pcp_graph else batch.num_tokens
            num_write_reqs = batch.num_reqs_after_padding if full_pcp_graph else batch.num_reqs
            global_common = get_sfa_pcp_global_metadata(common_attn_metadata, context, group).replace(
                num_actual_tokens=num_write_tokens,
                num_input_tokens=num_write_tokens,
                num_reqs=num_write_reqs,
                seq_lens=batch.seq_lens[:num_write_reqs],
                query_start_loc=batch.query_start_loc[: num_write_reqs + 1],
                query_start_loc_cpu=torch.from_numpy(batch.query_start_loc_np[: batch.num_reqs + 1]),
                slot_mapping=context.global_slot_mappings[group, :num_write_tokens],
                max_query_len=int(batch.num_scheduled_tokens.max(initial=0)),
                token_to_req=None,
                _num_computed_tokens_cache=None,
                _token_to_req_indices_cache=None,
            )
            metadata.pcp_context = context
            metadata.write_metadata = self.write_builder.build(common_prefix_len, global_common, fast_build)
        return metadata


class AscendPCPQSAIndexerBackend(QSAIndexerBackend):
    @classmethod
    def supports_pcp(cls) -> bool:
        return True

    @staticmethod
    def get_builder_cls() -> type[AscendPCPQSAIndexerMetadataBuilder]:
        return AscendPCPQSAIndexerMetadataBuilder


class AscendPCPQSARawKeyCache(QSARawKeyCache):
    def get_attn_backend(self) -> type[AscendPCPQSAIndexerBackend]:
        return AscendPCPQSAIndexerBackend


class AscendPCPQSACompressedKeyBackend(AscendPCPQSAIndexerBackend):
    selects_kernel_blocks_per_attention_group = True

    @staticmethod
    def get_name() -> str:
        return "QWEN4_EXP_QSA_PCP_COMPRESSED_KEY_ASCEND"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int]:
        return [QSA_INDEXER_KERNEL_BLOCK_SIZE]


class AscendPCPQSACompressedKeyCache(qsa_indexer.QSACompressedKeyCache):
    def __init__(self, *, vllm_config: VllmConfig, **kwargs) -> None:
        self.large_indexer_pages = _large_indexer_pages_allowed(vllm_config)
        super().__init__(vllm_config=vllm_config, **kwargs)

    def get_attn_backend(self) -> type[AscendPCPQSAIndexerBackend]:
        block_size = self.cache_config.block_size
        if block_size and block_size % QSA_INDEXER_KERNEL_BLOCK_SIZE == 0 and self.large_indexer_pages:
            return AscendPCPQSACompressedKeyBackend
        return AscendPCPQSAIndexerBackend


class AscendQwen4ExpQSAAttention(upstream_qsa.Qwen4ExpQSAAttention):
    """Qwen4Exp QSA owner bound to the unified Ascend C8 implementation."""

    hisparse_cache: "HiSparseCacheHandle | None" = None

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: Any = None,
        layer_id: int = 0,
        quant_config: Any = None,
        reduce_results: bool = True,
        prefix: str = "",
        **kwargs: Any,
    ) -> None:
        effective_cache_dtype = upstream_qsa.qsa_kv_cache_dtype(vllm_config.cache_config, prefix)
        kv_format = resolve_qsa_kv_cache_format(
            quant_config,
            prefix,
            effective_cache_dtype=effective_cache_dtype,
            cache_config=vllm_config.cache_config,
        )
        indexer_format = resolve_qsa_indexer_format(
            quant_config,
            prefix,
            main_format=kv_format,
            cache_config=vllm_config.cache_config,
        )
        validate_qsa_format_hardware_support(kv_format, indexer_format)

        use_mxfp8 = kv_format is QSAKVCacheFormat.MXFP8_C8
        use_int8_c8 = kv_format is QSAKVCacheFormat.INT8_C8
        use_pcp = vllm_config.parallel_config.prefill_context_parallel_size > 1
        hisparse = is_qsa_hisparse_enabled(vllm_config)
        if hisparse and use_pcp:
            raise NotImplementedError("QSA HiSparse requires PCP=1")
        if hisparse and (use_int8_c8 or indexer_format is QSAIndexerFormat.INT8_DYNAMIC):
            raise NotImplementedError("QSA HiSparse requires BF16 KV and does not support INT8 C8")
        if use_pcp and (use_int8_c8 or indexer_format is QSAIndexerFormat.INT8_DYNAMIC):
            raise NotImplementedError("Qwen4Exp QSA INT8 C8 requires prefill context parallel size 1")

        construction_config = copy(vllm_config) if use_mxfp8 or use_pcp else vllm_config
        if use_pcp:
            construction_config.parallel_config = copy(vllm_config.parallel_config)
            construction_config.parallel_config.prefill_context_parallel_size = 1
        if use_mxfp8:
            # Upstream constructs projections and BF16 indexer state. Only the main
            # Ascend QSA cache changes representation; do not mutate global config.
            construction_config.cache_config = copy(vllm_config.cache_config)
            construction_config.cache_config.cache_dtype = "auto"

        super_kwargs: dict[str, Any] = dict(
            vllm_config=construction_config,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=prefix,
            **kwargs,
        )
        if config is not None:
            super_kwargs["config"] = config
            super_kwargs["layer_id"] = layer_id
        super().__init__(**super_kwargs)

        self.is_mtp_qsa = "mtp" in prefix.split(".")
        self.qsa_kv_format = kv_format
        self.indexer.configure_cache_format(indexer_format)

        if use_mxfp8 and self.head_dim != MXFP8_HEAD_DIM:
            raise ValueError(f"QSA MXFP8 GBSA requires head_dim={MXFP8_HEAD_DIM}")
        if not use_pcp:
            share_topk_buffer(self)

        if use_mxfp8:
            # The indexer dtype was resolved at construction. Cache planning
            # later updates the shared block size after sizing the GDN state.
            self.indexer.raw_key_cache.cache_config = vllm_config.cache_config
            self.indexer.compressed_key_cache.cache_config = vllm_config.cache_config
            self._qsa_model_dtype = vllm_config.model_config.dtype
            self.kv_cache_dtype = "mxfp8"
            self.kv_cache_torch_dtype = torch.float8_e4m3fn
            self.impl.kv_cache_dtype = "mxfp8"
            # Match ModelSlim's existing fa_v.scale -> attn.v_cache_scale mapper.
            self.attn = torch.nn.Module()
            # MTP checkpoints may omit calibration. E8M0 byte 127 means scale 1.
            # Keep the missing-weight sentinel for calibrated target layers.
            initial_scale = 127 if self.is_mtp_qsa else 255
            scale = torch.nn.Parameter(
                torch.full((self.num_kv_heads * self.head_dim,), initial_scale, dtype=torch.uint8),
                requires_grad=False,
            )
            scale.weight_loader = _quant_weight_loader
            self.attn.register_parameter("v_cache_scale", scale)
        elif use_int8_c8:
            if self.head_dim % INT8_C8_SCALE_BYTES or self.kv_cache_dtype != "auto":
                raise ValueError("Native QSA INT8 C8 requires aligned heads and --kv-cache-dtype auto")
            self.kv_cache_torch_dtype = torch.int8
            self.fa_v = QSAStaticInt8VParameters(
                self.total_num_kv_heads,
                self.head_dim,
                get_tensor_model_parallel_world_size(),
                get_tensor_model_parallel_rank(),
            )
            self.register_buffer(
                "c8_p_scale",
                torch.full((1,), C8_PROBABILITY_QUANT_SCALE, dtype=torch.float32),
                persistent=False,
            )
            # Upstream's fused QSA prepare writes unquantized K/V cache rows directly
            # and cannot emit dynamic INT8 K + FP32 K scales + static INT8 V.
            # TODO(qwen4_exp): re-enable once the fused QSA prepare path supports INT8 C8 stores.
            self.use_fused_qsa_prepare = False

        if use_pcp:
            self.indexer.configure_pcp_cache_backends(vllm_config)
        if hisparse:
            from .hisparse import init_qsa_hisparse

            init_qsa_hisparse(self, vllm_config)

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        kv_format = layer_kv_format(self)
        if kv_format is QSAKVCacheFormat.MXFP8_C8:
            self._refresh_mxfp_v_scale(kv_resident=False)
        elif kv_format is QSAKVCacheFormat.INT8_C8:
            self.fa_v.process_weights_after_loading()

    def _refresh_mxfp_v_scale(self, kv_resident: bool) -> None:
        scale = self.attn.v_cache_scale
        if bool((scale == 255).any()):
            raise ValueError("QSA MXFP8 requires loaded finite static E8M0 fa_v.scale for every KV channel")
        normalize_mxfp_v_scale(scale)
        reciprocal = torch.exp2(127 - scale.float()).to(self._qsa_model_dtype)
        if hasattr(self, "v_cache_scale_reciprocal"):
            # Captured decode graphs retain the original quantizer input address.
            self.v_cache_scale_reciprocal.copy_(reciprocal)
        else:
            self.register_buffer("v_cache_scale_reciprocal", reciprocal, persistent=False)
        if kv_resident:
            fill_mxfp_v_scale_cache(scale, self._v_scale_view(self.kv_cache))

    def _v_scale_view(self, cache: QSAKVCache) -> torch.Tensor:
        """Expose QSA channel pairs in the axis order expected by fill_mxfp_v_scale_cache."""
        pages = cache[3]
        if resolve_qsa_kv_layout(cache[0])[1] == "PA_BNBD":
            pages = pages.transpose(1, 2)
        return pages.unflatten(-1, (self.head_dim // 16, 16, 2)).permute(0, 2, 3, 1, 4, 5)

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        kv_format = layer_kv_format(self)
        if kv_format is QSAKVCacheFormat.MXFP8_C8:
            return QSAMXFP8Spec(
                block_size=vllm_config.cache_config.block_size,
                num_kv_heads=self.num_kv_heads,
                head_size=self.head_dim,
                head_size_v=self.head_dim,
                dtype=torch.float8_e4m3fn,
                num_head_slots=2,
                state_content_bytes=self.num_kv_heads * (self.head_dim + self.head_dim // 32),
            )
        if kv_format is QSAKVCacheFormat.INT8_C8:
            return QSAInt8C8Spec(
                block_size=vllm_config.cache_config.block_size,
                num_kv_heads=self.num_kv_heads,
                head_size=self.head_dim,
                head_size_v=self.head_dim,
                dtype=torch.int8,
                num_head_slots=2,
                state_content_bytes=self.num_kv_heads * (self.head_dim + INT8_C8_SCALE_BYTES),
            )
        get_spec = getattr(super(), "get_kv_cache_spec", None)
        if get_spec is not None:
            return get_spec(vllm_config)
        return super().get_kv_cache_config(vllm_config).spec

    def get_mxfp_v_scale_cache_entry(self):
        """Expose the GBSA scale storage in the axis order used by the page restorer."""
        if layer_kv_format(self) is not QSAKVCacheFormat.MXFP8_C8:
            return None
        return self.attn.v_cache_scale, self._v_scale_view(self.kv_cache), self._refresh_mxfp_v_scale

    def _main_fused_norm_rope_eligible(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
    ) -> bool:
        section = getattr(self.rotary_emb, "mrope_section", None)
        return bool(
            self.attn_output_gate
            and qkv.is_contiguous()
            and qkv.dtype == torch.bfloat16
            and qkv.ndim == 2
            and qkv.shape[1] == 2 * self.q_size + 2 * self.kv_size
            and self.num_heads > 0
            and self.num_kv_heads > 0
            and self.head_dim == 256
            and getattr(self.rotary_emb, "rotary_dim", None) == 64
            and getattr(self.rotary_emb, "is_neox_style", False)
            and getattr(self.rotary_emb, "mrope_interleaved", False)
            and section is not None
            and list(section) == [11, 11, 10]
            and positions.ndim in (1, 2)
            and (positions.ndim == 1 or positions.shape[0] == 3)
        )

    def _project_qkv_gate(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if getattr(self, "is_mtp_qsa", False) or self.layer_name.startswith("mtp."):
            return super()._project_qkv_gate(qkv, positions)
        if not self._main_fused_norm_rope_eligible(qkv, positions):
            return super()._project_qkv_gate(qkv, positions)

        cache = self.rotary_emb._match_cos_sin_cache_dtype(qkv)  # noqa: SLF001
        return torch.ops.vllm.triton_split_qkv_rmsnorm_mrope(
            qkv=qkv,
            q_weight=self.q_norm.weight,
            k_weight=self.k_norm.weight,
            cos_sin=cache,
            positions=positions,
            num_q_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            eps=self.q_norm.variance_epsilon,
            mrope_section=list(self.rotary_emb.mrope_section),
            is_interleaved=self.rotary_emb.mrope_interleaved,
            rope_dim=self.rotary_emb.rotary_dim,
            has_gate=True,
        )

    def bind_kv_cache(self, kv_cache: QSAKVCache | torch.Tensor) -> None:
        if layer_kv_format(self) is QSAKVCacheFormat.MXFP8_C8:
            if isinstance(kv_cache, torch.Tensor) or len(kv_cache) != 4:
                raise ValueError("QSA MXFP8 requires K/V and two scale caches")
            fill_mxfp_v_scale_cache(self.attn.v_cache_scale, self._v_scale_view(kv_cache))
        elif isinstance(kv_cache, torch.Tensor) and self.hisparse_cache is None:
            # Core reserves both slots in every dense MTP cache block. GBSA
            # needs contiguous rows in each K and V page, even under BLNHC.
            num_blocks, _, block_size, head_width = kv_cache.shape
            pages = kv_cache.as_strided(
                (2, num_blocks, block_size, self.num_kv_heads, self.head_dim),
                (block_size * head_width, kv_cache.stride(0), head_width, self.head_dim, 1),
            )
            key, value = pages.unbind()
            kv_cache = key, value
        self.kv_cache = kv_cache

    def get_kv_cache_config(self, vllm_config: VllmConfig):
        if layer_kv_format(self) is not QSAKVCacheFormat.BF16:
            return FullAttentionManager.layer_config(self.get_kv_cache_spec(vllm_config))
        config = super().get_kv_cache_config(vllm_config)
        if self.hisparse_cache is None:
            return config

        spec = replace(
            config.spec,
            cache_role=SparseCacheRole.SPARSE,
            topk_buffer_width=self.index_group.logical_topk_indices.shape[1],
            is_index_group_leader=True,
        )
        return replace(config, spec=spec)

    def _run_qsa(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        query: torch.Tensor | None,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        output: torch.Tensor,
        qkv: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
    ) -> None:
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            output.zero_()
            if gate is not None:
                gate.zero_()
            return
        main_metadata = metadata[self.layer_name]
        hisparse = self.hisparse_cache is not None
        if not hisparse:
            if not _qsa_cache_is_bound(self.kv_cache):
                raise RuntimeError("QSA main K/V cache is not bound")
            # Restore main KV and indexer groups before either cache is updated.
            wait_for_kv_layer_from_connector(self.layer_name)
        num_tokens = main_metadata.num_actual_tokens
        side_metadata = metadata[self.indexer.raw_key_cache.prefix]
        if side_metadata.num_actual_tokens != num_tokens:
            raise RuntimeError("QSA main and side metadata token counts disagree")

        if qkv is not None:
            q, k, v, projected_gate = self._project_qkv_gate(qkv, positions)
            query = q.view(-1, self.num_heads, self.head_dim)
            key = k.view(-1, self.num_kv_heads, self.head_dim)
            value = v.view(-1, self.num_kv_heads, self.head_dim)
            if gate is None or projected_gate is None:
                raise RuntimeError("Fused QSA preparation requires an output gate")
            gate.copy_(projected_gate.view_as(gate))

        selected = self.indexer(
            hidden_states,
            positions,
            self.topk_indices_buffer[:num_tokens],
            attn=self,  # type: ignore[call-arg]
        )[0]
        if selected.shape != (num_tokens, self.indexer.output_width):
            raise RuntimeError("QSA indexer returned an invalid selection shape")
        if query is None or key is None or value is None:
            raise RuntimeError("QSA preparation did not produce Q/K/V tensors")
        if hisparse:
            from .hisparse import run_qsa_hisparse

            run_qsa_hisparse(self, main_metadata, side_metadata, selected, query, key, value, output)
            return
        pcp_context = getattr(side_metadata, "pcp_context", None)
        write_key, write_value = key, value
        if pcp_context is not None:
            write_key, write_value = _gather_pcp_cache_rows(
                torch.stack((key, value), dim=1), pcp_context, main_metadata.slot_mapping.shape[0]
            ).unbind(dim=1)
        self.impl.do_kv_cache_update(
            self,
            write_key,
            write_value,
            self.kv_cache,
            main_metadata.slot_mapping,
        )
        impl: Any = self.impl
        with attention_transfer_window():
            impl.forward(
                self,
                query,
                self.kv_cache,
                main_metadata,
                output,
                token_to_req=side_metadata.token_to_req,
                logical_positions=side_metadata.logical_positions,
                seq_lens=side_metadata.seq_lens,
                current_kv=(write_key, write_value),
            )
        maybe_save_kv_layer_to_connector(self.layer_name, list(self.kv_cache))


__all__ = ["AscendQSAIndexer", "AscendQwen4ExpQSAAttention"]
