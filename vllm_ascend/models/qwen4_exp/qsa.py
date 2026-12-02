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

"""Ascend QSA owner for Qwen3.8-Flash-Next."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias, cast

import torch
from vllm.config import VllmConfig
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
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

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
)
from vllm_ascend.ops.triton.qwen4_exp.union_cache import materialize_prepared_pages

from .attention_dispatch import build_qsa_request_plan, dispatch_qsa_attention
from .c8_attention import C8_PROBABILITY_QUANT_SCALE, c8_prefill_kv_length, qsa_c8_attention
from .gbsa import GBSA_PAGE_SIZE, qsa_gbsa_attention
from .lightning_indexer import (
    QSAIndexerMetadataProtocol,
    qsa_select_paged_tokens_lightning_v2,
    qsa_select_paged_tokens_quantized,
    request_batched_decode_width,
)
from .quantization import C8_SCALE_BYTES, QSAC8Spec, QSAStaticVParameters, uses_qsa_c8_quantization
from .topk_buffer import share_topk_buffer
from .union_layout import active_superset_page_bounds, fits_dense_page_budget, prepare_union_layout

if TYPE_CHECKING:
    import vllm.models.qwen4_exp.amd.qsa_indexer as upstream_indexer
    import vllm.models.qwen4_exp.common.qsa_indexer as qsa_indexer
    from vllm.models.qwen4_exp.common.qsa_indexer import (
        QSAIndexerBackend,
        QSAIndexerMetadataBuilder,
        QSARawKeyCache,
    )

    from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext

    class _PCPQSAIndexerMetadata(QSAIndexerMetadataProtocol, Protocol):
        write_metadata: QSAIndexerMetadataProtocol

else:
    import vllm.models.qwen4_exp.amd.qsa_indexer as upstream_indexer  # type: ignore[import-not-found]
    import vllm.models.qwen4_exp.common.qsa_indexer as qsa_indexer  # type: ignore[import-not-found]

    QSAIndexerBackend = qsa_indexer.QSAIndexerBackend
    QSAIndexerMetadataBuilder = qsa_indexer.QSAIndexerMetadataBuilder
    QSARawKeyCache = qsa_indexer.QSARawKeyCache

# The upstream backend class is renamed per tree; the class definition below
# carries the resulting valid-type/misc ignores.
UpstreamQSABackend = upstream_qsa.Qwen4ExpQSABackend  # type: ignore[attr-defined]

QSA_INDEXER_KERNEL_BLOCK_SIZE = 512
QSAKVCache: TypeAlias = tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]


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
) -> None:
    """Store rows with the fused kernel without compacting a strided cache."""
    if cache.shape[2] > 1:
        # A QSA page keeps each token's KV heads adjacent in memory.
        cache = cache.view(cache.shape[0], cache.shape[1], 1, -1)
        rows = rows.flatten(1)
    flat_slots = slot_mapping.reshape(-1)
    qsa_store_cache_rows(cache, flat_slots, rows)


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
    # Compression emits rows for every scheduled token, including rows whose
    # compressed slot is invalid.  Never let such dead-row metadata reach the
    # NPU Index kernel as an out-of-range address.  This materializes only the
    # tiny position index, not any KV-cache tensor.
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

    def __init__(self, *, quant_config: Any = None, prefix: str = "", **kwargs: Any) -> None:
        self.c8_enabled = uses_qsa_c8_quantization(quant_config, prefix, indexer=True)
        super().__init__(quant_config=quant_config, prefix=prefix, **kwargs)
        if self.c8_enabled:
            if self.index_head_dim != 128 or not 0 < self.index_n_heads <= 64:
                raise ValueError("QSA INT8 indexer requires head_dim=128 and 1..64 query heads")
            # Configure the existing registered cache owner in place; the raw
            # BF16 compression ring and static-context identity stay intact.
            self.compressed_key_cache.dtype = torch.int8
            self.compressed_key_cache.head_size = self.index_head_dim + C8_SCALE_BYTES
            self.indexer_dtype = torch.bfloat16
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
        # The common Ascend builder creates the paired logical positions
        # together. Avoid torch.equal here because checking an NPU tensor on
        # the host would synchronize the stream during FULL graph capture.
        return raw, compressed

    def _fused_norm_rope_eligible(
        self,
        tensor: torch.Tensor,
        norm: torch.nn.Module | None,
        positions: torch.Tensor,
        compressed_cache: torch.Tensor | None = None,
    ) -> bool:
        if norm is None:
            return False
        # Compression fusion uses the operator's tensor contract; the standalone
        # Norm/RoPE path also supports multiple heads and strided norm weights.
        if compressed_cache is not None:
            tensor_eligible = can_fuse_qsa_compress_norm_store(tensor, norm.weight, compressed_cache)
        else:
            tensor_eligible = (
                tensor.dtype == torch.bfloat16
                and tensor.ndim == 3
                and tensor.shape[-1] == 128
                and norm.weight.dtype == tensor.dtype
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

    def _norm_rope(
        self,
        tensor: torch.Tensor,
        norm: torch.nn.Module,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        # Preserve ordinary RoPE's BF16 rounding before C8 quantization.
        # Interleaved MRoPE can use the fused path for either position layout.
        if positions.ndim == 2 and positions.shape[0] == 1:
            positions = positions[0]
        if getattr(self.rotary_emb, "mrope_section", None) and self._fused_norm_rope_eligible(tensor, norm, positions):
            return self._fused_norm_rope(tensor, norm, positions)
        logger.info_once("QSA indexer is using separate RMSNorm and RoPE.")
        normalized = norm.forward_native(tensor)
        return apply_qsa_rope(self.rotary_emb, positions, normalized)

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
        if self.c8_enabled:
            return self._norm_rope(pooled, self.k_layernorm, first_positions)
        if not self._fused_norm_rope_eligible(pooled, self.k_layernorm, first_positions):
            return super().normalize_compressed_keys(original_pooled, original_positions)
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
            # Preserve step-0 indices when later MTP steps reuse the buffer.
            if self.skip_topk and out is not None:
                return out, None
            if out is not None:
                # hidden_states is not sliced to num_tokens without
                # metadata, so fill the caller's real-token buffer instead
                # of copying a possibly larger tensor into it.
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
        if self.c8_enabled:
            q = self._norm_rope(q, self.q_layernorm, positions).to(self.indexer_dtype)
        elif self._fused_norm_rope_eligible(q, self.q_layernorm, positions):
            q = self._fused_norm_rope(q, self.q_layernorm, positions)
        else:
            return super().project_qk(hidden_states, positions)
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
        if self._fused_norm_rope_eligible(token_k, getattr(self, "k_layernorm", None), positions, compressed_cache):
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
            if getattr(self, "c8_enabled", False):
                store_qsa_c8_rows(
                    self.compressed_key_cache.kv_cache, compressed_metadata.slot_mapping, normalized, indexer=True
                )
            else:
                _store_qsa_cache_rows(
                    self.compressed_key_cache.kv_cache,
                    compressed_metadata.slot_mapping,
                    normalized,
                )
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
        if self.c8_enabled:
            logger.info_once("QSA is using the INT8 CANN LightningIndexerV2 backend.")
            rows = query.shape[0]
            decode_width = request_batched_decode_width(metadata, rows)
            prepared_metadata = (
                getattr(metadata, "qsa_c8_lightning_v2_metadata", None)
                if decode_width and rows == metadata.num_actual_tokens
                else None
            )
            prepared_inputs = (
                getattr(metadata, "qsa_c8_qli_inputs", None) if prepared_metadata is not None else None
            )
            return qsa_select_paged_tokens_quantized(
                query,
                self.compressed_key_cache.kv_cache,
                metadata.block_table,
                metadata.token_to_req,
                metadata.logical_positions,
                metadata.seq_lens,
                metadata.query_start_loc,
                self.token_topk,
                self.compress_ratio,
                out,
                decode_width=decode_width,
                prepared_metadata=prepared_metadata,
                prepared_inputs=prepared_inputs,
            )
        logger.info_once(
            "QSA is using native request-batched LightningIndexerV2 through the CANN Torch interface (page_size=%d).",
            self.compressed_key_cache.kv_cache.shape[1],
        )
        return qsa_select_paged_tokens_lightning_v2(
            query,
            self.compressed_key_cache.kv_cache,
            metadata,
            self.token_topk,
            self.compress_ratio,
            out,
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
        if getattr(layer, "c8_enabled", False):
            if len(kv_cache) != 3:
                raise ValueError("QSA C8 cache requires K, V and K scales")
            scales = kv_cache[2]
            if key_cache.device.type == "npu":
                store_qsa_c8_kv_rows(key_cache, value_cache, scales, slot_mapping, key, value, layer.fa_v.scale)
            else:
                store_qsa_c8_rows(key_cache, slot_mapping, key, key_scales=scales)
                store_qsa_c8_rows(value_cache, slot_mapping, value, v_scale=layer.fa_v.scale)
            return
        _store_qsa_cache_rows(key_cache, slot_mapping, key)
        _store_qsa_cache_rows(value_cache, slot_mapping, value)

    def forward(  # type: ignore[misc]
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache: QSAKVCache,
        attn_metadata: QSAIndexerMetadataProtocol,
        output: torch.Tensor,
        *,
        token_to_req: torch.Tensor,
        logical_positions: torch.Tensor | None = None,
        seq_lens: torch.Tensor | None = None,
        current_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        # The base ABI forwards only `token_to_req`; the GBSA kernel also
        # needs the indexer-side positions/lengths, supplied by the Ascend
        # owner. Fail loudly rather than silently reading the wrong rows.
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
            current_kv=current_kv,
        )

    def _dispatch_qsa(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache: QSAKVCache,
        attn_metadata: QSAIndexerMetadataProtocol,
        output: torch.Tensor,
        token_to_req: torch.Tensor,
        logical_positions: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        current_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Run the GBSA attention path selected for this step."""
        num_tokens = attn_metadata.num_actual_tokens
        output.zero_()
        if num_tokens == 0:
            return output
        selected_indices = layer.topk_indices_buffer[:num_tokens]
        key_cache, value_cache = kv_cache[:2]
        key_cache = canonicalize_singleton_dim_strides(key_cache)
        value_cache = canonicalize_singleton_dim_strides(value_cache)
        packed_width = layer.indexer.token_topk // layer.indexer.compress_ratio + layer.indexer.compress_ratio - 1
        compact_indices = selected_indices[:, :packed_width]
        request_plan = getattr(attn_metadata, "qsa_request_plan", None)
        if getattr(layer, "c8_enabled", False):
            if len(kv_cache) != 3:
                raise ValueError("QSA C8 cache requires K, V and K scales")
            c8_union = getattr(attn_metadata, "qsa_c8_prefill_union", False) and request_plan is not None
            if c8_union:
                if current_kv is None:
                    raise ValueError("C8 Union prefill requires current K/V")
                slots = attn_metadata.slot_mapping.reshape(-1)[: current_kv[0].shape[0]]
                layout_kwargs: dict[str, object] = {
                    "step_layouts": getattr(attn_metadata, "qsa_step_union_layouts", None),
                }
                active_table_cols = getattr(attn_metadata, "qsa_step_union_active_cols", 0)
                if active_table_cols:
                    layout_kwargs["active_table_cols"] = active_table_cols
                if getattr(attn_metadata, "qsa_step_union_superset_ok", False):
                    layout_kwargs["superset_page_budget_ok"] = True
                layout = prepare_union_layout(
                    kv_cache[0].shape[0],
                    slots,
                    compact_indices,
                    logical_positions[:num_tokens],
                    seq_lens,
                    token_to_req[:num_tokens],
                    attn_metadata.block_table,
                    request_plan,
                    getattr(attn_metadata, "qsa_dense_page_layouts", None),
                    **layout_kwargs,
                )
                prefill_k, prefill_v = materialize_prepared_pages(
                    kv_cache,
                    current_kv,
                    layout.pages,
                    layout.current_destinations,
                    v_scale=layer.fa_v.scale,
                )
                logger.info_once("QSA INT8 prefill uses Union GBSA with step-local BF16 K/V pages.")
                dispatch_qsa_attention(
                    query[:num_tokens],
                    prefill_k,
                    prefill_v,
                    compact_indices,
                    layout.block_table,
                    token_to_req[:num_tokens],
                    logical_positions[:num_tokens],
                    seq_lens,
                    output[:num_tokens],
                    replace(layout.request_plan, decode_spans=()),
                )
                decode_spans = request_plan.decode_spans
                if not decode_spans:
                    return output[:num_tokens]
            else:
                decode_spans = ((0, num_tokens),)
            prefill_kv_length = (
                getattr(attn_metadata, "c8_prefill_kv_length", None)
                if not c8_union and num_tokens == attn_metadata.num_actual_tokens
                else None
            )
            reuse_selection = getattr(layer.indexer, "skip_topk", False)
            prepared_metadata = (
                getattr(attn_metadata, "qsa_c8_gbsa_metadata", None)
                if not c8_union
                and prefill_kv_length is None
                and not reuse_selection
                and getattr(attn_metadata, "qsa_c8_gbsa_rows", num_tokens) == num_tokens
                else None
            )
            # Only use request-batched `qsa_request_cu_q` when `input_adapter`
            # prepared the step (so captured draft loops that bypass
            # `prepare_attn` never freeze a temporary int64 tensor).
            cu_q = getattr(attn_metadata, "qsa_request_cu_q", None) if prepared_metadata is not None else None
            max_query_len = (
                max(int(getattr(attn_metadata, "max_query_len", 1) or 1), 1) if cu_q is not None else 1
            )
            cached_used_q = (
                getattr(attn_metadata, "qsa_c8_used_q", None) if cu_q is not None and prepared_metadata is not None else None
            )
            cached_has_visible = (
                getattr(attn_metadata, "qsa_c8_has_visible", None) if prepared_metadata is not None else None
            )
            for start, end in decode_spans:
                rows = slice(start, end)
                qsa_c8_attention(
                    query[rows],
                    key_cache,
                    value_cache,
                    compact_indices[rows],
                    attn_metadata.block_table,
                    token_to_req[rows],
                    logical_positions[rows],
                    seq_lens,
                    output[rows],
                    layer.fa_v.scale,
                    layer.c8_p_scale,
                    key_scales=kv_cache[2],
                    prefill_kv_length=prefill_kv_length,
                    prepared_metadata=prepared_metadata,
                    query_start_loc=cu_q,
                    max_query_len=max_query_len,
                    used_q=cached_used_q,
                    has_visible=cached_has_visible[rows] if cached_has_visible is not None else None,
                )
            return output[:num_tokens]
        if request_plan is None:
            logger.info_once("QSA attention is using the CANN GBSA backend.")
            cu_q = getattr(attn_metadata, "qsa_request_cu_q", None)
            prepared = getattr(attn_metadata, "qsa_gbsa_metadata", None)
            # Draft steps can keep an earlier top-k selection as positions advance.
            # The per-row path recovers its residual length from the saved tail.
            if getattr(layer.indexer, "skip_topk", False):
                cu_q = None
                prepared = None
            result = qsa_gbsa_attention(
                query[:num_tokens],
                key_cache,
                value_cache,
                compact_indices,
                attn_metadata.block_table,
                token_to_req[:num_tokens],
                logical_positions[:num_tokens],
                seq_lens,
                output[:num_tokens],
                query_start_loc=cu_q,
                max_query_len=max(attn_metadata.max_query_len, 1) if cu_q is not None else 1,
                prepared_metadata=prepared,
            )
            if getattr(attn_metadata, "pcp_full_graph", False):
                result.masked_fill_(logical_positions[:num_tokens, None, None] < 0, 0)
            return result
        return dispatch_qsa_attention(
            query[:num_tokens],
            key_cache,
            value_cache,
            compact_indices,
            attn_metadata.block_table,
            token_to_req[:num_tokens],
            logical_positions[:num_tokens],
            seq_lens,
            output[:num_tokens],
            request_plan,
        )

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
    # FULL_DECODE_ONLY captures the standard GBSA path.
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH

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
        if not hasattr(layer, "indexer") or (
            getattr(layer, "c8_enabled", False) and not getattr(main_metadata, "qsa_c8_prefill_union", False)
        ):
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
        prepared_metadata_ids.add(id(main_metadata))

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
        metadata.qsa_c8_prefill_union = False
        if pcp_context is None and (for_capture or full_graph_mode):
            if for_capture:
                offsets = getattr(common_attn_metadata, "query_start_loc", None)
                if offsets is not None:
                    metadata.qsa_graph_query_offsets = offsets
            else:
                n = int(getattr(common_attn_metadata, "num_reqs", 0) or 0)
                starts_cpu = getattr(common_attn_metadata, "query_start_loc_cpu", None)
                block_table = getattr(metadata, "block_table", None)
                if n > 0 and starts_cpu is not None and hasattr(block_table, "shape"):
                    starts = starts_cpu[: n + 1].tolist()
                    if (
                        n == block_table.shape[0]
                        and len(starts) == n + 1
                        and starts[0] == 0
                        and starts[-1] == metadata.num_actual_tokens
                        and all(end >= start for start, end in zip(starts, starts[1:]))
                    ):
                        metadata.qsa_graph_query_offsets = common_attn_metadata.query_start_loc
        if for_capture or full_pcp_graph:
            return metadata
        phases = common_attn_metadata.is_prefilling
        if phases is None or phases.device.type != "cpu":
            raise ValueError("QSA phase dispatch requires scheduler CPU is_prefilling metadata")
        if any(phases.tolist()):
            metadata.qsa_request_plan = build_qsa_request_plan(
                common_attn_metadata.query_start_loc_cpu,
                common_attn_metadata.num_actual_tokens,
                phases,
            )
            if isinstance(self.kv_cache_spec, QSAC8Spec):
                transfer = getattr(self.vllm_config, "kv_transfer_config", None)
                metadata.qsa_c8_prefill_union = bool(
                    metadata.qsa_request_plan.union_batches
                    and transfer is not None
                    and transfer.kv_role == "kv_producer"
                )
                if metadata.qsa_c8_prefill_union:
                    if pcp_context is None:
                        metadata.qsa_step_union_layouts = {}
                    lengths_bound = common_attn_metadata.seq_lens_cpu_upper_bound
                    n = int(common_attn_metadata.num_reqs)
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
                    if (
                        pcp_context is None
                        and n == metadata.block_table.shape[0]
                        and len(metadata.qsa_request_plan.requests) == n
                        and not metadata.qsa_request_plan.decode_spans
                        and lengths_bound is not None
                        and lengths_bound.device.type == "cpu"
                        and fits_dense_page_budget(
                            n,
                            metadata.num_actual_tokens,
                            int(lengths_bound[:n].sum()),
                        )
                    ):
                        metadata.qsa_dense_page_layouts = {}
                elif metadata.block_table.shape[0] == 1:
                    metadata.c8_prefill_kv_length = c8_prefill_kv_length(
                        metadata.qsa_request_plan,
                        common_attn_metadata.num_actual_tokens,
                        common_attn_metadata.seq_lens_cpu_upper_bound,
                    )
        # A packed query segment is the causal suffix of its request. Graph
        # padding, PCP sharding, and single-token draft loops (which may capture
        # outside `model_state.prepare_attn`) must not freeze a temporary int64
        # `query_start_loc` tensor.
        elif not full_graph_mode and pcp_context is None and getattr(common_attn_metadata, "graph_pad_size", -1) < 0:
            n = int(getattr(common_attn_metadata, "num_reqs", 0) or 0)
            starts_cpu = getattr(common_attn_metadata, "query_start_loc_cpu", None)
            block_table = getattr(metadata, "block_table", None)
            if n > 0 and starts_cpu is not None and hasattr(block_table, "shape"):
                starts = starts_cpu[: n + 1].tolist()
                if (
                    n == block_table.shape[0]
                    and len(starts) == n + 1
                    and starts[0] == 0
                    and starts[-1] == metadata.num_actual_tokens
                    and all(end > start for start, end in zip(starts, starts[1:]))
                    and any(end - start > 1 for start, end in zip(starts, starts[1:]))
                ):
                    metadata.qsa_request_cu_q = common_attn_metadata.query_start_loc[: n + 1].to(torch.int64)
        return metadata

    def build_for_cudagraph_capture(self, common_attn_metadata: CommonAttentionMetadata):
        # Capture dummy metadata need not carry live phase flags. Explicitly
        # bypass the prefill planner for the decode-only graph contract.
        return self.build(0, common_attn_metadata, fast_build=True, for_capture=True)


class AscendQSABackend(UpstreamQSABackend):  # type: ignore[valid-type, misc]
    # `get_builder_cls` returns the Ascend builder below rather than main's
    # ROCm builder, which only reserves Octave workspace for Octave cache
    # dtypes that Ascend's BF16/FP8 QSA cache never selects.
    # QSA pages are represented by descriptor-backed views. Consecutive
    # logical blocks may be separated by other cache owners in the common
    # vLLM pool, while each individual page remains dense.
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
        storage_head_size = spec.storage_head_size if isinstance(spec, QSAC8Spec) else spec.head_size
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
        # A 512-token kernel block contains 128 keys at 4:1 compression.
        return [QSA_INDEXER_KERNEL_BLOCK_SIZE]


class AscendQSACompressedKeyCache(qsa_indexer.QSACompressedKeyCache):
    def get_attn_backend(self) -> type[AttentionBackend]:
        block_size = self.cache_config.block_size
        if block_size and block_size % QSA_INDEXER_KERNEL_BLOCK_SIZE == 0:
            return AscendQSACompressedKeyBackend
        return super().get_attn_backend()


# The upstream owner resolves these names from its module globals during
# construction. Replace only the platform-specific components, leaving model
# structure, cache specifications and weight mapping in upstream vLLM.
upstream_indexer.apply_qsa_rope = apply_qsa_rope
upstream_indexer.QSACompressedKeyCache = AscendQSACompressedKeyCache
upstream_qsa.QSAIndexer = AscendQSAIndexer
upstream_qsa.Qwen4ExpQSAImpl = AscendQSAImpl  # type: ignore[attr-defined]
upstream_qsa.Qwen4ExpQSABackend = AscendQSABackend  # type: ignore[attr-defined]


# Indexer-cache descriptors use the same block-outermost layout as main QSA KV.
# Their physical block stride is honored by the runner, so no compact copy is
# required before LightningIndexer or the Triton QSA selector consumes them.
QSAIndexerBackend.uses_descriptor_cache_view = True

# The indexer module selects its Triton metadata builder at import time. The
# upstream kernel uses CUDA PDL intrinsics, so Ascend uses the Torch path.
qsa_indexer.build_qsa_metadata = qsa_indexer._build_qsa_metadata_torch


class AscendPCPQSAIndexerMetadataBuilder(QSAIndexerMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        # Read metadata addresses the local prefill segments. Write
        # metadata needs separate buffers and the original requests.
        local_config = copy(vllm_config)
        local_config.scheduler_config = copy(vllm_config.scheduler_config)
        local_config.scheduler_config.max_num_seqs *= 2
        super().__init__(kv_cache_spec, layer_names, local_config, device)
        self.write_builder = QSAIndexerMetadataBuilder(kv_cache_spec, layer_names, vllm_config, device)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        context = common_attn_metadata.pcp_context
        full_pcp_graph = context is not None and common_attn_metadata.graph_pad_size >= 0
        if full_pcp_graph:
            # Keep TopK and GBSA at the captured local extent. The upstream
            # metadata builder gives unmapped query rows a logical position of -1.
            query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu
            if common_attn_metadata.num_actual_tokens == 0:
                # The empty rank's placeholder request has padded offsets.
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
                # The copied metadata can already cache the rank-local layout.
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
        # A 512-token kernel block contains 128 keys at 4:1 compression.
        return [QSA_INDEXER_KERNEL_BLOCK_SIZE]


class AscendPCPQSACompressedKeyCache(qsa_indexer.QSACompressedKeyCache):
    def get_attn_backend(self) -> type[AscendPCPQSAIndexerBackend]:
        block_size = self.cache_config.block_size
        if block_size and block_size % QSA_INDEXER_KERNEL_BLOCK_SIZE == 0:
            return AscendPCPQSACompressedKeyBackend
        return AscendPCPQSAIndexerBackend


class AscendQwen4ExpQSAAttention(upstream_qsa.Qwen4ExpQSAAttention):
    """Qwen4Exp QSA owner bound to the Ascend implementation."""

    def __init__(self, *, vllm_config: VllmConfig, quant_config: Any = None, prefix: str = "", **kwargs: Any) -> None:
        self.c8_enabled = uses_qsa_c8_quantization(quant_config, prefix)
        use_pcp = vllm_config.parallel_config.prefill_context_parallel_size > 1
        if use_pcp:
            # PCP capture includes padded query rows and uses separate local read
            # and global write metadata. The INT8 kernels use the non-PCP layout.
            if self.c8_enabled or uses_qsa_c8_quantization(quant_config, f"{prefix}.indexer", indexer=True):
                raise NotImplementedError("Qwen4Exp QSA C8 requires prefill context parallel size 1")
            # Upstream constructs token-local projections and cache owners.
            local_config = copy(vllm_config)
            local_config.parallel_config = copy(vllm_config.parallel_config)
            local_config.parallel_config.prefill_context_parallel_size = 1
            super().__init__(vllm_config=local_config, quant_config=quant_config, prefix=prefix, **kwargs)
            self.indexer.configure_pcp_cache_backends(vllm_config)
        else:
            super().__init__(vllm_config=vllm_config, quant_config=quant_config, prefix=prefix, **kwargs)
            share_topk_buffer(self)
        if self.c8_enabled:
            if self.head_dim % C8_SCALE_BYTES or self.kv_cache_dtype != "auto":
                raise ValueError("Native QSA C8 requires aligned heads and --kv-cache-dtype auto")
            self.fa_v = QSAStaticVParameters(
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
            # Upstream fused prepare writes BF16 cache records directly.
            self.use_fused_qsa_prepare = False

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        if not getattr(self, "c8_enabled", False):
            return super().get_kv_cache_spec(vllm_config)
        return QSAC8Spec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            head_size_v=self.head_dim,
            dtype=torch.int8,
            num_head_slots=2,
            state_content_bytes=self.num_kv_heads * (self.head_dim + C8_SCALE_BYTES),
        )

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
        # Preserve the MTP fallback until draft FULL-graph replay is validated
        # separately. Removing the gathered temporary alone does not establish
        # draft-model state parity.
        # ForwardContext has no draft-model flag. The layer name is fixed when
        # the target or MTP model is built and remains stable during graph replay.
        if self.layer_name.startswith("mtp."):
            return super()._project_qkv_gate(qkv, positions)
        if not self._main_fused_norm_rope_eligible(qkv, positions):
            # Graph warmup and high-TP execution can use padded or locally
            # sharded projection geometry outside the fused kernel ABI.
            # Preserve correctness through the portable upstream path.
            return super()._project_qkv_gate(qkv, positions)

        # Gather directly from the stable rotary cache using the current graph
        # inputs; padded rows are clamped inside the kernel.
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

    def bind_kv_cache(self, kv_cache: QSAKVCache) -> None:
        self.kv_cache = kv_cache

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
        if not _qsa_cache_is_bound(self.kv_cache):
            raise RuntimeError("QSA main K/V cache is not bound")
        num_tokens = main_metadata.num_actual_tokens
        # Restore main KV and indexer groups before either cache is updated.
        wait_for_kv_layer_from_connector(self.layer_name)
        side_metadata = metadata[self.indexer.raw_key_cache.prefix]
        if side_metadata.num_actual_tokens != num_tokens:
            raise RuntimeError("QSA main and side metadata token counts disagree")

        # Newer vLLM revisions call the owner with the packed projection when
        # ``use_fused_qsa_prepare`` is enabled. The upstream indexer consumes
        # that projection itself; Ascend keeps its independently fused main
        # Q/K/V preparation and indexer paths, so materialize the same outputs
        # here before entering the existing cache/update transaction.
        if qkv is not None:
            q, k, v, projected_gate = self._project_qkv_gate(qkv, positions)
            query = q.view(-1, self.num_heads, self.head_dim)
            key = k.view(-1, self.num_kv_heads, self.head_dim)
            value = v.view(-1, self.num_kv_heads, self.head_dim)
            if gate is None or projected_gate is None:
                raise RuntimeError("Fused QSA preparation requires an output gate")
            gate.copy_(projected_gate.view_as(gate))

        # Main's indexer returns (selection, prepared main outputs); Ascend
        # fuses its own Q/K/V preparation, so the second element stays None.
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
        # `impl` is the class patched onto the upstream module, so its method
        # name and signature follow the tree's upstream ABI.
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
