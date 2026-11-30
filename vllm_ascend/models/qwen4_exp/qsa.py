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

import math
from copy import copy
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias, cast

import torch
from vllm.config import VllmConfig
from vllm.distributed import get_pcp_group
from vllm.forward_context import get_forward_context
from vllm.logger import logger

# Upstream model and QSA import each other; initialize the model first when
# this submodule is imported directly, independently of lazy package exports.
from vllm.models.qwen4_exp.amd import model as _upstream_model  # noqa: F401
from vllm.models.qwen4_exp.amd import qsa as upstream_qsa
from vllm.platforms import current_platform
from vllm.utils.torch_utils import (
    LayerNameType,
    _resolve_layer_name,
    canonicalize_singleton_dim_strides,
    direct_register_custom_op,
    get_dtype_size,
)
from vllm.v1.attention.backend import AttentionBackend, AttentionCGSupport, AttentionImplBase, CommonAttentionMetadata
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.attention.context_parallel.sfa_dcp_utils import get_sfa_pcp_global_metadata
from vllm_ascend.attention.utils import (
    maybe_save_kv_layer_to_connector,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import attention_transfer_window
from vllm_ascend.distributed.utils import all_gather_async
from vllm_ascend.ops.triton.linearnorm import qsa_rmsnorm_mrope as _qsa_rmsnorm_mrope  # noqa: F401
from vllm_ascend.ops.triton.qwen4_exp import gate as _qsa_gate  # noqa: F401
from vllm_ascend.ops.triton.qwen4_exp.qsa import (
    can_fuse_qsa_compress_norm_store,
    qsa_compress_groups_with_ratio,
    qsa_compress_norm_mrope_store,
    qsa_store_cache_rows,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa import (
    qsa_store_key_position_rows as qsa_store_key_position_rows_fused,
)
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput
from vllm_ascend.utils import attention_calculation_stream, npu_stream_switch

from .attention_dispatch import build_qsa_request_plan, dispatch_qsa_attention
from .gbsa import GBSA_PAGE_SIZE, qsa_gbsa_attention
from .lightning_indexer import QSAIndexerMetadataProtocol, qsa_select_paged_tokens_lightning_v2
from .topk_buffer import share_topk_buffer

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
QSAKVCache: TypeAlias = tuple[torch.Tensor, torch.Tensor]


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


def _compress_qsa_groups(
    raw_keys: torch.Tensor,
    raw_positions: torch.Tensor,
    compressor_state_cache: torch.Tensor,
    compressor_state_block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    compress_ratio: int,
    rope_cache: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool completed groups with the fused QSA compression kernel."""
    return qsa_compress_groups_with_ratio(
        raw_keys,
        raw_positions,
        compressor_state_cache,
        compressor_state_block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        compress_ratio,
        rope_cache,
    )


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
    sections = list(getattr(rotary_emb, "mrope_section", []))
    # Keep the materialized normalization/RoPE boundary portable on Ascend.
    # The CUDA/ROCm variants use a Triton MRoPE gather here; advanced indexing
    # has identical semantics and is graph-capturable by the NPU backend.
    use_merged_cache = False
    # Compression emits rows for every scheduled token, including rows whose
    # compressed slot is invalid.  Never let such dead-row metadata reach the
    # NPU Index kernel as an out-of-range address.  This materializes only the
    # tiny position index, not any KV-cache tensor.
    safe_positions = positions.clamp(0, cache.shape[0] - 1).contiguous()
    cos_sin = cache[safe_positions]
    cos, sin = cos_sin.chunk(2, dim=-1)

    if positions.ndim == 2 and not use_merged_cache:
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

    @property
    def output_width(self) -> int:
        """Return the compact group-index row width consumed by GBSA."""
        return self.token_topk // self.compress_ratio + self.compress_ratio - 1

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
        positions: torch.Tensor,
        compressed_cache: torch.Tensor | None = None,
    ) -> bool:
        # Compression fusion uses the operator's tensor contract; the standalone
        # Norm/RoPE path also supports multiple heads and strided norm weights.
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

    def _fused_compression_eligible(
        self,
        token_k: torch.Tensor,
        rotary_cache: torch.Tensor,
        compressed_cache: torch.Tensor,
    ) -> bool:
        """Return whether the fixed Qwen3.8 compressed-key ABI is usable."""
        norm_weight = self.k_layernorm.weight
        return bool(
            self.compress_ratio == 4
            and token_k.device.type == "npu"
            and norm_weight.shape == (self.index_head_dim,)
            and norm_weight.is_contiguous()
            and norm_weight.device == token_k.device
            and rotary_cache.ndim == 2
            and rotary_cache.shape[0] > 0
            and rotary_cache.shape[1] == 64
            and rotary_cache.stride(1) == 1
            and rotary_cache.dtype == token_k.dtype
            and rotary_cache.device == token_k.device
            and compressed_cache.ndim == 4
            and compressed_cache.shape[2:] == (1, self.index_head_dim)
            and all(compressed_cache.shape)
            and compressed_cache.dtype == token_k.dtype
            and compressed_cache.device == token_k.device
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
        main_key: torch.Tensor | None = None,
        main_value: torch.Tensor | None = None,
        main_key_cache: torch.Tensor | None = None,
        main_value_cache: torch.Tensor | None = None,
        main_slot_mapping: torch.Tensor | None = None,
        projected_query: torch.Tensor | None = None,
        projected_key: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Run separate Ascend preparation with main's packed-input ABI."""
        del attn, qkv, slot_mapping, gate_out
        if (projected_query is None) != (projected_key is None):
            raise ValueError("QSA precomputed Indexer query and key must be provided together")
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
        if projected_query is None:
            query, token_k = self.project_qk(hidden_states, positions)
        else:
            if pcp_active:
                raise ValueError("Precomputed QSA Indexer projections do not support PCP")
            assert projected_key is not None
            if projected_query.shape != (
                num_tokens,
                self.index_n_heads,
                self.index_head_dim,
            ) or projected_key.shape != (num_tokens, self.index_kv_heads, self.index_head_dim):
                raise ValueError("QSA precomputed Indexer projections do not match live token metadata")
            query, token_k = projected_query, projected_key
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
        select_args = (
            query[:num_tokens] if pcp_active else query,
            compressed_metadata,
            out,
        )
        if main_key is None:
            return self._select(*select_args), None
        return (
            self._select(
                *select_args,
                main_key=main_key,
                main_value=main_value,
                main_key_cache=main_key_cache,
                main_value_cache=main_value_cache,
                main_slot_mapping=main_slot_mapping,
            ),
            None,
        )

    def project_qk(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        *,
        prepared_input: PreparedLinearInput | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        qk, _ = self.index_qk_proj(hidden_states if prepared_input is None else prepared_input)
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
        can_fuse_norm_rope = self._fused_norm_rope_eligible(token_k, positions)
        rotary_cache = (
            self.rotary_emb._match_cos_sin_cache_dtype(token_k)  # noqa: SLF001
            if can_fuse_norm_rope
            else None
        )
        if rotary_cache is not None and self._fused_compression_eligible(token_k, rotary_cache, compressed_cache):
            qsa_compress_norm_mrope_store(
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
        elif rotary_cache is not None and self._fused_norm_rope_eligible(token_k, positions, compressed_cache):
            # Preserve main's fused path for ratios/layouts outside the tuned
            # row-tiled specialization, rather than decomposing them again.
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
            pooled, first_positions = _compress_qsa_groups(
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
            normalized = self.normalize_compressed_keys(pooled, first_positions)
            _store_qsa_cache_rows(
                compressed_cache,
                compressed_metadata.slot_mapping,
                normalized,
            )

        # Compression reads the previous ring contents, so raw writes must stay
        # after it.  Fuse key and MRoPE-position stores whenever both caches are
        # present; the scalar-position fallback keeps the original path.
        if rope_position_cache is None:
            _store_qsa_cache_rows(raw_key_cache, raw_metadata.slot_mapping, token_k[:num_tokens])
        else:
            qsa_store_key_position_rows_fused(
                raw_key_cache,
                rope_position_cache,
                raw_metadata.slot_mapping,
                token_k[:num_tokens],
                position_rows,
            )

    def _select(
        self,
        query: torch.Tensor,
        metadata: QSAIndexerMetadataProtocol,
        out: torch.Tensor | None,
        *,
        main_key: torch.Tensor | None = None,
        main_value: torch.Tensor | None = None,
        main_key_cache: torch.Tensor | None = None,
        main_value_cache: torch.Tensor | None = None,
        main_slot_mapping: torch.Tensor | None = None,
    ) -> torch.Tensor:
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
            out_initialized=out is not None,
            main_key=main_key,
            main_value=main_value,
            main_key_cache=main_key_cache,
            main_value_cache=main_value_cache,
            main_slot_mapping=main_slot_mapping,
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
        del layer
        key_cache, value_cache = kv_cache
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
    ) -> torch.Tensor:
        """Run the GBSA attention path selected for this step."""
        num_tokens = attn_metadata.num_actual_tokens
        if num_tokens == 0:
            output.zero_()
            return output
        # The selected attention backend overwrites every live row.  Avoid
        # clearing those rows first; only graph padding must be reset.
        if num_tokens < output.shape[0]:
            output[num_tokens:].zero_()
        selected_indices = layer.topk_indices_buffer[:num_tokens]
        key_cache, value_cache = kv_cache
        key_cache = canonicalize_singleton_dim_strides(key_cache)
        value_cache = canonicalize_singleton_dim_strides(value_cache)
        packed_width = layer.indexer.token_topk // layer.indexer.compress_ratio + layer.indexer.compress_ratio - 1
        compact_indices = (
            selected_indices if selected_indices.shape[1] == packed_width else selected_indices[:, :packed_width]
        )
        request_plan = getattr(attn_metadata, "qsa_request_plan", None)
        if request_plan is None:
            logger.info_once("QSA attention is using the CANN GBSA backend.")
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
                prepared_metadata=getattr(
                    attn_metadata,
                    "qsa_gbsa_metadata",
                    None,
                ),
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
        from vllm_ascend.ops.triton.qwen4_exp.prepare_qsa_visible_lengths_triton import (
            prepare_qsa_lengths,
            prepare_qsa_visible_lengths,
        )

        if not layer_names:
            return
        main_metadata = attn_metadata.get(layer_names[0])
        if main_metadata is None:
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
        max_requests = max(
            self.vllm_config.scheduler_config.max_num_seqs,
            compressed_metadata.seq_lens.shape[0],
        )
        index_heads = int(layer.indexer.index_n_heads)
        signature = (device, max_requests, max_tokens, index_heads)
        buffer_cache = getattr(self, "_qsa_step_buffers", None)
        if buffer_cache is None:
            buffer_cache = {}
            self._qsa_step_buffers = buffer_cache
        buffers = buffer_cache.get(signature)
        if buffers is None:
            score_weight = math.ldexp(
                round(math.ldexp(1.0 / math.sqrt(int(layer.indexer.index_head_dim)), 11)),
                -11,
            )
            buffers = {
                "compressed_lengths": torch.empty(max_requests, dtype=torch.int32, device=device),
                "residual_lengths": torch.empty(max_requests, dtype=torch.int32, device=device),
                "cu_seqlens_q": torch.empty(max_requests + 1, dtype=torch.int32, device=device),
                "score_weights": torch.full(
                    (max_tokens, index_heads),
                    score_weight,
                    dtype=torch.float32,
                    device=device,
                ),
                "visible_lengths": torch.empty(max_tokens, dtype=torch.int32, device=device),
            }
            buffer_cache[signature] = buffers

        requests = compressed_metadata.seq_lens.shape[0]
        prepare_qsa_lengths(
            compressed_metadata.seq_lens,
            compressed_metadata.query_start_loc,
            buffers["compressed_lengths"],
            buffers["residual_lengths"],
            buffers["cu_seqlens_q"],
            requests,
            rows,
            int(layer.indexer.compress_ratio),
        )
        compressed_metadata.qsa_num_live_tokens = rows
        compressed_metadata.qsa_compressed_lengths = buffers["compressed_lengths"]
        compressed_metadata.qsa_residual_lengths = buffers["residual_lengths"]
        compressed_metadata.qsa_cu_seqlens_q = buffers["cu_seqlens_q"]
        compressed_metadata.qsa_score_weights = buffers["score_weights"]

        request_plan = getattr(main_metadata, "qsa_request_plan", None)
        if request_plan is None:
            prepared_metadata_ids.add(id(main_metadata))
            return

        prepare_qsa_visible_lengths(
            compressed_metadata.logical_positions,
            compressed_metadata.seq_lens,
            compressed_metadata.token_to_req,
            buffers["visible_lengths"],
            rows,
        )
        main_metadata.qsa_request_plan = prepare_qsa_union_batches(
            request_plan,
            buffers["visible_lengths"],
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
        slot_bytes = spec.num_kv_heads * spec.head_size * get_dtype_size(spec.dtype)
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

    def __init__(self, *, vllm_config: VllmConfig, **kwargs) -> None:
        if vllm_config.parallel_config.prefill_context_parallel_size == 1:
            super().__init__(vllm_config=vllm_config, **kwargs)
            # Rebind as each layer is constructed to limit live allocations.
            share_topk_buffer(self)
            # Initialize the shared attention stream before any graph capture.
            # Per-call fork/join events stay local to the opaque transaction.
            attention_calculation_stream()
            self._qsa_dualstream_enabled = True
            return
        # Upstream constructs token-local projections and cache owners. The
        # Ascend forward and metadata builders handle the PCP layout.
        local_config = copy(vllm_config)
        local_config.parallel_config = copy(vllm_config.parallel_config)
        local_config.parallel_config.prefill_context_parallel_size = 1
        super().__init__(vllm_config=local_config, **kwargs)
        # The raw/compressed cache owners were built by the same local constructor.
        self.indexer.configure_pcp_cache_backends(vllm_config)
        self._qsa_dualstream_enabled = False

    def _num_actual_tokens(self) -> int:
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            return 0
        return cast(QSAIndexerMetadataProtocol, metadata[self.layer_name]).num_actual_tokens

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Run fused QSA preparation and apply its output gate in one kernel."""
        if not self.use_fused_qsa_prepare:
            return super().forward(positions, hidden_states)
        if getattr(self, "_qsa_dualstream_enabled", False) and hidden_states.dtype == torch.bfloat16:
            num_tokens = hidden_states.shape[0]
            attn_output = hidden_states.new_empty(num_tokens, self.num_heads, self.head_dim)
            gate = torch.empty_like(attn_output)
            arguments = (
                hidden_states,
                positions,
                attn_output,
                gate,
                upstream_qsa._encode_layer_name(self.layer_name),
            )
            if current_platform.opaque_attention_op():
                torch.ops.vllm.qwen4_exp_ascend_qsa_dualstream_with_output(*arguments)
            else:
                qwen4_exp_ascend_qsa_dualstream_with_output(*arguments)
            flat_output = attn_output.view(num_tokens, -1)
            torch.ops.vllm.qwen4_exp_ascend_qsa_sigmoid_mul_(
                flat_output, gate.view(num_tokens, -1), self._num_actual_tokens()
            )
            output, _ = self.o_proj(flat_output)
            return output
        qkv, _ = self.qkv_proj(hidden_states)
        num_tokens = hidden_states.shape[0]
        encoded_layer_name = upstream_qsa._encode_layer_name(self.layer_name)
        attn_output = qkv.new_empty(num_tokens, self.num_heads, self.head_dim)
        gate = torch.empty_like(attn_output)
        if current_platform.opaque_attention_op():
            torch.ops.vllm.qwen4_exp_qsa_prepare_with_output(
                hidden_states,
                positions,
                qkv,
                attn_output,
                gate,
                encoded_layer_name,
            )
        else:
            upstream_qsa.qwen4_exp_qsa_prepare_with_output(
                hidden_states,
                positions,
                qkv,
                attn_output,
                gate,
                encoded_layer_name,
            )
        flat_output = attn_output.view(num_tokens, -1)
        torch.ops.vllm.qwen4_exp_ascend_qsa_sigmoid_mul_(
            flat_output,
            gate.view(num_tokens, -1),
            self._num_actual_tokens(),
        )
        output, _ = self.o_proj(flat_output)
        return output

    def _indexer_overlap_metadata(self) -> QSAIndexerMetadataProtocol | None:
        metadata = self.indexer._metadata()
        if metadata is None:
            return None
        raw, _ = metadata
        if getattr(raw, "pcp_context", None) is not None or raw.num_actual_tokens == 0:
            return None
        return raw

    def _forward_dualstream_with_output(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
        gate: torch.Tensor,
    ) -> None:
        """Overlap read-only Indexer preparation with main QKV preparation.

        Cache restores/updates stay in the existing main-stream transaction.
        All per-call tensors and the join event remain local to this opaque op;
        no pending projection is stored on the shared layer object.
        """
        capturing = torch.npu.is_current_stream_capturing()
        if not capturing and self.layer_name.startswith("mtp."):
            qkv, _ = self.qkv_proj(hidden_states)
            self._run_qsa(hidden_states, positions, None, None, None, output, qkv=qkv, gate=gate)
            return
        metadata = self._indexer_overlap_metadata()
        if metadata is None:
            qkv, _ = self.qkv_proj(hidden_states)
            self._run_qsa(hidden_states, positions, None, None, None, output, qkv=qkv, gate=gate)
            return

        # Initialize any lazy rotary-cache conversion before forking streams.
        # It may enqueue a copy, and the auxiliary stream must observe it.
        self.indexer.rotary_emb._match_cos_sin_cache_dtype(hidden_states)  # noqa: SLF001
        self.rotary_emb._match_cos_sin_cache_dtype(hidden_states)  # noqa: SLF001
        prepared = self._prepare_shared_qsa_input(hidden_states)
        if not capturing:
            # Eager dispatch cannot amortize per-layer fork/join overhead.
            # Reuse row-local quantization while keeping this path on main.
            if prepared is None:
                qkv, _ = self.qkv_proj(hidden_states)
                self._run_qsa(hidden_states, positions, None, None, None, output, qkv=qkv, gate=gate)
                return
            qkv, _ = self.qkv_proj(prepared)
            query, key, value, projected_gate = self._project_qkv_gate(qkv, positions, gate_out=gate)
            if projected_gate is None:
                raise RuntimeError("QSA preparation requires an output gate")
            index_query, index_key = self.indexer.project_qk(
                hidden_states[: metadata.num_actual_tokens],
                positions[..., : metadata.num_actual_tokens],
                prepared_input=PreparedLinearInput(
                    prepared.quantized[: metadata.num_actual_tokens],
                    prepared.scale[: metadata.num_actual_tokens],
                    prepared.output_dtype,
                ),
            )
            self._run_qsa(
                hidden_states,
                positions,
                query.view(-1, self.num_heads, self.head_dim),
                key.view(-1, self.num_kv_heads, self.head_dim),
                value.view(-1, self.num_kv_heads, self.head_dim),
                output,
                index_query=index_query,
                index_key=index_key,
            )
            return
        main_stream = torch.npu.current_stream()
        aux_stream = attention_calculation_stream()
        hidden_ready = main_stream.record_event()
        hidden_states.record_stream(aux_stream)
        positions.record_stream(aux_stream)
        if prepared is not None:
            prepared.quantized.record_stream(aux_stream)
            assert prepared.scale is not None
            prepared.scale.record_stream(aux_stream)
        # Submit the longer main GEMM before the auxiliary projection.
        qkv, _ = self.qkv_proj(hidden_states if prepared is None else prepared)
        with npu_stream_switch(aux_stream):
            aux_stream.wait_event(hidden_ready)
            projection_kwargs = {}
            if prepared is not None:
                projection_kwargs["prepared_input"] = PreparedLinearInput(
                    prepared.quantized[: metadata.num_actual_tokens],
                    prepared.scale[: metadata.num_actual_tokens],
                    prepared.output_dtype,
                )
            index_query, index_key = self.indexer.project_qk(
                hidden_states[: metadata.num_actual_tokens],
                positions[..., : metadata.num_actual_tokens],
                **projection_kwargs,
            )
            index_ready = aux_stream.record_event()
        index_query.record_stream(main_stream)
        index_key.record_stream(main_stream)

        query, key, value, projected_gate = self._project_qkv_gate(qkv, positions, gate_out=gate)
        if projected_gate is None:
            raise RuntimeError("QSA overlap requires an output gate")
        # This is a device-side dependency, not a host synchronize. Submit the
        # main projection/Norm/RoPE before joining the auxiliary projection.
        main_stream.wait_event(index_ready)
        self._run_qsa(
            hidden_states,
            positions,
            query.view(-1, self.num_heads, self.head_dim),
            key.view(-1, self.num_kv_heads, self.head_dim),
            value.view(-1, self.num_kv_heads, self.head_dim),
            output,
            index_query=index_query,
            index_key=index_key,
        )

    def _prepare_shared_qsa_input(self, hidden_states: torch.Tensor) -> PreparedLinearInput | None:
        """Share only identical row-local MXFP8 activation quantization.

        Keep custom communication wrappers, padded feature layouts and other
        quantization schemes on their established projection path.
        """
        from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod

        main = self.qkv_proj
        side = getattr(self.indexer, "index_qk_proj", None)
        if side is None or getattr(main, "custom_op", None) is not None:
            return None
        methods = [getattr(getattr(layer, "quant_method", None), "quant_method", None) for layer in (main, side)]
        if any(type(method) is not AscendW8A8MXFP8DynamicLinearMethod for method in methods):
            return None
        first, second = methods
        if (
            first.group_size != second.group_size
            or first.dynamic_mx_quant_scale_alg != second.dynamic_mx_quant_scale_alg
            or any(vars(layer).get("mxfp8_tp_padding", (0, 0)) != (0, 0) for layer in (main, side))
        ):
            return None
        prepared = first.prepare_input_for_overlap(main, hidden_states)
        if prepared is None or prepared.scale is None or prepared.scale.shape[0] != hidden_states.shape[0]:
            return None
        return prepared

    def _main_fused_norm_rope_eligible(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
    ) -> bool:
        section = getattr(self.rotary_emb, "mrope_section", None)
        return bool(
            self.attn_output_gate
            and qkv.dtype == torch.bfloat16
            and qkv.ndim == 2
            and qkv.is_contiguous()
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
        gate_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        # MTP FULL graph reuses the temporary rotary-cache workspace, so keep
        # the graph-safe decomposition for the draft layer.
        if self.layer_name.startswith("mtp.") or not self._main_fused_norm_rope_eligible(qkv, positions):
            result = super()._project_qkv_gate(qkv, positions)
            if gate_out is None:
                return result
            q, k, v, projected_gate = result
            if projected_gate is not None:
                gate_out.copy_(projected_gate.view_as(gate_out))
                projected_gate = gate_out.view(projected_gate.shape)
            return q, k, v, projected_gate

        cache = self.rotary_emb._match_cos_sin_cache_dtype(qkv)  # noqa: SLF001
        op_kwargs = dict(
            qkv=qkv,
            q_weight=self.q_norm.weight,
            k_weight=self.k_norm.weight,
            num_q_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            eps=self.q_norm.variance_epsilon,
            mrope_section=list(self.rotary_emb.mrope_section),
            is_interleaved=self.rotary_emb.mrope_interleaved,
            rope_dim=self.rotary_emb.rotary_dim,
            weight_offset=1.0,
        )
        if gate_out is None:
            return torch.ops.vllm.triton_split_qkv_rmsnorm_mrope(
                **op_kwargs,
                cos_sin=cache,
                positions=positions,
                has_gate=True,
            )
        flat_gate = gate_out.view(qkv.shape[0], -1)
        q, k, v = torch.ops.vllm.triton_split_qkv_rmsnorm_mrope_with_gate_out(
            **op_kwargs,
            cos_sin=cache,
            positions=positions,
            gate_output=flat_gate,
        )
        return q, k, v, flat_gate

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
        index_query: torch.Tensor | None = None,
        index_key: torch.Tensor | None = None,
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
            q, k, v, projected_gate = self._project_qkv_gate(qkv, positions, gate_out=gate)
            query = q.view(-1, self.num_heads, self.head_dim)
            key = k.view(-1, self.num_kv_heads, self.head_dim)
            value = v.view(-1, self.num_kv_heads, self.head_dim)
            if gate is None or projected_gate is None:
                raise RuntimeError("Fused QSA preparation requires an output gate")

        if query is None or key is None or value is None:
            raise RuntimeError("QSA preparation did not produce Q/K/V tensors")
        pcp_context = getattr(side_metadata, "pcp_context", None)
        write_key, write_value = key, value
        if pcp_context is not None:
            write_key, write_value = _gather_pcp_cache_rows(
                torch.stack((key, value), dim=1), pcp_context, main_metadata.slot_mapping.shape[0]
            ).unbind(dim=1)

        main_key_cache, main_value_cache = self.kv_cache
        main_key_cache = canonicalize_singleton_dim_strides(main_key_cache)
        main_value_cache = canonicalize_singleton_dim_strides(main_value_cache)
        can_fuse_main_store = bool(
            pcp_context is None
            and key.shape[1] == 1
            and value.shape[1] == 1
            and main_key_cache.ndim == 4
            and main_value_cache.shape == main_key_cache.shape
            and main_key_cache.shape[2] == 1
        )

        # Pack LI-v2 groups and store the main K/V rows in one Triton launch
        # when the non-PCP singleton-head cache contract is available.
        selected = self.indexer(
            hidden_states,
            positions,
            self.topk_indices_buffer[:num_tokens],
            attn=self,  # type: ignore[call-arg]
            main_key=key if can_fuse_main_store else None,
            main_value=value if can_fuse_main_store else None,
            main_key_cache=main_key_cache if can_fuse_main_store else None,
            main_value_cache=main_value_cache if can_fuse_main_store else None,
            main_slot_mapping=main_metadata.slot_mapping if can_fuse_main_store else None,
            projected_query=index_query,
            projected_key=index_key,
        )[0]
        if selected.shape != (num_tokens, self.indexer.output_width):
            raise RuntimeError("QSA indexer returned an invalid selection shape")
        if not can_fuse_main_store:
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
            )
        maybe_save_kv_layer_to_connector(self.layer_name, list(self.kv_cache))


def qwen4_exp_ascend_qsa_dualstream_with_output(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    output: torch.Tensor,
    gate: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    """Keep multi-stream QSA preparation inside an Ascend-owned op."""
    layer = get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)]
    if not isinstance(layer, AscendQwen4ExpQSAAttention):
        raise TypeError("QSA overlap requires an Ascend QSA owner")
    layer._forward_dualstream_with_output(hidden_states, positions, output, gate)


direct_register_custom_op(
    op_name="qwen4_exp_ascend_qsa_dualstream_with_output",
    op_func=qwen4_exp_ascend_qsa_dualstream_with_output,
    mutates_args=["output", "gate"],
)


__all__ = ["AscendQSAIndexer", "AscendQwen4ExpQSAAttention"]
