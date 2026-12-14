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
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias, cast

import torch
from torch import nn
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed import get_pcp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper

# Upstream model and QSA import each other; initialize the model first when
# this submodule is imported directly, independently of lazy package exports.
from vllm.models.qwen4_exp.amd import model as _upstream_model  # noqa: F401
from vllm.models.qwen4_exp.amd import qsa as upstream_qsa
from vllm.platforms import current_platform
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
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
from vllm_ascend.ops.linear import AscendMergedColumnParallelLinear
from vllm_ascend.ops.triton.linearnorm import split_qkv_rmsnorm_mrope as _qsa_split_prepare  # noqa: F401
from vllm_ascend.ops.triton.qwen4_exp import gate as _qsa_gate  # noqa: F401
from vllm_ascend.ops.triton.qwen4_exp import qsa_rmsnorm_mrope as _qsa_rmsnorm_mrope  # noqa: F401
from vllm_ascend.ops.triton.qwen4_exp.qsa import (
    qsa_compress_groups_with_ratio as qsa_compress_groups_with_ratio_fused,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa import (
    qsa_store_cache_rows as qsa_store_cache_rows_fused,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa import (
    qsa_store_key_position_rows as qsa_store_key_position_rows_fused,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa import (
    qsa_store_packed_key_position_rows as qsa_store_packed_key_position_rows_fused,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_compressed_cache import (
    try_qsa_compress_groups_norm_rope_store,
)
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput

from .attention_dispatch import build_qsa_request_plan, dispatch_qsa_attention
from .capabilities import use_qsa_hotpath
from .gbsa import GBSA_PAGE_SIZE, qsa_gbsa_attention
from .lightning_indexer import QSAIndexerMetadataProtocol, qsa_select_paged_tokens_lightning_v2
from .qsa_projection_quant import (
    can_fuse_qsa_mxfp8_qkv_indexer_projection,
    can_fuse_qsa_qkv_indexer_projection,
    can_fuse_qsa_separate_projection_prepare,
    can_reuse_qsa_dynamic_quant,
    can_share_qsa_quant_input,
    prepare_qsa_dynamic_quant,
    qsa_dynamic_quant_prefix,
)
from .topk_buffer import share_topk_buffer

if TYPE_CHECKING:
    import vllm.models.qwen4_exp.amd.qsa_indexer as upstream_indexer
    import vllm.models.qwen4_exp.common.qsa_indexer as qsa_indexer
    from vllm.models.qwen4_exp.common.qsa import Qwen4ExpQSAMetadata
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


def _allow_qsa_source_row_map(skip_topk: bool) -> bool:
    """Defer PCP row restoration only for plain eager execution.

    Fused consumers can read rank-major gathered rows through source_row_map
    without materializing an index_select. A captured full graph cannot retain
    a request-specific map, so graph warmup/capture keeps logical-order rows.
    """
    if not use_qsa_hotpath() or skip_topk:
        return False
    if is_forward_context_available() and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE:
        return False
    npu = getattr(torch, "npu", None)
    is_capturing = getattr(npu, "is_current_stream_capturing", None)
    return not (callable(is_capturing) and is_capturing())


class AscendQwen4ExpQSAQKVIndexerLinear(AscendMergedColumnParallelLinear):
    """Load main QKV and replicated Indexer QK into one column projection.

    For MXFP8, weight and per-group scale rows use the same shard mapping.
    The quantization scheme transforms the complete logical tensors to NZ
    only after all four checkpoint shards have been loaded.
    """

    def __init__(self, qkv_proj: nn.Module, index_size: int) -> None:
        self.num_kv_head_replicas = qkv_proj.num_kv_head_replicas
        super().__init__(
            input_size=qkv_proj.input_size,
            output_sizes=[*qkv_proj.output_sizes, index_size * qkv_proj.tp_size],
            bias=False,
            params_dtype=qkv_proj.params_dtype,
            quant_config=qkv_proj.quant_config,
            prefix=qkv_proj.prefix,
        )

    def _load_shard(
        self,
        loader: Callable[..., None],
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: int | tuple[int, ...] | None,
    ) -> None:
        tp_rank = self.tp_rank
        param_tp_rank = getattr(param, "tp_rank", None)
        if loaded_shard_id == 3:
            shard_rank = 0
        elif loaded_shard_id in (1, 2):
            shard_rank = tp_rank // self.num_kv_head_replicas
        else:
            shard_rank = tp_rank
        self.tp_rank = shard_rank
        if param_tp_rank is not None:
            param.tp_rank = shard_rank
        try:
            loader(param, loaded_weight, loaded_shard_id)
        finally:
            self.tp_rank = tp_rank
            if param_tp_rank is not None:
                param.tp_rank = param_tp_rank

    def weight_loader(self, param, loaded_weight, loaded_shard_id=None) -> None:
        self._load_shard(super().weight_loader, param, loaded_weight, loaded_shard_id)

    def weight_loader_v2(self, param, loaded_weight, loaded_shard_id=None) -> None:
        self._load_shard(super().weight_loader_v2, param, loaded_weight, loaded_shard_id)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> Iterable[str]:
        def remap_shards():
            for name, weight in weights:
                shard_id = getattr(weight, "shard_id", None)
                if isinstance(shard_id, str):
                    weight = weight.detach()
                    weight.shard_id = {"q": 0, "k": 1, "v": 2}[shard_id]
                yield name, weight

        return super().load_weights(remap_shards())


def _gather_pcp_cache_rows(
    rows: torch.Tensor, pcp_context: "AscendPCPAttentionContext", num_write_tokens: int
) -> torch.Tensor:
    gathered, source_row_map = _gather_pcp_cache_rows_for_store(
        rows,
        pcp_context,
        num_write_tokens,
        allow_source_row_map=False,
    )
    assert source_row_map is None
    return gathered


def _gather_pcp_cache_rows_for_store(
    rows: torch.Tensor,
    pcp_context: "AscendPCPAttentionContext",
    num_write_tokens: int,
    *,
    allow_source_row_map: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Gather PCP rows, optionally deferring logical-order restoration."""
    if rows.shape[0] != pcp_context.local_num_tokens:
        raise ValueError("QSA PCP cache input must include the rank-local padding")
    gathered, _ = all_gather_async(rows.contiguous(), get_pcp_group(), async_op=False)
    restore_idx = pcp_context.hidden_restore_idx[:num_write_tokens]
    source_row_map = None
    if (
        allow_source_row_map
        and restore_idx.shape == (num_write_tokens,)
        and restore_idx.dtype == torch.int64
        and restore_idx.device == gathered.device
        and restore_idx.is_contiguous()
        and (not num_write_tokens or gathered.shape[0] > 0)
    ):
        source_row_map = restore_idx
    if source_row_map is None:
        return gathered.index_select(0, restore_idx), None
    return gathered, source_row_map


def _qsa_cache_store_view(cache: torch.Tensor) -> torch.Tensor:
    """Expose dense per-token KV heads without copying descriptor pages.

    Leave incompatible layouts unchanged so the joint-store eligibility check
    selects the existing fallback rather than materializing a contiguous cache.
    """
    if cache.ndim == 4 and cache.shape[2] > 1 and cache.stride(2) == cache.shape[3] * cache.stride(3):
        return cache.view(cache.shape[0], cache.shape[1], 1, -1)
    return cache


def _store_qsa_cache_rows(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
    source_row_map: torch.Tensor | None = None,
) -> None:
    """Store rows with the fused kernel without compacting a strided cache."""
    if cache.shape[2] > 1:
        # A QSA page keeps each token's KV heads adjacent in memory.
        cache = cache.view(cache.shape[0], cache.shape[1], 1, -1)
        rows = rows.flatten(1)
    flat_slots = slot_mapping.reshape(-1)
    if source_row_map is None:
        qsa_store_cache_rows_fused(cache, flat_slots, rows)
    else:
        qsa_store_cache_rows_fused(cache, flat_slots, rows, source_row_map)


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
    *,
    source_row_map: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool completed groups with the fused QSA compression kernel."""
    args = (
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
    if source_row_map is None:
        return qsa_compress_groups_with_ratio_fused(*args)
    return qsa_compress_groups_with_ratio_fused(*args, source_row_map=source_row_map)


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

    @property
    def output_width(self) -> int:
        """Return the hardware-supported selection-row width."""
        if use_qsa_hotpath():
            return self.token_topk // self.compress_ratio + self.compress_ratio - 1
        return self.token_topk + self.compress_ratio - 1

    if TYPE_CHECKING:
        raw_key_cache: QSARawKeyCache
        compressed_key_cache: qsa_indexer.QSACompressedKeyCache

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
    ) -> bool:
        return bool(
            tensor.dtype == torch.bfloat16
            and tensor.ndim == 3
            and tensor.shape[-1] == self.index_head_dim == 128
            and self.k_layernorm.weight.dtype == tensor.dtype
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
        direct_rotary = (
            tensor.shape[0] >= 2
            and cache.ndim == 2
            and cache.shape[0] > 0
            and cache.stride(-1) == 1
            and positions.dtype in (torch.int32, torch.int64)
            and positions.device == tensor.device
        )
        if direct_rotary:
            cos_sin = cache
        else:
            safe_positions = positions.clamp(0, cache.shape[0] - 1).contiguous()
            cos_sin = cache[safe_positions]
        return torch.ops.vllm.triton_qsa_rmsnorm_mrope(
            tensor=tensor,
            weight=norm.weight,
            cos_sin=cos_sin,
            eps=norm.variance_epsilon,
            mrope_section=list(self.rotary_emb.mrope_section) if positions.ndim == 2 else [],
            rope_dim=self.rotary_emb.rotary_dim,
            **({"positions": positions} if direct_rotary else {}),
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
        prepared_input: PreparedLinearInput | None = None,
        main_key: torch.Tensor | None = None,
        main_value: torch.Tensor | None = None,
        main_key_cache: torch.Tensor | None = None,
        main_value_cache: torch.Tensor | None = None,
        main_slot_mapping: torch.Tensor | None = None,
        main_source_row_map: torch.Tensor | None = None,
        projected_index_query: torch.Tensor | None = None,
        projected_index_key: torch.Tensor | None = None,
        indexer_pcp_payload: torch.Tensor | None = None,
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
            if prepared_input is not None:
                prepared_input = qsa_dynamic_quant_prefix(prepared_input, num_tokens)
        if projected_index_query is None or projected_index_key is None:
            projection_input = hidden_states if prepared_input is None else prepared_input
            query, token_k = self.project_qk(projection_input, positions)
        else:
            query, token_k = projected_index_query, projected_index_key
            if not pcp_active:
                # Fused projection can retain graph/DP padding even though the
                # caller supplies a live-row selection buffer. Match the normal
                # project_qk path's trimmed input contract without a device copy.
                query = query[:num_tokens]
                token_k = token_k[:num_tokens]
        self._update_and_compress(
            token_k,
            positions,
            raw_metadata,
            compressed_metadata,
            pcp_payload=indexer_pcp_payload,
        )

        if self.skip_topk:
            if out is None:
                raise RuntimeError("QSA top-k reuse requires an output buffer")
            return out, None
        return (
            self._select(
                query[:num_tokens] if pcp_active else query,
                compressed_metadata,
                out,
                main_key=main_key,
                main_value=main_value,
                main_key_cache=main_key_cache,
                main_value_cache=main_value_cache,
                main_slot_mapping=main_slot_mapping,
                main_source_row_map=main_source_row_map,
            ),
            None,
        )

    def project_qk(
        self,
        hidden_states: torch.Tensor | PreparedLinearInput,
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
        if self._fused_norm_rope_eligible(q, positions):
            q = self._fused_norm_rope(q, self.q_layernorm, positions)
        else:
            # Reuse the already projected tensor, including prepared INT8 input.
            q = upstream_indexer.apply_qsa_rmsnorm(self.q_layernorm, q.reshape(-1, self.index_head_dim)).reshape_as(q)
            q = upstream_indexer.apply_qsa_rope(self.rotary_emb, positions, q)
            q = q.to(self.indexer_dtype)
        return q, token_k.reshape(-1, 1, self.index_head_dim)

    def _update_and_compress(
        self,
        token_k: torch.Tensor,
        positions: torch.Tensor,
        raw_metadata: QSAIndexerMetadataProtocol,
        compressed_metadata: QSAIndexerMetadataProtocol,
        *,
        pcp_payload: torch.Tensor | None = None,
    ) -> None:
        pcp_context = getattr(raw_metadata, "pcp_context", None)
        source_row_map = None
        packed_rows = None
        if pcp_context is not None:
            if TYPE_CHECKING:
                raw_metadata = cast(_PCPQSAIndexerMetadata, raw_metadata)
                compressed_metadata = cast(_PCPQSAIndexerMetadata, compressed_metadata)
            raw_metadata = raw_metadata.write_metadata
            compressed_metadata = compressed_metadata.write_metadata
            num_write_tokens = raw_metadata.num_actual_tokens
            allow_source_row_map = _allow_qsa_source_row_map(self.skip_topk)
            if pcp_payload is not None:
                gathered_payload, source_row_map = _gather_pcp_cache_rows_for_store(
                    pcp_payload,
                    pcp_context,
                    num_write_tokens,
                    allow_source_row_map=allow_source_row_map,
                )
                packed_rows = gathered_payload
            else:
                token_k, source_row_map = _gather_pcp_cache_rows_for_store(
                    token_k,
                    pcp_context,
                    num_write_tokens,
                    allow_source_row_map=allow_source_row_map,
                )
            if pcp_payload is None and self.raw_key_cache.rope_position_cache is not None:
                gathered_positions, position_source_row_map = _gather_pcp_cache_rows_for_store(
                    positions.movedim(-1, 0),
                    pcp_context,
                    num_write_tokens,
                    allow_source_row_map=source_row_map is not None,
                )
                if source_row_map is not None and position_source_row_map is None:
                    # Both raw tensors must use the same source-row layout.
                    token_k = token_k.index_select(0, source_row_map)
                    source_row_map = None
                positions = gathered_positions.movedim(0, -1)
        num_tokens = raw_metadata.num_actual_tokens
        raw_key_cache = self.raw_key_cache.key_cache
        rope_position_cache = self.raw_key_cache.rope_position_cache
        if packed_rows is not None:
            raw_rows = packed_rows.view(torch.bfloat16).reshape(packed_rows.shape[0], 1, -1)
            position_rows = packed_rows
        elif rope_position_cache is None:
            position_rows = raw_metadata.logical_positions.view(-1, 1, 1).expand(-1, 1, 3)
        else:
            position_rows = qsa_indexer.canonical_qsa_rope_positions(positions)
            if source_row_map is None:
                position_rows = position_rows[:num_tokens]
            position_rows = position_rows.to(device=raw_key_cache.device)
        if packed_rows is None:
            raw_rows = token_k if source_row_map is not None else token_k[:num_tokens]
        compressed_cache = self.compressed_key_cache.kv_cache
        compressed_slots = compressed_metadata.slot_mapping
        compression_args = (
            raw_rows,
            position_rows,
            raw_key_cache,
            raw_metadata.block_table,
            raw_metadata.token_to_req,
            raw_metadata.query_start_loc,
            raw_metadata.logical_positions,
            compressed_slots,
            self.compress_ratio,
            rope_position_cache,
        )
        fused = False
        compression_kwargs = {} if source_row_map is None else {"source_row_map": source_row_map}
        if (
            self.compress_ratio == 4
            and (packed_rows is not None or self._fused_norm_rope_eligible(raw_rows, positions))
            # Packed PCP rows already carry canonical MRoPE positions.
            and (packed_rows is not None or rope_position_cache is None or positions.ndim in (1, 2))
        ):
            norm = self.k_layernorm
            rotary_cache = self.rotary_emb._match_cos_sin_cache_dtype(raw_rows)  # noqa: SLF001
            fused = try_qsa_compress_groups_norm_rope_store(
                *compression_args,
                norm.weight,
                rotary_cache,
                compressed_cache,
                norm.variance_epsilon,
                **({"packed_payload": packed_rows} if packed_rows is not None else {}),
                **compression_kwargs,
            )
        if not fused:
            if packed_rows is not None:
                key_words = packed_rows[:, : self.index_head_dim // 2]
                token_k = key_words.view(torch.bfloat16).reshape(-1, 1, self.index_head_dim)
                positions = packed_rows[:, self.index_head_dim // 2 :].movedim(0, 1)
                position_rows = qsa_indexer.canonical_qsa_rope_positions(positions).to(device=raw_key_cache.device)
                raw_rows = token_k if source_row_map is not None else token_k[:num_tokens]
                compression_args = (
                    raw_rows,
                    position_rows,
                    raw_key_cache,
                    raw_metadata.block_table,
                    raw_metadata.token_to_req,
                    raw_metadata.query_start_loc,
                    raw_metadata.logical_positions,
                    compressed_slots,
                    self.compress_ratio,
                    rope_position_cache,
                )
                packed_rows = None
            pooled, first_positions = _compress_qsa_groups(*compression_args, **compression_kwargs)
            normalized = self.normalize_compressed_keys(pooled, first_positions)
            _store_qsa_cache_rows(compressed_cache, compressed_slots, normalized)
        if use_qsa_hotpath() and rope_position_cache is not None:
            if packed_rows is not None:
                packed_store_args = (
                    raw_key_cache,
                    rope_position_cache,
                    raw_metadata.slot_mapping,
                    packed_rows,
                )
                if source_row_map is None:
                    qsa_store_packed_key_position_rows_fused(*packed_store_args)
                else:
                    qsa_store_packed_key_position_rows_fused(*packed_store_args, source_row_map)
            else:
                raw_store_args = (
                    raw_key_cache,
                    rope_position_cache,
                    raw_metadata.slot_mapping,
                    raw_rows,
                    position_rows,
                )
                if source_row_map is None:
                    qsa_store_key_position_rows_fused(*raw_store_args)
                else:
                    qsa_store_key_position_rows_fused(*raw_store_args, source_row_map)
        else:
            raw_store_args = (raw_key_cache, raw_metadata.slot_mapping, raw_rows)
            if source_row_map is None:
                _store_qsa_cache_rows(*raw_store_args)
            else:
                _store_qsa_cache_rows(*raw_store_args, source_row_map)
            if rope_position_cache is not None:
                position_store_args = (rope_position_cache, raw_metadata.slot_mapping, position_rows)
                if source_row_map is None:
                    _store_qsa_cache_rows(*position_store_args)
                else:
                    _store_qsa_cache_rows(*position_store_args, source_row_map)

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
        main_source_row_map: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logger.info_once(
            "QSA is using native request-batched LightningIndexerV2 through the CANN Torch interface (page_size=%d).",
            self.compressed_key_cache.kv_cache.shape[1],
        )
        main_store_args = (main_key, main_value, main_key_cache, main_value_cache, main_slot_mapping)
        if not use_qsa_hotpath() or any(arg is None for arg in main_store_args):
            return qsa_select_paged_tokens_lightning_v2(
                query,
                self.compressed_key_cache.kv_cache,
                metadata,
                self.token_topk,
                self.compress_ratio,
                out,
            )
        return qsa_select_paged_tokens_lightning_v2(
            query,
            self.compressed_key_cache.kv_cache,
            metadata,
            self.token_topk,
            self.compress_ratio,
            out,
            main_key=main_key,
            main_value=main_value,
            main_key_cache=main_key_cache,
            main_value_cache=main_value_cache,
            main_slot_mapping=main_slot_mapping,
            main_source_row_map=main_source_row_map,
        )


class AscendQSAImpl(AttentionImplBase[Any]):
    uses_prepared_gbsa_metadata = False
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
        *,
        source_row_map: torch.Tensor | None = None,
    ) -> None:
        del layer
        key_cache, value_cache = kv_cache
        key_store_args = (key_cache, slot_mapping, key)
        value_store_args = (value_cache, slot_mapping, value)
        if source_row_map is None:
            _store_qsa_cache_rows(*key_store_args)
            _store_qsa_cache_rows(*value_store_args)
        else:
            _store_qsa_cache_rows(*key_store_args, source_row_map)
            _store_qsa_cache_rows(*value_store_args, source_row_map)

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
    ) -> torch.Tensor:
        # The base ABI forwards only `token_to_req`; the GBSA kernel also
        # needs the indexer-side positions/lengths, supplied by the Ascend
        # owner. Fail loudly rather than silently reading the wrong rows.
        if logical_positions is None or seq_lens is None:
            raise NotImplementedError(
                "Ascend QSA GBSA attention needs the indexer metadata; call it through AscendQwen4ExpQSAAttention."
            )
        result = self._dispatch_qsa(
            layer,
            query,
            kv_cache,
            attn_metadata,
            output,
            token_to_req,
            logical_positions,
            seq_lens,
        )

        return result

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
    ) -> torch.Tensor:
        """Run the GBSA attention path selected for this step."""
        num_tokens = attn_metadata.num_actual_tokens
        request_plan = getattr(attn_metadata, "qsa_request_plan", None)
        # Native GBSA writes all dispatched live rows, including empty sparse
        # selections. Only graph padding or holes in an unverified plan need
        # initialization; do not clear live attention output redundantly.
        if num_tokens == 0:
            output.zero_()
            return output
        if request_plan is not None and getattr(request_plan, "covered_rows", -1) != num_tokens:
            output.zero_()
        elif output.shape[0] > num_tokens:
            output[num_tokens:].zero_()
        selected_indices = layer.topk_indices_buffer[:num_tokens]
        packed_width = layer.indexer.token_topk // layer.indexer.compress_ratio + layer.indexer.compress_ratio - 1
        compact_indices = selected_indices[:, :packed_width]
        key_cache, value_cache = kv_cache
        key_cache = canonicalize_singleton_dim_strides(key_cache)
        value_cache = canonicalize_singleton_dim_strides(value_cache)
        from .gbsa import ordered_qsa
        assert not getattr(attn_metadata, "pcp_full_graph", False)
        is_fg = bool(
            _qsa_full_graph_replay.get()
            or getattr(attn_metadata, "qsa_graph_query_offsets", None) is not None
        )
        cu = getattr(attn_metadata, "qsa_request_cu_q", None)
        bound = getattr(attn_metadata, "q4_eager_length_bound", None)
        if (not is_fg and (num_tokens >= 256 or getattr(attn_metadata, "q4_prefill_rows", None) is not None)
                and not layer.indexer.skip_topk and cu is not None
                and compact_indices.shape[1] == 515 and isinstance(bound, int) and bound > 0
                and cu.numel() == seq_lens.numel() + 1 and attn_metadata.block_table.shape[0] == seq_lens.numel()):
            from .gbsa import qsa_gbsa_attention
            from q4_sparse_attention import sparse_rows
            if not getattr(self, "_q4_packed_prefill_reported", False):
                self._q4_packed_prefill_reported = True
                logger.info("Q4_PACKED_STABLE_PREFILL rows=%s requests=%s bound=%s", num_tokens, seq_lens.numel(), bound)
            q, r, p, out = query[:num_tokens], token_to_req[:num_tokens], logical_positions[:num_tokens], output[:num_tokens]
            table = attn_metadata.block_table[:, :(bound + 127) // 128]
            groups = getattr(attn_metadata, "q4_prefill_rows", None)
            if groups is not None:
                from q4_prefill_rows import run_groups
                if num_tokens < 256 and groups[0] is not None:
                    from .gbsa import _ordered_qsa_gbsa
                    _ordered_qsa_gbsa(q,key_cache,value_cache,compact_indices,table,r,p,seq_lens,out,dense_only=True)
                    groups=(None,groups[1],groups[2])
                return run_groups(groups,q,key_cache,value_cache,compact_indices,table,p,out)
            qsa_gbsa_attention(q, key_cache, value_cache, compact_indices, table, r, p, seq_lens, out,
                               query_start_loc=cu, max_query_len=max(attn_metadata.max_query_len, 1),
                               dense_only=bound > 2048, packed_stable=True)
            if bound > 2048:
                sparse_rows(q, key_cache, value_cache, compact_indices, table, r, p, seq_lens, out)
            return out
        from q4_dense_decode import decode_scope, dense_decode
        bank = decode_scope.get()
        if (bank is not None and is_fg and num_tokens > 0 and not layer.indexer.skip_topk
                and compact_indices.shape[1] == 515 and key_cache.shape[1] == 128):
            from q4_sparse_attention import sparse_rows
            q = query[:num_tokens]
            r, p = token_to_req[:num_tokens], logical_positions[:num_tokens]
            out = output[:num_tokens]
            from q4_decode_classes import long_capture
            only_long = long_capture.get()
            if not only_long:
                dense_decode(q, key_cache, value_cache, attn_metadata.block_table, r, p, seq_lens, out, bank)
            from q4_decode_classes import dense_capture
            if not dense_capture.get():
                sparse_rows(q, key_cache, value_cache, compact_indices, attn_metadata.block_table,
                            r, p, seq_lens, out, compact=True, long_only=only_long)
            return out
        from q4_decode_classes import dense_capture
        from q4_decode_classes import long_capture
        if long_capture.get() and is_fg and not layer.indexer.skip_topk and compact_indices.shape[1] == 515:
            from q4_sparse_attention import sparse_rows
            out = output[:num_tokens]
            return sparse_rows(query[:num_tokens], key_cache, value_cache, compact_indices, attn_metadata.block_table,
                               token_to_req[:num_tokens], logical_positions[:num_tokens], seq_lens, out, compact=True, long_only=True)
        if dense_capture.get() and is_fg and not layer.indexer.skip_topk and compact_indices.shape[1] == 515:
            from .gbsa import _ordered_qsa_gbsa
            return _ordered_qsa_gbsa(
                query[:num_tokens], key_cache, value_cache, compact_indices,
                attn_metadata.block_table, token_to_req[:num_tokens],
                logical_positions[:num_tokens], seq_lens, output[:num_tokens], dense_only=True,
            )
        result = ordered_qsa(
            query[:num_tokens], key_cache, value_cache, compact_indices,
            attn_metadata.block_table, token_to_req[:num_tokens],
            logical_positions[:num_tokens], seq_lens, output[:num_tokens],
            max_seq_len=getattr(attn_metadata, "q4_eager_length_bound", None),
            is_full_graph=is_fg,
        )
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
        if for_capture or full_pcp_graph:
            return metadata
        from q4_decode_classes import eager_bound
        metadata.q4_eager_length_bound = eager_bound.get() or common_attn_metadata.max_seq_len
        phases = common_attn_metadata.is_prefilling
        if phases is None or phases.device.type != "cpu":
            raise ValueError("QSA phase dispatch requires scheduler CPU is_prefilling metadata")
        if any(phases.tolist()):
            metadata.qsa_request_plan = build_qsa_request_plan(
                common_attn_metadata.query_start_loc_cpu,
                common_attn_metadata.num_actual_tokens,
                phases,
            )
        # A packed query segment is the causal suffix of its request. Graph
        # padding and PCP sharding can break that relationship.
        if not full_graph_mode and pcp_context is None and getattr(common_attn_metadata, "graph_pad_size", -1) < 0:
            n = common_attn_metadata.num_reqs
            starts = common_attn_metadata.query_start_loc_cpu[: n + 1].tolist()
            from q4_prefill_rows import prompt_spans as scheduler_spans
            spans = scheduler_spans.get()
            sparse_prompt = spans is not None and any(start < cut and start+count > 2048
                                                        for start,count,cut in spans)
            if (
                # A one-row interrupted prompt still needs the actor's prompt attention.
                0 < n <= metadata.num_actual_tokens and (n < metadata.num_actual_tokens or sparse_prompt)
                and n == metadata.block_table.shape[0]
                and len(starts) == n + 1
                and starts[0] == 0
                and starts[-1] == metadata.num_actual_tokens
                and all(end > start for start, end in zip(starts, starts[1:]))
            ):
                metadata.qsa_request_cu_q = common_attn_metadata.query_start_loc[: n + 1].to(torch.int64)
                from q4_prefill_rows import prompt_spans as scheduler_spans
                from q4_prefill_rows import make_groups
                metadata.q4_prefill_rows = make_groups(scheduler_spans.get(), metadata.num_actual_tokens,
                                                        metadata.qsa_request_cu_q.device)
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
        self.fuse_indexer_projection = False
        if vllm_config.parallel_config.prefill_context_parallel_size == 1:
            super().__init__(vllm_config=vllm_config, **kwargs)
            # Rebind as each layer is constructed to limit live allocations.
            share_topk_buffer(self)
        else:
            # Upstream constructs token-local projections and cache owners. The
            # Ascend forward and metadata builders handle the PCP layout.
            local_config = copy(vllm_config)
            local_config.parallel_config = copy(vllm_config.parallel_config)
            local_config.parallel_config.prefill_context_parallel_size = 1
            super().__init__(vllm_config=local_config, **kwargs)
            # The raw/compressed cache owners were built by the same local constructor.
            self.indexer.configure_pcp_cache_backends(vllm_config)
        if (
            use_qsa_hotpath()
            and vllm_config.lora_config is None
            and (
                can_fuse_qsa_qkv_indexer_projection(self.qkv_proj, self.indexer.index_qk_proj)
                or can_fuse_qsa_mxfp8_qkv_indexer_projection(self.qkv_proj, self.indexer.index_qk_proj)
            )
        ):
            self.index_qk_size = self.indexer.index_qk_proj.output_size
            self.main_qkv_size = 2 * self.q_size + 2 * self.kv_size
            self.qkv_proj = AscendQwen4ExpQSAQKVIndexerLinear(self.qkv_proj, self.index_qk_size)
            del self.indexer.index_qk_proj
            self.fuse_indexer_projection = True

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = None
        if self.fuse_indexer_projection:
            mapper = WeightsMapper(orig_to_new_stacked={"indexer.index_qk_proj.": ("qkv_proj.", 3)})
        return AutoWeightsLoader(self).load_weights(weights, mapper=mapper)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        projection_eligible = self.fuse_indexer_projection or can_reuse_qsa_dynamic_quant(
            self.qkv_proj, self.indexer.index_qk_proj
        )
        if (
            not self.attn_output_gate
            or (hidden_states.shape[0] > 256 and not use_qsa_hotpath())
            or hidden_states.device.type != "npu"
            or not can_share_qsa_quant_input(hidden_states)
            or not projection_eligible
        ):
            return super().forward(positions, hidden_states)

        rows = hidden_states.shape[0]
        output = hidden_states.new_empty((rows, self.num_heads, self.head_dim))
        gate = torch.empty_like(output)
        layer_name = _encode_layer_name(self.layer_name)
        if current_platform.opaque_attention_op():
            torch.ops.vllm.ascend_qsa_shared_dynamic_quant(hidden_states, positions, output, gate, layer_name)
        else:
            _qsa_shared_dynamic_quant_with_output(hidden_states, positions, output, gate, layer_name)
        flat_output = output.view(rows, -1)
        if use_qsa_hotpath():
            torch.ops.vllm.qwen4_exp_ascend_qsa_sigmoid_mul_(
                flat_output,
                gate.view(rows, -1),
                # Shape is available during Dynamo tracing. Reading runtime
                # attention metadata here folds its profiling value (zero)
                # into the compiled graph and clears every decoded QSA row.
                # _dispatch_qsa already initializes graph-padding output, and
                # the projection writes the gate for every physical row.
                rows,
            )
            gated = flat_output
        else:
            gated = flat_output * torch.sigmoid(gate.view(rows, -1))
        result, _ = self.o_proj(gated)
        return result

    def _main_fused_norm_rope_eligible(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
    ) -> bool:
        section = getattr(self.rotary_emb, "mrope_section", None)
        return bool(
            use_qsa_hotpath()
            and self.attn_output_gate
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

    def _project_qkv_indexer_gate(
        self,
        projection: torch.Tensor,
        positions: torch.Tensor,
        gate_out: torch.Tensor,
        index_projection: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepare main QKV and Indexer QK, preserving packed PCP outputs."""
        cache = self.rotary_emb._match_cos_sin_cache_dtype(projection)  # noqa: SLF001
        return torch.ops.vllm.triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out(
            projection=projection,
            q_weight=self.q_norm.weight,
            k_weight=self.k_norm.weight,
            index_q_weight=self.indexer.q_layernorm.weight,
            cos_sin=cache,
            positions=positions,
            gate_output=gate_out.view(projection.shape[0], -1),
            num_q_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            index_num_q_heads=self.indexer.index_n_heads,
            index_head_size=self.indexer.index_head_dim,
            eps=self.q_norm.variance_epsilon,
            index_eps=self.indexer.q_layernorm.variance_epsilon,
            mrope_section=list(self.rotary_emb.mrope_section),
            rope_dim=self.rotary_emb.rotary_dim,
            index_projection=index_projection,
        )

    def bind_kv_cache(self, kv_cache: QSAKVCache) -> None:
        self.kv_cache = kv_cache

    @staticmethod
    def _can_fuse_main_kv_store(
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        num_tokens: int,
        pcp_context: object | None,
        skip_topk: bool,
    ) -> bool:
        """Check the LIv2 pack-and-store contract without reading device data."""
        if not use_qsa_hotpath() or skip_topk:
            return False
        if key.ndim not in (2, 3) or value.shape != key.shape:
            return False
        # Flatten local KV heads only when their inner storage is dense. Outer
        # row strides remain supported by the pack/store kernel; no copy needed.
        if key.ndim == 3 and any(t.stride(2) != 1 or t.stride(1) != t.shape[2] for t in (key, value)):
            return False
        row_width = key.shape[-1] if key.ndim == 2 else key.shape[1] * key.shape[2]
        if min(key.shape[0], value.shape[0], slot_mapping.numel()) < num_tokens:
            return False
        if key_cache.ndim != 4 or value_cache.shape != key_cache.shape:
            return False
        if not all(key_cache.shape) or key_cache.shape[2] != 1 or key_cache.shape[3] != row_width:
            return False
        if not (key.dtype == value.dtype == key_cache.dtype == value_cache.dtype):
            return False
        if not (key.device == value.device == key_cache.device == value_cache.device == slot_mapping.device):
            return False
        return slot_mapping.dtype in (torch.int32, torch.int64)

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
        prepared_input: PreparedLinearInput | None = None,
        fused_projection: torch.Tensor | None = None,
        index_projection: torch.Tensor | None = None,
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
        # that projection itself; Ascend materializes Q/K/V and gate through
        # the inherited projection before its separate indexer preparation
        # and the existing cache/update transaction.
        projected_index_query = None
        projected_index_key = None
        indexer_pcp_payload = None
        main_kv_payload = None
        if fused_projection is not None:
            if gate is None:
                raise RuntimeError("Fused QSA projection preparation requires an output gate")
            q, main_kv_payload, projected_index_query, projected_index_key, indexer_pcp_payload = (
                self._project_qkv_indexer_gate(fused_projection, positions, gate, index_projection)
            )
            query = q.view(-1, self.num_heads, self.head_dim)
            key = main_kv_payload[:, 0].view(-1, self.num_kv_heads, self.head_dim)
            value = main_kv_payload[:, 1].view(-1, self.num_kv_heads, self.head_dim)
        elif qkv is not None:
            if gate is None:
                raise RuntimeError("Fused QSA preparation requires an output gate")
            q, k, v, projected_gate = self._project_qkv_gate(qkv, positions, gate_out=gate)
            query = q.view(-1, self.num_heads, self.head_dim)
            key = k.view(-1, self.num_kv_heads, self.head_dim)
            value = v.view(-1, self.num_kv_heads, self.head_dim)
            if projected_gate is None:
                raise RuntimeError("Fused QSA preparation requires an output gate")

        if query is None or key is None or value is None:
            raise RuntimeError("QSA preparation did not produce Q/K/V tensors")
        pcp_context = getattr(side_metadata, "pcp_context", None)
        main_key_cache, main_value_cache = (_qsa_cache_store_view(cache) for cache in self.kv_cache)
        write_key, write_value = key, value
        source_row_map = None
        if pcp_context is not None:
            local_main_kv = main_kv_payload
            if local_main_kv is None:
                local_main_kv = torch.stack((key, value), dim=1)
            gathered_main_kv, source_row_map = _gather_pcp_cache_rows_for_store(
                local_main_kv,
                pcp_context,
                main_metadata.slot_mapping.shape[0],
                allow_source_row_map=_allow_qsa_source_row_map(self.indexer.skip_topk),
            )
            write_key, write_value = gathered_main_kv.unbind(dim=1)
        can_fuse_main_store = self._can_fuse_main_kv_store(
            write_key,
            write_value,
            main_key_cache,
            main_value_cache,
            main_metadata.slot_mapping,
            num_tokens,
            pcp_context,
            self.indexer.skip_topk,
        )
        if can_fuse_main_store and write_key.ndim == 3:
            write_key = write_key.flatten(1)
            write_value = write_value.flatten(1)
        fused_key_cache = canonicalize_singleton_dim_strides(main_key_cache) if can_fuse_main_store else None
        fused_value_cache = canonicalize_singleton_dim_strides(main_value_cache) if can_fuse_main_store else None

        # Main's indexer returns (selection, prepared main outputs).  On the
        # supported non-PCP layout, its LIv2 pack launch also stores main K/V.
        selected = self.indexer(
            hidden_states,
            positions,
            self.topk_indices_buffer[:num_tokens],
            attn=self,  # type: ignore[call-arg]
            prepared_input=prepared_input,
            main_key=write_key if can_fuse_main_store else None,
            main_value=write_value if can_fuse_main_store else None,
            main_key_cache=fused_key_cache if can_fuse_main_store else None,
            main_value_cache=fused_value_cache if can_fuse_main_store else None,
            main_slot_mapping=main_metadata.slot_mapping if can_fuse_main_store else None,
            main_source_row_map=source_row_map if can_fuse_main_store else None,
            projected_index_query=projected_index_query,
            projected_index_key=projected_index_key,
            indexer_pcp_payload=indexer_pcp_payload,
        )[0]
        if selected.shape != (num_tokens, self.indexer.output_width):
            raise RuntimeError("QSA indexer returned an invalid selection shape")
        if not can_fuse_main_store:
            cache_update_args = (
                self,
                write_key,
                write_value,
                self.kv_cache,
                main_metadata.slot_mapping,
            )
            if source_row_map is None:
                self.impl.do_kv_cache_update(*cache_update_args)
            else:
                self.impl.do_kv_cache_update(*cache_update_args, source_row_map=source_row_map)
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


def _qsa_shared_dynamic_quant_with_output(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    output: torch.Tensor,
    gate: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    # The activation and its scales live only within this opaque transaction.
    # The main and Indexer QBMM use the caller stream and their original weights.
    layer = get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)]
    if layer.fuse_indexer_projection:
        fused_projection, _ = layer.qkv_proj(hidden_states)
        layer._run_qsa(
            hidden_states,
            positions,
            None,
            None,
            None,
            output,
            gate=gate,
            fused_projection=fused_projection,
        )
        return
    prepared = prepare_qsa_dynamic_quant(layer.qkv_proj, hidden_states)
    qkv, _ = layer.qkv_proj(prepared)
    if (
        layer.use_fused_qsa_prepare
        and can_fuse_qsa_separate_projection_prepare(layer.qkv_proj, layer.indexer.index_qk_proj)
        # Eager MTP uses the same BF16 projection contract. During capture,
        # retain its established rotary-workspace fallback until the complete
        # MTP graph/cache lifetime is independently validated.
        and (not layer.layer_name.startswith("mtp.") or not torch.npu.is_current_stream_capturing())
        and layer._main_fused_norm_rope_eligible(qkv, positions)
    ):
        index_projection, _ = layer.indexer.index_qk_proj(prepared)
        layer._run_qsa(
            hidden_states,
            positions,
            None,
            None,
            None,
            output,
            gate=gate,
            fused_projection=qkv,
            index_projection=index_projection,
        )
        return
    if layer.use_fused_qsa_prepare:
        layer._run_qsa(hidden_states, positions, None, None, None, output, qkv=qkv, gate=gate, prepared_input=prepared)
    else:
        q, k, v, projected_gate = layer._project_qkv_gate(qkv, positions)
        rows = hidden_states.shape[0]
        query = q.view(rows, layer.num_heads, layer.head_dim)
        key = k.view(rows, layer.num_kv_heads, layer.head_dim)
        value = v.view(rows, layer.num_kv_heads, layer.head_dim)
        assert projected_gate is not None
        gate.copy_(projected_gate.view_as(gate))
        layer._run_qsa(hidden_states, positions, query, key, value, output, prepared_input=prepared)


direct_register_custom_op(
    op_name="ascend_qsa_shared_dynamic_quant",
    op_func=_qsa_shared_dynamic_quant_with_output,
    mutates_args=["output", "gate"],
)


__all__ = ["AscendQSAIndexer", "AscendQwen4ExpQSAAttention"]
