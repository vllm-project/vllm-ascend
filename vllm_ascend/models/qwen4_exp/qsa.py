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

import importlib
import math
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NoReturn, Protocol, TypeAlias, cast

import torch
from torch import nn
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.config.vllm import get_current_vllm_config_or_none
from vllm.distributed import (
    get_pcp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.model_executor.layers.linear import adjust_block_scale_shard, adjust_marlin_shard
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper
from vllm.model_executor.parameter import BlockQuantScaleParameter

# Upstream model and QSA import each other; initialize the model first when
# this submodule is imported directly, independently of lazy package exports.
from vllm.models.qwen4_exp.amd import model as _upstream_model  # noqa: F401
from vllm.models.qwen4_exp.amd import qsa as upstream_qsa
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    canonicalize_singleton_dim_strides,
    direct_register_custom_op,
    get_dtype_size,
)
from vllm.v1.attention.backend import AttentionBackend, AttentionCGSupport, AttentionImplBase, CommonAttentionMetadata
from vllm.v1.attention.backends.mla.compressor_utils import get_compressed_slot_mapping
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager, FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec, MLAAttentionSpec, SparseCacheRole
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.attention.context_parallel.sfa_dcp_utils import get_sfa_pcp_global_metadata
from vllm_ascend.attention.mxfp_v_scale import QSAMXFPVScale
from vllm_ascend.attention.utils import (
    has_requests_to_run_as_prefill,
    maybe_save_kv_layer_to_connector,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.core.kv_cache_compat import CircularBufferSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import attention_transfer_window
from vllm_ascend.distributed.utils import all_gather_async
from vllm_ascend.ops.gbsa import GBSAQuantMode
from vllm_ascend.ops.linear import AscendMergedColumnParallelLinear

try:
    _qsa_rmsnorm_mrope = importlib.import_module("vllm_ascend.ops.triton.qwen4_exp.qsa_rmsnorm_mrope")
except ModuleNotFoundError as exc:
    if exc.name != "vllm_ascend.ops.triton.qwen4_exp.qsa_rmsnorm_mrope":
        raise
    _qsa_rmsnorm_mrope = importlib.import_module("vllm_ascend.ops.triton.linearnorm.qsa_rmsnorm_mrope")

from vllm_ascend.ops.triton.linearnorm import split_qkv_rmsnorm_mrope as _qsa_split_prepare  # noqa: F401
from vllm_ascend.ops.triton.qwen4_exp import gate as _qsa_gate  # noqa: F401
from vllm_ascend.ops.triton.qwen4_exp import qsa_metadata

try:
    _qsa_compressed_cache = importlib.import_module("vllm_ascend.ops.triton.qwen4_exp.qsa_compressed_cache")
    try_qsa_compress_groups_norm_rope_store = _qsa_compressed_cache.try_qsa_compress_groups_norm_rope_store
except ModuleNotFoundError as exc:
    if exc.name != "vllm_ascend.ops.triton.qwen4_exp.qsa_compressed_cache":
        raise

    def try_qsa_compress_groups_norm_rope_store(*args, **kwargs) -> bool:
        """Keep the established unfused cache path when the cache PR is absent."""
        return False


from vllm_ascend.ops.triton.qwen4_exp.mxfp4 import quantize_qsa_mxfp4, store_qsa_mxfp4_kv
from vllm_ascend.ops.triton.qwen4_exp.qsa import can_fuse_qsa_compress_norm_store, store_qsa_mxfp8_kv
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_decode_prepare import (
    QSA_C8_DECODE_MAX_TOKENS,
    qsa_c8_decode_prepare,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_idx_k_compress import qsa_indexer_prepare
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_main_kv import qsa_c8_main_prepare
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import (
    INDEXER_HEAD_DIM,
    INDEXER_MXFP4_KEY_BYTES,
    INDEXER_MXFP4_SCALE_BYTES,
    MX_GROUP_SIZE,
    MX_SCALE_PACK_SIZE,
)
from vllm_ascend.ops.triton.qwen4_exp.store_qsa_c8_kv_rows import store_qsa_c8_kv_rows
from vllm_ascend.ops.triton.qwen4_exp.store_qsa_c8_rows import store_qsa_c8_rows
from vllm_ascend.quantization.methods.kv_cache.mxfp_c8 import _quant_weight_loader, normalize_mxfp_v_scale
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput
from vllm_ascend.utils import attention_calculation_stream

from .attention_dispatch import QSARequestPlan, build_qsa_request_plan, dispatch_qsa_attention
from .c8_formats import (
    INT8_C8_SCALE_BYTES,
    QSAIndexerFormat,
    QSAInt8C8Spec,
    QSAKVCacheFormat,
    QSAMXFP4Spec,
    QSAMXFP8Spec,
    QSAMXSpec,
    QSAStaticInt8VParameters,
    layer_kv_format,
    qsa_mx_slot_bytes,
    resolve_qsa_indexer_format,
    resolve_qsa_kv_cache_format,
    uses_qsa_int8_c8_target_layers,
    validate_qsa_format_hardware_support,
)
from .cache_config import is_qsa_hisparse_enabled
from .capabilities import use_qsa_hotpath
from .gbsa import (
    C8_PROBABILITY_QUANT_SCALE,
    GBSA_COMPRESS_RATIO,
    GBSA_PAGE_SIZE,
    MXFP8_HEAD_DIM,
    qsa_gbsa_attention,
    qsa_int8_c8_attention,
    resolve_qsa_kv_layout,
)
from .gbsa_union import UnionScales
from .lightning_indexer import (
    INDEXER_MXFP4_PACKET_BYTES,
    QSAIndexerMetadataProtocol,
    indexer_cache_views,
    qsa_select_paged_tokens_lightning_v2,
    store_quantized_indexer_rows,
)
from .oscar import register_oscar_rotations, restore_oscar_output_, rotate_oscar_qkv, validate_oscar_rotations

try:
    from .qsa_projection_quant import (  # type: ignore[import-not-found,import-untyped]
        can_fuse_qsa_mxfp8_qkv_indexer_projection,
        can_fuse_qsa_qkv_indexer_projection,
        can_fuse_qsa_separate_projection_prepare,
        can_reuse_qsa_dynamic_quant,
        can_share_qsa_quant_input,
        prepare_qsa_dynamic_quant,
        qsa_dynamic_quant_prefix,
    )
except ModuleNotFoundError as exc:
    if exc.name != "vllm_ascend.models.qwen4_exp.qsa_projection_quant":
        raise

    def _qsa_projection_optimization_unavailable(*args, **kwargs) -> bool:
        return False

    can_fuse_qsa_mxfp8_qkv_indexer_projection = _qsa_projection_optimization_unavailable
    can_fuse_qsa_qkv_indexer_projection = _qsa_projection_optimization_unavailable
    can_fuse_qsa_separate_projection_prepare = _qsa_projection_optimization_unavailable
    can_reuse_qsa_dynamic_quant = _qsa_projection_optimization_unavailable
    can_share_qsa_quant_input = _qsa_projection_optimization_unavailable

    def _qsa_projection_quant_unavailable(*args, **kwargs) -> NoReturn:
        raise RuntimeError("QSA projection optimization is unavailable")

    prepare_qsa_dynamic_quant = _qsa_projection_quant_unavailable
    qsa_dynamic_quant_prefix = _qsa_projection_quant_unavailable


from vllm_ascend.ops.triton.qwen4_exp import qsa as _qsa_kernels

from .qsa_dcp import QSAGatherBatch, qsa_gather_batches, reserve_qsa_gather_workspace
from .topk_buffer import share_topk_buffer

# The optional bundle extends these wrappers with source_row_map. Keep that
# capability-gated ABI at this boundary rather than changing the base kernels.
qsa_compress_groups_with_ratio_fused: Callable[..., tuple[torch.Tensor, torch.Tensor] | None] = (
    _qsa_kernels.qsa_compress_groups_with_ratio
)
qsa_store_cache_rows_fused: Callable[..., None] = _qsa_kernels.qsa_store_cache_rows


def _missing_qsa_joint_store(*args, **kwargs) -> None:
    """Guard a joint-store path that is disabled without its owning PR."""
    raise RuntimeError("QSA joint key/position store is unavailable")


qsa_store_key_position_rows_fused = getattr(_qsa_kernels, "qsa_store_key_position_rows", _missing_qsa_joint_store)
qsa_store_packed_key_position_rows_fused = getattr(
    _qsa_kernels, "qsa_store_packed_key_position_rows", _missing_qsa_joint_store
)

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
DCPTopK: TypeAlias = Iterator[tuple[int, Callable[[], None]]]
KVCacheRuntimeShapesAndDtypes: TypeAlias = tuple[tuple[tuple[int, ...], ...], tuple[torch.dtype, ...]]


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
    kv_len = int(lengths_cpu[0])
    return kv_len if tokens <= kv_len <= _INT8_C8_GROUPED_PREFILL_MAX_KV_LEN else None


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

    tp_rank: int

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
        if loaded_shard_id is None:
            # A checkpoint's packed main tensor contains Q/K/V, not Indexer QK.
            # K/V are stored before TP replication. Reuse the shard loaders for
            # destination offsets, rank selection and quantized parameter data.
            output_dim = getattr(param, "output_dim", None)
            offset = 0
            for shard_id, size in enumerate(self.output_sizes[:3]):
                if shard_id in (1, 2):
                    size //= self.num_kv_head_replicas
                shard = loaded_weight
                if output_dim is not None:
                    shard_size, shard_offset = size, offset
                    if isinstance(param, BlockQuantScaleParameter):
                        shard_size, shard_offset = adjust_block_scale_shard(
                            self.weight_block_size, shard_size, shard_offset
                        )
                    elif getattr(param, "packed_dim", None) == output_dim:
                        shard_size, shard_offset = adjust_marlin_shard(
                            param, shard_size // param.packed_factor, shard_offset // param.packed_factor
                        )
                    shard = loaded_weight.narrow(output_dim, shard_offset, shard_size)
                self._load_shard(loader, param, shard, shard_id)
                offset += size
            return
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
    if (
        cache.ndim == 4
        and cache.shape[1] == GBSA_PAGE_SIZE
        and cache.shape[2] > 1
        and cache.stride(2) == cache.shape[3] * cache.stride(3)
    ):
        return cache.view(cache.shape[0], cache.shape[1], 1, -1)
    return cache


def _store_qsa_cache_rows(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
    source_row_map: torch.Tensor | None = None,
    *,
    is_hnd: bool = False,
) -> None:
    """Store rows with the fused kernel without compacting a strided cache."""
    flat_slots = slot_mapping.reshape(-1).contiguous()
    # Preserve the encoded FP8 payload when storing quantized indexer keys.
    if cache.dtype == torch.float8_e4m3fn:
        cache = cache.view(torch.uint8)
        rows = rows.view(torch.uint8)
    if is_hnd:
        # HND uses the main store ABI. Restore logical rows before the store
        # when the optional PCP consumer supplied a deferred row mapping.
        if source_row_map is not None:
            rows = rows.index_select(0, source_row_map)
        qsa_store_cache_rows_fused(cache, flat_slots, rows, is_hnd=True)
    elif source_row_map is None:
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
        result = qsa_compress_groups_with_ratio_fused(*args)
    else:
        result = qsa_compress_groups_with_ratio_fused(*args, source_row_map=source_row_map)
    # Pool-only calls omit compressed_cache, so the wrapper returns both tensors.
    return cast(tuple[torch.Tensor, torch.Tensor], result)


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

    hisparse_enabled = False

    @property
    def output_width(self) -> int:
        """Return the hardware-supported selection-row width."""
        if use_qsa_hotpath():
            return self.token_topk // self.compress_ratio + self.compress_ratio - 1
        return self.token_topk + self.compress_ratio - 1

    if TYPE_CHECKING:
        raw_key_cache: QSARawKeyCache
        compressed_key_cache: qsa_indexer.QSACompressedKeyCache

    supports_fused_raw_qk = True
    supports_fused_fp8_raw_qk = True

    def configure_cache_format(self, indexer_format: QSAIndexerFormat) -> None:
        """Apply the format resolved by the owning QSA layer before cache planning."""
        self.qsa_indexer_format = indexer_format
        if indexer_format is QSAIndexerFormat.MXFP4:
            if self.index_head_dim != 128:
                raise ValueError("QSA MXFP4 LightningIndexer requires D128")
            self.compressed_key_cache.dtype = torch.uint8
            self.compressed_key_cache.head_size = INDEXER_MXFP4_PACKET_BYTES
        elif indexer_format is QSAIndexerFormat.FP8_E4M3:
            self.compressed_key_cache.dtype = torch.uint8
            self.compressed_key_cache.head_size = self.index_head_dim + get_dtype_size(torch.float32)
        elif indexer_format is QSAIndexerFormat.INT8_DYNAMIC:
            if self.index_head_dim != 128 or not 0 < self.index_n_heads <= 64:
                raise ValueError("QSA INT8 indexer requires head_dim=128 and 1..64 query heads")
            self.compressed_key_cache.dtype = torch.int8
            self.compressed_key_cache.head_size = self.index_head_dim + INT8_C8_SCALE_BYTES
            self.indexer_dtype = torch.bfloat16
            # Upstream's fused pre-indexer writes BF16 compressed keys directly;
            # AscendQSAIndexer.prepare_topk dispatches qsa_indexer_prepare for INT8 C8 pages.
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
        if compressed_cache is not None and not can_fuse_qsa_compress_norm_store(
            tensor, self.k_layernorm.weight, compressed_cache
        ):
            return False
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
        union_only: bool = False,
        projected_index_query: torch.Tensor | None = None,
        projected_index_key: torch.Tensor | None = None,
        indexer_pcp_payload: torch.Tensor | None = None,
        raw_index_qk: torch.Tensor | None = None,
        prequantized_qli_query: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        indexer_prepared: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Run separate Ascend preparation with main's packed-input ABI."""
        del attn, qkv, slot_mapping, gate_out
        selected, topk = self.prepare_topk(
            hidden_states,
            positions,
            out,
            prepared_input=prepared_input,
            main_key=main_key,
            main_value=main_value,
            main_key_cache=main_key_cache,
            main_value_cache=main_value_cache,
            main_slot_mapping=main_slot_mapping,
            main_source_row_map=main_source_row_map,
            union_only=union_only,
            projected_index_query=projected_index_query,
            projected_index_key=projected_index_key,
            indexer_pcp_payload=indexer_pcp_payload,
            raw_index_qk=raw_index_qk,
            prequantized_qli_query=prequantized_qli_query,
            indexer_prepared=indexer_prepared,
        )
        if topk is not None:
            for _, select in topk:
                select()
        return selected, None

    def _can_fuse_indexer_prepare(
        self,
        positions: torch.Tensor,
        raw_metadata: QSAIndexerMetadataProtocol,
        compressed_metadata: QSAIndexerMetadataProtocol,
        *,
        allow_fp8: bool = False,
    ) -> bool:
        """Check whether this Indexer layer can dispatch qsa_indexer_prepare."""
        idx_fmt = getattr(self, "qsa_indexer_format", None)
        int8 = idx_fmt is QSAIndexerFormat.INT8_DYNAMIC
        fp8 = allow_fp8 and idx_fmt is QSAIndexerFormat.FP8_E4M3
        k_work = getattr(compressed_metadata, "k_work_metadata", None)
        comp_kv = getattr(getattr(self, "compressed_key_cache", None), "kv_cache", None)
        rotary = getattr(self, "rotary_emb", None)
        if (
            not (int8 or fp8)
            or positions.device.type != "npu"
            or not use_qsa_hotpath()
            or getattr(raw_metadata, "num_actual_tokens", 0) <= 0
            or (getattr(self, "index_head_dim", 0), getattr(self, "compress_ratio", 0)) != (128, 4)
            or k_work is None
            or k_work.shape[0] <= 0
            or rotary is None
            or (
                fp8
                and (
                    getattr(self, "skip_topk", False) or getattr(compressed_metadata, "qsa_score_weights", None) is None
                )
            )
            or getattr(self, "hisparse_enabled", False)
            or getattr(raw_metadata, "pcp_context", None) is not None
            or getattr(compressed_metadata, "qsa_dcp_batches", None) is not None
            or (
                int8
                and (
                    not isinstance(comp_kv, torch.Tensor)
                    or (comp_kv.shape[1] > 1 and comp_kv.stride(1) != self.index_head_dim + INT8_C8_SCALE_BYTES)
                )
            )
            or (fp8 and not isinstance(comp_kv, (torch.Tensor, tuple)))
        ):
            return False
        section = getattr(rotary, "mrope_section", None)
        return bool(
            getattr(rotary, "rotary_dim", None) == 64
            and getattr(rotary, "is_neox_style", False)
            and (
                (positions.ndim == 1 and section is None)
                or (
                    getattr(rotary, "mrope_interleaved", False)
                    and section is not None
                    and list(section) == [11, 11, 10]
                    and (positions.ndim == 1 or (positions.ndim == 2 and positions.shape[0] == 3))
                )
            )
        )

    def _run_fused_indexer_prepare(
        self,
        qk: torch.Tensor,
        positions: torch.Tensor,
        raw_metadata: QSAIndexerMetadataProtocol,
        compressed_metadata: QSAIndexerMetadataProtocol,
        num_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Execute fused INT8 C8 / FP8 Indexer QLI query quantization and 4:1 key group compression."""
        comp_cache = self.compressed_key_cache.kv_cache
        fp8_scales = None
        if getattr(self, "qsa_indexer_format", None) is QSAIndexerFormat.FP8_E4M3:
            comp_cache, fp8_scales = indexer_cache_views(comp_cache)
        assert isinstance(comp_cache, torch.Tensor)
        return qsa_indexer_prepare(
            qk,
            positions=positions,
            cos_sin=self.rotary_emb._match_cos_sin_cache_dtype(qk),  # noqa: SLF001
            index_q_weight=self.q_layernorm.weight,
            index_k_weight=self.k_layernorm.weight,
            compressor_state_cache=self.raw_key_cache.key_cache,
            rope_position_cache=getattr(self.raw_key_cache, "rope_position_cache", None),
            compressor_state_table=raw_metadata.block_table,
            raw_slots=raw_metadata.slot_mapping,
            query_start_loc=raw_metadata.query_start_loc,
            logical_positions=raw_metadata.logical_positions,
            compressed_slots=compressed_metadata.slot_mapping,
            k_work_metadata=getattr(compressed_metadata, "k_work_metadata", None),
            compressed_cache=comp_cache,
            num_live_tokens=num_tokens,
            index_num_q_heads=self.index_n_heads,
            index_head_size=self.index_head_dim,
            index_q_eps=self.q_layernorm.variance_epsilon,
            index_k_eps=self.k_layernorm.variance_epsilon,
            rope_dim=self.rotary_emb.rotary_dim,
            compress_ratio=self.compress_ratio,
            fuse_qli_query=not self.skip_topk,
            fp8_scale_cache=fp8_scales,
        )

    def prepare_topk(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        out: torch.Tensor | None,
        *,
        prepared_input: PreparedLinearInput | None = None,
        main_key: torch.Tensor | None = None,
        main_value: torch.Tensor | None = None,
        main_key_cache: torch.Tensor | None = None,
        main_value_cache: torch.Tensor | None = None,
        main_slot_mapping: torch.Tensor | None = None,
        main_source_row_map: torch.Tensor | None = None,
        union_only: bool = False,
        projected_index_query: torch.Tensor | None = None,
        projected_index_key: torch.Tensor | None = None,
        indexer_pcp_payload: torch.Tensor | None = None,
        raw_index_qk: torch.Tensor | None = None,
        prequantized_qli_query: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        indexer_prepared: bool = False,
    ) -> tuple[torch.Tensor, DCPTopK | None]:
        """Defer DCP selection so each main KV gather can overlap its top-k work."""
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
            if prepared_input is not None:
                prepared_input = qsa_dynamic_quant_prefix(prepared_input, num_tokens)
        if indexer_prepared:
            if self.skip_topk:
                if out is None:
                    raise RuntimeError("QSA top-k reuse requires an output buffer")
                return out, None
            assert prequantized_qli_query is not None
            return (
                self._select(
                    prequantized_qli_query[0],
                    compressed_metadata,
                    out,
                    main_key=main_key,
                    main_value=main_value,
                    main_key_cache=main_key_cache,
                    main_value_cache=main_value_cache,
                    main_slot_mapping=main_slot_mapping,
                    main_source_row_map=main_source_row_map,
                    union_only=union_only,
                    prequantized_qli_query=prequantized_qli_query,
                ),
                None,
            )
        if projected_index_query is None or projected_index_key is None:
            allow_fp8 = raw_index_qk is not None
            if self._can_fuse_indexer_prepare(positions, raw_metadata, compressed_metadata, allow_fp8=allow_fp8):
                qk = (
                    (raw_index_qk if pcp_active else raw_index_qk[:num_tokens])
                    if raw_index_qk is not None
                    else self.index_qk_proj(hidden_states if prepared_input is None else prepared_input)[0]
                )
                prequantized_qli_query = self._run_fused_indexer_prepare(
                    qk, positions, raw_metadata, compressed_metadata, num_tokens
                )
                if self.skip_topk:
                    if out is None:
                        raise RuntimeError("QSA top-k reuse requires an output buffer")
                    return out, None
                assert prequantized_qli_query is not None
                return (
                    self._select(
                        prequantized_qli_query[0],
                        compressed_metadata,
                        out,
                        main_key=main_key,
                        main_value=main_value,
                        main_key_cache=main_key_cache,
                        main_value_cache=main_value_cache,
                        main_slot_mapping=main_slot_mapping,
                        main_source_row_map=main_source_row_map,
                        union_only=union_only,
                        prequantized_qli_query=prequantized_qli_query,
                    ),
                    None,
                )
            if raw_index_qk is not None:
                qk = raw_index_qk if pcp_active else raw_index_qk[:num_tokens]
                query, token_k = self.prepare_projected_qk(qk, positions)
            else:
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
        if pcp_active:
            query = query[:num_tokens]
        batches = getattr(compressed_metadata, "qsa_dcp_batches", None)
        if batches is not None:
            if out is None:
                out = query.new_empty((query.shape[0], self.output_width), dtype=torch.int32)
            return out, self._prepare_dcp_topk(query, batches, out)
        return (
            self._select(
                query,
                compressed_metadata,
                out,
                main_key=main_key,
                main_value=main_value,
                main_key_cache=main_key_cache,
                main_value_cache=main_value_cache,
                main_slot_mapping=main_slot_mapping,
                main_source_row_map=main_source_row_map,
                union_only=union_only,
            ),
            None,
        )

    def project_qk(
        self,
        hidden_states: torch.Tensor | PreparedLinearInput,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        qk, _ = self.index_qk_proj(hidden_states)
        return self.prepare_projected_qk(qk, positions)

    def prepare_projected_qk(self, qk: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalize an Indexer projection, including slices of merged weights."""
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
        packed = isinstance(compressed_cache, tuple) or compressed_cache.dtype == torch.uint8
        quantized = packed or compressed_cache.dtype == torch.int8
        fuse_fp8 = (
            packed
            and getattr(self, "qsa_indexer_format", None) is QSAIndexerFormat.FP8_E4M3
            and packed_rows is None
            and source_row_map is None
        )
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
        commit_state = fuse_fp8 and pcp_context is None and rope_position_cache is not None
        compression_kwargs = {} if source_row_map is None else {"source_row_map": source_row_map}
        if (
            use_qsa_hotpath()
            and (not quantized or fuse_fp8)
            and self.compress_ratio == 4
            and (packed_rows is not None or self._fused_norm_rope_eligible(raw_rows, positions))
            # Packed PCP rows already carry canonical MRoPE positions.
            and (packed_rows is not None or rope_position_cache is None or positions.ndim in (1, 2))
        ):
            norm = self.k_layernorm
            rotary_cache = self.rotary_emb._match_cos_sin_cache_dtype(raw_rows)  # noqa: SLF001
            keys, scales = indexer_cache_views(compressed_cache) if fuse_fp8 else (compressed_cache, None)
            fused = try_qsa_compress_groups_norm_rope_store(
                *compression_args,
                norm.weight,
                rotary_cache,
                keys,
                norm.variance_epsilon,
                **({"raw_slots": raw_metadata.slot_mapping} if commit_state else {}),
                **({"compressed_scale_cache": scales} if scales is not None else {}),
                **({"packed_payload": packed_rows} if packed_rows is not None else {}),
                **compression_kwargs,
            )
        if (
            not fused
            and not packed
            and packed_rows is None
            and source_row_map is None
            and self._fused_norm_rope_eligible(raw_rows, positions, compressed_cache)
        ):
            # Keep main's existing fusion when the optional cache extension is absent.
            rotary_cache = self.rotary_emb._match_cos_sin_cache_dtype(raw_rows)  # noqa: SLF001
            qsa_compress_groups_with_ratio_fused(
                *compression_args,
                norm_weight=self.k_layernorm.weight,
                rotary_cache=rotary_cache,
                compressed_cache=compressed_cache,
                norm_eps=self.k_layernorm.variance_epsilon,
            )
            fused = True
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
            if packed:
                store_quantized_indexer_rows(compressed_cache, compressed_slots, normalized)
            elif compressed_cache.dtype == torch.int8:
                store_qsa_c8_rows(compressed_cache, compressed_slots, normalized)
            else:
                _store_qsa_cache_rows(compressed_cache, compressed_slots, normalized)
        if fused and commit_state:
            return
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
            raw_row_store_args = (raw_key_cache, raw_metadata.slot_mapping, raw_rows)
            if source_row_map is None:
                _store_qsa_cache_rows(*raw_row_store_args)
            else:
                _store_qsa_cache_rows(*raw_row_store_args, source_row_map)
            if rope_position_cache is not None:
                position_store_args = (rope_position_cache, raw_metadata.slot_mapping, position_rows)
                if source_row_map is None:
                    _store_qsa_cache_rows(*position_store_args)
                else:
                    _store_qsa_cache_rows(*position_store_args, source_row_map)

    def _prepare_dcp_topk(self, query: torch.Tensor, batches: list[QSAGatherBatch], out: torch.Tensor) -> DCPTopK:
        out.fill_(-1)
        for batch in batches:
            (keys,) = batch.gather(self.compressed_key_cache.kv_cache)

            def select(batch=batch, keys=keys):
                for _, tokens, view in batch.views:
                    qsa_select_paged_tokens_lightning_v2(
                        query[tokens], keys, view, self.token_topk, self.compress_ratio, out[tokens], out_prefilled=True
                    )

            # The caller consumes this selection before the next gather reuses keys.
            yield batch.request_end, select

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
        union_only: bool = False,
        prequantized_qli_query: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        keys = self.compressed_key_cache.kv_cache
        indexer_format = getattr(self, "qsa_indexer_format", None)
        kwargs: dict[str, Any] = {}
        if indexer_format is not None:
            kwargs["indexer_format"] = indexer_format
            if getattr(self, "use_qli_read64", False):
                kwargs["read_block_table"] = getattr(metadata, "qsa_qli_read_block_table", None)
        if prequantized_qli_query is not None:
            kwargs["prequantized_qli_query"] = prequantized_qli_query
        if self.hisparse_enabled:
            # Share page IDs across layers, never across forward passes.
            kwargs["hisparse_page_tables"] = get_forward_context().additional_kwargs.setdefault(
                "qsa_bf16_remapped_page_tables", {}
            )
        main_store_args = (main_key, main_value, main_key_cache, main_value_cache, main_slot_mapping)
        if use_qsa_hotpath() and all(arg is not None for arg in main_store_args):
            kwargs.update(
                main_key=main_key,
                main_value=main_value,
                main_key_cache=main_key_cache,
                main_value_cache=main_value_cache,
                main_slot_mapping=main_slot_mapping,
                main_source_row_map=main_source_row_map,
            )
        if union_only:
            kwargs["union_only"] = True
        selected = qsa_select_paged_tokens_lightning_v2(
            query, keys, metadata, self.token_topk, self.compress_ratio, out, **kwargs
        )
        if indexer_format is QSAIndexerFormat.MXFP4:
            logger.info_once("QSA QuantLightningIndexerV2 executed: MXFP4 E2M1, E8M0 scales, mode 5.")
        elif isinstance(keys, tuple) or keys.dtype == torch.uint8:
            logger.info_once("QSA QuantLightningIndexerV2 executed: FP8 E4M3, per-token FP32 scale, mode 1.")
        else:
            logger.info_once(
                "QSA is using native request-batched LightningIndexerV2 through the CANN Torch interface "
                "(page_size=%d).",
                keys.shape[1],
            )
        return selected


def _compact_qsa_width(layer) -> int:
    ratio = layer.indexer.compress_ratio
    return min(layer.topk_indices_buffer.shape[1], layer.indexer.token_topk // ratio + ratio - 1)


def _compact_qsa_indices(layer, num_tokens: int) -> torch.Tensor:
    return layer.topk_indices_buffer[:num_tokens, : _compact_qsa_width(layer)]


def _apply_qsa_gate_out(
    output: torch.Tensor, gate_out: torch.Tensor | None, num_tokens: int, *, src: torch.Tensor | None = None
) -> None:
    if gate_out is None:
        return
    rows = output.shape[0]
    flat_out, flat_gate = output.view(rows, -1), gate_out.view(rows, -1)
    live = min(max(int(num_tokens), 0), rows)
    sep = src is not None and (live == 0 or src.data_ptr() != output.data_ptr())
    if output.device.type == "npu" and not sep and flat_out.shape[1] <= 8192:
        torch.ops.vllm.qwen4_exp_ascend_qsa_sigmoid_mul_(flat_out, flat_gate, live)
        return
    s = src if (sep and src is not None) else output
    _qsa_gate.qsa_sigmoid_mul_out(s.view(s.shape[0], -1), flat_gate, flat_out, live)


def _can_fuse_c8_output_gate(layer: Any) -> bool:
    impl = getattr(layer, "impl", None)
    return (
        use_qsa_hotpath()
        and layer_kv_format(layer, getattr(impl, "kv_cache_dtype", "auto"))
        in (QSAKVCacheFormat.INT8_C8, QSAKVCacheFormat.MXFP8_C8)
        and getattr(layer, "hisparse_cache", None) is None
        and getattr(layer, "o_rot", None) is None
        and int(getattr(layer, "num_heads", 0)) * int(getattr(layer, "head_dim", 0)) > 0
        and (impl is None or (type(impl) is AscendQSAImpl and "forward" not in getattr(impl, "__dict__", {})))
    )


class AscendQSAImpl(AttentionImplBase[Any]):
    """Minimal QSA attention implementation independent of FlashAttention."""

    # GBSA exposes softmax LSE. The upstream runner checks this operator
    # capability for DCP; gathered QSA already computes the global softmax.
    can_return_lse_for_decode = True
    supports_dcp = True
    supports_mtp_with_cp_non_trivial_interleave_size = True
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
        key_cache, value_cache = kv_cache[:2]
        kv_format = layer_kv_format(layer, getattr(self, "kv_cache_dtype", "auto"))
        if kv_format.is_mx and source_row_map is not None:
            key = key.index_select(0, source_row_map)
            value = value.index_select(0, source_row_map)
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
        if kv_format is QSAKVCacheFormat.MXFP4_C4:
            store_qsa_mxfp4_kv(
                key,
                value,
                layer.v_cache_scale_reciprocal,
                key_cache,
                value_cache,
                kv_cache[2],
                slot_mapping,
                is_hnd=is_hnd,
            )
            return
        store_kwargs = {"is_hnd": True} if is_hnd else {}
        key_store_args = (key_cache, slot_mapping, key)
        value_store_args = (value_cache, slot_mapping, value)
        if source_row_map is None:
            _store_qsa_cache_rows(*key_store_args, **store_kwargs)
            _store_qsa_cache_rows(*value_store_args, **store_kwargs)
        else:
            _store_qsa_cache_rows(*key_store_args, source_row_map, **store_kwargs)
            _store_qsa_cache_rows(*value_store_args, source_row_map, **store_kwargs)

    def forward(  # type: ignore[misc]
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache: QSAKVCache,
        attn_metadata: "Qwen4ExpQSAMetadata",
        output: torch.Tensor,
        *,
        token_to_req: torch.Tensor,
        prequantized_c8_query: tuple[torch.Tensor, torch.Tensor] | None = None,
        logical_positions: torch.Tensor | None = None,
        seq_lens: torch.Tensor | None = None,
        dcp_topk: DCPTopK | None = None,
        union_blocks: torch.Tensor | None = None,
        gate_out: torch.Tensor | None = None,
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
            dcp_topk,
            union_blocks,
            prequantized_c8_query=prequantized_c8_query,
            gate_out=gate_out,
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
        dcp_topk: DCPTopK | None = None,
        union_blocks: torch.Tensor | None = None,
        *,
        prequantized_c8_query: tuple[torch.Tensor, torch.Tensor] | None = None,
        gate_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run Union for planned prefill batches and format-specific GBSA otherwise."""
        num_tokens = attn_metadata.num_actual_tokens
        request_plan = getattr(attn_metadata, "qsa_request_plan", None)
        batches = getattr(attn_metadata, "qsa_dcp_batches", None)
        kv_format = layer_kv_format(layer, getattr(self, "kv_cache_dtype", "auto"))
        fused_c8_gate = (
            gate_out is not None
            and batches is None
            and (
                (kv_format is QSAKVCacheFormat.INT8_C8 and request_plan is None)
                or (request_plan is not None and getattr(request_plan, "covered_rows", -1) == num_tokens)
            )
        )
        if request_plan is not None and getattr(request_plan, "covered_rows", -1) != num_tokens:
            output.zero_()
        elif output.shape[0] > num_tokens and not fused_c8_gate:
            output[num_tokens:].zero_()
        if num_tokens == 0 and batches is None:
            output.zero_()
            return output
        compact_indices = union_blocks if union_blocks is not None else _compact_qsa_indices(layer, num_tokens)
        key_cache, value_cache = kv_cache[:2]
        key_cache = canonicalize_singleton_dim_strides(key_cache)
        value_cache = canonicalize_singleton_dim_strides(value_cache)
        if batches is not None:
            selected_end = 0
            for batch in batches:
                select = None
                # Compressed and main pages can split at different request boundaries.
                while dcp_topk is not None and selected_end < batch.request_end:
                    if select is not None:
                        select()
                    selected_end, select = next(dcp_topk)
                keys, values = batch.gather(key_cache, value_cache, topk=select)
                for reqs, tokens, view in batch.views:
                    args = (
                        query[tokens],
                        keys,
                        values,
                        compact_indices[tokens],
                        view.block_table,
                        token_to_req[tokens] - reqs.start,
                        logical_positions[tokens],
                        seq_lens[reqs],
                        output[tokens],
                    )
                    plan = getattr(view, "qsa_request_plan", None)
                    if plan is not None and not layer.indexer.skip_topk:
                        if plan.covered_rows != tokens.stop - tokens.start:
                            output[tokens].zero_()
                        logger.info_once("Using union GBSA for DCP prefill on gathered QSA views.")
                        dispatch_qsa_attention(*args, plan)
                    else:
                        qsa_gbsa_attention(
                            *args,
                            query_start_loc=None if layer.indexer.skip_topk else view.query_start_loc,
                            max_query_len=attn_metadata.max_query_len,
                        )
            _apply_qsa_gate_out(output, gate_out, num_tokens)
            return output

        if request_plan is not None:
            table = attn_metadata.block_table
            scales = None
            if kv_format is QSAKVCacheFormat.INT8_C8:
                if len(kv_cache) < 3:
                    raise ValueError("QSA INT8 Union requires K, V and K scales")
                k_scale = kv_cache[2]
                scales = UnionScales(
                    k_scale.squeeze(-1) if k_scale.ndim == 4 else k_scale, layer.fa_v.scale, layer.c8_p_scale
                )
            elif kv_format.is_mx:
                if len(kv_cache) < 4:
                    raise ValueError("QSA MX Union requires K, V and both scale tensors")
                scales = UnionScales(
                    kv_cache[2].view(torch.float8_e8m0fnu).unflatten(-1, (self.head_size // 64, 2)),
                    kv_cache[3].view(torch.float8_e8m0fnu).unflatten(-1, (self.head_size, 2)),
                    is_c4=kv_format is QSAKVCacheFormat.MXFP4_C4,
                )
            allow_separate_result = bool(
                gate_out is not None
                and len(request_plan.union_batches) == 1
                and not request_plan.decode_spans
                and getattr(request_plan, "covered_rows", -1) == num_tokens
            )
            dispatch_kwargs: dict[str, Any] = {"allow_separate_result": True} if allow_separate_result else {}
            result = dispatch_qsa_attention(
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
                scales=scales,
                **dispatch_kwargs,
            )
            if gate_out is not None:
                _apply_qsa_gate_out(output, gate_out, num_tokens, src=result if allow_separate_result else None)
                return output[:num_tokens]
            return result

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
                prequantized_c8_query=prequantized_c8_query,
                prefill_kv_length=getattr(attn_metadata, "c8_prefill_kv_length", None),
                layer=layer,
                attn_metadata=attn_metadata,
                gate_out=gate_out,
                full_output=output if gate_out is not None else None,
            )
        query = query[:num_tokens]
        metadata: dict[str, Any] = {}
        if kv_format.is_mx:
            # Idle ranks need the downstream MoE collectives, but consume no
            # attention result. Never specialize a reusable graph to dummy data.
            if getattr(attn_metadata, "qsa_idle_eager", False):
                output.zero_()
                return output
            if kv_format is QSAKVCacheFormat.MXFP4_C4:
                query, q_scale = quantize_qsa_mxfp4(query)
            else:
                query, q_scale = torch_npu.npu_dynamic_mx_quant(query.contiguous(), dst_type=torch.float8_e4m3fn)
            metadata.update(
                q_scale=q_scale.view(torch.float8_e8m0fnu),
                k_scale=kv_cache[2].view(torch.float8_e8m0fnu).unflatten(-1, (self.head_size // 64, 2)),
                v_scale=kv_cache[3].view(torch.float8_e8m0fnu).unflatten(-1, (self.head_size, 2)),
            )
        else:
            logger.info_once("QSA attention is using the CANN GBSA backend.")
        cu_q = getattr(attn_metadata, "qsa_request_cu_q", None)
        field, _ = kv_format.gbsa_metadata
        # A draft step can reuse earlier top-k indices while its positions advance.
        reuse_selection = getattr(layer.indexer, "skip_topk", False)
        saved_row_lengths = (
            kv_format.is_mx
            and reuse_selection
            and attn_metadata.max_query_len == 1
            and query.shape[0] == attn_metadata.block_table.shape[0]
        )
        if saved_row_lengths:
            cu_q = torch.arange(query.shape[0] + 1, device=query.device, dtype=torch.int64)
        elif reuse_selection:
            cu_q = None
        if cu_q is not None:
            metadata["query_start_loc"] = cu_q
            metadata["max_query_len"] = max(attn_metadata.max_query_len, 1)
        if saved_row_lengths:
            metadata["saved_row_lengths"] = True
        prepared = None if reuse_selection else getattr(attn_metadata, field, None)
        if prepared is not None:
            metadata["prepared_metadata"] = prepared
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
            **metadata,
        )
        if getattr(attn_metadata, "pcp_full_graph", False):
            result.masked_fill_(logical_positions[:num_tokens, None, None] < 0, 0)
        if getattr(layer, "is_mtp_qsa", False):
            if kv_format is QSAKVCacheFormat.MXFP8_C8:
                logger.info_once("MTP QSA executed ordinary GBSA with MXFP8 KV, mode 6.")
            elif kv_format is QSAKVCacheFormat.MXFP4_C4:
                logger.info_once("MTP QSA executed ordinary GBSA with MXFP4 KV, mode 4.")
        _apply_qsa_gate_out(output, gate_out, num_tokens)
        return result


_qsa_metadata_options = ContextVar("qsa_metadata_options", default=(False, False))


def _qsa_cp_layout(
    vllm_config: VllmConfig | None, common: CommonAttentionMetadata
) -> tuple[bool, "AscendPCPAttentionContext | None", bool]:
    parallel = getattr(vllm_config, "parallel_config", None)
    use_dcp = parallel is not None and parallel.decode_context_parallel_size > 1
    context = getattr(common, "pcp_context", None)
    if use_dcp and context is not None and not has_requests_to_run_as_prefill(context.global_batch):
        # New decode rows are already replicated across the PCP axis.
        context = None
    full_pcp_graph = not use_dcp and context is not None and common.graph_pad_size >= 0
    return use_dcp, context, full_pcp_graph


@contextmanager
def qsa_metadata_build_scope(*, full_graph: bool, use_triton_indexer: bool = False) -> Iterator[None]:
    """Expose the Qwen model state's replay mode and Indexer builder choice."""
    token = _qsa_metadata_options.set((full_graph, use_triton_indexer))
    try:
        yield
    finally:
        _qsa_metadata_options.reset(token)


def _resolve_union_config(
    context, layer_names: list[str], candidate_slots: int
) -> tuple[int, tuple[int, int, int, str, GBSAQuantMode]] | None:
    gbsa_metadata_config = None
    for index, name in enumerate(layer_names):
        member = context.get(name)
        cache = getattr(member, "kv_cache", None)
        if cache is None or not _qsa_cache_is_bound(cache) or not cache:
            return None
        if index and _compact_qsa_width(member) - 3 != candidate_slots:
            return None
        kv_format = layer_kv_format(member)
        if kv_format is QSAKVCacheFormat.MXFP4_C4:
            return None
        kv_heads, layout = resolve_qsa_kv_layout(cache[0])
        _, mode = kv_format.gbsa_metadata
        layer_gbsa_metadata_config = (member.num_heads, kv_heads, member.head_dim, layout, mode)
        if gbsa_metadata_config is not None and gbsa_metadata_config != layer_gbsa_metadata_config:
            return None
        gbsa_metadata_config = layer_gbsa_metadata_config
    if gbsa_metadata_config is None:
        return None
    return candidate_slots, gbsa_metadata_config


class AscendQSAMetadataBuilder(upstream_qsa.Qwen4ExpQSAMetadataBuilder):
    supports_idle_dp_metadata = True

    # A replacement table invalidates the Union plan and its physical page IDs.
    supports_update_block_table = False

    # Ascend QSA must rebuild draft plans and compressed lengths before replay.
    supports_draft_decode_metadata_update = False

    # FULL_DECODE_ONLY captures the standard GBSA path.
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH

    def uses_quantized_cache(self) -> bool:
        return isinstance(self.kv_cache_spec, (QSAMXSpec, QSAInt8C8Spec))

    def uses_prefill_union(self) -> bool:
        # Quantized formats use packed GBSA on the consumer, including prompt
        # tails and local recomputes. Only a dedicated producer uses Union.
        if not self.uses_quantized_cache():
            return False
        transfer = getattr(self.vllm_config, "kv_transfer_config", None)
        return transfer is not None and transfer.is_kv_producer and not transfer.is_kv_consumer

    @classmethod
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
        # Collective sizes depend on the live global histories.
        parallel = getattr(vllm_config, "parallel_config", None)
        if parallel is not None and parallel.decode_context_parallel_size > 1:
            return AttentionCGSupport.NEVER
        return super().get_cudagraph_support(vllm_config, kv_cache_spec)

    def prepare_step_metadata(
        self,
        attn_metadata: dict[str, Any],
        layer_names: list[str],
        rows: int,
        prepared_metadata_ids: set[int],
    ) -> None:
        """Prepare shared QSA inputs after all cache metadata has been built."""
        from vllm_ascend.models.qwen4_exp.attention_dispatch import prepare_qsa_union_batches

        try:
            lengths_ops = importlib.import_module("vllm_ascend.ops.triton.qwen4_exp.prepare_qsa_visible_lengths_triton")
        except ModuleNotFoundError as exc:
            if exc.name != "vllm_ascend.ops.triton.qwen4_exp.prepare_qsa_visible_lengths_triton":
                raise
            lengths_ops = None

        if not layer_names:
            return
        main_metadata = attn_metadata.get(layer_names[0])
        if main_metadata is None:
            return
        context = self.vllm_config.compilation_config.static_forward_context
        layer = context.get(layer_names[0])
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
            }
            buffer_cache[signature] = buffers

        requests = compressed_metadata.seq_lens.shape[0]
        prepare_lengths = getattr(lengths_ops, "prepare_qsa_lengths", None)
        if prepare_lengths is not None and device.type == "npu":
            prepare_lengths(
                compressed_metadata.seq_lens,
                compressed_metadata.query_start_loc,
                buffers["compressed_lengths"],
                buffers["residual_lengths"],
                buffers["cu_seqlens_q"],
                requests,
                rows,
                int(layer.indexer.compress_ratio),
            )
        else:
            # Metadata is prepared before graph replay. Keep persistent buffers
            # and the same integer semantics when the optional fused op is absent.
            lengths = compressed_metadata.seq_lens[:requests]
            ratio = int(layer.indexer.compress_ratio)
            torch.div(lengths, ratio, rounding_mode="floor", out=buffers["compressed_lengths"][:requests])
            torch.remainder(lengths, ratio, out=buffers["residual_lengths"][:requests])
            torch.clamp(
                compressed_metadata.query_start_loc[: requests + 1],
                max=rows,
                out=buffers["cu_seqlens_q"][: requests + 1],
            )
        compressed_metadata.qsa_num_live_tokens = rows
        compressed_metadata.qsa_compressed_lengths = buffers["compressed_lengths"]
        compressed_metadata.qsa_residual_lengths = buffers["residual_lengths"]
        compressed_metadata.qsa_cu_seqlens_q = buffers["cu_seqlens_q"]
        compressed_metadata.qsa_score_weights = buffers["score_weights"]

        if getattr(main_metadata, "qsa_dcp_batches", None) is not None:
            # Gathered views have their own page tables and zero-based query offsets.
            for batch in compressed_metadata.qsa_dcp_batches:
                for reqs, tokens, view in batch.views:
                    view.qsa_compressed_lengths = buffers["compressed_lengths"][reqs]
                    view.qsa_residual_lengths = buffers["residual_lengths"][reqs]
                    view.qsa_cu_seqlens_q = view.query_start_loc.clamp_max(view.num_actual_tokens)
                    view.qsa_score_weights = buffers["score_weights"][tokens]
            for reqs, view, plan in getattr(main_metadata, "qsa_dcp_prefill_views", ()):
                view.qsa_request_plan = prepare_qsa_union_batches(
                    plan,
                    compressed_metadata.seq_lens[reqs],
                    view.block_table,
                    candidate_slots=_compact_qsa_width(layer) - 3,
                )
            prepared_metadata_ids.add(id(main_metadata))
            return

        request_plan = getattr(main_metadata, "qsa_request_plan", None)
        if request_plan is None:
            prepared_metadata_ids.add(id(main_metadata))
            return

        # build() only plans quantized Union batches for a dedicated KV producer.
        # MXFP4 uses the count range in metadata to skip an entirely empty layer.
        share_schedule = request_plan.union_batches and not isinstance(
            getattr(self, "kv_cache_spec", None), QSAMXFP4Spec
        )
        config = getattr(self, "_union_config", None) if share_schedule else None
        if config is None:
            candidate_slots = _compact_qsa_width(layer) - 3
            if share_schedule:
                config = _resolve_union_config(context, layer_names, candidate_slots)
                self._union_config = config
        if config is not None:
            candidate_slots, gbsa_metadata_config = config
        else:
            gbsa_metadata_config = None
        main_metadata.qsa_request_plan = prepare_qsa_union_batches(
            request_plan,
            compressed_metadata.seq_lens,
            main_metadata.block_table,
            candidate_slots=candidate_slots,
            gbsa_metadata_config=gbsa_metadata_config,
        )
        prepared_metadata_ids.add(id(main_metadata))

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
        *,
        for_capture: bool = False,
        is_runtime_idle_dp: bool = False,
    ):
        full_graph_mode, _ = _qsa_metadata_options.get()
        use_dcp, pcp_context, full_pcp_graph = _qsa_cp_layout(self.vllm_config, common_attn_metadata)
        if full_pcp_graph:
            common_attn_metadata = common_attn_metadata.replace(num_actual_tokens=common_attn_metadata.graph_pad_size)
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build or full_pcp_graph)
        metadata.pcp_full_graph = full_pcp_graph
        if pcp_context is not None and (full_pcp_graph or pcp_context.local_token_indices is not None):
            group = common_attn_metadata.pcp_cache_group_idx
            batch = pcp_context.global_batch
            num_write_tokens = batch.num_tokens_after_padding if full_pcp_graph else batch.num_tokens
            metadata.slot_mapping = pcp_context.global_slot_mappings[group].narrow(0, 0, num_write_tokens)
        elif isinstance(self.kv_cache_spec, QSAMXSpec):
            # The projection and slot buffer may have different amounts of graph padding.
            # PCP above uses the global write count instead of the rank-local query count.
            if metadata.slot_mapping.numel() < metadata.num_actual_tokens:
                raise ValueError("QSA MX slot mapping is shorter than the live token count")
            metadata.slot_mapping = metadata.slot_mapping[: metadata.num_actual_tokens]
        elif isinstance(self.kv_cache_spec, QSAInt8C8Spec):
            if metadata.slot_mapping.numel() < metadata.num_actual_tokens:
                raise ValueError("QSA INT8 C8 slot mapping is shorter than the live token count")
        if use_dcp:
            metadata.qsa_dcp_batches = qsa_gather_batches(
                common_attn_metadata, self.vllm_config, metadata, GBSA_PAGE_SIZE
            )
            phases = common_attn_metadata.is_prefilling
            if not for_capture and phases is not None and phases.device.type == "cpu":
                offsets = common_attn_metadata.query_start_loc_cpu
                metadata.qsa_dcp_prefill_views = []
                for gather_batch in metadata.qsa_dcp_batches:
                    for reqs, tokens, view in gather_batch.views:
                        local_phases = phases[reqs]
                        if any(local_phases.tolist()):
                            starts = offsets[reqs.start : reqs.stop + 1] - tokens.start
                            plan = build_qsa_request_plan(starts, view.num_actual_tokens, local_phases)
                            metadata.qsa_dcp_prefill_views.append((reqs, view, plan))
            return metadata
        metadata.qsa_request_plan = None
        metadata.qsa_qli_decode = for_capture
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
        # Runtime idle DP eager steps carry the runner-owned lifecycle marker.
        metadata.qsa_idle_eager = is_runtime_idle_dp and not full_graph_mode
        phases = common_attn_metadata.is_prefilling
        if phases is None or phases.device.type != "cpu":
            raise ValueError("QSA phase dispatch requires scheduler CPU is_prefilling metadata")
        phase_flags = phases.tolist()
        has_prefill = any(phase_flags)
        # Reject mixed verification batches: their last accepted row can precede
        # the end of the scheduled suffix. Never use padded request capacity.
        if has_prefill and not full_graph_mode and all(phase_flags):
            metadata.mtp_prefill_reqs = common_attn_metadata.num_reqs
        metadata.qsa_qli_decode = not has_prefill
        quantized = self.uses_quantized_cache()
        if has_prefill and (not quantized or self.uses_prefill_union()):
            metadata.qsa_request_plan = build_qsa_request_plan(
                common_attn_metadata.query_start_loc_cpu,
                common_attn_metadata.num_actual_tokens,
                phases,
            )
            if not isinstance(self.kv_cache_spec, QSAMXSpec):
                return metadata
            # QLI read64 requires a complete prefill suffix on this rank.
            n = common_attn_metadata.num_reqs
            lengths_bound = common_attn_metadata.seq_lens_cpu_upper_bound
            plan = metadata.qsa_request_plan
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
                metadata.qsa_packed_prefill = True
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

    @staticmethod
    def get_runtime_shapes_and_dtypes(
        spec: AttentionSpec,
        num_blocks: int,
        layout: KVCacheLayout = KVCacheLayout.LBNHC,
        kernel_block_size: int | None = None,
    ) -> KVCacheRuntimeShapesAndDtypes:
        """Describe the physical K/V (and optional MXFP8 scale) views used by GBSA."""
        block_size = GBSA_PAGE_SIZE if kernel_block_size is None else kernel_block_size
        if block_size != GBSA_PAGE_SIZE or spec.block_size % block_size:
            raise ValueError("QSA manager blocks must split into 128-token kernel pages")
        if spec.head_size != spec.head_size_v:
            raise ValueError("QSA page-major K/V slots require symmetric head sizes")
        pages = spec.block_size // block_size
        runtime_blocks = num_blocks * pages
        if layout is KVCacheLayout.LBHNC:

            def _view_shape(tokens: int, width: int) -> tuple[int, ...]:
                return (runtime_blocks, spec.num_kv_heads, tokens, width)
        elif layout is KVCacheLayout.LBNHC:

            def _view_shape(tokens: int, width: int) -> tuple[int, ...]:
                return (runtime_blocks, tokens, spec.num_kv_heads, width)
        else:
            raise ValueError(f"QWEN4_EXP_QSA_ASCEND does not support KV cache layout {layout.name}.")
        if isinstance(spec, QSAMXSpec):
            kv_shape = _view_shape(block_size, spec.head_size // spec.values_per_byte)
            return (
                (kv_shape, kv_shape, _view_shape(block_size, spec.head_size // 32), _view_shape(2, spec.head_size * 2)),
                (spec.dtype, spec.dtype, torch.uint8, torch.uint8),
            )
        kv_shape = _view_shape(block_size, spec.head_size)
        if isinstance(spec, QSAInt8C8Spec):
            # Expose head-major FP32 K scales as a 4D HND view [pages, kv_heads, kernel_block_size, 1]
            # so Mooncake P2P KV transfer handles K scales natively with zero connector special cases.
            k_scale_shape = (runtime_blocks, spec.num_kv_heads, block_size, 1)
            return (
                (kv_shape, kv_shape, k_scale_shape),
                (torch.int8, torch.int8, torch.float32),
            )
        pair_bytes = 2 * block_size * spec.num_kv_heads * spec.head_size * get_dtype_size(spec.dtype)
        if spec.page_size_bytes != pages * pair_bytes:
            raise ValueError("QSA manager pages must contain contiguous kernel K/V pairs")
        return (kv_shape, kv_shape), (spec.dtype, spec.dtype)

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        """Store main K/V in two page-major slots of one descriptor page."""
        if spec.head_size != spec.head_size_v:
            raise ValueError("QSA page-major K/V slots require symmetric head sizes")
        if isinstance(spec, QSAMXSpec):
            slot_bytes = qsa_mx_slot_bytes(spec.num_kv_heads, spec.head_size, spec.values_per_byte)
            if spec.num_head_slots == 2 and spec.state_content_bytes == slot_bytes:
                return spec
            mx_spec: AttentionSpec = spec
            return replace(
                mx_spec,
                num_head_slots=2,
                state_content_bytes=slot_bytes,
            )
        if spec.block_size == 1 and not isinstance(spec, QSAInt8C8Spec):
            vllm_config = get_current_vllm_config_or_none()
            cache_config = getattr(vllm_config, "cache_config", None) if vllm_config is not None else None
            cache_dtype = getattr(cache_config, "cache_dtype", "auto")
            if cache_dtype in ("mxfp4", "mxfp8") and spec.head_size % MX_GROUP_SIZE == 0:
                expected_dtype = torch.uint8 if cache_dtype == "mxfp4" else torch.float8_e4m3fn
                if spec.dtype == expected_dtype:
                    spec_type = QSAMXFP4Spec if cache_dtype == "mxfp4" else QSAMXFP8Spec
                    return spec_type(
                        block_size=1,
                        num_kv_heads=spec.num_kv_heads,
                        head_size=spec.head_size,
                        head_size_v=spec.head_size_v,
                        dtype=expected_dtype,
                        num_head_slots=2,
                        state_content_bytes=qsa_mx_slot_bytes(
                            spec.num_kv_heads,
                            spec.head_size,
                            spec_type.values_per_byte,
                        ),
                    )
            if (
                spec.head_size % INT8_C8_SCALE_BYTES == 0
                and vllm_config is not None
                and cache_dtype == "auto"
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
        return (
            KVCacheLayout.LBNHC,
            KVCacheLayout.LBHNC,
        )


class AscendQSAHiSparseDraftBackend(AscendQSABackend):
    """Preserve BLNHC layout negotiation for dense MTP layers alongside a HiSparse target."""

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.BLNHC,)


class AscendQSAIndexerBackend(QSAIndexerBackend):
    """Describe key-only raw rings and compressed pages for Ascend QSA."""

    @staticmethod
    def uses_contiguous_cache_components(spec: KVCacheSpec | None = None) -> bool:
        # Only quantized (FP8 / MXFP4) compressed indexer specs split K and
        # K-scale into separate components that must stay contiguous across
        # blocks; single-component raw rings and BF16 compressed pages can
        # share cross-group layer-reuse slots via block strides.
        return (
            isinstance(spec, AttentionSpec) and not isinstance(spec, CircularBufferSpec) and spec.dtype == torch.uint8
        )

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        """Delegate 1-token hybrid block-size probing to AscendQSABackend without altering MLA indexer specs."""
        if (
            isinstance(spec, AttentionSpec)
            and not isinstance(spec, MLAAttentionSpec)
            and spec.block_size == 1
            and spec.head_size_v == spec.head_size
        ):
            return AscendQSABackend.customize_spec(spec)
        return spec

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (
            KVCacheLayout.LBNHC,
            KVCacheLayout.LBHNC,
            KVCacheLayout.BLNHC,
            KVCacheLayout.BLHNC,
        )

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int]:
        if isinstance(kv_cache_spec, CircularBufferSpec):
            return [kv_cache_spec.block_size]
        return [GBSA_PAGE_SIZE]

    @staticmethod
    def get_runtime_shapes_and_dtypes(
        spec: AttentionSpec,
        num_blocks: int,
        layout: KVCacheLayout = KVCacheLayout.LBNHC,
        kernel_block_size: int | None = None,
    ) -> KVCacheRuntimeShapesAndDtypes:
        del layout
        if isinstance(spec, CircularBufferSpec):
            # A request owns one full raw ring, independent of GBSA's pages.
            block_size = spec.block_size
        else:
            block_size = GBSA_PAGE_SIZE if kernel_block_size is None else kernel_block_size
        if block_size <= 0 or spec.block_size % block_size or block_size % spec.tokens_per_state:
            raise ValueError("QSA indexer block size must divide the manager block and align to compression")
        runtime_blocks = num_blocks * (spec.block_size // block_size)
        num_states = spec.get_num_kernel_states(block_size)
        if not isinstance(spec, CircularBufferSpec) and spec.dtype == torch.uint8:
            if spec.num_kv_heads != 1:
                raise ValueError("Quantized QSA indexer requires a single key head")
            if spec.head_size == INDEXER_MXFP4_PACKET_BYTES:
                return (
                    (
                        (runtime_blocks, num_states, 1, INDEXER_MXFP4_KEY_BYTES),
                        (
                            runtime_blocks,
                            num_states,
                            1,
                            INDEXER_MXFP4_SCALE_BYTES // MX_SCALE_PACK_SIZE,
                            MX_SCALE_PACK_SIZE,
                        ),
                    ),
                    (torch.uint8, torch.float8_e8m0fnu),
                )
            if spec.head_size == INDEXER_HEAD_DIM + get_dtype_size(torch.float32):
                return (
                    ((runtime_blocks, num_states, 1, INDEXER_HEAD_DIM), (runtime_blocks, num_states, 1, 1)),
                    (torch.float8_e4m3fn, torch.float32),
                )
            raise ValueError(f"Unsupported quantized QSA indexer packet width {spec.head_size}")
        # Indexer caches (raw_key_cache / compressed_key_cache) are single-head
        # and downstream indexer kernels always consume [B, N, H, D] views even
        # when main QSA negotiates HND (LBHNC / BLHNC).
        shape = (runtime_blocks, num_states, spec.num_kv_heads, spec.head_size)
        return (shape,), (spec.dtype,)


class AscendQSACompressedKeyBackend(AscendQSAIndexerBackend):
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


class _QSAIndexerCacheBinding:
    """Expose Ascend's indexer backend and unwrap single-component runtime tuples on bind."""

    binds_materialized_kv_cache = True

    def get_attn_backend(self) -> type[AttentionBackend]:
        return AscendQSAIndexerBackend

    def bind_kv_cache(self, kv_cache: torch.Tensor | tuple[torch.Tensor, ...]) -> None:
        if isinstance(kv_cache, tuple):
            self.kv_cache = kv_cache[0] if len(kv_cache) == 1 else kv_cache
            return
        super().bind_kv_cache(kv_cache)  # type: ignore[misc]


class AscendQSARawKeyCache(_QSAIndexerCacheBinding, QSARawKeyCache):
    def get_kv_cache_config(self, vllm_config):
        # Newer planners already include the ring in block-size alignment.
        if hasattr(self, "get_block_size_alignment"):
            return super().get_kv_cache_config(vllm_config)
        span = self.compress_ratio + vllm_config.num_speculative_tokens
        capacity = round_up(span, self.compress_ratio)
        block_size = self.cache_config.block_size
        if block_size % capacity == 0:
            return super().get_kv_cache_config(vllm_config)
        while capacity < block_size and block_size % capacity:
            capacity += self.compress_ratio
        if block_size % capacity:
            return super().get_kv_cache_config(vllm_config)
        spec = AttentionSpec(
            block_size=capacity, num_kv_heads=1, head_size=self.head_size, head_size_v=0, dtype=self.dtype
        )
        return CircularBufferManager.layer_config(spec)


def _align_compressed_key_kv_cache_config(layer: Any, config: Any, vllm_config: VllmConfig) -> Any:
    """Keep draft MTP compressed-key block_size aligned with hybrid block-size updates."""
    block_size = getattr(getattr(vllm_config, "cache_config", None), "block_size", None)
    if block_size and config.spec.block_size != block_size:
        layer._aligned_block_size = block_size
        return replace(config, spec=replace(config.spec, block_size=block_size))
    return config


class AscendQSACompressedKeyCache(_QSAIndexerCacheBinding, qsa_indexer.QSACompressedKeyCache):
    def __init__(self, *, vllm_config: VllmConfig, **kwargs) -> None:
        self.large_indexer_pages = _large_indexer_pages_allowed(vllm_config)
        self._aligned_block_size: int | None = None
        super().__init__(vllm_config=vllm_config, **kwargs)

    def get_kv_cache_config(self, vllm_config: VllmConfig):
        return _align_compressed_key_kv_cache_config(self, super().get_kv_cache_config(vllm_config), vllm_config)

    def get_attn_backend(self) -> type[AttentionBackend]:
        block_size = self._aligned_block_size or self.cache_config.block_size
        if block_size and block_size % QSA_INDEXER_KERNEL_BLOCK_SIZE == 0 and self.large_indexer_pages:
            return AscendQSACompressedKeyBackend
        return super().get_attn_backend()


upstream_indexer.apply_qsa_rope = apply_qsa_rope
upstream_indexer.QSARawKeyCache = AscendQSARawKeyCache
upstream_indexer.QSACompressedKeyCache = AscendQSACompressedKeyCache
upstream_qsa.QSAIndexer = AscendQSAIndexer
upstream_qsa.Qwen4ExpQSAImpl = AscendQSAImpl  # type: ignore[attr-defined]
upstream_qsa.Qwen4ExpQSABackend = AscendQSABackend  # type: ignore[attr-defined]


# The upstream builder resolves the metadata function from its module globals.
# Scope the Triton path to the active model's attention preparation.
def _build_qsa_indexer_metadata(common_attn_metadata: CommonAttentionMetadata, *buffers, **kwargs):
    common = common_attn_metadata
    # Older vLLM builds still pass an empty view for the compressed cache.
    # Both upstream builders enable work generation for any non-None buffer.
    work = kwargs.get("k_work_metadata_buffer")
    if work is None or work.shape[0] == 0:
        kwargs.pop("k_work_metadata_buffer", None)
        kwargs.pop("request_capacity", None)
    _, use_triton_indexer = _qsa_metadata_options.get()
    if (
        use_triton_indexer
        and 0 < common.num_actual_tokens == common.num_reqs * common.max_query_len
        and common.query_start_loc.device.type == "npu"
        and common.is_prefilling is not None
        # Only branch on host flags, including one-token prefills.
        and common.is_prefilling.device.type == "cpu"
        and not common.is_prefilling.any()
    ):
        # Core disables CUDA PDL on Ascend. One launch fills positions, slots
        # and compression work for this indexer cache group.
        metadata = qsa_indexer.build_qsa_metadata_triton(common, *buffers, **kwargs)
        # FIA appends device boundaries for dummy requests. Match Core's Torch
        # padding even when an MTP dummy spans several query positions.
        if common.query_start_loc_cpu.numel() < common.num_reqs + 1:
            live = int(common.query_start_loc_cpu[-1])
            metadata[0][live:].zero_()
            metadata[1][live:].fill_(-1)
        return metadata
    # Keep the upstream contract for callers explicitly requesting a work list.
    owners = buffers[0] if buffers else kwargs.get("token_to_req_buffer")
    if (
        not use_triton_indexer
        and "k_work_metadata_buffer" not in kwargs
        and owners is not None
        and owners.device.type == "npu"
        and qsa_metadata.HAS_TRITON
        and common.query_start_loc.shape[0] > 1
    ):
        return qsa_metadata.build_qsa_metadata_ascend(common, *buffers, **kwargs)
    return qsa_indexer._build_qsa_metadata_torch(common, *buffers, **kwargs)


qsa_indexer.build_qsa_metadata = _build_qsa_indexer_metadata


class AscendQSAStateMetadataBuilder(QSAIndexerMetadataBuilder):
    # Like the main QSA builder, rebuild draft metadata through the Ascend dispatcher.
    supports_draft_decode_metadata_update = False
    k_work_metadata_buffer: torch.Tensor

    @property
    def _build_k_work(self) -> bool:
        # AscendQSAIndexer._update_and_compress uses raw coordinates and compressed slots.
        return False

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # vLLM 0.35 derives work sizes directly from the compression ratio.
        if self.k_work_metadata_buffer.shape[0]:
            self.k_work_metadata_buffer = self.k_work_metadata_buffer.new_empty((0, 2))


QSAIndexerBackend.get_builder_cls = staticmethod(lambda: AscendQSAStateMetadataBuilder)  # type: ignore[method-assign]


class AscendPCPQSAIndexerMetadataBuilder(AscendQSAStateMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        local_config = copy(vllm_config)
        local_config.scheduler_config = copy(vllm_config.scheduler_config)
        local_config.scheduler_config.max_num_seqs *= 2
        super().__init__(kv_cache_spec, layer_names, local_config, device)
        self.write_builder = AscendQSAStateMetadataBuilder(kv_cache_spec, layer_names, vllm_config, device)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        use_dcp, context, full_pcp_graph = _qsa_cp_layout(self.vllm_config, common_attn_metadata)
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
        write_common = common_attn_metadata
        write = metadata
        if context is not None and (full_pcp_graph or context.local_token_indices is not None):
            group = common_attn_metadata.pcp_cache_group_idx
            batch = context.global_batch
            num_write_tokens = batch.num_tokens_after_padding if full_pcp_graph else batch.num_tokens
            num_write_reqs = batch.num_reqs_after_padding if full_pcp_graph else batch.num_reqs
            write_common = get_sfa_pcp_global_metadata(common_attn_metadata, context, group).replace(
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
            write = metadata.write_metadata = self.write_builder.build(common_prefix_len, write_common, fast_build)
        if use_dcp and not self.is_circular_buffer:
            assert self.vllm_config is not None
            parallel = self.vllm_config.parallel_config
            rows = write.num_actual_tokens
            get_compressed_slot_mapping(
                rows,
                write_common.slot_mapping[:rows].masked_fill(write.logical_positions < 0, -1),
                write.query_start_loc,
                write.seq_lens,
                write.block_table[: write_common.num_reqs],
                write.storage_block_size,
                write.compress_ratio,
                out=write.slot_mapping,
                dcp_world_size=parallel.decode_context_parallel_size,
                cp_interleave=parallel.cp_kv_cache_interleave_size,
            )
            metadata.qsa_dcp_batches = qsa_gather_batches(
                common_attn_metadata, self.vllm_config, metadata, metadata.storage_block_size, metadata.compress_ratio
            )
        return metadata


class AscendPCPQSAIndexerBackend(AscendQSAIndexerBackend):
    @classmethod
    def supports_dcp(cls) -> bool:
        return True

    @classmethod
    def supports_pcp(cls) -> bool:
        return True

    @staticmethod
    def get_builder_cls() -> type[AscendPCPQSAIndexerMetadataBuilder]:
        return AscendPCPQSAIndexerMetadataBuilder


class AscendPCPQSARawKeyCache(AscendQSARawKeyCache):
    supports_dcp = True

    def get_kv_cache_config(self, vllm_config):
        config = super().get_kv_cache_config(vllm_config)
        if vllm_config.parallel_config.decode_context_parallel_size > 1:
            return replace(config, spec=replace(config.spec, dcp_sharded=False))
        return config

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


class AscendPCPQSACompressedKeyCache(_QSAIndexerCacheBinding, qsa_indexer.QSACompressedKeyCache):
    supports_dcp = True

    def __init__(self, *, vllm_config: VllmConfig, **kwargs) -> None:
        self.large_indexer_pages = _large_indexer_pages_allowed(vllm_config)
        self._aligned_block_size: int | None = None
        super().__init__(vllm_config=vllm_config, **kwargs)

    def get_kv_cache_config(self, vllm_config: VllmConfig):
        return _align_compressed_key_kv_cache_config(self, super().get_kv_cache_config(vllm_config), vllm_config)

    def get_attn_backend(self) -> type[AscendPCPQSAIndexerBackend]:
        block_size = self._aligned_block_size or self.cache_config.block_size
        if block_size and block_size % QSA_INDEXER_KERNEL_BLOCK_SIZE == 0 and self.large_indexer_pages:
            return AscendPCPQSACompressedKeyBackend
        return AscendPCPQSAIndexerBackend


class AscendQwen4ExpQSAAttention(upstream_qsa.Qwen4ExpQSAAttention):
    """Qwen4Exp QSA owner for floating-point, MX and INT8 caches."""

    supports_dcp = True
    hisparse_cache: "HiSparseCacheHandle | None" = None
    qkv_proj: nn.Module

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
        self.fuse_indexer_projection = False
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
        use_mxfp4 = kv_format is QSAKVCacheFormat.MXFP4_C4
        use_int8_c8 = kv_format is QSAKVCacheFormat.INT8_C8
        use_pcp = vllm_config.parallel_config.prefill_context_parallel_size > 1
        self._write_index_payload = use_pcp
        hisparse = is_qsa_hisparse_enabled(vllm_config)
        use_dcp = vllm_config.parallel_config.decode_context_parallel_size > 1
        if use_dcp and kv_format.is_mx:
            raise NotImplementedError(
                f"QSA DCP gather does not support the separate {effective_cache_dtype.upper()} K/V scale caches"
            )
        if hisparse and use_pcp:
            raise NotImplementedError("QSA HiSparse requires PCP=1")
        if hisparse and (use_int8_c8 or indexer_format is QSAIndexerFormat.INT8_DYNAMIC):
            raise NotImplementedError("QSA HiSparse requires BF16 KV and does not support INT8 C8")
        if use_pcp and (use_int8_c8 or indexer_format is QSAIndexerFormat.INT8_DYNAMIC):
            raise NotImplementedError("Qwen4Exp QSA INT8 C8 requires prefill context parallel size 1")

        construction_config = copy(vllm_config) if kv_format.is_mx or use_pcp else vllm_config
        if use_pcp:
            construction_config.parallel_config = copy(vllm_config.parallel_config)
            construction_config.parallel_config.prefill_context_parallel_size = 1
            construction_config.parallel_config.decode_context_parallel_size = 1
        if kv_format.is_mx:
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

        self.vllm_config = vllm_config
        if use_dcp and self.indexer.compress_ratio != GBSA_COMPRESS_RATIO:
            raise ValueError(f"QSA DCP GBSA requires compression ratio {GBSA_COMPRESS_RATIO}")
        self.is_mtp_qsa = "mtp" in prefix.split(".")
        self.qsa_kv_format = kv_format
        self.indexer.configure_cache_format(indexer_format)
        parallel = vllm_config.parallel_config
        kv_role = getattr(getattr(vllm_config, "kv_transfer_config", None), "kv_role", None)
        self.indexer.qli_read64_prefill = kv_role == "kv_producer"
        c4_fast_path = (
            use_mxfp4
            and indexer_format is QSAIndexerFormat.MXFP4
            and not self.is_mtp_qsa
            and not use_pcp
            and not hisparse
            and not getattr(parallel, "use_ubatching", False)
        )
        self.indexer.use_qli_read64 = c4_fast_path and kv_role in ("kv_consumer", "kv_producer")
        self.skip_qsa_mxfp4_scale = vllm_config.cache_config.cache_dtype == "mxfp4" and not use_mxfp4
        recipe = getattr(quant_config, "quant_description", None)
        if recipe:
            register_oscar_rotations(self, recipe, prefix, self.head_dim)

        self._overlap_prefill_oscar = (
            c4_fast_path and kv_role == "kv_producer" and getattr(self, "q_rot", None) is not None
        )
        if use_mxfp4 and self.head_dim not in (192, 256):
            raise ValueError("QSA MXFP4 GBSA supports only D192/D256")

        if use_mxfp8 and self.head_dim != MXFP8_HEAD_DIM:
            raise ValueError(f"QSA MXFP8 GBSA requires head_dim={MXFP8_HEAD_DIM}")
        if not use_pcp:
            share_topk_buffer(self)

        if kv_format.is_mx:
            # The indexer dtype was resolved at construction. Cache planning
            # later updates the shared block size after sizing the GDN state.
            self.indexer.raw_key_cache.cache_config = vllm_config.cache_config
            self.indexer.compressed_key_cache.cache_config = vllm_config.cache_config
            self._qsa_model_dtype = vllm_config.model_config.dtype
            self.binds_materialized_kv_cache = True
            self.kv_cache_dtype = effective_cache_dtype
            self.kv_cache_torch_dtype = torch.uint8 if use_mxfp4 else torch.float8_e4m3fn
            self.impl.kv_cache_dtype = effective_cache_dtype
            # Match ModelSlim's existing fa_v.scale -> attn.v_cache_scale mapper.
            self.attn = torch.nn.Module()
            # MTP checkpoints may omit calibration. E8M0 byte 127 means scale 1.
            # Keep the missing-weight sentinel for calibrated target layers.
            initial_scale = 127 if self.is_mtp_qsa and use_mxfp8 else 255
            scale = torch.nn.Parameter(
                torch.full((self.num_kv_heads * self.head_dim,), initial_scale, dtype=torch.uint8),
                requires_grad=False,
            )
            scale.weight_loader = self._load_mxfp4_v_scale if use_mxfp4 else _quant_weight_loader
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
            # Keep upstream super().forward on the unpacked path because
            # upstream's fused prepare writes unquantized K/V rows directly;
            # Ascend's hotpath runs qsa_c8_main_prepare for INT8 C8 stores.
            self.use_fused_qsa_prepare = False

        if use_pcp:
            self.indexer.configure_pcp_cache_backends(vllm_config)
        if hisparse:
            from .hisparse import init_qsa_hisparse

            init_qsa_hisparse(self, vllm_config)
        elif vllm_config.attention_config.hisparse_config is not None and (
            self.is_mtp_qsa
            or getattr(getattr(vllm_config.model_config, "hf_config", None), "model_type", None) == "qwen4_exp_mtp"
        ):
            self.attn_backend = AscendQSAHiSparseDraftBackend

        if (
            not hisparse
            and (
                (
                    kv_format in (QSAKVCacheFormat.BF16, QSAKVCacheFormat.INT8_C8)
                    and indexer_format in (QSAIndexerFormat.BF16, QSAIndexerFormat.INT8_DYNAMIC)
                )
                or (use_mxfp8 and indexer_format is QSAIndexerFormat.FP8_E4M3 and not use_pcp and not self.is_mtp_qsa)
            )
            and use_qsa_hotpath()
            and self.attn_output_gate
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
        if torch.compiler.is_compiling():
            # Profiling has no attention metadata. Keep the complete QSA
            # transaction opaque so that branch is evaluated for each request,
            # rather than compiling the profiling zero-output path permanently.
            return torch.ops.vllm.qwen4_exp_ascend_qsa_forward(
                hidden_states, positions, _encode_layer_name(self.layer_name)
            )
        # A merged C8 layer no longer owns an independent index_qk_proj.
        # Keep the original fallback for all unmerged quantized layouts except INT8 C8.
        # For unmerged MXFP8 MTP, attend_gated invokes _run_qsa with gate=gate and already gates output.
        if (
            not self.fuse_indexer_projection
            and self.is_mtp_qsa
            and self.use_fused_qsa_prepare
            and layer_kv_format(self) is QSAKVCacheFormat.MXFP8_C8
            and _can_fuse_c8_output_gate(self)
        ):
            gated_output, _ = self.attend_gated(positions, hidden_states)
            return self.o_proj(gated_output)[0]
        if not self.fuse_indexer_projection and (
            layer_kv_format(self) not in (QSAKVCacheFormat.BF16, QSAKVCacheFormat.INT8_C8)
            or getattr(self.indexer, "qsa_indexer_format", QSAIndexerFormat.BF16)
            not in (QSAIndexerFormat.BF16, QSAIndexerFormat.INT8_DYNAMIC)
        ):
            return super().forward(positions, hidden_states)
        projection_eligible = self.fuse_indexer_projection or can_reuse_qsa_dynamic_quant(
            self.qkv_proj, self.indexer.index_qk_proj
        )
        if not self.fuse_indexer_projection and (
            self.hisparse_cache is not None
            or not self.attn_output_gate
            or not use_qsa_hotpath()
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
        if _can_fuse_c8_output_gate(self):
            result, _ = self.o_proj(flat_output)
            return result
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

    def _load_mxfp4_v_scale(self, param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        # ModelSlim exports the global KV channels before TP sharding. Reject
        # truncated scales before the shared loader can broadcast them to fit.
        channels = self.total_num_kv_heads * self.head_dim
        if loaded_weight.dtype not in (torch.uint8, torch.float8_e8m0fnu) or loaded_weight.shape not in (
            (channels,),
            (channels, 1),
            (self.total_num_kv_heads, self.head_dim),
        ):
            raise ValueError(
                f"QSA MXFP4 requires fa_v.scale with {channels} per-channel E8M0 values, "
                f"got {loaded_weight.dtype} {tuple(loaded_weight.shape)}"
            )
        _quant_weight_loader(param, loaded_weight.view(torch.uint8))

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        validate_oscar_rotations(self)
        kv_format = layer_kv_format(self)
        if kv_format.is_mx:
            # Once bound, the worker validates residency before publishing a
            # new reciprocal to captured graphs and refreshing scale pages.
            state = getattr(self, "mxfp_v_scale", None)
            if state is None or not state.is_bound:
                self._refresh_mxfp_v_scale()
        elif kv_format is QSAKVCacheFormat.INT8_C8:
            self.fa_v.process_weights_after_loading()

    def _refresh_mxfp_v_scale(self) -> None:
        scale = self.attn.v_cache_scale
        if bool((scale == 255).any()):
            raise ValueError("QSA MX requires loaded finite static E8M0 fa_v.scale for every KV channel")
        normalize_mxfp_v_scale(scale)
        dtype = self._qsa_model_dtype
        if dtype == torch.float16 and layer_kv_format(self) is QSAKVCacheFormat.MXFP4_C4:
            # E8M0 reciprocals are powers of two. BF16 preserves their exponent
            # range even when the activations are FP16 (e.g. 2**16 overflows).
            dtype = torch.bfloat16
        reciprocal = torch.exp2(127 - scale.float()).to(dtype)
        if hasattr(self, "v_cache_scale_reciprocal"):
            # Captured decode graphs retain the original quantizer input address.
            self.v_cache_scale_reciprocal.copy_(reciprocal)
        else:
            self.register_buffer("v_cache_scale_reciprocal", reciprocal, persistent=False)

    def _v_scale_view(self, cache: QSAKVCache | torch.Tensor) -> torch.Tensor:
        """Expose QSA channel pairs in the axis order expected by fill_mxfp_v_scale_cache."""
        pages = cache[QSAMXFPVScale.cache_component]
        if resolve_qsa_kv_layout(cache[0])[1] == "PA_BNBD":
            pages = pages.transpose(1, 2)
        return pages.unflatten(-1, (self.head_dim // 16, 16, 2)).permute(0, 2, 3, 1, 4, 5)

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        kv_format = layer_kv_format(self)
        if kv_format.is_mx:
            spec_type = QSAMXFP4Spec if kv_format is QSAKVCacheFormat.MXFP4_C4 else QSAMXFP8Spec
            return spec_type(
                block_size=vllm_config.cache_config.block_size,
                num_kv_heads=self.num_kv_heads,
                head_size=self.head_dim,
                head_size_v=self.head_dim,
                dtype=torch.uint8 if kv_format is QSAKVCacheFormat.MXFP4_C4 else torch.float8_e4m3fn,
                num_head_slots=2,
                state_content_bytes=qsa_mx_slot_bytes(
                    self.num_kv_heads,
                    self.head_dim,
                    spec_type.values_per_byte,
                ),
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
        return super().get_kv_cache_config(vllm_config).spec

    def _main_fused_norm_rope_eligible(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
    ) -> bool:
        return bool(
            self.attn_output_gate
            and qkv.dtype == torch.bfloat16
            and qkv.ndim == 2
            and qkv.is_contiguous()
            and qkv.shape[1] == 2 * self.q_size + 2 * self.kv_size
            and self.num_heads > 0
            and self.num_kv_heads > 0
            and self.head_dim == 256
            and self._fused_prepare_rope_eligible(positions)
        )

    def _fused_prepare_rope_eligible(self, positions: torch.Tensor) -> bool:
        """Match the interleaved MRoPE or 1-D draft RoPE layout used by fused QSA preparation."""
        section = getattr(self.rotary_emb, "mrope_section", None)
        valid_pos = positions.ndim == 1 or (positions.ndim == 2 and positions.shape[0] == 3)
        valid_section = (positions.ndim == 1 and section is None) or (
            bool(getattr(self.rotary_emb, "mrope_interleaved", False))
            and section is not None
            and list(section) == [11, 11, 10]
        )
        return (
            getattr(self.rotary_emb, "rotary_dim", None) == 64
            and bool(getattr(self.rotary_emb, "is_neox_style", False))
            and valid_pos
            and valid_section
        )

    def _project_qkv_gate(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
        gate_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        # MTP FULL graph reuses the temporary rotary-cache workspace, so keep
        # the graph-safe decomposition for the draft layer.
        if (
            getattr(self, "is_mtp_qsa", False)
            or self.layer_name.startswith("mtp.")
            or not self._main_fused_norm_rope_eligible(qkv, positions)
        ):
            result = super()._project_qkv_gate(qkv, positions)
            if gate_out is None:
                return result
            q, k, v, projected_gate = result
            if projected_gate is not None:
                gate_out.copy_(projected_gate.view_as(gate_out))
                projected_gate = gate_out.view(projected_gate.shape)
            return q, k, v, projected_gate

        cache = self.rotary_emb._match_cos_sin_cache_dtype(qkv)  # noqa: SLF001
        raw_section = getattr(self.rotary_emb, "mrope_section", None)
        mrope_section = list(raw_section) if raw_section is not None else [11, 11, 10]
        is_interleaved = bool(getattr(self.rotary_emb, "mrope_interleaved", True)) if raw_section is not None else True
        op_kwargs = dict(
            qkv=qkv,
            q_weight=self.q_norm.weight,
            k_weight=self.k_norm.weight,
            num_q_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            eps=self.q_norm.variance_epsilon,
            mrope_section=mrope_section,
            is_interleaved=is_interleaved,
            rope_dim=self.rotary_emb.rotary_dim,
            weight_offset=1.0,
        )
        if gate_out is None or not use_qsa_hotpath():
            result = torch.ops.vllm.triton_split_qkv_rmsnorm_mrope(
                **op_kwargs,
                cos_sin=cache,
                positions=positions,
                has_gate=True,
            )
            if gate_out is None:
                return result
            q, k, v, projected_gate = result
            assert projected_gate is not None
            gate_out.copy_(projected_gate.view_as(gate_out))
            return q, k, v, gate_out.view(qkv.shape[0], -1)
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
        raw_section = getattr(self.rotary_emb, "mrope_section", None)
        mrope_section = list(raw_section) if raw_section is not None else [11, 11, 10]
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
            mrope_section=mrope_section,
            rope_dim=self.rotary_emb.rotary_dim,
            index_projection=index_projection,
            planar_kv=layer_kv_format(self) in (QSAKVCacheFormat.MXFP8_C8, QSAKVCacheFormat.INT8_C8),
            write_index_payload=self._write_index_payload,
        )

    def bind_kv_cache(self, kv_cache: QSAKVCache | torch.Tensor) -> None:
        if layer_kv_format(self).is_mx:
            QSAMXFPVScale.bind(self, kv_cache)
            return

        if isinstance(kv_cache, torch.Tensor) and self.hisparse_cache is None:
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

    @staticmethod
    def _can_fuse_main_kv_store(
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        num_tokens: int,
        skip_topk: bool,
    ) -> bool:
        """Select joint LIv2/KV storage for supported execution and layouts.

        QKV preparation, cache allocation and attention metadata establish the
        paired shapes, devices, dtypes and row counts before this dispatch.
        """
        if not use_qsa_hotpath() or skip_topk or num_tokens == 0:
            return False
        # Flatten local KV heads only when their inner storage is dense. Outer
        # row strides remain supported by the pack/store kernel; no copy needed.
        if key.ndim == 3 and any(t.stride(2) != 1 or t.stride(1) != t.shape[2] for t in (key, value)):
            return False
        row_width = key.shape[-1] if key.ndim == 2 else key.shape[1] * key.shape[2]
        return key_cache.ndim == 4 and key_cache.shape[2] == 1 and key_cache.shape[3] == row_width

    def supports_mtp_prefill_rows(self) -> bool:
        parallel = self.vllm_config.parallel_config
        transfer = self.vllm_config.kv_transfer_config
        # Small-M projections may change draft logits. Limit the optimization
        # to dedicated prefill producers, never local generation or consumers.
        return (
            transfer is not None
            and transfer.kv_role == "kv_producer"
            and self.is_mtp_qsa
            and self.hisparse_cache is None
            and self.vllm_config.attention_config.hisparse_config is None
            and parallel.tensor_parallel_size in (1, 2)
            and parallel.data_parallel_size == 1
            and parallel.prefill_context_parallel_size == parallel.decode_context_parallel_size == 1
            and layer_kv_format(self) in (QSAKVCacheFormat.INT8_C8, QSAKVCacheFormat.BF16)
        )

    def mtp_prefill_rows(self, rows: torch.Tensor, num_tokens: int) -> torch.Tensor | None:
        if self.indexer.skip_topk or not is_forward_context_available():
            return None
        ctx = get_forward_context()
        if ctx.cudagraph_runtime_mode != CUDAGraphMode.NONE or not isinstance(ctx.attn_metadata, dict):
            return None
        main = ctx.attn_metadata.get(self.layer_name)
        if main is None:
            return None
        n = getattr(main, "mtp_prefill_reqs", 0)
        if not (0 < n < num_tokens and n <= rows.shape[0] and main.num_actual_tokens == num_tokens):
            return None
        if main.block_table.shape[0] != n or torch.npu.is_current_stream_capturing():
            return None
        return rows[:n].long()

    def forward_mtp_prefill(
        self, positions: torch.Tensor, hidden_states: torch.Tensor, rows: torch.Tensor
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        index_query = index_key = None
        if self.fuse_indexer_projection:
            qkv, index_qk = qkv.split((self.main_qkv_size, self.index_qk_size), dim=-1)
            index_query, index_key = self.indexer.prepare_projected_qk(index_qk, positions)
        q, k, v, gate = self._project_qkv_gate(qkv, positions)
        output = q.new_empty((rows.shape[0], self.num_heads, self.head_dim))
        self._run_qsa(
            hidden_states,
            positions,
            q.view(-1, self.num_heads, self.head_dim),
            k.view(-1, self.num_kv_heads, self.head_dim),
            v.view(-1, self.num_kv_heads, self.head_dim),
            output,
            projected_index_query=index_query,
            projected_index_key=index_key,
            select_rows=rows,
        )
        flat = output.flatten(1)
        if gate is not None:
            flat = flat * torch.sigmoid(gate.index_select(0, rows))
        result, _ = self.o_proj(flat)
        return result

    def _has_native_qsa_impl(self) -> bool:
        impl_d = getattr(self.impl, "__dict__", {})
        return type(self.impl) is AscendQSAImpl and "forward" not in impl_d and "do_kv_cache_update" not in impl_d

    def _can_fuse_c8_main_prepare(
        self,
        fused_projection: torch.Tensor | None,
        positions: torch.Tensor,
        side_metadata: Any,
        plan: QSARequestPlan | None,
        num_tokens: int,
        metadata: dict[str, Any],
    ) -> bool:
        """Check eligibility for fused INT8 C8 / A5 MXFP8 main QSA preparation."""
        kv_kind = layer_kv_format(self)
        if not (num_tokens > 0 and use_qsa_hotpath() and self._fused_prepare_rope_eligible(positions)):
            return False
        if kv_kind is QSAKVCacheFormat.INT8_C8:
            return True
        if kv_kind is not QSAKVCacheFormat.MXFP8_C8 or fused_projection is None or not self.fuse_indexer_projection:
            return False
        comp_meta = metadata.get(self.indexer.compressed_key_cache.prefix)
        return (
            self._has_native_qsa_impl()
            and plan is not None
            and not plan.decode_spans
            and plan.covered_rows == num_tokens
            and comp_meta is not None
            and self.indexer._can_fuse_indexer_prepare(positions, side_metadata, comp_meta, allow_fp8=True)
        )

    def _run_fused_c8_decode_prepare(
        self,
        projection: torch.Tensor,
        index_qk: torch.Tensor,
        positions: torch.Tensor,
        gate: torch.Tensor,
        main_metadata: Any,
        side_metadata: Any,
        comp_meta: Any,
        num_tokens: int,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ]:
        """Execute single-kernel INT8 C8 Decode main Q/Gate/KV + Indexer QLI query/K compress."""
        comp_cache = self.indexer.compressed_key_cache.kv_cache
        assert isinstance(comp_cache, torch.Tensor)
        c8_q_out, qli_out = qsa_c8_decode_prepare(
            projection,
            index_qk,
            positions=positions,
            cos_sin=self.rotary_emb._match_cos_sin_cache_dtype(projection),  # noqa: SLF001
            q_weight=self.q_norm.weight,
            k_weight=self.k_norm.weight,
            index_q_weight=self.indexer.q_layernorm.weight,
            index_k_weight=self.indexer.k_layernorm.weight,
            gate_output=gate,
            main_key_cache=self.kv_cache[0],
            main_value_cache=self.kv_cache[1],
            main_key_scale_cache=self.kv_cache[2],
            main_v_scale=self.fa_v.scale,
            main_slot_mapping=main_metadata.slot_mapping,
            compressor_state_cache=self.indexer.raw_key_cache.key_cache,
            rope_position_cache=getattr(self.indexer.raw_key_cache, "rope_position_cache", None),
            compressor_state_table=side_metadata.block_table,
            raw_slots=side_metadata.slot_mapping,
            query_start_loc=side_metadata.query_start_loc,
            logical_positions=side_metadata.logical_positions,
            compressed_slots=comp_meta.slot_mapping,
            token_to_req=side_metadata.token_to_req,
            compressed_cache=comp_cache,
            num_live_tokens=num_tokens,
            num_q_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            index_num_q_heads=self.indexer.index_n_heads,
            index_head_size=self.indexer.index_head_dim,
            main_eps=self.q_norm.variance_epsilon,
            index_q_eps=self.indexer.q_layernorm.variance_epsilon,
            index_k_eps=self.indexer.k_layernorm.variance_epsilon,
            rope_dim=self.rotary_emb.rotary_dim,
            compress_ratio=self.indexer.compress_ratio,
            fuse_qli_query=not self.indexer.skip_topk,
        )
        empty_kv = gate.new_empty((0, self.num_kv_heads, self.head_dim))
        return gate.view(-1, self.num_heads, self.head_dim), empty_kv, empty_kv, c8_q_out, qli_out

    def _run_fused_c8_main_prepare(
        self,
        projection: torch.Tensor,
        index_projection: torch.Tensor | None,
        positions: torch.Tensor,
        gate: torch.Tensor,
        main_metadata: Any,
        plan: QSARequestPlan | None,
        num_tokens: int,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        tuple[torch.Tensor, torch.Tensor] | None,
        bool,
    ]:
        """Execute fused INT8 C8 / A5 MXFP8 main Q/Gate split, C8 query quantization, and C8 KV page writes."""
        main_w = 2 * (self.q_size + self.kv_size)
        raw_index_qk = (
            index_projection
            if index_projection is not None
            else (projection[:, main_w:] if projection.shape[-1] > main_w else None)
        )
        store_kv = (
            layer_kv_format(self) is QSAKVCacheFormat.INT8_C8
            and self._has_native_qsa_impl()
            and getattr(self, "q_rot", None) is None
        )
        fuse_q = plan is None and store_kv
        q_out, kv_out, c8_q_out = qsa_c8_main_prepare(
            projection,
            positions=positions,
            cos_sin=self.rotary_emb._match_cos_sin_cache_dtype(projection),  # noqa: SLF001
            q_weight=self.q_norm.weight,
            k_weight=self.k_norm.weight,
            gate_output=gate,
            num_live_tokens=num_tokens,
            num_q_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            main_eps=self.q_norm.variance_epsilon,
            rope_dim=self.rotary_emb.rotary_dim,
            write_bf16_qkv=not fuse_q,
            fuse_main_c8_query=fuse_q,
            main_key_cache=self.kv_cache[0] if store_kv else None,
            main_value_cache=self.kv_cache[1] if store_kv else None,
            main_key_scale_cache=self.kv_cache[2] if store_kv else None,
            main_v_scale=self.fa_v.scale if store_kv else None,
            main_slot_mapping=main_metadata.slot_mapping if store_kv else None,
        )
        if fuse_q:
            empty_kv = gate.new_empty((0, self.num_kv_heads, self.head_dim))
            return gate.view(-1, self.num_heads, self.head_dim), empty_kv, empty_kv, raw_index_qk, c8_q_out, True
        assert q_out is not None and kv_out is not None
        return (
            q_out.view(-1, self.num_heads, self.head_dim),
            kv_out[:, 0].view(-1, self.num_kv_heads, self.head_dim),
            kv_out[:, 1].view(-1, self.num_kv_heads, self.head_dim),
            raw_index_qk,
            None,
            store_kv,
        )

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
        projected_index_query: torch.Tensor | None = None,
        projected_index_key: torch.Tensor | None = None,
        select_rows: torch.Tensor | None = None,
    ) -> None:
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            if self.vllm_config is not None and self.vllm_config.parallel_config.decode_context_parallel_size > 1:
                reserve_qsa_gather_workspace(self)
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

        pcp_context = getattr(side_metadata, "pcp_context", None)
        plan = getattr(main_metadata, "qsa_request_plan", None)
        use_dcp = getattr(main_metadata, "qsa_dcp_batches", None) is not None
        indexer_pcp_payload = None
        main_kv_payload = None
        c8_main_kv_stored = False
        prequantized_c8_query: tuple[torch.Tensor, torch.Tensor] | None = None
        indexer_raw_kwargs: dict[str, Any] = {}
        packed_proj = fused_projection if fused_projection is not None else qkv
        if packed_proj is not None:
            if gate is None:
                raise RuntimeError("Fused QSA preparation requires an output gate")
            idx_proj = index_projection if fused_projection is not None else None
            if (
                not hisparse
                and not use_dcp
                and pcp_context is None
                and self._can_fuse_c8_main_prepare(
                    fused_projection, positions, side_metadata, plan, num_tokens, metadata
                )
            ):
                comp_meta = metadata.get(self.indexer.compressed_key_cache.prefix)
                if (
                    select_rows is None
                    and plan is None
                    and num_tokens <= QSA_C8_DECODE_MAX_TOKENS
                    and layer_kv_format(self) is QSAKVCacheFormat.INT8_C8
                    and self._has_native_qsa_impl()
                    and getattr(self, "q_rot", None) is None
                    and getattr(self.indexer, "qsa_indexer_format", None) is QSAIndexerFormat.INT8_DYNAMIC
                    and comp_meta is not None
                    and getattr(comp_meta, "qsa_dcp_batches", None) is None
                ):
                    main_w = 2 * (self.q_size + self.kv_size)
                    if idx_proj is not None:
                        idx_qk = idx_proj
                    elif packed_proj.shape[-1] > main_w:
                        idx_qk = packed_proj[:, main_w:]
                    else:
                        proj_in = (
                            hidden_states[:num_tokens]
                            if prepared_input is None
                            else qsa_dynamic_quant_prefix(prepared_input, num_tokens)
                        )
                        idx_qk = self.indexer.index_qk_proj(proj_in)[0]
                    query, key, value, prequantized_c8_query, prequantized_qli_query = (
                        self._run_fused_c8_decode_prepare(
                            packed_proj, idx_qk, positions, gate, main_metadata, side_metadata, comp_meta, num_tokens
                        )
                    )
                    c8_main_kv_stored = True
                    indexer_raw_kwargs["indexer_prepared"] = True
                    indexer_raw_kwargs["prequantized_qli_query"] = prequantized_qli_query
                else:
                    query, key, value, raw_index_qk, prequantized_c8_query, c8_main_kv_stored = (
                        self._run_fused_c8_main_prepare(
                            packed_proj, idx_proj, positions, gate, main_metadata, plan, num_tokens
                        )
                    )
                    if raw_index_qk is not None:
                        indexer_raw_kwargs["raw_index_qk"] = raw_index_qk
            elif fused_projection is not None:
                q, main_kv_payload, projected_index_query, projected_index_key, indexer_pcp_payload = (
                    self._project_qkv_indexer_gate(fused_projection, positions, gate, index_projection)
                )
                query = q.view(-1, self.num_heads, self.head_dim)
                key = main_kv_payload[:, 0].view(-1, self.num_kv_heads, self.head_dim)
                value = main_kv_payload[:, 1].view(-1, self.num_kv_heads, self.head_dim)
            else:
                q, k, v, projected_gate = self._project_qkv_gate(packed_proj, positions, gate_out=gate)
                if projected_gate is None:
                    raise RuntimeError("Fused QSA preparation requires an output gate")
                query = q.view(-1, self.num_heads, self.head_dim)
                key = k.view(-1, self.num_kv_heads, self.head_dim)
                value = v.view(-1, self.num_kv_heads, self.head_dim)

        if query is None or key is None or value is None:
            raise RuntimeError("QSA preparation did not produce Q/K/V tensors")

        # The indexer consumes hidden states, not the OSCAR-rotated Q/K/V.
        rotated = None
        if (
            getattr(self, "_overlap_prefill_oscar", False)
            and pcp_context is None
            and num_tokens >= 1024
            and plan is not None
            and not plan.decode_spans
            and query.device.type == "npu"
            and not torch.npu.is_current_stream_capturing()
        ):
            main_stream = torch.npu.current_stream()
            aux_stream = attention_calculation_stream()
            aux_stream.wait_stream(main_stream)
            with torch.npu.stream(aux_stream):
                for tensor in (query, key, value):
                    tensor.record_stream(aux_stream)
                rotated = rotate_oscar_qkv(self, query, key, value)
        elif getattr(self, "q_rot", None) is not None:
            query, key, value = rotate_oscar_qkv(self, query, key, value)
            # PCP must gather the rotated K/V, not the original projection.
            main_kv_payload = None
        # DCP gathers read the main cache before the deferred indexer can store it.
        if hisparse or use_dcp:
            main_key_cache = main_value_cache = None
        else:
            main_key_cache, main_value_cache = (_qsa_cache_store_view(cache) for cache in self.kv_cache[:2])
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
                allow_source_row_map=(
                    layer_kv_format(self) is QSAKVCacheFormat.BF16 and _allow_qsa_source_row_map(self.indexer.skip_topk)
                ),
            )
            write_key, write_value = gathered_main_kv.unbind(dim=1)
        can_fuse_main_store = (
            not c8_main_kv_stored
            and select_rows is None
            and main_key_cache is not None
            and layer_kv_format(self) is QSAKVCacheFormat.BF16
            and self._can_fuse_main_kv_store(
                write_key,
                write_value,
                main_key_cache,
                num_tokens,
                self.indexer.skip_topk,
            )
        )
        if can_fuse_main_store and write_key.ndim == 3:
            write_key = write_key.flatten(1)
            write_value = write_value.flatten(1)
        fused_key_cache = canonicalize_singleton_dim_strides(main_key_cache) if can_fuse_main_store else None
        fused_value_cache = canonicalize_singleton_dim_strides(main_value_cache) if can_fuse_main_store else None
        main_kv_already_stored = can_fuse_main_store or c8_main_kv_stored

        # Only a complete target Union prefill can bypass the packed buffer.
        # The main K/V store may run independently of index selection.
        union_only = (
            select_rows is None  # MTP scatters packed indices back to the selected rows.
            and plan is not None
            and pcp_context is None
            and not self.is_mtp_qsa
            and num_tokens > 0
            and plan.covered_rows == num_tokens
            and not plan.decode_spans
            and self.indexer.compress_ratio == GBSA_COMPRESS_RATIO
            and use_qsa_hotpath()
        )
        out_rows = num_tokens if select_rows is None else select_rows.shape[0]
        selected = self.topk_indices_buffer[:out_rows]
        dcp_topk = None
        if select_rows is not None:
            compressed = metadata[self.indexer.compressed_key_cache.prefix]
            if projected_index_query is None or projected_index_key is None:
                projected_index_query, projected_index_key = self.indexer.project_qk(hidden_states, positions)
            self.indexer._update_and_compress(projected_index_key, positions, side_metadata, compressed)
            # Rebuild the read-only view after the full cache update. replace()
            # drops precomputed schedules and Union plans for the original rows.
            side_metadata = replace(
                compressed,
                num_actual_tokens=out_rows,
                num_decodes=out_rows,
                num_decode_tokens=out_rows,
                num_prefills=0,
                num_prefill_tokens=0,
                max_query_len=1,
                decode_query_len=1,
                query_start_loc=torch.arange(out_rows + 1, device=query.device, dtype=compressed.query_start_loc.dtype),
                token_to_req=compressed.token_to_req.index_select(0, select_rows),
                logical_positions=compressed.logical_positions.index_select(0, select_rows),
                visible_blocks=compressed.visible_blocks.index_select(0, select_rows),
            )
            selected = self.indexer._select(projected_index_query.index_select(0, select_rows), side_metadata, selected)
            query = query.index_select(0, select_rows)
            main_metadata = replace(main_metadata, num_actual_tokens=out_rows, max_query_len=1)
        elif use_dcp:
            selected, dcp_topk = self.indexer.prepare_topk(
                hidden_states,
                positions,
                selected,
                prepared_input=prepared_input,
                projected_index_query=projected_index_query,
                projected_index_key=projected_index_key,
                indexer_pcp_payload=indexer_pcp_payload,
            )
        else:
            selected = self.indexer(
                hidden_states,
                positions,
                selected,
                attn=self,  # type: ignore[call-arg]
                prepared_input=prepared_input,
                main_key=write_key if can_fuse_main_store else None,
                main_value=write_value if can_fuse_main_store else None,
                main_key_cache=fused_key_cache if can_fuse_main_store else None,
                main_value_cache=fused_value_cache if can_fuse_main_store else None,
                main_slot_mapping=main_metadata.slot_mapping if can_fuse_main_store else None,
                main_source_row_map=source_row_map if can_fuse_main_store else None,
                union_only=union_only,
                projected_index_query=projected_index_query,
                projected_index_key=projected_index_key,
                indexer_pcp_payload=indexer_pcp_payload,
                **indexer_raw_kwargs,
            )[0]
        expected_width = self.indexer.token_topk // GBSA_COMPRESS_RATIO if union_only else self.indexer.output_width
        if selected.shape != (out_rows, expected_width):
            raise RuntimeError("QSA indexer returned an invalid selection shape")
        if rotated is not None:
            main_stream.wait_stream(aux_stream)
            for tensor in rotated:
                tensor.record_stream(main_stream)
            query, write_key, write_value = rotated
        if hisparse:
            from .hisparse import run_qsa_hisparse

            run_qsa_hisparse(self, main_metadata, side_metadata, selected, query, key, value, output)
            restore_oscar_output_(self, output)
            return
        if not main_kv_already_stored:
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
        impl_kwargs: dict[str, Any] = dict(
            token_to_req=side_metadata.token_to_req,
            logical_positions=side_metadata.logical_positions,
            seq_lens=side_metadata.seq_lens,
            dcp_topk=dcp_topk,
            union_blocks=selected if union_only else None,
        )
        if prequantized_c8_query is not None:
            impl_kwargs["prequantized_c8_query"] = prequantized_c8_query
        if gate is not None and not hisparse and select_rows is None and _can_fuse_c8_output_gate(self):
            impl_kwargs["gate_out"] = gate
        with attention_transfer_window():
            impl.forward(self, query, self.kv_cache, main_metadata, output, **impl_kwargs)
        restore_oscar_output_(self, output)
        if select_rows is not None:
            # Upstream compact_topk_indices still gathers the original row IDs.
            # The destination can overlap the compact prefix used by GBSA.
            self.topk_indices_buffer.index_copy_(0, select_rows, selected.clone())
        maybe_save_kv_layer_to_connector(self.layer_name, list(self.kv_cache))


def _qsa_forward(hidden_states: torch.Tensor, positions: torch.Tensor, layer_name: LayerNameType) -> torch.Tensor:
    layer = get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)]
    return layer.forward(positions, hidden_states)


def _qsa_forward_fake(hidden_states: torch.Tensor, positions: torch.Tensor, layer_name: LayerNameType) -> torch.Tensor:
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="qwen4_exp_ascend_qsa_forward",
    op_func=_qsa_forward,
    fake_impl=_qsa_forward_fake,
    mutates_args=[],
)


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
        # The weights stay merged even when the fused preparation kernels are unavailable.
        if (
            use_qsa_hotpath()
            and can_share_qsa_quant_input(hidden_states)
            and fused_projection.dtype == torch.bfloat16
            and fused_projection.is_contiguous()
            and layer._fused_prepare_rope_eligible(positions)
        ):
            layer._run_qsa(
                hidden_states, positions, None, None, None, output, gate=gate, fused_projection=fused_projection
            )
        else:
            # Merged weights cannot fall back to upstream's original QKV layout.
            qkv, index_qk = fused_projection.split((layer.main_qkv_size, layer.index_qk_size), dim=-1)
            index_query, index_key = layer.indexer.prepare_projected_qk(index_qk, positions)
            layer._run_qsa(
                hidden_states,
                positions,
                None,
                None,
                None,
                output,
                qkv=qkv,
                gate=gate,
                projected_index_query=index_query,
                projected_index_key=index_key,
            )
        return
    prepared = prepare_qsa_dynamic_quant(layer.qkv_proj, hidden_states)
    qkv, _ = layer.qkv_proj(prepared)
    use_fused_prepare = bool(
        layer.use_fused_qsa_prepare
        or (layer_kv_format(layer) is QSAKVCacheFormat.INT8_C8 and getattr(layer, "use_fused_qk_norm_rope_gate", True))
    )
    if (
        use_fused_prepare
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
    if use_fused_prepare:
        layer._run_qsa(hidden_states, positions, None, None, None, output, qkv=qkv, gate=gate, prepared_input=prepared)
    else:
        q, k, v, projected_gate = layer._project_qkv_gate(qkv, positions)
        rows = hidden_states.shape[0]
        query = q.view(rows, layer.num_heads, layer.head_dim)
        key = k.view(rows, layer.num_kv_heads, layer.head_dim)
        value = v.view(rows, layer.num_kv_heads, layer.head_dim)
        assert projected_gate is not None
        gate.copy_(projected_gate.view_as(gate))
        layer._run_qsa(hidden_states, positions, query, key, value, output, gate=gate, prepared_input=prepared)


def _qsa_shared_dynamic_quant_fake(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    output: torch.Tensor,
    gate: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    # The schema already describes writes to the caller-provided buffers.
    return None


direct_register_custom_op(
    op_name="ascend_qsa_shared_dynamic_quant",
    op_func=_qsa_shared_dynamic_quant_with_output,
    fake_impl=_qsa_shared_dynamic_quant_fake,
    mutates_args=["output", "gate"],
)


__all__ = ["AscendQSAIndexer", "AscendQwen4ExpQSAAttention"]
