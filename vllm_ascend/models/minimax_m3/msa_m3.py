# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3 sparse attention and indexer backends for Ascend."""

from __future__ import annotations

import typing
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from importlib.util import find_spec
from typing import Any, ClassVar, cast

import torch
import torch_npu
from torch import nn
from torch.nn.parameter import Parameter
from vllm.config import CacheConfig, VllmConfig, get_current_vllm_config, get_current_vllm_config_or_none
from vllm.config.cache import CacheDType
from vllm.distributed import divide, get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size, get_tp_group
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.linear import (
    QKVParallelLinear,
    adjust_block_scale_shard,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.parameter import BasevLLMParameter, BlockQuantScaleParameter
from vllm.model_executor.utils import copy_weight_, is_weights_pre_processed
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImplBase,
    AttentionLayer,
    AttentionMetadata,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
    MultipleOf,
    max_decode_query_len,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheSpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.attention_mask import AttentionMaskBuilder
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.attention.utils import KVCacheRuntimeShapes
from vllm_ascend.core.kv_cache_interface import AscendMiniMaxM3Int8CacheSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.device.hardware_profile import (
    DeviceAdaptorFamily,
    HardwareCapability,
    get_current_hardware_profile,
)
from vllm_ascend.models.minimax_m3.ops.msa_m3_npu import (
    _MSA_INDEX_BLOCK_SIZE,
    _can_use_index_score_topk_fusion,
    _decode_gbsa_metadata_key,
    _minimax_m3_sparse_attn_gbsa,
    minimax_m3_index_decode_sharded,
    minimax_m3_sparse_attn,
    minimax_m3_sparse_attn_decode,
    prepare_decode_gbsa_metadata,
)
from vllm_ascend.models.minimax_m3.ops.msa_m3_npu import (
    minimax_m3_index_decode as minimax_m3_index_decode_ascendc,
)
from vllm_ascend.models.minimax_m3.ops.msa_m3_npu import (
    minimax_m3_index_prefill as minimax_m3_index_prefill_ascendc,
)
from vllm_ascend.models.minimax_m3.ops.msa_m3_union import (
    UNION_SIZE,
    minimax_m3_sparse_attn_union,
    prefill_topk_counts_cpu,
    prepare_union_gbsa_metadata,
    union_counts_match_indices,
)
from vllm_ascend.ops.linear import AscendColumnParallelLinear, AscendUnquantizedLinearMethod
from vllm_ascend.ops.linear_op import get_parallel_op
from vllm_ascend.ops.triton.msa.remap_index_slots import remap_index_slots
from vllm_ascend.ops.triton.sharded_indexer import build_local_key_lengths
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ, AscendDeviceType, get_ascend_device_type

# Minimum used by heterogeneous-KV alignment; the final FP8 cache block is 128.
_MINIMAX_M3_FP8_KV_CACHE_BLOCK_SIZE = 64

MainKVCacheFormat = typing.Literal["native", "fp8_fallback", "a8c4"]
_A8C4_MAX_DECODE_QUERY_LEN = 16


def _needs_compact_prefill_for_spec_decode(config: VllmConfig) -> bool:
    # Query length includes the verification token and any extra drafting slots.
    # Check the whole stage so the indexer and all KV groups split at the same
    # row, even when only the decode node enables speculative decoding.
    return max_decode_query_len(config) > _A8C4_MAX_DECODE_QUERY_LEN and any(
        getattr(layer, "main_kv_cache_format", None) == "a8c4"
        for layer in config.compilation_config.static_forward_context.values()
    )


def get_indexer_cp_size(vllm_config: VllmConfig) -> int:
    """Return the Indexer CP width; model initialization validates its layout."""
    if not getattr(vllm_config.attention_config, "indexer_decode_cp", False):
        return 1
    return vllm_config.parallel_config.tensor_parallel_size


def _validate_indexer_cp_config(vllm_config: VllmConfig) -> None:
    """Validate the initial layout once, before KV planning changes its span."""
    if not getattr(vllm_config.attention_config, "indexer_decode_cp", False):
        return
    # Import lazily because the model imports the indexer definitions here.
    from vllm_ascend.models.minimax_m3.minimax_m3 import _get_text_config, _sparse_attention_layer_ids

    config = _get_text_config(vllm_config)
    parallel = vllm_config.parallel_config
    if parallel.tensor_parallel_size not in (2, 4):
        raise ValueError(f"MiniMax indexer_decode_cp requires TP2 or TP4; got TP{parallel.tensor_parallel_size}.")
    sparse = getattr(config, "sparse_attention_config", None) or {}
    index_heads = sparse.get("sparse_num_index_heads", 1) if sparse else config.index_n_heads
    if index_heads != 4 or _sparse_attention_layer_ids(config) != set(range(config.num_hidden_layers)):
        raise ValueError("MiniMax indexer_decode_cp requires an all-MSA model with four index heads.")
    if (
        vllm_config.cache_config.block_size != _MSA_INDEX_BLOCK_SIZE
        or parallel.cp_kv_cache_interleave_size != _MSA_INDEX_BLOCK_SIZE
    ):
        raise ValueError("MiniMax indexer_decode_cp requires --block-size 128 and --cp-kv-cache-interleave-size 128.")
    if parallel.decode_context_parallel_size != 1 or parallel.prefill_context_parallel_size != 1:
        raise ValueError("MiniMax indexer_decode_cp requires ordinary attention DCP=1 and PCP=1.")
    transfer = vllm_config.kv_transfer_config
    if transfer and transfer.is_kv_producer and not transfer.is_kv_consumer:
        raise ValueError("Disable MiniMax indexer_decode_cp on a dedicated prefill producer.")


@lru_cache
def _cann_index_score_available() -> bool:
    """Whether the installed CANN ops-transformer package ships MsaIndexScore.

    This is a toolchain/dependency question, not a vLLM-version one: newer
    CANN wheels provide the op, older ones keep the Triton path.
    """
    if find_spec("cann_ops_transformer") is None:
        return False
    try:
        _ = import_module("cann_ops_transformer.ops").msa_index_score
    except Exception:  # noqa: BLE001 -- optional toolchain, any failure -> Triton
        return False
    return True


# MiniMax-M3 index-score kernels select the CANN path when the op is installed.
_CANN_INDEX_SCORE_AVAILABLE = _cann_index_score_available()

# Use CANN MsaIndexScore for prefill and decode on every device when the
# installed CANN package provides the op, keeping A5 aligned with A3. Triton
# kernels stay importable as a fallback/rollback path.
_USE_ASCENDC_INDEX_SCORE_PREFILL = _CANN_INDEX_SCORE_AVAILABLE
_USE_ASCENDC_INDEX_SCORE_DECODE = _CANN_INDEX_SCORE_AVAILABLE

if get_current_hardware_profile().device_adaptor_family == DeviceAdaptorFamily.FP8_OPTIMIZED:
    from vllm_ascend.ops.triton.msa.msa_m3_index_topk import (
        minimax_m3_index_decode,
        minimax_m3_index_score,
        minimax_m3_index_topk,
    )

    _TRITON_DECODE_SUPPORTS_SORTED_INDICES = True
else:
    from vllm_ascend.models.minimax_m3.ops.msa_m3_triton import (
        minimax_m3_index_decode,
        minimax_m3_index_score,
        minimax_m3_index_topk,
    )

    # The legacy A2/A3 producer returns unsorted IDs and has no sort_indices
    # argument. Its GBSA consumer must retain valid-prefix normalization.
    _TRITON_DECODE_SUPPORTS_SORTED_INDICES = False


# CANN GenericBlockSparseAttentionMetadata returns exactly 1024 int32 values.
_GBSA_METADATA_SIZE = 1024

# Each D128 FP8 K/V page pair costs 32 KiB. Bound temporary prefill
# storage to 256 MiB per rank, including padding between requests.
_MAX_COMPACT_UNION_PAGES = 8192


@lru_cache
def _can_use_union_attention(
    kv_cache_dtype: str | torch.dtype,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    block_size: int,
) -> bool:
    """Select Union prefill for supported geometry and device-specific KV dtypes."""
    if not (
        (
            kv_cache_dtype in ("auto", "bfloat16", "float16", torch.bfloat16, torch.float16)
            or (
                get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION)
                and kv_cache_dtype in ("fp8", "fp8_e4m3", torch.float8_e4m3fn)
            )
        )
        and num_kv_heads == 1  # UnionSparseGen currently supports one KV head.
        and 1 <= num_heads <= 16  # Supported local query-head range in Union GBSA.
        and head_size == _MSA_INDEX_BLOCK_SIZE
        and block_size == _MSA_INDEX_BLOCK_SIZE
    ):
        return False
    try:
        from cann_ops_nn.ops.index.union_sparse_gen.union_sparse_gen import union_sparse_gen_builder
        from cann_ops_transformer.ops.attention.generic_block_sparse_attention.generic_block_sparse_attention import (
            generic_block_sparse_attention_op_builder,
        )

        # Optional wrappers JIT-load their native backend before graph capture.
        union_sparse_gen_builder.load()
        generic_block_sparse_attention_op_builder.load()
    except (ImportError, OSError, RuntimeError):
        # An unavailable Union extension retains the existing native fallback.
        return False
    return True


def _active_decode_num_reqs(
    num_decodes: int,
    num_decode_tokens: int,
    decode_query_len: int,
) -> int:
    """Return the number of real decode requests, ignoring FIA/graph padding."""
    if decode_query_len <= 0:
        return 0
    return min(num_decodes, num_decode_tokens // decode_query_len)


def _active_prefill_num_reqs(
    num_prefills: int,
    num_prefill_tokens: int,
    query_start_loc_cpu: torch.Tensor,
    num_decodes: int,
) -> int:
    """Return real prefill requests, ignoring FIA/SP tail padding segments."""
    if num_prefills <= 0 or num_prefill_tokens <= 0:
        return 0
    qsl_cpu = query_start_loc_cpu.detach().cpu()
    num_reqs_fia = int(qsl_cpu.shape[0] - 1)
    active = 0
    tokens_accounted = 0
    for i in range(num_decodes, min(num_reqs_fia, num_decodes + num_prefills)):
        query_len = int(qsl_cpu[i + 1] - qsl_cpu[i])
        if query_len <= 0:
            continue
        if tokens_accounted + query_len > num_prefill_tokens:
            break
        tokens_accounted += query_len
        active += 1
    if active > 0:
        return active
    return min(1, num_prefills)


def _is_minimax_m3_fp8_kv_cache(vllm_config: VllmConfig | None) -> bool:
    if vllm_config is None:
        return False
    model_config = vllm_config.model_config
    cache_config = vllm_config.cache_config
    architectures = getattr(getattr(model_config, "hf_config", None), "architectures", None) or ()
    return (
        any(
            architecture in ("MiniMaxM3SparseForCausalLM", "MiniMaxM3SparseForConditionalGeneration")
            for architecture in architectures
        )
        and cache_config is not None
        and cache_config.cache_dtype in ("fp8", "fp8_e4m3")
        and bool(cache_config.kv_cache_dtype_skip_layers)
        and get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION)
    )


class AscendMiniMaxM3DenseBackend(AscendAttentionBackend):
    @classmethod
    def get_runtime_shapes_and_dtypes(
        cls,
        spec: AttentionSpec,
        num_blocks: int,
        layout: KVCacheLayout = KVCacheLayout.LBNHC,
        kernel_block_size: int | None = None,
    ) -> tuple[KVCacheRuntimeShapes, tuple[torch.dtype, ...]]:
        # M3 uses standard K/V views with different kernel block sizes.
        # Call the base class directly to pass its exact-type check.
        return AscendAttentionBackend.get_runtime_shapes_and_dtypes(
            spec, num_blocks, layout=layout, kernel_block_size=kernel_block_size
        )

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int]:
        if _is_minimax_m3_fp8_kv_cache(get_current_vllm_config_or_none()):
            return [_MINIMAX_M3_FP8_KV_CACHE_BLOCK_SIZE, 128]
        return [128]

    @classmethod
    def supports_pcp(cls) -> bool:
        # Only the block declaration differs; retain the parent's CP support.
        return AscendAttentionBackend.supports_pcp()


def _get_minimax_m3_dense_backend(backend: type[AttentionBackend]) -> type[AttentionBackend]:
    if backend is AscendAttentionBackend and _is_minimax_m3_fp8_kv_cache(get_current_vllm_config_or_none()):
        return AscendMiniMaxM3DenseBackend
    return backend


class AscendMiniMaxM3IndexerBackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16, torch.float16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "int8",
        "fp8",
        "fp8_e4m3",
        "fp8_e5m2",
    ]

    @staticmethod
    def get_name() -> str:
        return "ASCEND_MINIMAX_M3_SPARSE_INDEXER"

    @staticmethod
    def uses_contiguous_cache_components(spec: AscendSFAIndexerCacheSpec) -> bool:
        # Keep K and scale in separate planes so MsaIndexScore can read both without a scale copy.
        return spec.contiguous_cache_components

    @classmethod
    def get_runtime_shapes_and_dtypes(
        cls,
        spec: AscendSFAIndexerCacheSpec,
        num_blocks: int,
        layout: KVCacheLayout = KVCacheLayout.LBNHC,
        kernel_block_size: int | None = None,
    ) -> tuple[KVCacheRuntimeShapes, tuple[torch.dtype, ...]]:
        """Split each rank's local index rows into kernel pages without a KV head axis."""
        block_size = _MSA_INDEX_BLOCK_SIZE if kernel_block_size is None else kernel_block_size
        local_rows = spec.num_states
        if block_size <= 0 or local_rows % block_size:
            raise ValueError("MiniMax indexer kernel block size must divide the rank-local rows.")
        blocks = num_blocks * spec.sfa_dcp_replicated_indexer_size * (local_rows // block_size)
        key_shape = cls.get_kv_cache_shape(blocks, block_size, spec.num_kv_heads, spec.head_size)
        if not spec.scale_dim:
            return (key_shape,), (spec.dtype,)
        scale_shape = cls.get_kv_cache_shape(blocks, block_size, spec.num_kv_heads, spec.scale_dim)
        if spec.cache_sparse_li_c4:
            scale_shape = (*scale_shape[:-1], spec.scale_dim // 2, 2)
        return (key_shape, scale_shape), (spec.dtype, spec.scale_dtype)

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        # vLLM #60271 added the batch-invariance support check in
        # `init_attn_backend` in both supported vLLM revisions.
        return True

    @staticmethod
    def get_impl_cls() -> type[AscendMiniMaxM3IndexerImpl]:
        return AscendMiniMaxM3IndexerImpl

    @staticmethod
    def get_builder_cls() -> type[AscendMiniMaxM3IndexerMetadataBuilder]:
        return AscendMiniMaxM3IndexerMetadataBuilder

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [128]

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        if _is_minimax_m3_fp8_kv_cache(get_current_vllm_config_or_none()):
            # Match dense attention's mixed-KV alignment minimum on every PP
            # stage. Upstream alignment keeps the final FP8 block at 128.
            return [_MINIMAX_M3_FP8_KV_CACHE_BLOCK_SIZE, 128]
        return [128]

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        del num_kv_heads, cache_dtype_str
        return (num_blocks, block_size, head_size)


class AscendMiniMaxM3IndexerCache(nn.Module, AttentionLayerBase):
    def __init__(
        self,
        head_dim: int,
        prefix: str,
        cache_config: CacheConfig | None = None,
        kv_cache_dtype: str = "auto",
        kv_cache_torch_dtype: torch.dtype = torch.bfloat16,
        local_blocks: int = 0,
    ) -> None:
        super().__init__()
        self.kv_cache = torch.tensor([])
        self.head_dim = head_dim
        self.dtype = kv_cache_torch_dtype
        self.kv_cache_dtype = kv_cache_dtype
        self.prefix = prefix
        self.cache_config = cache_config
        self.local_blocks = local_blocks
        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    def get_kv_cache_config(self, vllm_config: VllmConfig):
        spec = self.get_kv_cache_spec(vllm_config)
        return FullAttentionManager.layer_config(spec)

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        shards = get_indexer_cp_size(vllm_config)
        return AscendSFAIndexerCacheSpec(
            block_size=vllm_config.cache_config.block_size * shards,
            indexer_cp_size=shards,
            # The logical block spans all Indexer CP ranks. The planner divides block_size
            # by tokens_per_state to get the rows stored per rank (e.g. 512 / 4 = 128).
            tokens_per_state=shards,
            max_tp_shards=shards,
            num_kv_heads=1,
            head_size=self.head_dim // 2 if self.kv_cache_dtype == "mxfp4" else self.head_dim,
            dtype=self.dtype,
            cache_dtype_str=self.kv_cache_dtype,
            scale_dim=self.head_dim // 32 if self.kv_cache_dtype == "mxfp4" else int(self.dtype == torch.int8),
            scale_dtype=torch.float8_e8m0fnu
            if self.kv_cache_dtype == "mxfp4"
            else torch.float32
            if self.dtype == torch.int8
            else torch.int8,
            cache_sparse_li_c4=self.kv_cache_dtype == "mxfp4",
        )

    def forward(self) -> None: ...

    def get_attn_backend(self) -> type[AttentionBackend]:
        return AscendMiniMaxM3IndexerBackend


@dataclass
class AscendMiniMaxM3IndexerPrefillMetadata:
    cu_seqlens_q: torch.Tensor
    seq_lens: torch.Tensor
    context_lens: torch.Tensor
    block_table: torch.Tensor
    max_query_len: int
    max_seq_len: int
    start_loc: torch.Tensor | None = None
    gather_page_ids: torch.Tensor | None = None


@dataclass
class AscendMiniMaxM3IndexerDecodeMetadata:
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    max_seq_len: int
    decode_query_len: int
    cu_seqlens_q: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    start_loc: torch.Tensor | None = None
    local_seq_lens: torch.Tensor | None = None
    local_page_limits: torch.Tensor | None = None


@dataclass
class AscendMiniMaxM3IndexerMetadata(AttentionMetadata):
    seq_lens: torch.Tensor
    max_seq_len: int
    slot_mapping: torch.Tensor
    num_actual_tokens: int
    num_decodes: int
    num_decode_tokens: int
    num_prefills: int
    num_prefill_tokens: int
    causal_mask: torch.Tensor | None = None
    prefill: AscendMiniMaxM3IndexerPrefillMetadata | None = None
    decode: AscendMiniMaxM3IndexerDecodeMetadata | None = None


class AscendMiniMaxM3IndexerMetadataBuilder(AttentionMetadataBuilder[AscendMiniMaxM3IndexerMetadata]):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    reorder_batch_threshold: int = 1

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.context_len_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            dtype=torch.int32,
            device=device,
        )
        self.block_size = kv_cache_spec.block_size
        self.index_page_shards = get_indexer_cp_size(vllm_config)
        self._init_reorder_batch_threshold(
            1, supports_spec_as_decode=True, supports_dcp_with_varlen=self.index_page_shards > 1
        )
        if _needs_compact_prefill_for_spec_decode(vllm_config):
            self.reorder_batch_threshold = min(self.reorder_batch_threshold, _A8C4_MAX_DECODE_QUERY_LEN)
        if self.index_page_shards > 1:
            self.block_table_is_kernel_granular = True
            self.index_page_rank = get_tensor_model_parallel_rank()
            self.block_size = _MSA_INDEX_BLOCK_SIZE
            span = kv_cache_spec.block_table_block_size or kv_cache_spec.block_size
            pages_per_rank, remainder = divmod(span, self.block_size * self.index_page_shards)
            if remainder or not pages_per_rank:
                raise ValueError(f"Index K block span {span} must be a multiple of 128 x TP")
            self.index_page_offsets = torch.arange(pages_per_rank, dtype=torch.int32, device=device)
            self.expanded_index_tables: dict[int, torch.Tensor] = {}
            self.local_seq_lens_buffer = torch.empty_like(self.context_len_buffer)
            self.local_page_limit_buffer = torch.zeros_like(self.context_len_buffer)
            self.index_query_offsets = torch.arange(self.context_len_buffer.numel(), dtype=torch.int32, device=device)
            self.local_blocks = vllm_config.compilation_config.static_forward_context[layer_names[0]].local_blocks
            self.index_slot_mapping = torch.empty_like(self.context_len_buffer, dtype=torch.int64)
        self.prefill_cu_seqlens_q_buffer = torch.empty_like(self.context_len_buffer)
        self.prefill_start_loc_buffer = (
            torch.empty_like(self.context_len_buffer) if _USE_ASCENDC_INDEX_SCORE_PREFILL else None
        )
        self.decode_start_loc_buffer = None
        if _USE_ASCENDC_INDEX_SCORE_DECODE:
            # CP scores complete local history in dense mode, starting at zero.
            self.decode_start_loc_buffer = (
                torch.zeros_like(self.context_len_buffer)
                if self.index_page_shards > 1
                else torch.empty_like(self.context_len_buffer)
            )
        self.attn_mask_builder = AttentionMaskBuilder(device) if _USE_ASCENDC_INDEX_SCORE_PREFILL else None

    def _expand_index_block_table(self, table: torch.Tensor) -> torch.Tensor:
        n = self.index_page_offsets.numel()
        if n == 1:
            return table
        rows, cols = table.shape
        if cols not in self.expanded_index_tables:
            self.expanded_index_tables[cols] = table.new_empty(
                (max(rows, self.vllm_config.scheduler_config.max_num_seqs), cols, n)
            )
        pages = self.expanded_index_tables[cols][:rows]
        torch.add(self.index_page_offsets, table.unsqueeze(-1), alpha=n, out=pages)
        return pages.flatten(1)

    def _build_prefill_gather_metadata(
        self, table: torch.Tensor, seq_lens_cpu: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build physical page IDs and restore logical order after rank-major gathering."""
        counts = (seq_lens_cpu + self.block_size - 1) // self.block_size
        width = int(counts.max()) if counts.numel() else 0
        columns = torch.arange(width, device="cpu")
        owner = columns % self.index_page_shards
        local = columns // self.index_page_shards
        # Size lists by logical position so shared physical IDs and a partial
        # final page still give every rank the same collective count.
        local_width = min(table.shape[1], (width + self.index_page_shards - 1) // self.index_page_shards)
        rows = torch.arange(table.shape[0], device="cpu")[:, None]
        global_columns = torch.arange(local_width, device="cpu") * self.index_page_shards + self.index_page_rank
        valid = (global_columns < counts[:, None]).to(table.device, non_blocking=True)
        gather_page_ids = torch.where(valid, table[:, :local_width], 0).clamp_min_(0).flatten().long()
        gathered = (owner * table.shape[0] + rows) * local_width + local
        gathered_block_table = torch.where(columns < counts[:, None], gathered, 0).to(
            table.device, table.dtype, non_blocking=True
        )
        return gather_page_ids, gathered_block_table

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> AscendMiniMaxM3IndexerMetadata:
        num_tokens = common_attn_metadata.num_actual_tokens
        query_start_loc = common_attn_metadata.query_start_loc
        seq_lens = common_attn_metadata.seq_lens
        block_table = common_attn_metadata.block_table_tensor
        group_slots = common_attn_metadata.slot_mapping
        sharded = self.index_page_shards > 1
        if sharded:
            block_table = self._expand_index_block_table(block_table)
        slot_mapping = self.index_slot_mapping[: group_slots.numel()] if sharded else group_slots
        qsl_cpu = common_attn_metadata.query_start_loc_cpu

        num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = split_decodes_and_prefills(
            common_attn_metadata,
            decode_threshold=self.reorder_batch_threshold,
            require_uniform=True,
        )

        prefill_metadata: AscendMiniMaxM3IndexerPrefillMetadata | None = None
        active_prefills = 0
        if num_prefills > 0:
            active_prefills = _active_prefill_num_reqs(num_prefills, num_prefill_tokens, qsl_cpu, num_decodes)
            prefill_end = num_decodes + active_prefills
            prefill_query_lens_cpu = qsl_cpu[num_decodes + 1 : prefill_end + 1] - qsl_cpu[num_decodes:prefill_end]
            prefill_context_lens = self.context_len_buffer[num_decodes:prefill_end]
            prefill_seq_lens_cpu = seq_lens[num_decodes:prefill_end].detach().cpu()
            prefill_context_lens.copy_(
                (prefill_seq_lens_cpu - prefill_query_lens_cpu).to(
                    device=self.context_len_buffer.device,
                    dtype=torch.int32,
                    non_blocking=True,
                ),
                non_blocking=True,
            )
            prefill_start_loc = None
            if _USE_ASCENDC_INDEX_SCORE_PREFILL:
                assert self.prefill_start_loc_buffer is not None
                prefill_start_loc = self.prefill_start_loc_buffer[:active_prefills]
                torch.div(
                    prefill_context_lens,
                    self.block_size,
                    rounding_mode="floor",
                    out=prefill_start_loc,
                )
            cu_seqlens_q = self.prefill_cu_seqlens_q_buffer[: active_prefills + 1]
            torch.sub(
                query_start_loc[num_decodes : prefill_end + 1],
                num_decode_tokens,
                out=cu_seqlens_q,
            )
            gathered_block_table = block_table[num_decodes:prefill_end]
            gather_page_ids = None
            if sharded:
                gather_page_ids, gathered_block_table = self._build_prefill_gather_metadata(
                    gathered_block_table, prefill_seq_lens_cpu
                )
            prefill_metadata = AscendMiniMaxM3IndexerPrefillMetadata(
                cu_seqlens_q=cu_seqlens_q,
                seq_lens=seq_lens[num_decodes:prefill_end],
                context_lens=prefill_context_lens,
                block_table=gathered_block_table,
                max_query_len=common_attn_metadata.max_query_len,
                max_seq_len=common_attn_metadata.max_seq_len,
                start_loc=prefill_start_loc,
                gather_page_ids=gather_page_ids,
            )

        decode_metadata: AscendMiniMaxM3IndexerDecodeMetadata | None = None
        active_decodes = 0
        if sharded:
            self.local_page_limit_buffer.zero_()
        if num_decodes > 0:
            query_lens_cpu = qsl_cpu[1 : num_decodes + 1] - qsl_cpu[:num_decodes]
            decode_query_len = int(query_lens_cpu[0].item())
            active_decodes = _active_decode_num_reqs(num_decodes, num_decode_tokens, decode_query_len)
            decode_context_lens = None
            decode_cu_seqlens_q = None
            decode_start_loc = None
            decode_table = block_table[:active_decodes]
            decode_seq_lens = seq_lens[:active_decodes]
            local_seq_lens = None
            local_page_limits = None
            if _USE_ASCENDC_INDEX_SCORE_DECODE or sharded:
                decode_context_lens = self.context_len_buffer[:active_decodes]
                decode_cu_seqlens_q = query_start_loc[: active_decodes + 1].to(torch.int32)
                decode_context_lens.copy_(decode_seq_lens - decode_query_len, non_blocking=True)
            if sharded and active_decodes > 0:
                assert decode_context_lens is not None
                # A forced recent page need not participate in scoring; without
                # forcing, retain its visible tokens for native local TopK.
                local_seq_lens = self.local_seq_lens_buffer[:active_decodes]
                if self.local_blocks:
                    torch.sub(decode_seq_lens, 1, out=local_seq_lens)
                    local_seq_lens.clamp_min_(0).div_(self.block_size, rounding_mode="floor").mul_(self.block_size)
                else:
                    local_seq_lens.copy_(decode_seq_lens)
                # The elementwise conversion consumes the global lengths before
                # overwriting them; only local lengths are live after this call.
                build_local_key_lengths(
                    local_seq_lens, local_seq_lens, self.index_page_shards, self.index_page_rank, self.block_size
                )
                tokens = active_decodes * decode_query_len
                local_page_limits = self.local_page_limit_buffer[:tokens]
                offset = self.index_query_offsets[:tokens] % decode_query_len
                visible = (
                    decode_context_lens.repeat_interleave(decode_query_len) + offset + self.block_size
                ).clamp_min(0)
                recent = (visible // self.block_size - self.local_blocks).clamp_min(0)
                torch.div(
                    recent + self.index_page_shards - 1 - self.index_page_rank,
                    self.index_page_shards,
                    rounding_mode="floor",
                    out=local_page_limits,
                )
            if _USE_ASCENDC_INDEX_SCORE_DECODE:
                assert self.decode_start_loc_buffer is not None
                decode_start_loc = self.decode_start_loc_buffer[:active_decodes]
                if not sharded:
                    torch.div(
                        decode_context_lens,
                        self.block_size,
                        rounding_mode="floor",
                        out=decode_start_loc,
                    )
            decode_metadata = AscendMiniMaxM3IndexerDecodeMetadata(
                seq_lens=decode_seq_lens,
                block_table=decode_table,
                max_seq_len=common_attn_metadata.max_seq_len,
                decode_query_len=decode_query_len,
                cu_seqlens_q=decode_cu_seqlens_q,
                context_lens=decode_context_lens,
                start_loc=decode_start_loc,
                local_seq_lens=local_seq_lens,
                local_page_limits=local_page_limits,
            )

        if sharded:
            remap_index_slots(group_slots, slot_mapping, self.index_page_shards, self.index_page_rank)
        return AscendMiniMaxM3IndexerMetadata(
            seq_lens=seq_lens,
            max_seq_len=common_attn_metadata.max_seq_len,
            slot_mapping=slot_mapping,
            num_actual_tokens=num_tokens,
            num_decodes=active_decodes,
            num_decode_tokens=num_decode_tokens,
            num_prefills=active_prefills,
            num_prefill_tokens=num_prefill_tokens,
            causal_mask=(
                self.attn_mask_builder.get_splitfuse_attn_mask() if self.attn_mask_builder is not None else None
            ),
            prefill=prefill_metadata,
            decode=decode_metadata,
        )


class AscendMiniMaxM3IndexerImpl(nn.Module):
    def __init__(
        self,
        *,
        num_kv_heads: int,
        scale: float,
        topk_blocks: int,
        sparse_block_size: int,
        num_index_heads: int,
        index_head_dim: int,
        prefix: str,
        init_blocks: int = 0,
        local_blocks: int = 0,
        cache_config: CacheConfig | None = None,
        kv_cache_dtype: str = "auto",
        kv_cache_torch_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.use_mxfp4 = kv_cache_dtype == "mxfp4"
        if self.use_mxfp4 and get_current_hardware_profile().device_adaptor_family != DeviceAdaptorFamily.FP8_OPTIMIZED:
            raise ValueError("MSAIndexScore A4C4 requires Ascend 950 hardware")
        if self.use_mxfp4:
            if index_head_dim not in (64, 128):
                raise ValueError("MSAIndexScore MXFP4 requires index head dimension 64 or 128")
            if not _CANN_INDEX_SCORE_AVAILABLE:
                raise ValueError("MSAIndexScore MXFP4 requires the CANN IndexScore metadata path")
            kv_cache_torch_dtype = torch.uint8
        self.num_kv_heads = num_kv_heads
        self.scale = scale
        self.topk_blocks = topk_blocks
        self.block_size = sparse_block_size
        self.init_blocks = init_blocks
        self.local_blocks = local_blocks
        self.num_index_heads = num_index_heads
        self.index_head_dim = index_head_dim
        if get_indexer_cp_size(get_current_vllm_config()) > 1 and not _can_use_index_score_topk_fusion(
            topk_blocks, use_v2=kv_cache_torch_dtype == torch.int8
        ):
            raise ValueError("Indexer CP requires CANN MsaIndexScore return_choice=2 support and aligned TopK")
        self.index_cache = AscendMiniMaxM3IndexerCache(
            head_dim=index_head_dim,
            prefix=f"{prefix}.index_cache",
            cache_config=cache_config,
            kv_cache_dtype=kv_cache_dtype,
            kv_cache_torch_dtype=kv_cache_torch_dtype,
            local_blocks=local_blocks,
        )

    def forward(
        self,
        index_query: torch.Tensor,
        packed_query: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None,
        torch.Tensor | None,
    ]:
        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        if not isinstance(attn_metadata, dict):
            return None, None, None
        index_md = attn_metadata[self.index_cache.prefix]
        assert isinstance(index_md, AscendMiniMaxM3IndexerMetadata)

        num_tokens = index_md.num_actual_tokens
        num_decode_tokens = index_md.num_decode_tokens
        # A fused MXFP4 producer already supplied the packed query and scale.
        # In that case there is no BF16 index-query matrix to reshape.
        iq = (
            None
            if packed_query is not None
            else index_query[:num_tokens].view(-1, self.num_index_heads, self.index_head_dim)
        )
        kv = self.index_cache.kv_cache
        if packed_query is not None or (isinstance(kv, (tuple, list)) and kv[0].dtype == torch.uint8):
            from .ops.msa_m3_mxfp4 import mxfp4_index_forward

            return mxfp4_index_forward(self, index_md, iq, packed_query, kv)

        assert iq is not None
        decode_topk: torch.Tensor | None = None
        prefill_topk: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None = None
        decode_select_num_idx: torch.Tensor | None = None
        if index_md.num_decodes > 0:
            d = index_md.decode
            assert d is not None
            decode_iq = iq[:num_decode_tokens]
            if d.local_seq_lens is not None:
                decode_topk, decode_select_num_idx = minimax_m3_index_decode_sharded(
                    decode_iq,
                    kv,
                    d.block_table,
                    d.local_seq_lens,
                    d.cu_seqlens_q,
                    d.seq_lens,
                    d.decode_query_len,
                    topk=self.topk_blocks,
                    init_blocks=self.init_blocks,
                    local_blocks=self.local_blocks,
                    local_page_limits=d.local_page_limits,
                    local_start_loc=cast(torch.Tensor, d.start_loc),
                )
            elif _USE_ASCENDC_INDEX_SCORE_DECODE:
                decode_topk, decode_select_num_idx = minimax_m3_index_decode_ascendc(
                    decode_iq,
                    kv,
                    d.block_table,
                    d.cu_seqlens_q,
                    d.seq_lens,
                    d.context_lens,
                    d.start_loc,
                    index_md.causal_mask,
                    topk=self.topk_blocks,
                    init_blocks=self.init_blocks,
                    local_blocks=self.local_blocks,
                    decode_query_len=d.decode_query_len,
                    sort_indices=True,
                )
            else:
                if _TRITON_DECODE_SUPPORTS_SORTED_INDICES:
                    decode_result = minimax_m3_index_decode(
                        decode_iq,
                        kv,
                        d.block_table,
                        d.seq_lens,
                        d.max_seq_len,
                        self.topk_blocks,
                        self.init_blocks,
                        self.local_blocks,
                        self.num_kv_heads,
                        d.decode_query_len,
                        sm_scale=self.scale,
                        sort_indices=True,
                    )
                else:
                    decode_result = minimax_m3_index_decode(
                        decode_iq,
                        kv,
                        d.block_table,
                        d.seq_lens,
                        d.max_seq_len,
                        self.topk_blocks,
                        self.init_blocks,
                        self.local_blocks,
                        self.num_kv_heads,
                        d.decode_query_len,
                        sm_scale=self.scale,
                    )
                # The A3 Triton decode returns the upstream single-tensor
                # contract, while the A5 Triton decode returns
                # (topk_idx, select_num_idx). The sparse decode op derives the
                # per-query selected counts from ``topk_idx`` when they are not
                # supplied (see _select_num_idx_from_topk).
                if isinstance(decode_result, tuple):
                    decode_topk, decode_select_num_idx = decode_result
                else:
                    decode_topk = decode_result
                    decode_select_num_idx = None
        if index_md.num_prefills > 0:
            p = index_md.prefill
            assert p is not None
            prefill_iq = iq[num_decode_tokens:]
            prefill_kv = kv
            if p.gather_page_ids is not None:
                group = get_tp_group()
                local_kv = kv[0] if isinstance(kv, (tuple, list)) else kv
                prefill_kv = group.all_gather(local_kv.index_select(0, p.gather_page_ids), dim=0)
                if local_kv.dtype == torch.int8:
                    prefill_kv = (prefill_kv, group.all_gather(kv[1].index_select(0, p.gather_page_ids), dim=0))
                first_head = group.rank_in_group * self.num_index_heads // group.world_size
                prefill_iq = prefill_iq[:, first_head : first_head + self.num_kv_heads].contiguous()
            if _USE_ASCENDC_INDEX_SCORE_PREFILL:
                prefill_topk = minimax_m3_index_prefill_ascendc(
                    prefill_iq,
                    prefill_kv,
                    p.block_table,
                    p.cu_seqlens_q,
                    p.seq_lens,
                    p.context_lens,
                    p.start_loc,
                    index_md.causal_mask,
                    max_query_len=p.max_query_len,
                    max_seq_len=p.max_seq_len,
                    topk=self.topk_blocks,
                    init_blocks=self.init_blocks,
                    local_blocks=self.local_blocks,
                )
            else:
                score = minimax_m3_index_score(
                    prefill_iq,
                    prefill_kv,
                    p.block_table,
                    p.cu_seqlens_q,
                    p.seq_lens,
                    p.context_lens,
                    p.max_query_len,
                    p.max_seq_len,
                    self.num_kv_heads,
                    self.scale,
                )
                prefill_topk = minimax_m3_index_topk(
                    score,
                    p.cu_seqlens_q,
                    p.context_lens,
                    p.max_query_len,
                    self.topk_blocks,
                    self.init_blocks,
                    self.local_blocks,
                )
        return decode_topk, prefill_topk, decode_select_num_idx


class AscendMiniMaxM3Indexer(nn.Module):
    def __init__(
        self,
        *,
        num_kv_heads: int,
        scale: float,
        topk_blocks: int,
        sparse_block_size: int,
        num_index_heads: int,
        index_head_dim: int,
        prefix: str,
        init_blocks: int = 0,
        local_blocks: int = 0,
        cache_config: CacheConfig | None = None,
        kv_cache_dtype: str = "auto",
        kv_cache_torch_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if get_current_vllm_config().attention_config.indexer_kv_dtype == "mxfp4":
            kv_cache_dtype = "mxfp4"
        self.impl = AscendMiniMaxM3IndexerImpl(
            num_kv_heads=num_kv_heads,
            scale=scale,
            topk_blocks=topk_blocks,
            sparse_block_size=sparse_block_size,
            num_index_heads=num_index_heads,
            index_head_dim=index_head_dim,
            prefix=prefix,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            cache_config=cache_config,
            kv_cache_dtype=kv_cache_dtype,
            kv_cache_torch_dtype=kv_cache_torch_dtype,
        )

    @property
    def index_cache(self) -> AscendMiniMaxM3IndexerCache:
        return self.impl.index_cache

    def forward(
        self,
        index_query: torch.Tensor,
        packed_query: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        if packed_query is None:
            return self.impl(index_query)
        return self.impl(index_query, packed_query)


class AscendMiniMaxM3SparseBackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16, torch.float16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "int8",
        "fp8",
        "fp8_e4m3",
        "fp8_e5m2",
    ]

    @staticmethod
    def get_name() -> str:
        return "ASCEND_MINIMAX_M3_SPARSE"

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        # Unified allocation is required for INT8 K scales and shared DSpark backing.
        return (KVCacheLayout.LBNHC, KVCacheLayout.LBHNC)

    @classmethod
    def get_runtime_shapes_and_dtypes(
        cls,
        spec: AttentionSpec,
        num_blocks: int,
        layout: KVCacheLayout = KVCacheLayout.LBNHC,
        kernel_block_size: int | None = None,
    ) -> tuple[KVCacheRuntimeShapes, tuple[torch.dtype, ...]]:
        """MSA keeps token-major pages for both pool layouts, including the 80-byte A8C4 container."""
        block_size = spec.block_size if kernel_block_size is None else kernel_block_size
        if block_size <= 0 or spec.block_size % block_size:
            raise ValueError("MiniMax attention kernel block size must divide the manager block size.")
        blocks = num_blocks * (spec.block_size // block_size)
        if isinstance(spec, AscendMiniMaxM3Int8CacheSpec):
            shapes, dtypes = spec.get_packed_cache_layout(block_size)
            return tuple((blocks, *shape) for shape in shapes), dtypes
        key_shape = cls.get_kv_cache_shape(blocks, block_size, spec.num_kv_heads, spec.head_size)[1:]
        return (key_shape, (*key_shape[:-1], spec.head_size_v)), (spec.dtype, spec.dtype)

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        # vLLM #60271 added the batch-invariance support check in
        # `init_attn_backend` in both supported vLLM revisions.
        return True

    @staticmethod
    def get_impl_cls() -> type[AscendMiniMaxM3SparseImpl]:
        return AscendMiniMaxM3SparseImpl

    @staticmethod
    def get_builder_cls() -> type[AscendMiniMaxM3SparseMetadataBuilder]:
        return AscendMiniMaxM3SparseMetadataBuilder

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [128]

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        if _is_minimax_m3_fp8_kv_cache(get_current_vllm_config_or_none()):
            # Match dense attention's mixed-KV alignment minimum on every PP
            # stage. Upstream alignment keeps the final FP8 block at 128.
            return [_MINIMAX_M3_FP8_KV_CACHE_BLOCK_SIZE, 128]
        return [128]

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        return (2, num_blocks, block_size, num_kv_heads, head_size)


@dataclass
class AscendMiniMaxM3SparsePrefillMetadata:
    cu_seqlens_q: torch.Tensor
    seq_lens: torch.Tensor
    context_lens: torch.Tensor
    block_table: torch.Tensor
    max_query_len: int
    max_seq_len: int
    max_kv_blocks: int
    num_union_groups: int = 0
    cu_seqlens_q_int64: torch.Tensor | None = None
    union_gbsa_metadata: dict[tuple[int, int], torch.Tensor] | None = None
    compact_union_gbsa_metadata: dict[tuple[int, int], torch.Tensor] | None = None
    compact_block_table: torch.Tensor | None = None
    compact_source_table: torch.Tensor | None = None
    compact_splits: list[tuple[slice, AscendMiniMaxM3SparsePrefillMetadata]] | None = None
    union_topk_counts: dict[int, torch.Tensor] | None = None
    union_topk_counts_cpu: dict[int, torch.Tensor] | None = None
    union_topk_count_inputs: tuple[torch.Tensor, torch.Tensor] | None = None
    pin_union_topk_counts: bool = False
    prefill_gbsa_metadata_cache: dict[tuple[typing.Any, ...], torch.Tensor] | None = None

    def get_union_topk_counts(self, topk: int, indices: torch.Tensor) -> torch.Tensor | None:
        """Prepare a batch's fallback counts only for indices-only CANN output."""
        counts = self.union_topk_counts.get(topk) if self.union_topk_counts is not None else None
        if counts is None or counts.shape != indices.shape[:-1]:
            return None
        assert self.union_topk_counts_cpu is not None and self.union_topk_count_inputs is not None
        if topk not in self.union_topk_counts_cpu:
            counts_cpu = prefill_topk_counts_cpu(*self.union_topk_count_inputs, topk)
            # Retain a distinct host allocation for each batch until its
            # asynchronous copy completes, including during graph warmup.
            if self.pin_union_topk_counts:
                counts_cpu = counts_cpu.pin_memory()
            self.union_topk_counts_cpu[topk] = counts_cpu
            # UNIFORM_BATCH leaves Union prefill attention eager. Full-graph prefill
            # would need to refresh this shared buffer before each batch's replay.
            counts.copy_(counts_cpu, non_blocking=True)
        return counts


@dataclass
class AscendMiniMaxM3SparseDecodeMetadata:
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    max_seq_len: int
    decode_query_len: int
    cu_seqlens_q: torch.Tensor | None = None
    gbsa_metadata_cache: dict[tuple[Any, ...], torch.Tensor] | None = None
    gbsa_metadata_first_layer: str | None = None
    gbsa_metadata_prepared: bool = False


@dataclass
class AscendMiniMaxM3SparseMetadata(AttentionMetadata):
    seq_lens: torch.Tensor
    max_seq_len: int
    slot_mapping: torch.Tensor
    num_actual_tokens: int
    num_decodes: int
    num_decode_tokens: int
    num_prefills: int
    num_prefill_tokens: int
    prefill: AscendMiniMaxM3SparsePrefillMetadata | None = None
    decode: AscendMiniMaxM3SparseDecodeMetadata | None = None


class AscendMiniMaxM3SparseMetadataBuilder(AttentionMetadataBuilder[AscendMiniMaxM3SparseMetadata]):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    reorder_batch_threshold: int = 1

    @classmethod
    def get_cudagraph_support(cls, vllm_config: VllmConfig, kv_cache_spec: KVCacheSpec) -> AttentionCGSupport:
        # The compact prefill workspace depends on the live KV lengths.
        if _needs_compact_prefill_for_spec_decode(vllm_config):
            return AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
        return cls._cudagraph_support

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.block_size = kv_cache_spec.block_size
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
        if _needs_compact_prefill_for_spec_decode(vllm_config):
            # GBSA mode 8 rejects longer queries. Route them through compact
            # prefill without changing the KV layout advertised to the peer.
            self.reorder_batch_threshold = min(self.reorder_batch_threshold, _A8C4_MAX_DECODE_QUERY_LEN)
        self.context_len_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            dtype=torch.int32,
            device=device,
        )
        self.prefill_cu_seqlens_q_buffer = torch.empty_like(self.context_len_buffer)
        self.prefill_cu_seqlens_q_int64_buffer = torch.empty_like(self.context_len_buffer, dtype=torch.int64)
        union_configs: set[tuple[int, int, bool]] = set()
        context = vllm_config.compilation_config.static_forward_context
        for name in layer_names:
            layer = context[name]
            cache_format = getattr(layer, "main_kv_cache_format", "native")
            if _can_use_union_attention(
                kv_cache_spec.dtype, layer.num_heads, layer.num_kv_heads, layer.head_dim, self.block_size
            ):
                union_configs.add((layer.num_heads, layer.topk_blocks, cache_format == "a8c4"))
        self.has_compact_union = any(compact for _, _, compact in union_configs)
        # Like decode metadata, keep stable addresses for graph capture.
        # Compact layers may split the batch differently from native FP8 layers.
        self.union_gbsa_metadata_buffers = {
            config: torch.empty(_GBSA_METADATA_SIZE, dtype=torch.int32, device=device) for config in union_configs
        }
        # The CANN fused TopK has a layer-independent number of causally visible
        # blocks per row. Reserve stable fallback buffers; fill them only when
        # the operator does not supply device counts.
        # Main and index KV caches share a layer dtype, so Union excludes the INT8
        # separate-TopK path. If the dtypes diverge, check the producer before skipping the sort.
        self.union_topk_count_buffers = {
            topk: torch.empty((1, self.context_len_buffer.numel()), dtype=torch.int32, device=device)
            for topk in {topk for _, topk, _ in union_configs}
            if _USE_ASCENDC_INDEX_SCORE_PREFILL and _can_use_index_score_topk_fusion(topk)
        }
        self.pin_union_topk_counts = device.type != "cpu" and is_pin_memory_available()
        # Retain buffers for the builder lifetime: captured graphs keep these
        # addresses. Different speculative query lengths must not overwrite one
        # another's prefix. Uniform padding follows the previous decode path.
        # Reordering already derives this bound from the speculative config,
        # including variable drafting widths. Prepare every uniform decode
        # length in that range before capture, rather than naming draft models.
        self.decode_gbsa_query_lengths = range(1, self.reorder_batch_threshold + 1)
        self.decode_cu_seqlens_q_buffers = {
            query_len: torch.arange(
                0,
                ((self.context_len_buffer.numel() + query_len - 1) // query_len + 1) * query_len,
                query_len,
                dtype=torch.int64,
                device=device,
            )
            for query_len in self.decode_gbsa_query_lengths
        }
        hardware_profile = get_current_hardware_profile()
        self.reuse_decode_gbsa_metadata = hardware_profile.supports(HardwareCapability.MINIMAX_M3_GBSA_METADATA_REUSE)
        self.decode_gbsa_kv_dtype = kv_cache_spec.dtype
        self.decode_gbsa_configs: set[tuple[int, int, int, int, torch.dtype]] = set()
        if (
            self.reuse_decode_gbsa_metadata
            and self.block_size == _MSA_INDEX_BLOCK_SIZE
            and (
                kv_cache_spec.dtype == torch.bfloat16
                or (
                    kv_cache_spec.dtype == torch.float8_e4m3fn
                    and hardware_profile.supports(HardwareCapability.FP8_ATTENTION)
                )
                or (
                    kv_cache_spec.dtype == torch.int8
                    and hardware_profile.supports(HardwareCapability.MINIMAX_M3_INT8_SPARSE_ATTENTION)
                )
            )
            and vllm_config.model_config.dtype == torch.bfloat16
        ):
            context = vllm_config.compilation_config.static_forward_context
            for name in layer_names:
                layer = context[name]
                kv_dtype = (
                    torch.uint8 if getattr(layer, "main_kv_cache_format", "native") == "a8c4" else kv_cache_spec.dtype
                )
                self.decode_gbsa_configs.add(
                    (layer.num_heads, layer.num_kv_heads, layer.head_dim, layer.topk_blocks, kv_dtype)
                )
        # CANN's fixed output layout is independent of batch size. Each layer
        # configuration/query length can share one persistent buffer across
        # graph sizes: build and forward use the same stream, so copy_ finishes
        # after the preceding forward and before this forward's consumers.
        self.decode_gbsa_metadata_buffers = {
            self._decode_gbsa_buffer_key(config, query_len): torch.empty(
                _GBSA_METADATA_SIZE, dtype=torch.int32, device=device
            )
            for config in self.decode_gbsa_configs
            for query_len in self.decode_gbsa_query_lengths
        }

    def _decode_gbsa_buffer_key(
        self, config: tuple[int, int, int, int, torch.dtype], query_len: int
    ) -> tuple[Any, ...]:
        key = (*config[:4], query_len)
        # Preserve native keys; distinguish FP8 schedules from A8C4 schedules.
        return key if config[4] == self.decode_gbsa_kv_dtype else (*key, config[4])

    def _get_decode_cu_seqlens_q(self, num_reqs: int, query_len: int) -> torch.Tensor:
        if (
            query_len not in self.decode_cu_seqlens_q_buffers
            or num_reqs < 0
            or num_reqs >= self.decode_cu_seqlens_q_buffers[query_len].numel()
        ):
            raise ValueError("Invalid uniform decode batch or query length")
        return self.decode_cu_seqlens_q_buffers[query_len][: num_reqs + 1]

    def _prepare_decode_gbsa_metadata(
        self,
        metadata: AscendMiniMaxM3SparseDecodeMetadata,
        common_attn_metadata: CommonAttentionMetadata,
        *,
        num_prefills: int = 0,
    ) -> None:
        if metadata.decode_query_len not in self.decode_gbsa_query_lengths or metadata.seq_lens.numel() == 0:
            return
        assert metadata.cu_seqlens_q is not None
        assert metadata.gbsa_metadata_cache is not None
        seq_lens = metadata.seq_lens
        cu_seqlens_q = metadata.cu_seqlens_q
        if num_prefills == 0 and (
            getattr(common_attn_metadata, "graph_pad_size", -1) > 0
            or common_attn_metadata.num_reqs > metadata.seq_lens.numel()
        ):
            # FULL graphs retain the schedule for their padded query shape.
            # MRV2 pads the request dimension without setting graph_pad_size.
            # Piecewise/eager keep the actual request count. Mixed batches
            # include prefill requests and must keep the decode-only schedule.
            num_reqs = common_attn_metadata.num_reqs
            seq_lens = common_attn_metadata.seq_lens[:num_reqs]
            cu_seqlens_q = self._get_decode_cu_seqlens_q(num_reqs, metadata.decode_query_len)
        num_tokens = seq_lens.numel() * metadata.decode_query_len
        for num_heads, num_kv_heads, head_size, topk, kv_dtype in self.decode_gbsa_configs:
            key = _decode_gbsa_metadata_key(
                num_tokens,
                num_heads,
                num_kv_heads,
                head_size,
                topk,
                metadata.decode_query_len,
                kv_dtype,
            )
            schedule = prepare_decode_gbsa_metadata(
                seq_lens,
                cu_seqlens_q,
                metadata.decode_query_len,
                num_heads,
                num_kv_heads,
                head_size,
                topk,
                metadata.block_table.shape[-1],
                kv_dtype,
            )
            buffer = self.decode_gbsa_metadata_buffers[
                self._decode_gbsa_buffer_key(
                    (num_heads, num_kv_heads, head_size, topk, kv_dtype), metadata.decode_query_len
                )
            ]
            buffer.copy_(schedule)
            metadata.gbsa_metadata_cache[key] = buffer
        metadata.gbsa_metadata_prepared = bool(self.decode_gbsa_configs)

    def _split_compact_prefill(
        self,
        prefill: AscendMiniMaxM3SparsePrefillMetadata,
        query_lens_cpu: torch.Tensor,
        kv_lens_cpu: torch.Tensor,
    ) -> list[tuple[slice, AscendMiniMaxM3SparsePrefillMetadata]]:
        """Keep the FP8 K/V workspace bounded even for many long prefixes."""
        per_batch = _MAX_COMPACT_UNION_PAGES // prefill.max_kv_blocks
        splits = []
        token_start = 0
        for start in range(0, len(query_lens_cpu), per_batch):
            stop = min(start + per_batch, len(query_lens_cpu))
            lens = query_lens_cpu[start:stop]
            token_end = token_start + int(lens.sum().item())
            max_seq = int(kv_lens_cpu[start:stop].max().item())
            width = (max_seq + self.block_size - 1) // self.block_size
            cu = prefill.cu_seqlens_q[start : stop + 1] - token_start
            cu64 = cu.to(torch.int64)
            seq = prefill.seq_lens[start:stop]
            groups = int(((lens + UNION_SIZE - 1) // UNION_SIZE).sum().item())
            max_q = int(lens.max().item())
            part = AscendMiniMaxM3SparsePrefillMetadata(
                cu_seqlens_q=cu,
                cu_seqlens_q_int64=cu64,
                seq_lens=seq,
                context_lens=prefill.context_lens[start:stop],
                block_table=prefill.block_table[start:stop],
                max_query_len=max_q,
                max_seq_len=max_seq,
                max_kv_blocks=width,
                num_union_groups=groups,
                compact_block_table=torch.arange((stop - start) * width, device=seq.device, dtype=torch.int32).view(
                    stop - start, width
                ),
                compact_union_gbsa_metadata={
                    (heads, topk): prepare_union_gbsa_metadata(
                        cu64, seq, groups, width, max_q, max_seq, heads, topk, torch.float8_e4m3fn
                    )
                    for heads, topk, compact in self.union_gbsa_metadata_buffers
                    if compact
                },
            )
            splits.append((slice(token_start, token_end), part))
            token_start = token_end
        return splits

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> AscendMiniMaxM3SparseMetadata:
        num_tokens = common_attn_metadata.num_actual_tokens
        query_start_loc = common_attn_metadata.query_start_loc
        seq_lens = common_attn_metadata.seq_lens
        block_table = common_attn_metadata.block_table_tensor
        qsl_cpu = common_attn_metadata.query_start_loc_cpu

        num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = split_decodes_and_prefills(
            common_attn_metadata,
            decode_threshold=self.reorder_batch_threshold,
            require_uniform=True,
        )

        prefill_metadata: AscendMiniMaxM3SparsePrefillMetadata | None = None
        active_prefills = 0
        if num_prefills > 0:
            active_prefills = _active_prefill_num_reqs(num_prefills, num_prefill_tokens, qsl_cpu, num_decodes)
            prefill_end = num_decodes + active_prefills
            prefill_kv_lens = seq_lens[num_decodes:prefill_end]
            prefill_kv_lens_cpu = prefill_kv_lens.detach().cpu()
            prefill_block_lens_cpu = torch.div(
                prefill_kv_lens_cpu + self.block_size - 1,
                self.block_size,
                rounding_mode="floor",
            )
            max_kv_blocks = int(prefill_block_lens_cpu.max().item()) if prefill_block_lens_cpu.numel() else 0
            prefill_query_lens_cpu = qsl_cpu[num_decodes + 1 : prefill_end + 1] - qsl_cpu[num_decodes:prefill_end]
            prefill_context_lens = self.context_len_buffer[num_decodes:prefill_end]
            prefill_context_lens.copy_(
                (prefill_kv_lens_cpu - prefill_query_lens_cpu).to(
                    device=self.context_len_buffer.device,
                    dtype=torch.int32,
                    non_blocking=True,
                ),
                non_blocking=True,
            )
            cu_seqlens_q = self.prefill_cu_seqlens_q_buffer[: active_prefills + 1]
            torch.sub(
                query_start_loc[num_decodes : prefill_end + 1],
                num_decode_tokens,
                out=cu_seqlens_q,
            )
            prefill_metadata = AscendMiniMaxM3SparsePrefillMetadata(
                cu_seqlens_q=cu_seqlens_q,
                seq_lens=prefill_kv_lens,
                context_lens=prefill_context_lens,
                block_table=block_table[num_decodes:prefill_end],
                max_query_len=common_attn_metadata.max_query_len,
                max_seq_len=common_attn_metadata.max_seq_len,
                max_kv_blocks=max_kv_blocks,
                num_union_groups=int(((prefill_query_lens_cpu + UNION_SIZE - 1) // UNION_SIZE).sum().item()),
            )
            if self.union_gbsa_metadata_buffers:
                cu_q_int64 = self.prefill_cu_seqlens_q_int64_buffer[: active_prefills + 1]
                cu_q_int64.copy_(cu_seqlens_q)
                prefill_metadata.cu_seqlens_q_int64 = cu_q_int64
                prefill_metadata.union_gbsa_metadata = {}
                prefill_metadata.union_topk_counts = {
                    topk: buffer[:, :num_prefill_tokens] for topk, buffer in self.union_topk_count_buffers.items()
                }
                prefill_metadata.union_topk_counts_cpu = {}
                # The runner may reuse its CPU lengths before the first sparse
                # layer requests fallback counts. Snapshot the batch inputs.
                prefill_metadata.union_topk_count_inputs = (prefill_query_lens_cpu, prefill_kv_lens_cpu.clone())
                prefill_metadata.pin_union_topk_counts = self.pin_union_topk_counts
                pages = active_prefills * max_kv_blocks
                if self.has_compact_union and 0 < pages <= _MAX_COMPACT_UNION_PAGES:
                    prefill_metadata.compact_union_gbsa_metadata = {}
                    # All compact layers reuse this logical-to-scratch mapping.
                    prefill_metadata.compact_block_table = torch.arange(
                        pages, device=block_table.device, dtype=torch.int32
                    ).view(active_prefills, max_kv_blocks)
                    if active_prefills > 1 and max_kv_blocks >= 256 and prefill_metadata.max_query_len > 64:
                        # A shared prefix has the same physical block ID at the
                        # same logical position. Only alias full pages. Short
                        # queries can skip pages per request and stay independent.
                        full = int(prefill_kv_lens_cpu.min().item()) // self.block_size
                        if full:
                            source = prefill_metadata.block_table[:, :max_kv_blocks].clone()
                            dest = prefill_metadata.compact_block_table
                            other = source[1:, :full]
                            shared = (other == source[:1, :full]) & (other >= 0)
                            dest[1:, :full] = torch.where(shared, dest[:1, :full], dest[1:, :full])
                            # -2 skips the redundant writes in the unpack kernel.
                            # Neither the original cache nor its table is mutated.
                            other.masked_fill_(shared, -2)
                            prefill_metadata.compact_source_table = source
                elif self.has_compact_union and 0 < max_kv_blocks <= _MAX_COMPACT_UNION_PAGES:
                    # Split only at request boundaries. Keep one IndexScore call for the
                    # entire batch and share the smaller GBSA schedules across layers.
                    prefill_metadata.compact_splits = self._split_compact_prefill(
                        prefill_metadata, prefill_query_lens_cpu, prefill_kv_lens_cpu
                    )
                for (num_heads, topk, compact), buffer in self.union_gbsa_metadata_buffers.items():
                    schedules = (
                        prefill_metadata.compact_union_gbsa_metadata
                        if compact
                        else prefill_metadata.union_gbsa_metadata
                    )
                    if schedules is None:
                        continue
                    schedules[num_heads, topk] = buffer
                    buffer.copy_(
                        prepare_union_gbsa_metadata(
                            cu_q_int64,
                            prefill_kv_lens,
                            prefill_metadata.num_union_groups,
                            max_kv_blocks,
                            prefill_metadata.max_query_len,
                            prefill_metadata.max_seq_len,
                            num_heads,
                            topk,
                            torch.float8_e4m3fn if compact else self.decode_gbsa_kv_dtype,
                        )
                    )

        decode_metadata: AscendMiniMaxM3SparseDecodeMetadata | None = None
        active_decodes = 0
        if num_decodes > 0:
            qsl_cpu = common_attn_metadata.query_start_loc_cpu
            query_lens_cpu = qsl_cpu[1 : num_decodes + 1] - qsl_cpu[:num_decodes]
            decode_query_len = int(query_lens_cpu[0].item())
            active_decodes = _active_decode_num_reqs(num_decodes, num_decode_tokens, decode_query_len)
            decode_metadata = AscendMiniMaxM3SparseDecodeMetadata(
                seq_lens=seq_lens[:active_decodes],
                block_table=block_table[:active_decodes],
                max_seq_len=common_attn_metadata.max_seq_len,
                decode_query_len=decode_query_len,
                cu_seqlens_q=(
                    self._get_decode_cu_seqlens_q(active_decodes, decode_query_len) if active_decodes > 0 else None
                ),
                # Each build publishes this forward's schedules. Unsupported
                # paths retain the existing first-layer metadata fallback.
                gbsa_metadata_cache={} if self.reuse_decode_gbsa_metadata else None,
            )
            if self.decode_gbsa_configs:
                self._prepare_decode_gbsa_metadata(decode_metadata, common_attn_metadata, num_prefills=num_prefills)

        return AscendMiniMaxM3SparseMetadata(
            seq_lens=seq_lens,
            max_seq_len=common_attn_metadata.max_seq_len,
            slot_mapping=common_attn_metadata.slot_mapping,
            num_actual_tokens=num_tokens,
            num_decodes=active_decodes,
            num_decode_tokens=num_decode_tokens,
            num_prefills=active_prefills,
            num_prefill_tokens=num_prefill_tokens,
            prefill=prefill_metadata,
            decode=decode_metadata,
        )


class AscendMiniMaxM3SparseImpl(AttentionImplBase[AscendMiniMaxM3SparseMetadata]):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        kv_cache_dtype: str = "auto",
        *,
        topk_blocks: int,
        sparse_block_size: int,
        main_kv_cache_format: MainKVCacheFormat = "native",
    ) -> None:
        if kv_cache_dtype.startswith("fp8") and not get_current_hardware_profile().supports(
            HardwareCapability.FP8_ATTENTION
        ):
            raise TypeError("MiniMax-M3 FP8 sparse attention is not supported on this device")
        if kv_cache_dtype == "int8" and not get_current_hardware_profile().supports(
            HardwareCapability.MINIMAX_M3_INT8_SPARSE_ATTENTION
        ):
            raise TypeError("MiniMax-M3 INT8 sparse attention requires CANN GBSA quantType=7 on Ascend A2/A3.")
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.topk_blocks = topk_blocks
        self.block_size = sparse_block_size
        self._dequant_scale: torch.Tensor | None = None
        self.main_kv_cache_format = main_kv_cache_format
        # Native FP8 layers use the same Union prefill as an uncompressed cache.
        self.use_union_attention = _can_use_union_attention(
            kv_cache_dtype, num_heads, self.num_kv_heads, head_size, sparse_block_size
        )

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        topk_idx: tuple[
            torch.Tensor | None,
            torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None,
            torch.Tensor | None,
        ],
        output: torch.Tensor | None,
    ) -> torch.Tensor:
        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict):
            assert output is not None
            return output
        main_md = attn_metadata[layer.layer_name]
        assert isinstance(main_md, AscendMiniMaxM3SparseMetadata)
        decode_topk, prefill_topk, decode_select_num_idx = topk_idx

        num_decode_tokens = main_md.num_decode_tokens
        num_tokens = main_md.num_actual_tokens
        cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor] = kv_cache
        fp4_scales = None
        if self.main_kv_cache_format == "a8c4":
            from vllm_ascend.ops.triton.msa.msa_m3_compact_a8c4_cache import cached_compact_a8c4_cache_views

            (k4, ks), (v4, vs) = cached_compact_a8c4_cache_views(layer, kv_cache)
            # Compact pages have no FP8 mirror. Both phases must
            # consume the same packed cache; fallback layers keep native FP8.
            cache = (k4, v4)
            fp4_scales = (ks, vs)
        hd = self.head_size
        q = query[:num_tokens].view(-1, self.num_heads, hd)

        int8_scales = {}
        if self.kv_cache_dtype == "int8":
            int8_scales = {
                "int8_k_scale": kv_cache[2].squeeze(-1),
                "int8_v_scale": layer.int8_v_scale,
                "int8_p_scale": layer.int8_p_scale,
            }

        if main_md.num_decodes > 0:
            d = main_md.decode
            assert d is not None and decode_topk is not None and output is not None
            # Warmup and graph capture may reuse a metadata object. Starting
            # its first sparse layer again must record a fresh metadata op,
            # rather than capturing a schedule left by an earlier warmup.
            if d.gbsa_metadata_cache is not None and not d.gbsa_metadata_prepared:
                if d.gbsa_metadata_first_layer is None:
                    d.gbsa_metadata_first_layer = layer.layer_name
                elif d.gbsa_metadata_first_layer == layer.layer_name:
                    d.gbsa_metadata_cache.clear()
            if self.kv_cache_dtype.startswith("fp8") and self._dequant_scale is None:
                self._dequant_scale = torch.ones(
                    (1, 1, 1, 1),
                    dtype=torch.float32,
                    device=query.device,
                )
            minimax_m3_sparse_attn_decode(
                q[:num_decode_tokens],
                cache,
                decode_topk,
                d.block_table,
                d.seq_lens,
                self.num_kv_heads,
                self.scale,
                output[:num_decode_tokens].view(-1, self.num_heads, hd),
                d.decode_query_len,
                block_size=self.block_size,
                select_num_idx=decode_select_num_idx,
                dequant_scale=fp4_scales if fp4_scales is not None else self._dequant_scale,
                cu_seqlens_q=d.cu_seqlens_q,
                gbsa_metadata_cache=d.gbsa_metadata_cache,
                indices_are_sorted=_USE_ASCENDC_INDEX_SCORE_DECODE or _TRITON_DECODE_SUPPORTS_SORTED_INDICES,
                **int8_scales,
            )

        if main_md.num_prefills > 0:
            p = main_md.prefill
            assert p is not None and prefill_topk is not None
            prefill_counts = None
            if isinstance(prefill_topk, tuple):
                prefill_topk, prefill_counts = prefill_topk
            prefill_q = q[num_decode_tokens:]
            prefill_out = None if output is None else output[num_decode_tokens:num_tokens].view_as(prefill_q)
            if self.use_union_attention and (
                fp4_scales is None or p.compact_block_table is not None or p.compact_splits is not None
            ):
                result = self._forward_union_prefill(
                    prefill_q, cache, fp4_scales, p, prefill_topk, prefill_counts, prefill_out
                )
            elif (
                (self.main_kv_cache_format == "fp8_fallback" or self.kv_cache_dtype == "int8")
                and _USE_ASCENDC_INDEX_SCORE_PREFILL
                and prefill_counts is not None
                and prefill_topk.shape == (1, num_tokens - num_decode_tokens, self.topk_blocks)
                and prefill_topk.dtype == torch.int32
                and prefill_topk.is_contiguous()
                and union_counts_match_indices(prefill_counts, prefill_topk)
            ):
                # Fused IndexScore returns sorted IDs and one causal count per query.
                # Only the IDs vary by layer. Share the schedule within this batch
                # and keep the original quantization scales for each C8 layer.
                if p.cu_seqlens_q_int64 is None:
                    p.cu_seqlens_q_int64 = p.cu_seqlens_q.to(torch.int64)
                if p.prefill_gbsa_metadata_cache is None:
                    p.prefill_gbsa_metadata_cache = {}
                result = _minimax_m3_sparse_attn_gbsa(
                    prefill_q,
                    cache,
                    prefill_topk,
                    p.block_table,
                    p.cu_seqlens_q_int64,
                    p.seq_lens,
                    self.num_kv_heads,
                    self.scale,
                    prefill_out,
                    self.block_size,
                    max_query_len=p.max_query_len,
                    ordered_counts=prefill_counts,
                    gbsa_metadata_cache=p.prefill_gbsa_metadata_cache,
                    **int8_scales,
                )
            else:
                result = minimax_m3_sparse_attn(
                    prefill_q,
                    cache,
                    prefill_topk,
                    p.block_table,
                    p.cu_seqlens_q,
                    p.seq_lens,
                    p.context_lens,
                    p.max_query_len,
                    self.num_kv_heads,
                    self.scale,
                    prefill_out,
                    block_size=self.block_size,
                    dequant_scale=fp4_scales,
                    **int8_scales,
                )
            if output is None:
                return result.view(num_tokens, self.num_heads * hd)
        assert output is not None
        return output

    def _forward_union_prefill(
        self,
        prefill_q: torch.Tensor,
        prefill_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        fp4_scales: tuple[torch.Tensor, torch.Tensor] | None,
        p: AscendMiniMaxM3SparsePrefillMetadata,
        prefill_topk: torch.Tensor,
        counts: torch.Tensor | None,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        """Write each split to its slice, or reuse the single GBSA result for a whole batch."""
        if counts is None:
            counts = p.get_union_topk_counts(self.topk_blocks, prefill_topk)
        elif not union_counts_match_indices(counts, prefill_topk):
            # Recount and sort the actual selections when CANN returns incompatible counts.
            counts = None
        splits = None
        if fp4_scales is not None:
            from .ops.msa_m3_npu import _to_fp8_e4m3
            from .ops.msa_m3_triton import unpack_compact_prefill

            # Use the same FP8 Union contract for native and unpacked pages.
            prefill_q = _to_fp8_e4m3(prefill_q)
            splits = p.compact_splits
        for tokens, part in splits or [(slice(None), p)]:
            part_indices = prefill_topk[:, tokens] if splits else prefill_topk
            if fp4_scales is None:
                cache = prefill_cache
                table = part.block_table
                schedules = part.union_gbsa_metadata
            else:
                cache = unpack_compact_prefill(
                    prefill_cache,
                    fp4_scales,
                    part.block_table if part.compact_source_table is None else part.compact_source_table,
                    part.seq_lens,
                    part.max_kv_blocks,
                    topk_idx=part_indices,
                    cu_seqlens_q=part.cu_seqlens_q,
                    max_query_len=part.max_query_len,
                )
                assert part.compact_block_table is not None
                table = part.compact_block_table
                schedules = part.compact_union_gbsa_metadata
            assert schedules is not None
            part_counts = counts[:, tokens] if splits and counts is not None else counts
            result = minimax_m3_sparse_attn_union(
                prefill_q[tokens],
                cache,
                part_indices,
                table,
                part.cu_seqlens_q_int64,
                part.seq_lens,
                part.num_union_groups,
                part.max_kv_blocks,
                part.max_query_len,
                part.max_seq_len,
                self.scale,
                None if out is None else out[tokens],
                schedules[(self.num_heads, self.topk_blocks)],
                select_num_idx=part_counts,
                indices_are_sorted=part_counts is not None,
            )
            del cache  # Release this chunk before allocating the next FP8 workspace.
        return result if out is None else out


class _M3IndexerCPLinearMethod(AscendUnquantizedLinearMethod):
    """Pack the aligned A3 Indexer CP input projection once at load time."""

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        super().process_weights_after_loading(layer)
        if is_weights_pre_processed() or getattr(layer, "skip_weight_nz_conversion", False):
            return
        weight = layer.weight.data
        if (
            not weight.is_meta
            and weight.dtype == torch.bfloat16
            and weight.ndim == 2
            and all(dim % 16 == 0 for dim in weight.shape)
            and get_ascend_config().weight_nz_mode == 1
        ):
            layer.weight.data = torch_npu.npu_format_cast(weight, ACL_FORMAT_FRACTAL_NZ)


class AscendMiniMaxM3QKVParallelLinearWithIndexer(QKVParallelLinear):
    """Fused [q | k | v | index_q | index_k] column-parallel GEMM for M3 sparse layers."""

    shard_ids = ("q", "k", "v", "index_q", "index_k")

    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int,
        total_num_index_heads: int,
        index_head_size: int,
        bias: bool = False,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        *,
        replicate_index_query: bool = False,
    ) -> None:
        assert total_num_index_heads == total_num_kv_heads, (
            "AscendMiniMaxM3QKVParallelLinearWithIndexer requires total_num_index_heads == total_num_kv_heads"
        )
        self.hidden_size = hidden_size
        self.head_size = head_size
        self.v_head_size = head_size
        self.total_num_heads = total_num_heads
        self.total_num_kv_heads = total_num_kv_heads
        self.total_num_index_heads = total_num_index_heads
        self.index_head_size = index_head_size

        tp_size = get_tensor_model_parallel_world_size()
        self.num_heads = divide(self.total_num_heads, tp_size)
        if tp_size >= self.total_num_kv_heads:
            self.num_kv_heads = 1
            self.num_kv_head_replicas = divide(tp_size, self.total_num_kv_heads)
        else:
            self.num_kv_heads = divide(self.total_num_kv_heads, tp_size)
            self.num_kv_head_replicas = 1
        self.num_index_heads = self.total_num_index_heads if replicate_index_query else self.num_kv_heads
        self.num_index_head_replicas = tp_size if replicate_index_query else self.num_kv_head_replicas
        # #63752: this class bypasses StackedColumnParallelLinear.__init__.
        self.loaded_shard_ids: dict[str, set[str | int]] = {}

        q = self.num_heads * self.head_size
        kv = self.num_kv_heads * self.head_size
        iq = self.num_index_heads * self.index_head_size
        ik = self.index_head_size
        self.output_sizes = [
            q * tp_size,
            kv * tp_size,
            kv * tp_size,
            iq * tp_size,
            ik * tp_size,
        ]

        self.custom_op, _, _ = get_parallel_op(False, prefix, self, "column")
        AscendColumnParallelLinear.__init__(
            self,
            input_size=self.hidden_size,
            output_size=sum(self.output_sizes),
            bias=bias,
            gather_output=False,
            quant_config=quant_config,
            prefix=prefix,
        )
        if (
            replicate_index_query
            and type(self.quant_method) is AscendUnquantizedLinearMethod
            and get_ascend_device_type() == AscendDeviceType.A3
        ):
            self.quant_method = _M3IndexerCPLinearMethod()

    def forward(self, input_):
        if self.custom_op is not None:
            return self.custom_op.apply(input_)
        return super().forward(input_)

    def _get_shard_offset_mapping(self, loaded_shard_id: str) -> int | None:
        h = self.head_size
        nq, nkv, nidx = self.num_heads, self.num_kv_heads, self.num_index_heads
        return {
            "q": 0,
            "k": nq * h,
            "v": (nq + nkv) * h,
            "index_q": (nq + 2 * nkv) * h,
            "index_k": (nq + 2 * nkv + nidx) * h,
        }.get(loaded_shard_id)

    def _get_shard_size_mapping(self, loaded_shard_id: str) -> int | None:
        h = self.head_size
        return {
            "q": self.num_heads * h,
            "k": self.num_kv_heads * h,
            "v": self.num_kv_heads * h,
            "index_q": self.num_index_heads * h,
            "index_k": self.index_head_size,
        }.get(loaded_shard_id)

    def weight_loader_v2(
        self,
        param: BasevLLMParameter,
        loaded_weight,
        loaded_shard_id: str | None = None,
    ) -> None:
        self.validate_shard_id(loaded_shard_id, param)
        assert loaded_shard_id in ("q", "k", "v", "index_q", "index_k")

        shard_offset = self._get_shard_offset_mapping(loaded_shard_id)
        shard_size = self._get_shard_size_mapping(loaded_shard_id)
        assert shard_offset is not None and shard_size is not None
        if isinstance(param, BlockQuantScaleParameter):
            weight_block_size = getattr(self, "weight_block_size", None)
            shard_size, shard_offset = adjust_block_scale_shard(weight_block_size, shard_size, shard_offset)

        num_heads = self.tp_size if loaded_shard_id == "index_k" else self.num_kv_head_replicas
        if loaded_shard_id == "index_q":
            num_heads = self.num_index_head_replicas
        param.load_qkv_weight(
            loaded_weight=loaded_weight,
            num_heads=num_heads,
            shard_id=loaded_shard_id,
            shard_offset=shard_offset,
            shard_size=shard_size,
            tp_rank=self.tp_rank,
        )

    def weight_loader(
        self,
        param: Parameter,
        loaded_weight,
        loaded_shard_id: str | None = None,
    ) -> None:
        self.validate_shard_id(loaded_shard_id, param)
        assert loaded_shard_id in ("q", "k", "v", "index_q", "index_k")
        output_dim = getattr(param, "output_dim", None)
        assert output_dim is not None

        shard_offset = self._get_shard_offset_mapping(loaded_shard_id)
        shard_size = self._get_shard_size_mapping(loaded_shard_id)
        assert shard_offset is not None and shard_size is not None
        if isinstance(param, BlockQuantScaleParameter):
            weight_block_size = getattr(self, "weight_block_size", None)
            shard_size, shard_offset = adjust_block_scale_shard(weight_block_size, shard_size, shard_offset)

        param_data = param.data.narrow(output_dim, shard_offset, shard_size)
        if loaded_shard_id == "q":
            shard_rank = self.tp_rank
        elif loaded_shard_id == "index_k":
            shard_rank = 0
        elif loaded_shard_id == "index_q":
            shard_rank = self.tp_rank // self.num_index_head_replicas
        else:
            shard_rank = self.tp_rank // self.num_kv_head_replicas
        loaded_weight = loaded_weight.narrow(output_dim, shard_rank * shard_size, shard_size)
        assert param_data.shape == loaded_weight.shape
        copy_weight_(param_data, loaded_weight)


class AscendMiniMaxM3IndexerLinear(AscendColumnParallelLinear):
    """Merged [index_q | index_k] projection for M3 sparse layers.

    With Indexer CP each rank loads all Index Q weights to score its own historical
    Index K pages. The Index K projection weights are replicated in both modes.
    """

    def __init__(
        self,
        hidden_size: int,
        total_num_index_heads: int,
        index_head_size: int,
        bias: bool = False,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        *,
        replicate_index_query: bool = False,
    ) -> None:
        self.hidden_size = hidden_size
        self.total_num_index_heads = total_num_index_heads
        self.index_head_size = index_head_size

        tp_size = get_tensor_model_parallel_world_size()
        if replicate_index_query:
            self.num_index_heads = self.total_num_index_heads
            self.num_index_head_replicas = tp_size
        elif tp_size >= self.total_num_index_heads:
            self.num_index_heads = 1
            self.num_index_head_replicas = divide(tp_size, self.total_num_index_heads)
        else:
            self.num_index_heads = divide(self.total_num_index_heads, tp_size)
            self.num_index_head_replicas = 1

        self.index_q_size = self.num_index_heads * self.index_head_size
        self.index_k_size = self.index_head_size
        self.output_sizes = [
            self.index_q_size * tp_size,
            self.index_k_size * tp_size,
        ]

        self.custom_op, _, _ = get_parallel_op(False, prefix, self, "column")
        AscendColumnParallelLinear.__init__(
            self,
            input_size=self.hidden_size,
            output_size=sum(self.output_sizes),
            bias=bias,
            gather_output=False,
            quant_config=quant_config,
            prefix=prefix,
        )

    def forward(self, input_):
        if self.custom_op is not None:
            return self.custom_op.apply(input_)
        return super().forward(input_)

    def validate_shard_id(self, loaded_shard_id: str | None) -> None:
        if loaded_shard_id is None:
            return
        if loaded_shard_id not in ("index_q", "index_k"):
            raise ValueError(
                f"Shard id for AscendMinimaxM3Indexer must be one of 'index_q', 'index_k'; got {loaded_shard_id}."
            )

    def _get_shard_offset_mapping(self, loaded_shard_id: str) -> int | None:
        return {
            "index_q": 0,
            "index_k": self.index_q_size,
        }.get(loaded_shard_id)

    def _get_shard_size_mapping(self, loaded_shard_id: str) -> int | None:
        return {
            "index_q": self.index_q_size,
            "index_k": self.index_k_size,
        }.get(loaded_shard_id)

    def weight_loader_v2(
        self,
        param: BasevLLMParameter,
        loaded_weight,
        loaded_shard_id: str | None = None,
    ) -> None:
        self.validate_shard_id(loaded_shard_id)
        assert loaded_shard_id in ("index_q", "index_k")

        shard_offset = self._get_shard_offset_mapping(loaded_shard_id)
        shard_size = self._get_shard_size_mapping(loaded_shard_id)
        assert shard_offset is not None and shard_size is not None
        if isinstance(param, BlockQuantScaleParameter):
            weight_block_size = getattr(self, "weight_block_size", None)
            shard_size, shard_offset = adjust_block_scale_shard(weight_block_size, shard_size, shard_offset)

        num_heads = self.tp_size if loaded_shard_id == "index_k" else self.num_index_head_replicas
        param.load_qkv_weight(
            loaded_weight=loaded_weight,
            num_heads=num_heads,
            shard_id=loaded_shard_id,
            shard_offset=shard_offset,
            shard_size=shard_size,
            tp_rank=self.tp_rank,
        )

    def weight_loader(
        self,
        param: Parameter,
        loaded_weight,
        loaded_shard_id: str | None = None,
    ) -> None:
        self.validate_shard_id(loaded_shard_id)
        assert loaded_shard_id in ("index_q", "index_k")
        output_dim = getattr(param, "output_dim", None)
        assert output_dim is not None

        shard_offset = self._get_shard_offset_mapping(loaded_shard_id)
        shard_size = self._get_shard_size_mapping(loaded_shard_id)
        assert shard_offset is not None and shard_size is not None
        if isinstance(param, BlockQuantScaleParameter):
            weight_block_size = getattr(self, "weight_block_size", None)
            shard_size, shard_offset = adjust_block_scale_shard(weight_block_size, shard_size, shard_offset)
        assert shard_size is not None

        param_data = param.data.narrow(output_dim, shard_offset, shard_size)
        if loaded_shard_id == "index_k":
            shard_rank = 0
        else:
            shard_rank = self.tp_rank // self.num_index_head_replicas
        loaded_weight = loaded_weight.narrow(output_dim, shard_rank * shard_size, shard_size)
        assert param_data.shape == loaded_weight.shape
        copy_weight_(param_data, loaded_weight)


def _quant_description_value(
    quant_config: QuantizationConfig | None,
    key: str,
) -> Any | None:
    quant_description = getattr(quant_config, "quant_description", None)
    if not isinstance(quant_description, dict):
        return None
    return quant_description.get(key)


def _sparse_proj_quant_type(
    quant_config: QuantizationConfig | None,
    prefix: str,
    proj_name: str,
) -> Any | None:
    candidates = [prefix]
    if not prefix.startswith("language_model."):
        candidates.append(f"language_model.{prefix}")
    if prefix.startswith("model."):
        candidates.append(f"language_model.{prefix}")

    for candidate in dict.fromkeys(candidates):
        value = _quant_description_value(
            quant_config,
            f"{candidate}.{proj_name}.weight",
        )
        if value is not None:
            return value
    return None


def _use_fused_qkv_indexer(
    quant_config: QuantizationConfig | None,
    prefix: str,
) -> bool:
    if quant_config is None:
        return True

    qkv_types = [
        _sparse_proj_quant_type(quant_config, prefix, proj_name) for proj_name in ("q_proj", "k_proj", "v_proj")
    ]
    index_q_type = _sparse_proj_quant_type(quant_config, prefix, "index_q_proj")
    index_k_type = _sparse_proj_quant_type(quant_config, prefix, "index_k_proj")

    if any(value is None for value in (*qkv_types, index_q_type, index_k_type)):
        return True
    if len(set(qkv_types)) != 1:
        raise ValueError(f"MiniMax M3 q/k/v quantization types differ for {prefix}: {qkv_types}")
    if index_q_type != index_k_type:
        raise ValueError(
            f"MiniMax M3 index_q/index_k quantization types differ for {prefix}: {index_q_type} vs {index_k_type}"
        )
    return qkv_types[0] == index_q_type


def _register_m3_sparse_packed_modules(
    quant_config: QuantizationConfig | None,
    fused_qkv_indexer: bool,
) -> None:
    if quant_config is None:
        return
    packed_modules_mapping = getattr(quant_config, "packed_modules_mapping", None)
    if not isinstance(packed_modules_mapping, dict):
        return
    packed_modules_mapping["qkv_proj"] = ["q_proj", "k_proj", "v_proj"]
    if not fused_qkv_indexer:
        packed_modules_mapping["indexer_proj"] = ["index_q_proj", "index_k_proj"]


def minimax_m3_sparse_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    index_query: torch.Tensor,
    index_key: torch.Tensor,
    attn_output: torch.Tensor,
    layer_name: str,
) -> None:
    forward_context: ForwardContext = get_forward_context()

    attn_metadata = forward_context.attn_metadata
    if not isinstance(attn_metadata, dict):
        attn_output.zero_()
        return

    layer = forward_context.no_compile_layers[layer_name]
    layer._run_sparse_attention(query, key, value, index_query, index_key, attn_output)


def minimax_m3_sparse_forward_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    index_query: torch.Tensor,
    index_key: torch.Tensor,
    attn_output: torch.Tensor,
    layer_name: str,
) -> None:
    return


def minimax_m3_fused_sparse_forward(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    attn_output: torch.Tensor,
    layer_name: str,
    index_qk: torch.Tensor | None = None,
) -> None:
    forward_context = get_forward_context()
    if not isinstance(forward_context.attn_metadata, dict):
        attn_output.zero_()
        return
    layer = forward_context.no_compile_layers[layer_name]
    layer._run_fused_sparse_attention(qkv, positions, attn_output, index_qk)


def minimax_m3_fused_sparse_forward_fake(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    attn_output: torch.Tensor,
    layer_name: str,
    index_qk: torch.Tensor | None = None,
) -> None:
    return


direct_register_custom_op(
    op_name="minimax_m3_fused_sparse_forward",
    op_func=minimax_m3_fused_sparse_forward,
    mutates_args=["attn_output"],
    fake_impl=minimax_m3_fused_sparse_forward_fake,
    dispatch_key="PrivateUse1",
)


direct_register_custom_op(
    op_name="minimax_m3_sparse_forward",
    op_func=minimax_m3_sparse_forward,
    mutates_args=["attn_output"],
    fake_impl=minimax_m3_sparse_forward_fake,
    dispatch_key="PrivateUse1",
)
