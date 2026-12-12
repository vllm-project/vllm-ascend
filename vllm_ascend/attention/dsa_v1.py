"""DeepSeek sparse attention backends and kernel runtime interfaces."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, TypeAlias

import torch
import torch.distributed as dist
import torch.nn as nn
import torch_npu
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.config.cache import CacheDType
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.triton_utils import HAS_TRITON
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImplBase,
    AttentionMetadataBuilder,
    max_decode_query_len,
)
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.dsa_attn_kv_plan import (
    DsaAttnKvPlan,
    get_dsa_attn_kv_plan,
    is_a5_bf16_kv_enabled,
    write_dsa_cache,
)
from vllm_ascend.attention.dsa_indexer_prefill_shard import (
    PREFILL_SHARD_GATHER_MAX_SKEW,
    IndexerPrefillRowShardPolicy,
    ensure_prefill_shard_exchange_workspace,
    get_indexer_prefill_row_shard_policy,
    prefill_shard_exchange_supported,
)
from vllm_ascend.attention.mixed_quant_sparse_flash_mla import (
    mixed_quant_sparse_flash_mla_metadata_fp8,
    mixed_quant_sparse_flash_mla_metadata_turboquant,
)
from vllm_ascend.attention.sparse_flash_mla import sparse_flash_mla_metadata
from vllm_ascend.attention.utils import (
    AscendCommonAttentionMetadata,
    KVCacheRuntimeShapes,
    get_or_register_attention_buffer,
    get_sparse_flash_mla_plan_buffer_size,
    is_pcp_enabled,
    maybe_save_kv_layer_to_connector,
    notify_kv_cache_written,
    split_decodes_and_prefills,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import (
    attention_transfer_window,
)
from vllm_ascend.distributed.parallel_state import get_otp_group
from vllm_ascend.models.deepseek_v4.cache_reuse import get_swa_save_layer_name
from vllm_ascend.models.deepseek_v4.compressor import AscendCompressorMetadata
from vllm_ascend.models.deepseek_v4.indexer import AscendIndexerMetadata, IndexerOverlapPlan
from vllm_ascend.ops.cv_linear import CVLinearWrapper
from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod
from vllm_ascend.ops.rope_dsv4 import get_cos_and_sin_dsa, get_full_cos_and_sin_dsa
from vllm_ascend.quantization.methods import AscendW8A8DynamicLinearMethod
from vllm_ascend.quantization.methods.kv_cache.turboquant import is_turboquant
from vllm_ascend.quantization.methods.kv_cache.turboquant.latent import TurboQuantLatent
from vllm_ascend.utils import (
    get_potential_max_tokens,
    npu_stream_switch,
    oproj_tp_enable,
)
from vllm_ascend.worker.device_metadata import (
    DeviceMetadataStage,
    DeviceMetadataTask,
    wait_for_device_metadata,
)

if TYPE_CHECKING:
    from vllm_ascend.ops.triton.dspark_swa_indices import (
        build_dspark_swa_slot_indices_triton,
        dspark_swa_indices_supported,
    )
    from vllm_ascend.ops.triton.rms_norm import triton_q_rms

if HAS_TRITON:
    from vllm_ascend.ops.triton.dspark_swa_indices import (  # noqa: F811
        build_dspark_swa_slot_indices_triton,
        dspark_swa_indices_supported,
    )
    from vllm_ascend.ops.triton.rms_norm import triton_q_rms  # noqa: F811
    from vllm_ascend.ops.triton.spec_decode.dspark_swa_indices import (
        build_dspark_swa_indices_triton,
    )
else:
    build_dspark_swa_slot_indices_triton = None  # type: ignore
    triton_q_rms = None  # type: ignore
    build_dspark_swa_indices_triton = None  # type: ignore
    dspark_swa_indices_supported = None  # type: ignore


SAS_METADATA_BUFFER_SIZE = 1024
QLI_METADATA_BUFFER_SIZE = 1024


@dataclass(frozen=True)
class AscendDSAPrefillRowShard:
    """One TP rank's contiguous slice of the indexer prefill rows.

    Decode rows stay replicated and precede the sharded prefill rows in the
    packed QLI input. ``start``/``stop`` address the original mixed-batch row
    layout while ``sizes`` holds prefill rows only. The QLI metadata below
    covers only the slice's active requests, rebased to the rank-local frame:
    a request's ``qli_seqused_k`` is its history visible at the slice's last
    row (start_pos + local stop), validated bitwise against a full-batch call
    on 910B. Cache writes stay replicated and never consult this shard.
    """

    num_decode_tokens: int
    start: int
    stop: int
    sizes: tuple[int, ...]
    block_table: torch.Tensor
    qli_cu_seqlens_q: torch.Tensor
    qli_seqused_k: torch.Tensor
    qli_cmp_residual_k: torch.Tensor
    qli_metadata: torch.Tensor
    max_seqlen_q: int
    max_seqlen_kv: int


def balanced_prefill_row_shard(
    seq_lens_cpu: torch.Tensor,
    query_lens_cpu: torch.Tensor,
    compress_ratio: int,
    tp_size: int,
    min_rows_per_rank: int,
    min_cost: int,
) -> tuple[int, ...] | None:
    """Contiguous per-rank prefill row counts balanced by scoring work.

    Row cost is the number of compressed keys the row scores,
    ``(first visible key + row offset) // compress_ratio``, so the split
    equalizes scored-key work instead of raw rows; contiguous slices keep the
    request order intact. Declines (``None``) below ``min_rows_per_rank``,
    below the cumulative-cost floor ``min_cost``, or when the padded gather
    implied by the split (``tp x largest slice``) exceeds the skew cap;
    declined batches score the whole batch on the original replicated path.
    """
    query_lens = query_lens_cpu.to(dtype=torch.int64)
    seq_lens = seq_lens_cpu[: query_lens.shape[0]].to(dtype=torch.int64)
    num_rows = int(query_lens.sum().item())
    if tp_size < 2 or num_rows < min_rows_per_rank * tp_size:
        return None

    first_key = torch.repeat_interleave(seq_lens - query_lens + 1, query_lens)
    row_in_request = torch.arange(num_rows, dtype=torch.int64, device="cpu") - torch.repeat_interleave(
        torch.cumsum(query_lens, dim=0) - query_lens,
        query_lens,
    )
    cumulative_cost = torch.cumsum((first_key + row_in_request) // compress_ratio, dim=0)
    total_cost = int(cumulative_cost[-1].item()) if cumulative_cost.numel() else 0
    if total_cost < min_cost:
        return None

    targets = torch.arange(1, tp_size, dtype=torch.int64, device="cpu") * total_cost // tp_size
    boundaries = [0, *torch.searchsorted(cumulative_cost, targets).tolist(), num_rows]
    # Keep >= 1 row per rank; this also handles repeated costs from compression.
    for index in range(1, tp_size):
        boundaries[index] = max(boundaries[index], boundaries[index - 1] + 1)
    for index in range(tp_size - 1, 0, -1):
        boundaries[index] = min(boundaries[index], boundaries[index + 1] - 1)
    sizes = tuple(boundaries[index + 1] - boundaries[index] for index in range(tp_size))
    if max(sizes) * tp_size > PREFILL_SHARD_GATHER_MAX_SKEW * num_rows:
        return None
    return sizes


class OProjBufferPool:
    """Model-owned, address-stable OTP scratch storage shared by sequential layers."""

    def __init__(self) -> None:
        self.exchange: dict[tuple[tuple[int, ...], torch.dtype, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}
        self.reduce_scatter: dict[tuple[tuple[int, ...], torch.dtype, torch.device], torch.Tensor] = {}

    def get_exchange(
        self, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (shape, dtype, device)
        if key not in self.exchange:
            send = torch.zeros(shape, dtype=dtype, device=device)
            self.exchange[key] = (send, torch.empty_like(send))
        return self.exchange[key]

    def get_reduce_scatter(self, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        key = (shape, dtype, device)
        if key not in self.reduce_scatter:
            self.reduce_scatter[key] = torch.empty(shape, dtype=dtype, device=device)
        return self.reduce_scatter[key]


CompressorMetadataOutput: TypeAlias = tuple[torch.Tensor, torch.Tensor, torch.Tensor]

_DSV4_DSA_OVERLAP_STREAM = None
CompressorForwardOutput = tuple[torch.Tensor, torch.Tensor]
CompressorOverlapOutput = tuple[CompressorForwardOutput, torch.npu.Event]

_COMPRESSOR_METADATA_CACHE_KEY = "dsv4_compressor_metadata_cache"
# Single-group o_proj dispatches batches up to this many tokens to the plain
# 2D matmul; past it npu_transpose_batchmatmul wins again (compute-bound).
_WO_A_SMALL_M_LIMIT = 128


def get_or_compute_compressor_metadata(
    metadata: Any,
    compress_ratio: int,
    vllm_config: VllmConfig,
) -> CompressorMetadataOutput:
    """Compute the DSV4 compressor metadata once per cache group in the current substep.

    DSV4 runs one :class:`AscendCompressor` forward per attention layer, but every
    layer in a cache group consumes the same compressor metadata. The outputs are
    therefore memoized on the current forward context so the device-side
    ``compressor_metadata`` operator runs only once per group.
    """
    cache_group_key = getattr(metadata, "cache_group_key", "")
    if not cache_group_key:
        raise ValueError(
            "DSV4 compressor metadata requires a cache group key; the AscendDSAReqMetadata builder did not set one"
        )
    forward_context = get_forward_context()
    cache: dict[str, CompressorMetadataOutput] = forward_context.additional_kwargs.setdefault(
        _COMPRESSOR_METADATA_CACHE_KEY,
        {},
    )
    cached_metadata = cache.get(cache_group_key)
    if cached_metadata is not None:
        return cached_metadata

    assert metadata.full_compress_cos is not None
    assert metadata.full_compress_sin is not None
    assert metadata.num_compressed_tokens is not None
    assert metadata.start_pos is not None
    assert metadata.num_actual_reqs is not None
    full_compress_cos = metadata.full_compress_cos.view(
        metadata.full_compress_cos.shape[0],
        metadata.full_compress_cos.shape[-1],
    )
    full_compress_sin = metadata.full_compress_sin.view(
        metadata.full_compress_sin.shape[0],
        metadata.full_compress_sin.shape[-1],
    )
    computed_metadata = torch.ops._C_ascend.compressor_metadata(
        full_compress_cos,
        full_compress_sin,
        metadata.query_start_loc,
        metadata.start_pos,
        metadata.block_table,
        metadata.storage_block_size,
        get_dsa_attn_kv_plan(vllm_config).get_dsa_compressor_slot_mapping_format(),
        compress_ratio,
        metadata.num_compressed_tokens,
        metadata.num_actual_reqs,
    )
    cache[cache_group_key] = computed_metadata
    return computed_metadata


def build_compressor_metadata_out(
    metadata: Any,
    compress_ratio: int,
    outputs: CompressorMetadataOutput,
    vllm_config: VllmConfig,
) -> None:
    assert metadata.full_compress_cos is not None
    assert metadata.full_compress_sin is not None
    assert metadata.start_pos is not None
    assert metadata.num_actual_reqs is not None
    full_compress_cos = metadata.full_compress_cos.view(
        metadata.full_compress_cos.shape[0],
        metadata.full_compress_cos.shape[-1],
    )
    full_compress_sin = metadata.full_compress_sin.view(
        metadata.full_compress_sin.shape[0],
        metadata.full_compress_sin.shape[-1],
    )
    torch.ops._C_ascend.compressor_metadata_out(
        full_compress_cos,
        full_compress_sin,
        metadata.query_start_loc,
        metadata.start_pos,
        metadata.block_table,
        metadata.storage_block_size,
        get_dsa_attn_kv_plan(vllm_config).get_dsa_compressor_slot_mapping_format(),
        compress_ratio,
        metadata.num_actual_reqs,
        *outputs,
    )


def dsv4_dsa_overlap_stream() -> torch.npu.Stream:
    global _DSV4_DSA_OVERLAP_STREAM
    if _DSV4_DSA_OVERLAP_STREAM is None:
        _DSV4_DSA_OVERLAP_STREAM = torch_npu.npu.Stream()
    return _DSV4_DSA_OVERLAP_STREAM


def _is_w8a8_dynamic(linear) -> bool:
    """True iff ``linear`` is wired up with ``AscendW8A8DynamicLinearMethod``."""
    quant_method = getattr(linear, "quant_method", None)
    if quant_method is None or isinstance(quant_method, AscendUnquantizedLinearMethod):
        return False
    inner_method = getattr(quant_method, "quant_method", None)
    return isinstance(inner_method, AscendW8A8DynamicLinearMethod)


def _has_weight_scale(linear) -> bool:
    return getattr(linear, "weight_scale", None) is not None


def _dsa_layout_kv(vllm_config: VllmConfig) -> str:
    return get_dsa_attn_kv_plan(vllm_config).layout_kv


def _dsa_swa_only_cmp_ratio(compress_ratio: int, vllm_config: VllmConfig) -> int:
    """Return SparseFlashMLA cmp_ratio.

    ops-transformer SparseFlashMLA only accepts 1/4/128 (default 1 when only
    ori_kv is used). 0 is not a legal compression ratio.
    """
    if is_a5_bf16_kv_enabled(vllm_config) and compress_ratio <= 1:
        return 1
    return max(compress_ratio, 1)


class AscendDSABackend(AttentionBackend):
    accept_output_buffer: bool = True
    # What the two Ascend parts can store between them; which one applies is decided
    # per device in ``supports_kv_cache_dtype``. Everything else -- fp8_e4m3,
    # fp8_e5m2, mxfp8, nvfp4 -- has no Ascend build.
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8",
        "int8",
        "turboquant_4bit_nc",
    ]

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        """Accept the KV cache dtypes this part has an implementation for.

        A5 builds the compressed cache as fp8 and selects the plan from the literal
        ``cache_config.cache_dtype``: ``bfloat16`` takes the SparseFlashMla path and
        skips the compress epilog (``dsa_attn_kv_plan.is_a5_bf16_kv_enabled``), fp8
        takes the epilog. ``auto`` means the model dtype, bfloat16, and is resolved to
        that literal before this is asked, so it accepts the same layout.

        A3 runs no compressed cache, stores the MLA cache as int8, and still runs
        turboquant.

        Only the dtype and the device decide this; the per-device split is why the
        base class's flat list is not enough.
        """
        if kv_cache_dtype is None:
            return True
        if get_current_hardware_profile().supports(HardwareCapability.DSV4_COMPRESSED_CACHE):
            return kv_cache_dtype in ("auto", "bfloat16", "fp8")
        return kv_cache_dtype in ("auto", "bfloat16", "int8", "turboquant_4bit_nc")

    @staticmethod
    def get_name() -> str:
        return "ASCEND_DSA"

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        # vLLM #60271 added the batch-invariance support check in
        # `init_attn_backend` in both supported vLLM revisions.
        return True

    @staticmethod
    def get_builder_cls():
        use_pcp = is_pcp_enabled()
        if use_pcp:
            from vllm_ascend.attention.context_parallel.dsa_cp import AscendDSAPCPMetadataBuilder

            return AscendDSAPCPMetadataBuilder
        return AscendDSAMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "",
    ) -> tuple[int, ...]:
        return num_blocks, block_size, num_kv_heads, head_size

    @classmethod
    def get_runtime_shapes(
        cls,
        spec: AttentionSpec,
        num_blocks: int,
        layout: Any,
        kernel_block_size: int | None = None,
    ) -> KVCacheRuntimeShapes:
        """Return page components as byte shapes [B,H,N,C] (RFC vLLM#65650).

        V4 stores NHD components regardless of the generic layout selection.
        Its compressed-token count comes from the spec, not the manager's
        raw-token kernel block size. The combined indexer view is an alias,
        rather than a third sequential component.
        """
        prefix = (num_blocks, spec.num_kv_heads, spec.num_states)
        shapes = [(*prefix, spec.head_size * get_dtype_size(spec.dtype))]
        if getattr(spec, "scale_dim", 0):
            shapes.append((*prefix, spec.scale_dim * get_dtype_size(spec.scale_dtype)))
        return tuple(shapes)

    @staticmethod
    def get_scale_shape(num_blocks: int, block_size: int, scale_size: int) -> tuple[int, ...]:
        return num_blocks, block_size, scale_size

    @staticmethod
    def get_impl_cls() -> type[AttentionImplBase[Any]]:
        use_pcp = is_pcp_enabled()
        if use_pcp:
            from vllm_ascend.attention.context_parallel.dsa_cp import AscendDSAPCPImpl

            return AscendDSAPCPImpl
        return AscendDSAImpl

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int]:
        return [2, 4, 8, 16, 32, 64, 128]


class AscendDSAC4Backend(AscendDSABackend):
    @staticmethod
    def get_builder_cls():
        return _get_dsa_role_builder("Attention")

    @staticmethod
    def get_name() -> str:
        return "ASCEND_DSA_C4"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int]:
        # Align with upstream's logical block-size contract: Ascend's physical
        # 32/64/128-token C4 pages represent 128/256/512 raw scheduler tokens.
        return [128, 256, 512]


class AscendDSAC128Backend(AscendDSABackend):
    @staticmethod
    def get_builder_cls():
        return _get_dsa_role_builder("Attention")

    @staticmethod
    def get_name() -> str:
        return "ASCEND_DSA_C128"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int]:
        # Align with upstream's logical block-size contract: Ascend's physical
        # 32/64/128-token C128 pages represent 4096/8192/16384 raw scheduler tokens.
        return [4096, 8192, 16384]


class AscendDSASWABackend(AscendDSABackend):
    @staticmethod
    def get_builder_cls():
        return _get_dsa_role_builder("SWA")

    @staticmethod
    def get_name() -> str:
        return "ASCEND_DSA_SWA"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int]:
        return [32, 64, 128]


class AscendDSAC4StateBackend(AscendDSABackend):
    @staticmethod
    def get_builder_cls():
        return _get_dsa_role_builder("State")

    @staticmethod
    def get_name() -> str:
        return "ASCEND_DSA_C4_STATE"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int]:
        return [2, 4, 8]


class AscendDSAC128StateBackend(AscendDSABackend):
    @staticmethod
    def get_builder_cls():
        return _get_dsa_role_builder("State")

    @staticmethod
    def get_name() -> str:
        return "ASCEND_DSA_C128_STATE"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int]:
        if get_current_hardware_profile().supports(HardwareCapability.DSA_C128_STATE_SMALL_BLOCK_SIZES):
            return [4, 8, 16]
        return [8, 16, 32]


class AscendDSAIndexerBackend(AscendDSAC4Backend):
    """Separate indexer consumers from compressed attention cache groups."""

    @staticmethod
    def get_name() -> str:
        return "ASCEND_DSA_INDEXER"

    @staticmethod
    def get_builder_cls():
        return _get_dsa_role_builder("Indexer")


def _get_dsa_role_builder(role: str):
    # Backend discovery can run before model modules finish importing.
    builder_cls = AscendDSABackend.get_builder_cls()
    if builder_cls is AscendDSAMetadataBuilder:
        return {
            "State": AscendDSAStateMetadataBuilder,
            "SWA": AscendDSASWAMetadataBuilder,
            "Attention": AscendDSAAttentionMetadataBuilder,
            "Indexer": AscendDSAIndexerMetadataBuilder,
        }[role]
    from vllm_ascend.attention.context_parallel import dsa_cp

    if builder_cls is dsa_cp.AscendDSAPCPMetadataBuilder:
        return {
            "State": dsa_cp.AscendDSAPCPStateMetadataBuilder,
            "SWA": dsa_cp.AscendDSAPCPSWAMetadataBuilder,
            "Attention": dsa_cp.AscendDSAPCPAttentionMetadataBuilder,
            "Indexer": dsa_cp.AscendDSAPCPIndexerMetadataBuilder,
        }[role]
    return builder_cls


@dataclass
class AscendDSAReqMetadata:
    """Unified metadata for all requests in one attention invocation."""

    block_table: torch.Tensor
    seq_lens: torch.Tensor
    slot_mapping: torch.Tensor | None
    storage_block_size: int
    query_start_loc: torch.Tensor

    num_compressed_tokens: int | None = None
    sin: torch.Tensor = None
    cos: torch.Tensor = None
    full_compress_sin: torch.Tensor = None
    full_compress_cos: torch.Tensor = None
    start_pos: torch.Tensor | None = None
    num_actual_reqs: int | None = None
    # Every layer of a cache group receives the same builder output, so this
    # key lets the compressor metadata be computed once per group per substep.
    cache_group_key: str = ""
    sas_metadata: torch.Tensor = None
    qli_metadata: torch.Tensor = None
    qli_cu_seqlens_q: torch.Tensor = None
    qli_seqused_k: torch.Tensor = None
    qli_cmp_residual_k: torch.Tensor = None
    # Per-rank contiguous slice of the prefill indexer rows, or None for the
    # fully replicated scoring path.
    prefill_row_shard: "AscendDSAPrefillRowShard | None" = None
    compressor_metadata: CompressorMetadataOutput | None = None
    compressor_metadata_group_id: int | None = None
    attn_mask: torch.Tensor | None = None
    cu_cmp_seqlen_list: torch.Tensor = None
    ori_win_left: int | None = None
    ori_win_right: int | None = None
    dspark_swa_indices: torch.Tensor | None = None
    vision_swa_indices: torch.Tensor | None = None


@dataclass
class AscendDSAMetadata:
    """Metadata for MLACommon.
    NOTE: Please read the comment at the top of the file before trying to
    understand this class
    """

    num_actual_tokens: int  # Number of tokens excluding padding.
    num_decodes: int
    num_decode_tokens: int
    num_prefills: int

    # The dimension of the attention heads
    head_dim: int | None = None
    # chunked prefill by default if no attn_states passed
    attn_state: AscendAttentionState = AscendAttentionState.ChunkedPrefill

    req_metadata: AscendDSAReqMetadata | None = None
    reshape_cache_event: torch.npu.Event = None

    # metadata for dsv4 indexer

    hadamard: torch.Tensor | None = None


DSAMetadataDict: TypeAlias = dict[str, AscendDSAMetadata]


@dataclass(frozen=True)
class AscendDSALayerMetadata:
    attention: AscendDSAMetadata | None
    swa: AscendDSAMetadata
    compressor: AscendCompressorMetadata | None = None
    indexer: AscendIndexerMetadata | None = None


def _require_req_metadata(metadata: AscendDSAMetadata) -> AscendDSAReqMetadata:
    assert metadata.req_metadata is not None
    return metadata.req_metadata


def get_dspark_num_query_per_req(speculative_config: Any) -> int:
    if getattr(speculative_config, "method", None) != "dspark":
        return speculative_config.num_speculative_tokens
    layout = getattr(speculative_config, "speculator_config", None)
    num_queries = getattr(layout, "num_query_tokens", None)
    if num_queries is not None:
        return num_queries
    # Older vLLM DSpark producers read this flag directly from the draft.
    draft = getattr(speculative_config, "draft_model_config", None)
    hf_config = getattr(draft, "hf_config", None)
    return speculative_config.num_speculative_tokens + (0 if getattr(hf_config, "sample_from_anchor", True) else 1)


def get_dspark_sparse_sas_window(vllm_config: Any) -> tuple[int, int]:
    hf_config = vllm_config.model_config.hf_config
    window_size = int(hf_config.sliding_window)
    block_size = get_dspark_num_query_per_req(vllm_config.speculative_config)
    return window_size + block_size - 1, 0


def _aligned_dspark_index_width(window_size: int, block_size: int, alignment: int = 128) -> int:
    min_width = int(window_size) + int(block_size)
    return ((min_width + alignment - 1) // alignment) * alignment


def build_dspark_swa_indices(
    block_table: torch.Tensor,
    num_speculative_tokens: int,
    window_size: int,
    block_size: int,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    num_decode_tokens: int | None = None,
    index_width: int | None = None,
    indices_output: torch.Tensor | None = None,
    buffer: torch.Tensor | None = None,
    *,
    use_logical_indices: bool = False,
    num_query_per_req: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build DSpark non-causal visible slot ids for a paged SWA cache.

    Each token in a draft block sees the trailing context window plus the
    whole current draft block. Invalid/padded rows get lens=0 and -1 slots.
    ``use_logical_indices`` returns positions within each sequence for
    SparseFlashMLA, which applies its own block-table lookup. The default
    preserves physical slots for existing DSA callers.

    When ``buffer`` is given, the per-token slots are copied into its leading
    rows and the returned tensor is a slice view of ``buffer``. This keeps the
    address stable across async ACL-graph replays, where the DSA operator
    captures ``ori_sparse_indices``'s data pointer at capture time.
    """
    if query_start_loc is None or seq_lens is None:
        raise ValueError("DSpark SWA query_start_loc and seq_lens must both be provided")
    query_width = num_speculative_tokens + 1 if num_query_per_req is None else num_query_per_req
    if index_width is None:
        index_width = _aligned_dspark_index_width(window_size, query_width)
    if index_width < window_size + query_width:
        if num_query_per_req is not None or index_width < window_size + num_speculative_tokens:
            raise ValueError(f"DSpark SWA index_width={index_width} must cover {window_size + query_width} positions")
        # A legacy caller supplied an anchor-sized buffer without specifying its layout.
        visible = torch.minimum(seq_lens, query_start_loc.diff() + window_size)
        torch._assert_async((visible <= index_width).all(), "DSpark SWA indices exceed the supplied width")

    if (
        use_logical_indices
        and build_dspark_swa_indices_triton is not None
        and query_start_loc.device.type == "npu"
        and num_decode_tokens is not None
        and indices_output is None
        and buffer is None
    ):
        return build_dspark_swa_indices_triton(
            query_start_loc,
            seq_lens,
            num_decode_tokens,
            index_width,
            window_size,
        )

    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    prefix_lens = seq_lens - query_lens
    start_pos = (prefix_lens - int(window_size)).clamp(min=0)
    visible_lens = seq_lens - start_pos

    # Per-request visible-position grid [req_count, index_width]. Columns
    # j >= visible_len are out of range and masked to -1 below.
    cols = torch.arange(index_width, device=start_pos.device)
    col_mask = cols[None, :] < visible_lens[:, None]
    pos = start_pos[:, None] + cols[None, :]
    if use_logical_indices:
        slot_ids = pos.to(torch.int32)
    else:
        block_nums = pos // block_size
        # Clamp out-of-range columns before gathering; col_mask discards them.
        safe_nums = block_nums.clamp(min=0, max=int(block_table.shape[1]) - 1)
        block_offsets = pos % block_size
        block_ids = torch.gather(block_table, 1, safe_nums)
        slot_ids = (block_ids * block_size + block_offsets).to(torch.int32)
    slot_ids = slot_ids.where(col_mask, torch.full_like(slot_ids, -1))

    repeats = query_lens
    active_rows = None
    if (indices_output is not None or buffer is not None) and num_decode_tokens is not None and query_lens.numel() > 0:
        # Match the fixed graph row count without reading device lengths on CPU.
        active_rows = query_start_loc[-1]
        repeats = query_lens.clone()
        repeats[-1] += num_decode_tokens - active_rows

    per_token_slots = torch.repeat_interleave(slot_ids, repeats, dim=0, output_size=num_decode_tokens).unsqueeze(1)
    per_token_lens = torch.repeat_interleave(visible_lens, repeats, dim=0, output_size=num_decode_tokens)
    if active_rows is not None:
        valid_rows = (
            torch.arange(num_decode_tokens, device=query_start_loc.device, dtype=query_start_loc.dtype) < active_rows
        )
        per_token_slots = per_token_slots.masked_fill(~valid_rows[:, None, None], -1)
        per_token_lens = per_token_lens.masked_fill(~valid_rows, 0)

    if indices_output is not None:
        if indices_output.shape != per_token_slots.shape:
            raise ValueError(
                "DSpark SWA indices output shape does not match active metadata: "
                f"output={tuple(indices_output.shape)}, active={tuple(per_token_slots.shape)}"
            )
        indices_output.copy_(per_token_slots)
        per_token_slots = indices_output

    if buffer is not None:
        # Copy the freshly built indices into the caller-provided buffer and hand
        # back a zero-copy view of it: ACL graph capture freezes tensor addresses,
        # so the DSA operator must read from the stable buffer at replay instead of
        # a freshly allocated tensor.
        num_rows = per_token_slots.shape[0]
        assert num_rows <= buffer.shape[0], (
            f"dspark_swa_indices needs {num_rows} rows but `buffer` only has {buffer.shape[0]}"
        )
        buffer[:num_rows].copy_(per_token_slots)
        per_token_slots = buffer[:num_rows]

    return per_token_slots, per_token_lens


def build_vision_bidirectional_swa_indices(
    block_table: torch.Tensor,
    window_size: int,
    max_image_tokens: int,
    block_size: int,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    mm_prefix_ranges: dict[int, list[tuple[int, int]]],
    num_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build paged original-KV indices with bidirectional image spans.

    Ranges are inclusive absolute token positions. Tokens outside an image
    keep the normal causal sliding window. A token inside an image sees the
    union of that causal window and its complete image span. The fixed output
    width is ``window_size + max_image_tokens`` so it is graph- and
    operator-workspace friendly.
    """
    if max_image_tokens <= 0:
        raise ValueError("max_image_tokens must be positive for vision SWA")

    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    req_ids = torch.repeat_interleave(
        torch.arange(
            query_lens.shape[0],
            device=query_start_loc.device,
            dtype=torch.long,
        ),
        query_lens,
        output_size=num_tokens,
    )
    token_offsets = torch.arange(num_tokens, device=query_start_loc.device) - query_start_loc[req_ids]
    positions = seq_lens[req_ids] - query_lens[req_ids] + token_offsets
    start_positions = (positions - int(window_size) + 1).clamp_min(0)
    end_positions = positions.clone()

    for req_idx, ranges in mm_prefix_ranges.items():
        if req_idx >= query_lens.shape[0]:
            continue
        for span_start, span_end in ranges:
            if span_end < span_start:
                raise ValueError(f"Invalid image span [{span_start}, {span_end}]")
            if span_end - span_start + 1 > max_image_tokens:
                raise ValueError(
                    f"Image span exceeds vision_max_n_token: span=[{span_start}, {span_end}], max={max_image_tokens}"
                )
            in_span = (req_ids == req_idx) & (positions >= span_start) & (positions <= span_end)
            start_positions = torch.where(
                in_span,
                torch.minimum(
                    start_positions,
                    start_positions.new_full((), span_start),
                ),
                start_positions,
            )
            end_positions = torch.where(
                in_span,
                torch.maximum(
                    end_positions,
                    end_positions.new_full((), span_end),
                ),
                end_positions,
            )

    visible_lens = end_positions - start_positions + 1
    index_width = int(window_size) + int(max_image_tokens)
    columns = torch.arange(index_width, device=block_table.device)
    visible = columns.unsqueeze(0) < visible_lens.unsqueeze(1)
    visible_positions = start_positions.unsqueeze(1) + columns.unsqueeze(0)
    block_numbers = visible_positions // int(block_size)
    safe_block_numbers = block_numbers.clamp(
        min=0,
        max=block_table.shape[1] - 1,
    )
    request_block_tables = block_table[req_ids]
    block_ids = torch.gather(
        request_block_tables,
        1,
        safe_block_numbers,
    )
    slot_ids = (block_ids * int(block_size) + visible_positions % int(block_size)).to(torch.int32)
    slot_ids = slot_ids.where(visible, torch.full_like(slot_ids, -1))
    return slot_ids.unsqueeze(1), visible_lens.to(torch.int32)


class AscendDSAMetadataBuilder(AttentionMetadataBuilder[AscendDSAMetadata]):
    """
    NOTE: Please read the comment at the top of the file before trying to
    understand this class
    """

    _request_capacity_factor: ClassVar[int] = 1
    # Only the C4 Indexer role plans prefill row shards; subclasses inherit.
    _prefill_shard_exchange_eligible: ClassVar[bool] = False
    _prefill_shard_logged_once: ClassVar[bool] = False

    def _use_specialized_metadata(self) -> bool:
        # Deferred device tasks and vision models keep their existing metadata path.
        # A concrete request builder defines the role; no per-role feature flags
        # are needed by the common batch-layout code.
        return (
            type(self).build_req_metadata is not AscendDSAMetadataBuilder.build_req_metadata
            and not self._device_metadata_enabled
            and not getattr(self.model_config.hf_config, "vision_n_layers", 0)
        )

    def __init__(
        self,
        kv_cache_spec: AscendMLAAttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
        metadata_cls: type[AscendDSAMetadata] | None = None,
        supports_dcp_with_varlen: bool = False,
    ):
        self.kv_cache_spec = kv_cache_spec
        self.metadata_cls = metadata_cls if metadata_cls is not None else AscendDSAMetadata
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        # Declarative JIT warmup for the fused Q-RMS kernel (upstream-style
        # registry window is held open by the model runner while builders are
        # constructed; no-op elsewhere).
        from vllm_ascend.ops.triton.rms_norm import _TRITON_Q_RMS_KERNEL

        _TRITON_Q_RMS_KERNEL.register_warmup(vllm_config)
        self.device = device
        self._sas_variant_buffers: dict = {}
        # DSpark target and draft builders must not overwrite module-global RoPE.
        self._step_rope_buffers: dict = {}
        self.logical_block_size = kv_cache_spec.block_size
        self.storage_block_size = kv_cache_spec.num_states
        self.compressor_ratio = kv_cache_spec.tokens_per_state
        sas_plan = get_dsa_attn_kv_plan(vllm_config, self.compressor_ratio)
        # Size the buffer for the metadata operator selected by the cache plan.
        self.sas_metadata_buffer_size = (
            get_sparse_flash_mla_plan_buffer_size(self.device)
            if sas_plan.get_dsa_sparse_attn_metadata_op()
            in (
                sparse_flash_mla_metadata,
                mixed_quant_sparse_flash_mla_metadata_fp8,
                mixed_quant_sparse_flash_mla_metadata_turboquant,
            )
            else SAS_METADATA_BUFFER_SIZE
        )
        scheduler_config = vllm_config.scheduler_config
        self.speculative_config = vllm_config.speculative_config
        self.decode_threshold = 1
        self.spec_slot_mapping = None
        self.dspark_swa_indices_buffer: torch.Tensor | None = None
        self._dspark_num_query_per_req = 0
        kv_plan = get_dsa_attn_kv_plan(vllm_config)
        max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.slot_mapping_shape = (
            (max_num_batched_tokens, 2) if kv_plan.requires_block_offset_slots else (max_num_batched_tokens,)
        )
        if self.speculative_config:
            spec_token_num = self.speculative_config.num_speculative_tokens
            self.spec_slot_mapping = [
                torch.zeros(self.slot_mapping_shape, dtype=torch.int32, device=self.device)
                for _ in range(spec_token_num)
            ]
            self.spec_sas_metadata = [
                torch.zeros(
                    self.sas_metadata_buffer_size,
                    dtype=torch.int32,
                    device=self.device,
                )
                for _ in range(spec_token_num)
            ]
            # Shared static buffer for dspark_swa_indices, so its address
            # stays stable across async ACL-graph replays.
            self._dspark_num_query_per_req = get_dspark_num_query_per_req(self.speculative_config)
            _dspark_index_width = _aligned_dspark_index_width(
                self.model_config.hf_config.sliding_window, self._dspark_num_query_per_req
            )
            max_dspark_rows = max(
                scheduler_config.max_num_batched_tokens,
                scheduler_config.max_num_seqs * (self.speculative_config.num_speculative_tokens + 1),
            )
            self.dspark_swa_indices_buffer = torch.zeros(
                (max_dspark_rows, 1, _dspark_index_width),
                dtype=torch.int32,
                device=self.device,
            )
            self.decode_threshold += spec_token_num
            assert self.decode_threshold <= 16, (
                f"decode_threshold exceeded \
                npu_fused_infer_attention_score TND layout's limit of 16, \
                got {self.decode_threshold}"
            )

        self.reorder_batch_threshold = self.decode_threshold
        self.num_decodes = 0
        self.num_prefills = 0
        self.num_decode_tokens = 0
        self.num_prefill_tokens = 0
        self.num_actual_tokens: int | None = None
        self.block_table: torch.Tensor = None
        self.common_ratio_to_sas_metadata: dict | None = None
        self.seq_lens: torch.Tensor = None
        self.tq_group_block_sizes: torch.Tensor | None = None

        if not layer_names:
            raise ValueError("DSV4 compressor metadata builder requires at least one layer name")
        self.layer_names = list(layer_names)
        # vLLM assigns the builder result to every layer in an attention group.
        self.cache_group_key = layer_names[0]
        self.hadamard = None
        self._init_hadamard(layer_names)
        max_num_reqs = scheduler_config.max_num_seqs * self._request_capacity_factor
        self.start_pos_prefill: torch.Tensor = torch.zeros(max_num_reqs, dtype=torch.int32, device=self.device)
        self.sas_metadata_buffer: torch.Tensor = torch.zeros(
            self.sas_metadata_buffer_size, dtype=torch.int32, device=self.device
        )
        self.qli_metadata_buffer: torch.Tensor = torch.zeros(
            QLI_METADATA_BUFFER_SIZE, dtype=torch.int32, device=self.device
        )
        # QLI v2 PA_BBND reads the compressed K length plus the residual from
        # the original length. Persistent buffers keep their addresses stable
        # during graph replay. Full-decode graphs pad the request count beyond
        # max_num_seqs (cudagraph capture sizes plus the FIA dummy request), so
        # size the per-request buffers for the graph-mode maximum.
        max_qli_reqs = max_num_reqs
        compilation_config = self.vllm_config.compilation_config
        if compilation_config.cudagraph_mode != CUDAGraphMode.NONE and compilation_config.cudagraph_capture_sizes:
            max_qli_reqs = max(max_qli_reqs, compilation_config.max_cudagraph_capture_size)
        # +1 holds the FIA dummy request inserted by mixed-batch padding.
        self.qli_seqused_k: torch.Tensor = torch.zeros(max_qli_reqs + 1, dtype=torch.int32, device=self.device)
        self.qli_cmp_residual_k: torch.Tensor = torch.zeros(max_qli_reqs + 1, dtype=torch.int32, device=self.device)
        # Prefill indexer row sharding: reserve the shared exchange workspace
        # at model-build time -- before the memory profile on every runner --
        # and keep the rebased QLI buffers persistent so the sharded path
        # never allocates at step time.
        self._prefill_row_shard: AscendDSAPrefillRowShard | None = None
        if self._prefill_shard_exchange_eligible:
            self.prefill_shard_qli_metadata_buffer = torch.zeros(
                QLI_METADATA_BUFFER_SIZE, dtype=torch.int32, device=self.device
            )
            self.prefill_shard_qli_seqused_k = torch.zeros(max_qli_reqs + 1, dtype=torch.int32, device=self.device)
            self.prefill_shard_qli_cmp_residual_k = torch.zeros(max_qli_reqs + 1, dtype=torch.int32, device=self.device)
            self.prefill_shard_cu_seqlens_q = torch.zeros(max_qli_reqs + 2, dtype=torch.int32, device=self.device)
            if prefill_shard_exchange_supported(
                self.vllm_config.parallel_config,
                self.vllm_config.compilation_config.cudagraph_mode,
            ):
                ensure_prefill_shard_exchange_workspace(
                    torch.device(self.device),
                    scheduler_config.max_num_batched_tokens,
                    self.model_config.hf_config.index_topk,
                )
        self._device_metadata_enabled = False
        self._device_metadata_tasks: tuple[DeviceMetadataTask, ...] = ()
        # dspark_lens_scratch pairs with dspark_swa_indices_buffer (allocated
        # in enable_dspark_device_metadata) so the executor-stream task never
        # allocates. JIT warmup runs from kernel_warmup (see
        # warmup/dspark_swa_indices_warmup.py), before ACL graph capture.
        self.dspark_lens_scratch: torch.Tensor | None = None
        self.cu_seqlens_ori_kv = torch.tensor([], device=self.device)
        self.cu_seqlens_cmp_kv = torch.tensor([], device=self.device)
        self.seqused_q = torch.tensor([], device=self.device)
        self._zero_i32 = torch.tensor([0], device=self.device, dtype=torch.int32)
        # A5 uses flat physical slots for both FP8 and BF16 KV. Other devices
        # retain [block_idx, block_offset] mappings for paged cache writes.
        self.slot_mapping = torch.zeros(self.slot_mapping_shape, dtype=torch.int32, device=self.device)
        self.compressor_metadata_buffers: CompressorMetadataOutput | None = None

    def _init_hadamard(self, layer_names: list[str]) -> None:
        hf_config = self.model_config.hf_config
        if hf_config.model_type != "deepseek_v4":
            return

        indexer_head_dim = hf_config.index_head_dim
        try:
            from scipy.linalg import hadamard  # type: ignore[import-untyped]
        except ImportError as e:
            raise ImportError("Please install scipy") from e
        log_dim = math.ceil(math.log2(indexer_head_dim))
        dim_padded = 2**log_dim
        self.hadamard = get_or_register_attention_buffer(
            self.vllm_config,
            layer_names,
            "_dsa_hadamard",
            lambda: torch.tensor(hadamard(dim_padded, dtype=float), dtype=torch.float, device=self.device).to(
                torch.bfloat16
            ),
        )

    @classmethod
    def get_cudagraph_support(
        cls: type["AscendDSAMetadataBuilder"],
        vllm_config: VllmConfig,
        kv_cache_spec: AttentionSpec,
    ) -> AttentionCGSupport:
        # Explicit override in case the underlying builder specialized this getter.
        # @override omitted only because of mypy limitation due to type variable.
        return AttentionCGSupport.UNIFORM_BATCH

    @classmethod
    def get_varlen_cudagraph_max_query_len(
        cls: type["AscendDSAMetadataBuilder"],
        vllm_config: VllmConfig,
        kv_cache_spec: AttentionSpec,
    ) -> int | None:
        return max_decode_query_len(vllm_config)

    def set_num_actual_tokens(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
    ):
        self.num_actual_tokens = common_attn_metadata.num_actual_tokens

    def _num_compressor_metadata_rows(self, num_reqs: int) -> int:
        assert self.num_actual_tokens is not None
        num_tokens = self.num_actual_tokens
        return min(num_tokens, num_tokens // self.compressor_ratio + num_reqs)

    def build_for_cudagraph_capture(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        **kwargs,
    ) -> AscendDSAMetadata:
        return self.build(
            common_prefix_len=0,
            common_attn_metadata=common_attn_metadata,
            **kwargs,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: AscendCommonAttentionMetadata,
        fast_build: bool = False,
        *,
        can_use_rope_cache: bool = True,
        full_graph_mode: bool = False,
        build_query: bool = True,
        update_cache: bool = True,
        **kwargs,
    ) -> AscendDSAMetadata:
        num_reqs = common_attn_metadata.num_reqs
        num_actual_reqs = kwargs.get("num_actual_reqs")
        self.common_ratio_to_sas_metadata = kwargs.get("common_ratio_to_sas_metadata")
        assert self.common_ratio_to_sas_metadata is not None
        self.set_num_actual_tokens(common_attn_metadata)
        assert self.num_actual_tokens is not None

        if self.common_ratio_to_sas_metadata.get("num_decodes") is None:
            self.num_decodes, self.num_prefills, self.num_decode_tokens, self.num_prefill_tokens = (
                split_decodes_and_prefills(
                    common_attn_metadata,
                    decode_threshold=self.decode_threshold,
                )
            )
            self.common_ratio_to_sas_metadata["num_decodes"] = self.num_decodes
            self.common_ratio_to_sas_metadata["num_prefills"] = self.num_prefills
            self.common_ratio_to_sas_metadata["num_decode_tokens"] = self.num_decode_tokens
            self.common_ratio_to_sas_metadata["num_prefill_tokens"] = self.num_prefill_tokens
            assert self.num_decodes + self.num_prefills == num_reqs
            assert self.num_decode_tokens + self.num_prefill_tokens == common_attn_metadata.num_actual_tokens
            self.seq_lens = common_attn_metadata.seq_lens[:num_reqs]
            self.common_ratio_to_sas_metadata["seq_lens"] = self.seq_lens
        else:
            self.num_decodes, self.num_prefills, self.num_decode_tokens, self.num_prefill_tokens = (
                self.common_ratio_to_sas_metadata["num_decodes"],
                self.common_ratio_to_sas_metadata["num_prefills"],
                self.common_ratio_to_sas_metadata["num_decode_tokens"],
                self.common_ratio_to_sas_metadata["num_prefill_tokens"],
            )
            self.seq_lens = self.common_ratio_to_sas_metadata["seq_lens"]

        self.block_table = common_attn_metadata.block_table_tensor[:num_reqs]
        # Plan the prefill row shard once per step, before either request
        # builder path consumes it in _build_indexer_query.
        self._prefill_row_shard = None
        if self._prefill_shard_exchange_eligible:
            self._prefill_row_shard = self._prepare_prefill_row_shard(
                common_attn_metadata, num_actual_reqs, full_graph_mode
            )
        request_builder = (
            type(self).build_req_metadata
            if self._use_specialized_metadata()
            else AscendDSAMetadataBuilder.build_req_metadata
        )
        req_metadata = request_builder(
            self,
            common_attn_metadata=common_attn_metadata,
            seq_lens_cpu=None,
            num_actual_reqs=num_actual_reqs,
            cos=None,
            sin=None,
            full_graph_mode=full_graph_mode,
            build_query=build_query,
            update_cache=update_cache,
            can_use_rope_cache=can_use_rope_cache,
            formatted_slot_mapping=kwargs.get("formatted_slot_mapping"),
        )

        return self.metadata_cls(  # type: ignore
            num_actual_tokens=self.num_actual_tokens,
            head_dim=self.model_config.get_head_size(),
            num_decodes=self.num_decodes,
            num_decode_tokens=self.num_decode_tokens,
            num_prefills=self.num_prefills,
            attn_state=common_attn_metadata.attn_state,
            req_metadata=req_metadata,
            hadamard=self.hadamard,
        )

    def _build_sas_metadata(
        self,
        metadata_cache: dict,
        layer_name: str,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        max_seqlen_q: int | torch.Tensor,
        max_seqlen_kv: int | torch.Tensor,
        cu_seqlens_ori_kv: torch.Tensor | None,
        cu_seqlens_cmp_kv: torch.Tensor | None,
        ori_win_left: int,
        ori_win_right: int,
        dspark_swa: bool,
    ) -> torch.Tensor:
        """Compatibility entry for generic and drafting metadata consumers."""
        return AscendDSAAttentionMetadataBuilder._build_sas_metadata(
            self,
            metadata_cache=metadata_cache,
            layer_name=layer_name,
            query_start_loc=query_start_loc,
            seq_lens=seq_lens,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_kv=max_seqlen_kv,
            cu_seqlens_ori_kv=cu_seqlens_ori_kv,
            cu_seqlens_cmp_kv=cu_seqlens_cmp_kv,
            ori_win_left=ori_win_left,
            ori_win_right=ori_win_right,
            dspark_swa=dspark_swa,
        )

    def _build_qli_metadata(
        self,
        metadata_cache: dict,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_kv: int,
    ) -> torch.Tensor:
        """Compatibility entry for generic and drafting metadata consumers."""
        return AscendDSAIndexerMetadataBuilder._build_qli_metadata(
            self,
            metadata_cache=metadata_cache,
            query_start_loc=query_start_loc,
            seq_lens=seq_lens,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_kv=max_seqlen_kv,
        )

    def enable_device_metadata(self) -> None:
        self._device_metadata_enabled = True
        if self.compressor_ratio > 1 and self.vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL:
            max_tokens = self.vllm_config.scheduler_config.max_num_batched_tokens
            output_shape = (max_tokens, 1, 1, self.model_config.hf_config.qk_rope_head_dim)
            self.compressor_metadata_buffers = (
                torch.empty(output_shape, dtype=torch.float32, device=self.device),
                torch.empty(output_shape, dtype=torch.float32, device=self.device),
                self.slot_mapping,
            )

    def enable_dspark_device_metadata(self, max_num_tokens: int) -> None:
        self.enable_device_metadata()
        assert self.speculative_config is not None
        # The buffer keeps the __init__ allocation (sized for the token-count
        # cap) unless the caller's query-token quota needs more rows; either
        # way the row count must cover the triton capacity grid, which is
        # derived from the builder's padded request capacity below.
        min_rows = self.max_num_reqs_for_dspark() * self.dspark_num_query_per_req()
        if self.dspark_swa_indices_buffer is None or self.dspark_swa_indices_buffer.shape[0] < max(
            max_num_tokens, min_rows
        ):
            index_width = _aligned_dspark_index_width(
                self.model_config.hf_config.sliding_window, self.dspark_num_query_per_req()
            )
            self.dspark_swa_indices_buffer = torch.empty(
                (max(max_num_tokens, min_rows), 1, index_width),
                dtype=torch.int32,
                device=self.device,
            )
        # Lens is scratch (the production call site discards it), but keep it
        # persistent alongside the indices buffer so the executor-stream task
        # avoids a per-step transient allocation. Same pattern as
        # spec_sas_metadata. Independent predicate: the regrow branch above is
        # rarely taken (the __init__ allocation usually already covers the
        # quota), so sizing the scratch only inside it would leave it None on
        # the common path.
        if (
            self.dspark_lens_scratch is None
            or self.dspark_lens_scratch.shape[0] < (self.dspark_swa_indices_buffer.shape[0])
        ):
            self.dspark_lens_scratch = torch.empty(
                (self.dspark_swa_indices_buffer.shape[0],),
                dtype=torch.int64,
                device=self.device,
            )

    def max_num_reqs_for_dspark(self) -> int:
        """Padded request capacity for the DSpark capacity grid.

        Mirrors the __init__ sizing of the per-request QLI buffers: full-decode
        graphs pad the request count beyond max_num_seqs (cudagraph capture
        sizes plus the FIA dummy request), so the triton capacity grid
        ``grid=(R_alloc * NUM_CB,)`` must stay fixed across replays.
        """
        max_num_reqs = self.vllm_config.scheduler_config.max_num_seqs * self._request_capacity_factor
        compilation_config = self.vllm_config.compilation_config
        if compilation_config.cudagraph_mode != CUDAGraphMode.NONE and compilation_config.cudagraph_capture_sizes:
            max_num_reqs = max(max_num_reqs, compilation_config.max_cudagraph_capture_size)
        return max_num_reqs

    def dspark_num_query_per_req(self) -> int:
        """Number of draft query rows per request for the configured layout."""
        return self._dspark_num_query_per_req

    @property
    def _dspark_index_width(self) -> int | None:
        buffer = self.dspark_swa_indices_buffer
        return buffer.shape[-1] if buffer is not None else None

    def set_dspark_num_query_per_req(self, num_query_per_req: int) -> None:
        """Register the proposer's layout before warmup and graph capture."""
        self._dspark_num_query_per_req = int(num_query_per_req)
        width = _aligned_dspark_index_width(self.model_config.hf_config.sliding_window, num_query_per_req)
        buffer = self.dspark_swa_indices_buffer
        if buffer is not None and width != buffer.shape[-1]:
            self.dspark_swa_indices_buffer = buffer.new_zeros((buffer.shape[0], 1, width))

    def _dspark_swa_indices_fast_path_eligible(self, num_decode_reqs: int) -> bool:
        """Whether the fused triton build can replace the eager torch chain."""
        if build_dspark_swa_slot_indices_triton is None or self._dspark_index_width is None:
            return False
        return dspark_swa_indices_supported(self.storage_block_size, self.block_table.shape[1]) and (
            num_decode_reqs <= self.max_num_reqs_for_dspark()
        )

    def _build_dspark_swa_indices_eager(
        self, dspark_swa_args: tuple, buffer: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Eager (non-device-metadata) DSpark indices build, triton fast path first.

        The eager path has no captured graph to protect, so the triton kernel
        runs with the plain active-row allocation (no max_num_reqs capacity
        grid) and falls back to the reference torch chain when the kernel is
        unavailable or the shape is unsupported. ``buffer`` keeps the
        stable-address contract of the previous eager call sites.
        """
        block_table, num_speculative_tokens, window_size, block_size, query_start_loc, seq_lens, num_decode_tokens = (
            dspark_swa_args
        )
        if self._dspark_swa_indices_fast_path_eligible(query_start_loc.shape[0] - 1):
            return build_dspark_swa_slot_indices_triton(
                block_table,
                num_speculative_tokens,
                window_size,
                block_size,
                query_start_loc,
                seq_lens,
                num_decode_tokens=num_decode_tokens,
                index_width=self._dspark_index_width,
                indices_output=buffer,
                num_query_per_req=self.dspark_num_query_per_req(),
            )
        return build_dspark_swa_indices(
            block_table,
            num_speculative_tokens,
            window_size,
            block_size,
            query_start_loc,
            seq_lens,
            num_decode_tokens=num_decode_tokens,
            buffer=buffer,
            num_query_per_req=self.dspark_num_query_per_req(),
        )

    def take_device_metadata_tasks(self) -> tuple[DeviceMetadataTask, ...]:
        tasks = self._device_metadata_tasks
        self._device_metadata_tasks = ()
        return tasks

    def build_req_metadata(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        seq_lens_cpu: torch.Tensor | None,
        num_actual_reqs: int | None,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        full_graph_mode: bool = False,
        build_query: bool = True,
        update_cache: bool = True,
        *,
        can_use_rope_cache: bool = True,
        formatted_slot_mapping: torch.Tensor | None = None,
    ) -> AscendDSAReqMetadata:
        """Full metadata for legacy, deferred-device and vision consumers.

        These paths retain per-builder output ownership. Role builders below
        assemble only the fields their layer consumes, using the same primitives.
        """
        req = self._new_req_metadata(common_attn_metadata, num_actual_reqs, cos, sin)
        limits = self._prepare_query_inputs(
            common_attn_metadata, req, seq_lens_cpu, can_use_rope_cache, full_graph_mode
        )
        req.start_pos = self._build_start_positions(req)
        AscendDSAAttentionMetadataBuilder._build_attention_query(self, common_attn_metadata, req, limits)
        if self.compressor_ratio == 4:
            AscendDSAIndexerMetadataBuilder._build_indexer_query(self, req, limits)
        if self.compressor_ratio > 1:
            AscendDSAAttentionMetadataBuilder._build_compressed_cache(self, common_attn_metadata, req, full_graph_mode)
        else:
            AscendDSASWAMetadataBuilder._build_swa_cache(self, common_attn_metadata, req, formatted_slot_mapping)
        return req

    def _new_req_metadata(
        self,
        common: AscendCommonAttentionMetadata,
        num_actual_reqs: int | None,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
    ) -> AscendDSAReqMetadata:
        assert self.common_ratio_to_sas_metadata is not None
        assert self.num_actual_tokens is not None
        num_reqs = common.num_reqs
        actual_reqs = num_reqs if num_actual_reqs is None else min(num_actual_reqs, num_reqs)
        self.block_table[actual_reqs:num_reqs].zero_()
        self._device_metadata_tasks = ()
        return AscendDSAReqMetadata(
            block_table=self.block_table[:num_reqs],
            seq_lens=self.seq_lens[:num_reqs],
            slot_mapping=None,
            storage_block_size=self.storage_block_size,
            query_start_loc=common.query_start_loc[: num_reqs + 1],
            num_actual_reqs=actual_reqs,
            cache_group_key=self.cache_group_key,
            cos=cos,
            sin=sin,
        )

    def _prepare_rope(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        req: AscendDSAReqMetadata,
        can_use_rope_cache: bool,
        full_graph_mode: bool,
    ) -> None:
        if req.cos is not None:
            return
        cache = self.common_ratio_to_sas_metadata
        assert cache is not None
        if "cos" not in cache:
            num_position_tokens = (
                common_attn_metadata.num_input_tokens if full_graph_mode else common_attn_metadata.num_actual_tokens
            )
            input_positions = common_attn_metadata.positions[:num_position_tokens].long()
            is_dspark = (
                self._use_specialized_metadata()
                and self.speculative_config is not None
                and self.speculative_config.method == "dspark"
            )
            cos, sin = get_cos_and_sin_dsa(
                input_positions,
                use_cache=can_use_rope_cache and self.num_prefills == 0 and not is_dspark,
            )
            if (
                is_dspark
                and can_use_rope_cache
                and self.vllm_config.compilation_config.cudagraph_mode.has_full_cudagraphs()
            ):
                cos, sin = cos.copy_to_buffers(self._step_rope_buffers, self.slot_mapping.shape[0])
            cache["cos"], cache["sin"] = cos, sin
        req.cos, req.sin = cache["cos"], cache["sin"]

    def _prepare_query_inputs(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        req: AscendDSAReqMetadata,
        seq_lens_cpu: torch.Tensor | None,
        can_use_rope_cache: bool,
        full_graph_mode: bool,
    ) -> tuple[int, int]:
        self._prepare_rope(common_attn_metadata, req, can_use_rope_cache, full_graph_mode)
        metadata_cache = self.common_ratio_to_sas_metadata
        assert metadata_cache is not None
        num_reqs = common_attn_metadata.num_reqs
        if seq_lens_cpu is None:
            seq_lens_cpu = metadata_cache.get("seq_lens_cpu")
            if seq_lens_cpu is None:
                seq_lens_cpu = common_attn_metadata._seq_lens_cpu
                if seq_lens_cpu is None:
                    seq_lens_cpu = common_attn_metadata.seq_lens_cpu
                if seq_lens_cpu is None:
                    seq_lens_cpu = common_attn_metadata.seq_lens.cpu()
                metadata_cache["seq_lens_cpu"] = seq_lens_cpu
        # build() runs once per (kv_cache_group, attn_group) pair, but
        # build_attn_metadata hands every pair the same query_start_loc /
        # seq_lens objects -- only block_table, slot_mapping and causal vary by
        # group. The length limits are group-invariant: compute them on the first
        # group of the step and share them like seq_lens / cos / sin above.
        # Keyed separately from the num_decodes gate in build() so a caller that
        # populates this dict itself still gets the sharing.
        assert seq_lens_cpu is not None
        preamble = metadata_cache.get("req_preamble")
        if preamble is None:
            query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu[: num_reqs + 1]
            max_seqlen_q = torch.max(query_start_loc_cpu[1:] - query_start_loc_cpu[:-1]).item()
            if self.speculative_config is not None and getattr(
                self.speculative_config, "enable_adaptive_verification", False
            ):
                # Adaptive verification redistributes decode tokens on device,
                # so CPU query lengths may underestimate an individual request.
                # Include the speculative-token limit plus one bonus token,
                # while preserving the bound for longer prefill requests.
                max_seqlen_q = max(max_seqlen_q, self.speculative_config.num_speculative_tokens + 1)
            preamble = (
                max_seqlen_q,
                torch.max(seq_lens_cpu[:num_reqs]).item(),
            )
            metadata_cache["req_preamble"] = preamble
        max_seqlen_q, max_seqlen_kv = preamble
        return max_seqlen_q, max_seqlen_kv

    def _build_start_positions(self, req: AscendDSAReqMetadata) -> torch.Tensor:
        metadata_cache = self.common_ratio_to_sas_metadata
        assert metadata_cache is not None
        num_reqs = req.seq_lens.shape[0]
        actual_reqs = req.num_actual_reqs
        seq_lens, query_start_loc = req.seq_lens, req.query_start_loc
        use_specialized_metadata = self._use_specialized_metadata()
        start_key = ("start_pos", actual_reqs)
        start_pos = metadata_cache.get(start_key) if use_specialized_metadata else None
        if start_pos is None:
            start_values = metadata_cache.get("start_pos_values")
            if start_values is None:
                start_values = seq_lens - (query_start_loc[1:] - query_start_loc[:-1])
                metadata_cache["start_pos_values"] = start_values
            self.start_pos_prefill[:num_reqs].copy_(start_values)
            self.start_pos_prefill[actual_reqs:].zero_()
            start_pos = self.start_pos_prefill[:num_reqs]
            if use_specialized_metadata:
                metadata_cache[start_key] = start_pos
        return start_pos

    def build_for_drafting(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        draft_index: int,
        fast_build: bool = False,
        **kwargs,
    ) -> AscendDSAMetadata:
        assert self.compressor_ratio <= 1, "vLLM-Ascend only support SWA-layer for Deepseek-V4 now."
        self.num_decodes, self.num_prefills, self.num_decode_tokens, self.num_prefill_tokens = (
            split_decodes_and_prefills(
                common_attn_metadata,
                decode_threshold=self.decode_threshold,
            )
        )
        num_reqs = common_attn_metadata.num_reqs
        num_input_tokens = common_attn_metadata.num_input_tokens
        self.num_actual_tokens = common_attn_metadata.num_actual_tokens
        self.seq_lens = common_attn_metadata.seq_lens[:num_reqs]
        self.block_table = common_attn_metadata.block_table_tensor[:num_reqs]

        input_positions = common_attn_metadata.positions[:num_input_tokens].long()
        if self.num_prefills:
            cos, sin = get_cos_and_sin_dsa(input_positions, layer_names=self.layer_names)
        else:
            cos, sin = get_cos_and_sin_dsa(
                input_positions,
                use_cache=True,
                draft_index=draft_index,
                layer_names=self.layer_names,
            )
        slot_mapping = common_attn_metadata.slot_mapping[:num_input_tokens]
        assert self.spec_slot_mapping is not None
        self.spec_slot_mapping[draft_index - 1][:num_input_tokens] = get_dsa_attn_kv_plan(
            self.vllm_config
        ).format_dsa_slot_mapping(slot_mapping, self.storage_block_size)
        req_metadata = self.build_req_metadata_for_drafting(
            draft_index=draft_index,
            common_attn_metadata=common_attn_metadata,
            cos=cos,
            sin=sin,
        )

        return self.metadata_cls(  # type: ignore
            num_actual_tokens=self.num_actual_tokens,
            head_dim=self.model_config.get_head_size(),
            num_decodes=self.num_decodes,
            num_decode_tokens=self.num_decode_tokens,
            num_prefills=self.num_prefills,
            attn_state=common_attn_metadata.attn_state,
            req_metadata=req_metadata,
            hadamard=None,
        )

    def build_req_metadata_for_drafting(
        self,
        draft_index: int,
        common_attn_metadata: AscendCommonAttentionMetadata,
        cos,
        sin,
    ) -> AscendDSAReqMetadata:
        num_reqs = common_attn_metadata.num_reqs
        query_start_loc = common_attn_metadata.query_start_loc[: num_reqs + 1]
        query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu[: num_reqs + 1]
        seq_lens = self.seq_lens[:num_reqs]
        seq_lens_q = query_start_loc[1:] - query_start_loc[:-1]
        max_seqlen_q = torch.max(query_start_loc_cpu[1:] - query_start_loc_cpu[:-1]).item()
        if common_attn_metadata._seq_lens_cpu is not None:
            seq_lens_cpu = common_attn_metadata._seq_lens_cpu
        elif common_attn_metadata.seq_lens_cpu is not None:
            seq_lens_cpu = common_attn_metadata.seq_lens_cpu
        else:
            seq_lens_cpu = common_attn_metadata.seq_lens.cpu()
        max_seqlen_kv = torch.max(seq_lens_cpu[:num_reqs]).item()
        has_prefill = self.num_prefills > 0

        dspark_swa_indices = None
        build_dspark_swa = None
        ori_win_left = self.model_config.hf_config.sliding_window - 1
        ori_win_right = 0
        if not common_attn_metadata.causal:
            assert self.speculative_config is not None
            num_query_per_req = self.dspark_num_query_per_req()
            dspark_swa_args = (
                self.block_table[:num_reqs],
                self.speculative_config.num_speculative_tokens,
                self.model_config.hf_config.sliding_window,
                self.storage_block_size,
                query_start_loc,
                seq_lens,
                self.num_actual_tokens,
            )
            if self._device_metadata_enabled and not has_prefill:
                if self.dspark_swa_indices_buffer is None:
                    raise RuntimeError(
                        "DSpark device metadata buffers must be initialized before building draft attention metadata"
                    )
                if self.num_actual_tokens > self.dspark_swa_indices_buffer.shape[0]:
                    raise ValueError(
                        "DSpark SWA metadata rows exceed the persistent buffer capacity: "
                        f"active={self.num_actual_tokens}, capacity={self.dspark_swa_indices_buffer.shape[0]}"
                    )
                # Fused triton fast path: capacity grid + FULL buffer. The
                # eager torch chain needs indices_output pre-sliced to the
                # active rows (its copy_ has a shape check), while the triton
                # kernel writes in place and requires the full-capacity
                # buffer so the pad-row cleanup ([T_active, T_padded)) fires
                # and a captured graph never replays stale rows. The kernel
                # emits physical slot ids, so the sparse (logical-index) draft
                # path must take the buffer + lambda route below.
                if self._dspark_swa_indices_fast_path_eligible(num_reqs):
                    num_actual_tokens = self.num_actual_tokens
                    max_num_reqs = self.max_num_reqs_for_dspark()
                    buffer = self.dspark_swa_indices_buffer
                    lens_scratch = self.dspark_lens_scratch
                    window = self.model_config.hf_config.sliding_window

                    def build_dspark_swa_triton():
                        slots, _ = build_dspark_swa_slot_indices_triton(
                            dspark_swa_args[0],
                            dspark_swa_args[1],
                            window,
                            dspark_swa_args[3],
                            dspark_swa_args[4],
                            dspark_swa_args[5],
                            num_decode_tokens=num_actual_tokens,
                            index_width=self._dspark_index_width,
                            indices_output=buffer,
                            lens_output=lens_scratch,
                            max_num_reqs=max_num_reqs,
                            num_query_per_req=num_query_per_req,
                        )
                        return slots

                    build_dspark_swa = build_dspark_swa_triton
                    dspark_swa_indices = buffer[: self.num_actual_tokens]
                else:
                    dspark_swa_indices = self.dspark_swa_indices_buffer[: self.num_actual_tokens]
                    build_dspark_swa = lambda: build_dspark_swa_indices(
                        *dspark_swa_args,
                        indices_output=dspark_swa_indices,
                        num_query_per_req=num_query_per_req,
                    )
            else:
                dspark_swa_indices, _ = self._build_dspark_swa_indices_eager(
                    dspark_swa_args, buffer=self.dspark_swa_indices_buffer
                )
                dspark_swa_indices = dspark_swa_indices[: self.num_actual_tokens]
            ori_win_left += num_query_per_req

        cu_seqlens_ori_kv = (
            query_start_loc
            if has_prefill
            else DeviceOperator.get_dsa_decode_cu_seqlens_ori_kv(
                None,
                "draft_cu_seqlens_ori_kv",
                seq_lens,
                num_reqs,
                self._zero_i32,
                self.cu_seqlens_ori_kv,
            )
        )
        cu_seqlens_cmp_kv = (
            None if has_prefill else DeviceOperator.get_dsa_decode_cu_seqlens_cmp_kv(self.cu_seqlens_cmp_kv)
        )

        kv_plan = get_dsa_attn_kv_plan(self.vllm_config)
        metadata_op = kv_plan.get_dsa_sparse_attn_metadata_op()
        metadata_kwargs = kv_plan.get_dsa_sparse_attn_metadata_kwargs(self.seqused_q.device)
        tp_size = self.vllm_config.parallel_config.tensor_parallel_size
        n_local_heads = self.model_config.hf_config.num_attention_heads // tp_size

        def build_attention_metadata() -> torch.Tensor:
            if build_dspark_swa is not None:
                build_dspark_swa()
            sas_seq_lens = seq_lens
            if dspark_swa_indices is not None:
                sas_seq_lens = torch.minimum(seq_lens, seq_lens_q + self.model_config.hf_config.sliding_window)
            result = metadata_op(
                **metadata_kwargs,
                num_heads_q=n_local_heads,
                num_heads_kv=1,
                head_dim=self.model_config.get_head_size(),
                cu_seqlens_q=query_start_loc,
                cu_seqlens_ori_kv=cu_seqlens_ori_kv,
                cu_seqlens_cmp_kv=cu_seqlens_cmp_kv,
                seqused_q=self.seqused_q,
                seqused_kv=sas_seq_lens,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_kv=max_seqlen_kv,
                batch_size=num_reqs,
                cmp_ratio=1,
                ori_mask_mode=0 if dspark_swa_indices is not None else 4,
                cmp_mask_mode=3,
                ori_win_left=ori_win_left,
                ori_win_right=ori_win_right,
                layout_q="TND",
                layout_kv=_dsa_layout_kv(self.vllm_config),
                has_ori_kv=True,
                has_cmp_kv=False,
            )
            if not has_prefill:
                assert self.spec_sas_metadata is not None
                self.spec_sas_metadata[draft_index - 1][: self.sas_metadata_buffer_size].copy_(
                    result[: self.sas_metadata_buffer_size]
                )
                return self.spec_sas_metadata[draft_index - 1]
            return result

        if build_dspark_swa is not None:
            sas_metadata = self.spec_sas_metadata[draft_index - 1]

            def run_attention_metadata() -> None:
                build_attention_metadata()

            self._device_metadata_tasks = (
                DeviceMetadataTask(DeviceMetadataStage.ATTENTION, run_attention_metadata, id(sas_metadata)),
            )
        else:
            self._device_metadata_tasks = ()
            sas_metadata = build_attention_metadata()

        assert self.spec_slot_mapping is not None
        slot_mapping = self.spec_slot_mapping[draft_index - 1][: self.num_actual_tokens]
        return AscendDSAReqMetadata(
            block_table=self.block_table[:num_reqs, ...],
            seq_lens=seq_lens,
            slot_mapping=slot_mapping,
            storage_block_size=self.storage_block_size,
            query_start_loc=query_start_loc,
            num_compressed_tokens=self.num_actual_tokens,
            sin=sin,
            cos=cos,
            start_pos=self.seq_lens[:num_reqs] - seq_lens_q,
            num_actual_reqs=num_reqs,
            cache_group_key=self.cache_group_key,
            sas_metadata=sas_metadata,
            qli_metadata=None,
            attn_mask=None,
            cu_cmp_seqlen_list=cu_seqlens_cmp_kv,
            ori_win_left=ori_win_left,
            ori_win_right=ori_win_right,
            dspark_swa_indices=dspark_swa_indices,
        )

    def build_for_graph_capture(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        attn_state: AscendAttentionState = AscendAttentionState.DecodeOnly,
        **kwargs,
    ):
        if attn_state in {AscendAttentionState.DecodeOnly, AscendAttentionState.SpecDecoding}:
            attn_metadata = self.build(
                common_prefix_len=0,
                common_attn_metadata=common_attn_metadata,
                **kwargs,
            )
        else:
            raise NotImplementedError(
                "Currently we only support building dummy metadata for DecodeOnly and SpecDecoding state"
            )

        assert attn_metadata is not None
        attn_metadata.attn_state = attn_state
        return attn_metadata


class AscendDSAStateMetadataBuilder(AscendDSAMetadataBuilder):
    """State cache: only the block table and request layout are consumed."""

    def build_req_metadata(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        seq_lens_cpu: torch.Tensor | None,
        num_actual_reqs: int | None,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        full_graph_mode: bool = False,
        build_query: bool = True,
        update_cache: bool = True,
        *,
        can_use_rope_cache: bool = True,
        formatted_slot_mapping: torch.Tensor | None = None,
    ) -> AscendDSAReqMetadata:
        return self._new_req_metadata(common_attn_metadata, num_actual_reqs)


class AscendDSAAttentionMetadataBuilder(AscendDSAMetadataBuilder):
    """Compressed attention: SAS queries and compressor cache writes.

    SWA reuses the SAS query construction; Indexer reuses compressed writes.
    Each concrete builder assembles its own request metadata below.
    """

    def _build_sas_metadata(
        self,
        metadata_cache: dict,
        layer_name: str,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        max_seqlen_q: int | torch.Tensor,
        max_seqlen_kv: int | torch.Tensor,
        cu_seqlens_ori_kv: torch.Tensor | None,
        cu_seqlens_cmp_kv: torch.Tensor | None,
        ori_win_left: int,
        ori_win_right: int,
        dspark_swa: bool,
    ) -> torch.Tensor:
        # DSpark widens the SWA window to include the whole draft block.
        # Metadata and execution must use the same window so split-G cores
        # agree on the number of KV iterations and synchronization events.
        # These values change attention semantics even for the same ratio.
        key = ("sas", layer_name, ori_win_left, ori_win_right, dspark_swa)
        use_specialized_metadata = self._use_specialized_metadata()
        output_key = ("sas_output", key)
        if use_specialized_metadata and output_key in metadata_cache:
            return metadata_cache[output_key]
        sas_metadata = metadata_cache.get(key)
        if sas_metadata is None:
            tp_size = get_tensor_model_parallel_world_size()
            n_local_heads = self.model_config.hf_config.num_attention_heads // tp_size
            index_topk = self.model_config.hf_config.index_topk
            cmp_ratio = (
                _dsa_swa_only_cmp_ratio(self.compressor_ratio, self.vllm_config)
                if self.compressor_ratio <= 1
                else 4
                if self.compressor_ratio == 4
                else 128
            )
            kv_plan = get_dsa_attn_kv_plan(self.vllm_config, self.compressor_ratio)
            metadata_op = kv_plan.get_dsa_sparse_attn_metadata_op()
            metadata_kwargs = kv_plan.get_dsa_sparse_attn_metadata_kwargs(self.seqused_q.device)
            # Explicit DSpark indices give every query in a draft block the
            # same visible KV set. Plan it as non-causal attention over that
            # set, including when a short context crosses an S2 tile boundary.
            sas_seq_lens = seq_lens
            if dspark_swa:
                query_lens = query_start_loc[1:] - query_start_loc[:-1]
                sas_seq_lens = torch.minimum(seq_lens, query_lens + self.model_config.hf_config.sliding_window)
            sas_metadata = metadata_op(
                **metadata_kwargs,
                num_heads_q=n_local_heads,
                num_heads_kv=1,
                head_dim=self.model_config.get_head_size(),
                cu_seqlens_q=query_start_loc,
                cu_seqlens_ori_kv=cu_seqlens_ori_kv,
                cu_seqlens_cmp_kv=cu_seqlens_cmp_kv,
                seqused_q=self.seqused_q,
                seqused_kv=sas_seq_lens,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_kv=max_seqlen_kv,
                batch_size=len(seq_lens),
                cmp_topk=index_topk if self.compressor_ratio == 4 else 0,
                cmp_ratio=cmp_ratio,
                ori_mask_mode=0 if dspark_swa else 4,
                cmp_mask_mode=3,  # 3:causal
                ori_win_left=ori_win_left,
                ori_win_right=ori_win_right,
                layout_q="TND",
                layout_kv=_dsa_layout_kv(self.vllm_config),
                has_ori_kv=True,
                has_cmp_kv=self.compressor_ratio > 1,
            )
            metadata_cache[key] = sas_metadata

        output = self.sas_metadata_buffer
        if use_specialized_metadata:
            # A single builder can encounter both causal and DSpark groups.
            # Each variant needs its own capture-stable output address.
            if key not in self._sas_variant_buffers:
                self._sas_variant_buffers[key] = torch.empty_like(output)
            output = self._sas_variant_buffers[key]
        output[: self.sas_metadata_buffer_size] = sas_metadata
        if use_specialized_metadata:
            metadata_cache[output_key] = output
        return output

    def build_req_metadata(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        seq_lens_cpu: torch.Tensor | None,
        num_actual_reqs: int | None,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        full_graph_mode: bool = False,
        build_query: bool = True,
        update_cache: bool = True,
        *,
        can_use_rope_cache: bool = True,
        formatted_slot_mapping: torch.Tensor | None = None,
    ) -> AscendDSAReqMetadata:
        req = self._new_req_metadata(common_attn_metadata, num_actual_reqs, cos, sin)
        if build_query:
            limits = self._prepare_query_inputs(
                common_attn_metadata, req, seq_lens_cpu, can_use_rope_cache, full_graph_mode
            )
            self._build_attention_query(common_attn_metadata, req, limits)
        if update_cache:
            self._build_compressed_cache(common_attn_metadata, req, full_graph_mode)
        return req

    def _build_attention_query(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        req: AscendDSAReqMetadata,
        limits: tuple[int, int],
    ) -> None:
        metadata_cache = self.common_ratio_to_sas_metadata
        assert metadata_cache is not None
        assert self.num_actual_tokens is not None
        num_reqs = common_attn_metadata.num_reqs
        num_actual_reqs = req.num_actual_reqs
        query_start_loc, seq_lens = req.query_start_loc, req.seq_lens
        max_seqlen_q, max_seqlen_kv = limits
        has_prefill = self.num_prefills > 0
        layer_name = f"c{self.compressor_ratio}"
        cu_seqlens_ori_kv = None
        cu_seqlens_cmp_kv = None
        dspark_swa_indices = None
        vision_swa_indices = None
        ori_win_left, ori_win_right = self.model_config.hf_config.sliding_window - 1, 0
        if (
            not has_prefill
            and not common_attn_metadata.causal
            and (self.compressor_ratio <= 1 or not is_turboquant(self.vllm_config))
        ):
            # DSpark non-causal parallel drafting: every draft query attends to
            # the trailing context window plus the whole current draft block.
            # Not gated on the SAS metadata cache: the indices depend on the
            # current step's block table / sequence lengths, so they must be
            # rebuilt whenever a DSpark draft step runs.
            assert self.speculative_config is not None
            dspark_swa_indices, _ = self._build_dspark_swa_indices_eager(
                (
                    self.block_table[: self.num_decodes],
                    self.speculative_config.num_speculative_tokens,
                    self.model_config.hf_config.sliding_window,
                    self.storage_block_size,
                    query_start_loc[: self.num_decodes + 1],
                    self.seq_lens[: self.num_decodes],
                    self.num_decode_tokens,
                ),
                buffer=self.dspark_swa_indices_buffer,
            )
            ori_win_left += self.dspark_num_query_per_req()
        # Text-only requests and lightweight metadata fixtures do not carry
        # multimodal document ranges. Treat those as having no vision spans.
        mm_ranges = getattr(common_attn_metadata, "mm_req_doc_ranges", None)
        max_image_tokens = (
            getattr(
                self.model_config.hf_config,
                "vision_max_n_token",
                0,
            )
            if getattr(
                self.model_config.hf_config,
                "vision_n_layers",
                0,
            )
            > 0
            else 0
        )
        if has_prefill and max_image_tokens > 0 and mm_ranges:
            actual_reqs = num_reqs if num_actual_reqs is None else num_actual_reqs
            vision_swa_indices, _ = build_vision_bidirectional_swa_indices(
                block_table=self.block_table[:actual_reqs],
                window_size=self.model_config.hf_config.sliding_window,
                max_image_tokens=max_image_tokens,
                block_size=self.storage_block_size,
                query_start_loc=query_start_loc[: actual_reqs + 1],
                seq_lens=seq_lens[:actual_reqs],
                mm_prefix_ranges=mm_ranges,
                num_tokens=self.num_actual_tokens,
            )
        if not has_prefill:
            cu_seqlens_ori_kv = DeviceOperator.get_dsa_decode_cu_seqlens_ori_kv(
                self.common_ratio_to_sas_metadata,
                "cu_seqlens_ori_kv",
                seq_lens,
                num_reqs,
                self._zero_i32,
                self.cu_seqlens_ori_kv,
            )
            cu_seqlens_cmp_kv = DeviceOperator.get_dsa_decode_cu_seqlens_cmp_kv(self.cu_seqlens_cmp_kv)
        elif has_prefill:
            cu_seqlens_ori_kv = query_start_loc

        def build_sas_metadata() -> torch.Tensor:
            return self._build_sas_metadata(
                metadata_cache=metadata_cache,
                layer_name=layer_name,
                query_start_loc=query_start_loc,
                seq_lens=seq_lens,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_kv=max_seqlen_kv,
                cu_seqlens_ori_kv=cu_seqlens_ori_kv,
                cu_seqlens_cmp_kv=cu_seqlens_cmp_kv,
                ori_win_left=ori_win_left,
                ori_win_right=ori_win_right,
                dspark_swa=dspark_swa_indices is not None,
            )

        if self._device_metadata_enabled:
            self._device_metadata_tasks += (
                DeviceMetadataTask(DeviceMetadataStage.ATTENTION, build_sas_metadata, id(self.sas_metadata_buffer)),
            )
            req.sas_metadata = self.sas_metadata_buffer
        else:
            req.sas_metadata = build_sas_metadata()
        req.cu_cmp_seqlen_list = cu_seqlens_cmp_kv
        req.ori_win_left, req.ori_win_right = ori_win_left, ori_win_right
        req.dspark_swa_indices = dspark_swa_indices
        req.vision_swa_indices = vision_swa_indices

    def _build_compressed_cache(
        self,
        common: AscendCommonAttentionMetadata,
        req: AscendDSAReqMetadata,
        full_graph_mode: bool,
    ) -> None:
        if req.start_pos is None:
            req.start_pos = self._build_start_positions(req)
        if full_graph_mode:
            num_tokens = common.num_input_tokens
            req.num_compressed_tokens = min(num_tokens, num_tokens // self.compressor_ratio + common.num_reqs)
            req.num_actual_reqs = common.num_reqs
        else:
            req.num_compressed_tokens = self._num_compressor_metadata_rows(common.num_reqs)
        req.full_compress_cos, req.full_compress_sin = get_full_cos_and_sin_dsa(f"c{self.compressor_ratio}")
        if self._device_metadata_enabled and self.compressor_metadata_buffers is not None:
            num_compressed_tokens = req.num_compressed_tokens
            assert num_compressed_tokens is not None
            buffers = self.compressor_metadata_buffers
            outputs = (
                buffers[0][:num_compressed_tokens],
                buffers[1][:num_compressed_tokens],
                buffers[2][:num_compressed_tokens],
            )
            group_id = id(buffers[0])
            req.compressor_metadata = outputs
            req.compressor_metadata_group_id = group_id
            self._device_metadata_tasks = (
                DeviceMetadataTask(
                    DeviceMetadataStage.COMPRESSOR,
                    lambda: build_compressor_metadata_out(req, self.compressor_ratio, outputs, self.vllm_config),
                    group_id,
                ),
                *self._device_metadata_tasks,
            )


class AscendDSASWAMetadataBuilder(AscendDSAAttentionMetadataBuilder):
    """SWA: SAS queries and uncompressed KV writes at raw-token slots."""

    def build_req_metadata(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        seq_lens_cpu: torch.Tensor | None,
        num_actual_reqs: int | None,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        full_graph_mode: bool = False,
        build_query: bool = True,
        update_cache: bool = True,
        *,
        can_use_rope_cache: bool = True,
        formatted_slot_mapping: torch.Tensor | None = None,
    ) -> AscendDSAReqMetadata:
        req = self._new_req_metadata(common_attn_metadata, num_actual_reqs, cos, sin)
        if build_query:
            limits = self._prepare_query_inputs(
                common_attn_metadata, req, seq_lens_cpu, can_use_rope_cache, full_graph_mode
            )
            self._build_attention_query(common_attn_metadata, req, limits)
        if update_cache:
            self._prepare_rope(common_attn_metadata, req, can_use_rope_cache, full_graph_mode)
            self._build_swa_cache(common_attn_metadata, req, formatted_slot_mapping)
        return req

    def _build_swa_cache(
        self,
        common: AscendCommonAttentionMetadata,
        req: AscendDSAReqMetadata,
        formatted_slot_mapping: torch.Tensor | None,
    ) -> None:
        # Only SWA writes use the common metadata's raw-token slots.
        num_input_tokens = common.num_input_tokens
        if formatted_slot_mapping is None:
            formatted_slot_mapping = get_dsa_attn_kv_plan(self.vllm_config).format_dsa_slot_mapping(
                common.slot_mapping[:num_input_tokens], self.storage_block_size
            )
        self.slot_mapping[:num_input_tokens].copy_(formatted_slot_mapping[:num_input_tokens])
        req.num_compressed_tokens = self.num_actual_tokens
        req.slot_mapping = self.slot_mapping[: self.num_actual_tokens]


class AscendDSAIndexerMetadataBuilder(AscendDSAAttentionMetadataBuilder):
    """Indexer: QLI query/length metadata and compressor cache writes."""

    _prefill_shard_exchange_eligible = True

    def _prefill_row_shard_policy(self, full_graph_mode: bool) -> IndexerPrefillRowShardPolicy | None:
        # The model's declared opt-in behind the generic per-batch guards:
        # pure-TP prefills only, since PCP/DCP already shard prefill work by
        # context, and FULL graphs capture prefill steps. The workspace
        # reservation at __init__ uses the coarser config-level predicate. A
        # config object that does not expose the parallel sizes (e.g. minimal
        # unit-test fixtures) simply declines.
        parallel_config = getattr(self.vllm_config, "parallel_config", None)
        if parallel_config is None:
            return None
        policy = get_indexer_prefill_row_shard_policy(self.model_config.hf_config.model_type)
        if (
            policy is None
            or self.compressor_ratio != 4
            or get_tensor_model_parallel_world_size() <= 1
            or parallel_config.prefill_context_parallel_size != 1
            or parallel_config.decode_context_parallel_size != 1
            or self.num_prefills <= 0
            or full_graph_mode
        ):
            return None
        return policy

    def _prepare_prefill_row_shard(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        num_actual_reqs: int | None,
        full_graph_mode: bool,
    ) -> AscendDSAPrefillRowShard | None:
        """Plan this rank's contiguous slice of the prefill indexer rows.

        CPU-only work: rebase the decode-plus-local-slice request set into the
        persistent rank-local QLI buffers. A request split across ranks keeps
        only the history visible at its last local row (prefix-visible), which
        is exactly the history those rows score against on the replicated
        path. Any layout surprise falls back to the replicated path.
        """
        policy = self._prefill_row_shard_policy(full_graph_mode)
        if policy is None:
            return None
        metadata_cache = self.common_ratio_to_sas_metadata
        assert metadata_cache is not None
        seq_lens_cpu = metadata_cache.get("seq_lens_cpu")
        if seq_lens_cpu is None:
            seq_lens_cpu = common_attn_metadata._seq_lens_cpu
            if seq_lens_cpu is None:
                seq_lens_cpu = common_attn_metadata.seq_lens_cpu
            if seq_lens_cpu is None:
                seq_lens_cpu = common_attn_metadata.seq_lens.cpu()
            # This planner runs before the query-input builder, whose own
            # fallback would repeat the .cpu() sync; cache like it does.
            metadata_cache["seq_lens_cpu"] = seq_lens_cpu

        num_reqs = common_attn_metadata.num_reqs
        actual_reqs = num_reqs if num_actual_reqs is None else min(num_actual_reqs, num_reqs)
        query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu[: actual_reqs + 1].to(
            dtype=torch.int64, device="cpu"
        )
        query_lens_cpu = query_start_loc_cpu[1:] - query_start_loc_cpu[:-1]
        # Decode requests lead the batch; a layout that does not match the
        # split bookkeeping falls back to the replicated path.
        if self.num_decodes > actual_reqs:
            return None
        num_decode_reqs = self.num_decodes
        num_decode_tokens = int(query_start_loc_cpu[num_decode_reqs].item())
        if num_decode_tokens != self.num_decode_tokens:
            return None
        prefill_query_lens_cpu = query_lens_cpu[num_decode_reqs:]
        prefill_seq_lens_cpu = seq_lens_cpu[num_decode_reqs:actual_reqs].to(dtype=torch.int64, device="cpu")
        if prefill_query_lens_cpu.numel() == 0:
            return None

        tp_size = get_tensor_model_parallel_world_size()
        sizes = balanced_prefill_row_shard(
            prefill_seq_lens_cpu,
            prefill_query_lens_cpu,
            self.compressor_ratio,
            tp_size,
            policy.min_rows_per_rank,
            policy.min_cost,
        )
        if sizes is None:
            return None

        tp_rank = get_tensor_model_parallel_rank()
        prefill_shard_start = sum(sizes[:tp_rank])
        prefill_shard_stop = prefill_shard_start + sizes[tp_rank]
        if not type(self)._prefill_shard_logged_once:
            type(self)._prefill_shard_logged_once = True
            logger.info(
                "DSv4 indexer prefill row sharding engaged: %d prefill rows on TP rank %d/%d, "
                "local slice [%d, %d), per-rank sizes %s",
                int(prefill_query_lens_cpu.sum().item()),
                tp_rank,
                tp_size,
                prefill_shard_start,
                prefill_shard_stop,
                list(sizes),
            )
        prefill_request_starts = query_start_loc_cpu[num_decode_reqs:-1] - num_decode_tokens
        local_starts = (prefill_shard_start - prefill_request_starts).clamp(min=0)
        local_stops = (prefill_shard_stop - prefill_request_starts).clamp(min=0)
        local_starts = torch.minimum(local_starts, prefill_query_lens_cpu)
        local_stops = torch.minimum(local_stops, prefill_query_lens_cpu)
        active = local_stops > local_starts
        local_prefill_query_lens = local_stops[active] - local_starts[active]
        # History visible at each active request's last local row.
        local_prefill_seq_lens_cpu = prefill_seq_lens_cpu[active] - prefill_query_lens_cpu[active] + local_stops[active]
        if int(local_prefill_query_lens.sum().item()) != sizes[tp_rank]:
            return None

        decode_query_lens_cpu = query_lens_cpu[:num_decode_reqs]
        decode_seq_lens_cpu = seq_lens_cpu[:num_decode_reqs].to(dtype=torch.int64, device="cpu")
        local_query_lens = torch.cat((decode_query_lens_cpu, local_prefill_query_lens))
        local_seq_lens_cpu = torch.cat((decode_seq_lens_cpu, local_prefill_seq_lens_cpu))
        local_cu = torch.cat((torch.zeros(1, dtype=torch.int64, device="cpu"), torch.cumsum(local_query_lens, dim=0)))
        num_local_reqs = local_seq_lens_cpu.shape[0]
        qli_cu = self.prefill_shard_cu_seqlens_q[: num_local_reqs + 1]
        qli_cu.copy_(local_cu.to(dtype=torch.int32))
        local_seq_i32 = local_seq_lens_cpu.to(dtype=torch.int32)
        qli_seqused = self.prefill_shard_qli_seqused_k[:num_local_reqs]
        qli_residual = self.prefill_shard_qli_cmp_residual_k[:num_local_reqs]
        # The rebase runs on CPU while these persistent buffers live on NPU;
        # the out= variants refuse cross-device inputs, so compute then copy_.
        qli_seqused.copy_(torch.div(local_seq_i32, 4, rounding_mode="floor"))
        qli_residual.copy_(torch.remainder(local_seq_i32, 4))
        request_indices = torch.cat(
            (
                torch.arange(num_decode_reqs, dtype=torch.int64, device="cpu"),
                torch.nonzero(active, as_tuple=False).flatten() + num_decode_reqs,
            )
        )
        return AscendDSAPrefillRowShard(
            num_decode_tokens=num_decode_tokens,
            start=num_decode_tokens + prefill_shard_start,
            stop=num_decode_tokens + prefill_shard_stop,
            sizes=sizes,
            block_table=self.block_table.index_select(0, request_indices.to(self.block_table.device)),
            qli_cu_seqlens_q=qli_cu,
            qli_seqused_k=qli_seqused,
            qli_cmp_residual_k=qli_residual,
            qli_metadata=self.prefill_shard_qli_metadata_buffer,
            max_seqlen_q=int(local_query_lens.max().item()),
            max_seqlen_kv=int(local_seq_lens_cpu.max().item()),
        )

    def _build_qli_metadata(
        self,
        metadata_cache: dict,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_kv: int,
    ) -> torch.Tensor:
        use_specialized_metadata = self._use_specialized_metadata()
        if use_specialized_metadata and "qli_output" in metadata_cache:
            return metadata_cache["qli_output"][0]
        # Share the tiling output AND its length/residual buffers for this batch.
        seq_lens_i32 = seq_lens
        if seq_lens_i32.dtype != torch.int32:
            seq_lens_i32 = seq_lens_i32.to(torch.int32)
        num_reqs = seq_lens_i32.shape[0]
        qli_seqused_k = self.qli_seqused_k[:num_reqs]
        qli_cmp_residual_k = self.qli_cmp_residual_k[:num_reqs]
        torch.div(seq_lens_i32, 4, rounding_mode="floor", out=qli_seqused_k)
        torch.remainder(seq_lens_i32, 4, out=qli_cmp_residual_k)

        qli_metadata = metadata_cache.get("qli")
        if qli_metadata is None:
            qli_metadata = torch.ops._C_ascend.npu_quant_lightning_indexer_v2_metadata(
                num_heads_q=self.model_config.hf_config.index_n_heads,  # 64
                num_heads_k=1,
                head_dim=self.model_config.hf_config.index_head_dim,  # 128
                topk=self.model_config.hf_config.index_topk,
                quant_mode=DeviceOperator.get_dsa_indexer_quant_mode(),
                cu_seqlens_q=query_start_loc,
                seqused_k=qli_seqused_k,
                cmp_residual_k=qli_cmp_residual_k,
                batch_size=len(seq_lens),
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_kv // 4,
                layout_q="TND",
                layout_k="PA_BBND",
                mask_mode=3,
                cmp_ratio=4,
                device=str(self.seqused_q.device),
            )
            metadata_cache["qli"] = qli_metadata

        self.qli_metadata_buffer[:QLI_METADATA_BUFFER_SIZE] = qli_metadata
        if use_specialized_metadata:
            metadata_cache["qli_output"] = (self.qli_metadata_buffer, qli_seqused_k, qli_cmp_residual_k)
        return self.qli_metadata_buffer

    def build_req_metadata(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        seq_lens_cpu: torch.Tensor | None,
        num_actual_reqs: int | None,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        full_graph_mode: bool = False,
        build_query: bool = True,
        update_cache: bool = True,
        *,
        can_use_rope_cache: bool = True,
        formatted_slot_mapping: torch.Tensor | None = None,
    ) -> AscendDSAReqMetadata:
        req = self._new_req_metadata(common_attn_metadata, num_actual_reqs, cos, sin)
        if build_query:
            limits = self._prepare_query_inputs(
                common_attn_metadata, req, seq_lens_cpu, can_use_rope_cache, full_graph_mode
            )
            self._build_indexer_query(req, limits)
        if update_cache:
            self._build_compressed_cache(common_attn_metadata, req, full_graph_mode)
        return req

    def _build_indexer_query(self, req: AscendDSAReqMetadata, limits: tuple[int, int]) -> None:
        metadata_cache = self.common_ratio_to_sas_metadata
        assert metadata_cache is not None
        max_seqlen_q, max_seqlen_kv = limits

        def build_qli_metadata() -> torch.Tensor:
            return self._build_qli_metadata(
                metadata_cache=metadata_cache,
                query_start_loc=req.query_start_loc,
                seq_lens=req.seq_lens,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_kv=max_seqlen_kv,
            )

        if self._device_metadata_enabled:
            self._device_metadata_tasks = (
                DeviceMetadataTask(DeviceMetadataStage.INDEXER, build_qli_metadata, id(self.qli_metadata_buffer)),
                *self._device_metadata_tasks,
            )
            req.qli_metadata = self.qli_metadata_buffer
        else:
            req.qli_metadata = build_qli_metadata()
        req.qli_cu_seqlens_q = req.query_start_loc
        if self._use_specialized_metadata():
            _, req.qli_seqused_k, req.qli_cmp_residual_k = metadata_cache["qli_output"]
        else:
            num_reqs = req.seq_lens.shape[0]
            req.qli_seqused_k = self.qli_seqused_k[:num_reqs]
            req.qli_cmp_residual_k = self.qli_cmp_residual_k[:num_reqs]
        # Rank-local QLI metadata for the prefill row shard, planned in
        # build(); registered as a second deferred task keyed by its own
        # buffer so the sharded select_topk waits on exactly this build.
        # Builders exercised without __init__/build() (unit fixtures create
        # them via __new__) read a missing attribute as "no shard planned".
        shard = getattr(self, "_prefill_row_shard", None)
        req.prefill_row_shard = shard
        if shard is not None:

            def build_shard_qli_metadata() -> torch.Tensor:
                qli_metadata = torch.ops._C_ascend.npu_quant_lightning_indexer_v2_metadata(
                    num_heads_q=self.model_config.hf_config.index_n_heads,
                    num_heads_k=1,
                    head_dim=self.model_config.hf_config.index_head_dim,
                    topk=self.model_config.hf_config.index_topk,
                    quant_mode=DeviceOperator.get_dsa_indexer_quant_mode(),
                    cu_seqlens_q=shard.qli_cu_seqlens_q,
                    seqused_k=shard.qli_seqused_k,
                    cmp_residual_k=shard.qli_cmp_residual_k,
                    batch_size=shard.qli_seqused_k.shape[0],
                    max_seqlen_q=shard.max_seqlen_q,
                    max_seqlen_k=shard.max_seqlen_kv // 4,
                    layout_q="TND",
                    layout_k="PA_BBND",
                    mask_mode=3,
                    cmp_ratio=4,
                    device=str(self.seqused_q.device),
                )
                self.prefill_shard_qli_metadata_buffer[:QLI_METADATA_BUFFER_SIZE] = qli_metadata
                return self.prefill_shard_qli_metadata_buffer

            if self._device_metadata_enabled:
                self._device_metadata_tasks = (
                    DeviceMetadataTask(
                        DeviceMetadataStage.INDEXER,
                        build_shard_qli_metadata,
                        id(self.prefill_shard_qli_metadata_buffer),
                    ),
                    *self._device_metadata_tasks,
                )
            else:
                build_shard_qli_metadata()


class AscendDSAImpl(AttentionImplBase[Any]):
    """
    NOTE: Please read the comment at the top of the file before trying to
    understand this class
    """

    enable_pcp_o_proj_weight_sharding = False

    _oproj_send_buf: torch.Tensor
    turboquant: TurboQuantLatent | None = None
    _tq_kv_plan: DsaAttnKvPlan | None = None

    def get_kv_plan(self) -> DsaAttnKvPlan:
        # Only TQ modules cache their fixed execution plan. Other cache modes
        # retain the baseline planner and operator selection on every call.
        if self.turboquant is None:
            return get_dsa_attn_kv_plan(self.vllm_config, self.compress_ratio)
        if self._tq_kv_plan is None:
            self._tq_kv_plan = get_dsa_attn_kv_plan(self.vllm_config, self.compress_ratio)
        return self._tq_kv_plan

    def __init__(
        self,
        n_heads: int,
        scale: float,
        n_local_heads: int,
        q_lora_rank: int,
        o_lora_rank: int,
        head_dim: int,
        rope_head_dim: int | None,
        nope_head_dim: int,
        n_groups: int,
        n_local_groups: int,
        window_size: int,
        compress_ratio: int,
        **kwargs,
    ):
        self.vllm_config = kwargs["vllm_config"]
        self._oproj_buffer_pool = OProjBufferPool()
        self.num_heads = n_heads
        self.n_local_heads = n_local_heads
        self.scale = scale
        self.o_lora_rank = o_lora_rank
        self.nope_head_dim = nope_head_dim
        self.rope_head_dim = rope_head_dim
        self.head_dim = head_dim
        self.n_group = n_groups
        self.n_local_groups = n_local_groups
        self.window_size = window_size
        self.q_lora_rank = q_lora_rank
        self.compress_ratio = compress_ratio
        self.turboquant = (
            TurboQuantLatent(legacy_hadamard=True) if is_turboquant(self.vllm_config) and compress_ratio == 4 else None
        )
        self.softmax_scale = self.head_dim**-0.5
        self.support_fp8_attention = get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION)

        # MLA Args
        self.wq_a = kwargs["wq_a"]
        self.wq_b = kwargs["wq_b"]
        self.wkv = kwargs["wkv"]
        self.q_norm = kwargs["q_norm"]
        self.q_norm_without_weight = kwargs["q_norm_without_weight"]
        self.kv_norm = kwargs["kv_norm"]

        # CV wrapper: split wq_a/wkv/wq_b into quantize(Vector) + matmul(Cube)
        self.cv_wq_a = CVLinearWrapper(self.wq_a)
        self.cv_wkv = CVLinearWrapper(self.wkv)
        self.cv_wq_b = CVLinearWrapper(self.wq_b)

        self.indexer = kwargs.get("indexer")
        self.compressor = kwargs.get("compressor")
        self.swa_cache_layer = kwargs.get("swa_cache_layer")
        assert self.swa_cache_layer is not None

        self.wo_a = kwargs["wo_a"]
        self.wo_b = kwargs["wo_b"]

        self.eps = kwargs["eps"]

        self.attn_sink = kwargs["attn_sink"]

        ascend_config = get_ascend_config()
        self.multistream_dsv4_dsa_overlap = ascend_config.multistream_dsv4_dsa_overlap

    def _write_kv_cache(self, cache, kv, slot_mapping, *, quantize: bool):
        if self.turboquant is not None:
            if kv is None or kv.shape[0] == 0:
                return
            if quantize:
                if cache.dtype != torch.uint8:
                    raise TypeError(f"TurboQuant C4 cache must use torch.uint8, got {cache.dtype}")
                kv = self.turboquant.compress(kv)
                # A2/A3 scatter update dispatches packed bytes through INT8.
                cache, kv = cache.view(torch.int8), kv.view(torch.int8)
            else:
                if cache.dtype != kv.dtype:
                    raise TypeError(f"TurboQuant SWA cache dtype {cache.dtype} does not match KV dtype {kv.dtype}")
                # The mixed attention query is rotated as well. Keep the BF16
                # SWA cache in that basis without applying C4 quantization.
                kv = self.turboquant.forward(kv)
            write_dsa_cache(cache, kv, slot_mapping)
            return
        get_dsa_attn_kv_plan(self.vllm_config).dsa_kv_compress_scatter(cache, kv, slot_mapping)

    def _get_layer_metadata(
        self,
        attn_layer_name: str,
        attn_metadata: DSAMetadataDict,
    ) -> AscendDSALayerMetadata:
        assert self.swa_cache_layer is not None
        swa_metadata = attn_metadata[self.swa_cache_layer.prefix]
        attention_metadata = None
        compressor_metadata = None
        indexer_metadata = None

        if self.compress_ratio > 1:
            assert self.compressor is not None
            attention_metadata = attn_metadata[attn_layer_name]
            compressor_metadata = AscendCompressorMetadata(
                cache=attention_metadata,
                state=attn_metadata[self.compressor.state_cache.prefix],
            )
            if self.compress_ratio == 4:
                assert self.indexer is not None
                assert self.indexer.compressor is not None
                indexer_cache_metadata = attn_metadata[self.indexer.k_cache.prefix]
                indexer_metadata = AscendIndexerMetadata(
                    compressor=AscendCompressorMetadata(
                        cache=indexer_cache_metadata,
                        state=attn_metadata[self.indexer.compressor.state_cache.prefix],
                    ),
                )

        return AscendDSALayerMetadata(
            attention=attention_metadata,
            swa=swa_metadata,
            compressor=compressor_metadata,
            indexer=indexer_metadata,
        )

    @staticmethod
    def update_graph_params(
        update_stream,
        forward_context,
        num_tokens,
        vllm_config=None,
        speculative_config=None,
        draft_attn_metadatas=None,
    ):
        # dsa does not need to update graph params
        pass

    def process_weights_after_loading(self, act_dtype: torch.dtype):
        # Attention impls are not walked by vllm's process_weights_after_loading
        # dispatcher (only LinearMethodBase subclasses are). The owning model
        # reserves OTP storage during construction, before KV memory profiling.
        pass

    def _wo_a_bmm(self, o_proj_input: torch.Tensor) -> torch.Tensor:
        """Project grouped activations with FP8 or BF16, preserving the 3D layout."""
        if self.support_fp8_attention and _has_weight_scale(self.wo_a):
            o_proj_input, act_scale = torch_npu.npu_dynamic_mx_quant(o_proj_input, dst_type=torch.float8_e4m3fn)
            return torch_npu.npu_transpose_quant_batchmatmul(
                o_proj_input,
                self.wo_a.weight,
                dtype=torch.bfloat16,
                bias=None,
                group_sizes=(0, 0, 32),
                x1_scale=act_scale.view(torch.float8_e8m0fnu),
                x2_scale=self.wo_a.weight_scale.view(torch.float8_e8m0fnu),
                perm_x1=(1, 0, 2),
                perm_x2=(0, 1, 2),
                perm_y=(1, 0, 2),
            )
        if (
            self.n_local_groups == 1
            and not _has_weight_scale(self.wo_a)
            and o_proj_input.shape[0] <= _WO_A_SMALL_M_LIMIT
        ):
            # Single local group (TP >= o_groups): the grouped transpose matmul
            # degenerates to a plain linear, but npu_transpose_batchmatmul pays
            # a ~2x fixed kernel cost at small batch sizes (M << N), where its
            # kernel selection dominates. Run the plain 2D matmul on the same
            # 3D ND weight — it is [1, K, N] contiguous, so view(K, N) is free.
            # Batches above _WO_A_SMALL_M_LIMIT keep the original kernel: in
            # the compute-bound regime the transpose kernel wins again
            # (measured ~10% at prefill-sized M).
            # The weight_scale check keeps quantized wo_a (layout owned by the
            # quantization path) on the original transpose path when fp8
            # attention is not applicable.
            num_tokens, group_hidden = o_proj_input.shape[0], o_proj_input.shape[2]
            return torch.matmul(
                o_proj_input.view(num_tokens, group_hidden),
                self.wo_a.weight.view(group_hidden, -1),
            ).unsqueeze(1)
        return torch_npu.npu_transpose_batchmatmul(
            o_proj_input,
            self.wo_a.weight,
            bias=None,
            scale=None,
            perm_x1=(1, 0, 2),
            perm_x2=(0, 1, 2),
            perm_y=(1, 0, 2),
            batch_split_factor=1,
        )

    def reserve_oproj_buffers(self, device: torch.device, dtype: torch.dtype) -> None:
        """Reserve graph-stable OTP storage before KV cache capacity is measured."""
        if not oproj_tp_enable():
            return
        if not hasattr(self, "_oproj_buffer_pool"):
            self._oproj_buffer_pool = OProjBufferPool()
        oproj_tp_size = get_otp_group().world_size
        if self.n_local_groups % oproj_tp_size != 0:
            raise ValueError(
                f"n_local_groups={self.n_local_groups} must be divisible by oproj_tensor_parallel_size={oproj_tp_size}"
            )
        # Decode is graph-bound when OTP is enabled. Profiling may use a larger
        # scheduler budget, but it only needs to exercise this decode capacity.
        exchange_num_tokens = get_potential_max_tokens()
        group_hidden_dim = self.n_local_heads * self.head_dim // self.n_local_groups
        buf_shape = (
            oproj_tp_size,
            exchange_num_tokens,
            self.n_local_groups // oproj_tp_size,
            group_hidden_dim,
        )
        self._oproj_send_buf, self._oproj_recv_buf = self._oproj_buffer_pool.get_exchange(buf_shape, dtype, device)
        self._oproj_rs_out_buf = self._oproj_buffer_pool.get_reduce_scatter(
            (exchange_num_tokens, self.wo_b.output_size), dtype, device
        )

    @staticmethod
    def _can_bypass_module_call(layer: Any) -> bool:
        """Return whether calling ``layer.custom_op.apply_into`` directly preserves module semantics."""
        if not isinstance(layer, nn.Module):
            return True
        module = nn.modules.module
        return not (
            layer._forward_hooks
            or layer._forward_pre_hooks
            or layer._backward_hooks
            or layer._backward_pre_hooks
            or module._global_forward_hooks
            or module._global_forward_pre_hooks
            or module._global_backward_hooks
            or module._global_backward_pre_hooks
            or "forward" in vars(layer)
            or getattr(layer, "_compiled_call_impl", None) is not None
        )

    def _forward_o_proj(self, o_proj_input: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        num_tokens = o_proj_input.shape[0]
        group_hidden_dim = o_proj_input.shape[1] * o_proj_input.shape[2] // self.n_local_groups
        o_proj_input = o_proj_input.view(num_tokens, self.n_local_groups, group_hidden_dim)
        if oproj_tp_enable():
            oproj_group = get_otp_group()
            oproj_tp_size = oproj_group.world_size
            if self.n_local_groups % oproj_tp_size != 0:
                raise ValueError(
                    "n_local_groups must be divisible by "
                    f"oproj_tensor_parallel_size, got {self.n_local_groups} "
                    f"and {oproj_tp_size}."
                )

            groups_per_rank = self.n_local_groups // oproj_tp_size

            o_proj_input = o_proj_input.view(num_tokens, oproj_tp_size, groups_per_rank, group_hidden_dim)
            # Pad to a static exchange size so the all_to_all / reduce_scatter
            # shapes stay identical across ACL graph buckets. potential_max_tokens
            # already covers the largest decode batch; a larger scheduler budget
            # would only pad every decode step, so the guard below rejects it.
            exchange_num_tokens = get_potential_max_tokens()
            if exchange_num_tokens < num_tokens:
                scheduler_config = self.vllm_config.scheduler_config
                raise ValueError(
                    f"oproj static exchange capacity ({exchange_num_tokens}) must cover "
                    f"local tokens ({num_tokens}). Fine-grained oproj TP requires "
                    "capacity >= the largest decode graph bucket. Please raise "
                    "max_cudagraph_capture_size or the largest "
                    "cudagraph_capture_sizes entry "
                    f"(currently max_num_seqs={scheduler_config.max_num_seqs})."
                )
            # Model construction reserves these buffers before KV profiling.
            # Keep the lazy fallback for standalone attention implementations.
            if not hasattr(self, "_oproj_send_buf"):
                buf_shape = (oproj_tp_size, exchange_num_tokens, groups_per_rank, group_hidden_dim)
                pool = getattr(self, "_oproj_buffer_pool", None)
                if pool is None:
                    pool = self._oproj_buffer_pool = OProjBufferPool()
                self._oproj_send_buf, self._oproj_recv_buf = pool.get_exchange(
                    buf_shape, o_proj_input.dtype, o_proj_input.device
                )
            send = self._oproj_send_buf
            recv = self._oproj_recv_buf
            # In-place fill into the address-stable buffer: zero the padding
            # tail, then copy the real tokens.
            send.zero_()
            send[:, :num_tokens].copy_(o_proj_input.transpose(1, 0))
            dist.all_to_all_single(recv.view(-1), send.view(-1), group=oproj_group.device_group)
            o_proj_input = recv.view(oproj_tp_size * exchange_num_tokens, groups_per_rank, group_hidden_dim)
            # Quantization stays after all-to-all; communication buffers keep their input dtype.
            o_proj_input = self._wo_a_bmm(o_proj_input)
            o_proj_input = o_proj_input.reshape(oproj_tp_size * exchange_num_tokens, -1)
            o_proj_output = self.wo_b(o_proj_input)
            # reduce_scatter via a raw dist collective into an address-stable
            # static buffer. oproj_group.reduce_scatter is a list-based wrapper
            # that allocates per call, which desyncs the HCCL operator recorded
            # at capture during ACL graph replay — the same reason all_to_all
            # and the embedding TP path use raw dist + static buffers.
            if not hasattr(self, "_oproj_rs_out_buf"):
                self._oproj_rs_out_buf = self._oproj_buffer_pool.get_reduce_scatter(
                    (exchange_num_tokens, o_proj_output.shape[-1]), o_proj_output.dtype, o_proj_output.device
                )
            dist.reduce_scatter_tensor(self._oproj_rs_out_buf, o_proj_output, group=oproj_group.device_group)
            output[...] = self._oproj_rs_out_buf[:num_tokens]
        else:
            o_proj_input = self._wo_a_bmm(o_proj_input)
            o_proj_input = o_proj_input.reshape(num_tokens, -1)
            custom_op = getattr(self.wo_b, "custom_op", None)
            if custom_op is not None and hasattr(custom_op, "apply_into") and self._can_bypass_module_call(self.wo_b):
                custom_op.apply_into(o_proj_input, output)
            else:
                output[...] = self.wo_b(o_proj_input)
        return output

    def _prepare_caches_and_query(self, layer_name, hidden_states, kv_cache, attn_metadata, layer_metadata):
        """Prepare caches and optionally return invocation-local Q intermediates."""
        return False, None

    def _get_o_proj_input_shape(
        self,
        attn_metadata: DSAMetadataDict | None,
    ) -> tuple[int, int, int]:
        return (
            _EXTRA_CTX.num_tokens,
            self.n_local_heads,
            self.head_dim,
        )

    def forward(
        self,
        layer_name,
        hidden_states: torch.Tensor,  # query in unified attn
        kv_cache: tuple[torch.Tensor, ...] | None,
        attn_metadata: DSAMetadataDict | None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert output is not None, "Output tensor must be provided."
        output_padded = output
        if self.turboquant is not None:
            self.turboquant._initialize(hidden_states.device)
        o_proj_input_shape = self._get_o_proj_input_shape(attn_metadata)
        if attn_metadata is None:
            # Profiling uses the full scheduler batch for other operators, but
            # OTP only runs on decode graphs. Exercise its largest decode shape
            # so the collective and projection scratch are accounted for.
            if oproj_tp_enable():
                capacity = (
                    self._oproj_send_buf.shape[1] if hasattr(self, "_oproj_send_buf") else get_potential_max_tokens()
                )
                profile_tokens = min(o_proj_input_shape[0], capacity)
                output.zero_()
                o_proj_input = hidden_states.new_zeros((profile_tokens, *o_proj_input_shape[1:]))
                self._forward_o_proj(o_proj_input, output[:profile_tokens])
            elif self.enable_pcp_o_proj_weight_sharding:
                o_proj_input = hidden_states.new_zeros(o_proj_input_shape)
                self._forward_o_proj(o_proj_input, output)
            else:
                output.fill_(0)
            return output
        layer_metadata = self._get_layer_metadata(layer_name, attn_metadata)
        common_attn_metadata = layer_metadata.attention
        save_layer_name = layer_name
        if common_attn_metadata is None:
            common_attn_metadata = layer_metadata.swa
            if self.swa_cache_layer is not None:
                # Push needs the registered SWA cache name to submit the write
                # before a rotating slot is reused.
                save_layer_name = get_swa_save_layer_name(layer_name, self.swa_cache_layer.prefix)
        actual_tokens = common_attn_metadata.num_actual_tokens

        o_proj_input = hidden_states.new_zeros(o_proj_input_shape)
        assert kv_cache is not None, "kv_cache tensor tuple must be provided."
        wait_for_kv_layer_from_connector(layer_name)
        cache_is_prepared, prepared_query = self._prepare_caches_and_query(
            layer_name,
            hidden_states,
            kv_cache,
            attn_metadata,
            layer_metadata,
        )
        if actual_tokens == 0:
            output.zero_()
            if oproj_tp_enable():
                # Other OTP ranks may have active tokens and enter these
                # collectives. Keep the empty rank in the same communication
                # sequence using its already-zeroed projection input.
                self._forward_o_proj(o_proj_input, output)
            notify_kv_cache_written(layer_name)
            with attention_transfer_window():
                pass
            maybe_save_kv_layer_to_connector(save_layer_name, list(kv_cache))
            return output

        req_metadata = _require_req_metadata(common_attn_metadata)
        o_proj_input[:actual_tokens] = self._forward_attention(
            layer_name,
            hidden_states[:actual_tokens],
            kv_cache,
            layer_metadata,
            cache_is_prepared,
            prepared_query=prepared_query,
        )
        cos = req_metadata.cos[layer_name]
        sin = req_metadata.sin[layer_name]

        negate_sin = get_current_hardware_profile().supports(HardwareCapability.INPLACE_PARTIAL_ROTARY_MUL_NEGATE_SIN)
        sin_arg = sin[:actual_tokens] if negate_sin else -sin[:actual_tokens]
        torch.ops._C_ascend.inplace_partial_rotary_mul(
            o_proj_input[:actual_tokens].unsqueeze(1),
            cos[:actual_tokens],
            sin_arg,
            rotary_mode="interleave",
            partial_slice=[self.nope_head_dim, self.head_dim],
            negate_sin=negate_sin,
        )

        # o
        self._forward_o_proj(o_proj_input, output)
        maybe_save_kv_layer_to_connector(save_layer_name, list(kv_cache))

        return output_padded

    def _mla_prolog_single_stream(
        self,
        hidden_states,
        cos,
        sin,
        swa_kv_cache,
        slot_mapping,
        write_swa_cache=True,
    ):
        """Run the MLA prolog on the current stream."""
        share_hs_quant = _is_w8a8_dynamic(self.wq_a) and _is_w8a8_dynamic(self.wkv)
        if share_hs_quant:
            hs_int8, hs_pertoken_scale = torch_npu.npu_dynamic_quant(hidden_states)
            q_a = torch_npu.npu_quant_matmul(
                hs_int8,
                self.wq_a.weight,
                self.wq_a.weight_scale,
                pertoken_scale=hs_pertoken_scale,
                bias=self.wq_a.bias,
                output_dtype=hidden_states.dtype,
            )
        else:
            q_a = self.wq_a(hidden_states)

        # q
        if _is_w8a8_dynamic(self.wq_b):
            qr, qr_pertoken_scale = torch.ops._C_ascend.npu_rms_norm_dynamic_quant(
                q_a, self.q_norm.weight, epsilon=self.eps
            )
            q = torch_npu.npu_quant_matmul(
                qr,
                self.wq_b.weight,
                self.wq_b.weight_scale,
                pertoken_scale=qr_pertoken_scale,
                bias=self.wq_b.bias,
                output_dtype=hidden_states.dtype,
            ).unflatten(-1, (self.n_local_heads, self.head_dim))
        else:
            qr = self.q_norm(q_a)
            q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.head_dim))
            qr_pertoken_scale = None
        q = DeviceOperator.apply_dsa_q_rms(q, self.eps, self.q_norm_without_weight)

        torch.ops._C_ascend.inplace_partial_rotary_mul(
            q.unsqueeze(1),
            cos,
            sin,
            rotary_mode="interleave",
            partial_slice=[self.nope_head_dim, self.head_dim],
        )

        # win kv & tok_dis
        if write_swa_cache:
            if share_hs_quant:
                kv = torch_npu.npu_quant_matmul(
                    hs_int8,
                    self.wkv.weight,
                    self.wkv.weight_scale,
                    pertoken_scale=hs_pertoken_scale,
                    bias=self.wkv.bias,
                    output_dtype=hidden_states.dtype,
                )
            else:
                kv = self.wkv(hidden_states)
            kv = self.kv_norm(kv)
            assert self.rope_head_dim is not None
            kv = kv.view(-1, 1, self.nope_head_dim + self.rope_head_dim)

            torch.ops._C_ascend.inplace_partial_rotary_mul(
                kv.unsqueeze(1),
                cos,
                sin,
                rotary_mode="interleave",
                partial_slice=[self.nope_head_dim, self.head_dim],
            )

            # swa exec kv
            self._write_kv_cache(
                swa_kv_cache,
                kv,
                slot_mapping,
                quantize=False,
            )

        return q, qr, qr_pertoken_scale

    def _mla_prolog_multistream(
        self,
        hidden_states,
        cos,
        sin,
        swa_kv_cache,
        slot_mapping,
        is_prefill=False,
        tail_overlap_fn: Callable[[], CompressorForwardOutput] | None = None,
    ):
        """3-block multi-stream: 3-stage CV parallel + serial tail

        Block partition (V: Vector, C: Cube, AIV: AI Vector):
          Part1: q_quant[V] -> q_a_down[C]  ||  kv_quant[V]
          Part2: q_norm[V] + q_b_quant[V]  ||  kv_matmul[C]
          Part3: q_b_matmul[C]             ||  kv_norm[V] + rope[V] + scatter[AIV]
          Tail:  q_rms[V] + rope[V]  ||  optional compressor metadata + compressor

        Each stream's data is self-contained; no cross-stream sync is needed between blocks.
        Only the tail wait_stream ensures scatter is complete.
        """
        main_stream = torch.npu.current_stream()
        aux_stream = dsv4_dsa_overlap_stream()

        is_w8a8 = _is_w8a8_dynamic(self.wq_b)

        # Part1: q_quant[V] -> q_a_down[C]  ||  kv_quant[V]
        # When wq_a and wkv have the same quant_method and the same
        # communication status, their quantize() outputs are equivalent.
        # Share the result instead of calling quantize() twice on the same input.
        # - W8A8 no-comm: saves one npu_dynamic_quant (full-tensor read + absmax).
        # - MXFP8 no-comm: saves one npu_dynamic_mx_quant (full-tensor read +
        #   per-group scale).
        # - W4A8 no-comm: saves one no-op pass-through (kernel launch + ref).
        # - TP comm: both return (hidden_states, None); shareable when custom_op
        #   types match (same communication path).
        share_quant = (
            type(self.cv_wq_a._quant_method) is type(self.cv_wkv._quant_method)
            and self.cv_wq_a._has_communication == self.cv_wkv._has_communication
        )
        e_kv_quant_done = None
        if share_quant:
            q_quant, q_pertoken_scale = self.cv_wq_a.quantize(hidden_states)
            kv_quant, kv_pertoken_scale = q_quant, q_pertoken_scale
        else:
            q_quant, q_pertoken_scale = self.cv_wq_a.quantize(hidden_states)
            e_q_quant_done = main_stream.record_event()
            # Fork from the capturing stream so torch-npu tracks auxiliary
            # allocations in the graph pool on replay.
            aux_stream.wait_event(e_q_quant_done)
            with npu_stream_switch(aux_stream, enabled=True):
                kv_quant, kv_pertoken_scale = self.cv_wkv.quantize(hidden_states)
                e_kv_quant_done = torch.npu.current_stream().record_event()

        wq_a_result = self.cv_wq_a.matmul(q_quant, q_pertoken_scale)

        # Part2: q_norm[V] + q_b_quant[V]  ||  kv_matmul[C]
        e_part2_start = main_stream.record_event()
        if e_kv_quant_done is not None:
            main_stream.wait_event(e_kv_quant_done)

        aux_stream.wait_event(e_part2_start)
        with npu_stream_switch(aux_stream, enabled=True):
            kv = self.cv_wkv.matmul(kv_quant, kv_pertoken_scale)
            e_kv_matmul_done = torch.npu.current_stream().record_event()

        if is_prefill:
            qr = self.q_norm(wq_a_result)
            q_b_quant, q_b_scale = self.cv_wq_b.quantize(qr)
            qr_pertoken_scale = None
        elif is_w8a8:
            qr, qr_pertoken_scale = torch.ops._C_ascend.npu_rms_norm_dynamic_quant(
                wq_a_result, self.q_norm.weight, epsilon=self.eps
            )
            q_b_quant, q_b_scale = qr, qr_pertoken_scale
        else:
            # MXFP8: the split-out quantize() (Vector) overlaps with kv_matmul
            # (Cube) in Part2, and the pair is returned for the Indexer to
            # reuse. Non-splittable schemes (W4A8, bf16) keep the pass-through
            # (scale stays None).
            q_b_quant, q_b_scale = self.cv_wq_b.quantize(self.q_norm(wq_a_result))
            qr, qr_pertoken_scale = q_b_quant, q_b_scale

        # Part3: q_b_matmul[C]  ||  kv_norm[V] + rope[V] + scatter[AIV]
        e_part3_start = main_stream.record_event()
        # kv_matmul and q_b_matmul are both Cube ops. Ensure kv_matmul (launched on
        # aux_stream) completes before q_b_matmul starts so they do not contend for
        # the Cube units. kv_norm (Vector) follows kv_matmul on aux_stream and is
        # unaffected as it overlaps with q_b_matmul.
        main_stream.wait_event(e_kv_matmul_done)

        aux_stream.wait_event(e_part3_start)
        with npu_stream_switch(aux_stream, enabled=True):
            kv = self.kv_norm(kv)
            assert self.rope_head_dim is not None
            kv = kv.view(-1, 1, self.nope_head_dim + self.rope_head_dim)
            torch.ops._C_ascend.inplace_partial_rotary_mul(
                kv.unsqueeze(1),
                cos,
                sin,
                rotary_mode="interleave",
                partial_slice=[self.nope_head_dim, self.head_dim],
            )
            self._write_kv_cache(swa_kv_cache, kv, slot_mapping, quantize=False)

        if is_prefill:
            q = self.cv_wq_b.matmul(q_b_quant, q_b_scale).unflatten(-1, (self.n_local_heads, self.head_dim))
        elif is_w8a8:
            q = torch_npu.npu_quant_matmul(
                q_b_quant,
                self.wq_b.weight,
                self.wq_b.weight_scale,
                pertoken_scale=q_b_scale,
                bias=self.wq_b.bias,
                output_dtype=hidden_states.dtype,
            ).unflatten(-1, (self.n_local_heads, self.head_dim))
        else:
            q = self.cv_wq_b.matmul(q_b_quant, q_b_scale).unflatten(-1, (self.n_local_heads, self.head_dim))

        # Join the Q and SWA-KV branches, then reuse the auxiliary stream for
        # independent tail work while q_rms[V] + rope[V] run on the main stream.
        main_stream.wait_stream(aux_stream)

        tail_overlap_output: CompressorOverlapOutput | None = None
        if tail_overlap_fn is not None:
            e_tail_start = main_stream.record_event()
            aux_stream.wait_event(e_tail_start)
            with npu_stream_switch(aux_stream, enabled=True):
                overlap_result = tail_overlap_fn()
                e_tail_overlap_done = torch.npu.current_stream().record_event()
            tail_overlap_output = overlap_result, e_tail_overlap_done

        q = DeviceOperator.apply_dsa_q_rms(q, self.eps, self.q_norm_without_weight)
        torch.ops._C_ascend.inplace_partial_rotary_mul(
            q.unsqueeze(1),
            cos,
            sin,
            rotary_mode="interleave",
            partial_slice=[self.nope_head_dim, self.head_dim],
        )

        return q, qr, qr_pertoken_scale, tail_overlap_output

    def _maybe_update_compressed_caches_and_select_topk(
        self,
        layer_name: str,
        hidden_states: torch.Tensor,
        qr: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        layer_metadata: AscendDSALayerMetadata,
        qr_pertoken_scale: torch.Tensor | None,
        compress_kv_cache: torch.Tensor,
        state_cache: torch.Tensor,
        compressor_overlap_output: CompressorOverlapOutput | None = None,
        write_cache: bool = True,
    ) -> torch.Tensor | None:
        """Update compressed caches and return Indexer top-k indices."""
        compressor = self.compressor
        assert compressor is not None
        assert layer_metadata.compressor is not None

        if self.compress_ratio == 4:
            assert self.indexer is not None
            assert layer_metadata.indexer is not None

            def compute_attention_compressed_kv() -> tuple[torch.Tensor, torch.Tensor]:
                if compressor_overlap_output is not None:
                    overlap_result, compressor_done = compressor_overlap_output
                    torch.npu.current_stream().wait_event(compressor_done)
                    return overlap_result
                return compressor(
                    hidden_states=hidden_states,
                    state_cache=state_cache,
                    metadata=layer_metadata.compressor,
                )

            def scatter_attention_compressed_kv(
                compressed_kv: torch.Tensor,
                compress_slot_mapping: torch.Tensor,
            ) -> None:
                if compressed_kv.shape[0] > 0:
                    self._write_kv_cache(
                        compress_kv_cache,
                        compressed_kv,
                        compress_slot_mapping,
                        quantize=True,
                    )

            overlap_plan = IndexerOverlapPlan(
                compute_attention_compressed_kv=compute_attention_compressed_kv,
                scatter_attention_compressed_kv=scatter_attention_compressed_kv,
                aux_stream=dsv4_dsa_overlap_stream() if self.multistream_dsv4_dsa_overlap else None,
            )
            return self.indexer(
                hidden_states=hidden_states,
                qr=qr,
                kv_cache=kv_cache,
                metadata=layer_metadata.indexer,
                overlap_plan=overlap_plan,
                layer_name=layer_name,
                qr_pertoken_scale=qr_pertoken_scale,
                write_cache=write_cache,
            )

        if not write_cache:
            return None
        if compressor_overlap_output is not None:
            (compressed_kv, compress_slot_mapping), compressor_done = compressor_overlap_output
            torch.npu.current_stream().wait_event(compressor_done)
        else:
            compressed_kv, compress_slot_mapping = compressor(
                hidden_states=hidden_states,
                state_cache=state_cache,
                metadata=layer_metadata.compressor,
            )
        if compressed_kv.shape[0] > 0:
            self._write_kv_cache(
                compress_kv_cache,
                compressed_kv,
                compress_slot_mapping,
                quantize=True,
            )
        return None

    def _forward_attention(
        self,
        layer_name,
        hidden_states: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        layer_metadata: AscendDSALayerMetadata,
        cache_is_prepared: bool = False,
        prepared_query: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
    ) -> torch.Tensor:
        # DSA PCP sets cache_is_prepared after global cache updates and forces
        # single-stream attention because there is no local KV update to overlap.
        if cache_is_prepared and self.multistream_dsv4_dsa_overlap:
            raise RuntimeError("Prepared DSA caches require single-stream attention.")

        (
            compress_kv_cache,
            swa_kv_cache,
            state_cache,
            _,
            _,
            _,
        ) = DeviceOperator.unpack_dsa_forward_kv_cache(kv_cache, self.compress_ratio)

        common_attn_metadata = layer_metadata.attention
        if common_attn_metadata is None:
            common_attn_metadata = layer_metadata.swa
        swa_metadata = layer_metadata.swa

        common_metadata = _require_req_metadata(common_attn_metadata)
        swa_req_metadata = _require_req_metadata(swa_metadata)
        has_prefill = common_attn_metadata.num_prefills > 0
        num_tokens = hidden_states.shape[0]
        cos = common_metadata.cos[layer_name][:num_tokens]
        sin = common_metadata.sin[layer_name][:num_tokens]
        actual_seq_lengths_query = common_metadata.query_start_loc
        actual_seq_lengths_key = common_metadata.seq_lens
        ori_win_left = self.window_size - 1 if swa_req_metadata.ori_win_left is None else swa_req_metadata.ori_win_left
        ori_win_right = 0 if swa_req_metadata.ori_win_right is None else swa_req_metadata.ori_win_right

        compressor_tail_fn = None
        if self.multistream_dsv4_dsa_overlap and self.compress_ratio > 1:
            compressor = self.compressor
            tail_compressor_metadata = layer_metadata.compressor
            assert compressor is not None
            assert tail_compressor_metadata is not None

            def compressor_tail_fn() -> CompressorForwardOutput:
                return compressor(
                    hidden_states=hidden_states,
                    state_cache=state_cache,
                    metadata=tail_compressor_metadata,
                )

        if prepared_query is not None:
            assert cache_is_prepared
            q, qr, qr_pertoken_scale = prepared_query
            compressor_overlap_output = None
        elif self.multistream_dsv4_dsa_overlap:
            q, qr, qr_pertoken_scale, compressor_overlap_output = self._mla_prolog_multistream(
                hidden_states,
                cos,
                sin,
                swa_kv_cache,
                swa_req_metadata.slot_mapping,
                is_prefill=has_prefill,
                tail_overlap_fn=compressor_tail_fn,
            )
        else:
            compressor_overlap_output = None
            q, qr, qr_pertoken_scale = self._mla_prolog_single_stream(
                hidden_states,
                cos,
                sin,
                swa_kv_cache,
                swa_req_metadata.slot_mapping,
                write_swa_cache=not cache_is_prepared,
            )

        compress_topk_idxs = None
        compressor_metadata = None
        if self.compress_ratio > 1:
            compressor_metadata = layer_metadata.compressor
            assert compressor_metadata is not None
            compress_topk_idxs = self._maybe_update_compressed_caches_and_select_topk(
                layer_name=layer_name,
                hidden_states=hidden_states,
                qr=qr,
                kv_cache=kv_cache,
                layer_metadata=layer_metadata,
                qr_pertoken_scale=qr_pertoken_scale,
                compress_kv_cache=compress_kv_cache,
                state_cache=state_cache,
                compressor_overlap_output=compressor_overlap_output,
                write_cache=not cache_is_prepared,
            )

        notify_kv_cache_written(layer_name)
        wait_for_device_metadata(DeviceMetadataStage.ATTENTION, id(common_metadata.sas_metadata))
        kv_plan = self.get_kv_plan()
        attn_op = kv_plan.get_dsa_sparse_attn_op()
        attn_kwargs = kv_plan.get_dsa_sparse_attn_base_kwargs()
        if has_prefill:
            kv_plan.add_dsa_sparse_attn_extra_kwargs(attn_kwargs, cu_seqlens_ori_kv=actual_seq_lengths_query)
        if self.compress_ratio > 1:
            kv_plan.add_dsa_sparse_attn_extra_kwargs(attn_kwargs, cu_seqlens_cmp_kv=common_metadata.cu_cmp_seqlen_list)

        attn_kwargs.update(
            ori_kv=swa_kv_cache,
            ori_block_table=swa_req_metadata.block_table,
            cu_seqlens_q=actual_seq_lengths_query,
            seqused_kv=actual_seq_lengths_key,
            sinks=self.attn_sink,
            metadata=common_metadata.sas_metadata,
            softmax_scale=self.softmax_scale,
            cmp_ratio=_dsa_swa_only_cmp_ratio(self.compress_ratio, self.vllm_config),
            ori_mask_mode=4,
            ori_win_left=ori_win_left,
            ori_win_right=ori_win_right,
            layout_q="TND",
            layout_kv=_dsa_layout_kv(self.vllm_config),
        )

        # Vision prefill uses explicit original-KV indices so tokens inside an
        # image span can see the complete span bidirectionally. Compressed KV
        # selection remains active and is supplied independently below.
        if swa_req_metadata.vision_swa_indices is not None:
            attn_kwargs["ori_sparse_indices"] = swa_req_metadata.vision_swa_indices

        if self.compress_ratio <= 1:
            if swa_req_metadata.dspark_swa_indices is not None:
                attn_kwargs["ori_sparse_indices"] = swa_req_metadata.dspark_swa_indices
        else:
            assert compressor_metadata is not None
            attn_kwargs.update(
                cmp_kv=compress_kv_cache,
                cmp_block_table=common_metadata.block_table,
                cmp_mask_mode=3,
            )
            if self.compress_ratio == 4:
                assert compress_topk_idxs is not None
                attn_kwargs["cmp_sparse_indices"] = compress_topk_idxs

        if self.turboquant is not None:
            q = self.turboquant.forward(q)
        with attention_transfer_window():
            result = attn_op(q, **attn_kwargs)[0]
        return self.turboquant.inverse(result) if self.turboquant is not None else result
