import enum
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import import_module
from importlib.util import find_spec
from math import prod
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F
import torch_npu
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.speculative import SpeculativeConfig
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group, is_v1_kv_transfer_group
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.model_executor.layers.attention.mla_attention import MLAAttention, MLACommonMetadataBuilder
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backend import AttentionType, MLAAttentionImpl
from vllm.v1.attention.backends.utils import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheSpec,
    KVQuantMode,
    MLAAttentionSpec,
)

from vllm_ascend.core.kv_cache_compat import (
    CrossAttentionSpec,
    FullAttentionSpec,
    SlidingWindowMLASpec,
)
from vllm_ascend.core.kv_cache_interface import get_kv_cache_compression_ratio, supports_component_major_mla_pd
from vllm_ascend.device.device_config import AscendDeviceType, get_ascend_device_type
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.device.utils import FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import record_attention_load_kv
from vllm_ascend.ops.triton.attention_update import prepare_attention_update
from vllm_ascend.utils import (
    _is_glm_model,
    enable_sfa,
    get_ascend_config,
    is_pd_decode_recompute_scheduler_enabled,
)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.input_batch import InputBatch

    from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext


def apply_prefill_as_decode_mask(
    is_prefilling: np.ndarray | torch.Tensor,
    prefill_runs_as_decode: np.ndarray | torch.Tensor | None = None,
) -> np.ndarray:
    """Return effective request phases from host masks without modifying the inputs."""
    flags = np.asarray(is_prefilling, dtype=np.bool_)
    if prefill_runs_as_decode is None:
        return flags
    override = np.asarray(prefill_runs_as_decode, dtype=np.bool_)
    if override.shape != flags.shape:
        raise RuntimeError(
            f"Prefill-as-decode mask must match the request phase mask: {override.shape} != {flags.shape}."
        )
    return flags & ~override


def has_requests_to_run_as_prefill(batch: "InputBatch") -> bool:
    """Whether an input batch still contains requests computed by the prefill path."""
    flags = apply_prefill_as_decode_mask(batch.is_prefilling_np, getattr(batch, "prefill_runs_as_decode_np", None))
    return bool(flags.any())


# Native npu_attention_update accepts at most 16 output/LSE pairs.
ATTENTION_UPDATE_MAX_INPUTS = 16
SFA_QSFA_TILE_SIZE = 128
MLAPO_MAX_SUPPORTED_TOKENS = 1024
# FlashMLA's A5 kernel accepts these per-rank query-head counts (N1). Other
# MLA models keep the FIA-compatible component-major cache layout on A5.
# N1 is the post-TP local head count, not the global model configuration.
MLA_FLASH_SUPPORTED_Q_HEADS = frozenset((8, 12, 64, 96))
# Qualified fixed suffix FIA geometry: query heads, KV heads, and head size.
SUFFIX_FIA_HEAD_GEOMETRY = (32, 8, 128)
SUFFIX_FIA_BLOCK_SIZE = 128
SUFFIX_FIA_NUM_SPECULATIVE_TOKENS = 4


# Block, head, token and page-internal content dimensions, with the last in bytes.
RuntimeComponentShape = tuple[int, ...]
KVCacheRuntimeShapes = tuple[RuntimeComponentShape, ...]


def combine_cache_components(data: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Recover a packed-page alias from adjacent data and scale components.

    The alias preserves [all data | all scales] packing; its logical rows do
    not imply token-interleaved metadata. Both inputs must share this page ABI.
    """
    if (
        data.untyped_storage().data_ptr() != scales.untyped_storage().data_ptr()
        or scales.data_ptr() - data.data_ptr() != prod(data.shape[1:]) * data.element_size()
        or data.stride(0) * data.element_size() != scales.stride(0) * scales.element_size()
    ):
        raise ValueError("Combined cache views require adjacent components in the same physical pages.")
    shape = (*data.shape[:-1], data.shape[-1] + scales.shape[-1] * scales.element_size() // data.element_size())
    inner = tuple(prod(shape[dim + 1 :]) for dim in range(1, len(shape)))
    return torch.as_strided(data, shape, (data.stride(0), *inner), storage_offset=data.storage_offset())


def use_component_major_mla_pd_layout(vllm_config: VllmConfig) -> bool:
    """Preserve direct connector layouts; single-child wrappers are validated on A3 Kimi DSpark."""
    if not supports_component_major_mla_pd(vllm_config):
        return False
    if getattr(vllm_config.kv_transfer_config, "kv_connector", None) != "MultiConnector":
        return True
    return (
        vllm_config.model_config.hf_config.model_type == "kimi_k31"
        and vllm_config.speculative_config is not None
        and vllm_config.speculative_config.method == "dspark"
        and vllm_config.parallel_config.pipeline_parallel_size == 1
        and vllm_config.parallel_config.prefill_context_parallel_size == 1
        and get_ascend_device_type() == AscendDeviceType.A3
    )


def supports_strided_mla_cache(
    vllm_config: VllmConfig,
    attn_module: AttentionLayerBase | None,
    kv_cache_spec: KVCacheSpec,
) -> bool:
    """Share the writer contract between post-load weights and cache allocation.

    Attention post-load hooks see upstream MLA specs before the runners add
    Ascend layout metadata, so inspect the geometry and layer markers directly.
    """
    if not isinstance(attn_module, MLAAttention) or not isinstance(
        kv_cache_spec, (MLAAttentionSpec, SlidingWindowMLASpec)
    ):
        return False
    if (
        get_kv_cache_compression_ratio(kv_cache_spec) != 1
        or getattr(kv_cache_spec, "model_version", None) is not None
        or getattr(attn_module, "model_version", None) is not None
        or getattr(kv_cache_spec, "indexes_kv_by_block_stride", False)
        or getattr(attn_module, "indexes_kv_by_block_stride", False)
        or getattr(kv_cache_spec, "cache_sparse_sfa_c8", False)
        or not use_component_major_mla_pd_layout(vllm_config)
        or getattr(attn_module, "indexer", None) is not None
    ):
        return False
    impl = getattr(attn_module, "impl", None)
    if getattr(impl, "use_pcp", False) or getattr(impl, "is_pcp_decode_sharded", False):
        return False
    if getattr(impl, "use_dcp", False):
        buffers_are_sufficient = getattr(impl, "_dcp_current_kv_buffers_are_sufficient", None)
        if buffers_are_sufficient is None or getattr(impl, "_dcp_current_kv_buffers", None) is None:
            return False
        if not buffers_are_sufficient():
            return False
    if getattr(impl, "fa_quant_layer", False) or getattr(impl, "enable_kv_nz", False):
        return False
    # Wide A5 draft inputs use the prepared scatter adapter instead of PROLOG_V3.
    supports_strided_writer = getattr(impl, "supports_strided_mla_writer", None)
    return supports_strided_writer is not None and supports_strided_writer()


@lru_cache(maxsize=1)
def _has_flashmla_module() -> bool:
    """Whether the CANN ops-transformer distribution is discoverable."""
    return find_spec("cann_ops_transformer") is not None


def get_flashmla_ops() -> tuple[Callable, Callable] | None:
    """Find the two FlashMLA APIs in the active CANN operator package.

    An absent package or API permits FIA selection before KV cache allocation.
    Import failures inside an installed package remain errors rather than
    silently selecting a different cache layout.
    """
    if not _has_flashmla_module():
        return None

    try:
        ops = import_module("cann_ops_transformer.ops")
    except ModuleNotFoundError as exc:
        if exc.name in ("cann_ops_transformer", "cann_ops_transformer.ops"):
            return None
        raise

    attention_op = getattr(ops, "flash_mla", None)
    metadata_op = getattr(ops, "flash_mla_metadata", None)
    if callable(attention_op) and callable(metadata_op):
        return attention_op, metadata_op
    return None


def get_quant_flashmla_ops() -> tuple[Callable, Callable] | None:
    """Find the two full-quant FlashMLA APIs in ops-transformer.

    QuantFlashMLA is delivered independently from the floating-point operator,
    so backend selection must test its own attention and device-metadata APIs.
    Keep import failures from an installed package visible for the same reason
    as :func:`get_flashmla_ops`.
    """
    if not _has_flashmla_module():
        return None

    try:
        ops = import_module("cann_ops_transformer.ops")
    except ModuleNotFoundError as exc:
        if exc.name in ("cann_ops_transformer", "cann_ops_transformer.ops"):
            return None
        raise

    attention_op = getattr(ops, "quant_flash_mla", None)
    metadata_op = getattr(ops, "quant_flash_mla_metadata", None)
    if callable(attention_op) and callable(metadata_op):
        return attention_op, metadata_op
    return None


class PreprocessType(enum.Enum):
    NATIVE = "native"
    PROLOG_V3 = "prolog_v3"
    MLAPO = "mlapo"


def mark_fused_preprocess_weights(impl: MLAAttentionImpl) -> None:
    """Refresh NZ management after changing preprocessing policy, before loading weights."""
    resolve_type = getattr(impl, "_fused_preprocess_type", None)
    if resolve_type is None:
        return
    managed = resolve_type() is not None
    for layer in (impl.fused_qkv_a_proj, impl.q_proj):
        if layer is not None:
            layer._fused_preprocess_managed = managed


def get_or_register_attention_buffer(
    vllm_config: VllmConfig,
    layer_names: list[str],
    name: str,
    factory: Callable[[], torch.Tensor],
) -> torch.Tensor:
    """Return a shared non-persistent buffer owned by attention modules."""
    # TODO: Revisit this after torch_npu supports traversing mem-pool
    # allocations during sleep/wake. The buffer could then be allocated from
    # the appropriate mem-pool for CaMem to manage its device-memory lifetime.
    static_forward_context = vllm_config.compilation_config.static_forward_context
    modules = []
    for layer_name in layer_names:
        module = static_forward_context.get(layer_name)
        if not isinstance(module, torch.nn.Module):
            raise ValueError(f"Attention layer {layer_name!r} is not a registered torch.nn.Module")
        modules.append(module)

    if not modules:
        raise ValueError("At least one attention layer is required to own the buffer")

    buffer = next((getattr(module, name) for module in modules if hasattr(module, name)), None)
    if buffer is None:
        buffer = factory()

    for module in modules:
        existing = getattr(module, name, None)
        if existing is None:
            module.register_buffer(name, buffer, persistent=False)
        elif existing is not buffer:
            raise ValueError(f"Attention buffer {name!r} is already registered with a different tensor")

    return buffer


def build_valid_topk_mask(
    topk_indices: torch.Tensor,
    seq_len_thresholds: torch.Tensor,
) -> torch.Tensor:
    """Mask padding and unwritten tail-block positions in SFA top-k rows."""
    return (topk_indices >= 0) & (topk_indices < seq_len_thresholds)


def get_sfa_qsfa_packed_head_dim(
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    tile_size: int = SFA_QSFA_TILE_SIZE,
) -> int:
    if kv_lora_rank % tile_size != 0:
        raise ValueError(
            f"kv_lora_rank must be divisible by tile_size for SFA QSFA packed cache, "
            f"got {kv_lora_rank=} and {tile_size=}."
        )
    scale_metadata_bytes = (kv_lora_rank // tile_size) * get_dtype_size(torch.float32)
    return kv_lora_rank + qk_rope_head_dim * get_dtype_size(torch.bfloat16) + scale_metadata_bytes


def get_tq_packed_bytes(kv_lora_rank: int) -> int:
    """Bytes of the int4-packed nope half of one TurboQuant 4-bit latent slot."""
    return kv_lora_rank // 2


def get_tq_fused_slot_bytes(kv_lora_rank: int, qk_rope_head_dim: int) -> int:
    """Bytes of one fused TQ4 slot: int4 nope + bf16 rope + fp16 scale."""
    return (
        get_tq_packed_bytes(kv_lora_rank)
        + qk_rope_head_dim * get_dtype_size(torch.bfloat16)
        + get_dtype_size(torch.float16)
    )


@dataclass
class PagedAttentionGraphParam:
    """Mark PA params when PA and FIA share one graph replay list."""

    params: tuple
    layer_name: str | None

    def __iter__(self):
        return iter(self.params)


def cache_graph_workspace(
    graph_params,
    num_tokens: int,
    candidate_workspace: torch.Tensor,
    *,
    use_max_workspace: bool,
) -> torch.Tensor:
    # Most models keep the original first-workspace cache behavior. Models with
    # mixed attention layer shapes may need the largest workspace for a graph
    # size because layers can require different FIA workspace sizes.
    current_workspace = graph_params.workspaces.get(num_tokens)
    if use_max_workspace:
        if current_workspace is None or (
            candidate_workspace.numel() * candidate_workspace.element_size()
            > current_workspace.numel() * current_workspace.element_size()
        ):
            graph_params.workspaces[num_tokens] = candidate_workspace
    elif current_workspace is None:
        graph_params.workspaces[num_tokens] = candidate_workspace
    return graph_params.workspaces[num_tokens]


@lru_cache(maxsize=1)
def needs_layer_aware_fia_graph_replay() -> bool:
    vllm_config = get_current_vllm_config()
    model_config = vllm_config.model_config
    hf_config = getattr(model_config, "hf_config", None)
    hf_text_config = getattr(model_config, "hf_text_config", None)
    text_config = getattr(hf_config, "text_config", None)
    model_types = (
        getattr(hf_config, "model_type", None),
        getattr(hf_text_config, "model_type", None),
        getattr(text_config, "model_type", None),
    )
    return any(model_type in {"gemma4", "gemma4_text"} for model_type in model_types)


def ascend_chunked_prefill_workspace_size(vllm_config: VllmConfig) -> int:
    return MLACommonMetadataBuilder.determine_chunked_prefill_workspace_size(vllm_config)


def using_paged_attention(runtime_shape: int | None, vllm_config: VllmConfig, head_size: int | None = None) -> bool:
    """Check any configured PA shape for KV allocation when runtime_shape is None."""
    if vllm_config.speculative_config is not None:
        return False
    if not get_current_hardware_profile().supports(HardwareCapability.PAGED_ATTENTION):
        return False
    # TODO: Remove this fallback when A2/A3 FIA TND supports Gemma4's
    # 512-dim global attention heads. Decode can use PA directly; prefill is
    # handled by the device adaptor.
    if head_size == FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE:
        return True
    from vllm.config.compilation import CUDAGraphMode

    cudagraph_mode = vllm_config.compilation_config.cudagraph_mode
    if cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY:
        return False

    pa_shape_list = get_ascend_config().pa_shape_list
    return bool(pa_shape_list) if runtime_shape is None else runtime_shape in pa_shape_list


def requires_contiguous_pa_kv_cache(layer, vllm_config: VllmConfig, spec: FullAttentionSpec) -> bool:
    """Require contiguous K/V only for unpadded ordinary Attention layers eligible for PA."""
    # Import lazily to avoid a circular dependency with attention_v1.
    from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl

    impl = getattr(layer, "impl", None)
    return (
        type(impl) is AscendAttentionBackendImpl
        and impl.sliding_window is None
        and getattr(vllm_config.model_config, "runner_type", None) != "pooling"
        and spec.page_size_bytes == spec.real_page_size_bytes
        and using_paged_attention(None, vllm_config, spec.head_size)
    )


def is_suffix_fia_cache_enabled(vllm_config: VllmConfig, impl) -> bool:
    """Select the qualified fixed-K4 FIA domain, independently of PA execution.

    This is a config/implementation policy, not a runtime attention eligibility
    check. Readers must additionally validate their tensor and metadata views.
    Incomplete configs deliberately keep the existing cache/attention paths.
    """
    # Import lazily to avoid a circular dependency with attention_v1.
    from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl

    if type(impl) is not AscendAttentionBackendImpl:
        return False
    try:
        if not get_current_hardware_profile().supports(HardwareCapability.SUFFIX_FIA_CACHE):
            return False
        spec = vllm_config.speculative_config
        if (
            spec is None
            or spec.method != "suffix"
            or spec.num_speculative_tokens != SUFFIX_FIA_NUM_SPECULATIVE_TOKENS
            or spec.enable_adaptive_verification is not False
            or spec.num_speculative_tokens_per_batch_size is not None
        ):
            return False
        model = vllm_config.model_config
        parallel = vllm_config.parallel_config
        cache = vllm_config.cache_config
        ascend = get_ascend_config()
        return (
            getattr(impl, "supports_suffix_fia_cache", False) is True
            and model.runner_type == "generate"
            and model.dtype == torch.bfloat16
            and model.use_mla is False
            and model.quantization is None
            and vllm_config.quant_config is None
            and vllm_config.compilation_config is not None
            and vllm_config.kv_transfer_config is None
            and vllm_config.offload_config.uva.cpu_offload_gb == 0
            and vllm_config.offload_config.prefetch.offload_group_size == 0
            and parallel.tensor_parallel_size == 1
            and parallel.pipeline_parallel_size == 1
            and parallel.data_parallel_size == 1
            and parallel.decode_context_parallel_size == 1
            and parallel.prefill_context_parallel_size == 1
            and parallel.enable_expert_parallel is False
            and cache.block_size == SUFFIX_FIA_BLOCK_SIZE
            and cache.cache_dtype in ("auto", "bfloat16")
            and cache.kv_offloading_size is None
            and cache.kv_sharing_fast_prefill is False
            and ascend.sparse_kv_offload_config.enabled is False
            and isinstance(ascend.pa_shape_list, list)
            and not ascend.pa_shape_list
            and not enable_sfa(vllm_config)
            and impl.attn_type == AttentionType.DECODER
            and impl.sliding_window is None
            and impl.alibi_slopes is None
            and impl.sinks is None
            and impl.enable_c8_quant is False
            and impl.kv_cache_dtype == torch.bfloat16
            and impl.use_pcp is False
            and impl.is_pcp_decode_sharded is False
            and impl.kv_sharing_target_layer_name is None
            and impl.kv_cache_layout in (None, "NHD", "HND", "LBNHC", "LBHNC")
            and (impl.num_heads, impl.num_kv_heads, impl.head_size) == SUFFIX_FIA_HEAD_GEOMETRY
        )
    except (AttributeError, TypeError, ValueError, RuntimeError, AssertionError):
        # A missing/unreadable prerequisite is not an opt-in to a new layout.
        return False


def requires_contiguous_suffix_kv_cache(layer, vllm_config: VllmConfig, spec: FullAttentionSpec) -> bool:
    """Require split K/V only for an unpadded, unshared qualified suffix layer."""
    if not is_suffix_fia_cache_enabled(vllm_config, getattr(layer, "impl", None)):
        return False
    try:
        return (
            isinstance(layer.layer_name, str)
            and bool(layer.layer_name)
            and layer.kv_sharing_target_layer_name is None
            and type(spec) is FullAttentionSpec
            and spec.dtype == torch.bfloat16
            and spec.block_size == SUFFIX_FIA_BLOCK_SIZE
            and (spec.num_kv_heads, spec.head_size) == SUFFIX_FIA_HEAD_GEOMETRY[1:]
            and spec.head_size_v == spec.head_size
            and spec.num_heads == spec.num_kv_heads
            and spec.kv_quant_mode == KVQuantMode.NONE
            and spec.tokens_per_state == 1
            and spec.state_content_bytes is None
            and spec.sliding_window is None
            and spec.attention_chunk_size is None
            and spec.non_causal is False
            and spec.page_size_bytes == spec.real_page_size_bytes
            and not getattr(spec, "store_on_host", False)
        )
    except (AttributeError, TypeError, ValueError, RuntimeError, AssertionError):
        return False


def is_dcp_enabled():
    parallel_config = get_current_vllm_config().parallel_config
    return parallel_config.decode_context_parallel_size > 1


def is_pcp_enabled():
    parallel_config = get_current_vllm_config().parallel_config
    return parallel_config.prefill_context_parallel_size > 1


def uses_pcp_sharded_layout(common_attn_metadata: "AscendCommonAttentionMetadata", use_pcp: bool) -> bool:
    """Return whether this step should use the PCP-sharded layout.

    Under PCP, metadata built without a PCP context (e.g. a replicated draft
    decode) runs replicated on every rank, so its slot mapping must not be
    expanded to every rank's tokens.
    """
    if not use_pcp:
        return False
    if common_attn_metadata.pcp_context is None:
        assert (
            common_attn_metadata.slot_mapping.shape[0] <= common_attn_metadata.num_input_tokens
        ), "PCP metadata without a PCP context must keep a rank-local slot mapping."
        return False
    return True


@dataclass
class AscendCommonAttentionMetadata(CommonAttentionMetadata):
    """
    Per-batch attention metadata, shared across layers and backends.
    AttentionMetadataBuilder instances use it to construct per-layer metadata.

    For many of the tensors we keep both NPU and CPU versions.
    """

    # CPU tensor of sequence lengths for host-side operations.
    # E.g., tensor([128, 256, 64]) for 3 requests with different seq lengths.
    seq_lens_cpu: torch.Tensor = None

    # Host mirror of this cache group's block table, including padded rows.

    # CPU tensor of already computed tokens count per request.
    # E.g., tensor([100, 200, 50]) means req0 has 100 tokens already computed.
    num_computed_tokens_cpu: torch.Tensor = None

    # Number of decode tokens per request, used for speculative decoding.
    # E.g., 1 for normal decoding, >1 for speculative decoding.
    decode_token_per_req: int = 1

    # Actual query sequence lengths for each token in the batch (CPU list).
    # E.g., [1, 1, 1, 128] for 3 decode tokens and 1 prefill with 128 tokens.
    actual_seq_lengths_q: list[int] = field(default_factory=list)

    # NPU tensor of position indices for rotary embeddings computation.
    # E.g., tensor([0, 1, 2, ...]) indicating token positions in sequence.
    positions: torch.Tensor = None
    positions_cpu: torch.Tensor = None

    # Current attention state (e.g., ChunkedPrefill, DecodeOnly).
    attn_state: Any = None

    # Padding size for graph capture, -1 means not in graph mode.
    graph_pad_size: int = -1

    # Total number of tokens including padding, used for padding operations.
    num_input_tokens: int = 0

    # Per-request / per-token request identity used by the Sparse KV offload
    # resident LRU (request incarnation owners and token->request mapping).
    req_ids_tensor: torch.Tensor | None = None
    token_to_req: torch.Tensor | None = None
    # CPU views of runner-owned CpuGpuBuffers; never exact sequence lengths.
    req_topk_buffer_slots: torch.Tensor | None = None
    req_topk_buffer_active: torch.Tensor | None = None
    req_topk_buffer_stable_prefixes: torch.Tensor | None = None
    copy_sfa_draft_index: int | None = None
    copy_sfa_restore_tails: bool = False
    offload_dummy: bool = False

    # vLLM main (#55353) removed the deprecated
    # CommonAttentionMetadata._seq_lens_cpu / _num_computed_tokens_cpu
    # fields and (#56157) renamed dcp_local_seq_lens_cpu to
    # dcp_local_seq_lens_cpu_upper_bound. Ascend keeps its own copies so
    # NPU attention backends get CPU seq_lens without a GPU->CPU sync.
    _seq_lens_cpu: torch.Tensor | None = None
    _num_computed_tokens_cpu: torch.Tensor | None = None
    dcp_local_seq_lens_cpu: torch.Tensor | None = None

    # Per-request replay start: 0 for every request that is not replaying, else
    # where that request's replayed run begins. A backend clamps a replaying
    # request's sliding-window lower bound to it: below that point the window's
    # KV is not being rebuilt -- the replayed positions are padded on the
    # cacheable groups -- and only the shared prefix is there. ``None`` means
    # the same as all zeros; dummy/profiling/capture batches do not fill it.
    replay_start: torch.Tensor | None = None

    # Global PCP view of the current target step and this cache group's index
    # into its per-group tensors. ``None`` when the step is not PCP-partitioned.
    pcp_context: "AscendPCPAttentionContext | None" = None
    pcp_cache_group_idx: int | None = None

    # TODO: Remove it when vLLM no longer uses this function.
    def unpadded(self, num_actual_tokens: int, num_actual_reqs: int) -> "AscendCommonAttentionMetadata":
        # This only use to eagle now. It will be use to enforce_eager in future.
        # Helper to slice optional per-request tensors to ``num_actual_reqs``.
        def _slice_reqs(x):
            return x[:num_actual_reqs] if x is not None else None

        return AscendCommonAttentionMetadata(
            query_start_loc=self.query_start_loc[: num_actual_reqs + 1],
            query_start_loc_cpu=self.query_start_loc_cpu[: num_actual_reqs + 1],
            seq_lens=self.seq_lens[:num_actual_reqs],
            seq_lens_cpu=_slice_reqs(self.seq_lens_cpu),
            num_computed_tokens_cpu=_slice_reqs(self.num_computed_tokens_cpu),
            num_reqs=num_actual_reqs,
            num_actual_tokens=num_actual_tokens,
            max_query_len=self.max_query_len,
            decode_token_per_req=self.decode_token_per_req,
            # NOTE: keep all tokens for block_table_tensor and slot_mapping otherwise
            # there will be error about shape mismatch during reshape and cache.
            # This is really strange since vLLM slices them as well
            block_table_tensor=self.block_table_tensor,
            slot_mapping=self.slot_mapping,
            causal=self.causal,
            actual_seq_lengths_q=self.actual_seq_lengths_q[:num_actual_tokens],
            positions=self.positions,
            positions_cpu=self.positions_cpu,
            attn_state=self.attn_state,
            graph_pad_size=-1,  # It should be -1 when not run in fullgraph mode.
            num_input_tokens=self.num_input_tokens,
            seq_lens_cpu_upper_bound=self.seq_lens_cpu_upper_bound[:num_actual_reqs]
            if self.seq_lens_cpu_upper_bound is not None
            else None,
            max_seq_len=self.max_seq_len,
            # Propagate parent-class fields so the unpadded view is a
            # faithful sub-batch of the original. Missing any of these
            # would silently break downstream consumers (e.g. NPU
            # backends preferring ``_seq_lens_cpu`` over ``seq_lens_cpu``,
            # DCP backends needing ``dcp_local_seq_lens(_cpu)``,
            # encoder-decoder layers needing ``encoder_seq_lens``, the
            # mamba ``is_prefilling`` flag, and FastPrefill's
            # ``logits_indices_padded`` / ``num_logits_indices``).
            _seq_lens_cpu=_slice_reqs(self._seq_lens_cpu),
            _num_computed_tokens_cpu=_slice_reqs(self._num_computed_tokens_cpu),
            dcp_local_seq_lens=_slice_reqs(self.dcp_local_seq_lens),
            dcp_local_seq_lens_cpu=_slice_reqs(self.dcp_local_seq_lens_cpu),
            is_prefilling=_slice_reqs(self.is_prefilling),
            encoder_seq_lens=_slice_reqs(self.encoder_seq_lens),
            encoder_seq_lens_cpu=_slice_reqs(self.encoder_seq_lens_cpu),
            logits_indices_padded=self.logits_indices_padded,
            num_logits_indices=self.num_logits_indices,
            req_topk_buffer_slots=_slice_reqs(self.req_topk_buffer_slots),
            req_topk_buffer_active=_slice_reqs(self.req_topk_buffer_active),
            req_topk_buffer_stable_prefixes=_slice_reqs(self.req_topk_buffer_stable_prefixes),
            copy_sfa_draft_index=self.copy_sfa_draft_index,
            offload_dummy=self.offload_dummy,
            replay_start=_slice_reqs(self.replay_start),
            req_ids_tensor=_slice_reqs(self.req_ids_tensor),
            token_to_req=(self.token_to_req[:num_actual_tokens] if self.token_to_req is not None else None),
        )


def filter_chunked_req_indices(
    seq_len: torch.Tensor,
    mask_for_non_zero_chunk: list[bool] | None,
) -> torch.Tensor:
    """
    filter the reqs which are doing real chunk_prefill.

    Args:
        seq_len: contains multi-req length: [req0_len, req1_len, ...]
        mask_for_non_zero_chunk: [True, False, True, False, ...]
    Returns:
        filtered_indices: the real chunked req's indices
    """
    assert mask_for_non_zero_chunk is not None and len(seq_len) == len(mask_for_non_zero_chunk)
    offsets = torch.cumsum(torch.cat([torch.tensor([0]), seq_len[:-1]]), dim=0)
    filtered_ranges = [
        torch.arange(offsets[i], offsets[i] + seq_len[i])
        for i in range(len(mask_for_non_zero_chunk))
        if mask_for_non_zero_chunk[i]
    ]
    if not filtered_ranges:
        return torch.empty(0, dtype=torch.long, device=seq_len.device)
    return torch.cat(filtered_ranges)


def split_decodes_and_prefills(
    common_attn_metadata: AscendCommonAttentionMetadata,
    decode_threshold: int = 1,
    require_uniform: bool = False,
    treat_short_extends_as_decodes: bool = True,
) -> tuple[int, int, int, int]:
    """
    Assuming a reordered batch, finds the boundary between prefill and decode
    requests.

    The batch is expected to be ordered as:
    decode -> short_extend -> long_extend -> prefill

    Args:
        common_attn_metadata: AscendCommonAttentionMetadata object containing the
            batch metadata.
        decode_threshold: The maximum query length to be considered a decode.
        require_uniform: If True, requires that all decode requests have the
            same query length. When set, some queries may be considered
            prefills even if they are <= decode_threshold, in order to ensure
            uniformity.
        treat_short_extends_as_decodes: If True (default), short extends
            (query_len <= threshold but still prefilling) are counted as
            decodes. If False, they are counted as prefills.

    Returns:
        num_decodes: The number of decode requests.
        num_prefills: The number of prefill requests.
        num_decode_tokens: The number of tokens in the decode requests.
        num_prefill_tokens: The number of tokens in the prefill requests.
    """
    max_query_len = common_attn_metadata.max_query_len
    num_reqs = common_attn_metadata.num_reqs
    if num_reqs == 0:
        return 0, 0, 0, 0

    num_tokens = common_attn_metadata.num_actual_tokens
    query_start_loc = common_attn_metadata.query_start_loc_cpu

    # PD D + RecomputeScheduler: num_computed may be N-1 after KV recv while
    # this step is MTP decode (max_query_len <= threshold).
    if is_pd_decode_recompute_scheduler_enabled():
        treat_short_extends_as_decodes = True

    if (
        max_query_len <= decode_threshold
        and (not require_uniform or decode_threshold <= 1)
        and treat_short_extends_as_decodes
    ):
        return num_reqs, 0, num_tokens, 0

    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    if query_lens[0].item() > decode_threshold:
        return 0, num_reqs, 0, num_tokens

    if require_uniform:
        if torch.all((query_lens == query_lens[0]) | (query_lens == 0)):
            return num_reqs, 0, num_tokens, 0
        is_prefill = query_lens != query_lens[0]
    else:
        is_prefill = query_lens > decode_threshold

    if not treat_short_extends_as_decodes:
        assert common_attn_metadata.is_prefilling is not None
        raw_is_prefilling = common_attn_metadata.is_prefilling
        is_prefilling = raw_is_prefilling[: query_lens.shape[0]]
        if is_prefilling.shape[0] < query_lens.shape[0]:
            is_prefilling = F.pad(
                is_prefilling,
                (0, query_lens.shape[0] - is_prefilling.shape[0]),
                value=False,
            )
        is_prefill |= is_prefilling

    if not torch.any(is_prefill):
        return num_reqs, 0, num_tokens, 0

    first_prefill = is_prefill.int().argmax(dim=-1).item()
    num_decodes = first_prefill
    num_prefills = num_reqs - num_decodes
    num_decode_tokens = query_start_loc[first_prefill].item()
    num_prefill_tokens = num_tokens - num_decode_tokens
    return (num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens)


def _kv_layer_transfer_connectors(
    connector: Any,
    layer: Any,
    *,
    for_save: bool = False,
) -> Iterator[Any]:
    """Route model boundaries only to children that understand their layout."""
    if getattr(layer, "kv_transfer_cache_names", None) is None:
        yield connector
        return
    accepts_boundary = (not for_save and getattr(connector, "supports_composite_kv_loads", False) is True) or (
        for_save and getattr(connector, "supports_composite_kv_saves", False) is True
    )
    if accepts_boundary:
        if connector.has_connector_metadata():
            yield connector
        return
    for child in getattr(connector, "sub_connectors", ()):
        yield from _kv_layer_transfer_connectors(child, layer, for_save=for_save)


def _supports_attention_prefetch_gate(connector: Any) -> bool:
    return getattr(connector, "supports_attention_prefetch_gate", False) is True or any(
        _supports_attention_prefetch_gate(child) for child in getattr(connector, "sub_connectors", ())
    )


def wait_for_kv_layer_from_connector(layer_name: str):
    if not has_kv_transfer_group() or not is_v1_kv_transfer_group():
        return

    connector = get_kv_transfer_group()

    forward_context: ForwardContext = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    if attn_metadata is None or not connector.has_connector_metadata():
        return
    # TODO: assert ascendMetadata
    prefetch_gate_ready = False
    for layer_connector in _kv_layer_transfer_connectors(connector, forward_context.no_compile_layers.get(layer_name)):
        layer_connector.wait_for_layer_load(layer_name)
        prefetch_gate_ready |= _supports_attention_prefetch_gate(layer_connector)
    if prefetch_gate_ready:
        record_attention_load_kv()


def maybe_save_kv_layer_to_connector(
    layer_name: str,
    kv_cache_layer: list[torch.Tensor],
):
    if not has_kv_transfer_group() or not is_v1_kv_transfer_group():
        return

    connector = get_kv_transfer_group()

    forward_context: ForwardContext = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    if attn_metadata is None or not connector.has_connector_metadata():
        return
    # TODO: assert ascendMetadata
    for layer_connector in _kv_layer_transfer_connectors(
        connector, forward_context.no_compile_layers.get(layer_name), for_save=True
    ):
        layer_connector.save_kv_layer(layer_name, kv_cache_layer, attn_metadata)


def notify_kv_cache_written(layer_name: str = ""):
    """Notify the connector that the paged KV cache for ``layer_name`` has been
    written for the current step.

    Attention backends may call this after writing KV; each connector decides whether
    it needs to record a synchronization primitive (e.g. a compute-stream event
    later waited on by the resharding stream to overlap the outgoing KV copy).
    PD connectors can implement ``on_kv_cache_written`` for their transfer
    notifications. AscendStore does not implement this hook; it submits PUTs
    through ``save_kv_layer`` at the layer-end boundary.
    Other connectors can omit the hook.
    """
    if not has_kv_transfer_group() or not is_v1_kv_transfer_group():
        return

    connector = get_kv_transfer_group()
    on_kv_cache_written = getattr(connector, "on_kv_cache_written", None)
    if on_kv_cache_written is not None:
        on_kv_cache_written(layer_name)


def round_up(val: int, align: int) -> int:
    if align == 0:
        return 0
    return -(val // -align) * align


SPARSE_FLASH_MLA_PLAN_ENTRIES_PER_AIC = 9
SPARSE_FLASH_MLA_PLAN_ENTRIES_PER_AIV = 8
SPARSE_FLASH_MLA_PLAN_ALIGNMENT = 1024


def get_sparse_flash_mla_plan_buffer_size(device: torch.device) -> int:
    properties = torch.npu.get_device_properties(device)
    entries = (
        SPARSE_FLASH_MLA_PLAN_ENTRIES_PER_AIC * properties.cube_core_num
        + SPARSE_FLASH_MLA_PLAN_ENTRIES_PER_AIV * properties.vector_core_num
    )
    return round_up(entries, SPARSE_FLASH_MLA_PLAN_ALIGNMENT)


def trans_rope_weight(weight, rope_dim):
    if rope_dim == 0:
        return weight.contiguous()
    nope_part = weight[..., :-rope_dim, :]
    rope_part = weight[..., -rope_dim:, :]
    reordered_rope_part = torch.cat((rope_part[..., ::2, :], rope_part[..., 1::2, :]), dim=-2)
    return torch.cat((nope_part, reordered_rope_part), dim=-2).contiguous()


def transdata(nd_mat, block_size: tuple = (16, 16)):
    r = round_up(nd_mat.shape[0], block_size[0])
    c = round_up(nd_mat.shape[1], block_size[1])
    r_pad = r - nd_mat.shape[0]
    c_pad = c - nd_mat.shape[1]
    nd_mat = F.pad(nd_mat, (0, r_pad, 0, c_pad))
    nz_mat = torch.permute(
        torch.reshape(
            nd_mat,
            (r // block_size[0], block_size[0], c // block_size[1], block_size[1]),
        ),
        [2, 0, 1, 3],
    )
    nz_mat = torch.reshape(nz_mat, (nz_mat.shape[0], nz_mat.shape[1] * nz_mat.shape[2], nz_mat.shape[3]))
    return nz_mat


def enabling_mlapo(vllm_config: VllmConfig) -> bool:
    config_val = get_ascend_config().enable_mlapo
    if get_current_hardware_profile().supports(HardwareCapability.UNRESTRICTED_MLAPO):
        return bool(config_val)

    is_decode_instance = (
        vllm_config.kv_transfer_config is not None
        and vllm_config.kv_transfer_config.is_kv_consumer
        and not vllm_config.kv_transfer_config.is_kv_producer
    )
    return bool(config_val and is_decode_instance)


def _select_seq_lens(
    common_attn_metadata: AscendCommonAttentionMetadata,
    kv_cache_spec: AttentionSpec | None,
    speculative_config: SpeculativeConfig | None,
    vllm_config: VllmConfig,
) -> torch.Tensor:
    """Choose the seq_lens tensor carried by the built attention metadata.

    Defaults to the CPU mirror: ``_seq_lens_cpu`` is always available and
    updated during draft iterations, while ``seq_lens_cpu`` is None in async
    spec decode mode. Cross-attention and generic parallel drafting override
    this with the NPU ``seq_lens``; the one exception is DSpark on the GLM5.2
    family, whose CPU mirror carries the same post-rejection-sampling lengths
    across draft iterations, so building from it skips the NPU->CPU sync at
    ``seq_lens.tolist()`` in the metadata build.
    """
    # Prefer _seq_lens_cpu (always available, updated during draft
    # iterations) over seq_lens_cpu (None in async spec decode mode).
    model_config = vllm_config.model_config
    num_reqs = common_attn_metadata.num_reqs
    if common_attn_metadata._seq_lens_cpu is not None:
        seq_lens = common_attn_metadata._seq_lens_cpu[:num_reqs]
    elif common_attn_metadata.seq_lens_cpu is not None:
        seq_lens = common_attn_metadata.seq_lens_cpu[:num_reqs]
    else:
        seq_lens = common_attn_metadata.seq_lens[:num_reqs].to("cpu")

    if isinstance(kv_cache_spec, CrossAttentionSpec):
        seq_lens = common_attn_metadata.seq_lens
    if speculative_config is not None:
        # vLLM #63373 moved this capability off the deprecated legacy field.
        parallel_drafting = speculative_config.speculator_config.parallel_drafting
        # PARD / DFlash (and DSpark on other models) keep the NPU seq_lens;
        # only DSpark on the GLM5.2 family keeps the CPU mirror above.
        if parallel_drafting and not (speculative_config.use_dspark() and _is_glm_model(model_config)):
            seq_lens = common_attn_metadata.seq_lens
    return seq_lens


def merge_prefill_chunks(
    out_list: list[torch.Tensor],
    lse_list: list[torch.Tensor],
    lse_anchor: torch.Tensor | None,
    *,
    return_lse: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Merge bounded FP32 pairs with a separate anchor for relative LSEs.

    Adding the anchor to an intermediate LSE would round away small relative
    weights at large common offsets. Fused preparation retains this split
    representation without synchronizing the host. The first group contains
    current causal attention, so every real query has a finite prefix LSE.
    """
    assert 1 < len(out_list) == len(lse_list) <= ATTENTION_UPDATE_MAX_INPUTS
    if lse_anchor is None and not return_lse:
        output, lse = torch_npu.npu_attention_update(tuple(lse_list), tuple(out_list), 0)
        return output, lse, None
    relative_lse, anchor = prepare_attention_update(lse_list, lse_anchor)
    output, lse = torch_npu.npu_attention_update(relative_lse, tuple(out_list), int(return_lse))
    return output, lse, anchor
