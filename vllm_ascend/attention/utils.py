import enum
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import import_module
from importlib.util import find_spec
from inspect import Parameter, signature
from math import prod
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F
import torch_npu
from torch._ops import OpOverload, OpOverloadPacket
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.speculative import SpeculativeConfig
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group, is_v1_kv_transfer_group
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.model_executor.layers.attention.mla_attention import MLAAttention, MLACommonMetadataBuilder
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backend import MLAAttentionImpl
from vllm.v1.attention.backends.utils import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheSpec,
    MLAAttentionSpec,
)

from vllm_ascend.core.kv_cache_compat import (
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
    get_ascend_config,
    is_pd_decode_recompute_scheduler_enabled,
    vllm_version_is,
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
# CANN checks N1 for each non-quantized FlashMLA call, including the
# local query and the gathered history query under DCP.
MLA_FLASH_SUPPORTED_Q_HEADS = frozenset(range(1, 129))


# Physical per-component shape in storage dtype elements (e.g. [B, N, H, D] or [B, H, N, D]).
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


def use_component_major_mla_pd_layout(vllm_config: VllmConfig, *, impl: Any = None) -> bool:
    """Preserve direct connector layouts; single-child wrappers are validated on A3 Kimi DSpark."""
    if not supports_component_major_mla_pd(vllm_config):
        return False
    if getattr(vllm_config.kv_transfer_config, "kv_connector", None) != "MultiConnector":
        return True
    # Post-load uses the layer's saved PCP state. The runner checks physical PCP before looking up the layer.
    use_pcp = getattr(impl, "use_pcp", None)
    if use_pcp is None:
        use_pcp = vllm_config.parallel_config.prefill_context_parallel_size > 1
    return (
        vllm_config.model_config.hf_config.model_type == "kimi_k31"
        and vllm_config.speculative_config is not None
        and vllm_config.speculative_config.method == "dspark"
        and vllm_config.parallel_config.pipeline_parallel_size == 1
        and not use_pcp
        and get_ascend_device_type() == AscendDeviceType.A3
    )


def supports_strided_mla_cache(
    vllm_config: VllmConfig,
    attn_module: AttentionLayerBase | None,
    kv_cache_spec: KVCacheSpec,
    *,
    require_workspace: bool = True,
) -> bool:
    """Share the writer contract between post-load weights and cache allocation.

    Attention post-load hooks see upstream MLA specs before the runners add
    Ascend layout metadata, so inspect the geometry and layer markers directly.
    LoRA admission checks omit DCP workspaces allocated after model loading.
    """
    if not isinstance(attn_module, MLAAttention) or not isinstance(
        kv_cache_spec, (MLAAttentionSpec, SlidingWindowMLASpec)
    ):
        return False
    impl = getattr(attn_module, "impl", None)
    if (
        get_kv_cache_compression_ratio(kv_cache_spec) != 1
        or getattr(kv_cache_spec, "model_version", None) is not None
        or getattr(attn_module, "model_version", None) is not None
        or getattr(kv_cache_spec, "indexes_kv_by_block_stride", False)
        or getattr(attn_module, "indexes_kv_by_block_stride", False)
        or getattr(kv_cache_spec, "cache_sparse_sfa_c8", False)
        or not use_component_major_mla_pd_layout(vllm_config, impl=impl)
        or getattr(attn_module, "indexer", None) is not None
    ):
        return False
    if getattr(impl, "use_pcp", False) or getattr(impl, "is_pcp_decode_sharded", False):
        return False
    if require_workspace and getattr(impl, "use_dcp", False):
        buffers_are_sufficient = getattr(impl, "_dcp_current_kv_buffers_are_sufficient", None)
        if buffers_are_sufficient is None or getattr(impl, "_dcp_current_kv_buffers", None) is None:
            return False
        if not buffers_are_sufficient():
            return False
    if getattr(impl, "fa_quant_layer", False):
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


def flashmla_supports_band(ops: tuple[Callable, Callable]) -> bool:
    """Check the window keyword contract of both FlashMLA APIs.

    Pre-BAND wheels can export both APIs as well. The CANN PyTorch operator
    packets have generic Python signatures, so use their registered schemas.
    """
    for op in ops:
        if isinstance(op, OpOverloadPacket):
            op = getattr(op, "default", op)
        if isinstance(op, OpOverload):
            keywords = {argument.name for argument in op._schema.arguments}
        else:
            try:
                parameters = signature(op).parameters
            except (TypeError, ValueError):
                return False
            keywords = {
                name
                for name, parameter in parameters.items()
                if parameter.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
            }
        if not {"win_left", "win_right"} <= keywords:
            return False
    return True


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


def mark_fused_preprocess_lora_unsupported(
    impl: MLAAttentionImpl, path: str | None, *, indexer_wq_b: torch.nn.Module | None = None
) -> None:
    """Let LoRA dispatch reject selected projections whose base weights are read directly."""
    for layer in (getattr(impl, "fused_qkv_a_proj", None), getattr(impl, "q_proj", None), indexer_wq_b):
        if layer is not None:
            if path is None:
                layer.__dict__.pop("_fused_preprocess_lora_unsupported", None)
            else:
                layer._fused_preprocess_lora_unsupported = path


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


def in_full_cudagraph_mode(vllm_config: VllmConfig | None = None) -> bool:
    """True when the engine runs whole steps inside FULL cudagraphs.

    FULL graphs capture every op of the step, so the large-head layers are
    captured by the stock PagedAttention path and must keep the natural KV
    cache layout. Falls back to the current vLLM config when none is given.
    """
    if vllm_config is None:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
    compilation_config = getattr(vllm_config, "compilation_config", None)
    if compilation_config is None:
        return False
    cudagraph_mode = getattr(compilation_config, "cudagraph_mode", None)
    if cudagraph_mode is None:
        return False
    from vllm.config.compilation import CUDAGraphMode

    return cudagraph_mode == CUDAGraphMode.FULL


def in_full_decode_only_cudagraph_mode(vllm_config: VllmConfig | None = None) -> bool:
    """True when the engine captures decode-only steps inside ACLGraph.

    ``FULL_DECODE_ONLY`` captures decode graphs but runs prefill eagerly. The
    large-head group serves both through the expanded PagedAttention view so
    that a captured decode graph and its replay bind the same parameters.
    """
    if vllm_config is None:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
    compilation_config = getattr(vllm_config, "compilation_config", None)
    if compilation_config is None:
        return False
    cudagraph_mode = getattr(compilation_config, "cudagraph_mode", None)
    if cudagraph_mode is None:
        return False
    from vllm.config.compilation import CUDAGraphMode

    return cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY


def expand_pa_per_token_rows(metadata) -> bool:
    """Re-lay the large-head group's PagedAttention metadata as one query per row.

    ``torch_npu._npu_paged_attention`` is decode-only: it splits the query
    tensor evenly over the rows of ``context_lens``, so every row must hold
    exactly one query. FULL cudagraph steps do not satisfy that -- the MTP
    verify runs k+1 queries per request and prefills run many per request --
    and the op then silently returns wrong values (verified on NPU: a single
    multi-query row matches neither causal nor full-context attention, while
    one-query-per-row stays within bf16 noise of a torch reference for every
    context length tried).

    Splitting each request's query block into one row per token -- the row's
    context length being the request's computed prefix plus its own causal
    position -- restores exact causal attention with the same output row
    order. The expanded layout is written to ``pa_block_tables`` /
    ``pa_seq_lens`` only, never over ``block_tables`` / ``seq_lens``: FULL mode
    does not guarantee that every step is replayed from a graph, and a step
    that misses the capture sizes runs eagerly through the stock FIA path,
    which binds one block-table row per request. The per-request view
    therefore has to stay intact; only ``full_graph_pa`` and the PA param
    provider read the expanded fields. Zero-query rows (the pad row the runner
    appends) contribute no PA rows unless every real query is single-token, in
    which case the per-request view already is the one-query-per-row view.
    """
    if getattr(metadata, "pa_rows_expanded", False) and getattr(metadata, "pa_view_key", None) is None:
        # The view was already built by a caller that does not record the raw
        # query layout; there is nothing to compare, so keep it.
        return True
    block_tables = getattr(metadata, "block_tables", None)
    query_lengths = getattr(metadata, "actual_seq_lengths_q", None)
    seq_lens_list = getattr(metadata, "seq_lens_list", None)
    if block_tables is None or not query_lengths or not seq_lens_list:
        return False
    if len(query_lengths) != len(seq_lens_list):
        return False
    query_lens: list[int] = []
    prev = 0
    for end in query_lengths:
        query_lens.append(int(end) - prev)
        prev = int(end)
    num_tokens = int(query_lengths[-1])
    if sum(query_lens) != num_tokens:
        return False
    layout_key = (tuple(query_lens), tuple(seq_lens_list))
    if getattr(metadata, "pa_rows_expanded", False) and getattr(metadata, "pa_view_key", None) == layout_key:
        # The metadata is shared by every layer of the attention group and the
        # layout does not change within a step, so the expansion is built once.
        # A draft step that hands over a copied metadata with different lengths
        # produces a new key and is rebuilt.
        return True
    if query_lens and max(query_lens) <= 1:
        # Already one query per row (zero-query rows are padded graph rows that
        # still own a query row); the per-request view is exact, so the PA view
        # aliases it instead of copying.
        metadata.pa_block_tables = block_tables
        metadata.pa_seq_lens = getattr(metadata, "seq_lens", None)
        metadata.pa_rows_expanded = True
        metadata.pa_view_key = layout_key
        return True
    context_lens: list[int] = []
    for query_len, seq_len in zip(query_lens, seq_lens_list):
        if query_len <= 0:
            continue
        # seq_len counts the computed prefix plus this step's queries; the
        # query at index j therefore attends prefix + j + 1 KV positions.
        prefix = max(int(seq_len) - query_len, 0)
        context_lens.extend(prefix + j + 1 for j in range(query_len))
    if len(context_lens) != num_tokens:
        return False
    counts = torch.tensor(query_lens, dtype=torch.long, device=block_tables.device)
    metadata.pa_block_tables = block_tables.repeat_interleave(counts, dim=0)
    # The PagedAttention workspace query reads context_lens on the host, and it
    # is re-run on every graph replay in UpdatableGraph.update. Keep this on the
    # host (the stock PA path also hands the op its host seq_lens mirror): a
    # device tensor would force a sync at capture and replay time.
    metadata.pa_seq_lens = torch.tensor(context_lens, dtype=torch.int32)
    metadata.pa_rows_expanded = True
    metadata.pa_view_key = layout_key
    return True


def requires_contiguous_pa_kv_cache(layer, vllm_config: VllmConfig, spec: AttentionSpec) -> bool:
    """Require contiguous K/V only for unpadded ordinary Attention layers eligible for PA."""
    # Import lazily to avoid a circular dependency with attention_v1.
    from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl

    impl = getattr(layer, "impl", None)
    if type(impl) is not AscendAttentionBackendImpl:
        # The large-head backend captures its layers through the stock
        # PagedAttention path in FULL cudagraph mode, and that op needs
        # contiguous K/V components. This cannot ride on
        # using_paged_attention(): speculative decoding turns it off, even
        # though the verify step still runs through the paged path.
        from vllm_ascend.attention.attention_large_head import AscendLargeHeadAttentionBackendImpl

        return (
            type(impl) is AscendLargeHeadAttentionBackendImpl
            and getattr(vllm_config.model_config, "runner_type", None) != "pooling"
            and spec.page_size_bytes == spec.real_page_size_bytes
        )
    return (
        impl.sliding_window is None
        and getattr(vllm_config.model_config, "runner_type", None) != "pooling"
        and spec.page_size_bytes == spec.real_page_size_bytes
        and using_paged_attention(None, vllm_config, spec.head_size)
    )


def is_dcp_enabled(vllm_config: VllmConfig | None = None) -> bool:
    if vllm_config is None:
        vllm_config = get_current_vllm_config()
    return vllm_config.parallel_config.decode_context_parallel_size > 1


def is_replicated_draft_model_tag() -> bool:
    """DFlash and DSpark run the same draft queries on every PCP rank."""
    from vllm.compilation import backends

    return backends.model_tag in ("dflash_head", "dspark_head")


def is_pcp_enabled(vllm_config: VllmConfig | None = None) -> bool:
    """Whether to enable PCP for the attention layer being constructed.

    DFlash and DSpark set their model tag while loading the draft and
    creating its metadata builders. Outside those scopes this check sees
    the physical PCP size. Use ``pcp_partitioned`` for the current batch.
    """
    if vllm_config is None:
        vllm_config = get_current_vllm_config()
    return vllm_config.parallel_config.prefill_context_parallel_size > 1 and not is_replicated_draft_model_tag()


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

    # Target verification and the initial draft pass both use index zero.
    draft_index: int = 0

    # Ascend attaches a context to target batches. Main also marks dummy
    # batches that use partitioned slot mappings without a global context.
    _pcp_partitioned: bool = field(default=False, init=False, repr=False)

    @property
    def pcp_partitioned(self) -> bool:
        return self.pcp_context is not None or self._pcp_partitioned

    @pcp_partitioned.setter
    def pcp_partitioned(self, value: bool) -> None:
        self._pcp_partitioned = value

    def replace(self, **kwargs):
        if not vllm_version_is("0.36.0"):
            # dataclasses.replace would copy the derived True when switching
            # from a target context to replicated draft attention.
            kwargs.setdefault("pcp_partitioned", self._pcp_partitioned)
        return super().replace(**kwargs)

    # TODO: Remove it when vLLM no longer uses this function.
    def unpadded(self, num_actual_tokens: int, num_actual_reqs: int) -> "AscendCommonAttentionMetadata":
        # This only use to eagle now. It will be use to enforce_eager in future.
        # Helper to slice optional per-request tensors to ``num_actual_reqs``.
        def _slice_reqs(x):
            return x[:num_actual_reqs] if x is not None else None

        pcp_partitioned_extra = {} if vllm_version_is("0.36.0") else {"pcp_partitioned": self._pcp_partitioned}
        return AscendCommonAttentionMetadata(
            query_start_loc=self.query_start_loc[: num_actual_reqs + 1],
            query_start_loc_cpu=self.query_start_loc_cpu[: num_actual_reqs + 1],
            seq_lens=self.seq_lens[:num_actual_reqs],
            seq_lens_cpu=_slice_reqs(self.seq_lens_cpu),
            num_computed_tokens_cpu=_slice_reqs(self.num_computed_tokens_cpu),
            num_reqs=num_actual_reqs,
            num_actual_tokens=num_actual_tokens,
            max_query_len=self.max_query_len,
            pcp_context=self.pcp_context,
            **pcp_partitioned_extra,
            pcp_cache_group_idx=self.pcp_cache_group_idx,
            draft_index=self.draft_index,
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

    # PCP marks last-token recomputes as decode before partitioning. A short
    # local query can still be a fragment of a longer prefill.
    if getattr(common_attn_metadata, "pcp_partitioned", False):
        treat_short_extends_as_decodes = False
    elif is_pd_decode_recompute_scheduler_enabled():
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

    if common_attn_metadata.encoder_seq_lens is not None:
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


def derive_query_lengths(actual_seq_lengths_q: list[int] | None) -> list[int]:
    """Cumulative query ends -> per-request query lengths."""
    if not actual_seq_lengths_q:
        return []
    lengths: list[int] = []
    prev = 0
    for end in actual_seq_lengths_q:
        lengths.append(int(end) - prev)
        prev = int(end)
    return lengths


def uniform_query_len(actual_seq_lengths_q: list[int] | None) -> int | None:
    """Per-request query length when every request has the same value."""
    if not actual_seq_lengths_q:
        return None
    prev = 0
    query_len = int(actual_seq_lengths_q[0])
    for end in actual_seq_lengths_q:
        if int(end) - prev != query_len:
            return None
        prev = int(end)
    return query_len


def cumulative_q_lens(actual_seq_lengths_q: list[int], device: torch.device) -> torch.Tensor:
    """list[int] -> int32 device tensor for a cu_seqlens_q argument."""
    return torch.tensor([0, *actual_seq_lengths_q], dtype=torch.int32, device=device)


def max_query_len(actual_seq_lengths_q: list[int] | None) -> int:
    return max(derive_query_lengths(actual_seq_lengths_q), default=1)
