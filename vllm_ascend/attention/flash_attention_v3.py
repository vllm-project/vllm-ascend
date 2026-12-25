# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Dense Ascend attention using flash-attention-npu's device-side FA3 tiling."""

from dataclasses import dataclass, field
from typing import ClassVar

import torch
import vllm.envs as envs_vllm
from flash_attn_npu_3 import (  # type: ignore[import-not-found,import-untyped]
    flash_attn_with_kvcache,
    get_scheduler_metadata,
)
from vllm.config import CUDAGraphMode, VllmConfig, get_current_vllm_config_or_none
from vllm.logger import logger
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionLayer,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionType,
)
from vllm.v1.attention.ops.pcp import _gather_prefill_cache_inputs
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.attention.backend_selector import is_dflash_fa3_enabled
from vllm_ascend.attention.context_parallel.common_cp import get_cp_max_num_reqs, get_pcp_num_replicated_tokens
from vllm_ascend.attention.utils import (
    AscendCommonAttentionMetadata,
    KVCacheRuntimeShapes,
    is_pcp_enabled,
    notify_kv_cache_written,
    split_decodes_and_prefills,
)
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import attention_transfer_window


def _get_window_size(sliding_window: int | None, causal: bool) -> tuple[int, int]:
    """Convert the configured token count to FA's inclusive left/right distances."""
    if sliding_window is None:
        return (-1, -1)
    return (sliding_window - 1, 0 if causal else sliding_window - 1)


def _uses_hnd_kv_cache(config: VllmConfig | None = None) -> bool:
    # The engine resolves the connector preference and sends it to workers
    # after model construction, before cache allocation. Do not freeze the
    # layout in the attention implementation's constructor.
    if config is None:
        config = get_current_vllm_config_or_none()
    if config is not None and getattr(config.cache_config, "kv_cache_layout", None) is not None:
        return config.cache_config.get_resolved_kv_cache_layout().name in ("LBHNC", "HND", "BLHNC")
    # Legacy runners and standalone callers may not have a resolved config.
    return envs_vllm.VLLM_KV_CACHE_LAYOUT in ("LBHNC", "HND", "BLHNC")


class AscendFlashAttentionBackend(AttentionBackend):
    accept_output_buffer = True
    # Both model runners use the attention layer's cache-update contract.
    # FA3 writes K/V inside forward, before reading the paged cache.
    forward_includes_kv_cache_update = True
    supported_dtypes = [torch.float16, torch.bfloat16]
    # FA3 reads FP16/BF16 KV caches on both target and draft models. C8 is unsupported.
    supported_kv_cache_dtypes = ["auto", "float16", "bfloat16"]

    # Keep AttentionBackend.supported_kv_cache_layouts() as None so FA3 drafts
    # remain compatible with heterogeneous DCP/DSpark and BLHNC layouts.
    @classmethod
    def get_runtime_shapes_and_dtypes(
        cls,
        spec: AttentionSpec,
        num_blocks: int,
        layout: KVCacheLayout = KVCacheLayout.LBNHC,
        kernel_block_size: int | None = None,
    ) -> tuple[KVCacheRuntimeShapes, tuple[torch.dtype, ...]]:
        """Describe FA3 K/V components using AscendAttentionBackend's dense layout."""
        return AscendAttentionBackend.get_runtime_shapes_and_dtypes(
            spec,
            num_blocks,
            layout=layout,
            kernel_block_size=kernel_block_size,
        )

    @staticmethod
    def get_name() -> str:
        return "CUSTOM"

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "",
    ) -> tuple[int, ...]:
        if _uses_hnd_kv_cache():
            return (2, num_blocks, num_kv_heads, block_size, head_size)
        return (2, num_blocks, block_size, num_kv_heads, head_size)

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int]:
        return [128]

    @staticmethod
    def get_impl_cls() -> type["AscendFlashAttentionImpl"]:
        return AscendFlashAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["AscendFlashAttentionMetadataBuilder"]:
        return AscendFlashAttentionMetadataBuilder


# A layer mask overrides the KV group's causal flag in both tiling and forward.
_SchedulerSpec = tuple[int, int, int, torch.dtype, float, float, int | None, bool | None]


class _DFlashInputs:
    """Graph-stable FA3 read buffers. The runner owns the live lengths, pages and write slots."""

    def __init__(self, lengths: torch.Tensor, pages: torch.Tensor, width: int, windows: set[int]):
        self.lengths = lengths
        self.pages = pages
        self.width = width
        # Runner offsets stop at the last live request. FA3 reads full rows even for padding.
        self.offsets = torch.arange(lengths.size(0) + 1, device=lengths.device, dtype=torch.int32) * width
        self.seq_lens = torch.empty_like(lengths)
        self.block_tables = torch.empty_like(pages)
        self.window_tables = {window: torch.empty_like(pages) for window in windows}
        self.columns = torch.arange(pages.shape[1], dtype=pages.dtype, device=pages.device)

    def update(self, block_size: int) -> None:
        torch.clamp_min(self.lengths, self.width, out=self.seq_lens)
        torch.mul(self.pages, self.lengths[:, None] > 0, out=self.block_tables)
        # A3 can fetch masked NaNs from retired V pages. Redirect only pages
        # entirely to the left of the first query's window.
        for window, table in self.window_tables.items():
            left = (self.seq_lens - self.width - (window - 1)).clamp_min(0)
            first = (left // block_size)[:, None]
            first_id = self.block_tables.gather(1, first.long())
            torch.where(self.columns < first, first_id, self.block_tables, out=table)


def _draft_kv_read_views(key: torch.Tensor, value: torch.Tensor, pages: torch.Tensor):
    # Packed K/V and alignment padding space logical pages apart. Expose the
    # physical pages without copying or changing the runner's write slots.
    page = key[0].numel()
    pitch, remainder = divmod(key.stride(0), page)
    if remainder or not key[0].is_contiguous() or key.stride() != value.stride():
        raise ValueError("DFlash FA3 requires matching K/V strides in whole pages")
    shape = (pitch * (key.size(0) - 1) + 1, *key.shape[1:])
    strides = (page, *key.stride()[1:])
    return key.as_strided(shape, strides), value.as_strided(shape, strides), pages * pitch


@dataclass
class AscendFlashAttentionMetadata(AttentionMetadata):
    num_actual_tokens: int
    num_input_tokens: int
    num_decode_tokens: int
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    block_tables: torch.Tensor
    slot_mapping: torch.Tensor
    max_query_len: int
    causal: bool
    pcp_partitioned: bool = False

    # spec -> tiling tensor consumed by each layer's forward. In graph mode this
    # aliases the builder's cache dictionary for the current graph_key; eager
    # execution owns a fresh dictionary. This field only references tiling storage.
    scheduler_metadata: dict[_SchedulerSpec, torch.Tensor] = field(default_factory=dict)
    draft_inputs: _DFlashInputs | None = None


_FA3_WARMUP_KEYS: set[tuple] = set()


def _initialize_fa3_scheduler(device: torch.device, scheduler_specs: set[_SchedulerSpec], block_size: int) -> None:
    """Initialize generic FA3 registration on the caller-validated NPU device.

    Registration belongs to the FA3 backend, irrespective of the model or
    speculative method. The constructor owns config and device eligibility.
    """
    key = (device.index, frozenset(scheduler_specs), block_size)
    if key in _FA3_WARMUP_KEYS:
        return
    # Complete native AICPU registration before model profiling. Deferring
    # registration until metadata-builder initialization can leave its load
    # task pending and block later synchronization during target warmup.
    torch.npu.synchronize(device)
    offsets = torch.arange(2, dtype=torch.int32, device=device)
    lengths = torch.ones(1, dtype=torch.int32, device=device)
    warmup_metadata = []
    for num_heads, num_kv_heads, head_size, dtype, _scale, softcap, sliding_window, _mask in scheduler_specs:
        warmup_metadata.append(
            get_scheduler_metadata(
                batch_size=1,
                max_seqlen_q=1,
                max_seqlen_k=block_size,
                num_heads_q=num_heads,
                num_heads_kv=num_kv_heads,
                headdim=head_size,
                cache_seqlens=lengths,
                qkv_dtype=dtype,
                cu_seqlens_q=offsets,
                page_size=block_size,
                causal=False,
                window_size=_get_window_size(sliding_window, False),
                has_softcap=softcap != 0.0,
                num_splits=0,
            )
        )
    # Retain all inputs/results until the asynchronous scheduler is done.
    torch.npu.synchronize(device)
    _FA3_WARMUP_KEYS.add(key)
    logger.info("FA3 scheduler initialization completed before model profiling.")


class AscendFlashAttentionMetadataBuilder(AttentionMetadataBuilder[AscendFlashAttentionMetadata]):
    # Per-request query offsets let one paged call handle mixed prefill/decode
    # and multi-token verification in the existing request order.
    reorder_batch_threshold: int | None = None
    _draft_inputs: dict[tuple, _DFlashInputs] | None = None

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.supports_draft_decode_metadata_update = True
        if is_pcp_enabled(vllm_config):
            self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
        self.device = device
        self.max_num_reqs = get_cp_max_num_reqs(vllm_config)
        self.capture_sizes = set(vllm_config.compilation_config.cudagraph_capture_sizes or [])
        self.capture_query_len = None
        if is_dflash_fa3_enabled(vllm_config):
            self._draft_inputs = {}
        elif vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY:
            speculative = vllm_config.speculative_config
            self.capture_query_len = 1 + (speculative.num_speculative_tokens if speculative else 0)
        self.block_size = kv_cache_spec.block_size
        # Deduplicate layer parameters so identical layers share one tiling call.
        self.scheduler_specs: set[_SchedulerSpec] = set()
        for name in layer_names:
            impl = vllm_config.compilation_config.static_forward_context[name].impl
            # Builders receive the worker allocation config after layout RPC.
            # Draft loaders may have copied CacheConfig (including dtype="auto");
            # bind the actual consumer to the same layout owner as allocation.
            impl.vllm_config = vllm_config
            if self._draft_inputs is not None:
                impl.draft_causal = self._draft_layer_causal(vllm_config, name)
            self.scheduler_specs.add(impl.scheduler_spec(kv_cache_spec.dtype))
        # Two-level cache: scheduler_buffers[graph_key][spec] = tiling_tensor.
        # Outer key: (input-buffer addresses, captured token bound), identifying
        # the graph context. Its value is a dictionary, not a tiling tensor.
        # Inner key: the layer's operator spec, including its window and mask.
        # scheduler_metadata aliases the selected inner dictionary, so writing
        # scheduler_metadata[spec] updates scheduler_buffers[graph_key][spec].
        # Retain these tensors across builds and copy new tiling into them to
        # preserve the device addresses recorded by graph capture.
        self.scheduler_buffers: dict[tuple, dict[_SchedulerSpec, torch.Tensor]] = {}

    @classmethod
    def get_cudagraph_support(cls, vllm_config: VllmConfig, kv_cache_spec: AttentionSpec) -> AttentionCGSupport:
        return AttentionCGSupport.ALWAYS

    @staticmethod
    def _draft_layer_causal(config: VllmConfig, name: str) -> bool | None:
        assert config.speculative_config is not None
        draft = config.speculative_config.draft_model_config.hf_config
        if not getattr(draft, "layer_types", None):
            return None  # Uniform drafts use the KV group's mask.
        from vllm.model_executor.models.qwen3_dflash import _dflash_layer_causal
        from vllm.model_executor.models.utils import extract_layer_index

        # DFlash numbers layers after the target. Reuse the model's resolver
        # so explicit mask overrides take precedence over the layer type.
        index = extract_layer_index(name) - config.model_config.get_total_num_hidden_layers()
        return _dflash_layer_causal(draft, index)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: AscendCommonAttentionMetadata,
        fast_build: bool = False,
    ) -> AscendFlashAttentionMetadata:
        common = common_attn_metadata
        num_reqs = common.num_reqs
        # The runner can append zero-length or dummy requests for graph padding.
        # Its CPU offsets identify the active prefix without a device sync.
        # Keep one empty request for dummy forwards: the operator requires B > 0.
        active_reqs = max(
            1,
            # With MTP graph padding, num_actual_tokens can exceed the last
            # CPU query offset, so searchsorted returns num_reqs + 1.
            # Clamp to num_reqs to match the available per-request metadata.
            min(
                num_reqs, int(torch.searchsorted(common.query_start_loc_cpu[: num_reqs + 1], common.num_actual_tokens))
            ),
        )
        # The runner owns graph-stable buffers. Device tiling limits reads to
        # active_reqs, so padding rows need neither copying nor sanitizing.
        query_start_loc = common.query_start_loc[: active_reqs + 1]
        seq_lens = common.seq_lens[:active_reqs]
        block_tables = common.block_table_tensor[:active_reqs]
        num_input_tokens = common.num_input_tokens or common.num_actual_tokens
        is_graph_capture_size = num_input_tokens in self.capture_sizes and (
            self.capture_query_len is None or common.max_query_len <= self.capture_query_len
        )
        # FA3 sizes split workspace from the per-request query bound. Using the
        # entire batch token count for decode overallocates by the batch size.
        # Prefill can share a token bucket but must retain its own query length.
        max_query_len = (
            min(num_input_tokens, self.capture_query_len or num_input_tokens)
            if is_graph_capture_size and self._draft_inputs is None
            else common.max_query_len
        )
        if is_graph_capture_size:
            # Distinct input buffers (including draft steps) and token buckets
            # must retain independent tiling storage even for identical specs.
            source_key = (query_start_loc.data_ptr(), seq_lens.data_ptr(), block_tables.data_ptr())
            graph_key = (source_key, num_input_tokens, max_query_len, common.causal)
            # Select the inner spec -> tensor dictionary. The assignment below
            # to scheduler_metadata[spec] also updates scheduler_buffers[graph_key].
            scheduler_metadata = self.scheduler_buffers.setdefault(graph_key, {})
        else:
            graph_key = None
            scheduler_metadata = {}

        # Rebuilding metadata for a mixed-backend graph must preserve its read addresses.
        draft_inputs = None
        if self._draft_inputs is not None:
            if graph_key is not None:
                draft_inputs = self._draft_inputs.get(graph_key)
            if draft_inputs is None:
                windows = {window for *_, window, _ in self.scheduler_specs if window is not None}
                draft_inputs = _DFlashInputs(seq_lens, block_tables, max_query_len, windows)
                if graph_key is not None:
                    self._draft_inputs[graph_key] = draft_inputs
            draft_inputs.update(self.block_size)
            query_start_loc = draft_inputs.offsets
            seq_lens, block_tables = draft_inputs.seq_lens, draft_inputs.block_tables

        for spec in self.scheduler_specs:
            tiling = self._get_scheduler_metadata(
                spec=spec,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                block_tables=block_tables,
                max_query_len=max_query_len,
                causal=common.causal,
            )
            if spec in scheduler_metadata:
                buffer = scheduler_metadata[spec]
                if tiling.numel() * tiling.element_size() > buffer.untyped_storage().nbytes():
                    raise RuntimeError("FA3 scheduler metadata exceeds its graph-stable buffer capacity")
                self._store_scheduler_metadata(buffer.resize_(tiling.shape), tiling)
            elif is_graph_capture_size:
                # 950 metadata appends an int32 KV offset per request. Reserve
                # that tail once so changing active batch size keeps the address.
                reserve = self.max_num_reqs * common.seq_lens.element_size()
                buffer = tiling.new_empty(tiling.numel() + reserve)
                scheduler_metadata[spec] = self._store_scheduler_metadata(buffer[: tiling.numel()], tiling)
            else:
                scheduler_metadata[spec] = tiling
        pcp_partitioned = common.pcp_partitioned
        num_decode_tokens = 0
        if pcp_partitioned:
            assert self.reorder_batch_threshold is not None
            _, _, num_decode_tokens, _ = split_decodes_and_prefills(
                common, decode_threshold=self.reorder_batch_threshold, treat_short_extends_as_decodes=False
            )
        return AscendFlashAttentionMetadata(
            num_actual_tokens=common.num_actual_tokens,
            num_input_tokens=num_input_tokens,
            num_decode_tokens=num_decode_tokens,
            query_start_loc=query_start_loc,
            seq_lens=seq_lens,
            block_tables=block_tables,
            slot_mapping=common.slot_mapping if pcp_partitioned else common.slot_mapping[: common.num_actual_tokens],
            pcp_partitioned=pcp_partitioned,
            max_query_len=max_query_len,
            causal=common.causal,
            scheduler_metadata=scheduler_metadata,
            draft_inputs=draft_inputs,
        )

    def _get_scheduler_metadata(
        self,
        *,
        spec: _SchedulerSpec,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        block_tables: torch.Tensor,
        max_query_len: int,
        causal: bool,
    ) -> torch.Tensor:
        num_heads, num_kv_heads, head_size, dtype, _scale, softcap, sliding_window, mask = spec
        if mask is not None:
            causal = mask
        return get_scheduler_metadata(
            batch_size=seq_lens.shape[0],
            max_seqlen_q=max_query_len,
            max_seqlen_k=block_tables.shape[1] * self.block_size,
            num_heads_q=num_heads,
            num_heads_kv=num_kv_heads,
            headdim=head_size,
            cache_seqlens=seq_lens,
            qkv_dtype=dtype,
            cu_seqlens_q=query_start_loc,
            page_size=self.block_size,
            causal=causal,
            window_size=_get_window_size(sliding_window, causal),
            has_softcap=softcap != 0.0,
            num_splits=0,
        )

    @staticmethod
    def _store_scheduler_metadata(buffer: torch.Tensor, tiling: torch.Tensor) -> torch.Tensor:
        return buffer.copy_(tiling)

    def update_draft_decode_metadata(self, metadata: AscendFlashAttentionMetadata) -> None:
        if metadata.draft_inputs is not None:
            metadata.draft_inputs.update(self.block_size)
        # The upstream loop owns the lengths and slot mappings. Record one
        # scheduler update per distinct layout before FA3 reads this step's KV.
        # build() can resize the view between batches. Within one captured
        # graph, the batch layout and sequence length bounds are fixed. KV
        # lengths can cross page boundaries, but the scheduler metadata must
        # keep the captured shape so we can refresh the same buffer in place.
        for spec, buffer in metadata.scheduler_metadata.items():
            tiling = self._get_scheduler_metadata(
                spec=spec,
                seq_lens=metadata.seq_lens,
                query_start_loc=metadata.query_start_loc,
                block_tables=metadata.block_tables,
                max_query_len=metadata.max_query_len,
                causal=metadata.causal,
            )
            self._store_scheduler_metadata(buffer, tiling)

    def build_for_cudagraph_capture(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
    ) -> AscendFlashAttentionMetadata:
        # Uniform draft graphs use their own query width (DSpark can use K,
        # rather than the target's K+1). Register the actual captured token
        # bucket so replay updates the same tiling storage the graph reads.
        # Otherwise an unconfigured bucket allocates a fresh tiling tensor
        # on each build while the graph retains its capture-time metadata.
        self.capture_sizes.add(common_attn_metadata.num_input_tokens)
        return self.build(0, common_attn_metadata)


class AscendFlashAttentionImpl(AttentionImpl[AscendFlashAttentionMetadata]):
    supports_pcp: ClassVar[bool] = True

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor = None,
        **kwargs,
    ):
        logger.info_once("Using Ascend FA3 attention backend.", scope="process")
        self.num_heads = num_heads
        self.num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.sliding_window = sliding_window
        self.draft_causal: bool | None = None
        self.kv_cache_dtype = kv_cache_dtype
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name
        # FA3 uses softcap=0.0 to disable logit capping. Explicit None from
        # vLLM must be normalized for both scheduler tiling and execution.
        self.logits_soft_cap = 0.0 if logits_soft_cap is None else logits_soft_cap
        config = get_current_vllm_config_or_none()
        # Keep the config reference, not the pre-negotiation layout value. The
        # worker records the resolved layout after model construction, and
        # DFlash context-KV writes need it outside set_current_vllm_config().
        self.vllm_config = config
        if config is not None and hasattr(torch, "npu") and torch.npu.is_available():
            # Every selected FA3 implementation completes native registration
            # before profiling, including non-speculative and DSpark users.
            # Keep availability checks here, before querying the current NPU.
            # DFlash maps hybrid manager blocks to the smaller FA3 kernel pages.
            page_size = AscendFlashAttentionBackend.get_supported_kernel_block_sizes()[0]
            if not is_dflash_fa3_enabled(config):
                page_size = config.cache_config.block_size or page_size
            _initialize_fa3_scheduler(
                torch.device("npu", torch.npu.current_device()),
                {self.scheduler_spec(config.model_config.dtype)},
                page_size,
            )

    def scheduler_spec(self, dtype: torch.dtype) -> _SchedulerSpec:
        return (
            self.num_heads,
            self.num_kv_heads,
            self.head_size,
            dtype,
            self.scale,
            self.logits_soft_cap,
            self.sliding_window,
            self.draft_causal,
        )

    @property
    def use_hnd_kv_cache(self) -> bool:
        # Paged HND/BNBD storage: [num_blocks, num_kv_heads, block_size, head_dim].
        return _uses_hnd_kv_cache(self.vllm_config)

    def do_kv_cache_update(
        self,
        layer: AttentionLayer,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        slot_mapping: torch.Tensor,
    ) -> None:
        # Also used by speculative proposers that insert context K/V separately.
        if self.kv_sharing_target_layer_name is not None:
            return
        DeviceOperator.reshape_and_cache(
            key=key,
            value=value,
            key_cache=kv_cache[0],
            value_cache=kv_cache[1],
            slot_mapping=slot_mapping,
            # The cache-write operator calls paged BNBD/HND storage "bnsd".
            use_bnsd=self.use_hnd_kv_cache,
        )
        notify_kv_cache_written(layer.layer_name)

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        kv_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        attn_metadata: AscendFlashAttentionMetadata | None,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert output is not None
        assert output_scale is None and output_block_scale is None
        assert layer._k_scale_float == 1.0 and layer._v_scale_float == 1.0
        # Both runners can profile the model before attention metadata exists.
        if attn_metadata is None:
            return output.fill_(0)
        if key is not None and value is not None:
            slot_mapping = attn_metadata.slot_mapping
            if attn_metadata.pcp_partitioned:
                num_input_tokens = attn_metadata.num_input_tokens
                (key, value), slot_mapping = _gather_prefill_cache_inputs(
                    (key[:num_input_tokens], value[:num_input_tokens]),
                    slot_mapping,
                    get_pcp_num_replicated_tokens(
                        attn_metadata.num_decode_tokens, self.vllm_config.parallel_config.pcp_shard_decode_requests
                    ),
                )
            else:
                key, value = key[: attn_metadata.num_actual_tokens], value[: attn_metadata.num_actual_tokens]
            self.do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)
        scheduler_key = self.scheduler_spec(query.dtype)
        causal = attn_metadata.causal if self.draft_causal is None else self.draft_causal
        # The A3 ABI expects a logical BBND view:
        # [num_blocks, block_size, num_kv_heads, head_dim]. For HND caches,
        # transpose exposes that view over physical BNBD storage without a
        # copy; the strides and connector-visible storage remain unchanged.
        k_cache, v_cache = kv_cache[0], kv_cache[1]
        page_table = attn_metadata.block_tables
        if attn_metadata.draft_inputs is not None:
            if self.sliding_window is not None:
                page_table = attn_metadata.draft_inputs.window_tables[self.sliding_window]
            if not k_cache.is_contiguous():
                k_cache, v_cache, page_table = _draft_kv_read_views(k_cache, v_cache, page_table)
        if self.use_hnd_kv_cache:
            k_cache = k_cache.transpose(1, 2)
            v_cache = v_cache.transpose(1, 2)
        with attention_transfer_window():
            result = flash_attn_with_kvcache(
                query,
                k_cache,
                v_cache,
                cache_seqlens=attn_metadata.seq_lens,
                page_table=page_table,
                cu_seqlens_q=attn_metadata.query_start_loc,
                max_seqlen_q=attn_metadata.max_query_len,
                softmax_scale=self.scale,
                causal=causal,
                window_size=_get_window_size(self.sliding_window, causal),
                softcap=self.logits_soft_cap,
                scheduler_metadata=attn_metadata.scheduler_metadata[scheduler_key],
                num_splits=0,
            )
            output.copy_(result)
        return output
