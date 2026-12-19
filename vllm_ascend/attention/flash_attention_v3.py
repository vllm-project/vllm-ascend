# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Dense Ascend attention using flash-attention-npu's device-side FA3 tiling."""

from dataclasses import dataclass, field
from enum import Enum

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
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_ascend.attention.utils import AscendCommonAttentionMetadata, notify_kv_cache_written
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


@dataclass
class AscendFlashAttentionMetadata(AttentionMetadata):
    num_actual_tokens: int
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    block_tables: torch.Tensor
    slot_mapping: torch.Tensor
    max_query_len: int
    causal: bool

    # spec -> tiling tensor consumed by each layer's forward. In graph mode this
    # aliases the builder's cache dictionary for the current graph_key; eager
    # execution owns a fresh dictionary. This field only references tiling storage.
    scheduler_metadata: dict[tuple, torch.Tensor] = field(default_factory=dict)


_FA3_WARMUP_KEYS: set[tuple] = set()


def _initialize_fa3_scheduler(device: torch.device, scheduler_specs: set[tuple], block_size: int) -> None:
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
    for num_heads, num_kv_heads, head_size, dtype, _scale, softcap, sliding_window in scheduler_specs:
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


def _mask_retired_dflash_pages(
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    pages: torch.Tensor,
    dst: torch.Tensor,
    page_size: int,
    window: int,
) -> torch.Tensor:
    """Redirect pages entirely before the earliest live query's causal window."""
    first_q = (seq_lens - (query_start_loc[1:] - query_start_loc[:-1])).view(-1, 1)
    # Use the last fully populated page before Q. Short contexts need no remap.
    valid = ((first_q // page_size) - 1).clamp(0, block_tables.shape[1] - 1)
    replacement = block_tables.gather(1, valid.long())
    retired = pages < ((first_q - (window - 1)).clamp_min(0) // page_size)
    return torch.where(retired, replacement, block_tables, out=dst)


class AscendFlashAttentionMetadataBuilder(AttentionMetadataBuilder[AscendFlashAttentionMetadata]):
    # Per-request query offsets let one paged call handle mixed prefill/decode
    # and multi-token verification in the existing request order.
    reorder_batch_threshold = None

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.device = device
        self.max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        self.capture_sizes = set(vllm_config.compilation_config.cudagraph_capture_sizes or [])
        self.capture_query_len = None
        if vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY:
            speculative = vllm_config.speculative_config
            self.capture_query_len = 1 + (speculative.num_speculative_tokens if speculative else 0)
        self.block_size = kv_cache_spec.block_size
        # Deduplicate layer parameters so identical layers share one tiling call.
        self._a3_qwen_dflash = False
        self._swa_tables: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
        self.scheduler_specs = set()
        for name in layer_names:
            impl = vllm_config.compilation_config.static_forward_context[name].impl
            # Builders receive the worker allocation config after layout RPC.
            # Draft loaders may have copied CacheConfig (including dtype="auto");
            # bind the actual consumer to the same layout owner as allocation.
            impl.vllm_config = vllm_config
            self.scheduler_specs.add(
                (
                    impl.num_heads,
                    impl.num_kv_heads,
                    impl.head_size,
                    kv_cache_spec.dtype,
                    impl.scale,
                    impl.logits_soft_cap,
                    impl.sliding_window,
                )
            )
        # Two-level cache: scheduler_buffers[graph_key][spec] = tiling_tensor.
        # Outer key: (input-buffer addresses, captured token bound), identifying
        # the graph context. Its value is a dictionary, not a tiling tensor.
        # Inner key: the layer's operator spec (heads, head size, dtype, scale,
        # softcap). Its value is the device tiling tensor shared by matching layers.
        # scheduler_metadata aliases the selected inner dictionary, so writing
        # scheduler_metadata[spec] updates scheduler_buffers[graph_key][spec].
        # Retain these tensors across builds and copy new tiling into them to
        # preserve the device addresses recorded by graph capture.
        self.scheduler_buffers: dict[tuple, dict[tuple, torch.Tensor]] = {}

    @classmethod
    def get_cudagraph_support(cls, vllm_config: VllmConfig, kv_cache_spec: AttentionSpec) -> AttentionCGSupport:
        return AttentionCGSupport.ALWAYS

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
        if getattr(self, "_a3_qwen_dflash", False):
            # DFlash token buckets differ from target capture sizes. Keep each
            # source-address/shape pair stable even for padded replay batches.
            is_graph_capture_size = True
        # FA3 sizes split workspace from the per-request query bound. Using the
        # entire batch token count for decode overallocates by the batch size.
        # Prefill can share a token bucket but must retain its own query length.
        max_query_len = (
            min(num_input_tokens, self.capture_query_len or num_input_tokens)
            if is_graph_capture_size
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
            scheduler_metadata = {}
        for spec in self.scheduler_specs:
            # Match the layer configuration used by forward. Causality is a
            # runtime property and is also part of the graph storage key.
            num_heads, num_kv_heads, head_size, dtype, scale, softcap, sliding_window = spec
            # AICPU tiling runs once per layout, before entering the model graph.
            # The operator's auxiliary-stream events cannot themselves be
            # captured on all CANN releases. This still consumes device lengths
            # asynchronously and requires no host-side per-layer graph updates.
            tiling = get_scheduler_metadata(
                # Inactive slots must not participate in FlashDecode's
                # min-Q/task count, even when runner buffers include padding.
                batch_size=active_reqs,
                max_seqlen_q=max_query_len,
                max_seqlen_k=block_tables.shape[1] * self.block_size,
                num_heads_q=num_heads,
                num_heads_kv=num_kv_heads,
                headdim=head_size,
                cache_seqlens=seq_lens,
                qkv_dtype=dtype,
                cu_seqlens_q=query_start_loc,
                page_size=self.block_size,
                causal=common.causal,
                window_size=_get_window_size(sliding_window, common.causal),
                has_softcap=softcap != 0.0,
                num_splits=0,
            )
            if spec in scheduler_metadata:
                buffer = scheduler_metadata[spec]
                if tiling.numel() * tiling.element_size() > buffer.untyped_storage().nbytes():
                    raise RuntimeError("FA3 scheduler metadata exceeds its graph-stable buffer capacity")
                buffer.resize_(tiling.shape).copy_(tiling)
            elif is_graph_capture_size:
                # 950 metadata appends an int32 KV offset per request. Reserve
                # that tail once so changing active batch size keeps the address.
                reserve = self.max_num_reqs * common.seq_lens.element_size()
                buffer = tiling.new_empty(tiling.numel() + reserve)
                scheduler_metadata[spec] = buffer[: tiling.numel()].copy_(tiling)
            else:
                scheduler_metadata[spec] = tiling
        if (
            getattr(self, "_a3_qwen_dflash", False)
            and self.block_size == 128
            and common.causal
            and self.scheduler_specs
            and all(s[-1] == 2048 for s in self.scheduler_specs)
        ):
            # Keep graph addresses stable. A3 FA3 may fetch an entire 512-token
            # tile on the left, including retired SWA pages. A zero score does
            # not suppress NaNs in V. Alias only pages wholly outside the union
            # of the query windows to an already filled page within that union.
            if graph_key not in self._swa_tables:
                self._swa_tables[graph_key] = (
                    block_tables.new_empty((self.max_num_reqs, block_tables.size(1))),
                    torch.arange(block_tables.size(1), device=block_tables.device, dtype=block_tables.dtype).view(
                        1, -1
                    ),
                )
            storage, pages = self._swa_tables[graph_key]
            block_tables = _mask_retired_dflash_pages(
                block_tables, seq_lens, query_start_loc, pages, storage[:active_reqs], self.block_size, 2048
            )
        return AscendFlashAttentionMetadata(
            num_actual_tokens=common.num_actual_tokens,
            query_start_loc=query_start_loc,
            seq_lens=seq_lens,
            block_tables=block_tables,
            slot_mapping=common.slot_mapping[: common.num_actual_tokens],
            max_query_len=max_query_len,
            causal=common.causal,
            scheduler_metadata=scheduler_metadata,
        )

    def build_for_graph_capture(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        attn_state: Enum | None = None,
    ) -> AscendFlashAttentionMetadata:
        # Ascend speculative proposers use this entry point. The main model
        # runner uses the inherited build_for_cudagraph_capture, which also
        # calls build directly. FA3 uses paged attention for all scheduling
        # states, so neither capture path needs to consume attn_state.
        return self.build(0, common_attn_metadata)


class AscendFlashAttentionImpl(AttentionImpl[AscendFlashAttentionMetadata]):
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
            spec = (
                self.num_heads,
                self.num_kv_heads,
                self.head_size,
                config.model_config.dtype,
                self.scale,
                self.logits_soft_cap,
                self.sliding_window,
            )
            _initialize_fa3_scheduler(
                torch.device("npu", torch.npu.current_device()),
                {spec},
                config.cache_config.block_size or 128,
            )

    @property
    def use_hnd_kv_cache(self) -> bool:
        # Paged HND/BNBD storage: [num_blocks, num_kv_heads, block_size, head_dim].
        return _uses_hnd_kv_cache(self.vllm_config)

    @staticmethod
    def update_graph_params(
        update_stream,
        forward_context,
        num_tokens,
        vllm_config,
        speculative_config=None,
        draft_attn_metadatas=None,
    ):
        # The metadata builder updates FA3 inputs and device tiling in place
        # before replay; no host-side attention tasks need to be updated.
        pass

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
            num_tokens = attn_metadata.num_actual_tokens
            self.do_kv_cache_update(
                layer,
                key[:num_tokens],
                value[:num_tokens],
                kv_cache,
                attn_metadata.slot_mapping[:num_tokens],
            )
        scheduler_key = (
            self.num_heads,
            self.num_kv_heads,
            self.head_size,
            query.dtype,
            self.scale,
            self.logits_soft_cap,
            self.sliding_window,
        )
        # The A3 ABI expects a logical BBND view:
        # [num_blocks, block_size, num_kv_heads, head_dim]. For HND caches,
        # transpose exposes that view over physical BNBD storage without a
        # copy; the strides and connector-visible storage remain unchanged.
        k_cache, v_cache = kv_cache[0], kv_cache[1]
        if self.use_hnd_kv_cache:
            k_cache = k_cache.transpose(1, 2)
            v_cache = v_cache.transpose(1, 2)
        with attention_transfer_window():
            result = flash_attn_with_kvcache(
                query,
                k_cache,
                v_cache,
                cache_seqlens=attn_metadata.seq_lens,
                page_table=attn_metadata.block_tables,
                cu_seqlens_q=attn_metadata.query_start_loc,
                max_seqlen_q=attn_metadata.max_query_len,
                softmax_scale=self.scale,
                causal=attn_metadata.causal,
                window_size=_get_window_size(self.sliding_window, attn_metadata.causal),
                softcap=self.logits_soft_cap,
                scheduler_metadata=attn_metadata.scheduler_metadata[scheduler_key],
                num_splits=0,
            )
            output.copy_(result)
        return output
