# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project

from contextlib import AbstractContextManager

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu import model_runner as upstream
from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp as _dispatch_cg_and_sync_dp

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.utils import pad_num_tokens, vllm_version_is
from vllm_ascend.worker.utils import copy_kv_cache_blocks_inplace


# TODO: Remove once upstream GPUModelRunner dispatches sharded PCP decode with
# rank-local request counts.
def dispatch_cg_and_sync_dp(cudagraph_manager, num_reqs, num_tokens, uniform_token_count, *args, **kwargs):
    vllm_config = getattr(cudagraph_manager, "vllm_config", None)
    parallel_config = vllm_config.parallel_config if vllm_config is not None else None
    if uniform_token_count and parallel_config is not None and parallel_config.pcp_shard_decode_requests:
        # num_tokens is already the largest rank-local count, and each sharded
        # decode request stays whole on one rank.
        num_reqs = num_tokens // uniform_token_count
    if (
        vllm_config is not None
        and parallel_config.prefill_context_parallel_size == 1
        and vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.NONE
    ):
        num_tokens = pad_num_tokens(
            num_tokens,
            vllm_config,
            get_ascend_config().enable_shared_expert_dp,
        )
    return _dispatch_cg_and_sync_dp(cudagraph_manager, num_reqs, num_tokens, uniform_token_count, *args, **kwargs)


def _connector_compatible_kv_caches(
    kv_caches_dict: dict[str, object],
    kv_cache_config: KVCacheConfig,
) -> dict[str, object]:
    """Adapt Ascend per-layer tuple views for vLLM v0.36 KV connectors.

    Ascend attention and Mamba caches expose each layer as a tuple of component
    views, while vLLM v0.36 connectors expect one tensor (or a list of tensors)
    per layer and inspect ``.device`` and ``.untyped_storage()``. When the
    components share one backing allocation, expose one page-strided byte view
    per layer over its descriptor placement. Keep the runner-facing tuple
    views untouched; newer vLLM releases accept the tuple containers directly.
    """
    if not vllm_version_is("0.36.0") or not kv_cache_config.kv_cache_tensors:
        return kv_caches_dict

    placements = {
        layer_name: (tensor, layer_index)
        for tensor in kv_cache_config.kv_cache_tensors
        for layer_index, layer_name in enumerate(tensor.layers)
    }
    adapted: dict[str, object] = {}
    adapted_by_cache_id: dict[int, object] = {}
    for layer_name, cache in kv_caches_dict.items():
        if not isinstance(cache, tuple):
            adapted[layer_name] = cache
            continue
        if id(cache) in adapted_by_cache_id:
            adapted[layer_name] = adapted_by_cache_id[id(cache)]
            continue

        views = [view for view in cache if isinstance(view, torch.Tensor)]
        if not views or len(views) != sum(view is not None for view in cache):
            adapted[layer_name] = cache
            continue

        adapted_cache = None
        placement = placements.get(layer_name)
        first_storage = views[0].untyped_storage()
        shared_storage = all(
            view.untyped_storage().data_ptr() == first_storage.data_ptr()
            and view.untyped_storage().nbytes() == first_storage.nbytes()
            for view in views[1:]
        )
        if placement is not None and shared_storage:
            tensor, layer_index = placement
            num_blocks = kv_cache_config.num_blocks
            block_bytes = tensor.block_stride
            start = tensor.offset + layer_index * tensor.layer_stride
            layer_outermost = tensor.layer_stride >= num_blocks * block_bytes or tensor.layer_stride == 0
            raw = torch.empty(0, dtype=torch.int8, device=views[0].device).set_(first_storage)
            if (
                num_blocks > 0
                and block_bytes > 0
                and layer_outermost
                and start >= 0
                and start + num_blocks * block_bytes <= raw.numel()
            ):
                adapted_cache = torch.as_strided(raw, (num_blocks, block_bytes), (block_bytes, 1), start)

        if adapted_cache is None:
            if shared_storage or len(views) == 1:
                adapted_cache = views[0]
            else:
                adapted_cache = list(views)
        adapted[layer_name] = adapted_cache
        adapted_by_cache_id[id(cache)] = adapted_cache
    return adapted


# Adapted from vLLM ced6857afa GPUModelRunner.initialize_kv_cache.
def initialize_kv_cache(
    self,
    kv_cache_config: KVCacheConfig,
    is_profiling: bool = False,
    kv_cache_allocation_context: AbstractContextManager | None = None,
    extensible: bool = False,
) -> None:
    self.extensible_kv_cache = None
    if extensible:
        raise NotImplementedError("Extensible KV cache allocation is not supported on Ascend.")

    # GPUWorker finalizes the PD interleave before KV cache initialization.
    self.cp_interleave = self.parallel_config.cp_kv_cache_interleave_size
    kv_cache_config = upstream.deepcopy(kv_cache_config)
    self.kv_cache_config = kv_cache_config

    block_table_max_model_len = self.max_model_len
    if self.is_encoder_decoder:
        # Cross-attention block tables need to index encoder tokens, which
        # can exceed the decoder's max_model_len.
        block_table_max_model_len = max(
            block_table_max_model_len,
            self.scheduler_config.max_num_encoder_input_tokens,
            getattr(self.model_config.hf_config, "max_source_positions", 0),
        )

    block_sizes = []
    max_num_blocks_per_group = []
    slot_mapping_enabled = []
    dcp_sharded = []
    sliding_window_reach = []
    for kv_cache_group in kv_cache_config.kv_cache_groups:
        block_sizes.append(kv_cache_group.block_size)
        slot_mapping_enabled.append(kv_cache_group.uses_slot_mapping)
        dcp_sharded.append(kv_cache_group.dcp_sharded)
        sliding_window_reach.append(kv_cache_group.sliding_window_reach)
        max_num_blocks_per_group.append(kv_cache_group.block_table_width(self.vllm_config, block_table_max_model_len))

    target_attn_layer_names = None
    draft_attn_layer_names = None
    no_attn_metadata_layer_names: set[str] = set()
    if isinstance(self.speculator, upstream.DraftModelSpeculator):
        draft_attn_layer_names = self.speculator.draft_attn_layer_names
        # Adaptive verification validates target attention separately.
        target_attn_layer_names = {
            layer_name for group in self.kv_cache_config.kv_cache_groups for layer_name in group.layer_names
        } - draft_attn_layer_names
        if self.speculator.speculative_config.prefill_context_kv_only:
            no_attn_metadata_layer_names = draft_attn_layer_names
    # Metadata builders select attention kernels that need JIT warmup.
    with self.jit_warmup_registry.activate():
        (
            self.attn_groups,
            attn_cg_support,
            self.kernel_block_sizes,
        ) = upstream.init_attn_backend(
            self.kv_cache_config,
            self.vllm_config,
            self.device,
            draft_layer_names=draft_attn_layer_names,
            no_attn_metadata_layer_names=no_attn_metadata_layer_names,
        )
    additional_attn_cg_support = self.model_state.get_additional_cg_support()
    attn_cg_support = attn_cg_support.narrow(*additional_attn_cg_support)
    # Read the effective value from the loaded speculator. Without a confidence
    # head, upstream can provide confidence through its online estimator.
    self.adaptive_verification = upstream.maybe_create_adaptive_verification_manager(
        enable_adaptive_verification=getattr(self.speculator, "enable_adaptive_verification", False),
        attn_groups=self.attn_groups,
        req_states=self.req_states,
        query_start_loc=self.input_buffers.query_start_loc,
        num_bonus_tokens=self.model_state.num_new_sampled_tokens_per_step,
        max_total_logits=upstream.get_max_chunk_logits(self.vocab_size),
        vllm_config=self.vllm_config,
        target_layer_names=target_attn_layer_names,
        additional_attn_cg_support=additional_attn_cg_support,
        # Batch-sharded sampling builds its host-side all-to-all plan from
        # per-request logit counts, so it needs the device-side admitted draft
        # split whenever the adaptive budget binds.
        copy_admitted_drafts_to_host=self.batch_sharder is not None,
    )

    # V2 block tables now hold manager blocks. AttentionGroup maps each
    # backend's block table to the corresponding Ascend allocation view.
    self.block_tables = upstream.BlockTables(
        block_sizes=block_sizes,
        max_num_reqs=self.max_num_reqs,
        max_num_batched_tokens=self.max_num_tokens,
        max_num_blocks_per_group=max_num_blocks_per_group,
        device=self.device,
        slot_mapping_enabled=slot_mapping_enabled,
        cp_size=self.dcp_size,
        cp_rank=self.dcp_rank,
        cp_interleave=self.cp_interleave,
        dcp_sharded=dcp_sharded,
        sliding_window_reach=sliding_window_reach,
    )
    if self.pcp_manager is not None:
        self.pcp_manager.set_block_tables(self.block_tables)
    self.ubatch_runner = upstream.maybe_build_ubatch_runner(
        self.vllm_config,
        self.device,
        self.model_state,
        self.attn_groups,
        self.kv_cache_config,
        self.max_num_reqs,
    )
    if self.speculator is not None:
        self.speculator.pcp_manager = self.pcp_manager
    if vllm_version_is("0.36.0"):
        upstream.initialize_mamba_ssu_backend(
            self.vllm_config.mamba_config,
            self.kv_cache_config,
            use_replayssm=self.cache_config.use_replayssm,
        )
    else:
        upstream.initialize_mamba_ssu_backend(
            self.vllm_config.mamba_config,
            self.kv_cache_config,
            use_replayssm=self.cache_config.use_replayssm,
            device=self.device,
            target_layer_names=target_attn_layer_names,
        )
    breakable_cg = upstream.is_breakable_cudagraph_enabled(self.compilation_config)
    graph_kwargs = {"decode_query_lens": self.vllm_config.get_decode_cudagraph_query_lens(self.decode_query_len)}
    piecewise_capture_available = bool(breakable_cg or upstream.has_compiled_submodule(self.model))
    if self.adaptive_verification is not None:
        self.compilation_config.cudagraph_mode = upstream.resolve_adaptive_cudagraph_mode(
            self.compilation_config.cudagraph_mode,
            piecewise_capture_available=piecewise_capture_available,
        )
    cudagraph_mode = self.compilation_config.resolve_cudagraph_mode_and_sizes(
        attn_cg_support.min_cg_support,
        attn_cg_support.min_cg_attn_backend,
        self.decode_query_len,
        kv_cache_config=self.kv_cache_config,
        max_num_reqs=self.max_num_reqs,
        is_profiling=is_profiling,
        piecewise_capture_available=piecewise_capture_available,
    )
    self.cudagraph_manager = upstream.ModelCudaGraphManager(
        self.vllm_config,
        self.device,
        cudagraph_mode,
        **graph_kwargs,
        lora_capture_cases=self.lora_capture_cases,
        varlen_decode=self.adaptive_verification is not None,
        ubatch_runner=self.ubatch_runner,
    )
    if self.cache_config.kv_sharing_fast_prefill and self.pcp_manager is None:
        self.fast_prefill = upstream.FastPrefillHelper(self.cudagraph_manager, self.max_num_tokens)
    upstream.check_attention_cp_compatibility(self.vllm_config, target_attn_layer_names)
    if isinstance(self.speculator, upstream.DraftModelSpeculator):
        # HACK(woosuk)
        self.speculator.set_attn(
            self.model_state,
            self.kv_cache_config,
            self.block_tables,
            self.input_buffers,
            self.attn_groups,
            kernel_block_sizes=self.kernel_block_sizes,
        )
    if self.speculator is not None:
        # After set_attn, so the speculator can size its cudagraph mode
        # to its own attention support.
        if vllm_version_is("0.36.0"):
            self.speculator.init_cudagraph_manager(cudagraph_mode)
        else:
            # A full draft graph cannot hold the PCP sparse indexer, so the
            # draft runs eagerly on PCP (prefill) instances.
            draft_cudagraph_mode = cudagraph_mode
            if self.parallel_config.prefill_context_parallel_size > 1:
                draft_cudagraph_mode = CUDAGraphMode.NONE
            self.speculator.init_cudagraph_manager(draft_cudagraph_mode)

    # Capture warmup providers that depend on allocated KV-cache strides.
    # Ascend allocates the backend's kernel-block views directly.
    # Keep native mapping for HiSparse tensor views. The Ascend HiSparse
    # backend prepares Indexer tuples and handles their physical page stride.
    attn_groups = (
        (
            group
            for groups in self.attn_groups + getattr(self.speculator, "attn_groups", [])
            for group in groups
            if not isinstance(group.kv_cache_spec, AscendSFAIndexerCacheSpec)
        )
        if self.vllm_config.attention_config.hisparse_config is not None
        else ()
    )
    with self.jit_warmup_registry.activate():
        kv_caches_dict = upstream.init_kv_cache(
            self.compilation_config.static_forward_context,
            self.kv_cache_config,
            self.device,
            self.kernel_block_sizes,
            self.vllm_config,
            kv_cache_allocation_context=kv_cache_allocation_context,
            block_tables=self.block_tables,
            attn_groups=attn_groups,
            allocate=None,
        )
    register_sparse_kv_caches = getattr(self, "_register_sparse_kv_caches", None)
    if register_sparse_kv_caches is not None:
        register_sparse_kv_caches(kv_caches_dict)
    self.kv_caches = [
        tensor
        for cache in kv_caches_dict.values()
        for tensor in (cache if isinstance(cache, (tuple, list)) else (cache,))
        if tensor is not None and tensor.device == self.device
    ]
    if not is_profiling:
        # Mirror upstream core: consumers (e.g. xlite) need layer names to filter caches by spec.
        self.kv_caches_by_layer = kv_caches_dict
    self.model_state.initialize_kv_cache(self.kv_cache_config, self.block_tables)
    if is_profiling:
        self.kv_connector = upstream.NO_OP_KV_CONNECTOR
    else:
        self.kv_connector = upstream.get_kv_connector(
            self.vllm_config,
            self.kv_cache_config,
            _connector_compatible_kv_caches(kv_caches_dict, self.kv_cache_config),
            self.output_copy_stream,
        )
        # v0.36.0 hands the routed-experts AuxOutput connector back to the
        # caller, which the V2 NPUModelRunner then initializes itself. Main
        # attaches it to the runner and only reports whether it exists.
        if vllm_version_is("0.36.0"):
            if self.vllm_config.aux_output_config.enabled:
                if self.aux_output_connector is None:
                    self.aux_output_connector = upstream.get_aux_output_connector(  # type: ignore[call-arg]
                        self.model, self.vllm_config
                    )
                self.aux_output_connector.initialize_output_storage(kv_cache_config)
        elif (connector := upstream.attach_aux_output_connector(self)) is not None:  # type: ignore[attr-defined]
            connector.initialize_output_storage(kv_cache_config)


upstream.copy_kv_cache_blocks_inplace = copy_kv_cache_blocks_inplace

upstream.dispatch_cg_and_sync_dp = dispatch_cg_and_sync_dp

upstream.GPUModelRunner.initialize_kv_cache = initialize_kv_cache
