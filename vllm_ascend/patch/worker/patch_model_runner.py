# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project

from contextlib import AbstractContextManager

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import get_dp_group
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.dp_utils import should_skip_dp_coordination
from vllm.v1.worker.gpu import model_runner as upstream
from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp as _dispatch_cg_and_sync_dp

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.utils import is_drafter_moe_model, is_moe_model, pad_num_tokens, vllm_version_is
from vllm_ascend.worker.utils import copy_kv_cache_blocks_inplace


def _drafter_needs_matching_collectives(vllm_config) -> bool:
    """Whether the drafter's passes must run the same number of times on all DP ranks.

    The MC2/EP group spans the DP ranks (see ``init_ascend_model_parallel``),
    so a drafter that runs expert layers enqueues one EP/MC2 collective per
    pass on that group. If two DP ranks ran a different number of passes, the
    unmatched collective would hang the engine at the next synchronization
    point.

    A drafter without expert layers (a dense EAGLE3 draft model) has no such
    collective, so it keeps the rank-local K=0 fast path.
    """
    speculative_config = getattr(vllm_config, "speculative_config", None)
    if speculative_config is None:
        return False
    if not getattr(speculative_config, "num_speculative_tokens", 0):
        return False
    if getattr(speculative_config, "method", None) == "ngram":
        # Host-side proposer: there is no drafter forward that could mismatch.
        return False
    if getattr(speculative_config, "draft_model_config", None) is None:
        # MTP-style drafter: it runs the target's modules, so it inherits the
        # target's expert collectives.
        return is_moe_model(vllm_config)
    try:
        return is_drafter_moe_model(vllm_config)
    except Exception:
        # Unknown drafter shape: assume it dispatches experts, the safe side.
        return True


def _agree_skip_drafts_across_dp(local_allow_skip: bool) -> bool:
    """Agree the ``skip_drafts`` vote over the DP group, keeping upstream's rule.

    Upstream agrees on ``skip_drafts`` inside ``sync_cudagraph_and_dp_padding``:
    the flag travels in row 6 of the DP metadata tensor and the all-reduce over
    that tensor turns the per-rank value into a group-wide one, so the group
    skips the drafter only when every rank votes to skip. When the metadata
    all-reduce is skipped, upstream clones the rank's own column into the
    tensor instead, which leaves the vote rank-local.

    Reducing the vote on its own restores the upstream rule: the group skips the
    drafter exactly when all ranks can skip it. The optimization therefore
    survives, and every rank still makes the same decision. The reduction is a
    single int over the DP group, so the token counts stay rank-local - which is
    the reason the metadata all-reduce is skipped - and MC2 keeps its per-rank
    global batch size.
    """
    dp_group = get_dp_group()
    # The vote lives on the CPU, like the DP metadata tensor upstream reduces
    # (``torch.zeros(..., device="cpu")`` in ``sync_cudagraph_and_dp_padding``):
    # ``cpu_all_reduce_`` takes its gloo fast path for a CPU tensor and
    # otherwise falls back to a plain all-reduce over the gloo group, which
    # does not take a device tensor.
    vote = torch.zeros(1, dtype=torch.int32, device="cpu")
    vote[0] = 1 if local_allow_skip else 0
    dp_group.cpu_all_reduce_(vote)
    # Read the reduced vote out of the tensor directly, the way upstream reads
    # it out of the reduced metadata tensor (``torch.all(... == 1)``).
    return bool(vote[0] == dp_group.world_size)


def _dp_size(args: tuple, kwargs: dict) -> int:
    """The DP world size the upstream dispatch was called with."""
    if len(args) >= 1:
        return int(args[0])
    return int(kwargs.get("dp_size", 1))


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
    if (
        vllm_config is not None
        and should_skip_dp_coordination()
        and _drafter_needs_matching_collectives(vllm_config)
        and _dp_size(args, kwargs) > 1
        and kwargs.get("dp_sync_state") is None
    ):
        # The DP metadata all-reduce is skipped, so ``allow_skip_drafts`` stays
        # rank-local: upstream clones this rank's own column of the metadata
        # tensor instead of reducing it, and two DP ranks can disagree on
        # whether to run the drafter. The drafter's passes enqueue EP/MC2
        # collectives on a group that spans the DP ranks, so the disagreement
        # leaves unmatched collectives and the engine hangs.
        #
        # Agreeing the vote over the DP group restores exactly the decision the
        # skipped all-reduce would have produced: the group skips the drafter
        # only when every rank can skip it, and otherwise every rank runs it,
        # so the ranks enqueue the same number of collectives. ``skip_drafts``
        # is a pure optimization - it only tells the drafter that no scheduled
        # request can use the proposed drafts - so the decision does not change
        # the sampled tokens.
        #
        # Upstream's model runner passes ``allow_skip_drafts`` by keyword, so
        # the override cannot collide with a positional argument.
        kwargs["allow_skip_drafts"] = _agree_skip_drafts_across_dp(bool(kwargs.get("allow_skip_drafts", False)))
    return _dispatch_cg_and_sync_dp(cudagraph_manager, num_reqs, num_tokens, uniform_token_count, *args, **kwargs)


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
        if not vllm_version_is("0.34.0"):
            block_sizes.append(kv_cache_group.block_size)
            slot_mapping_enabled.append(kv_cache_group.uses_slot_mapping)
            dcp_sharded.append(kv_cache_group.dcp_sharded)
            sliding_window_reach.append(kv_cache_group.sliding_window_reach)
            max_num_blocks_per_group.append(
                kv_cache_group.block_table_width(self.vllm_config, block_table_max_model_len)
            )
            continue
        spec = kv_cache_group.kv_cache_spec
        block_sizes.append(spec.block_size)
        layer_spec = spec.first_spec if isinstance(spec, upstream.UniformTypeKVCacheSpecs) else spec
        slot_mapping_enabled.append(layer_spec.uses_slot_mapping)
        dcp_sharded.append(spec.dcp_sharded)
        sliding_window_reach.append(
            layer_spec.num_retained_tokens if isinstance(layer_spec, upstream.SlidingWindowSpec) else 0
        )
        # Let each cache type account for CP. Attention KV is DCP-sharded,
        # while Mamba/GDN recurrent state is replicated across DCP ranks.
        max_num_blocks = spec.max_num_blocks_per_req(self.vllm_config, block_table_max_model_len)
        # Preserve each cache type's alignment requirements after applying
        # its topology-aware block-table width.
        max_num_blocks = upstream.get_block_table_width(
            max_num_blocks,
            spec.block_size,
            token_alignment=spec.block_table_token_alignment,
        )
        max_num_blocks_per_group.append(max_num_blocks)

    target_attn_layer_names = None
    if isinstance(self.speculator, upstream.DraftModelSpeculator):
        # Adaptive verification validates target attention separately.
        target_attn_layer_names = {
            layer_name for group in self.kv_cache_config.kv_cache_groups for layer_name in group.layer_names
        } - self.speculator.draft_attn_layer_names
    draft_attn_layer_names = None
    if isinstance(self.speculator, upstream.DraftModelSpeculator):
        draft_attn_layer_names = self.speculator.draft_attn_layer_names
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
    upstream.initialize_mamba_ssu_backend(
        self.vllm_config.mamba_config,
        self.kv_cache_config,
        use_replayssm=self.cache_config.use_replayssm,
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
            **({} if vllm_version_is("0.34.0") else {"kernel_block_sizes": self.kernel_block_sizes}),
        )
    if self.speculator is not None:
        # After set_attn, so the speculator can size its cudagraph mode
        # to its own attention support.
        self.speculator.init_cudagraph_manager(cudagraph_mode)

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
    if vllm_version_is("0.34.0"):
        # The release keeps trackers separate. Main includes them in the
        # Mamba cache views already held by self.kv_caches (vLLM #65510).
        self.replayssm_block_copy_tensors = upstream.get_replayssm_block_copy_tensors(
            self.compilation_config.static_forward_context
        )
    if is_profiling:
        self.kv_connector = upstream.NO_OP_KV_CONNECTOR
    else:
        self.kv_caches_by_layer = kv_caches_dict
        self.kv_connector = upstream.get_kv_connector(self.vllm_config, kv_caches_dict)
        # vLLM main carries routed-experts output through the AuxOutput
        # connector, which the V2 NPUModelRunner relies on via super().
        if self.vllm_config.aux_output_config.enabled:
            if self.aux_output_connector is None:
                self.aux_output_connector = upstream.get_aux_output_connector(  # type: ignore[call-arg]
                    self.model, self.vllm_config
                )
            self.aux_output_connector.initialize_output_storage(kv_cache_config)


upstream.copy_kv_cache_blocks_inplace = copy_kv_cache_blocks_inplace

upstream.dispatch_cg_and_sync_dp = dispatch_cg_and_sync_dp

upstream.GPUModelRunner.initialize_kv_cache = initialize_kv_cache
