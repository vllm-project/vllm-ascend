# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure ordinary W2A8 decode graphs before automatic KV sizing."""

import gc
from contextlib import contextmanager
from copy import copy

import torch
from vllm.compilation import breakable_cudagraph
from vllm.compilation.counter import compilation_counter
from vllm.config import set_current_vllm_config
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.logger import logger
from vllm.platforms import current_platform
from vllm.utils.mem_utils import MemorySnapshot
from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder
from vllm.v1.core.kv_cache_planning import get_kv_cache_groups_from_builder

from vllm_ascend.compilation import acl_graph
from vllm_ascend.quantization.utils import is_w2a8_quant
from vllm_ascend.utils import vllm_version_is

W2A8_MIN_GRAPH_MEMORY_RESERVE_BYTES = 4 * (1 << 30)
W2A8_PER_BUCKET_GRAPH_RESERVE_BYTES = 256 * (1 << 20)
W2A8_MAX_GRAPH_MEMORY_RESERVE_BYTES = 8 * (1 << 30)


def uses_w2a8_decode_graph_reserve(runner) -> bool:
    """Fallback static graph reserve when throwaway pre-KV probing is skipped (DP/PD/VLLM_COMPILE)."""
    config = runner.vllm_config
    return (
        is_w2a8_quant(config.quant_config)
        and not runner.model_config.enforce_eager
        and runner.cache_config.kv_cache_memory_bytes is None
        and runner.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
        and not runner.cudagraph_manager
    )


def estimate_w2a8_decode_graph_reserve(runner) -> int:
    capture_sizes = (
        getattr(runner.compilation_config, "decode_cudagraph_capture_request_sizes", None)
        or getattr(runner.compilation_config, "cudagraph_capture_sizes", None)
        or ()
    )
    bucket_count = len(capture_sizes)
    return min(
        W2A8_MAX_GRAPH_MEMORY_RESERVE_BYTES,
        max(W2A8_MIN_GRAPH_MEMORY_RESERVE_BYTES, bucket_count * W2A8_PER_BUCKET_GRAPH_RESERVE_BYTES),
    )


def supports_w2a8_graph_memory_profile(runner) -> bool:
    """Keep the upstream pre-KV profiling revert for other execution paths.

    In particular, do not add another draft/lmhead TP collective capture
    (Ascend #11562). This probe is for the ordinary W2A8 MRV2 FULL decode
    configuration, without compilation, offload, PD, LoRA or speculation.
    """
    config = runner.vllm_config
    parallel = config.parallel_config
    finegrained = runner.ascend_config.finegrained_tp_config
    return (
        is_w2a8_quant(config.quant_config)
        and runner.model_config.hf_text_config.model_type == "deepseek_v4"
        and not runner.model_config.enforce_eager
        and runner.cache_config.kv_cache_memory_bytes is None
        and runner.compilation_config.mode == CompilationMode.NONE
        and runner.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
        and not runner.cudagraph_manager
        and config.speculative_config is None
        and config.lora_config is None
        and config.kv_transfer_config is None
        and parallel.pipeline_parallel_size == parallel.data_parallel_size == 1
        and parallel.prefill_context_parallel_size == parallel.decode_context_parallel_size == 1
        and not parallel.enable_eplb
        and not runner.ascend_config.sparse_kv_offload_config.enabled
        and not runner.ascend_config.multistream_dsv4_dsa_overlap
        and not runner.ascend_config.dump_config_path
        and finegrained.lmhead_tensor_parallel_size <= 1
        and finegrained.oproj_tensor_parallel_size <= 1
        and finegrained.mlp_tensor_parallel_size <= 1
        and not breakable_cudagraph.is_breakable_cudagraph_enabled()
    )


@contextmanager
def _isolated_capture_state(runner):
    # capture_model scopes each forward with set_forward_context. Its
    # `capturing` extra belongs to that context, not to process-global state;
    # do not access the forward-context proxy during startup or teardown.
    # The real runner and weights stay resident. Only initialization-owned
    # metadata/KV/graphs belong to this shallow copy; never reuse its graphs
    # with the final KV addresses. A fresh registry avoids retaining its KV
    # strides in warmup-provider closures on the real runner.
    probe = copy(runner)
    probe.model_state = copy(runner.model_state)
    probe.vllm_config = copy(runner.vllm_config)
    probe.cache_config = copy(runner.cache_config)
    probe.compilation_config = copy(runner.compilation_config)
    probe.vllm_config.cache_config = probe.cache_config
    probe.vllm_config.compilation_config = probe.compilation_config
    probe.model_state.vllm_config = probe.vllm_config
    probe.jit_warmup_registry = type(runner.jit_warmup_registry)(probe.vllm_config)
    layers = list(runner.compilation_config.static_forward_context.values())
    caches = [(layer, layer.kv_cache) for layer in layers if hasattr(layer, "kv_cache")]
    banks = [getattr(module, "w2a8_weights", None) for module in runner.model.modules()]
    banks = [bank for bank in banks if bank is not None]
    owners = [
        (bank, len(bank.capture_owners), bank.full_ffn_graph_captures, bank.full_ffn_submissions) for bank in banks
    ]
    platform = type(current_platform)
    saved_pool = platform._global_graph_pool
    saved_params = acl_graph._graph_params
    counters = (compilation_counter.num_cudagraph_captured, compilation_counter.num_gpu_runner_capture_triggers)
    platform._global_graph_pool = current_platform.graph_pool_handle()
    acl_graph._graph_params = None
    try:
        with set_current_vllm_config(probe.vllm_config):
            yield probe
    finally:
        # Also release on a failed capture. W2A8's Python owners must be
        # dropped as well as graph objects, or the throwaway pool stays live.
        try:
            torch.npu.synchronize()
        finally:
            for bank, length, captures, submissions in owners:
                del bank.capture_owners[length:]
                bank.full_ffn_graph_captures = captures
                bank.full_ffn_submissions = submissions
            for layer, cache in caches:
                layer.kv_cache = cache
            acl_graph._graph_params = saved_params
            platform._global_graph_pool = saved_pool
            compilation_counter.num_cudagraph_captured, compilation_counter.num_gpu_runner_capture_triggers = counters
            # The caller still holds probe until the with statement exits.
            # Break manager -> probe cycles before collecting the throwaway pool.
            probe.cudagraph_manager = None
            probe.model_state = None
            probe.attn_groups = []
            probe.kv_caches = []
            probe.kv_caches_by_layer = {}
            probe.kv_cache_config = None
            probe.block_tables = None
            probe.jit_warmup_registry = None
            gc.collect()
            torch.npu.empty_cache()


def _minimal_kv_config(probe):
    # Match the runner and planner's versioned contract: 0.34 takes specs,
    # while main takes layer configs that also carry allocation metadata.
    if vllm_version_is("0.34.0"):
        kv_cache_layers = probe.get_kv_cache_spec()
    else:
        kv_cache_layers = probe.get_kv_cache_layer_configs()
    builder = get_kv_cache_config_builder(probe.vllm_config)
    groups = get_kv_cache_groups_from_builder(builder, probe.vllm_config, kv_cache_layers)
    # Decode dummy inputs need one page per request, plus the null page.
    # The shared DSV4 planner owns the physical byte geometry.
    probe.cache_config.num_gpu_blocks_override = probe.max_num_reqs + 1
    return builder.get_kv_cache_config_from_groups(
        probe.vllm_config, groups, num_blocks=probe.cache_config.num_gpu_blocks_override
    )


def _unique_storage_bytes(tensors) -> int:
    storages = {}
    for tensor in tensors:
        storage = tensor.untyped_storage()
        storages[storage.data_ptr()] = storage.nbytes()
    return sum(storages.values())


@torch.inference_mode()
def profile_w2a8_graph_memory(runner) -> int:
    if not supports_w2a8_graph_memory_profile(runner):
        if uses_w2a8_decode_graph_reserve(runner):
            reserve = estimate_w2a8_decode_graph_reserve(runner)
            logger.info(
                "Reserving %.2f GiB for W2A8 decode graph capture before automatic KV allocation.",
                reserve / (1 << 30),
            )
            return reserve
        return 0
    logger.info("Profiling W2A8 decode graph memory with temporary KV before automatic KV allocation.")
    gc.collect()
    torch.npu.synchronize()
    torch.npu.empty_cache()
    before = MemorySnapshot(device=runner.device)
    torch.npu.reset_peak_memory_stats(runner.device)
    with _isolated_capture_state(runner) as probe:
        config = _minimal_kv_config(probe)
        # Allocate the same KV/attention/graph state without publishing a data
        # plane. The shallow probe shares the live auxiliary-output connector;
        # initializing its store here would orphan it during formal KV setup.
        probe.initialize_kv_cache(config, is_profiling=True)
        probe.cache_config.num_gpu_blocks = config.num_blocks
        kv_bytes = _unique_storage_bytes(probe.kv_caches)
        # Measure every configured bucket. Retained W2A8 buffers scale with
        # the bucket, so a two-graph linear extrapolation is not appropriate.
        probe.capture_model(profile_only=True)
        torch.npu.synchronize()
        after = MemorySnapshot(device=runner.device)
        peak_reserved = torch.npu.memory_stats(runner.device)["reserved_bytes.all.peak"]
        # Include allocator pool slack, eager capture warmup and metadata
        # allocated after the ordinary skip-attention profile. Temporary KV
        # is excluded once, by physical storage rather than aliased views.
        extra = max(
            0, peak_reserved - before.torch_memory + max(0, after.non_torch_memory - before.non_torch_memory) - kv_bytes
        )
    logger.info("W2A8 decode graph/metadata reserve: %.2f GiB (temporary KV excluded).", extra / (1 << 30))
    return extra
