# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure ordinary GS32 decode graphs before automatic KV sizing."""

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
from vllm.v1.core.kv_cache_utils import get_kv_cache_config_from_groups, get_kv_cache_groups

from vllm_ascend.compilation import acl_graph


def supports_gs32_graph_memory_profile(runner) -> bool:
    """Keep the upstream pre-KV profiling revert for other execution paths.

    In particular, do not add another draft/lmhead TP collective capture
    (Ascend #11562). This probe is for the ordinary GS32 MRV2 FULL decode
    configuration, without compilation, offload, PD, LoRA or speculation.
    """
    config = runner.vllm_config
    parallel = config.parallel_config
    finegrained = runner.ascend_config.finegrained_tp_config
    return (
        runner.model_config.quantization == "vq2a8"
        and getattr(config.quant_config, "is_gs32", False)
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
    banks = [getattr(module, "vq2a8_weights", None) for module in runner.model.modules()]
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
        # Also release on a failed capture. GS32's Python owners must be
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
            probe.block_tables = None
            probe.jit_warmup_registry = None
            gc.collect()
            torch.npu.empty_cache()


def _minimal_kv_config(probe):
    # vLLM main plans KVCacheLayerConfig objects; 0.34 uses plain specs.
    layer_configs = getattr(probe, "get_kv_cache_layer_configs", None)
    specs = layer_configs() if callable(layer_configs) else probe.get_kv_cache_spec()
    groups = get_kv_cache_groups(probe.vllm_config, specs)
    # Decode dummy inputs need one page per request, plus the null page.
    # The shared DSV4 planner owns the physical byte geometry.
    probe.cache_config.num_gpu_blocks_override = probe.max_num_reqs + 1
    return get_kv_cache_config_from_groups(probe.vllm_config, groups, available_memory=0)


def _unique_storage_bytes(tensors) -> int:
    storages = {}
    for tensor in tensors:
        storage = tensor.untyped_storage()
        storages[storage.data_ptr()] = storage.nbytes()
    return sum(storages.values())


@torch.inference_mode()
def profile_gs32_graph_memory(runner) -> int:
    if not supports_gs32_graph_memory_profile(runner):
        return 0
    logger.info("Profiling GS32 decode graph memory with temporary KV before automatic KV allocation.")
    gc.collect()
    torch.npu.synchronize()
    torch.npu.empty_cache()
    before = MemorySnapshot(device=runner.device)
    torch.npu.reset_peak_memory_stats(runner.device)
    with _isolated_capture_state(runner) as probe:
        config = _minimal_kv_config(probe)
        probe.initialize_kv_cache(config)
        probe.cache_config.num_gpu_blocks = config.num_blocks
        kv_bytes = _unique_storage_bytes(probe.kv_caches)
        # Measure every configured bucket. Retained GS32 buffers scale with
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
    logger.info("GS32 decode graph/metadata reserve: %.2f GiB (temporary KV excluded).", extra / (1 << 30))
    return extra
