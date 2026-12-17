# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import atexit
import logging
import os
import signal
from collections.abc import Callable

import torch
from vllm import envs
from vllm.config import VllmConfig
from vllm.config.compilation import (
    CUDAGraphMode,
    decode_cudagraph_capture_max_tokens,
    decode_cudagraph_capture_shapes,
)
from vllm.distributed.parallel_state import get_node_count

from vllm_ascend.ascend_config import AscendCompilationConfig

logger = logging.getLogger(__name__)

# TODO: Temporary workaround. Remove this static kernel blacklist once these ops are supported.
STATIC_KERNEL_BLACKLIST = (
    "TopKV2",  # minimax-m3 910C
    "GenericBlockSparseAttention",  # minimax-m3 910C
    "QuantBatchMatmulV3",  # glm5.2 910C
    "TransposeQuantBatchMatMul",  # dsv4 950
    "QuantLightningIndexer",  # glm5.2 950
    "PoolKeyIndexer",  # glm5.3-flash
)


def get_parallel_draft_capture_token_sizes(vllm_config: VllmConfig) -> tuple[int, ...]:
    """Token sizes of the FULL graphs a parallel drafter captures.

    VllmConfig records target, one-token-draft and adaptive-verification graph
    token counts in ``cudagraph_capture_sizes``. Parallel drafters additionally
    capture uniform-query graphs (DFlash/DSpark query width K or K + 1, and the
    Ascend DFly wrapper), which that record does not include.
    """
    compilation_config = vllm_config.compilation_config
    if compilation_config.cudagraph_mode.decode_mode() != CUDAGraphMode.FULL:
        return ()
    speculative_config = vllm_config.speculative_config
    if speculative_config is None or speculative_config.enforce_eager:
        return ()
    speculator_config = speculative_config.speculator_config
    if not speculator_config.parallel_drafting:
        return ()

    max_num_seqs = vllm_config.scheduler_config.max_num_seqs
    base_method = speculator_config.base_method
    if base_method == "dfly":
        # AscendFlashDFlySpeculator fixes its width and capacity independently
        # of the checkpoint layout.
        width = speculative_config.num_speculative_tokens + 1
        max_num_reqs = min(max_num_seqs, vllm_config.scheduler_config.max_num_batched_tokens // width)
        query_lens = {width: max_num_reqs}
    else:
        width = getattr(speculator_config, "num_query_tokens", None)
        if width is None:
            if base_method == "dspark":
                hf_config = speculative_config.draft_model_config.hf_config
                width = speculative_config.num_speculative_tokens + (
                    0 if getattr(hf_config, "sample_from_anchor", True) else 1
                )
            elif base_method == "dflash":
                width = speculative_config.num_speculative_tokens + 1
            else:
                return ()
        query_lens = {width: max_num_seqs}
    if any(width <= 0 for width in query_lens):
        return ()
    request_sizes = list(compilation_config.decode_cudagraph_capture_request_sizes or ())
    if base_method == "dfly":
        max_num_reqs = max(query_lens.values())
        request_sizes = [size for size in request_sizes if 0 < size <= max_num_reqs]
    if not request_sizes:
        return ()

    shapes = decode_cudagraph_capture_shapes(
        request_sizes,
        query_lens,
        decode_cudagraph_capture_max_tokens(compilation_config),
    )
    return tuple(sorted({num_reqs * query_len for num_reqs, query_len in shapes}))


def get_static_kernel_capture_token_sizes(vllm_config: VllmConfig) -> list[int]:
    """Every token count that a captured target or draft graph can run with.

    vLLM resolves ``compilation_config.cudagraph_capture_sizes`` to the token
    count of every graph it captures, including one-token draft decodes
    (EAGLE/MTP) and adaptive-verification graphs. Add the uniform-query graphs
    of parallel drafters, which that record does not include.
    """
    compilation_config = vllm_config.compilation_config
    sizes = set(compilation_config.cudagraph_capture_sizes or ())
    sizes.update(get_parallel_draft_capture_token_sizes(vllm_config))
    return sorted(sizes)


def initialize_static_kernel_runtime(vllm_config: VllmConfig, *, capture: bool = False) -> None:
    if capture:
        parallel = vllm_config.parallel_config
        if parallel.pipeline_parallel_size > 1:
            raise RuntimeError("Static kernel compilation during graph warmup requires PP=1")
        spec = vllm_config.speculative_config
        if spec is not None and not spec.enforce_eager:
            draft_parallel = spec.draft_parallel_config
            if draft_parallel is not None and draft_parallel.tensor_parallel_size != parallel.tensor_parallel_size:
                raise RuntimeError("Static kernel compilation requires target and draft to use the same TP ranks")

        handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            import npugraph_ex
            from npugraph_ex._acl_concrete_graph import static_kernel
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
        atexit.unregister(npugraph_ex._finalize)
        if not static_kernel._use_process_isolation:
            raise RuntimeError("Capture-time static kernels require isolated installation support")

    if "LOCAL_WORLD_SIZE" not in os.environ:
        parallel_config = vllm_config.parallel_config
        local_world_size = parallel_config.local_world_size * parallel_config.data_parallel_size_local
        if parallel_config.data_parallel_external_lb:
            world_size = torch.distributed.get_world_size()
            if world_size != parallel_config.world_size_across_dp:
                raise RuntimeError("Static kernels require the complete DP worker world")
            local_world_size, remainder = divmod(world_size, get_node_count())
            if remainder:
                raise RuntimeError("Static kernels require equal worker counts on each node")
        os.environ["LOCAL_WORLD_SIZE"] = str(local_world_size)

    from npugraph_ex._acl_concrete_graph.static_kernel import _set_static_kernel_blacklist

    _set_static_kernel_blacklist(list(STATIC_KERNEL_BLACKLIST))


def prepare_static_kernels(forward_fn: Callable[[CUDAGraphMode], None], config: AscendCompilationConfig) -> None:
    from npugraph_ex._acl_concrete_graph.static_kernel import compile_static_kernel

    options = {
        "force_eager": True,
        "static_kernel_compile": True,
        "super_kernel_optimize": config.enable_super_kernel,
        "disable_static_kernel_compile_cache": envs.VLLM_DISABLE_COMPILE_CACHE,
    }
    forward_started = False

    def collect() -> None:
        nonlocal forward_started
        forward_started = True
        forward_fn(CUDAGraphMode.NONE)
        torch.npu.synchronize()

    compile_static_kernel(collect, config=options)
    if not forward_started:
        logger.warning("Static kernel compilation skipped operator collection. Running ordinary graph warmup.")
        forward_fn(CUDAGraphMode.NONE)


def release_static_kernels() -> None:
    """Release installed kernels after all participating workers have released their graphs."""
    from npugraph_ex._acl_concrete_graph.static_kernel import uninstall_static_kernel

    uninstall_static_kernel()
