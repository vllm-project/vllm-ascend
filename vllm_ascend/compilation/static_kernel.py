# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import atexit
import logging
import os
import signal
from collections.abc import Callable
from enum import Enum

import torch
from vllm import envs
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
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


class StaticKernelMode(Enum):
    DISABLED = "disabled"
    FX = "enabled through single-worker model compilation"
    WARMUP = "enabled during graph warmup"


def _capture_topology_error(vllm_config: VllmConfig) -> str | None:
    parallel = vllm_config.parallel_config
    if parallel.pipeline_parallel_size > 1:
        return "Static kernel compilation during graph warmup requires PP=1"
    spec = vllm_config.speculative_config
    if spec is not None and not spec.enforce_eager:
        draft_parallel = spec.draft_parallel_config
        if draft_parallel is not None and draft_parallel.tensor_parallel_size != parallel.tensor_parallel_size:
            return "Static kernel compilation requires target and draft to use the same TP ranks"
    return None


def static_kernel_mode(vllm_config: VllmConfig, config: AscendCompilationConfig) -> StaticKernelMode:
    """Choose the owner of static compilation before constructing or loading an FX graph."""
    if not config.enable_static_kernel:
        return StaticKernelMode.DISABLED
    if not config.enable_npugraph_ex:
        return StaticKernelMode.WARMUP  # The existing explicit capture path validates its topology at startup.
    world = vllm_config.parallel_config.world_size_across_dp
    actual = torch.distributed.get_world_size() if torch.distributed.is_initialized() else world
    if actual == world == 1:
        return StaticKernelMode.FX
    # TorchNPU uses the default world for new_group, not the TP group of the
    # FX graph. Never turn local shape misses into collective operations.
    if (
        actual != world
        or _capture_topology_error(vllm_config) is not None
        or vllm_config.parallel_config.use_ubatching
        or vllm_config.is_mm_encoder_only
        or getattr(envs, "VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME", False)
    ):
        return StaticKernelMode.DISABLED
    return StaticKernelMode.WARMUP


def initialize_static_kernel_runtime(vllm_config: VllmConfig, *, capture: bool = False) -> None:
    if capture:
        if error := _capture_topology_error(vllm_config):
            raise RuntimeError(error)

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
        # The vendor collector may itself be recording a temporary ACL graph.
        if not torch.npu.is_current_stream_capturing():
            torch.npu.synchronize()

    compile_static_kernel(collect, config=options)
    if not forward_started:
        logger.warning("Static kernel compilation skipped operator collection. Running ordinary graph warmup.")
        forward_fn(CUDAGraphMode.NONE)


def release_static_kernels() -> None:
    """Release installed kernels after all participating workers have released their graphs."""
    from npugraph_ex._acl_concrete_graph.static_kernel import uninstall_static_kernel

    uninstall_static_kernel()
