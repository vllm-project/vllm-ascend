# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import atexit
import logging
import os
import signal
from collections.abc import Callable
from typing import Any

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

_tracked_compiled_graphs: dict[int, Any] = {}
_static_kernel_compilation_frozen: bool = False


def _disarm_config_dict(cfg: Any) -> bool:
    if isinstance(cfg, dict) and cfg.get("static_kernel_compile"):
        cfg["static_kernel_compile"] = False
        return True
    return False


def _disarm_compiler_config(cfg: Any) -> bool:
    if cfg is None or isinstance(cfg, dict):
        return _disarm_config_dict(cfg)
    disarmed = False
    if hasattr(cfg, "static_kernel_compile"):
        try:
            if bool(cfg.static_kernel_compile):
                cfg.static_kernel_compile = False
                disarmed = True
        except Exception:
            logger.debug("Failed to disarm static_kernel_compile on %r.", cfg, exc_info=True)
    aclgraph_cfg = getattr(getattr(cfg, "experimental_config", None), "aclgraph", None)
    if aclgraph_cfg is not None and getattr(aclgraph_cfg, "_aclnn_static_shape_kernel", False):
        try:
            aclgraph_cfg._aclnn_static_shape_kernel = False
            disarmed = True
        except Exception:
            logger.debug("Failed to disarm _aclnn_static_shape_kernel on %r.", aclgraph_cfg, exc_info=True)
    return disarmed


def _disarm_callable_globals(fn: Any) -> bool:
    fn_globals = getattr(fn, "__globals__", None)
    if not isinstance(fn_globals, dict):
        return False
    disarmed = _disarm_config_dict(fn_globals.get("compile_configs"))
    acl_graph = fn_globals.get("acl_graph")
    if acl_graph is not None:
        if _disarm_config_dict(getattr(acl_graph, "_config", None)):
            disarmed = True
        if _disarm_config_dict(getattr(acl_graph, "config", None)):
            disarmed = True
    return disarmed


def _disarm_static_kernel_graph(graph: Any) -> bool:
    disarmed = _disarm_callable_globals(graph)
    if _disarm_compiler_config(getattr(graph, "_config", None)):
        disarmed = True
    if _disarm_compiler_config(getattr(graph, "config", None)):
        disarmed = True

    for attr in ("run_kernel", "runner", "execution_kernel"):
        child = getattr(graph, attr, None)
        if child is None or child is graph:
            continue
        if _disarm_callable_globals(child):
            disarmed = True
        if _disarm_compiler_config(getattr(child, "_config", None)):
            disarmed = True
        if _disarm_compiler_config(getattr(child, "config", None)):
            disarmed = True
        exec_kernel = getattr(child, "execution_kernel", None)
        if exec_kernel is not None and exec_kernel is not child:
            if _disarm_callable_globals(exec_kernel):
                disarmed = True
        for mgr_attr in ("_aclgraph_manager", "graph"):
            mgr = getattr(child, mgr_attr, None)
            if mgr is not None and mgr is not child:
                if _disarm_config_dict(getattr(mgr, "_config", None)):
                    disarmed = True
                if _disarm_config_dict(getattr(mgr, "config", None)):
                    disarmed = True
    return disarmed


def is_static_kernel_compilation_frozen() -> bool:
    return _static_kernel_compilation_frozen


def register_static_kernel_compiled_graph(graph: Any) -> None:
    """Track a compiled npugraph_ex graph so static kernel compilation can be
    disarmed once startup graph capture completes."""
    if graph is None:
        return
    if _static_kernel_compilation_frozen:
        _disarm_static_kernel_graph(graph)
        return
    _tracked_compiled_graphs[id(graph)] = graph


def freeze_static_kernel_compilation() -> int:
    """Disable eager-path static kernel compilation after graph capture completes.

    Under ``enable_npugraph_ex=True`` with ``enable_static_kernel=True``,
    ``AclGraph.__call__`` keeps invoking ``run_eagerly_compile()`` on every
    uncaptured eager/mixed-batch step whose token count falls in ``sym_range``
    (for example draft-decode sizes shared with target/speculator prefill
    graphs). Freezing compilation after ``capture_model()`` preserves all
    already-installed static/super kernels while preventing 30s+ synchronous
    ``op_compiler`` stalls during live serving.
    """
    global _static_kernel_compilation_frozen
    _static_kernel_compilation_frozen = True
    disarmed = 0
    for graph in list(_tracked_compiled_graphs.values()):
        if _disarm_static_kernel_graph(graph):
            disarmed += 1
    _tracked_compiled_graphs.clear()
    logger.info("Frozen npugraph_ex static kernel compilation after graph capture (%d graph(s) disarmed).", disarmed)
    return disarmed


def reset_static_kernel_compilation_state() -> None:
    global _static_kernel_compilation_frozen
    _static_kernel_compilation_frozen = False
    _tracked_compiled_graphs.clear()


def initialize_static_kernel_runtime(vllm_config: VllmConfig, *, capture: bool = False) -> None:
    # Unfreeze without clearing `_tracked_compiled_graphs`: speculative decoding
    # and multimodal models invoke `AscendCompiler.initialize_cache()` once per
    # compiled model (e.g. target backbone + draft/MTP head), so clearing here
    # would drop earlier graphs before `freeze_static_kernel_compilation()` runs.
    global _static_kernel_compilation_frozen
    _static_kernel_compilation_frozen = False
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
    reset_static_kernel_compilation_state()
    from npugraph_ex._acl_concrete_graph.static_kernel import uninstall_static_kernel

    uninstall_static_kernel()
