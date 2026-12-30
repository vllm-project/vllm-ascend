from collections.abc import Iterable
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import torch
from vllm.compilation import breakable_cudagraph
from vllm.logger import logger
from vllm.v1.worker.utils import AttentionGroup, KVBlockZeroer

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.mxfp_v_scale import MXFPScalePages
from vllm_ascend.compilation.updatable_graph import UpdatableGraph
from vllm_ascend.utils import super_kernel_scope, weak_ref_tensor, weak_ref_tensors


class AscendV2KVBlockZeroer(KVBlockZeroer):
    """Zero V2 caches whose forward-context binding is a tensor tuple/list.

    Upstream's V2 zeroer only walks ``torch.Tensor`` bindings. Ascend attention
    caches can expose ``(key_cache, value_cache)`` (and component-major MLA)
    as multiple logical views. Build one upstream zeroer per component; this
    also keeps views sharing one backing storage from being skipped. Layers
    declare component indices to preserve in ``static_kv_cache_components``.
    """

    def __init__(
        self,
        device: torch.device,
        attn_groups_iter: Iterable[AttentionGroup],
        kernel_block_sizes: list[int],
        static_forward_context: dict[str, Any],
        num_blocks: int,
        runner_only_attn_layers: set[str] | None = None,
        excluded_cache_components: set[tuple[str, int]] | None = None,
    ) -> None:
        # The upstream constructor changed between v0.28 and main. Set the two
        # fields consumed by this subclass directly, then delegate each logical
        # component to the version-specific upstream constructor below.
        self.device = device
        self._meta = None
        runner_only_attn_layers = runner_only_attn_layers or set()
        excluded_cache_components = set(excluded_cache_components or ())
        groups = list(attn_groups_iter)
        layer_caches: dict[str, Any] = {}
        for group in groups:
            for layer_name in group.layer_names:
                if layer_name in runner_only_attn_layers:
                    continue
                layer_obj = static_forward_context[layer_name]
                layer_caches[layer_name] = layer_obj.kv_cache
                excluded_cache_components.update(
                    (layer_name, i) for i in getattr(layer_obj, "static_kv_cache_components", ())
                )
        component_count = 1
        for kv_cache in layer_caches.values():
            if isinstance(kv_cache, (tuple, list)):
                component_count = max(component_count, len(kv_cache))

        self._zeroers: list[KVBlockZeroer] = []
        for component_id in range(component_count):
            component_groups: list[AttentionGroup] = []
            component_context: dict[str, Any] = {}
            for group in groups:
                layer_names: list[str] = []
                for layer_name in group.layer_names:
                    if layer_name in runner_only_attn_layers:
                        continue
                    # Preserve static layer data and offload scratch views at their original indices.
                    if (layer_name, component_id) in excluded_cache_components:
                        continue
                    kv_cache = layer_caches[layer_name]
                    component = None
                    if isinstance(kv_cache, torch.Tensor) and component_id == 0:
                        component = kv_cache
                    elif isinstance(kv_cache, (tuple, list)) and component_id < len(kv_cache):
                        component = kv_cache[component_id]
                    # Ascend Block Zeroer unpacks tuple/list KV caches; skip empty views to avoid zero-sized launches.
                    if isinstance(component, torch.Tensor) and component.numel() > 0:
                        layer_names.append(layer_name)
                        component_context[layer_name] = SimpleNamespace(kv_cache=component)
                if layer_names:
                    component_groups.append(replace(group, layer_names=layer_names))

            if not component_groups:
                continue
            self._zeroers.append(
                KVBlockZeroer(
                    device,
                    attn_groups_iter=component_groups,
                    kernel_block_sizes=kernel_block_sizes,
                    static_forward_context=component_context,
                    num_blocks=num_blocks,
                    runner_only_attn_layers=runner_only_attn_layers,
                )
            )

    def zero_block_ids(self, block_ids: list[int]) -> None:
        if not block_ids:
            return
        for zeroer in self._zeroers:
            zeroer.zero_block_ids(block_ids)

    def warmup(self, num_kv_blocks: int) -> None:
        for zeroer in self._zeroers:
            zeroer.warmup(num_kv_blocks)


class DSparkBlockZeroer(KVBlockZeroer):
    """Route a flat scheduler zeroing list to two disjoint ID spaces."""

    def __init__(self, target: KVBlockZeroer, draft: KVBlockZeroer, target_blocks: int, draft_blocks: int) -> None:
        self.target = target
        self.draft = draft
        self._draft_base = target_blocks
        self._limit = target_blocks + draft_blocks

    def zero_block_ids(self, block_ids: list[int]) -> None:
        # Validate the full batch before touching either pool. A single
        # explicit zero clears both null pages. Neither allocator issues it.
        target_ids = []
        draft_ids = []
        for block_id in block_ids:
            if block_id < 0 or block_id == self._draft_base or block_id >= self._limit:
                raise IndexError(f"Invalid DSpark zeroing block ID: {block_id}")
            if block_id < self._draft_base:
                target_ids.append(block_id)
                if block_id == 0:
                    draft_ids.append(0)
            else:
                draft_ids.append(block_id - self._draft_base)
        if target_ids:
            self.target.zero_block_ids(target_ids)
        if draft_ids:
            self.draft.zero_block_ids(draft_ids)

    def warmup(self, num_kv_blocks: int) -> None:
        self.target.warmup(num_kv_blocks)
        self.draft.warmup(num_kv_blocks)


# TODO(vllm-project/vllm-ascend#24634): Remove once QFA accepts per-channel V scales directly.
class MXFPVScaleBlockZeroer(KVBlockZeroer):
    """Refill dense MXFP V scales after zeroing recycled shared pages."""

    def __init__(self, zeroer: KVBlockZeroer, scale_pages: MXFPScalePages) -> None:
        self.delegate = zeroer
        self._scale_pages = scale_pages

    def zero_block_ids(self, block_ids: list[int]) -> None:
        if not block_ids:
            return
        self._scale_pages.validate(block_ids)
        self.delegate.zero_block_ids(block_ids)
        self._scale_pages.refill(block_ids)

    def warmup(self, num_kv_blocks: int) -> None:
        self.delegate.warmup(num_kv_blocks)


if TYPE_CHECKING:
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner


@contextmanager
def torch_cuda_wrapper():
    try:
        torch.cuda.Event = torch.npu.Event
        torch.cuda.Stream = torch.npu.Stream
        torch.cuda.stream = torch.npu.stream
        torch.cuda.default_stream = torch.npu.default_stream
        torch.cuda.current_stream = torch.npu.current_stream
        from vllm.v1.worker.gpu import cudagraph_utils, model_runner, pp_utils

        # vLLM #73039 shares a CUDA thread-local stream cache between
        # MRv2 and graph capture. NPU stream switches bypass that cache.
        model_runner.current_stream = torch.npu.current_stream
        pp_utils.current_stream = torch.npu.current_stream
        cudagraph_utils.current_stream = torch.npu.current_stream
        torch.cuda.graph_pool_handle = torch.npu.graph_pool_handle
        torch.cuda.CUDAGraph = UpdatableGraph
        torch.cuda.graph = torch_npu_graph_wrapper
        torch.cuda.synchronize = torch.npu.synchronize
        torch.cuda.set_stream = torch.npu.set_stream
        torch.cuda.current_device = torch.npu.current_device
        torch.cuda.mem_get_info = torch.npu.mem_get_info
        # GPU V2 prefetch/offload calls this CUDA API during load_model.
        torch.cuda.is_current_stream_capturing = torch.npu.is_current_stream_capturing
        breakable_cudagraph.weak_ref_tensor = weak_ref_tensor
        breakable_cudagraph.weak_ref_tensors = weak_ref_tensors
        logger.info_once("Wrapping torch.cuda with torch.npu.")
        yield
    finally:
        pass


@contextmanager
def communicator_switch():
    import vllm.distributed.device_communicators.cuda_communicator

    from vllm_ascend.distributed.device_communicators.npu_communicator import NPUCommunicator

    CudaCommunicator = vllm.distributed.device_communicators.cuda_communicator.CudaCommunicator
    vllm.distributed.device_communicators.cuda_communicator.CudaCommunicator = NPUCommunicator
    logger.debug("Switched CudaCommunicator -> NPUCommunicator for graph capture.")

    try:
        yield
    finally:
        vllm.distributed.device_communicators.cuda_communicator.CudaCommunicator = CudaCommunicator
        logger.debug("Restored CudaCommunicator after graph capture.")


@contextmanager
def torch_npu_graph_wrapper(*args, **kwargs):
    enable_super_kernel = get_ascend_config().ascend_compilation_config.enable_super_kernel
    graph = args[0] if args else (kwargs.get("cuda_graph") or kwargs.get("graph"))
    capture: AbstractContextManager[None] = nullcontext()
    if isinstance(graph, UpdatableGraph):
        from vllm_ascend.hisparse.urma_prefetch import has_active_resources

        if has_active_resources():
            from vllm_ascend.hisparse.urma_sync import capture_scope

            capture = capture_scope(graph)

    with capture, torch.npu.graph(*args, **kwargs), super_kernel_scope("full_model", enable_super_kernel):
        yield
    if enable_super_kernel and graph is not None:
        graph.super_kernel_optimize()
        logger.info_once("Super kernel optimization is enabled for ACL graph capture.")


def prepare_v41_source_rope(runner: "NPUModelRunner") -> None:
    """Prepare V4.1 RoPE and stable PCP buffer owners before capture."""
    # Lazy imports avoid the model/cache registration cycle.
    from vllm_ascend.attention.context_parallel.dsa_v41_cp import AscendDSAV41PCPMetadataBuilder
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41MetadataBuilder

    pcp_builders = []
    for groups in runner.attn_groups:
        for attn_group in groups:
            for builder in attn_group.metadata_builders:
                if isinstance(builder, AscendDSAV41MetadataBuilder):
                    builder.prepare_source_rope()
                if isinstance(builder, AscendDSAV41PCPMetadataBuilder):
                    pcp_builders.append(builder)
    AscendDSAV41PCPMetadataBuilder.prepare_shared_buffers(pcp_builders)
