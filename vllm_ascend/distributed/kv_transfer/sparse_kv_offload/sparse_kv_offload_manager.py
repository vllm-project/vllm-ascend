import contextlib
import os
import typing
from dataclasses import dataclass, field
from zlib import adler32

import numpy as np
import torch
import torch_npu

with contextlib.suppress(ImportError):
    # we should remove this after memfabric.offload is merged to master and available in ci machine.
    from memfabric_hybrid import offload  # type: ignore
from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.utils import CpuGpuBuffer

from vllm_ascend import envs
from vllm_ascend.ascend_config import SparseKVOffloadConfig, get_ascend_config

# Main BF16 cache:
# [k_cache, v_cache, k_cache_cpu, v_cache_cpu, topk_buffer_k, topk_buffer_v].
# Sparse LI C8 indexer caches are separate and
# remain device-resident, so they are not registered with this manager.
OFFLOAD_KV_CACHE_TUPLE_LEN = 6
OFFLOAD_K_CACHE_NPU_INDEX = 0
OFFLOAD_V_CACHE_NPU_INDEX = 1
OFFLOAD_K_CACHE_CPU_INDEX = 2
OFFLOAD_V_CACHE_CPU_INDEX = 3
OFFLOAD_TOPK_BUFFER_K_INDEX = 4
OFFLOAD_TOPK_BUFFER_V_INDEX = 5
OFFLOAD_STORE_PORT_BASE = 8500

FSA_EXTERNAL_PLAN_READY_MARKER = 0x5A45
FSA_PAIRED_SELECTION_COPY_MARKER = 0x5A56
FSA_WRITEBACK_MAX_TOKEN_CAPACITY = 1 << 31
FSA_SELECTION_MEMBERSHIP_MAP_INT16_COUNT = 16376
FSA_SELECTION_MEMBERSHIP_ALIGNMENT_INT16_COUNT = 16
FSA_SELECTION_MEMBERSHIP_CONTROL_INT16_COUNT = 8
FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT = (
    (FSA_SELECTION_MEMBERSHIP_MAP_INT16_COUNT + FSA_SELECTION_MEMBERSHIP_ALIGNMENT_INT16_COUNT - 1)
    // FSA_SELECTION_MEMBERSHIP_ALIGNMENT_INT16_COUNT
    * FSA_SELECTION_MEMBERSHIP_ALIGNMENT_INT16_COUNT
)
FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT = (
    (
        FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT
        + FSA_SELECTION_MEMBERSHIP_CONTROL_INT16_COUNT
        + FSA_SELECTION_MEMBERSHIP_ALIGNMENT_INT16_COUNT
        - 1
    )
    // FSA_SELECTION_MEMBERSHIP_ALIGNMENT_INT16_COUNT
    * FSA_SELECTION_MEMBERSHIP_ALIGNMENT_INT16_COUNT
)
FSA_SELECTION_MEMBERSHIP_REQUIRER_COLUMNS = (
    FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT + FSA_SELECTION_MEMBERSHIP_CONTROL_INT16_COUNT
)

# Head-dim caps for the npu_lim_copy_descriptors side-stream pre-copy kernel.
# They mirror LCD_KV_DIM_MAX / LCD_ROPE_DIM_MAX in
# csrc/attention/lim_copy_descriptors/op_kernel/lim_copy_descriptors.cpp; the
# manager validates the deployment against them so a kernel/Python mismatch
# fails loudly at configure time instead of corrupting GM at decode time.
FS_GROUP_KV_DIM_MAX = 512
FS_GROUP_ROPE_DIM_MAX = 64

# Sentinel for the lazily-resolved npu_lim_copy_descriptors operator handle.
_FS_COPY_OP_UNRESOLVED = object()


@dataclass
class _FSGroupRuntime:
    """Side-stream onboarding state for one shared-indexer selection group.

    ``plan_ready_event`` orders the side stream after the group's external
    plan (planner host callback + miss-plan NPU mirrors + TP broadcast) on
    ``fused_plan_stream``; ``done_events`` order each member's fused
    attention after its pre-copy. All objects are created once (outside
    graph capture) and reused every step. ``active_geometry`` carries the
    per-step ``[active_rows, block_table_width]`` kernel geometry and is
    rewritten on the side stream itself, so it stays private to this group
    (a later group's fill can never overwrite values an earlier group's
    in-flight kernel is still reading). ``last_launch_token`` holds the
    ForwardContext object of the forward pass that last launched this
    group's onboarding; members compare it against their own pass before
    taking the pre-onboarded path, so a pass whose owner never launched
    (e.g. a draft reuse step or a mixed prefill batch) falls back to inline
    miss resolution inside the fused attention operator.

    ``host_ptrs`` / ``dev_ptrs`` are static per member: the shared CPU pool
    GVA bases (source) and the NPU selection buffer bases (destination) as
    int64 [2] tensors, resolved once at configure time.
    """

    member_names: list[str]
    host_ptrs: dict[str, torch.Tensor]
    dev_ptrs: dict[str, torch.Tensor]
    plan_ready_event: object = None
    done_events: dict[str, object] = field(default_factory=dict)
    active_geometry: torch.Tensor | None = None
    # Per-num_tokens pinned host sources for active_geometry: host-scalar ->
    # NPU copies are synchronous aclrtMemcpy (uncapturable), so the geometry
    # travels as an async pinned->device copy instead. One pinned buffer per
    # capture size keeps each recorded graph reading its own constant source.
    geometry_host_buffers: dict = field(default_factory=dict)
    last_launch_token: object = None


_SUBSCRIBED_COMPUTE_STREAMS: set[object] = set()


def get_subscribed_compute_streams() -> set:
    return _SUBSCRIBED_COMPUTE_STREAMS


def allocate_kv_offload_topk_buffer_pair(
    vllm_config: VllmConfig,
    sparse_kv_offload_config: SparseKVOffloadConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    decode_width = 1
    if vllm_config.speculative_config is not None:
        decode_width += vllm_config.speculative_config.num_speculative_tokens

    topk_buffer_size = sparse_kv_offload_config.topk_buffer_size
    num_kv_heads = 1  # sparse kv offload only support sfa(mla) now.
    k_dim = vllm_config.model_config.hf_text_config.kv_lora_rank
    v_dim = vllm_config.model_config.hf_text_config.qk_rope_head_dim
    max_num_topk_rows = min(
        vllm_config.scheduler_config.max_num_batched_tokens,
        vllm_config.scheduler_config.max_num_seqs * decode_width,
    )
    topk_buffer_k_size_bytes = max_num_topk_rows * topk_buffer_size * num_kv_heads * k_dim * torch.bfloat16.itemsize
    topk_buffer_v_size_bytes = max_num_topk_rows * topk_buffer_size * num_kv_heads * v_dim * torch.bfloat16.itemsize
    # NOTE make sure to allocate k+v together and split them after allocate.
    # Refer to the comment in empty_aligned_int8_cpu_tensors for reason.
    topk_buffer_raw = torch.empty([topk_buffer_k_size_bytes + topk_buffer_v_size_bytes], dtype=torch.int8, device="npu")
    topk_buffer_k = (
        topk_buffer_raw[:topk_buffer_k_size_bytes]
        .view(torch.bfloat16)
        .view([max_num_topk_rows, topk_buffer_size, num_kv_heads, k_dim])
    )
    topk_buffer_v = (
        topk_buffer_raw[topk_buffer_k_size_bytes : topk_buffer_k_size_bytes + topk_buffer_v_size_bytes]
        .view(torch.bfloat16)
        .view([max_num_topk_rows, topk_buffer_size, num_kv_heads, v_dim])
    )
    return (topk_buffer_k, topk_buffer_v)


def allocate_kv_offload_topk_profile_buffers(
    kv_cache_spec: dict[str, KVCacheSpec],
    vllm_config: VllmConfig,
    sparse_kv_offload_config: SparseKVOffloadConfig,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    num_offload_layers = sum(bool(getattr(spec, "store_on_host", False)) for spec in kv_cache_spec.values())
    if num_offload_layers == 0:
        raise RuntimeError("Sparse KV offload profile did not find any host-resident SFA KV cache layers.")

    buffers = [
        allocate_kv_offload_topk_buffer_pair(vllm_config, sparse_kv_offload_config) for _ in range(num_offload_layers)
    ]
    buffer_bytes = sum(tensor.numel() * tensor.element_size() for buffer_pair in buffers for tensor in buffer_pair)
    logger.info_once(
        "Sparse KV offload reserved %.2f GiB of KV offload topk buffers across %d layers for profile run.",
        buffer_bytes / (1 << 30),
        num_offload_layers,
    )
    return buffers


_CPU_CACHE_ALIGNMENT = 2 * 1024 * 1024
# Worst-case 2 MiB-alignment waste per host layer (see empty_aligned_int8_cpu_tensors):
# 1x for rounding the raw buffer base address up to the alignment boundary, plus 1x tail
# padding for each of the two aligned tensors (k_cache_cpu, v_cache_cpu) whose sizes are
# rounded up to whole alignment chunks.
_CPU_CACHE_MAX_ALIGNMENT_OVERHEAD_PER_LAYER = 3 * _CPU_CACHE_ALIGNMENT
_VLLM_NULL_BLOCK_COUNT = 1


def empty_aligned_int8_cpu_tensors(
    sizes: list[int],
    alignment: int = _CPU_CACHE_ALIGNMENT,
) -> list[torch.Tensor]:
    """
    Allocate multiple int8 tensors with specified sizes,
    each aligned to specified alignment,
    and minimize the gap between each tensor's data_ptr.
    This is used for GLM-5.2 indexer reuse optimize:
    make sure that delta_k_cache_addrs and delta_v_cache_addrs
    between each two layers are the same,
    so we only need to add one delta_addr to the addr tensor of sparse_copy
    without need to mask k and v separately.
    Same reason that we allocate topk_buffer_k & topk_buffer_v together.
    """
    chunk_nums = [cdiv(size, alignment) for size in sizes]
    total_chunk_num = 1 + sum(chunk_nums)
    raw_tensor = offload.empty([total_chunk_num * alignment], dtype=torch.int8, pin_memory=True)
    base_addr = raw_tensor.data_ptr()
    if base_addr % alignment:
        base_addr = (base_addr // alignment + 1) * alignment
    base_offset = base_addr - raw_tensor.data_ptr()
    allocate_tensors = []
    for size, chunk_num in zip(sizes, chunk_nums):
        allocate_tensors.append(raw_tensor[base_offset : base_offset + size])
        base_offset += chunk_num * alignment
    return allocate_tensors


@dataclass(frozen=True)
class SparseKVOffloadMemoryBudget:
    npu_limit_blocks: int
    dram_limit_blocks: int
    workload_limit_blocks: int
    final_num_blocks: int
    final_planner_bytes: int
    planned_host_bytes: int
    planned_device_bytes: int
    host_alignment_reserve_bytes: int
    limiting_factor: str


def resolve_lru_workspace_threads(configured_threads: int, available_cpus: int) -> int:
    if configured_threads <= 0:
        raise ValueError("sparse_kv_offload_config.lru_max_threads must be positive")
    if available_cpus <= 0:
        raise ValueError("available_cpus must be positive")
    return min(configured_threads, available_cpus)


def _split_host_device_kv_specs(
    kv_cache_spec: dict[str, KVCacheSpec],
) -> tuple[list[KVCacheSpec], list[KVCacheSpec]]:
    if not kv_cache_spec:
        raise ValueError("Sparse KV offload requires a non-empty kv_cache_spec")
    host_specs: list[KVCacheSpec] = []
    device_specs: list[KVCacheSpec] = []
    for spec in kv_cache_spec.values():
        if getattr(spec, "store_on_host", False):
            host_specs.append(spec)
        else:
            device_specs.append(spec)
    if not host_specs:
        raise ValueError("Sparse KV offload requires at least one host KV cache spec")
    if not device_specs:
        raise ValueError("Sparse KV offload requires at least one device KV cache spec")
    block_sizes = {spec.block_size for spec in host_specs + device_specs}
    if len(block_sizes) != 1:
        raise ValueError(f"Sparse KV offload memory planning requires one shared block size, got {sorted(block_sizes)}")
    return host_specs, device_specs


def plan_sparse_kv_offload_memory(
    kv_cache_spec: dict[str, KVCacheSpec],
    vllm_config: VllmConfig,
    available_device_memory_bytes: int,
    dram_limit_bytes: int,
    keep_device_kv_cache: bool,
) -> SparseKVOffloadMemoryBudget:
    """Bound sparse KV offload blocks by NPU, DRAM, and active demand."""
    host_specs, device_specs = _split_host_device_kv_specs(kv_cache_spec)
    host_page_size_bytes = sum(spec.page_size_bytes for spec in host_specs)
    device_page_size_bytes = sum(spec.page_size_bytes for spec in device_specs)
    total_page_size_bytes = host_page_size_bytes + device_page_size_bytes

    host_alignment_reserve_bytes = len(host_specs) * _CPU_CACHE_MAX_ALIGNMENT_OVERHEAD_PER_LAYER
    usable_dram_bytes = max(dram_limit_bytes - host_alignment_reserve_bytes, 0)
    dram_limit_blocks = usable_dram_bytes // host_page_size_bytes

    npu_page_size_bytes = total_page_size_bytes if keep_device_kv_cache else device_page_size_bytes
    npu_limit_blocks = max(available_device_memory_bytes, 0) // npu_page_size_bytes

    max_blocks_per_request = max(
        cdiv(
            spec.max_memory_usage_bytes(vllm_config),
            spec.page_size_bytes,
        )
        for spec in host_specs + device_specs
    )
    workload_limit_blocks = max_blocks_per_request * vllm_config.scheduler_config.max_num_seqs + _VLLM_NULL_BLOCK_COUNT

    limits = {
        "npu": npu_limit_blocks,
        "dram": dram_limit_blocks,
        "workload": workload_limit_blocks,
    }
    if dram_limit_blocks < npu_limit_blocks:
        logger.warning_once(
            "Sparse KV offload: host DRAM budget allows only %d KV blocks while NPU "
            "memory could hold %d, so batch size / max_model_len capacity is limited "
            "by host memory. Consider increasing sparse_kv_offload_config."
            "dram_size_per_dp_GB (current budget %.2f GiB) to use more of the NPU "
            "capacity.",
            dram_limit_blocks,
            npu_limit_blocks,
            dram_limit_bytes / (1 << 30),
        )
    limiting_factor = min(limits, key=lambda name: limits[name])
    final_num_blocks = limits[limiting_factor]
    final_planner_bytes = final_num_blocks * total_page_size_bytes
    planned_host_bytes = final_num_blocks * host_page_size_bytes
    planned_device_bytes = final_num_blocks * npu_page_size_bytes
    return SparseKVOffloadMemoryBudget(
        npu_limit_blocks=npu_limit_blocks,
        dram_limit_blocks=dram_limit_blocks,
        workload_limit_blocks=workload_limit_blocks,
        final_num_blocks=final_num_blocks,
        final_planner_bytes=final_planner_bytes,
        planned_host_bytes=planned_host_bytes,
        planned_device_bytes=planned_device_bytes,
        host_alignment_reserve_bytes=host_alignment_reserve_bytes,
        limiting_factor=limiting_factor,
    )


def get_sparse_kv_offload_cpu_pool_size_bytes(
    kv_cache_config: KVCacheConfig,
) -> int:
    """Return a safe upper bound for aligned host KV allocations."""
    layer_specs: dict[str, KVCacheSpec] = {}
    for group in kv_cache_config.kv_cache_groups:
        if isinstance(group.kv_cache_spec, UniformTypeKVCacheSpecs):
            layer_specs.update(group.kv_cache_spec.kv_cache_specs)
        else:
            layer_specs.update((layer_name, group.kv_cache_spec) for layer_name in group.layer_names)
    host_specs = [spec for spec in layer_specs.values() if getattr(spec, "store_on_host", False)]
    if not host_specs:
        raise ValueError("Sparse KV offload requires host-resident KV cache specs")
    raw_host_bytes = kv_cache_config.num_blocks * sum(spec.page_size_bytes for spec in host_specs)
    alignment_reserve_bytes = len(host_specs) * _CPU_CACHE_MAX_ALIGNMENT_OVERHEAD_PER_LAYER
    return raw_host_bytes + alignment_reserve_bytes


def allocate_kv_cache_tensors_for_sparse_kv_offload(
    k_tensor_size: int,
    v_tensor_size: int,
    alignment: int,
    tp_rank: int,
    keep_device_kv_cache: bool,
    npu_kv_cache_allocate_func: typing.Callable,
):
    if tp_rank == 0:
        [k_tensor_cpu, v_tensor_cpu] = empty_aligned_int8_cpu_tensors(
            [k_tensor_size, v_tensor_size],
            alignment,
        )
    else:
        k_tensor_cpu = None
        v_tensor_cpu = None

    if keep_device_kv_cache:
        k_tensor = npu_kv_cache_allocate_func(
            k_tensor_size,
            alignment,
        )
        v_tensor = npu_kv_cache_allocate_func(
            v_tensor_size,
            alignment,
        )
    else:
        k_tensor = None
        v_tensor = None

    return (k_tensor, v_tensor, k_tensor_cpu, v_tensor_cpu, k_tensor_size + v_tensor_size)


def reshape_kv_cache_tensors_for_sparse_kv_offload(
    raw_cache_tensors: tuple,
    current_kv_cache_spec: AttentionSpec,
    attn_backend: type[AttentionBackend],
    tp_rank: int,
    vllm_config: VllmConfig,
    sparse_kv_offload_config: SparseKVOffloadConfig,
):
    raw_k_tensor, raw_v_tensor, raw_k_tensor_cpu, raw_v_tensor_cpu, sum_page_size_bytes = raw_cache_tensors
    assert sum_page_size_bytes % current_kv_cache_spec.page_size_bytes == 0
    num_blocks = sum_page_size_bytes // current_kv_cache_spec.page_size_bytes
    kv_cache_shape = attn_backend.get_kv_cache_shape(
        num_blocks,
        current_kv_cache_spec.block_size,
        current_kv_cache_spec.num_kv_heads,
        current_kv_cache_spec.head_size,
    )
    mla_num_blocks, mla_block_size, num_kv_heads, _ = kv_cache_shape
    k_dim = vllm_config.model_config.hf_text_config.kv_lora_rank
    v_dim = vllm_config.model_config.hf_text_config.qk_rope_head_dim
    k_shape = (
        mla_num_blocks,
        mla_block_size,
        num_kv_heads,
        k_dim,
    )
    v_shape = (
        mla_num_blocks,
        mla_block_size,
        num_kv_heads,
        v_dim,
    )
    k_cache_dtype = v_cache_dtype = current_kv_cache_spec.dtype

    k_cache = raw_k_tensor.view(k_cache_dtype).view(k_shape) if raw_k_tensor is not None else None
    v_cache = raw_v_tensor.view(v_cache_dtype).view(v_shape) if raw_v_tensor is not None else None

    if tp_rank == 0:
        k_cache_cpu = raw_k_tensor_cpu.view(k_cache_dtype).view(k_shape)
        v_cache_cpu = raw_v_tensor_cpu.view(v_cache_dtype).view(v_shape)
    else:
        k_cache_cpu = None
        v_cache_cpu = None

    topk_buffer_k, topk_buffer_v = allocate_kv_offload_topk_buffer_pair(vllm_config, sparse_kv_offload_config)
    return (k_cache, v_cache, k_cache_cpu, v_cache_cpu, topk_buffer_k, topk_buffer_v)


def update_sparse_kv_offload_metadata(
    num_tokens: int,
    num_reqs: int,
    num_tokens_padded: int,
    num_reqs_padded: int,
    req_ids: list[str],
    query_start_loc: CpuGpuBuffer,
    offload_req_ids_tensor: CpuGpuBuffer,
    offload_token_to_req: CpuGpuBuffer,
) -> None:
    """Populate per-request identity tensors for the Sparse KV offload LRU.

    Request ids are adler32 hashes of the scheduler request id,
    rows are reset whenever the occupying request changes.
    """
    offload_req_ids_tensor.np[:num_reqs_padded].fill(0)
    effective_num_reqs = min(num_reqs, len(req_ids))
    req_id_values = np.asarray(
        [
            adler32(req_id.encode("utf-8")) if isinstance(req_id, str) else row + 1
            for row, req_id in enumerate(req_ids[:effective_num_reqs])
        ],
        dtype=np.int64,
    )
    offload_req_ids_tensor.np[:effective_num_reqs] = req_id_values
    offload_req_ids_tensor.copy_to_gpu(num_reqs_padded)

    query_start_loc_cpu = query_start_loc.cpu[: num_reqs + 1]
    query_lens = np.diff(query_start_loc_cpu.numpy()).astype(np.int32, copy=False)
    token_to_req = np.repeat(np.arange(num_reqs, dtype=np.int32), query_lens)
    if token_to_req.shape[0] < num_tokens:
        raise RuntimeError(
            "KV offload token_to_req metadata is shorter than the scheduled token batch: "
            f"metadata={token_to_req.shape[0]}, tokens={num_tokens}"
        )
    offload_token_to_req.np[:num_tokens] = token_to_req[:num_tokens]
    if num_tokens_padded > num_tokens:
        offload_token_to_req.np[num_tokens:num_tokens_padded].fill(0)
    offload_token_to_req.copy_to_gpu(num_tokens_padded)


def prepare_sparse_kv_offload_mtp_dummy_metadata(
    num_tokens: int,
    num_reqs: int,
    query_start_loc_cpu: torch.Tensor,
    req_ids_buffer: CpuGpuBuffer,
    token_to_req_buffer: CpuGpuBuffer,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if not get_ascend_config().sparse_kv_offload_config.enabled:
        return None, None
    if req_ids_buffer is None or token_to_req_buffer is None:
        raise RuntimeError("Sparse KV offload metadata buffers are not initialized")

    query_lens = np.diff(query_start_loc_cpu[: num_reqs + 1].numpy()).astype(np.int32, copy=False)
    token_to_req = np.repeat(np.arange(num_reqs, dtype=np.int32), query_lens)
    if token_to_req.shape[0] < num_tokens:
        token_to_req = np.pad(token_to_req, (0, num_tokens - token_to_req.shape[0]))

    req_ids_buffer.np[:num_reqs] = np.arange(1, num_reqs + 1, dtype=np.int64)
    req_ids_buffer.copy_to_gpu(num_reqs)
    token_to_req_buffer.np[:num_tokens] = token_to_req[:num_tokens]
    token_to_req_buffer.copy_to_gpu(num_tokens)
    return (
        req_ids_buffer.gpu[:num_reqs],
        token_to_req_buffer.gpu[:num_tokens],
    )


class SparseKVOffloadManager:
    """
    A manager responsible to the Sparse KV cache Offload.
    It enlarge the available memory that scheduler can see,
    so we can schedule longer max_model_len or larger decode batch size.
    No more scheduling logic: we reuse the original block_table/slot_mapping.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        sparse_kv_offload_config: SparseKVOffloadConfig,
    ):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.sparse_kv_offload_config = sparse_kv_offload_config

        model_config = vllm_config.model_config
        parallel_config = vllm_config.parallel_config

        self.num_target_layers = model_config.get_num_layers(parallel_config)
        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_group = get_tp_group()
        self.block_size = self._infer_group_block_sizes(self.kv_cache_config)
        self.topk_buffer_size = sparse_kv_offload_config.topk_buffer_size
        self.topk = sparse_kv_offload_config.topk
        self.use_fused_overlap = sparse_kv_offload_config.use_fused_overlap

        self.max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        self.max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.max_model_len = vllm_config.model_config.max_model_len
        decode_width = 1
        if vllm_config.speculative_config is not None:
            decode_width += vllm_config.speculative_config.num_speculative_tokens
        self.max_num_topk_rows = min(
            self.max_num_tokens,
            self.max_num_reqs * decode_width,
        )
        self.fused_overlap_membership_map: torch.Tensor | None = None
        self.fused_overlap_membership_map_rows = 0
        self.fused_overlap_plan_owner_layer_id: int | None = None
        self.fused_overlap_plan_topk: int | None = None
        self.fused_overlap_plan_num_tokens = 0
        self.fused_overlap_plan_membership_map: torch.Tensor | None = None
        self.fused_overlap_plan_step_token: object = None
        # Shared-indexer group runtime (offload_shared_indexer_only +
        # miss_onboard_mode=side_stream). Populated by configure_fs_groups
        # after register_kv_caches; empty otherwise.
        self._fs_group_states: dict[str, _FSGroupRuntime] = {}
        self._fs_group_by_member: dict[str, str] = {}
        self._fs_group_side_stream = None
        self._fs_group_params: torch.Tensor | None = None
        self._fs_copy_op_resolved: object = _FS_COPY_OP_UNRESOLVED
        self.full_resident_layer_names: list[str] = []
        max_block_num = cdiv(self.max_model_len, self.block_size)
        self.block_table_cpu = torch.zeros(
            [self.max_num_reqs, max_block_num],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.block_table_expanded_cpu = torch.empty(
            [self.max_num_topk_rows, max_block_num],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self._npu_runtime = torch_npu.npu

        self._build_cpp()

        dram_limit_bytes = int(sparse_kv_offload_config.dram_size_per_dp_GB * (1 << 30))
        planned_pool_size_bytes = get_sparse_kv_offload_cpu_pool_size_bytes(kv_cache_config)
        if planned_pool_size_bytes > dram_limit_bytes:
            raise ValueError(
                "Sparse KV offload planned CPU pool exceeds DRAM limit after "
                "alignment: "
                f"planned={planned_pool_size_bytes / (1 << 30):.2f} GiB, "
                f"limit={sparse_kv_offload_config.dram_size_per_dp_GB} GiB, "
                f"num_blocks={kv_cache_config.num_blocks}"
            )
        actual_pool_size_bytes = min(planned_pool_size_bytes, dram_limit_bytes)
        logger.info(
            "SparseKVOffloadManager starts CPU KV pool initialization: "
            "planned=%.2f GiB, configured_limit=%s GiB, num_blocks=%s.",
            actual_pool_size_bytes / (1 << 30),
            sparse_kv_offload_config.dram_size_per_dp_GB,
            kv_cache_config.num_blocks,
        )
        config = offload.OffloadConfig()
        config.device_id = torch_npu.npu.current_device()
        config.reserve_size = actual_pool_size_bytes
        config.alloc_size = actual_pool_size_bytes if self.tp_rank == 0 else 0
        config.world_size = self.tp_size
        config.rank_id = self.tp_rank
        config.scene = offload.Scene.SHARED
        # All TP ranks in a DP replica use the same port. The DP index remains
        # distinct even when data_parallel_rank is reset to zero for dense models.
        store_port = OFFLOAD_STORE_PORT_BASE + parallel_config.data_parallel_index
        config.store_url = f"tcp://127.0.0.1:{store_port}"
        assert offload.initialize(config) == 0, "Sparse KV offload offload.initialize failed."
        self.tp_group.barrier()

    def _build_cpp(self):
        os.environ["TORCH_EXTENSIONS_ALWAYS_BUILD"] = "1"
        ascend_home = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")
        npu_include_path = os.path.join(ascend_home, "include")
        npu_lib_path = os.path.join(ascend_home, "lib64")
        if not os.path.exists(npu_lib_path):
            npu_lib_path = os.path.join(ascend_home, "lib")
        torch_npu_path = os.path.dirname(torch_npu.__file__)
        torch_npu_include = os.path.join(torch_npu_path, "include")
        torch_npu_lib_path = os.path.join(torch_npu_path, "lib")
        os.environ["TORCH_EXTENSIONS_ALWAYS_BUILD"] = "1"
        os.environ["CXX"] = "g++"
        os.environ["CC"] = "gcc"
        abs_path = os.path.dirname(os.path.abspath(__file__))
        src_path = os.path.join(abs_path, "sparse_kv_offload.cpp")
        logger.info_once(f"Sparse KV offload build cpp utils from src: {src_path}")
        self.sparse_kv_offload_cpp = torch.utils.cpp_extension.load(
            name="sparse_kv_offload",
            sources=[src_path],
            extra_cflags=[
                "-O3",
                "-std=c++20",
                "-fopenmp",
                "-march=armv8.2-a+sve+fp16+bf16",
                "-fPIC",
                f"-I{npu_include_path}",
                f"-I{torch_npu_include}",
            ],
            extra_ldflags=[
                "-fopenmp",
                f"-L{npu_lib_path}",
                "-lascendcl",
                f"-L{torch_npu_lib_path}",
                "-ltorch_npu",
            ],
            verbose=True,
        )

    def _warmup_external_lru_planner_threads(self) -> int:
        if not (self.use_fused_overlap and self.tp_rank == 0):
            return 0
        warmed_threads = self.sparse_kv_offload_cpp.warmup_lru_resident_threads(self.lru_workspace_threads)
        logger.info(
            "Warmed external LRU planner OpenMP team with %s threads",
            warmed_threads,
        )
        return warmed_threads

    def _infer_group_block_sizes(
        self,
        kv_cache_config: KVCacheConfig,
    ) -> int:
        # Under offload_shared_indexer_only the hybrid KV manager splits the
        # layers into a device-resident group (full layers, store_on_host=False)
        # and a host-pool group (shared-indexer layers, store_on_host=True), so
        # more than one KV cache group is expected. All SFA (MLA) layers share
        # one block size; collect it from the non-indexer specs and require a
        # single unique value (indexer caches may use a different layout).
        block_sizes = set()
        for group in kv_cache_config.kv_cache_groups:
            kv_cache_spec = group.kv_cache_spec
            specs: list[tuple[str, typing.Any]] = []
            if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
                specs = list(kv_cache_spec.kv_cache_specs.items())
            else:
                specs = [("", kv_cache_spec)]
            for layer_name, spec in specs:
                if "indexer" in layer_name:
                    continue
                block_sizes.add(spec.block_size)
        block_sizes.discard(None)
        if not block_sizes:
            raise ValueError("Sparse KV offload did not find any SFA KV cache specs to infer the block size.")
        if len(block_sizes) != 1:
            raise ValueError(f"Hybrid KV with mixed block sizes is not supported: {sorted(block_sizes)}")
        return block_sizes.pop()

    @staticmethod
    def _as_cache_tuple(cache_or_caches) -> tuple[torch.Tensor, ...]:
        if isinstance(cache_or_caches, torch.Tensor):
            return (cache_or_caches,)
        return tuple(cache_or_caches)

    def _register_offload_layers(
        self,
        kv_caches: dict[str, torch.Tensor],
        full_resident_layer_names: list[str] | None = None,
    ) -> None:
        full_resident_layer_names = [
            layer_name
            for layer_name in (full_resident_layer_names or [])
            if "indexer" not in layer_name and layer_name in kv_caches
        ]
        full_resident_set = set(full_resident_layer_names)
        self.offload_layer_names = [
            layer_name
            for layer_name in kv_caches
            if "indexer" not in layer_name and layer_name not in full_resident_set
        ]
        if not self.offload_layer_names:
            raise ValueError("Sparse KV offload did not find SFA KV cache layers.")
        # Full (indexer-owner) layers kept device-resident under
        # offload_shared_indexer_only: they keep their standard NPU paged
        # (k, v) caches and never join the CPU pool / hot-row flow. Publish
        # their device bases and per-block byte lengths so the PD connector
        # can pull their prompt KV straight into rank-local HBM.
        self.full_resident_layer_names = full_resident_layer_names
        self.full_resident_k_bases: list[int] = []
        self.full_resident_v_bases: list[int] = []
        self.full_resident_block_lens: list[tuple[int, int]] = []
        for layer_name in full_resident_layer_names:
            k_cache, v_cache = self._as_cache_tuple(kv_caches[layer_name])[:2]
            self.full_resident_k_bases.append(k_cache.data_ptr())
            self.full_resident_v_bases.append(v_cache.data_ptr())
            self.full_resident_block_lens.append(
                (
                    k_cache.numel() * k_cache.element_size() // self.kv_cache_config.num_blocks,
                    v_cache.numel() * v_cache.element_size() // self.kv_cache_config.num_blocks,
                )
            )

        self.num_layers = len(self.offload_layer_names)
        self.layer_name_to_offload_id = {
            layer_name: layer_id for layer_id, layer_name in enumerate(self.offload_layer_names)
        }

        logger.info_once(
            "Sparse KV offload registered %s layers (%s target layers, %s full-resident layers).",
            self.num_layers,
            self.num_target_layers,
            len(self.full_resident_layer_names),
        )
        self.mtp_layer_id = self.num_layers - 1 if self.num_layers != self.num_target_layers else -1
        if self.tp_rank == 0:
            preview_layer_names = self.offload_layer_names[:4]
            if len(self.offload_layer_names) > 4:
                preview_layer_names += ["..."] + self.offload_layer_names[-4:]
            logger.info("Sparse KV offload layer names: %s", preview_layer_names)

    def _get_offload_layer_id(self, layer_name: str) -> int:
        layer_id = self.layer_name_to_offload_id.get(layer_name)
        if layer_id is None:
            registered_layers = ", ".join(self.offload_layer_names[:8])
            if len(self.offload_layer_names) > 8:
                registered_layers += ", ..."
            raise KeyError(
                "Sparse KV offload layer is not registered, "
                f"layer_name={layer_name}, registered_layers=[{registered_layers}]"
            )
        return layer_id

    def _restore_bfloat16_tensor(self, ptr: int, shape: list[int]) -> torch.Tensor:
        view = self.sparse_kv_offload_cpp.restore_bfloat16_tensor(ptr, shape)
        if int(view.data_ptr()) != int(ptr):
            raise RuntimeError(
                "restore_bfloat16_tensor returned a tensor with unexpected data_ptr: "
                f"expected={ptr}, got={view.data_ptr()}"
            )
        if list(view.shape) != list(shape):
            raise RuntimeError(
                f"restore_bfloat16_tensor returned unexpected shape: expected={shape}, got={list(view.shape)}"
            )
        if view.dtype != torch.bfloat16:
            raise RuntimeError(f"restore_bfloat16_tensor returned unexpected dtype: {view.dtype}")
        if not view.is_contiguous():
            raise RuntimeError("restore_bfloat16_tensor requires a contiguous view")
        return view

    def _restore_int16_tensor(self, ptr: int, shape: list[int]) -> torch.Tensor:
        view = self.sparse_kv_offload_cpp.restore_int16_tensor(ptr, shape)
        if int(view.data_ptr()) != int(ptr):
            raise RuntimeError(
                "restore_int16_tensor returned a tensor with an unexpected data_ptr: "
                f"expected={ptr}, got={view.data_ptr()}"
            )
        if list(view.shape) != list(shape):
            raise RuntimeError(
                f"restore_int16_tensor returned an unexpected shape: expected={shape}, got={list(view.shape)}"
            )
        if view.dtype != torch.int16:
            raise RuntimeError(f"restore_int16_tensor returned an unexpected dtype: {view.dtype}")
        if not view.is_contiguous():
            raise RuntimeError("restore_int16_tensor requires a contiguous view")
        return view

    def allocate_fused_overlap_membership_map(
        self,
        row_capacity: int,
    ) -> torch.Tensor:
        if not self.use_fused_overlap:
            raise RuntimeError("mapped membership allocation requires kv_offload_decode_config.use_fused_overlap=true")
        if row_capacity <= 0:
            raise ValueError(f"mapped membership row capacity must be positive, got {row_capacity}")
        if self.topk >= FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT:
            raise ValueError(
                "SFA sparse topk exceeds external plan storage: "
                f"topk={self.topk} "
                f"control_offset={FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT}"
            )

        if getattr(self, "fused_overlap_membership_map", None) is not None:
            if row_capacity > self.fused_overlap_membership_map_rows:
                raise RuntimeError(
                    "fused_overlap membership storage was allocated for fewer "
                    f"rows: allocated={self.fused_overlap_membership_map_rows}, "
                    f"required={row_capacity}"
                )
            return self.fused_overlap_membership_map

        shape = [row_capacity, FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT]
        owner_ptr = torch.zeros(1, dtype=torch.int64, device="npu")
        membership_map = None
        if self.tp_rank == 0:
            membership_map = offload.empty(
                [row_capacity * FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT],
                dtype=torch.int16,
                pin_memory=True,
            ).view(shape)
            membership_map.fill_(-1)
            control = membership_map[
                :,
                FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT : FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT
                + FSA_SELECTION_MEMBERSHIP_CONTROL_INT16_COUNT,
            ]
            control[:, 1] = FSA_EXTERNAL_PLAN_READY_MARKER
            control[:, 2] = self.topk
            control[:, 3] = FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT - self.topk
            control[:, 7] = FSA_PAIRED_SELECTION_COPY_MARKER
            owner_ptr[0] = membership_map.data_ptr()
        self.tp_group.broadcast(owner_ptr, src=0)
        shared_ptr = int(owner_ptr.item())
        if self.tp_rank != 0:
            membership_map = self._restore_int16_tensor(shared_ptr, shape)
        if membership_map is None:
            raise RuntimeError("mapped membership storage was not initialized")
        self.tp_group.barrier()
        self.fused_overlap_membership_map = membership_map
        self.fused_overlap_membership_map_rows = row_capacity
        return membership_map

    def get_fused_overlap_cpu_kv_inputs(
        self,
        layer_name: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return CPU full KV tensors used by fused_overlap decode.

        On TP0 these are the owned CPU pools; on other ranks they are non-owning
        GVA views restored after broadcast.
        """
        if not self.use_fused_overlap:
            raise RuntimeError(
                "get_fused_overlap_cpu_kv_inputs requires kv_offload_decode_config.use_fused_overlap=true"
            )
        layer_id = self._get_offload_layer_id(layer_name)
        if layer_id >= len(self.k_caches_cpu) or layer_id >= len(self.v_caches_cpu):
            raise RuntimeError(
                "fused_overlap CPU KV views are not registered: "
                f"layer_id={layer_id}, k_len={len(self.k_caches_cpu)}, "
                f"v_len={len(self.v_caches_cpu)}"
            )
        return self.k_caches_cpu[layer_id], self.v_caches_cpu[layer_id]

    def register_kv_caches(
        self,
        kv_caches: dict[str, torch.Tensor],
        full_resident_layer_names: list[str] | None = None,
    ):
        self._register_offload_layers(kv_caches, full_resident_layer_names)

        # register topk_buffer and cpu kv_cache
        self.topk_buffers_k: list[torch.Tensor] = []
        self.topk_buffers_v: list[torch.Tensor] = []
        self.k_caches_cpu: list[torch.Tensor] = []
        self.v_caches_cpu: list[torch.Tensor] = []
        for layer_name in self.offload_layer_names:
            cache_or_caches = self._as_cache_tuple(kv_caches[layer_name])
            tuple_len = len(cache_or_caches)
            if tuple_len not in [OFFLOAD_KV_CACHE_TUPLE_LEN]:
                raise ValueError(
                    f"Sparse KV offload layer {layer_name}: expected tuple length "
                    f"{OFFLOAD_KV_CACHE_TUPLE_LEN}, got {tuple_len}"
                )
            self.topk_buffers_k.append(cache_or_caches[OFFLOAD_TOPK_BUFFER_K_INDEX])
            self.topk_buffers_v.append(cache_or_caches[OFFLOAD_TOPK_BUFFER_V_INDEX])
            if self.tp_rank == 0:
                self.k_caches_cpu.append(cache_or_caches[OFFLOAD_K_CACHE_CPU_INDEX])
                self.v_caches_cpu.append(cache_or_caches[OFFLOAD_V_CACHE_CPU_INDEX])

        kv_head_num = self.topk_buffers_k[0].size(-2)
        head_dim_k = self.topk_buffers_k[0].size(-1)
        head_dim_v = self.topk_buffers_v[0].size(-1)
        dtype = self.topk_buffers_k[0].dtype
        assert kv_head_num == 1, "Sparse KV offload only support sfa(mla)"
        if dtype != torch.bfloat16:
            raise ValueError(
                "Sparse KV offload requires a BF16 main SFA cache; sparse LI "
                "C8 is supported only for the device-resident indexer cache."
            )
        self.token_size_bytes_k = kv_head_num * head_dim_k * dtype.itemsize
        self.token_size_bytes_v = kv_head_num * head_dim_v * dtype.itemsize
        # Head dims consumed by the side-stream pre-copy kernel (bf16
        # elements per K-latent / rope row); validated against the kernel's
        # compile-time caps in configure_fs_groups.
        self.fs_head_dim_k = head_dim_k
        self.fs_head_dim_v = head_dim_v
        if self.topk_buffer_size % self.block_size != 0:
            raise ValueError(
                "Sparse KV offload topk_buffer_size must be divisible by "
                f"block_size, got {self.topk_buffer_size} and {self.block_size}"
            )

        # D2H uses a separate descriptor set from the shared H2D buffers below.
        # Both prefill (colocate debug only, gated by keep_device_kv_cache)
        # and decode can produce up to max_num_tokens rows.
        d2h_descriptor_rows = self.max_num_tokens * 2
        device = self.topk_buffers_k[0].device
        self.d2h_src_ptrs_npu = torch.empty(d2h_descriptor_rows, dtype=torch.int64, device=device)
        self.d2h_dst_ptrs_npu = torch.empty(d2h_descriptor_rows, dtype=torch.int64, device=device)
        self.d2h_lengths_npu = torch.empty(d2h_descriptor_rows, dtype=torch.int32, device=device)
        if self.use_fused_overlap:
            self.current_kv_save_stream = torch_npu.npu.Stream()
            self.fused_plan_stream = torch_npu.npu.Stream()
            self.fused_async_plan = envs.VLLM_ASCEND_FSA_ASYNC_PLAN
            self.fused_reuse_writeback_layout = envs.VLLM_ASCEND_FSA_REUSE_WRITEBACK_LAYOUT
            self.fused_writeback_capture_token = None
            self.fused_writeback_layouts = {}
            self.fused_plan_metadata_npu = torch.zeros(
                1 + self.max_num_topk_rows,
                dtype=torch.int32,
                device=device,
            )
            self.fused_plan_status_npu = self.fused_plan_metadata_npu[:1]
            self.fused_plan_current_linear_slots_npu = self.fused_plan_metadata_npu[1:]
            self.current_kv_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            # NPU staging for one group's external plan miss data, broadcast
            # from TP0 to all ranks on fused_plan_stream (counts | tokens |
            # slots | phys rows), plus the pre-computed linear destination
            # slots for the pre-copy kernel launches.
            fs_rows = self.max_num_topk_rows
            fs_plan_int32_count = fs_rows * (3 * self.topk + 1)
            self.fs_group_plan_staging_npu = torch.zeros(fs_plan_int32_count, dtype=torch.int32, device=device)
            self.fs_group_plan_counts_npu = self.fs_group_plan_staging_npu[:fs_rows]
            self.fs_group_plan_tokens_npu = self.fs_group_plan_staging_npu[fs_rows : fs_rows * (self.topk + 1)].view(
                fs_rows, self.topk
            )
            self.fs_group_plan_slots_npu = self.fs_group_plan_staging_npu[
                fs_rows * (self.topk + 1) : fs_rows * (2 * self.topk + 1)
            ].view(fs_rows, self.topk)
            self.fs_group_plan_phys_npu = self.fs_group_plan_staging_npu[-fs_rows:]
            self.fs_group_dst_slots_npu = torch.zeros(fs_rows * self.topk, dtype=torch.int32, device=device).view(
                fs_rows, self.topk
            )
            # Static capacity row (ones * topk_buffer_size) so the linear-slot
            # fold broadcasts phys[:n, 1] * capacity into the preallocated dst
            # buffer without any per-step allocation (torch.mul(out=) does not
            # size-grow an out view from [n, 1] to [n, topk]).
            self.fs_group_capacity_row = (
                torch.ones(1, self.topk, dtype=torch.int32, device=device) * self.topk_buffer_size
            )
        self.d2h_size_npu = torch.empty(1, dtype=torch.int32, device=device)
        self.d2h_token_indices_npu = torch.arange(self.max_num_tokens, dtype=torch.int64, device=device)

        self._initialize_fused_writeback_descriptors()
        self._initialize_paired_current_scatter()
        pages_per_row = self.topk_buffer_size // self.block_size
        self.current_slots_npu = torch.empty(
            (self.max_num_topk_rows, self.topk),
            dtype=torch.int32,
            device=device,
        )
        self.resident_block_table_npu = torch.arange(
            self.max_num_topk_rows * pages_per_row,
            dtype=torch.int32,
            device=device,
        ).view(self.max_num_topk_rows, pages_per_row)
        self.resident_query_lens_npu = torch.arange(1, self.max_num_topk_rows + 1, dtype=torch.int32, device=device)
        self.resident_seq_lens_npu = torch.full(
            (self.max_num_topk_rows,),
            self.topk_buffer_size,
            dtype=torch.int32,
            device=device,
        )

        # sparse_copy related addrs and buffers
        self.addr_k_bases: list[int] = [t.data_ptr() for t in self.topk_buffers_k]
        self.addr_v_bases: list[int] = [t.data_ptr() for t in self.topk_buffers_v]
        self.gvas_k_bases: list[int] = []
        self.gvas_v_bases: list[int] = []
        self.cpu_block_lens: list[tuple[int, int]] = []
        gvas_k_tensor = torch.zeros([self.num_layers], dtype=torch.int64, device="npu")
        gvas_v_tensor = torch.zeros([self.num_layers], dtype=torch.int64, device="npu")
        cpu_block_lens_tensor = torch.zeros([self.num_layers, 2], dtype=torch.int64, device="npu")
        shape_k_tensor = torch.zeros([4], dtype=torch.int64, device="npu")
        shape_v_tensor = torch.zeros([4], dtype=torch.int64, device="npu")
        if self.tp_rank == 0:
            for layer_id in range(self.num_layers):
                k_cpu = self.k_caches_cpu[layer_id]
                v_cpu = self.v_caches_cpu[layer_id]
                gvas_k_tensor[layer_id] = k_cpu.data_ptr()
                gvas_v_tensor[layer_id] = v_cpu.data_ptr()
                cpu_block_lens_tensor[layer_id, 0] = (
                    k_cpu.numel() * k_cpu.element_size() // self.kv_cache_config.num_blocks
                )
                cpu_block_lens_tensor[layer_id, 1] = (
                    v_cpu.numel() * v_cpu.element_size() // self.kv_cache_config.num_blocks
                )
            shape_k_tensor.copy_(torch.tensor(self.k_caches_cpu[0].shape, dtype=torch.int64, device="npu"))
            shape_v_tensor.copy_(torch.tensor(self.v_caches_cpu[0].shape, dtype=torch.int64, device="npu"))
        self.tp_group.broadcast(gvas_k_tensor, src=0)
        self.tp_group.broadcast(gvas_v_tensor, src=0)
        self.tp_group.broadcast(cpu_block_lens_tensor, src=0)
        self.tp_group.broadcast(shape_k_tensor, src=0)
        self.tp_group.broadcast(shape_v_tensor, src=0)
        for layer_id in range(self.num_layers):
            self.gvas_k_bases.append(gvas_k_tensor[layer_id].item())
            self.gvas_v_bases.append(gvas_v_tensor[layer_id].item())
            self.cpu_block_lens.append(
                (
                    cpu_block_lens_tensor[layer_id, 0].item(),
                    cpu_block_lens_tensor[layer_id, 1].item(),
                )
            )

        if self.use_fused_overlap and self.tp_rank != 0:
            cpu_k_shape = [int(x) for x in shape_k_tensor.tolist()]
            cpu_v_shape = [int(x) for x in shape_v_tensor.tolist()]
            self.k_caches_cpu = [self._restore_bfloat16_tensor(ptr, cpu_k_shape) for ptr in self.gvas_k_bases]
            self.v_caches_cpu = [self._restore_bfloat16_tensor(ptr, cpu_v_shape) for ptr in self.gvas_v_bases]
            logger.info(
                "[fused_overlap_offload][init] restored shared CPU KV views on "
                "tp_rank=%s layer_count=%s k_shape=%s v_shape=%s",
                self.tp_rank,
                self.num_layers,
                cpu_k_shape,
                cpu_v_shape,
            )

        gvas_buffer_offset = 0
        gvas_buffer_size_bytes = self.max_num_topk_rows * self.topk * 2 * 8  # 2: k+v, 8: int64
        addr_buffer_offset = gvas_buffer_offset + gvas_buffer_size_bytes
        addr_buffer_size_bytes = self.max_num_topk_rows * self.topk * 2 * 8
        size_buffer_offset = addr_buffer_offset + addr_buffer_size_bytes
        size_buffer_size_bytes = self.max_num_topk_rows * self.topk * 2 * 4  # 2: k+v, 4: int32
        num_tokens_buffer_offset = size_buffer_offset + size_buffer_size_bytes
        num_tokens_buffer_size_bytes = 4  # 1 * int32
        sparse_copy_args_buffer_size_bytes = (
            gvas_buffer_size_bytes + addr_buffer_size_bytes + size_buffer_size_bytes + num_tokens_buffer_size_bytes
        )
        self.sparse_copy_args_buffer_cpu = torch.zeros(
            [sparse_copy_args_buffer_size_bytes], dtype=torch.int8, device="cpu", pin_memory=True
        )
        self.sparse_copy_args_buffer_npu = torch.zeros(
            [sparse_copy_args_buffer_size_bytes], dtype=torch.int8, device="npu"
        )

        self.gvas_buffer_cpu = self.sparse_copy_args_buffer_cpu[
            gvas_buffer_offset : gvas_buffer_offset + gvas_buffer_size_bytes
        ].view(torch.int64)
        self.addr_buffer_cpu = self.sparse_copy_args_buffer_cpu[
            addr_buffer_offset : addr_buffer_offset + addr_buffer_size_bytes
        ].view(torch.int64)
        self.size_buffer_cpu = self.sparse_copy_args_buffer_cpu[
            size_buffer_offset : size_buffer_offset + size_buffer_size_bytes
        ].view(torch.int32)
        self.num_tokens_buffer_cpu = self.sparse_copy_args_buffer_cpu[
            num_tokens_buffer_offset : num_tokens_buffer_offset + num_tokens_buffer_size_bytes
        ].view(torch.int32)
        assert self.gvas_buffer_cpu.shape == torch.Size([self.max_num_topk_rows * self.topk * 2])
        assert self.addr_buffer_cpu.shape == torch.Size([self.max_num_topk_rows * self.topk * 2])
        assert self.size_buffer_cpu.shape == torch.Size([self.max_num_topk_rows * self.topk * 2])
        assert self.num_tokens_buffer_cpu.shape == torch.Size([1])

        self.gvas_buffer_npu = self.sparse_copy_args_buffer_npu[
            gvas_buffer_offset : gvas_buffer_offset + gvas_buffer_size_bytes
        ].view(torch.int64)
        self.addr_buffer_npu = self.sparse_copy_args_buffer_npu[
            addr_buffer_offset : addr_buffer_offset + addr_buffer_size_bytes
        ].view(torch.int64)
        self.size_buffer_npu = self.sparse_copy_args_buffer_npu[
            size_buffer_offset : size_buffer_offset + size_buffer_size_bytes
        ].view(torch.int32)
        self.num_tokens_buffer_npu = self.sparse_copy_args_buffer_npu[
            num_tokens_buffer_offset : num_tokens_buffer_offset + num_tokens_buffer_size_bytes
        ].view(torch.int32)
        assert self.gvas_buffer_npu.shape == torch.Size([self.max_num_topk_rows * self.topk * 2])
        assert self.addr_buffer_npu.shape == torch.Size([self.max_num_topk_rows * self.topk * 2])
        assert self.size_buffer_npu.shape == torch.Size([self.max_num_topk_rows * self.topk * 2])
        assert self.num_tokens_buffer_npu.shape == torch.Size([1])

        # topk cache reuse related
        # The native planner caps active threads by work rows; do not cap the
        # workspace by max_num_reqs because fused overlap may use more rows.
        try:
            available_cpus = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            available_cpus = os.cpu_count() or 1
        configured_threads = self.sparse_kv_offload_config.lru_max_threads
        self.lru_workspace_threads = resolve_lru_workspace_threads(configured_threads, available_cpus)
        logger.info(
            "LRU thread budget: configured=%s, available_cpus=%s, workspace_threads=%s",
            configured_threads,
            available_cpus,
            self.lru_workspace_threads,
        )
        self._warmup_external_lru_planner_threads()
        self.lru_topk_indices_cpu = torch.empty(
            [self.max_num_topk_rows, self.topk],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.lru_token_to_req_cpu = torch.empty(
            [self.max_num_topk_rows],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.lru_slot_to_token_cpu_list = [
            torch.full(
                [self.max_num_topk_rows, self.topk_buffer_size],
                -1,
                dtype=torch.int32,
                device="cpu",
                pin_memory=True,
            )
            for _ in range(self.num_layers)
        ]
        self.lru_slots_cpu_list = [
            torch.arange(
                self.topk_buffer_size,
                dtype=torch.int32,
                device="cpu",
            )
            .view(1, -1)
            .repeat(self.max_num_topk_rows, 1)
            .pin_memory()
            for _ in range(self.num_layers)
        ]
        self.lru_current_slots_cpu = torch.empty(
            [self.max_num_topk_rows, self.topk],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.lru_miss_count_cpu_list = [
            torch.empty(
                [self.max_num_topk_rows],
                dtype=torch.int32,
                device="cpu",
                pin_memory=True,
            )
            for _ in range(self.num_layers)
        ]
        self.lru_miss_tokens_cpu_list = [
            torch.empty(
                [self.max_num_topk_rows, self.topk],
                dtype=torch.int32,
                device="cpu",
                pin_memory=True,
            )
            for _ in range(self.num_layers)
        ]
        self.lru_miss_slots_cpu_list = [
            torch.empty(
                [self.max_num_topk_rows, self.topk],
                dtype=torch.int32,
                device="cpu",
                pin_memory=True,
            )
            for _ in range(self.num_layers)
        ]
        self.lru_req_ids_cpu = torch.empty([self.max_num_topk_rows], dtype=torch.int64, device="cpu", pin_memory=True)
        self.lru_stable_prefix_lens_cpu = torch.empty(
            [self.max_num_topk_rows],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.lru_last_req_ids_cpu_list = [
            torch.full(
                [self.max_num_topk_rows],
                -1,
                dtype=torch.int64,
                device="cpu",
                pin_memory=True,
            )
            for _ in range(self.num_layers)
        ]
        self.lru_visible_seq_lens_cpu = torch.empty(
            [self.max_num_topk_rows],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )

        self.lru_token_mark_workspace = torch.zeros(
            [self.lru_workspace_threads, self.max_model_len],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.lru_token_pos_workspace = torch.full(
            [self.lru_workspace_threads, self.max_model_len],
            -1,
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.lru_slot_workspace = torch.empty(
            [self.lru_workspace_threads, self.topk_buffer_size * 3],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.lru_miss_position_workspace = torch.empty(
            [self.lru_workspace_threads, self.topk],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.lru_epochs = torch.zeros(
            [self.lru_workspace_threads],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.lru_physical_row_workspace = torch.empty(
            [self.max_num_topk_rows * 3],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )

        self.lru_req_ids_ptr = self.lru_req_ids_cpu.data_ptr()
        self.lru_stable_prefix_lens_ptr = self.lru_stable_prefix_lens_cpu.data_ptr()
        self.lru_last_req_ids_ptrs = [
            lru_last_req_ids_cpu.data_ptr() for lru_last_req_ids_cpu in self.lru_last_req_ids_cpu_list
        ]
        self.lru_visible_seq_lens_ptr = self.lru_visible_seq_lens_cpu.data_ptr()
        self.lru_topk_indices_ptr = self.lru_topk_indices_cpu.data_ptr()
        self.lru_token_to_req_ptr = self.lru_token_to_req_cpu.data_ptr()
        self.lru_slot_to_token_ptrs = [
            lru_slot_to_token_cpu.data_ptr() for lru_slot_to_token_cpu in self.lru_slot_to_token_cpu_list
        ]
        self.lru_slots_ptrs = [lru_slots_cpu.data_ptr() for lru_slots_cpu in self.lru_slots_cpu_list]
        self.lru_current_slots_ptr = self.lru_current_slots_cpu.data_ptr()
        self.lru_miss_count_ptrs = [
            lru_miss_count_cpu.data_ptr() for lru_miss_count_cpu in self.lru_miss_count_cpu_list
        ]
        self.lru_miss_tokens_ptrs = [
            lru_miss_tokens_cpu.data_ptr() for lru_miss_tokens_cpu in self.lru_miss_tokens_cpu_list
        ]
        self.lru_miss_slots_ptrs = [
            lru_miss_slots_cpu.data_ptr() for lru_miss_slots_cpu in self.lru_miss_slots_cpu_list
        ]
        self.lru_token_mark_workspace_ptr = self.lru_token_mark_workspace.data_ptr()
        self.lru_token_pos_workspace_ptr = self.lru_token_pos_workspace.data_ptr()
        self.lru_slot_workspace_ptr = self.lru_slot_workspace.data_ptr()
        self.lru_miss_position_workspace_ptr = self.lru_miss_position_workspace.data_ptr()
        self.lru_epochs_ptr = self.lru_epochs.data_ptr()
        self.lru_physical_row_workspace_ptr = self.lru_physical_row_workspace.data_ptr()

    def _initialize_paired_current_scatter(self) -> None:
        self.fused_current_scatter = None
        if not self.use_fused_overlap or self.max_num_tokens == 0 or not envs.VLLM_ASCEND_FSA_PAIRED_CURRENT_SCATTER:
            return
        from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.current_kv_scatter import (
            try_paired_current_scatter,
            warmup_current_scatter,
        )

        warmup_current_scatter(self)
        self.fused_current_scatter = try_paired_current_scatter

    def _initialize_fused_writeback_descriptors(self) -> None:
        self.fused_writeback_descriptor_builder = None
        if (
            not self.use_fused_overlap
            or self.tp_rank != 0
            or self.max_num_tokens == 0
            or not envs.VLLM_ASCEND_FSA_FUSED_WRITEBACK_DESCRIPTORS
        ):
            return
        from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.writeback_descriptors import (
            build_writeback_descriptors,
            warmup_writeback_descriptors,
        )

        warmup_writeback_descriptors(self)
        self.fused_writeback_descriptor_builder = build_writeback_descriptors
        self.fused_reuse_writeback_layout = False

    def offload_new_kv(
        self,
        layer_name: str,
        slot_mapping: torch.Tensor,
        k_cache_cpu: torch.Tensor | None,
        v_cache_cpu: torch.Tensor | None,
        k_cache_npu: torch.Tensor | None,
        v_cache_npu: torch.Tensor | None,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        has_prefill: bool = False,
        capturing: bool = False,
    ) -> None:
        if not has_prefill and k is not None and v is not None and self.use_fused_overlap:
            layer_id = self._get_offload_layer_id(layer_name)
            self.current_kv_by_layer[layer_id] = (k, v)
        if (
            capturing
            and not has_prefill
            and self.tp_rank == 0
            and self.use_fused_overlap
            and getattr(self, "fused_reuse_writeback_layout", False)
        ):
            capture_token = getattr(get_forward_context(), "ascend_graph_capture_token", None)
            if capture_token is not getattr(self, "fused_writeback_capture_token", None):
                self.fused_writeback_capture_token = capture_token
                self.fused_writeback_layouts = {}
        use_side_stream = self.tp_rank == 0 and self.use_fused_overlap and capturing and not has_prefill
        if not use_side_stream:
            self._offload_new_kv_on_current_stream(
                slot_mapping,
                k_cache_cpu,
                v_cache_cpu,
                k_cache_npu,
                v_cache_npu,
                k,
                v,
                has_prefill,
                capturing=capturing,
            )
            return

        current_kv_ready = torch_npu.npu.current_stream().record_event()
        with torch_npu.npu.stream(self.current_kv_save_stream):
            self.current_kv_save_stream.wait_event(current_kv_ready)
            self._offload_new_kv_on_current_stream(
                slot_mapping,
                k_cache_cpu,
                v_cache_cpu,
                k_cache_npu,
                v_cache_npu,
                k,
                v,
                has_prefill,
                capturing=capturing,
            )

    def _offload_new_kv_on_current_stream(
        self,
        slot_mapping: torch.Tensor,
        k_cache_cpu: torch.Tensor | None,
        v_cache_cpu: torch.Tensor | None,
        k_cache_npu: torch.Tensor | None,  # prefill (colocate debug only): cache_npu[slot] -> cache_cpu[slot]
        v_cache_npu: torch.Tensor | None,  # prefill (colocate debug only): cache_npu[slot] -> cache_cpu[slot]
        k: torch.Tensor | None,  # decode: k/v -> cache_cpu[slot]
        v: torch.Tensor | None,  # decode: k/v -> cache_cpu[slot]
        has_prefill: bool = False,
        capturing: bool = False,
    ) -> None:
        # the has_prefill path (NPU paged cache -> CPU pool D2H) only exists
        # for single-node PD-colocate debug.
        if self.tp_rank != 0:
            # Decode-produced K/V is replicated across TP ranks, so TP0 alone
            # writes new decode tokens. PD pull fills disjoint parts of this
            # shared pool from all TP ranks through the broadcast GVA.
            return
        if k_cache_cpu is None or v_cache_cpu is None:
            raise RuntimeError("Sparse KV offload TP0 CPU cache is not registered")
        if has_prefill and not self.sparse_kv_offload_config.keep_device_kv_cache:
            raise RuntimeError(
                "Sparse KV offload prefill offload requires "
                "keep_device_kv_cache=True; a PD-disaggregated decode node "
                "never stages prefill KV in an NPU paged cache"
            )

        if has_prefill:
            if k_cache_npu is None or v_cache_npu is None:
                raise ValueError("prefill offload requires NPU paged K/V caches")
            device = k_cache_npu.device
        else:
            if k is None or v is None:
                raise ValueError("decode offload requires current-token K/V")
            device = k.device

        slots = slot_mapping.reshape(-1).to(device=device, dtype=torch.int64)
        token_count = slots.numel()
        if token_count > self.max_num_tokens:
            raise ValueError(
                "Sparse KV offload rows exceed D2H descriptor capacity, "
                f"got {token_count}, capacity={self.max_num_tokens}"
            )

        num_k_slots = k_cache_cpu.numel() * k_cache_cpu.element_size() // self.token_size_bytes_k
        num_v_slots = v_cache_cpu.numel() * v_cache_cpu.element_size() // self.token_size_bytes_v
        if num_k_slots != num_v_slots or num_k_slots <= 0:
            raise ValueError(
                f"Sparse KV offload CPU K/V pools have incompatible token capacities: k={num_k_slots}, v={num_v_slots}"
            )
        descriptor_builder = getattr(self, "fused_writeback_descriptor_builder", None)
        if (
            self.use_fused_overlap
            and not has_prefill
            and descriptor_builder is not None
            and token_count > 0
            and num_k_slots < FSA_WRITEBACK_MAX_TOKEN_CAPACITY
            and k.dtype == torch.bfloat16
            and v.dtype == torch.bfloat16
        ):
            k_rows = k.reshape(-1, self.token_size_bytes_k // k.element_size()).contiguous()
            v_rows = v.reshape(-1, self.token_size_bytes_v // v.element_size()).contiguous()
            if k_rows.shape[0] != token_count or v_rows.shape[0] != token_count:
                raise ValueError("decode K/V row counts must match slot_mapping")
            descriptor_builder(
                slots,
                k_rows,
                v_rows,
                self.d2h_src_ptrs_npu,
                self.d2h_dst_ptrs_npu,
                self.d2h_lengths_npu,
                self.d2h_size_npu,
                num_k_slots,
                k_cache_cpu.data_ptr(),
                v_cache_cpu.data_ptr(),
                self.token_size_bytes_k,
                self.token_size_bytes_v,
            )
            result = offload.sparse_copy(
                self.d2h_src_ptrs_npu,
                self.d2h_dst_ptrs_npu,
                self.d2h_lengths_npu,
                self.d2h_size_npu,
                device,
            )
            if result not in (None, 0):
                raise RuntimeError(f"memfabric D2H sparse_copy failed with result={result}")
            return
        layout_cache = None
        cached_layout = None
        if (
            capturing
            and not has_prefill
            and getattr(self, "fused_reuse_writeback_layout", False)
            and getattr(self, "fused_writeback_capture_token", None) is not None
            and getattr(get_forward_context(), "ascend_graph_capture_token", None) is self.fused_writeback_capture_token
        ):
            layout_cache = self.fused_writeback_layouts
            layout_key = (
                id(slot_mapping),
                num_k_slots,
                self.token_size_bytes_k,
                self.token_size_bytes_v,
                device,
                torch_npu.npu.current_stream().npu_stream,
            )
            cached_layout = layout_cache.get(layout_key)
        if cached_layout is None:
            valid = (slots >= 0) & (slots < num_k_slots)
            safe_slots = slots.clamp(min=0, max=num_k_slots - 1)
        else:
            _, valid, safe_slots, key_offsets, rope_offsets = cached_layout

        if has_prefill:
            assert k_cache_npu is not None and v_cache_npu is not None
            src_k = int(k_cache_npu.data_ptr()) + safe_slots * self.token_size_bytes_k
            src_v = int(v_cache_npu.data_ptr()) + safe_slots * self.token_size_bytes_v
        else:
            assert k is not None and v is not None
            k_rows = k.reshape(-1, self.token_size_bytes_k // k.element_size())
            v_rows = v.reshape(-1, self.token_size_bytes_v // v.element_size())
            if k_rows.shape[0] != token_count or v_rows.shape[0] != token_count:
                raise ValueError("decode K/V row counts must match slot_mapping")
            if not k_rows.is_contiguous():
                k_rows = k_rows.contiguous()
            if not v_rows.is_contiguous():
                v_rows = v_rows.contiguous()
            token_indices = self.d2h_token_indices_npu[:token_count]
            src_k = int(k_rows.data_ptr()) + token_indices * self.token_size_bytes_k
            src_v = int(v_rows.data_ptr()) + token_indices * self.token_size_bytes_v

        if layout_cache is None:
            dst_k = int(k_cache_cpu.data_ptr()) + safe_slots * self.token_size_bytes_k
            dst_v = int(v_cache_cpu.data_ptr()) + safe_slots * self.token_size_bytes_v
        else:
            if cached_layout is None:
                key_offsets = safe_slots * self.token_size_bytes_k
                rope_offsets = safe_slots * self.token_size_bytes_v
                layout_cache[layout_key] = (slot_mapping, valid, safe_slots, key_offsets, rope_offsets)
            dst_k = int(k_cache_cpu.data_ptr()) + key_offsets
            dst_v = int(v_cache_cpu.data_ptr()) + rope_offsets
        self.d2h_src_ptrs_npu[:token_count].copy_(src_k)
        self.d2h_src_ptrs_npu[token_count : 2 * token_count].copy_(src_v)
        self.d2h_dst_ptrs_npu[:token_count].copy_(dst_k)
        self.d2h_dst_ptrs_npu[token_count : 2 * token_count].copy_(dst_v)
        self.d2h_lengths_npu[:token_count].fill_(self.token_size_bytes_k)
        self.d2h_lengths_npu[token_count : 2 * token_count].fill_(self.token_size_bytes_v)
        self.d2h_lengths_npu[:token_count].masked_fill_(~valid, 0)
        self.d2h_lengths_npu[token_count : 2 * token_count].masked_fill_(~valid, 0)
        self.d2h_size_npu.fill_(2 * token_count)

        result = offload.sparse_copy(
            self.d2h_src_ptrs_npu,
            self.d2h_dst_ptrs_npu,
            self.d2h_lengths_npu,
            self.d2h_size_npu,
            device,
        )
        if result not in (None, 0):
            raise RuntimeError(f"memfabric D2H sparse_copy failed with result={result}")

    def onload_topk_kv(
        self,
        layer_name: str,
        num_tokens: int,
        num_reqs: int,
        block_table: torch.Tensor,
        topk_indices_npu: torch.Tensor,
        current_slots_npu: torch.Tensor,
        req_ids_npu: torch.Tensor,
        stable_prefix_lens_npu: torch.Tensor,
        token_to_req_npu: torch.Tensor | None = None,
        capturing: bool = False,
        skip_topk: bool = False,
    ):
        layer_id = self._get_offload_layer_id(layer_name)
        if num_tokens > self.max_num_topk_rows:
            raise ValueError(
                "Sparse KV offload topk rows exceed configured workspace, "
                f"num_tokens={num_tokens}, max_num_topk_rows={self.max_num_topk_rows}"
            )
        if layer_id in [0, self.mtp_layer_id]:
            # metadata which are same across all layers, only compute/copy once in first layer.
            # last layer (mtp layer) may have different metadata, do not skip.
            if token_to_req_npu is not None:
                # spec decode case, expand block_table to actual num decode tokens.
                token_to_req_cpu = self.lru_token_to_req_cpu[:num_tokens]
                token_to_req_cpu.copy_(token_to_req_npu[:num_tokens], non_blocking=capturing)
                block_table_expanded = torch.index_select(block_table, 0, token_to_req_npu[:num_tokens].to(torch.int64))
                self.block_table_expanded_cpu[:num_tokens].copy_(block_table_expanded, non_blocking=capturing)
            else:
                self.block_table_cpu[:num_reqs].copy_(block_table, non_blocking=capturing)
            self.lru_req_ids_cpu[:num_tokens].copy_(req_ids_npu[:num_tokens], non_blocking=capturing)
            self.lru_stable_prefix_lens_cpu[:num_tokens].copy_(
                stable_prefix_lens_npu[:num_tokens],
                non_blocking=capturing,
            )

        if skip_topk:
            assert layer_id > 0, "No previous layer to reuse."
            gvas_offset = self.gvas_k_bases[layer_id] - self.gvas_k_bases[layer_id - 1]
            addr_offset = self.addr_k_bases[layer_id] - self.addr_k_bases[layer_id - 1]
            assert self.gvas_v_bases[layer_id] - self.gvas_v_bases[layer_id - 1] == gvas_offset, (
                "k/v gvas base delta mismatch."
            )
            assert self.addr_v_bases[layer_id] - self.addr_v_bases[layer_id - 1] == addr_offset, (
                "k/v addr base delta mismatch."
            )
            self.gvas_buffer_npu += gvas_offset
            self.addr_buffer_npu += addr_offset
        else:
            if token_to_req_npu is not None:
                block_table_cpu = self.block_table_expanded_cpu[:num_tokens]
            else:
                block_table_cpu = self.block_table_cpu[:num_reqs]
            topk_indices_cpu = self.lru_topk_indices_cpu[:num_tokens]
            topk_indices_cpu.copy_(topk_indices_npu[:num_tokens], non_blocking=capturing)

            args = (
                num_tokens,
                self.lru_miss_count_cpu_list[layer_id][:num_tokens],
                self.lru_miss_tokens_cpu_list[layer_id][:num_tokens],
                self.lru_miss_slots_cpu_list[layer_id][:num_tokens],
                self.lru_req_ids_ptr,
                self.lru_last_req_ids_ptrs[layer_id],
                self.lru_topk_indices_ptr,
                self.lru_stable_prefix_lens_ptr,
                self.lru_slot_to_token_ptrs[layer_id],
                self.lru_slots_ptrs[layer_id],
                self.lru_current_slots_ptr,
                self.lru_miss_count_ptrs[layer_id],
                self.lru_miss_tokens_ptrs[layer_id],
                self.lru_miss_slots_ptrs[layer_id],
                block_table_cpu,
                self.block_size,
                self.token_size_bytes_k,
                self.token_size_bytes_v,
                self.gvas_k_bases[layer_id],
                self.gvas_v_bases[layer_id],
                self.addr_k_bases[layer_id],
                self.addr_v_bases[layer_id],
                self.lru_token_mark_workspace_ptr,
                self.lru_token_pos_workspace_ptr,
                self.lru_slot_workspace_ptr,
                self.lru_miss_position_workspace_ptr,
                self.lru_epochs_ptr,
                self.gvas_buffer_cpu,
                self.addr_buffer_cpu,
                self.size_buffer_cpu,
                self.num_tokens_buffer_cpu,
                layer_id,
            )

            if capturing:
                current_compute_stream = torch_npu.npu.current_stream()
                subscribed_compute_streams = get_subscribed_compute_streams()
                if current_compute_stream not in subscribed_compute_streams:
                    torch_npu.npu._subscribe_report(current_compute_stream)
                    subscribed_compute_streams.add(current_compute_stream)
                torch_npu.npu._launch_host_func(
                    current_compute_stream,
                    self._onload_topk_kv_cpu,
                    args,
                )
            else:
                self._onload_topk_kv_cpu(args)

            self.sparse_copy_args_buffer_npu.copy_(self.sparse_copy_args_buffer_cpu, non_blocking=capturing)

        if self.tp_size > 1:
            # Make sure that tp0 d2h is finished before other tp's h2d.
            # NOTE we can't use barrier since it can't be captured in graph.
            self.tp_group.broadcast(torch.empty([], dtype=torch.int8, device="npu"), src=0)
        offload.sparse_copy(
            self.gvas_buffer_npu,
            self.addr_buffer_npu,
            self.size_buffer_npu,
            self.num_tokens_buffer_npu,
            self.topk_buffers_k[0].device,
        )

        current_slots_cpu = self.lru_current_slots_cpu[:num_tokens]
        current_slots_npu[:num_tokens].copy_(current_slots_cpu, non_blocking=capturing)

    def prepare_fused_overlap_external_plan(
        self,
        layer_name: str,
        num_tokens: int,
        topk_indices_npu: torch.Tensor,
        req_ids_npu: torch.Tensor,
        stable_prefix_lens_npu: torch.Tensor,
        visible_seq_lens_npu: torch.Tensor,
        selection_membership_map: torch.Tensor,
        capturing: bool = False,
        skip_topk: bool = False,
        skip_save_wait: bool = False,
    ) -> bool:
        self._validate_fused_overlap_external_plan_inputs(
            num_tokens,
            topk_indices_npu,
            req_ids_npu,
            stable_prefix_lens_npu,
            visible_seq_lens_npu,
            selection_membership_map,
        )
        layer_id = self._get_offload_layer_id(layer_name)
        plan_start = FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT - self.topk
        plan_storage = selection_membership_map[
            :num_tokens,
            plan_start:FSA_SELECTION_MEMBERSHIP_REQUIRER_COLUMNS,
        ]
        encoded_plan_stride = selection_membership_map.stride(0)
        async_plan = capturing or self.fused_async_plan

        owner_layer_id = self.fused_overlap_plan_owner_layer_id
        owner_map = self.fused_overlap_plan_membership_map
        can_reuse_owner_plan = (
            skip_topk
            and owner_layer_id is not None
            and layer_id > owner_layer_id
            and self.fused_overlap_plan_topk == self.topk
            and self.fused_overlap_plan_num_tokens == num_tokens
            and owner_map is not None
        )
        if can_reuse_owner_plan:
            assert owner_map is not None
            if selection_membership_map.data_ptr() != owner_map.data_ptr():
                if self.fused_async_plan and not capturing:
                    self.fused_plan_stream.synchronize()
                if capturing:
                    torch_npu.npu.current_stream().wait_stream(self.fused_plan_stream)
                plan_storage.copy_(
                    owner_map[:num_tokens, plan_start:FSA_SELECTION_MEMBERSHIP_REQUIRER_COLUMNS],
                    non_blocking=capturing,
                )
            return True
        if self._fused_overlap_plan_already_run_this_pass(layer_id, num_tokens, capturing):
            # This layer's external plan already ran on fused_plan_stream in
            # the current forward pass - either from the side-stream group
            # launch (miss_onboard_mode=side_stream) or from the owner-time
            # group plan under offload_shared_indexer_only. The shared
            # membership map columns are current; a second planner run would
            # see its own LRU updates and emit an all-hit plan over slots
            # that were never gathered.
            return True

        def run_planner(enqueue: bool) -> None:
            planner = (
                self.sparse_kv_offload_cpp.enqueue_lru_resident_compact_with_plan_stable_rows
                if enqueue
                else self.sparse_kv_offload_cpp.lru_resident_compact_with_plan_stable_rows
            )
            planner(
                self.lru_req_ids_ptr,
                self.lru_last_req_ids_ptrs[layer_id],
                self.lru_topk_indices_ptr,
                self.lru_stable_prefix_lens_ptr,
                self.lru_slot_to_token_ptrs[layer_id],
                self.lru_slots_ptrs[layer_id],
                self.lru_current_slots_ptr,
                self.lru_miss_count_ptrs[layer_id],
                self.lru_miss_tokens_ptrs[layer_id],
                self.lru_miss_slots_ptrs[layer_id],
                self.lru_token_mark_workspace_ptr,
                self.lru_token_pos_workspace_ptr,
                self.lru_slot_workspace_ptr,
                self.lru_miss_position_workspace_ptr,
                self.lru_epochs_ptr,
                self.lru_physical_row_workspace_ptr,
                self.max_num_topk_rows,
                plan_storage.data_ptr(),
                encoded_plan_stride,
                num_tokens,
                self.topk,
                self.topk_buffer_size,
                self.max_model_len,
                self.lru_workspace_threads,
                self.lru_workspace_threads,
                self.lru_visible_seq_lens_ptr,
            )

        # Metadata batching: req_ids / stable_prefix / visible_seq are
        # identical for every group plan in a forward pass (only the topk
        # differs per group), so stage them once per pass instead of once
        # per plan (22 redundant D2H triplets per decode step otherwise).
        meta_staged = (
            getattr(self, "_plan_shared_meta_token", None) is get_forward_context()
            if is_forward_context_available()
            else False
        )

        def copy_inputs(non_blocking: bool) -> None:
            pairs = [(self.lru_topk_indices_cpu, topk_indices_npu)]
            if not meta_staged:
                pairs += [
                    (self.lru_req_ids_cpu, req_ids_npu),
                    (self.lru_stable_prefix_lens_cpu, stable_prefix_lens_npu),
                    (self.lru_visible_seq_lens_cpu, visible_seq_lens_npu),
                ]
            for target, tensor in pairs:
                target[:num_tokens].copy_(tensor, non_blocking=non_blocking)
                if non_blocking and not capturing:
                    tensor.record_stream(self.fused_plan_stream)
            if not meta_staged and is_forward_context_available():
                self._plan_shared_meta_token = get_forward_context()

        if async_plan:
            return self._run_fused_overlap_plan_async(
                layer_name=layer_name,
                layer_id=layer_id,
                num_tokens=num_tokens,
                plan_storage=plan_storage,
                encoded_plan_stride=encoded_plan_stride,
                capturing=capturing,
                selection_membership_map=selection_membership_map,
                run_planner=run_planner,
                copy_inputs=copy_inputs,
                skip_save_wait=skip_save_wait,
                mirror_miss_plan=False,
                plan_ready_event=None,
            )

        planner_error = None
        if self.tp_rank == 0:
            self.fused_plan_status_npu.zero_()
            try:
                copy_inputs(non_blocking=False)
                run_planner(enqueue=False)
                self.fused_plan_current_linear_slots_npu[:num_tokens].copy_(
                    self.lru_physical_row_workspace[
                        self.max_num_topk_rows * 2 : self.max_num_topk_rows * 2 + num_tokens
                    ]
                )
            except Exception as exc:
                planner_error = exc
                self.fused_plan_status_npu.fill_(1)
        self.tp_group.broadcast(self.fused_plan_metadata_npu, src=0)
        if int(self.fused_plan_status_npu.item()) != 0:
            detail = (
                f"{type(planner_error).__name__}: {planner_error}"
                if planner_error is not None
                else "TP0 external planner failed"
            )
            raise RuntimeError(
                f"SFA fused_overlap external planner failed: layer={layer_name}, tp_rank={self.tp_rank}, {detail}"
            ) from planner_error
        self.fused_overlap_plan_owner_layer_id = layer_id
        self.fused_overlap_plan_topk = self.topk
        self.fused_overlap_plan_num_tokens = num_tokens
        self.fused_overlap_plan_membership_map = selection_membership_map
        return True

    def _fused_overlap_plan_already_run_this_pass(self, layer_id: int, num_tokens: int, capturing: bool) -> bool:
        """Whether this layer's plan already ran during the current forward pass.

        Only meaningful for the side-stream group onboarding, where the group
        owner launches the plan-owner member's external plan early
        (launch_fs_group_onboard). The ForwardContext object identity is the
        step token: it is stable across one forward pass and distinct across
        passes, including inside ACL graph capture recording.
        """
        if not (
            self.fused_overlap_plan_owner_layer_id == layer_id
            and self.fused_overlap_plan_num_tokens == num_tokens
            and self.fused_overlap_plan_topk == self.topk
            and getattr(self, "fused_overlap_plan_step_token", None) is not None
            and is_forward_context_available()
        ):
            return False
        return self.fused_overlap_plan_step_token is get_forward_context()

    def _run_fused_overlap_plan_async(
        self,
        *,
        layer_name: str,
        layer_id: int,
        num_tokens: int,
        plan_storage: torch.Tensor,
        encoded_plan_stride: int,
        capturing: bool,
        selection_membership_map: torch.Tensor,
        run_planner,
        copy_inputs,
        mirror_miss_plan: bool,
        plan_ready_event,
        skip_save_wait: bool = False,
    ) -> bool:
        """Enqueue the external LRU plan on fused_plan_stream (stream-ordered).

        ``mirror_miss_plan`` additionally mirrors the planner's miss lists and
        logical->physical row map into the NPU staging buffers (TP0) and
        broadcasts them to every TP rank, so the side-stream pre-copy kernel
        can consume them without any host reads. ``plan_ready_event`` (when
        given) is recorded on fused_plan_stream after everything the side
        stream depends on, ordering the pre-copy after the plan.
        """
        plan_inputs_ready = torch_npu.npu.current_stream().record_event()
        with torch_npu.npu.stream(self.fused_plan_stream):
            self.fused_plan_stream.wait_event(plan_inputs_ready)
            if self.tp_rank == 0:
                copy_inputs(non_blocking=True)
                run_planner(enqueue=True)
                self.fused_plan_current_linear_slots_npu[:num_tokens].copy_(
                    self.lru_physical_row_workspace[
                        self.max_num_topk_rows * 2 : self.max_num_topk_rows * 2 + num_tokens
                    ],
                    non_blocking=True,
                )
                if mirror_miss_plan:
                    # Stream-ordered after the planner host callback: the
                    # miss lists / physical rows are pinned CPU tensors the
                    # callback fills before these H2D mirrors execute.
                    self.fs_group_plan_counts_npu[:num_tokens].copy_(
                        self.lru_miss_count_cpu_list[layer_id][:num_tokens],
                        non_blocking=True,
                    )
                    self.fs_group_plan_tokens_npu[:num_tokens].copy_(
                        self.lru_miss_tokens_cpu_list[layer_id][:num_tokens],
                        non_blocking=True,
                    )
                    self.fs_group_plan_slots_npu[:num_tokens].copy_(
                        self.lru_miss_slots_cpu_list[layer_id][:num_tokens],
                        non_blocking=True,
                    )
                    self.fs_group_plan_phys_npu[:num_tokens].copy_(
                        self.lru_physical_row_workspace[:num_tokens],
                        non_blocking=True,
                    )
                if (
                    capturing
                    and self.tp_size > 1
                    and not mirror_miss_plan
                    and not skip_save_wait
                ):
                    # Member-time plan: order after this step's current-KV
                    # D2H (the planner's CPU-pool view includes it). SKIPPED
                    # for the group launch (mirror_miss_plan): the owner is
                    # device-resident, nothing has been recorded on
                    # current_kv_save_stream yet in this captured step, and
                    # an event wait without a matching record is rejected by
                    # ACL graph capture. The members' own current-KV ordering
                    # is preserved by inject_current_kv_into_selection,
                    # which waits current_kv_save_stream after their D2H.
                    self.fused_plan_stream.wait_stream(self.current_kv_save_stream)
            if mirror_miss_plan:
                # Distribute the miss plan to every TP rank: the shared CPU
                # pool is TP0-owned, so only TP0 runs the planner. Only the
                # live prefix is broadcast (counts | tokens | slots | phys).
                self.tp_group.broadcast(self.fs_group_plan_staging_npu[: num_tokens * (3 * self.topk + 1)], src=0)
            self.tp_group.broadcast(self.fused_plan_metadata_npu, src=0)
            if plan_ready_event is not None:
                self.fused_plan_stream.record_event(plan_ready_event)
        self.fused_overlap_plan_owner_layer_id = layer_id
        self.fused_overlap_plan_topk = self.topk
        self.fused_overlap_plan_num_tokens = num_tokens
        self.fused_overlap_plan_membership_map = selection_membership_map
        self.fused_overlap_plan_step_token = get_forward_context() if is_forward_context_available() else None
        return True

    def _validate_fused_overlap_external_plan_inputs(
        self,
        num_tokens: int,
        topk_indices_npu: torch.Tensor,
        req_ids_npu: torch.Tensor,
        stable_prefix_lens_npu: torch.Tensor,
        visible_seq_lens_npu: torch.Tensor,
        selection_membership_map: torch.Tensor,
    ) -> None:
        if not self.use_fused_overlap:
            raise RuntimeError("external FSA plan requires fused_overlap mode")
        if num_tokens <= 0 or num_tokens > self.max_num_topk_rows:
            raise ValueError(
                "external FSA plan rows exceed configured workspace: "
                f"num_tokens={num_tokens}, max_rows={self.max_num_topk_rows}"
            )
        expected_topk_shape = (num_tokens, self.topk)
        if tuple(topk_indices_npu.shape) != expected_topk_shape:
            raise ValueError(
                "external FSA plan requires flattened single-head TopK input: "
                f"expected={expected_topk_shape}, actual={tuple(topk_indices_npu.shape)}"
            )
        if tuple(req_ids_npu.shape) != (num_tokens,):
            raise ValueError(
                "external FSA plan requires one request id per logical row: "
                f"expected=({num_tokens},), actual={tuple(req_ids_npu.shape)}"
            )
        if tuple(stable_prefix_lens_npu.shape) != (num_tokens,):
            raise ValueError(
                "external FSA plan requires one stable prefix length per logical row: "
                f"expected=({num_tokens},), "
                f"actual={tuple(stable_prefix_lens_npu.shape)}"
            )
        if tuple(visible_seq_lens_npu.shape) != (num_tokens,):
            raise ValueError(
                "external FSA plan requires one visible KV length per logical row: "
                f"expected=({num_tokens},), "
                f"actual={tuple(visible_seq_lens_npu.shape)}"
            )
        if (
            selection_membership_map.dim() != 2
            or selection_membership_map.shape[0] < num_tokens
            or selection_membership_map.shape[1] < FSA_SELECTION_MEMBERSHIP_REQUIRER_COLUMNS
            or selection_membership_map.dtype != torch.int16
            or selection_membership_map.device.type != "cpu"
        ):
            raise ValueError(
                "external FSA plan requires mapped CPU int16 membership storage: "
                f"min_shape=({num_tokens}, {FSA_SELECTION_MEMBERSHIP_REQUIRER_COLUMNS}), "
                f"actual_shape={tuple(selection_membership_map.shape)}, "
                f"dtype={selection_membership_map.dtype}, "
                f"device={selection_membership_map.device}"
            )

    def inject_current_kv_into_selection(
        self,
        layer_name: str,
        num_tokens: int,
        selection_kv_cache: torch.Tensor,
        selection_k_rope: torch.Tensor,
        capturing: bool = False,
    ) -> None:
        layer_id = self._get_offload_layer_id(layer_name)
        current_kv = self.current_kv_by_layer.get(layer_id)
        if current_kv is None:
            raise RuntimeError(f"current decode K/V is unavailable for fused layer {layer_name}")
        if capturing or self.fused_async_plan:
            torch_npu.npu.current_stream().wait_stream(self.fused_plan_stream)
        if self.tp_rank == 0 and capturing:
            torch_npu.npu.current_stream().wait_stream(self.current_kv_save_stream)
        if capturing and self.tp_size > 1 and layer_id != self.fused_overlap_plan_owner_layer_id:
            self.tp_group.broadcast(self.fused_plan_status_npu, src=0)
        current_k, current_rope = current_kv
        current_k = current_k.reshape(-1, selection_kv_cache.shape[-1])[:num_tokens]
        current_rope = current_rope.reshape(-1, selection_k_rope.shape[-1])[:num_tokens]
        linear_slots = self.fused_plan_current_linear_slots_npu[:num_tokens]
        indices = linear_slots.view(-1, 1)
        flat_kv = selection_kv_cache.reshape(-1, selection_kv_cache.shape[-1])
        flat_rope = selection_k_rope.reshape(-1, selection_k_rope.shape[-1])
        paired_scatter = getattr(self, "fused_current_scatter", None)
        if paired_scatter is not None and paired_scatter(linear_slots, current_k, current_rope, flat_kv, flat_rope):
            return
        torch_npu.npu_scatter_nd_update_(flat_kv, indices, current_k)
        torch_npu.npu_scatter_nd_update_(flat_rope, indices, current_rope)

    def wait_for_current_kv_writeback(self, capturing: bool = False) -> None:
        if self.use_fused_overlap and capturing and self.tp_rank == 0:
            torch_npu.npu.current_stream().wait_stream(self.current_kv_save_stream)

    # ------------------------------------------------------------------
    # Shared-indexer group onboarding (offload_shared_indexer_only +
    # miss_onboard_mode=side_stream)
    # ------------------------------------------------------------------
    def _get_fs_copy_op(self):
        """Lazily resolve npu_lim_copy_descriptors; None on older builds."""
        if self._fs_copy_op_resolved is _FS_COPY_OP_UNRESOLVED:
            op = None
            for namespace in (
                getattr(torch.ops, "_C_ascend", None),
                getattr(torch.ops, "custom", None),
            ):
                if namespace is None:
                    continue
                op = getattr(namespace, "npu_lim_copy_descriptors", None)
                if op is not None:
                    break
            if op is None:
                logger.warning_once(
                    "npu_lim_copy_descriptors is not registered in the installed "
                    "vllm_ascend_C build; sparse_kv_offload_config."
                    "miss_onboard_mode=side_stream falls back to inline miss "
                    "resolution inside the fused attention operator. Rebuild "
                    "vllm_ascend_C with csrc/attention/lim_copy_descriptors to "
                    "enable the side-stream pre-copy."
                )
            self._fs_copy_op_resolved = op
        return self._fs_copy_op_resolved

    @property
    def fs_group_onboard_ready(self) -> bool:
        return bool(getattr(self, "_fs_group_states", None)) and self._fs_group_params is not None

    def configure_fs_groups(self, owner_to_members: dict[str, list[str]]) -> None:
        """Bind the shared-indexer groups that get side-stream onboarding.

        Called by the model runner after register_kv_caches and before ACL
        graph capture. Only resident owners' groups are passed in; when the
        npu_lim_copy_descriptors extension is unavailable the group table
        stays empty and every member keeps the inline miss path.
        """
        self._fs_group_states = {}
        self._fs_group_by_member = {}
        self._fs_group_side_stream = None
        self._fs_group_params = None
        if not owner_to_members or not any(owner_to_members.values()):
            return
        op = self._get_fs_copy_op()
        if op is None:
            return
        if self.fs_head_dim_k > FS_GROUP_KV_DIM_MAX or self.fs_head_dim_v > FS_GROUP_ROPE_DIM_MAX:
            raise RuntimeError(
                "side-stream miss onboarding head dims exceed the "
                "npu_lim_copy_descriptors kernel caps (LCD_KV_DIM_MAX="
                f"{FS_GROUP_KV_DIM_MAX}, LCD_ROPE_DIM_MAX={FS_GROUP_ROPE_DIM_MAX}): "
                f"kv_lora_rank={self.fs_head_dim_k}, qk_rope_head_dim={self.fs_head_dim_v}"
            )
        device = self.topk_buffers_k[0].device
        # params = [block_size, capacity(topk_buffer_size), miss_stride(topk),
        #           kv_dim, rope_dim, row_capacity(max_num_topk_rows)]; the
        # kernel bounds linear destination slots by row_capacity * capacity
        # (the whole selection buffer).
        self._fs_group_params = torch.tensor(
            [
                self.block_size,
                self.topk_buffer_size,
                self.topk,
                self.fs_head_dim_k,
                self.fs_head_dim_v,
                self.max_num_topk_rows,
            ],
            dtype=torch.int64,
            device=device,
        )
        for owner_name, member_names in owner_to_members.items():
            host_ptrs: dict[str, torch.Tensor] = {}
            dev_ptrs: dict[str, torch.Tensor] = {}
            for member_name in member_names:
                layer_id = self._get_offload_layer_id(member_name)
                host_ptrs[member_name] = torch.tensor(
                    [self.gvas_k_bases[layer_id], self.gvas_v_bases[layer_id]],
                    dtype=torch.int64,
                    device=device,
                )
                dev_ptrs[member_name] = torch.tensor(
                    [self.addr_k_bases[layer_id], self.addr_v_bases[layer_id]],
                    dtype=torch.int64,
                    device=device,
                )
            state = _FSGroupRuntime(
                member_names=list(member_names),
                host_ptrs=host_ptrs,
                dev_ptrs=dev_ptrs,
                plan_ready_event=None,
                done_events={},
                active_geometry=torch.zeros(2, dtype=torch.int64, device=device),
            )
            self._fs_group_states[owner_name] = state
            for member_name in member_names:
                self._fs_group_by_member[member_name] = owner_name
        logger.info(
            "side-stream miss onboarding configured for %s shared-indexer groups "
            "(%s shared members) on miss_onboard_mode=side_stream.",
            len(self._fs_group_states),
            sum(len(state.member_names) for state in self._fs_group_states.values()),
        )

    def fs_group_launched_for(self, member_impl) -> bool:
        """Whether the member's group onboarding launched in this forward pass."""
        member_name = member_impl._offload_layer_name()
        owner_name = self._fs_group_by_member.get(member_name)
        if owner_name is None:
            return False
        state = self._fs_group_states.get(owner_name)
        if state is None or state.last_launch_token is None:
            return False
        if not is_forward_context_available():
            return False
        return state.last_launch_token is get_forward_context()

    def wait_fs_group_onboard(self, member_impl) -> None:
        """Order the member's attention after the group's pre-copy.

        The pre-copy kernels run on fused_plan_stream (capture-safe; see
        launch_fs_group_onboard), so a stream join orders the member after
        both the external plan and the copies.
        """
        fused_plan_stream = getattr(self, "fused_plan_stream", None)
        if fused_plan_stream is None:
            return
        member_name = member_impl._offload_layer_name()
        owner_name = self._fs_group_by_member.get(member_name)
        if owner_name is None:
            return
        if self._fs_group_states.get(owner_name) is None:
            return
        torch_npu.npu.current_stream().wait_stream(fused_plan_stream)

    def launch_fs_group_onboard(
        self,
        owner_impl,
        topk_indices_decode: torch.Tensor,
        common_inputs,
    ) -> None:
        """Pre-copy the group's miss KV on the side stream, at owner time.

        Runs the plan-owner member's external LRU plan on fused_plan_stream
        (early, during the resident owner's attention forward), mirrors the
        miss plan to NPU, broadcasts it across TP, then launches one
        npu_lim_copy_descriptors kernel per shared member on the side stream.
        The copies overlap the owner's attention + MoE compute; each member
        later waits only on its own done event and finds every top-k row
        already resident in its selection buffer.
        """
        if not self.fs_group_onboard_ready:
            return
        owner_name = owner_impl._offload_layer_name()
        state = self._fs_group_states.get(owner_name)
        if state is None or not state.member_names:
            return
        num_tokens = topk_indices_decode.shape[0]
        if num_tokens <= 0 or num_tokens > self.max_num_topk_rows:
            return
        if self.fused_overlap_membership_map is None or self.fused_overlap_membership_map_rows < num_tokens:
            return
        plan_owner = state.member_names[0]
        plan_owner_layer_id = self._get_offload_layer_id(plan_owner)
        capturing = get_forward_context().capturing if is_forward_context_available() else False
        self._validate_fused_overlap_external_plan_inputs(
            num_tokens,
            topk_indices_decode.squeeze(1),
            common_inputs.current_req_ids[:num_tokens],
            common_inputs.stable_prefix_lens[:num_tokens],
            common_inputs.full_kv_actual_seq[:num_tokens],
            self.fused_overlap_membership_map,
        )
        plan_start = FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT - self.topk
        plan_storage = self.fused_overlap_membership_map[
            :num_tokens,
            plan_start:FSA_SELECTION_MEMBERSHIP_REQUIRER_COLUMNS,
        ]
        encoded_plan_stride = self.fused_overlap_membership_map.stride(0)

        def run_planner(enqueue: bool) -> None:
            planner = (
                self.sparse_kv_offload_cpp.enqueue_lru_resident_compact_with_plan_stable_rows
                if enqueue
                else self.sparse_kv_offload_cpp.lru_resident_compact_with_plan_stable_rows
            )
            planner(
                self.lru_req_ids_ptr,
                self.lru_last_req_ids_ptrs[plan_owner_layer_id],
                self.lru_topk_indices_ptr,
                self.lru_stable_prefix_lens_ptr,
                self.lru_slot_to_token_ptrs[plan_owner_layer_id],
                self.lru_slots_ptrs[plan_owner_layer_id],
                self.lru_current_slots_ptr,
                self.lru_miss_count_ptrs[plan_owner_layer_id],
                self.lru_miss_tokens_ptrs[plan_owner_layer_id],
                self.lru_miss_slots_ptrs[plan_owner_layer_id],
                self.lru_token_mark_workspace_ptr,
                self.lru_token_pos_workspace_ptr,
                self.lru_slot_workspace_ptr,
                self.lru_miss_position_workspace_ptr,
                self.lru_epochs_ptr,
                self.lru_physical_row_workspace_ptr,
                self.max_num_topk_rows,
                plan_storage.data_ptr(),
                encoded_plan_stride,
                num_tokens,
                self.topk,
                self.topk_buffer_size,
                self.max_model_len,
                self.lru_workspace_threads,
                self.lru_workspace_threads,
                self.lru_visible_seq_lens_ptr,
                # Group side-stream pre-copy: encode assigned misses as HITS
                # so the member kernels read the pre-copied selection rows
                # and skip the inline host-pool gather (the npu_lim_copy_
                # descriptors launches below fill those slots first; the
                # fused_plan_stream join orders them before the members).
                mark_misses_resident=True,
            )

        def copy_inputs(non_blocking: bool) -> None:
            for target, tensor in (
                (self.lru_topk_indices_cpu, topk_indices_decode.squeeze(1)),
                (self.lru_req_ids_cpu, common_inputs.current_req_ids[:num_tokens]),
                (self.lru_stable_prefix_lens_cpu, common_inputs.stable_prefix_lens[:num_tokens]),
                (self.lru_visible_seq_lens_cpu, common_inputs.full_kv_actual_seq[:num_tokens]),
            ):
                target[:num_tokens].copy_(tensor, non_blocking=non_blocking)
                if non_blocking and not capturing:
                    tensor.record_stream(self.fused_plan_stream)

        if not self._run_fused_overlap_plan_async(
            layer_name=plan_owner,
            layer_id=plan_owner_layer_id,
            num_tokens=num_tokens,
            plan_storage=plan_storage,
            encoded_plan_stride=encoded_plan_stride,
            capturing=capturing,
            selection_membership_map=self.fused_overlap_membership_map,
            run_planner=run_planner,
            copy_inputs=copy_inputs,
            mirror_miss_plan=True,
            plan_ready_event=None,
        ):
            return

        op = self._get_fs_copy_op()
        assert op is not None
        block_table = common_inputs.full_kv_block_table[:num_tokens]
        block_table_width = block_table.shape[1]
        # CANN ACL-graph capture requires every stream to be joined to the
        # capture origin; fused_plan_stream already participates in the
        # captured decode graph (external plan + mirrors + broadcast), and
        # the member-side current-KV injection already joins it via
        # current_stream().wait_stream(fused_plan_stream), which now also
        # orders these pre-copy kernels before the member's fused attention.
        with torch_npu.npu.stream(self.fused_plan_stream):
            # Fold the logical->physical row map into the miss slots so the
            # kernel receives linear destination slots
            # (physical_row * capacity + slot); int32 is safe because
            # physical rows are bounded by max_num_topk_rows (int16 plan
            # encoding) and capacity by topk_buffer_size. In-place ops keep
            # the side stream free of per-step allocations under capture.
            torch.mul(
                self.fs_group_plan_phys_npu[:num_tokens].unsqueeze(1),
                self.fs_group_capacity_row,
                out=self.fs_group_dst_slots_npu[:num_tokens],
            )
            self.fs_group_dst_slots_npu[:num_tokens].add_(self.fs_group_plan_slots_npu[:num_tokens])
            geo_host = state.geometry_host_buffers.get(num_tokens)
            if geo_host is None:
                try:
                    geo_host = torch.zeros(2, dtype=torch.int64, pin_memory=True)
                except Exception:
                    geo_host = torch.zeros(2, dtype=torch.int64)
                state.geometry_host_buffers[num_tokens] = geo_host
            geo_host[0] = num_tokens
            geo_host[1] = block_table_width
            state.active_geometry.copy_(geo_host, non_blocking=True)
            for member_name in state.member_names:
                op(
                    self.fs_group_plan_tokens_npu[:num_tokens],
                    self.fs_group_dst_slots_npu[:num_tokens],
                    self.fs_group_plan_counts_npu[:num_tokens],
                    block_table,
                    state.host_ptrs[member_name],
                    state.dev_ptrs[member_name],
                    self._fs_group_params,
                    state.active_geometry,
                )
        state.last_launch_token = get_forward_context() if is_forward_context_available() else None

    def _onload_topk_kv_cpu(self, args):
        # code that is incompatible with graph mode, compute here outside graph
        (
            num_reqs,
            miss_count,
            miss_tokens,
            miss_slots,
            lru_req_ids_ptr,
            lru_last_req_ids_ptr,
            lru_topk_indices_ptr,
            lru_stable_prefix_lens_ptr,
            lru_slot_to_token_ptr,
            lru_slots_ptr,
            lru_current_slots_ptr,
            lru_miss_count_ptr,
            lru_miss_tokens_ptr,
            lru_miss_slots_ptr,
            block_table,
            block_size,
            token_size_bytes_k,
            token_size_bytes_v,
            gvas_k_bases,
            gvas_v_bases,
            addr_k_bases,
            addr_v_bases,
            lru_token_mark_workspace_ptr,
            lru_token_pos_workspace_ptr,
            lru_slot_workspace_ptr,
            lru_miss_position_workspace_ptr,
            lru_epochs_ptr,
            gvas_buffer,
            addr_buffer,
            size_buffer,
            num_tokens_buffer,
            layer_id,
        ) = args
        self.sparse_kv_offload_cpp.lru_resident_compact(
            lru_req_ids_ptr,
            lru_last_req_ids_ptr,
            lru_topk_indices_ptr,
            lru_stable_prefix_lens_ptr,
            lru_slot_to_token_ptr,
            lru_slots_ptr,
            lru_current_slots_ptr,
            lru_miss_count_ptr,
            lru_miss_tokens_ptr,
            lru_miss_slots_ptr,
            lru_token_mark_workspace_ptr,
            lru_token_pos_workspace_ptr,
            lru_slot_workspace_ptr,
            lru_miss_position_workspace_ptr,
            lru_epochs_ptr,
            num_reqs,
            self.topk,
            self.topk_buffer_size,
            self.max_model_len,
            self.lru_workspace_threads,
            self.lru_workspace_threads,
        )
        self.sparse_kv_offload_cpp.compute_lru_resident_addrs(
            miss_count,
            miss_tokens,
            miss_slots,
            block_table,
            block_size,
            token_size_bytes_k,
            token_size_bytes_v,
            gvas_k_bases,
            gvas_v_bases,
            addr_k_bases,
            addr_v_bases,
            self.topk_buffer_size,
            self.lru_workspace_threads,
            gvas_buffer,
            addr_buffer,
            size_buffer,
            num_tokens_buffer,
        )


_SPARSE_KV_OFFLOAD_MANAGER: SparseKVOffloadManager | None = None


def init_sparse_kv_offload_manager(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    sparse_kv_offload_config: SparseKVOffloadConfig,
):
    global _SPARSE_KV_OFFLOAD_MANAGER
    if _SPARSE_KV_OFFLOAD_MANAGER is None:
        _SPARSE_KV_OFFLOAD_MANAGER = SparseKVOffloadManager(
            vllm_config,
            kv_cache_config,
            sparse_kv_offload_config,
        )
    return _SPARSE_KV_OFFLOAD_MANAGER


def get_sparse_kv_offload_manager():
    assert _SPARSE_KV_OFFLOAD_MANAGER is not None, "KV offload manager is not initialized."
    return _SPARSE_KV_OFFLOAD_MANAGER
