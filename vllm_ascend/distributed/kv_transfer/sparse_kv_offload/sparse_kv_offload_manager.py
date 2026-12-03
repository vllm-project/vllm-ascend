import contextlib
import typing
from dataclasses import dataclass, field

import numpy as np
import torch
import torch_npu

with contextlib.suppress(Exception):
    # we should remove this after memfabric.offload is merged to master and available in ci machine.
    # Importing the package provisions an AICPU kernel on the fly, which raises its own
    # ProvisioningError rather than ImportError when the CANN build toolchain is incomplete.
    # Sparse KV offload is opt-in, so nothing here may abort worker startup.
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

from vllm_ascend.ascend_config import SparseKVOffloadConfig
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.copy_sfa_topk_slots import copy_sfa_pool_capacity
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.request_identity import RequestIdentityRegistry
from vllm_ascend.utils import AscendDeviceType, enable_custom_op, get_ascend_device_type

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
# Per-request miss-plan capacity for lim_miss_src/lim_miss_dst. MUST equal
# LIMConfig::MISS_CAPACITY in
# csrc/attention/fused_lightning_indexer_manage/op_kernel/..._constants.h;
# a mismatch causes silent buffer overrun in the LIM operator.
LIM_MISS_PLAN_MAX_WIDTH = 32768
# UB staging capacity of one KV row inside npu_lim_copy_descriptors. MUST match
# LCD_KV_DIM_MAX / LCD_ROPE_DIM_MAX in
# csrc/attention/lim_copy_descriptors/op_kernel/lim_copy_descriptors.cpp. The
# per-model dims travel to the kernel through params and are validated against
# these bounds here, so an unsupported model fails loudly instead of writing
# past the UB staging buffer.
LIM_KV_DIM_MAX = 512
LIM_ROPE_DIM_MAX = 64


@dataclass
class _LIMGroupRuntime:
    """Side-stream onboarding state for one LIM selection group.

    ``plan_event`` orders the side stream after the owner's LIM operator on
    the main stream; ``done_events`` order each member's resident SFA after
    the group copy. All objects are created once (outside graph capture) and
    reused every step. ``request_slots`` bounds the per-step request count;
    onboarding always goes through the npu_lim_copy_descriptors operator.
    ``last_launch_token`` holds the ForwardContext object of the forward
    pass that last launched this group's onboarding. Members compare it
    against their own pass before taking the all-zero-miss-plan
    (direct-addressed) path, so a pass whose owner skipped the LIM (e.g. a
    draft reuse step) falls back to inline miss resolution. The forward
    context — not the attention metadata — is the step token here: owners
    and members live in different KV cache groups under
    offload_shared_indexer_only, so their builders hand out distinct
    metadata objects for the same step.

    ``ksc_geometry`` is this group's private ``[active_rows,
    block_table_width]`` tensor, filled on the main stream right before the
    side-stream launch. It must be per group: the side-stream kernel reads
    it asynchronously, so a shared manager-level tensor could let a later
    group's launch-time fill overwrite the values while an earlier group's
    in-flight kernel is still reading them. The per-member done events
    already join the side stream before the next owner runs; the private
    tensor keeps that guarantee local to the group instead of relying on
    cross-group layer ordering.
    """

    member_names: list[str]
    plan_event: object
    done_events: dict[str, object]
    request_slots: int
    ksc_geometry: torch.Tensor
    last_launch_token: object = None


# Head-dim caps for the npu_lim_copy_descriptors_linear side-stream pre-copy
# kernel (fused_overlap pipeline). They mirror LCD_KV_DIM_MAX /
# LCD_ROPE_DIM_MAX in
# csrc/attention/lim_copy_descriptors_linear/op_kernel/lim_copy_descriptors_linear.cpp;
# the manager validates the deployment against them so a kernel/Python
# mismatch fails loudly at configure time instead of corrupting GM at decode
# time.
FS_GROUP_KV_DIM_MAX = 512
FS_GROUP_ROPE_DIM_MAX = 64

# Sentinel for the lazily-resolved npu_lim_copy_descriptors_linear operator
# handle.
_FS_COPY_OP_UNRESOLVED = object()


@dataclass
class _FSGroupRuntime:
    """Side-stream onboarding state for one shared-indexer selection group
    on the fused_overlap pipeline.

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
    # per-member done events: member waits only for its own pre-copy kernel
    member_done_events: dict[str, object] | None = None
    # Per-num_tokens pinned host sources for active_geometry: host-scalar ->
    # NPU copies are synchronous aclrtMemcpy (uncapturable), so the geometry
    # travels as an async pinned->device copy instead. One pinned buffer per
    # capture size keeps each recorded graph reading its own constant source.
    geometry_host_buffers: dict = field(default_factory=dict)
    last_launch_token: object = None



FSA_EXTERNAL_PLAN_READY_MARKER = 0x5A45
FSA_PAIRED_SELECTION_COPY_MARKER = 0x5A56
D2H_INVALID_GENERATION = -1
D2H_INVALID_EPOCH = -1
D2H_FAILED_EPOCH = -2
D2H_PLAN_ACTIVE_ROW = 0
D2H_PLAN_GENERATION_ROW = 1
D2H_PLAN_SOURCE_SLOT_ROW = 2
D2H_PLAN_DESTINATION_SLOT_ROW = 3
D2H_PLAN_TARGET_PREFIX_ROW = 4
D2H_PLAN_FIELD_COUNT = 5
D2H_SOURCE_EVENT_COUNT = 2
D2H_COPY_CHUNK_SIZE = 64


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


_SPARSE_KV_OFFLOAD_OPS = None
_SPARSE_KV_OFFLOAD_OP_NAMES = (
    "sparse_kv_warmup_lru_resident_threads",
    "sparse_kv_lru_resident_compact_with_plan_stable_rows",
    "sparse_kv_enqueue_lru_resident_compact_with_plan_stable_rows",
    "sparse_kv_restore_bfloat16_tensor",
    "sparse_kv_restore_int16_tensor",
)


def _sparse_kv_ops():
    global _SPARSE_KV_OFFLOAD_OPS
    if _SPARSE_KV_OFFLOAD_OPS is not None:
        return _SPARSE_KV_OFFLOAD_OPS
    if not enable_custom_op():
        raise RuntimeError("Sparse KV offload requires custom ops to be enabled.")

    missing_ops = [name for name in _SPARSE_KV_OFFLOAD_OP_NAMES if not hasattr(torch.ops._C_ascend, name)]
    if missing_ops:
        raise RuntimeError(
            "Sparse KV offload requires _C_ascend sparse KV ops, "
            f"missing={missing_ops}. Rebuild vllm_ascend_C with Atlas A3 support."
        )
    _SPARSE_KV_OFFLOAD_OPS = torch.ops._C_ascend
    return _SPARSE_KV_OFFLOAD_OPS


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
    if sparse_kv_offload_config.use_fused_copy_sfa:
        # The backend imports this manager; defer its layout constant import.
        from vllm_ascend.attention.sfa_kv_offload import COPY_SFA_TAIL_BLOCKS

        # LIM merges all query selections into one request-owned hot row.
        # Graph padding uses a second, private arena of the same capacity.
        # Query-row metadata still needs max_num_seqs * decode_width, but
        # multiplying the large hot K/V allocation by that width wastes HBM.
        request_rows = 2 * copy_sfa_pool_capacity(vllm_config.scheduler_config.max_num_seqs)
        max_num_topk_rows = request_rows
        topk_buffer_size += COPY_SFA_TAIL_BLOCKS * vllm_config.cache_config.block_size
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
    if sparse_kv_offload_config.use_fused_copy_sfa:
        # Dummy copy-SFA reads its private hot rows during capture/replay.
        topk_buffer_raw.zero_()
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
    Keep paired K/V allocations aligned within the shared host pool.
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


def resolve_sparse_kv_offload_store_url(
    sparse_kv_offload_config: SparseKVOffloadConfig,
    data_parallel_index: int,
) -> str:
    """Build the MemFabric store endpoint of one sparse KV offload group.

    Every TP rank of a group binds the same endpoint, while each data parallel
    group uses its own port. The base port is configurable so that independent
    services sharing a network namespace can be assigned distinct endpoints.
    """
    store_port = sparse_kv_offload_config.store_port_base + data_parallel_index
    if not 1 <= store_port <= 65535:
        raise ValueError(
            "sparse_kv_offload_config.store_port_base plus the data parallel index "
            f"must be a valid TCP port, got {store_port}."
        )
    return f"tcp://127.0.0.1:{store_port}"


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


def reset_sparse_kv_offload_request_owners(vllm_config: VllmConfig) -> None:
    """Drain old plans and invalidate resident identities before ID reuse.

    Called only when the positive int64 owner counter wraps. Keep all storage
    addresses intact, since captured graphs hold pointers to these buffers.
    The CPU full-KV pool remains valid; the next decode reloads resident KV.
    """
    manager = get_sparse_kv_offload_manager()
    # Graph callbacks and planner copies can run on streams other than the
    # runner's current stream. Finish them before touching pinned CPU state.
    torch_npu.npu.synchronize()
    for owners in getattr(manager, "lru_last_req_ids_cpu_list", ()):
        owners.fill_(-1)
    for layer in vllm_config.compilation_config.static_forward_context.values():
        impl = getattr(layer, "impl", None)
        owners = getattr(impl, "fused_overlap_last_req_ids", None)
        if owners is not None:
            owners.fill_(-1)
    manager.fused_overlap_plan_owner_layer_id = None
    manager.fused_overlap_plan_topk = None
    manager.fused_overlap_plan_num_tokens = 0
    manager.fused_overlap_plan_membership_map = None
    # Make device invalidations visible before any captured graph is replayed
    # on another stream. This synchronization is outside the normal hot path.
    torch_npu.npu.synchronize()


def update_sparse_kv_offload_metadata(
    num_tokens: int,
    num_reqs: int,
    num_tokens_padded: int,
    num_reqs_padded: int,
    req_ids: list[str],
    query_start_loc: CpuGpuBuffer | torch.Tensor | np.ndarray,
    offload_req_ids_tensor: CpuGpuBuffer,
    offload_token_to_req: CpuGpuBuffer,
    *,
    request_identity: RequestIdentityRegistry,
    is_dummy: bool = False,
) -> None:
    """Populate per-request identity tensors for the Sparse KV offload LRU.

    Owners identify request incarnations, not hashes or batch rows. Target and
    draft calls must share the registry for the lifetime of their resident KV.
    Padding is zero; dummy owners cannot alias real owners or the empty sentinel.
    """
    req_id_values: np.ndarray
    if is_dummy:
        req_id_values = np.arange(-2, -2 - num_reqs, -1, dtype=np.int64)
    else:
        if len(req_ids) < num_reqs:
            raise ValueError("Sparse KV offload requires an ID for every active request")
        active_req_ids = req_ids[:num_reqs]
        if any(not isinstance(req_id, str) for req_id in active_req_ids):
            raise TypeError("Sparse KV offload request IDs must be strings")
        req_id_values = np.asarray(
            [request_identity.get_or_create(req_id) for req_id in active_req_ids], dtype=np.int64
        )

    if isinstance(query_start_loc, CpuGpuBuffer):
        query_start_loc_cpu = query_start_loc.cpu[: num_reqs + 1].numpy()
    elif isinstance(query_start_loc, torch.Tensor):
        if query_start_loc.device.type != "cpu":
            raise ValueError("Sparse KV offload query boundaries must have a CPU mirror")
        query_start_loc_cpu = query_start_loc[: num_reqs + 1].numpy()
    else:
        query_start_loc_cpu = query_start_loc[: num_reqs + 1]
    query_lens = np.diff(query_start_loc_cpu).astype(np.int32, copy=False)
    token_to_req = np.repeat(np.arange(num_reqs, dtype=np.int32), query_lens)
    if token_to_req.shape[0] < num_tokens:
        raise RuntimeError(
            "KV offload token_to_req metadata is shorter than the scheduled token batch: "
            f"metadata={token_to_req.shape[0]}, tokens={num_tokens}"
        )
    offload_req_ids_tensor.np[:num_reqs_padded].fill(0)
    offload_req_ids_tensor.np[:num_reqs] = req_id_values
    offload_req_ids_tensor.copy_to_gpu(num_reqs_padded)
    offload_token_to_req.np[:num_tokens] = token_to_req[:num_tokens]
    if num_tokens_padded > num_tokens:
        offload_token_to_req.np[num_tokens:num_tokens_padded].fill(0)
    offload_token_to_req.copy_to_gpu(num_tokens_padded)


# LimCopyDescriptors operator used by the side-stream group onboarding
# (miss_onboard_mode=side_stream). Resolved lazily from the registered
# ``torch.ops._C_ascend`` namespace so worker processes only touch the
# dispatcher when the side-stream path actually runs.
_LIM_DESC_OP_UNRESOLVED = object()
_LIM_DESC_OP = _LIM_DESC_OP_UNRESOLVED


def _get_lim_desc_op():
    """Resolve ``torch.ops._C_ascend.npu_lim_copy_descriptors`` once.

    The operator ships with vllm_ascend_C builds that carry
    csrc/attention/lim_copy_descriptors. Older builds do not register it;
    miss_onboard_mode=side_stream then degrades to inline miss resolution
    inside the fused attention operator (see configure_lim_groups).
    """
    global _LIM_DESC_OP
    if _LIM_DESC_OP is _LIM_DESC_OP_UNRESOLVED:
        op = getattr(torch.ops._C_ascend, "npu_lim_copy_descriptors", None)
        if op is None:
            logger.warning_once(
                "npu_lim_copy_descriptors is not registered in this vllm_ascend_C build; "
                "miss_onboard_mode=side_stream falls back to inline miss resolution."
            )
        _LIM_DESC_OP = op
    return _LIM_DESC_OP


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
        self.use_fused_copy_sfa = sparse_kv_offload_config.use_fused_copy_sfa
        # LIM selection groups (offload_shared_indexer_only): empty until
        # configure_lim_groups runs, so calls from the legacy full-offload
        # path are harmless no-ops.
        self._lim_group_states: dict[str, _LIMGroupRuntime] = {}
        self._lim_side_stream: torch_npu.npu.Stream | None = None
        self._lim_group_ksc_params = None
        self._lim_group_ksc_ready = False
        # Shared-indexer group runtime for the fused_overlap pipeline
        # (offload_shared_indexer_only + miss_onboard_mode=side_stream).
        # Populated by configure_fs_groups after register_kv_caches; empty
        # otherwise, so calls from the other paths are harmless no-ops.
        self._fs_group_states: dict[str, _FSGroupRuntime] = {}
        self._fs_group_by_member: dict[str, str] = {}
        self._fs_group_params: torch.Tensor | None = None
        self._fs_copy_op_resolved: object = _FS_COPY_OP_UNRESOLVED
        # Main-KV row dims, published by register_kv_caches and forwarded to
        # the onboarding operator through params.
        self.head_dim_k = 0
        self.head_dim_v = 0

        self.max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        self.max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.max_model_len = vllm_config.model_config.max_model_len
        decode_width = 1
        if vllm_config.speculative_config is not None:
            decode_width += vllm_config.speculative_config.num_speculative_tokens
        # CPU-side num_computed_tokens is an optimistic upper bound (draft
        # tokens count before MTP rejection). Full-block eligibility waits
        # one decode width beyond the block edge so the optimistic head
        # never decides the copy; the settled tail is always steady tokens.
        self.d2h_ready_margin = decode_width - 1
        # Device-resident DSpark draft layers (paged KV, direct transfer).
        # Populated by the runner after init; every consumer asks the role
        # API below instead of re-deriving registry membership.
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
        # ForwardContext of the pass that last ran an external plan on
        # fused_plan_stream (owner-time group plan); deduplicates re-runs
        # within one pass.
        self.fused_overlap_plan_step_token: object = None
        # Metadata staging token: req_ids / stable_prefix / visible_seq are
        # identical for every plan in one forward pass, so they are staged
        # to the pinned planner inputs once per pass.
        self._plan_shared_meta_token: object = None
        _sparse_kv_ops()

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
        config.store_url = resolve_sparse_kv_offload_store_url(
            self.sparse_kv_offload_config,
            parallel_config.data_parallel_index,
        )
        assert offload.initialize(config) == 0, "Sparse KV offload offload.initialize failed."
        self._d2h_init_state()
        self.tp_group.barrier()

    def _warmup_external_lru_planner_threads(self) -> int:
        if not (self.use_fused_overlap and self.tp_rank == 0):
            return 0
        warmed_threads = _sparse_kv_ops().sparse_kv_warmup_lru_resident_threads(self.lru_workspace_threads)
        logger.info(
            "Warmed external LRU planner OpenMP team with %s threads",
            warmed_threads,
        )
        return warmed_threads

    def _infer_group_block_sizes(
        self,
        kv_cache_config: KVCacheConfig,
    ) -> int:
        block_sizes = {group.kv_cache_spec.block_size for group in kv_cache_config.kv_cache_groups}
        if len(block_sizes) != 1:
            raise ValueError("Sparse KV offload requires one shared block size across target and draft groups.")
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
        host_layer_names = set()
        for group in self.kv_cache_config.kv_cache_groups:
            for layer_name in group.layer_names:
                spec = group.kv_cache_spec
                if isinstance(spec, UniformTypeKVCacheSpecs):
                    spec = spec.kv_cache_specs[layer_name]
                if getattr(spec, "store_on_host", False):
                    host_layer_names.add(layer_name)
        # offload_shared_indexer_only keeps full (indexer-owner) layers on
        # standard NPU paged caches (store_on_host=False specs); they carry
        # no hot rows / CPU pool here. The model runner passes their names.
        resident_names = set(full_resident_layer_names or ())
        self.full_resident_layer_names: list[str] = [
            layer_name
            for layer_name in kv_caches
            if "indexer" not in layer_name and layer_name in resident_names and layer_name not in host_layer_names
        ]
        self.offload_layer_names = [
            layer_name
            for layer_name in kv_caches
            if layer_name in host_layer_names and layer_name not in resident_names
        ]
        if not self.offload_layer_names:
            raise ValueError("Sparse KV offload did not find SFA KV cache layers.")

        self.num_layers = len(self.offload_layer_names)
        self.layer_name_to_offload_id = {
            layer_name: layer_id for layer_id, layer_name in enumerate(self.offload_layer_names)
        }

        logger.info_once(
            "Sparse KV offload registered %s offloaded layers and %s device-resident full layers (%s target layers).",
            self.num_layers,
            len(self.full_resident_layer_names),
            self.num_target_layers,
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
        view = _sparse_kv_ops().sparse_kv_restore_bfloat16_tensor(ptr, shape)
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
        view = _sparse_kv_ops().sparse_kv_restore_int16_tensor(ptr, shape)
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

    def get_topk_cache_components(self) -> set[tuple[str, int]]:
        """Identify scratch views that must not be zeroed by logical KV block ID."""
        return {
            (layer_name, component_id)
            for layer_name in self.offload_layer_names
            for component_id in (OFFLOAD_TOPK_BUFFER_K_INDEX, OFFLOAD_TOPK_BUFFER_V_INDEX)
        }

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

        # Device-resident full layers: the PD pull writes their paged caches
        # directly (same per-block layout the CPU pool mirrors), so publish
        # the rank-local HBM bases and per-block byte lengths for the
        # connector's read state.
        self.full_resident_k_bases: list[int] = []
        self.full_resident_v_bases: list[int] = []
        self.full_resident_block_lens: list[tuple[int, int]] = []
        for layer_name in self.full_resident_layer_names:
            k_cache, v_cache = self._as_cache_tuple(kv_caches[layer_name])[:2]
            if k_cache is None or v_cache is None:
                raise ValueError(f"Sparse KV offload full-resident layer {layer_name} has no NPU paged K/V caches")
            self.full_resident_k_bases.append(int(k_cache.data_ptr()))
            self.full_resident_v_bases.append(int(v_cache.data_ptr()))
            self.full_resident_block_lens.append(
                (
                    int(k_cache.element_size() * np.prod(k_cache.shape[1:])),
                    int(v_cache.element_size() * np.prod(v_cache.shape[1:])),
                )
            )
        if self.full_resident_layer_names:
            logger.info_once(
                "Sparse KV offload keeps %d full layers device-resident for the PD pull.",
                len(self.full_resident_layer_names),
            )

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
        if getattr(self, "_d2h_state_ready", False):
            source_token_capacities = {
                tensor.numel() * tensor.element_size() // token_bytes
                for tensors, token_bytes in (
                    (self.topk_buffers_k, self.token_size_bytes_k),
                    (self.topk_buffers_v, self.token_size_bytes_v),
                )
                for tensor in tensors
            }
            if len(source_token_capacities) != 1:
                raise RuntimeError(
                    f"delayed D2H resident K/V buffers have inconsistent "
                    f"token capacities: {sorted(source_token_capacities)}"
                )
            self.d2h_source_token_capacity = next(iter(source_token_capacities))
            if self.tp_rank == 0:
                host_block_capacities = {int(tensor.shape[0]) for tensor in (*self.k_caches_cpu, *self.v_caches_cpu)}
                if host_block_capacities != {self.d2h_host_num_blocks}:
                    raise RuntimeError(
                        "delayed D2H host K/V block capacity does not match kv_cache_config: "
                        f"actual={sorted(host_block_capacities)}, "
                        f"configured={self.d2h_host_num_blocks}"
                    )
        self.head_dim_k = int(head_dim_k)
        self.head_dim_v = int(head_dim_v)
        if self.topk_buffer_size % self.block_size != 0:
            raise ValueError(
                "Sparse KV offload topk_buffer_size must be divisible by "
                f"block_size, got {self.topk_buffer_size} and {self.block_size}"
            )

        # D2H descriptors commit newly produced KV into the shared host pool.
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
            # slots for the side-stream pre-copy kernel launches
            # (offload_shared_indexer_only + miss_onboard_mode=side_stream).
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
            # Head dims consumed by the side-stream pre-copy kernel (bf16
            # elements per K-latent / rope row); validated against the
            # kernel's compile-time caps in configure_fs_groups.
            self.fs_head_dim_k = self.head_dim_k
            self.fs_head_dim_v = self.head_dim_v
        self.d2h_size_npu = torch.empty(1, dtype=torch.int32, device=device)
        self.d2h_token_indices_npu = torch.arange(self.max_num_tokens, dtype=torch.int64, device=device)

        # Base addresses of the device resident rows, shared by sparse_copy
        # descriptor assembly and the delayed D2H pipeline.
        self.addr_k_bases: list[int] = [t.data_ptr() for t in self.topk_buffers_k]
        self.addr_v_bases: list[int] = [t.data_ptr() for t in self.topk_buffers_v]
        # Broadcast the shared host KV pool bases and shapes.
        self.gvas_k_bases: list[int] = []
        self.gvas_v_bases: list[int] = []
        # RD2H consumers need byte strides for each TP-shared host KV block.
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

        if self.tp_rank != 0:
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
        if getattr(self, "_d2h_state_ready", False):
            self._allocate_d2h_descriptor_state(device)
            self._allocate_d2h_execution_state()
        if self.use_fused_copy_sfa:
            self._bind_copy_sfa_bases()

        if self.use_fused_overlap:
            self._init_fused_overlap_planner()

    def _init_fused_overlap_planner(self) -> None:
        """Allocate the CPU LRU workspace used by the overlap operator."""
        self.lru_workspace_threads = 8
        self._warmup_external_lru_planner_threads()
        self.lru_topk_indices_cpu = torch.empty(
            [self.max_num_topk_rows, self.topk],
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

    def _bind_copy_sfa_bases(self) -> None:
        """Pin host/device row bases used by eager prefix-rollback tail restore."""
        if not self.k_caches_cpu or not self.topk_buffers_k:
            raise RuntimeError("fused_copy_sfa tail restore requires host and device KV bases")
        device = self.topk_buffers_k[0].device
        descriptor_rows = 4 * (self.max_num_reqs + 2)
        self.copy_sfa_copy_src = torch.empty(descriptor_rows, dtype=torch.int64, device=device)
        self.copy_sfa_copy_dst = torch.empty_like(self.copy_sfa_copy_src)
        self.copy_sfa_host_bases = []
        self.copy_sfa_device_bases = []
        for layer_id in range(len(self.topk_buffers_k)):
            self.copy_sfa_host_bases.append(
                torch.tensor(
                    [self.k_caches_cpu[layer_id].data_ptr(), self.v_caches_cpu[layer_id].data_ptr()],
                    dtype=torch.int64,
                    device=device,
                ).view(2, 1)
            )
            self.copy_sfa_device_bases.append(
                torch.tensor(
                    [self.topk_buffers_k[layer_id].data_ptr(), self.topk_buffers_v[layer_id].data_ptr()],
                    dtype=torch.int64,
                    device=device,
                ).view(2, 1)
            )

    def dense_fill_copy_sfa_rows(
        self,
        dense_fills: dict[int, tuple[int, int]],
        *,
        block_size: int,
        block_table: np.ndarray | torch.Tensor,
    ) -> None:
        """Restore whole short rows from the host pool after prefix rollback.

        A rollback across the hot boundary leaves a sparse-layout row under a
        dense (-3) reader. Restore it using the input batch's block table
        (a CPU mirror in V1 or a device tensor in V2) and block size, outside
        graph capture at metadata-build time. Host and device bases are bound
        during cache registration.
        """
        topk_k = self.topk_buffers_k[0]
        stride_tokens = topk_k.shape[1]
        token_bytes = torch.tensor(
            [
                [topk_k.element_size() * topk_k.shape[-1]],
                [self.topk_buffers_v[0].element_size() * self.topk_buffers_v[0].shape[-1]],
            ],
            dtype=torch.int64,
            device=topk_k.device,
        )
        block_bytes = token_bytes * block_size
        for slot, (row, computed) in dense_fills.items():
            nblocks = (computed + block_size - 1) // block_size
            if isinstance(block_table, torch.Tensor):
                if block_table.device != topk_k.device:
                    raise ValueError("Tensor block table must be on the same device as the top-k buffers")
                # block_bytes is a dimensioned int64 tensor, not a Python scalar.
                # The product is int64 before adding the host base, including offsets above 2 GiB.
                src_offsets = block_table[row, :nblocks].view(1, -1) * block_bytes
            else:
                src_tokens = torch.tensor(
                    [int(block_table[row, b]) * block_size for b in range(nblocks)], dtype=torch.int64
                ).to(topk_k.device)
                src_offsets = src_tokens.view(1, -1) * token_bytes
            lengths = torch.clamp(
                torch.arange(nblocks, dtype=torch.int64, device=topk_k.device) * (-block_size) + computed,
                min=0,
                max=block_size,
            )
            dst_block_tokens = torch.arange(nblocks, dtype=torch.int64, device=topk_k.device) * block_size
            dst_offsets = (slot * stride_tokens + dst_block_tokens.view(1, -1).expand(2, -1)) * token_bytes
            # Byte offsets need int64, but sparse_copy reads int32 lengths.
            # Passing int64 silently turns every second length into zero.
            lengths_bytes = (lengths.view(1, -1).expand(2, -1) * token_bytes).to(torch.int32)
            count = torch.full((1,), 2 * nblocks, dtype=torch.int32, device=topk_k.device)
            for host_bases, device_bases in zip(self.copy_sfa_host_bases, self.copy_sfa_device_bases):
                sources = (src_offsets + host_bases).reshape(-1)
                destinations = (dst_offsets + device_bases).reshape(-1)
                self.copy_sfa_kv(sources, destinations, lengths_bytes.reshape(-1), count)

    def restore_copy_sfa_tails(self, metadata) -> None:
        """Copy the current tail descriptors for every layer. Used on prefix rollback."""
        src_off = getattr(metadata, "copy_sfa_copy_src_offsets", None)
        dst_off = getattr(metadata, "copy_sfa_copy_dst_offsets", None)
        lengths = getattr(metadata, "copy_sfa_copy_lengths", None)
        count = getattr(metadata, "copy_sfa_copy_count", None)
        if src_off is None or dst_off is None or lengths is None or count is None:
            return
        if not getattr(self, "copy_sfa_host_bases", None):
            raise RuntimeError("fused_copy_sfa KV base addresses must be bound before tail restore")
        n = src_off.numel()
        for host_bases, device_bases in zip(self.copy_sfa_host_bases, self.copy_sfa_device_bases):
            torch.add(src_off.view(2, -1), host_bases, out=self.copy_sfa_copy_src[:n].view(2, -1))
            torch.add(dst_off.view(2, -1), device_bases, out=self.copy_sfa_copy_dst[:n].view(2, -1))
            self.copy_sfa_kv(self.copy_sfa_copy_src[:n], self.copy_sfa_copy_dst[:n], lengths, count)

    def copy_sfa_kv(self, sources, destinations, lengths, count) -> None:
        """Enqueue bounded descriptor copies on the current compute stream."""
        result = offload.sparse_copy(sources, destinations, lengths, count, sources.device)
        if result not in (None, 0):
            raise RuntimeError(f"memfabric fused_copy_sfa tail H2D failed with result={result}")

    def configure_lim_groups(self, owner_to_members: dict[str, list[str]]) -> None:
        """Register the LIM selection groups and pre-create the side stream.

        Must run before any graph capture: the stream, the per-owner /
        per-member events and the per-group scratch buffers are fixed objects
        reused by every step so the fork-join topology (main LIM -> side
        copies -> member SFA) is deterministic and capture-safe.
        """
        self._lim_group_states = {}
        self._lim_side_stream = None
        self._lim_group_ksc_params = None
        self._lim_group_ksc_ready = _get_lim_desc_op() is not None
        if not owner_to_members:
            return
        device = self.topk_buffers_k[0].device
        requests = self.topk_buffers_k[0].shape[0]
        if not self._lim_group_ksc_ready:
            # Documented fallback: without the npu_lim_copy_descriptors
            # binding, miss_onboard_mode=side_stream degrades to inline
            # (members resolve the owner's miss plan inside the fused
            # attention operator; no pre-copy is issued).
            logger.warning(
                "npu_lim_copy_descriptors is unavailable; miss_onboard_mode=side_stream "
                "falls back to inline miss resolution for %d LIM groups.",
                sum(1 for names in owner_to_members.values() if names),
            )
            return
        # Deployment constants, created here (before any graph capture) rather
        # than lazily during the first decode step. The per-step geometry
        # (active request count + live block-table width) travels in each
        # group's own ksc_geometry tensor, so this tensor never needs to
        # change after capture.
        if self.head_dim_k <= 0 or self.head_dim_v <= 0:
            self._lim_group_ksc_ready = False
            raise RuntimeError(
                "Sparse KV offload LIM groups require the main KV head dims to be "
                "registered before configure_lim_groups"
            )
        if self.head_dim_k > LIM_KV_DIM_MAX or self.head_dim_v > LIM_ROPE_DIM_MAX:
            self._lim_group_ksc_ready = False
            raise RuntimeError(
                "Sparse KV offload side-stream onboarding supports kv_lora_rank <= "
                f"{LIM_KV_DIM_MAX} and qk_rope_head_dim <= {LIM_ROPE_DIM_MAX}; got "
                f"kv_lora_rank={self.head_dim_k}, qk_rope_head_dim={self.head_dim_v}. "
                "Update LCD_KV_DIM_MAX / LCD_ROPE_DIM_MAX in the C++ kernel together "
                "with LIM_KV_DIM_MAX / LIM_ROPE_DIM_MAX here."
            )
        self._lim_side_stream = torch_npu.npu.Stream(device)
        # The kernel derives the hot-row stride as hot_tokens + tail_blocks *
        # block_size; both must come from the same source as the allocator so
        # the destination address can never drift from the real row width.
        from vllm_ascend.attention.sfa_kv_offload import COPY_SFA_TAIL_BLOCKS

        # Fail loudly if the kernel's row stride would ever disagree with the
        # allocated row width (a drift here writes KV to the wrong slot).
        kernel_row_tokens = self.topk_buffer_size + COPY_SFA_TAIL_BLOCKS * self.block_size
        for buf in (*self.topk_buffers_k, *getattr(self, "topk_buffers_v", ())):
            # Real buffers are [rows, tokens_per_row, kv_heads, dim]; skip
            # anything that does not carry a row-width dimension.
            if buf.ndim < 2:
                continue
            if buf.shape[1] != kernel_row_tokens:
                raise RuntimeError(
                    "Copy-SFA hot-row stride mismatch: kernel would address "
                    f"{kernel_row_tokens} tokens per row (topk_buffer_size={self.topk_buffer_size} + "
                    f"{COPY_SFA_TAIL_BLOCKS} tail blocks x block_size={self.block_size}) but the "
                    f"allocated buffer has {buf.shape[1]}."
                )
        self._lim_group_ksc_params = torch.tensor(
            [
                self.block_size,
                self.topk_buffer_size,
                LIM_MISS_PLAN_MAX_WIDTH,
                self.head_dim_k,
                self.head_dim_v,
                COPY_SFA_TAIL_BLOCKS,
            ],
            dtype=torch.int64,
            device=device,
        )
        for owner_name, member_names in owner_to_members.items():
            if not member_names:
                continue
            self._lim_group_states[owner_name] = _LIMGroupRuntime(
                member_names=list(member_names),
                plan_event=torch_npu.npu.Event(),
                done_events={name: torch_npu.npu.Event() for name in member_names},
                request_slots=requests,
                # [active_rows, block_table_width]; rewritten every step on the
                # main stream before the side-stream launch. Private to the
                # group: the side-stream kernel reads it asynchronously, so a
                # later group's fill must never overwrite a shared tensor
                # while this group's kernel is still in flight.
                ksc_geometry=torch.zeros(2, dtype=torch.int64, device=device),
            )
        logger.info(
            "Sparse KV offload LIM groups: %d owners, %d shared members on the side stream.",
            len(self._lim_group_states),
            sum(len(state.member_names) for state in self._lim_group_states.values()),
        )

    @property
    def lim_group_onboard_ready(self) -> bool:
        """True when side-stream group onboarding is actually active."""
        return self._lim_group_ksc_ready

    def _lim_group_state(self, owner_impl) -> _LIMGroupRuntime | None:
        owner_name = owner_impl.layer_name or owner_impl._current_layer_name
        if owner_name is None:
            raise RuntimeError("group onboarding requires a bound owner layer name")
        return self._lim_group_states.get(owner_name)

    def launch_lim_group_onboard(self, owner_impl, metadata) -> None:
        """Issue the shared members' miss onboarding on the side stream.

        Called right after the owner's LIM operator produced the miss plan on
        the main stream (miss_onboard_mode=side_stream). One KSC operator
        launch per member; when the extension is unavailable the members fall
        back to inline miss resolution inside the fused attention operator.
        """
        if not self._lim_group_ksc_ready:
            return  # inline fallback: the fused op resolves the miss plan itself
        state = self._lim_group_state(owner_impl)
        if state is None:
            return
        count = metadata.copy_sfa_pool_entries.numel()
        if count > state.request_slots:
            raise ValueError(f"onboard request count {count} exceeds descriptor capacity {state.request_slots}")
        # No zeroing of lim_misses beyond `count` is needed: the kernel's
        # active_geometry[0] bounds its request loop to the current batch,
        # and every Python consumer slices the counts to `count`.
        self._launch_lim_group_ksc(_get_lim_desc_op(), owner_impl, state, metadata, count)

    def _launch_lim_group_ksc(self, op, owner_impl, state, metadata, count: int) -> None:
        """KSC-style group onboarding: one operator launch per member.

        Each member's ``npu_lim_copy_descriptors`` launch resolves the owner's
        miss plan through the source block table and moves the missed rows
        from the host pool into that member's hot rows entirely in-kernel —
        no Python address computation and no engine call. Launches run back to
        back on the side stream with one done event per member, so a member
        waits exactly once and only for its own (shorter) copy.
        """
        if not (0 < count <= owner_impl.lim_miss_src.shape[0]):
            raise RuntimeError(
                f"group KSC onboarding geometry check failed (count={count}, rows={owner_impl.lim_miss_src.shape[0]})"
            )
        block_table_width = metadata.copy_sfa_source_block_table.shape[1]
        if block_table_width <= 0:
            raise RuntimeError(
                f"group KSC onboarding requires a non-empty source block table, got width={block_table_width}"
            )
        # [0] active_rows bounds the kernel loop to the current batch (so stale
        # miss counts from a larger previous step are never read); [1] is the
        # live block-table row stride, so the kernel never derives it from
        # max_model_len (which can differ from the table width). Both fills
        # target this group's private geometry tensor and are captured into
        # the graph per capture size and replayed with it.
        state.ksc_geometry[0].fill_(count)
        state.ksc_geometry[1].fill_(block_table_width)
        torch_npu.npu.current_stream().record_event(state.plan_event)
        assert self._lim_side_stream is not None  # created in configure_lim_groups
        with torch_npu.npu.stream(self._lim_side_stream):
            self._lim_side_stream.wait_event(state.plan_event)
            for member_name in state.member_names:
                layer_id = self._get_offload_layer_id(member_name)
                op(
                    owner_impl.lim_miss_src,
                    owner_impl.lim_miss_dst,
                    owner_impl.lim_misses,
                    metadata.copy_sfa_source_block_table[:count],
                    metadata.copy_sfa_pool_entries,
                    self.copy_sfa_host_bases[layer_id].view(2),
                    self.copy_sfa_device_bases[layer_id].view(2),
                    self._lim_group_ksc_params,
                    state.ksc_geometry,
                )
                state.done_events[member_name].record()
        # Remember which forward pass this launch belongs to: members of a
        # later pass verify the token before taking the all-zero-miss-plan
        # (misses_already_resident) attention path, so a pass whose owner
        # skipped the LIM (e.g. a draft reuse step) falls back to inline
        # miss resolution instead of reading un-onboarded hot rows. The
        # ForwardContext object is the step token (one instance per pass,
        # shared by every layer of the pass, including other KV cache
        # groups' metadata builders).
        state.last_launch_token = get_forward_context() if is_forward_context_available() else None

    def lim_group_launched_for(self, owner_impl) -> bool:
        """Whether the side-stream onboarding ran in the current forward pass."""
        state = self._lim_group_state(owner_impl)
        if state is None or state.last_launch_token is None:
            return False
        if not is_forward_context_available():
            return False
        return state.last_launch_token is get_forward_context()

    def wait_lim_group_onboard(self, owner_impl, member_impl) -> None:
        """Order the member's resident-SFA reads after its side-stream copy."""
        state = self._lim_group_state(owner_impl)
        if state is None:
            return
        member_name = member_impl.layer_name or member_impl._current_layer_name
        event = state.done_events.get(member_name)
        if event is not None:
            torch_npu.npu.current_stream().wait_event(event)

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

        valid = (slots >= 0) & (slots < num_k_slots)
        safe_slots = slots.clamp(min=0, max=num_k_slots - 1)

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

        dst_k = int(k_cache_cpu.data_ptr()) + safe_slots * self.token_size_bytes_k
        dst_v = int(v_cache_cpu.data_ptr()) + safe_slots * self.token_size_bytes_v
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
                if capturing:
                    torch_npu.npu.current_stream().wait_stream(self.fused_plan_stream)
                plan_storage.copy_(
                    owner_map[:num_tokens, plan_start:FSA_SELECTION_MEMBERSHIP_REQUIRER_COLUMNS],
                    non_blocking=capturing,
                )
            return True
        if self._fused_overlap_plan_already_run_this_pass(layer_id, num_tokens, capturing):
            # This layer's external plan already ran on fused_plan_stream in
            # the current forward pass - from the owner-time group plan under
            # offload_shared_indexer_only. The shared membership map columns
            # are current; a second planner run would see its own LRU updates
            # and emit an all-hit plan over slots that were never gathered.
            return True

        def run_planner(enqueue: bool) -> None:
            self._invoke_stable_row_planner(
                enqueue,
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
        # identical for every plan in a forward pass (only the topk differs
        # per plan), so stage them once per pass instead of once per plan.
        meta_staged = self._plan_shared_meta_token is get_forward_context() if is_forward_context_available() else False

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

        if capturing:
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
                self.lru_topk_indices_cpu[:num_tokens].copy_(topk_indices_npu)
                self.lru_req_ids_cpu[:num_tokens].copy_(req_ids_npu)
                self.lru_stable_prefix_lens_cpu[:num_tokens].copy_(stable_prefix_lens_npu)
                self.lru_visible_seq_lens_cpu[:num_tokens].copy_(visible_seq_lens_npu)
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
        # The side-stream pre-copy plan (counts | tokens | slots | phys rows) is
        # mirrored on TP0 only; broadcast it with the plan metadata so ranks
        # 1..N-1 do not launch the pre-copy kernel with an all-zero (no-op) plan
        # and leave their selection buffers uninitialised for HIT-encoded entries.
        if getattr(self, "fs_group_plan_staging_npu", None) is not None:
            self.tp_group.broadcast(self.fs_group_plan_staging_npu, src=0)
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
        self.fused_overlap_plan_step_token = get_forward_context() if is_forward_context_available() else None
        return True

    def _invoke_stable_row_planner(self, enqueue: bool, *args, mark_misses_resident: bool = False) -> None:
        """Call the stable-row external planner op with ABI-tolerant flags.

        Older installed ``vllm_ascend_C`` builds register the planner without
        the trailing ``mark_misses_resident`` argument; the flag is only
        appended when the registered schema accepts it. The side-stream
        group launch (the only ``mark_misses_resident=True`` caller) refuses
        to configure on such builds, so reaching here with the flag on an
        old build is a wiring bug and fails loudly.
        """
        sparse_kv_ops = _sparse_kv_ops()
        planner = (
            sparse_kv_ops.sparse_kv_enqueue_lru_resident_compact_with_plan_stable_rows
            if enqueue
            else sparse_kv_ops.sparse_kv_lru_resident_compact_with_plan_stable_rows
        )
        if not self._planner_accepts_mark_misses():
            if mark_misses_resident:
                raise RuntimeError(
                    "installed stable-row planner lacks mark_misses_resident; the "
                    "side-stream group onboarding must not run on this build"
                )
            planner(*args)
        else:
            planner(*args, mark_misses_resident)

    def _planner_accepts_mark_misses(self) -> bool:
        """Whether the installed planner op carries mark_misses_resident."""
        if getattr(self, "_planner_mark_misses_flag", None) is None:
            op = _sparse_kv_ops().sparse_kv_lru_resident_compact_with_plan_stable_rows
            try:
                # NOTE: the packet's ``_schema`` attribute is not the schema -
                # torch resolves unknown packet attributes as overload names
                # and raises AttributeError. Read the default overload's
                # schema instead.
                arg_names = [argument.name for argument in op.default._schema.arguments]
            except Exception:
                arg_names = []
            self._planner_mark_misses_flag = "mark_misses_resident" in arg_names
        return bool(self._planner_mark_misses_flag)

    def _fused_overlap_plan_already_run_this_pass(self, layer_id: int, num_tokens: int, capturing: bool) -> bool:
        """Whether this layer's plan already ran during the current forward pass.

        Only meaningful for the owner-time group plan, where the plan runs
        early at the resident owner's forward. The ForwardContext object
        identity is the step token: it is stable across one forward pass
        and distinct across passes, including inside ACL graph capture
        recording.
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

        ``mirror_miss_plan`` additionally mirrors the planner's pre-copy miss
        lists and logical->physical row map into the NPU staging buffers
        (TP0) and broadcasts them to every TP rank, so the side-stream
        pre-copy kernel can consume them without any host reads.
        ``plan_ready_event`` (when given) is recorded on fused_plan_stream
        after everything the side stream depends on, ordering the pre-copy
        after the plan.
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
                    # pre-copy lists / physical rows are pinned CPU tensors
                    # the callback fills before these H2D mirrors execute.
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
                if capturing and self.tp_size > 1 and not mirror_miss_plan and not skip_save_wait:
                    # Member-time plan: order after this step's current-KV
                    # D2H (the planner's CPU-pool view includes it). SKIPPED
                    # for the owner-time group plan (skip_save_wait): the
                    # owner is device-resident, nothing has been recorded on
                    # current_kv_save_stream yet in this captured step, and
                    # an event wait without a matching record is rejected by
                    # ACL graph capture. The members' own current-KV ordering
                    # is preserved by inject_current_kv_into_selection,
                    # which waits current_kv_save_stream after their D2H.
                    self.fused_plan_stream.wait_stream(self.current_kv_save_stream)
            self.tp_group.broadcast(self.fused_plan_metadata_npu, src=0)
            # The side-stream pre-copy plan (counts | tokens | slots | phys rows) is
            # mirrored on TP0 only; broadcast it with the plan metadata so ranks
            # 1..N-1 do not launch the pre-copy kernel with an all-zero (no-op) plan
            # and leave their selection buffers uninitialised for HIT-encoded entries.
            if getattr(self, "fs_group_plan_staging_npu", None) is not None:
                self.tp_group.broadcast(self.fs_group_plan_staging_npu, src=0)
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
        if capturing:
            torch_npu.npu.current_stream().wait_stream(self.fused_plan_stream)
        if self.tp_rank == 0 and capturing:
            # Order this step's current-KV D2H (issued on
            # current_kv_save_stream during the members' exec_kv) before
            # the fused attention operator's inline miss gather reads the
            # CPU pool: with the owner-time group plan the plan itself no
            # longer joins the save stream (skip_save_wait - nothing has
            # been recorded on it at owner depth, and an unmatched event
            # wait is rejected by ACL graph capture), so the join belongs
            # here, at the first consumer of the pool. Without it a
            # multi-token step whose rows select sibling new tokens reads
            # pool rows whose writeback is still in flight.
            torch_npu.npu.current_stream().wait_stream(self.current_kv_save_stream)
        current_k, current_rope = current_kv
        current_k = current_k.reshape(-1, selection_kv_cache.shape[-1])[:num_tokens]
        current_rope = current_rope.reshape(-1, selection_k_rope.shape[-1])[:num_tokens]
        linear_slots = self.fused_plan_current_linear_slots_npu[:num_tokens]
        indices = linear_slots.view(-1, 1)
        flat_kv = selection_kv_cache.reshape(-1, selection_kv_cache.shape[-1])
        flat_rope = selection_k_rope.reshape(-1, selection_k_rope.shape[-1])
        torch_npu.npu_scatter_nd_update_(flat_kv, indices, current_k)
        torch_npu.npu_scatter_nd_update_(flat_rope, indices, current_rope)

    def wait_for_current_kv_writeback(self, capturing: bool = False) -> None:
        if self.use_fused_overlap and capturing and self.tp_rank == 0:
            torch_npu.npu.current_stream().wait_stream(self.current_kv_save_stream)

    # ===== Delayed batch D2H (merged 2026-10-22) =====
    @staticmethod
    def _infer_host_kv_cache_group_id(kv_cache_config: KVCacheConfig) -> int:
        host_group_ids = []
        for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
            group_spec = group.kv_cache_spec
            specs = (
                group_spec.kv_cache_specs.values() if isinstance(group_spec, UniformTypeKVCacheSpecs) else (group_spec,)
            )
            if any(getattr(spec, "store_on_host", False) for spec in specs):
                host_group_ids.append(group_id)
        if len(host_group_ids) != 1:
            raise ValueError(
                f"Sparse KV offload requires exactly one Host KV cache group, got group ids {host_group_ids}"
            )
        return host_group_ids[0]

    def _d2h_init_state(self) -> None:
        """Infer host-pool geometry and allocate the dormant D2H control state."""
        self.d2h_host_kv_cache_group_id = self._infer_host_kv_cache_group_id(self.kv_cache_config)
        self.d2h_host_num_blocks = self.kv_cache_config.num_blocks
        self._allocate_d2h_planner_state()
        self._d2h_state_ready = True

    def _allocate_d2h_planner_state(self) -> None:
        """Allocate the dormant CPU control state for delayed D2H."""
        capacity = self.max_num_reqs + 2
        self.d2h_capacity = capacity
        self.d2h_owner_generations_cpu = np.full(
            capacity,
            D2H_INVALID_GENERATION,
            dtype=np.int64,
        )
        self.d2h_stable_prefixes_cpu = np.zeros(capacity, dtype=np.int64)
        self.d2h_plan_host = torch.zeros(
            (D2H_PLAN_FIELD_COUNT, capacity),
            dtype=torch.int64,
            device="cpu",
            pin_memory=True,
        )
        self.d2h_inflight_active_host = self.d2h_plan_host[D2H_PLAN_ACTIVE_ROW]
        self.d2h_inflight_generations_host = self.d2h_plan_host[D2H_PLAN_GENERATION_ROW]
        self.d2h_inflight_source_slots_host = self.d2h_plan_host[D2H_PLAN_SOURCE_SLOT_ROW]
        self.d2h_inflight_destination_slots_host = self.d2h_plan_host[D2H_PLAN_DESTINATION_SLOT_ROW]
        self.d2h_inflight_target_prefixes_host = self.d2h_plan_host[D2H_PLAN_TARGET_PREFIX_ROW]
        self.d2h_inflight_generations_host.fill_(D2H_INVALID_GENERATION)
        self.d2h_inflight_active_cpu = self.d2h_inflight_active_host.numpy()
        self.d2h_inflight_generations_cpu = self.d2h_inflight_generations_host.numpy()
        self.d2h_inflight_source_slots_cpu = self.d2h_inflight_source_slots_host.numpy()
        self.d2h_inflight_destination_slots_cpu = self.d2h_inflight_destination_slots_host.numpy()
        self.d2h_inflight_target_prefixes_cpu = self.d2h_inflight_target_prefixes_host.numpy()
        self.d2h_compact_source_slots_host = torch.empty(
            capacity,
            dtype=torch.int64,
            device="cpu",
            pin_memory=True,
        )
        self.d2h_compact_destination_slots_host = torch.empty(
            capacity,
            dtype=torch.int64,
            device="cpu",
            pin_memory=True,
        )
        self.d2h_compact_source_slots_cpu = self.d2h_compact_source_slots_host.numpy()
        self.d2h_compact_destination_slots_cpu = self.d2h_compact_destination_slots_host.numpy()
        self.d2h_inflight_active_count = 0
        self.d2h_inflight_batch_active = False
        self.d2h_inflight_launched = False
        self.d2h_next_batch_epoch = 0
        self.d2h_inflight_batch_epoch = D2H_INVALID_EPOCH

    def _allocate_d2h_descriptor_state(self, device: torch.device) -> None:
        """Allocate one fixed request plan and its all-layer descriptors."""
        if self.tp_rank != 0:
            return
        capacity = self.d2h_capacity
        self.d2h_plan_npu = torch.empty(
            (D2H_PLAN_FIELD_COUNT, capacity),
            dtype=torch.int64,
            device=device,
        )
        self.d2h_plan_active_npu = self.d2h_plan_npu[D2H_PLAN_ACTIVE_ROW]
        self.d2h_plan_generations_npu = self.d2h_plan_npu[D2H_PLAN_GENERATION_ROW]
        self.d2h_plan_source_slots_npu = self.d2h_plan_npu[D2H_PLAN_SOURCE_SLOT_ROW]
        self.d2h_plan_destination_slots_npu = self.d2h_plan_npu[D2H_PLAN_DESTINATION_SLOT_ROW]
        self.d2h_plan_target_prefixes_npu = self.d2h_plan_npu[D2H_PLAN_TARGET_PREFIX_ROW]

        max_descriptor_count = self.num_layers * 2 * capacity
        self.d2h_source_ptrs_npu = torch.empty(max_descriptor_count, dtype=torch.int64, device=device)
        self.d2h_destination_ptrs_npu = torch.empty(max_descriptor_count, dtype=torch.int64, device=device)
        self.d2h_block_lengths_npu = torch.empty(max_descriptor_count, dtype=torch.int32, device=device)
        self.d2h_address_offsets_npu = torch.empty(2 * capacity, dtype=torch.int64, device=device)
        self.d2h_compact_source_slots_npu = torch.empty(capacity, dtype=torch.int64, device=device)
        self.d2h_compact_destination_slots_npu = torch.empty(capacity, dtype=torch.int64, device=device)
        self.d2h_descriptor_count = 0
        self.d2h_descriptor_count_npu = torch.empty((1,), dtype=torch.int32, device=device)

        source_bases = [[self.addr_k_bases[layer], self.addr_v_bases[layer]] for layer in range(self.num_layers)]
        destination_bases = [[self.gvas_k_bases[layer], self.gvas_v_bases[layer]] for layer in range(self.num_layers)]
        self.d2h_source_bases_npu = torch.tensor(source_bases, dtype=torch.int64, device=device).unsqueeze(-1)
        self.d2h_destination_bases_npu = torch.tensor(
            destination_bases,
            dtype=torch.int64,
            device=device,
        ).unsqueeze(-1)
        self.d2h_token_bytes_npu = torch.tensor(
            [self.token_size_bytes_k, self.token_size_bytes_v],
            dtype=torch.int64,
            device=device,
        ).view(1, 2, 1)
        self.d2h_block_bytes_npu = torch.tensor(
            [
                self.block_size * self.token_size_bytes_k,
                self.block_size * self.token_size_bytes_v,
            ],
            dtype=torch.int64,
            device=device,
        ).view(1, 2, 1)

    def _allocate_d2h_execution_state(self) -> None:
        """Allocate the minimal TP0 stream/event state for one D2H batch."""
        if self.tp_rank != 0:
            return
        runtime = torch_npu.npu
        self.d2h_stream = runtime.Stream()
        self.d2h_source_ready_events = tuple(runtime.Event() for _ in range(D2H_SOURCE_EVENT_COUNT))
        self.d2h_complete_event = runtime.Event()
        self.d2h_source_epoch = 0
        self.d2h_latest_source_event_slot: int | None = None

    def record_d2h_source_ready(self) -> bool:
        """Record the latest real compute frontier after its final KV writer."""
        if self.tp_rank != 0:
            return False
        runtime = torch_npu.npu
        if runtime.is_current_stream_capturing():
            raise RuntimeError("delayed D2H source-ready cannot be recorded during graph capture")
        slot = self.d2h_source_epoch % D2H_SOURCE_EVENT_COUNT
        self.d2h_source_ready_events[slot].record(runtime.current_stream())
        self.d2h_latest_source_event_slot = slot
        self.d2h_source_epoch += 1
        return True

    def prepare_d2h_descriptors(self) -> int:
        """Copy the frozen request plan and expand all-layer K/V addresses.

        The caller will place this method on the dedicated D2H stream. It
        deliberately does not launch ``sparse_copy``.
        """
        if self.tp_rank != 0:
            raise RuntimeError("Only TP0 owns delayed D2H descriptors")
        if not self.d2h_inflight_batch_active:
            raise RuntimeError("delayed D2H has no inflight request plan to expand")

        active_count = self.d2h_inflight_active_count
        if active_count <= 0:
            raise RuntimeError("delayed D2H inflight request plan has no active requests")
        self.d2h_plan_npu.copy_(self.d2h_plan_host, non_blocking=True)
        self.d2h_compact_source_slots_npu[:active_count].copy_(
            self.d2h_compact_source_slots_host[:active_count],
            non_blocking=True,
        )
        self.d2h_compact_destination_slots_npu[:active_count].copy_(
            self.d2h_compact_destination_slots_host[:active_count],
            non_blocking=True,
        )

        descriptor_count = self.num_layers * 2 * active_count
        source_ptrs = self.d2h_source_ptrs_npu[:descriptor_count].view(self.num_layers, 2, active_count)
        destination_ptrs = self.d2h_destination_ptrs_npu[:descriptor_count].view(
            self.num_layers,
            2,
            active_count,
        )
        lengths = self.d2h_block_lengths_npu[:descriptor_count].view(self.num_layers, 2, active_count)
        address_offsets = self.d2h_address_offsets_npu[: 2 * active_count].view(1, 2, active_count)

        torch.mul(
            self.d2h_compact_source_slots_npu[:active_count].view(1, 1, active_count),
            self.d2h_token_bytes_npu,
            out=address_offsets,
        )
        torch.add(
            self.d2h_source_bases_npu,
            address_offsets,
            out=source_ptrs,
        )
        torch.mul(
            self.d2h_compact_destination_slots_npu[:active_count].view(1, 1, active_count),
            self.d2h_block_bytes_npu,
            out=address_offsets,
        )
        torch.add(
            self.d2h_destination_bases_npu,
            address_offsets,
            out=destination_ptrs,
        )
        lengths.copy_(self.d2h_block_bytes_npu)
        self.d2h_descriptor_count = descriptor_count
        return descriptor_count

    def launch_d2h(self) -> bool:
        """Asynchronously launch the frozen full-block batch on TP0."""
        if not self.d2h_inflight_batch_active:
            return False
        if self.d2h_inflight_launched:
            raise RuntimeError("delayed D2H inflight batch has already been launched")
        runtime = torch_npu.npu
        if runtime.is_current_stream_capturing():
            raise RuntimeError("delayed D2H launch must remain outside graph capture")
        if self.tp_rank != 0:
            # Every rank owns the same frozen Host plan. Non-TP0 ranks mark
            # that shared batch submitted but never issue the physical copy.
            self.d2h_inflight_launched = True
            return False
        source_slot = self.d2h_latest_source_event_slot
        if source_slot is None:
            raise RuntimeError("delayed D2H has no source-ready compute frontier")
        with runtime.stream(self.d2h_stream):
            descriptor_count = self.prepare_d2h_descriptors()
            logger.info_once(
                "Delayed D2H pipeline active: first batch prepared with %d descriptors "
                "(subsequent batches log at DEBUG level)",
                descriptor_count,
            )
            logger.debug("Delayed D2H batch launched: %d descriptors", descriptor_count)
            self.d2h_stream.wait_event(self.d2h_source_ready_events[source_slot])
            # TODO: use an asynchronous SDMA copy API after its descriptor and
            # completion semantics are available; keep the existing MTE path
            # for the first implementation.
            try:
                for start in range(0, descriptor_count, D2H_COPY_CHUNK_SIZE):
                    end = min(start + D2H_COPY_CHUNK_SIZE, descriptor_count)
                    self.d2h_descriptor_count_npu.fill_(end - start)
                    result = offload.sparse_copy(
                        self.d2h_source_ptrs_npu[start:end],
                        self.d2h_destination_ptrs_npu[start:end],
                        self.d2h_block_lengths_npu[start:end],
                        self.d2h_descriptor_count_npu,
                        self.d2h_source_ptrs_npu.device,
                    )
                    if result not in (None, 0):
                        diagnostics = self._d2h_inflight_diagnostics()
                        logger.error("delayed D2H sparse_copy returned result=%s: %s", result, diagnostics)
                        raise RuntimeError(f"memfabric delayed D2H failed with result={result}; {diagnostics}")
            except Exception:
                logger.exception(
                    "delayed D2H sparse_copy submission failed: %s",
                    self._d2h_inflight_diagnostics(),
                )
                raise
            self.d2h_complete_event.record(self.d2h_stream)
        self.d2h_inflight_launched = True
        return True

    def _consume_d2h_completion(self) -> int:
        """Advance matching owners and release the completed plan buffer."""
        if not self.d2h_inflight_batch_active:
            return 0
        if not self.d2h_inflight_launched:
            raise RuntimeError("delayed D2H cannot consume an unlaunched inflight batch")

        active = self.d2h_inflight_active_cpu != 0
        if not np.any(active):
            raise RuntimeError("delayed D2H inflight batch has no active requests")
        matching = active & (self.d2h_inflight_generations_cpu == self.d2h_owner_generations_cpu)
        if np.any(matching):
            expected = self.d2h_stable_prefixes_cpu[matching] + self.block_size
            targets = self.d2h_inflight_target_prefixes_cpu[matching]
            if np.any(targets != expected):
                raise RuntimeError("delayed D2H completion target is not the next stable block boundary")
            self.d2h_stable_prefixes_cpu[matching] = targets

        self.d2h_inflight_active_cpu.fill(False)
        self.d2h_inflight_generations_cpu.fill(D2H_INVALID_GENERATION)
        self.d2h_inflight_source_slots_cpu.fill(0)
        self.d2h_inflight_destination_slots_cpu.fill(0)
        self.d2h_inflight_target_prefixes_cpu.fill(0)
        self.d2h_inflight_active_count = 0
        self.d2h_inflight_batch_active = False
        self.d2h_inflight_launched = False
        self.d2h_inflight_batch_epoch = D2H_INVALID_EPOCH
        return int(np.count_nonzero(matching))

    def retire_d2h_local(self) -> int:
        """Wait for and consume one TP=1 delayed D2H batch."""
        if self.tp_rank != 0:
            raise RuntimeError("Local delayed D2H retire is TP0-only")
        if self.tp_size != 1:
            raise RuntimeError("TP>1 delayed D2H retire requires the completion collective")
        if not self.d2h_inflight_batch_active:
            return 0
        if not self.d2h_inflight_launched:
            raise RuntimeError("delayed D2H cannot retire an unlaunched inflight batch")
        if torch_npu.npu.is_current_stream_capturing():
            raise RuntimeError("delayed D2H retire must remain outside graph capture")

        try:
            self.d2h_complete_event.synchronize()
        except Exception:
            logger.exception(
                "delayed D2H completion wait failed: %s",
                self._d2h_inflight_diagnostics(),
            )
            raise
        return self._consume_d2h_completion()

    def retire_d2h(self) -> int:
        """Retire one real batch after propagating TP0 D2H completion."""
        if self.tp_size == 1:
            return self.retire_d2h_local()
        if not self.d2h_inflight_batch_active:
            return 0
        if not self.d2h_inflight_launched:
            raise RuntimeError("delayed D2H cannot retire an unlaunched inflight batch")
        runtime = torch_npu.npu
        if runtime.is_current_stream_capturing():
            raise RuntimeError("delayed D2H retire must remain outside graph capture")

        batch_epoch = self.d2h_inflight_batch_epoch
        if batch_epoch < 0:
            raise RuntimeError("delayed D2H inflight batch has no valid epoch")

        wait_error: Exception | None = None
        completion_epoch = batch_epoch
        if self.tp_rank == 0:
            try:
                self.d2h_complete_event.synchronize()
            except Exception as exc:
                wait_error = exc
                completion_epoch = D2H_FAILED_EPOCH
                logger.exception(
                    "delayed D2H TP0 completion wait failed: %s",
                    self._d2h_inflight_diagnostics(),
                )

        # Retire is already a Host-visible boundary. Broadcast the small Host
        # epoch directly so completion validation adds no NPU->CPU ``item()``
        # and no extra device stream dependency.
        received_epoch = self.tp_group.broadcast_object(
            completion_epoch if self.tp_rank == 0 else None,
            src=0,
        )
        if received_epoch == D2H_FAILED_EPOCH:
            raise RuntimeError(
                f"TP0 failed while waiting for delayed D2H completion; {self._d2h_inflight_diagnostics()}"
            ) from wait_error
        if received_epoch != batch_epoch:
            raise RuntimeError(
                "delayed D2H completion epoch does not match the local inflight batch: "
                f"received={received_epoch}, expected={batch_epoch}"
            )
        return self._consume_d2h_completion()

    def initialize_d2h_slots(
        self,
        pool_slots: np.ndarray,
        generations: np.ndarray,
        stable_prefixes: np.ndarray,
    ) -> None:
        """Bind idle D2H pool slots to request generations.

        Lifecycle integration must call this only after DMA using an older
        owner of the same slot has completed.
        """
        slots = np.asarray(pool_slots, dtype=np.int64)
        owners = np.asarray(generations, dtype=np.int64)
        prefixes = np.asarray(stable_prefixes, dtype=np.int64)
        if slots.ndim != 1 or owners.shape != slots.shape or prefixes.shape != slots.shape:
            raise ValueError("delayed D2H slot/generation/stable-prefix vectors must be 1-D and equal")
        if np.any((slots < 0) | (slots >= self.d2h_capacity)):
            raise ValueError("delayed D2H pool slot is outside the configured capacity")
        if np.unique(slots).size != slots.size:
            raise ValueError("delayed D2H pool slots must be unique")
        if np.any(owners < 0):
            raise ValueError("delayed D2H owner generations must be non-negative")
        if np.any(prefixes < 0) or np.any(prefixes % self.block_size != 0):
            raise ValueError("delayed D2H stable prefixes must be non-negative and block aligned")
        if np.any(self.d2h_inflight_active_cpu[slots]):
            raise RuntimeError("delayed D2H pool slot cannot be rebound while its block is inflight")

        self.d2h_owner_generations_cpu[slots] = owners
        self.d2h_stable_prefixes_cpu[slots] = prefixes
        self.d2h_inflight_generations_cpu[slots] = D2H_INVALID_GENERATION
        self.d2h_inflight_source_slots_cpu[slots] = 0
        self.d2h_inflight_destination_slots_cpu[slots] = 0
        self.d2h_inflight_target_prefixes_cpu[slots] = 0

    def d2h_slot_releasable(self, pool_slot: int) -> bool:
        """Return whether terminal cleanup may release one request row."""
        slot = int(pool_slot)
        if slot < 0 or slot >= self.d2h_capacity:
            raise ValueError("delayed D2H pool slot is outside the configured capacity")
        return not bool(self.d2h_inflight_active_cpu[slot])

    def release_d2h_slots(self, pool_slots: list[int]) -> None:
        """Invalidate terminal request rows after their last D2H retires."""
        slots = np.asarray(pool_slots, dtype=np.int64)
        if slots.ndim != 1:
            raise ValueError("delayed D2H release slots must be one-dimensional")
        if slots.size == 0:
            return
        if np.any((slots < 0) | (slots >= self.d2h_capacity)):
            raise ValueError("delayed D2H pool slot is outside the configured capacity")
        if np.unique(slots).size != slots.size:
            raise ValueError("delayed D2H release slots must be unique")
        if np.any(self.d2h_inflight_active_cpu[slots]):
            raise RuntimeError("delayed D2H pool slot cannot be released while inflight")

        self.d2h_owner_generations_cpu[slots] = D2H_INVALID_GENERATION
        self.d2h_stable_prefixes_cpu[slots] = 0
        # The inflight fields share the pinned request-plan staging tensor.
        # A batch for other requests may currently be copying that whole
        # tensor to the D2H stream, so do not mutate it from terminal cleanup.
        # The next planner clears every field before constructing a new plan.
        if not self.d2h_inflight_batch_active:
            self.d2h_inflight_generations_cpu[slots] = D2H_INVALID_GENERATION
            self.d2h_inflight_source_slots_cpu[slots] = 0
            self.d2h_inflight_destination_slots_cpu[slots] = 0
            self.d2h_inflight_target_prefixes_cpu[slots] = 0

    def plan_d2h_requests(
        self,
        num_computed_tokens: np.ndarray,
        pool_slots: np.ndarray,
        generations: np.ndarray,
        block_table: np.ndarray,
        active: np.ndarray,
    ) -> int:
        """Freeze one request-level full-block D2H batch on the CPU.

        The input length is the existing, rejection-corrected
        ``num_computed_tokens``. This method only freezes a plan; it does not
        launch a copy or advance ``stable_prefix``.
        """
        if self.d2h_inflight_batch_active:
            raise RuntimeError("delayed D2H must retire the current inflight batch before planning another")

        computed = np.asarray(num_computed_tokens, dtype=np.int64)
        slots = np.asarray(pool_slots, dtype=np.int64)
        request_generations = np.asarray(generations, dtype=np.int64)
        active_rows = np.asarray(active, dtype=np.bool_)
        table = np.asarray(block_table)
        row_count = computed.size
        if (
            computed.ndim != 1
            or slots.shape != (row_count,)
            or request_generations.shape != (row_count,)
            or active_rows.shape != (row_count,)
            or table.ndim != 2
            or table.shape[0] < row_count
        ):
            raise ValueError("delayed D2H planner inputs have incompatible shapes")

        self.d2h_inflight_active_cpu.fill(False)
        self.d2h_inflight_generations_cpu.fill(D2H_INVALID_GENERATION)
        self.d2h_inflight_source_slots_cpu.fill(0)
        self.d2h_inflight_destination_slots_cpu.fill(0)
        self.d2h_inflight_target_prefixes_cpu.fill(0)
        self.d2h_inflight_active_count = 0

        if not np.any(active_rows):
            return 0
        active_slots = slots[active_rows]
        if np.any((active_slots < 0) | (active_slots >= self.d2h_capacity)):
            raise ValueError("Active delayed D2H request has an invalid pool slot")
        if np.unique(active_slots).size != active_slots.size:
            raise ValueError("Active delayed D2H requests must not share a pool slot")
        active_generations = request_generations[active_rows]
        if np.any(active_generations < 0):
            raise ValueError("Active delayed D2H request has an invalid generation")
        owners = self.d2h_owner_generations_cpu[active_slots]
        if np.any(active_generations != owners):
            raise RuntimeError("Active delayed D2H request does not match the pool slot owner")

        stable_prefixes = self.d2h_stable_prefixes_cpu[active_slots]
        active_computed = computed[active_rows]
        lag = active_computed - stable_prefixes
        if np.any(lag < 0):
            raise RuntimeError("delayed D2H stable prefix is ahead of num_computed_tokens")
        # The optimistic head inflates lag by at most d2h_ready_margin, so
        # the two-unretired-blocks guard uses the widened steady bound too.
        if np.any(lag >= 2 * self.block_size + self.d2h_ready_margin):
            raise RuntimeError("delayed D2H planner observed two unretired full blocks")

        ready_in_active = lag >= self.block_size + self.d2h_ready_margin
        if not np.any(ready_in_active):
            return 0
        ready_slots = active_slots[ready_in_active]
        ready_generations = active_generations[ready_in_active]
        ready_prefixes = stable_prefixes[ready_in_active]
        ready_rows = np.flatnonzero(active_rows)[ready_in_active]
        logical_blocks = ready_prefixes // self.block_size
        if np.any(logical_blocks >= table.shape[1]):
            raise RuntimeError("delayed D2H logical block is outside the request block table")
        destination_slots = table[ready_rows, logical_blocks]
        invalid_destinations = (destination_slots < 0) | (destination_slots >= self.d2h_host_num_blocks)
        if np.any(invalid_destinations):
            bad = np.flatnonzero(invalid_destinations)[:8]
            entries = [
                {
                    "request_row": int(ready_rows[index]),
                    "pool_slot": int(ready_slots[index]),
                    "logical_block": int(logical_blocks[index]),
                    "destination_slot": int(destination_slots[index]),
                }
                for index in bad
            ]
            raise RuntimeError(
                "delayed D2H Host destination block is outside the allocated pool: "
                f"host_group={self.d2h_host_kv_cache_group_id}, "
                f"host_num_blocks={self.d2h_host_num_blocks}, entries={entries}"
            )

        request_stride = self.topk_buffer_size + 2 * self.block_size
        source_slots = ready_slots * request_stride + self.topk_buffer_size + ready_prefixes % (2 * self.block_size)
        invalid_sources = (source_slots < 0) | (source_slots + self.block_size > self.d2h_source_token_capacity)
        if np.any(invalid_sources):
            bad = np.flatnonzero(invalid_sources)[:8]
            entries = [
                {
                    "request_row": int(ready_rows[index]),
                    "pool_slot": int(ready_slots[index]),
                    "source_slot": int(source_slots[index]),
                    "source_end": int(source_slots[index] + self.block_size),
                }
                for index in bad
            ]
            raise RuntimeError(
                "delayed D2H resident source block is outside the allocated buffer: "
                f"source_token_capacity={self.d2h_source_token_capacity}, entries={entries}"
            )
        self.d2h_inflight_active_cpu[ready_slots] = True
        self.d2h_inflight_generations_cpu[ready_slots] = ready_generations
        self.d2h_inflight_source_slots_cpu[ready_slots] = source_slots
        self.d2h_inflight_destination_slots_cpu[ready_slots] = destination_slots
        self.d2h_inflight_target_prefixes_cpu[ready_slots] = ready_prefixes + self.block_size
        ready_count = int(ready_slots.size)
        self.d2h_compact_source_slots_cpu[:ready_count] = source_slots
        self.d2h_compact_destination_slots_cpu[:ready_count] = destination_slots
        self.d2h_inflight_active_count = ready_count
        self.d2h_inflight_batch_epoch = self.d2h_next_batch_epoch
        self.d2h_next_batch_epoch += 1
        self.d2h_inflight_batch_active = True
        return ready_count

    def _d2h_inflight_diagnostics(self) -> str:
        active_slots = np.flatnonzero(self.d2h_inflight_active_cpu)
        entries = [
            {
                "pool_slot": int(pool_slot),
                "generation": int(self.d2h_inflight_generations_cpu[pool_slot]),
                "source_slot": int(self.d2h_inflight_source_slots_cpu[pool_slot]),
                "destination_slot": int(self.d2h_inflight_destination_slots_cpu[pool_slot]),
                "target_prefix": int(self.d2h_inflight_target_prefixes_cpu[pool_slot]),
            }
            for pool_slot in active_slots[:8]
        ]
        source_capacity = getattr(self, "d2h_source_token_capacity", 0)
        host_num_blocks = getattr(self, "d2h_host_num_blocks", 0)
        source_ranges = []
        destination_ranges = []
        source_over_48_bits = []
        destination_over_48_bits = []
        address_limit = 1 << 48
        for layer_id, (source_k, source_v, destination_k, destination_v) in enumerate(
            zip(self.addr_k_bases, self.addr_v_bases, self.gvas_k_bases, self.gvas_v_bases)
        ):
            source_k_end = source_k + source_capacity * self.token_size_bytes_k
            source_v_end = source_v + source_capacity * self.token_size_bytes_v
            destination_k_end = destination_k + host_num_blocks * self.block_size * self.token_size_bytes_k
            destination_v_end = destination_v + host_num_blocks * self.block_size * self.token_size_bytes_v
            source_ranges.append(
                (
                    layer_id,
                    f"{source_k:#x}..{source_k_end:#x}",
                    f"{source_v:#x}..{source_v_end:#x}",
                )
            )
            destination_ranges.append(
                (
                    layer_id,
                    f"{destination_k:#x}..{destination_k_end:#x}",
                    f"{destination_v:#x}..{destination_v_end:#x}",
                )
            )
            if min(source_k, source_v) < 0 or max(source_k_end, source_v_end) > address_limit:
                source_over_48_bits.append(layer_id)
            if min(destination_k, destination_v) < 0 or max(destination_k_end, destination_v_end) > address_limit:
                destination_over_48_bits.append(layer_id)

        def sample_ranges(ranges):
            return ranges if len(ranges) <= 6 else ranges[:3] + [("...", "...", "...")] + ranges[-3:]

        return (
            f"epoch={self.d2h_inflight_batch_epoch}, "
            f"host_group={getattr(self, 'd2h_host_kv_cache_group_id', 'unknown')}, "
            f"host_num_blocks={host_num_blocks}, source_token_capacity={source_capacity}, "
            f"active_count={active_slots.size}, entries={entries}, "
            f"source_ranges={sample_ranges(source_ranges)}, "
            f"destination_ranges={sample_ranges(destination_ranges)}, "
            f"source_over_48_bits={source_over_48_bits}, "
            f"destination_over_48_bits={destination_over_48_bits}"
        )

    # ------------------------------------------------------------------
    # Shared-indexer group onboarding, fused_overlap pipeline
    # (offload_shared_indexer_only + miss_onboard_mode=side_stream)
    # ------------------------------------------------------------------
    def _get_fs_copy_op(self):
        """Lazily resolve npu_lim_copy_descriptors_linear; None on older builds."""
        if self._fs_copy_op_resolved is _FS_COPY_OP_UNRESOLVED:
            op = getattr(torch.ops._C_ascend, "npu_lim_copy_descriptors_linear", None)
            if op is None:
                logger.warning_once(
                    "npu_lim_copy_descriptors_linear is not registered in the installed "
                    "vllm_ascend_C build; sparse_kv_offload_config."
                    "miss_onboard_mode=side_stream falls back to inline miss "
                    "resolution inside the fused attention operator on the "
                    "fused_overlap pipeline. Rebuild vllm_ascend_C with "
                    "csrc/attention/lim_copy_descriptors_linear to enable the "
                    "side-stream pre-copy."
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
        npu_lim_copy_descriptors_linear extension or the planner's
        mark_misses_resident flag is unavailable in the installed
        vllm_ascend_C build, the group table stays empty and every member
        keeps the inline miss path.
        """
        self._fs_group_states = {}
        self._fs_group_by_member = {}
        self._fs_group_params = None
        if not owner_to_members or not any(owner_to_members.values()):
            return
        op = self._get_fs_copy_op()
        if op is None:
            return
        if not self._planner_accepts_mark_misses():
            logger.warning_once(
                "the installed stable-row planner op lacks mark_misses_resident; "
                "miss_onboard_mode=side_stream falls back to inline miss "
                "resolution on the fused_overlap pipeline. Rebuild "
                "vllm_ascend_C to enable the side-stream pre-copy."
            )
            return
        if self.fs_head_dim_k > FS_GROUP_KV_DIM_MAX or self.fs_head_dim_v > FS_GROUP_ROPE_DIM_MAX:
            raise RuntimeError(
                "side-stream miss onboarding head dims exceed the "
                "npu_lim_copy_descriptors_linear kernel caps (LCD_KV_DIM_MAX="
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
            if not member_names:
                # Singleton owner (no shared members): nothing to onboard.
                continue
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
                    [self.topk_buffers_k[layer_id].data_ptr(), self.topk_buffers_v[layer_id].data_ptr()],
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
                member_done_events={m: torch_npu.npu.Event() for m in member_names},
            )
            self._fs_group_states[owner_name] = state
            for member_name in member_names:
                self._fs_group_by_member[member_name] = owner_name
        # The membership map is otherwise allocated lazily by the *member*
        # layer (_ensure_fused_overlap_selection_state), which runs AFTER the
        # owner. On the first decode step the owner's launch_fs_group_onboard
        # would early-return (map is None), never set last_launch_token, and
        # every member would skip wait_fs_group_onboard. Allocate it eagerly
        # here (idempotent; row_capacity == max_num_topk_rows at runtime).
        if self._fs_group_states and self.fused_overlap_membership_map is None:
            self.allocate_fused_overlap_membership_map(self.max_num_topk_rows)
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
        state = self._fs_group_states.get(owner_name)
        if state is None:
            return
        ev = (state.member_done_events or {}).get(member_name)
        if ev is not None:
            # Wait only for this member's own pre-copy kernel.
            torch_npu.npu.current_stream().wait_event(ev)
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
        npu_lim_copy_descriptors_linear kernel per shared member on the side
        stream. The copies overlap the owner's attention + MoE compute; each
        member later joins fused_plan_stream and finds every top-k row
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
        # ``capturing`` is a vllm-ascend extra attribute: on the V2 runner it
        # lives in the forward context's additional_kwargs and is only
        # readable through the _EXTRA_CTX proxy, not the raw ForwardContext.
        capturing = _EXTRA_CTX.capturing if is_forward_context_available() else False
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
            self._invoke_stable_row_planner(
                enqueue,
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
                # descriptors_linear launches below fill those slots first;
                # the fused_plan_stream join orders them before the members).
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
                # Mark THIS member's copy done on fused_plan_stream (after the
                # mirror and after its own kernel). The member waits on this
                # event only, instead of the whole stream.
                torch_npu.npu.current_stream().record_event(state.member_done_events[member_name])
        state.last_launch_token = get_forward_context() if is_forward_context_available() else None


_SPARSE_KV_OFFLOAD_MANAGER: SparseKVOffloadManager | None = None


def init_sparse_kv_offload_manager(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    sparse_kv_offload_config: SparseKVOffloadConfig,
):
    global _SPARSE_KV_OFFLOAD_MANAGER
    if _SPARSE_KV_OFFLOAD_MANAGER is None:
        if get_ascend_device_type() != AscendDeviceType.A3:
            raise RuntimeError("Sparse KV offload is only support on A3")
        _SPARSE_KV_OFFLOAD_MANAGER = SparseKVOffloadManager(
            vllm_config,
            kv_cache_config,
            sparse_kv_offload_config,
        )
    return _SPARSE_KV_OFFLOAD_MANAGER


def get_sparse_kv_offload_manager():
    assert _SPARSE_KV_OFFLOAD_MANAGER is not None, "KV offload manager is not initialized."
    return _SPARSE_KV_OFFLOAD_MANAGER


# ===== Runner-side hooks for the delayed batch D2H pipeline =====
# NPUModelRunner delegates here; its own diff stays minimal.


def d2h_enabled(runner) -> bool:
    """Whether the delayed D2H pipeline is active on this runner."""
    model_state = getattr(runner, "model_state", None)
    return (
        getattr(runner, "sparse_kv_offload_manager", None) is not None
        and model_state is not None
        and getattr(model_state, "_offload_pool_generations", None) is not None
    )


def d2h_retire(runner, preempted_req_ids=None) -> int:
    """Retire the previous delayed batch, then re-baseline preempted rows."""
    if not d2h_enabled(runner):
        return 0
    manager = runner.sparse_kv_offload_manager
    retired = manager.retire_d2h()
    if preempted_req_ids:
        _d2h_reset_preempted(runner, preempted_req_ids)
    return retired


def _d2h_reset_preempted(runner, preempted_req_ids) -> int:
    """Invalidate the D2H ledger rows of preempted requests."""
    model_state = runner.model_state
    pool_slots = getattr(model_state, "_offload_pool_slots", None)
    input_batch = getattr(runner, "input_batch", None)
    manager = runner.sparse_kv_offload_manager
    if pool_slots is None or input_batch is None or manager is None:
        return 0
    if getattr(input_batch, "is_dummy", False):
        return 0
    num_real_reqs = input_batch.num_reqs
    slot_by_req = {input_batch.req_ids[row]: int(pool_slots.np[row]) for row in range(num_real_reqs)}
    slots = sorted(
        {slot for req_id in preempted_req_ids if (slot := slot_by_req.get(req_id)) is not None and slot >= 0}
    )
    if not slots:
        return 0
    manager.release_d2h_slots(slots)
    return len(slots)


def d2h_record_source_ready(runner) -> bool:
    """Record the current compute frontier as the D2H source-ready event."""
    if not d2h_enabled(runner):
        return False
    return runner.sparse_kv_offload_manager.record_d2h_source_ready()


def make_d2h_plan_launch_hook(runner):
    """Create a bound plan/launch function for the builder to call."""

    def hook(**kwargs) -> None:
        manager = runner.sparse_kv_offload_manager
        count = manager.plan_d2h_requests(
            kwargs["computed_tokens"],
            kwargs["pool_slots"],
            kwargs["pool_generations"],
            kwargs["block_table"],
            np.ones(kwargs["num_real_reqs"], dtype=np.bool_),
        )
        if count:
            manager.launch_d2h()

    return hook
