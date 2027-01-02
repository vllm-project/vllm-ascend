import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from itertools import chain

import numpy as np
import torch
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
)
from vllm.v1.worker.utils import (
    AttentionGroup,
    prepare_kernel_block_sizes,
    select_common_block_size,
)

# Direction code for device-to-device copies in csrc/torch_binding.cpp::swap_blocks_batch.
_SWAP_BLOCKS_D2D = 2
# Cap strided runs per page sent through aclrtMemcpyAsync; heavily transposed views
# with fine-grained inner strides stay on the tensor ViewCopy path.
_MAX_BATCH_RUNS_PER_PAGE = 64

CoWGroupCacheKey = tuple[
    int,
    tuple[tuple[torch.device, int, tuple[int, ...], tuple[int, ...], int], ...],
]
CoWPagePlanCache = dict[int, tuple[CoWGroupCacheKey, "KVBlockCopyPlan"]]


@dataclass(frozen=True)
class _BatchCopySegment:
    """Precomputed byte-run geometry `[base, block_stride, run_bytes]` for consecutive views."""

    views: tuple[torch.Tensor, ...]
    bases: np.ndarray
    strides: np.ndarray
    sizes: np.ndarray


def _has_disjoint_pages(blocks: torch.Tensor) -> bool:
    """Return whether distinct indices along axis 0 occupy non-overlapping storage."""
    if blocks.numel() == 0:
        return True
    if blocks.stride(0) <= 0:
        return False
    page_span = 1 + sum((size - 1) * stride for size, stride in zip(blocks.shape[1:], blocks.stride()[1:]))
    return page_span <= blocks.stride(0)


def _block_copy_runs(blocks: torch.Tensor) -> np.ndarray | None:
    """Decompose one page of ``blocks`` into non-overlapping contiguous byte runs."""
    if blocks.requires_grad or not _has_disjoint_pages(blocks):
        return None
    shape = list(blocks.shape[1:])
    strides = list(blocks.stride()[1:])
    run_len = 1
    while shape and (shape[-1] == 1 or strides[-1] == run_len):
        if shape[-1] > 1:
            run_len *= shape[-1]
        shape.pop()
        strides.pop()
    non_trivial_axes = [(size, stride) for size, stride in zip(shape, strides) if size > 1]
    num_runs = math.prod(size for size, _ in non_trivial_axes)
    if num_runs > _MAX_BATCH_RUNS_PER_PAGE:
        return None
    span = run_len
    for size, stride in sorted(non_trivial_axes, key=lambda axis: axis[1]):
        if stride < span:
            return None
        span += (size - 1) * stride
    offsets: np.ndarray = np.zeros(1, dtype=np.int64)
    for size, stride in non_trivial_axes:
        offsets = (offsets[:, None] + np.arange(size, dtype=np.int64) * stride).ravel()
    itemsize = blocks.element_size()
    runs: np.ndarray = np.empty((len(offsets), 3), dtype=np.int64)
    runs[:, 0] = blocks.data_ptr() + offsets * itemsize
    runs[:, 1] = blocks.stride(0) * itemsize
    runs[:, 2] = run_len * itemsize
    return runs


def _expand_segment_descriptors(
    segment: _BatchCopySegment,
    src_ids: np.ndarray,
    dst_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expand static run descriptors across `[num_copies]` block ID pairs."""
    src_ptrs: np.ndarray = (segment.bases[:, None] + src_ids * segment.strides[:, None]).ravel()
    dst_ptrs: np.ndarray = (segment.bases[:, None] + dst_ids * segment.strides[:, None]).ravel()
    sizes: np.ndarray = np.repeat(segment.sizes, len(src_ids))
    return src_ptrs, dst_ptrs, sizes


def _can_use_swap_blocks_batch(device: torch.device | None) -> bool:
    return device is not None and device.type == "npu" and hasattr(torch.ops._C_ascend, "swap_blocks_batch")


def _submit_d2d_batch(
    device: torch.device,
    views: Sequence[torch.Tensor],
    src_ptrs: np.ndarray,
    dst_ptrs: np.ndarray,
    sizes: np.ndarray,
) -> None:
    """Submit pre-expanded D2D byte descriptors in one stream-ordered batch."""
    if sizes.size == 0:
        return
    if device.type == "npu":
        with torch.npu.device(device):
            stream = torch.npu.current_stream()
            for blocks in views:
                blocks.record_stream(stream)
            torch.ops._C_ascend.swap_blocks_batch(
                torch.from_numpy(src_ptrs),
                torch.from_numpy(dst_ptrs),
                torch.from_numpy(sizes),
                _SWAP_BLOCKS_D2D,
            )
    else:
        torch.ops._C_ascend.swap_blocks_batch(
            torch.from_numpy(src_ptrs),
            torch.from_numpy(dst_ptrs),
            torch.from_numpy(sizes),
            _SWAP_BLOCKS_D2D,
        )
    versioned_views = [blocks for blocks in views if not blocks.is_inference() and blocks.numel() > 0]
    if versioned_views:
        torch.autograd.graph.increment_version(versioned_views)


def _normalize_block_copies(
    copies: Sequence[KVCacheBlockCopy],
    num_blocks: int,
    has_disjoint_pages: bool,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Validate block IDs, resolve negative indices, and check in-place safety."""
    if isinstance(copies[0], tuple):
        pairs = np.asarray(copies, dtype=np.int64)
    else:
        pairs = np.array([(copy.src_block_id, copy.dst_block_id) for copy in copies], dtype=np.int64)
    if np.any((pairs < -num_blocks) | (pairs >= num_blocks)):
        raise IndexError(f"KV cache copy block index out of range for num_blocks={num_blocks}")
    normalized = np.where(pairs < 0, pairs + num_blocks, pairs)
    src_ids = normalized[:, 0]
    dst_ids = normalized[:, 1]
    if not has_disjoint_pages:
        return src_ids, dst_ids, False
    dst_list = dst_ids.tolist()
    dst_set = set(dst_list)
    can_copy_in_place = len(dst_set) == len(dst_list) and dst_set.isdisjoint(src_ids.tolist())
    return src_ids, dst_ids, can_copy_in_place


class KVBlockCopyPlan:
    """Reusable copy-on-write plan over Ascend's segmented KV cache page views."""

    def __init__(self, views: Sequence[torch.Tensor]) -> None:
        self.num_blocks = views[0].shape[0] if views else 0
        self.device: torch.device | None = views[0].device if views else None
        self.views = tuple(view for view in views if view.numel() > 0)
        self.has_disjoint_pages = all(_has_disjoint_pages(view) for view in self.views)

        steps: list[_BatchCopySegment | torch.Tensor] = []
        if self.views and self.has_disjoint_pages:
            pending_views: list[torch.Tensor] = []
            pending_runs: list[np.ndarray] = []
            for view in self.views:
                runs = _block_copy_runs(view)
                if runs is not None:
                    pending_views.append(view)
                    pending_runs.append(runs)
                    continue
                if pending_runs:
                    steps.append(_build_batch_segment(pending_views, pending_runs))
                    pending_views = []
                    pending_runs = []
                steps.append(view)
            if pending_runs:
                steps.append(_build_batch_segment(pending_views, pending_runs))
        self._steps: tuple[_BatchCopySegment | torch.Tensor, ...] = tuple(steps)
        self._single_segment: _BatchCopySegment | None = (
            self._steps[0] if len(self._steps) == 1 and isinstance(self._steps[0], _BatchCopySegment) else None
        )

    @classmethod
    def from_kv_caches(
        cls,
        kv_caches: Iterable[torch.Tensor | Sequence[torch.Tensor | None] | None],
        num_blocks: int,
    ) -> "KVBlockCopyPlan":
        return cls(prepare_kv_cache_copy_pages(kv_caches, num_blocks))

    def copy(self, copies: Sequence[KVCacheBlockCopy]) -> None:
        if not copies or self.num_blocks == 0:
            return
        src_ids, dst_ids, can_copy_in_place = _normalize_block_copies(
            copies,
            self.num_blocks,
            self.has_disjoint_pages,
        )
        if not self.views:
            return
        if not can_copy_in_place:
            src_list = src_ids.tolist()
            dst_list = dst_ids.tolist()
            for blocks in self.views:
                source_blocks = torch.stack([blocks[src] for src in src_list])
                for index, dst in enumerate(dst_list):
                    blocks[dst].copy_(source_blocks[index])
            return

        if _can_use_swap_blocks_batch(self.device):
            assert self.device is not None
            for step in self._steps:
                if isinstance(step, _BatchCopySegment):
                    src_ptrs, dst_ptrs, sizes = _expand_segment_descriptors(step, src_ids, dst_ids)
                    _submit_d2d_batch(self.device, step.views, src_ptrs, dst_ptrs, sizes)
                else:
                    _copy_disjoint_kv_pages_indexed(step, src_ids.tolist(), dst_ids.tolist())
            return

        src_list = src_ids.tolist()
        dst_list = dst_ids.tolist()
        for blocks in self.views:
            _copy_disjoint_kv_pages_indexed(blocks, src_list, dst_list)


def _build_batch_segment(
    views: Sequence[torch.Tensor],
    runs_list: Sequence[np.ndarray],
) -> _BatchCopySegment:
    merged = np.concatenate(runs_list, axis=0)
    return _BatchCopySegment(
        views=tuple(views),
        bases=merged[:, 0],
        strides=merged[:, 1],
        sizes=merged[:, 2],
    )


def copy_kv_cache_blocks_inplace(
    kv_caches: Iterable[torch.Tensor | Sequence[torch.Tensor | None] | None],
    num_blocks: int,
    kv_cache_block_copies: Sequence[KVCacheBlockCopy],
) -> None:
    """Copy logical cache blocks for Ascend's segmented cache layout.

    Unlike the upstream block-major allocation, an Ascend cache allocation can
    contain multiple block-indexed tensor segments. For example, Mamba stores
    all convolution states before all SSM states in the same storage. Treating
    that complete storage as ``[num_blocks, page_size]`` therefore copies the
    wrong byte ranges. Copy every tensor segment as ``num_blocks`` complete
    physical pages instead. A page may span multiple kernel-level cache blocks.
    """
    if not kv_cache_block_copies:
        return
    KVBlockCopyPlan.from_kv_caches(kv_caches, num_blocks).copy(kv_cache_block_copies)


def _copy_disjoint_kv_pages_indexed(
    blocks: torch.Tensor,
    src_ids: Sequence[int],
    dst_ids: Sequence[int],
) -> None:
    for src_id, dst_id in zip(src_ids, dst_ids):
        blocks[dst_id].copy_(blocks[src_id])


def iter_kv_cache_copy_tensors(
    kv_caches: Iterable[torch.Tensor | Sequence[torch.Tensor | None] | None],
) -> Iterator[torch.Tensor]:
    """Yield the component tensors used for block copies."""
    for entry in kv_caches:
        if entry is None:
            continue
        if isinstance(entry, torch.Tensor):
            tensors = entry.unbind(0) if entry.ndim == 5 and entry.shape[0] == 2 else (entry,)
        else:
            tensors = entry
        for tensor in tensors:
            if tensor is not None:
                yield tensor


def prepare_kv_cache_copy_pages(
    kv_caches: Iterable[torch.Tensor | Sequence[torch.Tensor | None] | None],
    num_blocks: int,
) -> list[torch.Tensor]:
    """Resolve aliases and prepare logical page views without copying data."""
    cache_tensors: list[torch.Tensor] = []
    seen_tensors: set[tuple[torch.device, int, tuple[int, ...], tuple[int, ...], int]] = set()
    for tensor in iter_kv_cache_copy_tensors(kv_caches):
        # Hybrid models can overlay layers of different kinds on one
        # allocation, so views at the same address can differ in geometry.
        key = (tensor.device, tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()), tensor.element_size())
        if key in seen_tensors:
            continue
        seen_tensors.add(key)
        cache_tensors.append(tensor)

    if not cache_tensors:
        return []

    # A paired hybrid slot exposes a contiguous main-page view and strided
    # recurrent component views of the same storage. Copying both can replay a
    # cyclic copy over already-updated source bytes. Keep the enclosing view
    # once; independent indexer key/scale planes still need their own copies.
    contiguous_regions = [
        (
            i,
            tensor.untyped_storage().data_ptr(),
            tensor.data_ptr(),
            tensor.data_ptr() + tensor.numel() * tensor.element_size(),
        )
        for i, tensor in enumerate(cache_tensors)
        if tensor.is_contiguous()
    ]
    selected = []
    for i, tensor in enumerate(cache_tensors):
        storage = tensor.untyped_storage().data_ptr()
        start = tensor.data_ptr()
        span = (
            1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))
        ) * tensor.element_size()
        end = start + span
        enclosed = any(
            storage == parent_storage
            and parent_start <= start
            and end <= parent_end
            and (parent_end - parent_start > span or parent_index < i)
            for parent_index, parent_storage, parent_start, parent_end in contiguous_regions
            if parent_index != i
        )
        if not enclosed:
            selected.append(tensor)
    cache_tensors = selected
    if not cache_tensors:
        return []

    views = []
    device = cache_tensors[0].device
    for tensor in cache_tensors:
        assert tensor.device == device
        assert tensor.shape[0] % num_blocks == 0
        # FP8 is storage here. NPU stack/index operators need byte views;
        # same-size bitcasts preserve the non-contiguous page geometry.
        if tensor.dtype == torch.float8_e4m3fn:
            tensor = tensor.view(torch.int8)
        kernel_blocks_per_block = tensor.shape[0] // num_blocks
        # Page-strided MLA views are non-contiguous, so a flat ``view`` would
        # either fail or materialize a copy. Split only dim 0 to preserve the
        # original strided storage while copying every kernel block in a page.
        blocks = torch.as_strided(
            tensor,
            size=(num_blocks, kernel_blocks_per_block, *tensor.shape[1:]),
            stride=(tensor.stride(0) * kernel_blocks_per_block, tensor.stride(0), *tensor.stride()[1:]),
            storage_offset=tensor.storage_offset(),
        )
        views.append(blocks)
    return views


@contextmanager
def defer_grouped_kv_cache_copies(
    scheduler_output: SchedulerOutput,
    kv_cache_config: KVCacheConfig | None,
    caches: Mapping[str, torch.Tensor | Sequence[torch.Tensor | None] | None] | None,
    replay_copy_tensors: Sequence[torch.Tensor] | torch.Tensor | None,
    page_views: CoWPagePlanCache | None,
) -> Iterator[None]:
    """Leave unsupported copies to the upstream runner and defer direct copies until after zeroing."""
    copies = scheduler_output.kv_cache_block_copies
    plan = None
    if (
        copies
        and caches
        and kv_cache_config is not None
        and page_views is not None
        and (replay_copy_tensors is None or len(replay_copy_tensors) == 0)
    ):
        plan = _prepare_grouped_kv_cache_copies(scheduler_output, kv_cache_config, caches, page_views, copies)
    if plan is None:
        yield
        return

    scheduler_output.kv_cache_block_copies = None
    try:
        yield
    finally:
        scheduler_output.kv_cache_block_copies = copies
    _execute_grouped_kv_cache_copies(plan)


def _execute_grouped_kv_cache_copies(
    plan: Sequence[tuple[KVBlockCopyPlan, Sequence[KVCacheBlockCopy]]],
) -> None:
    """Execute grouped CoW plans, coalescing multi-group NPU descriptors into one batch when eligible."""
    if len(plan) == 1:
        group_plan, group_copies = plan[0]
        group_plan.copy(group_copies)
        return

    first_device = plan[0][0].device
    if _can_use_swap_blocks_batch(first_device) and all(
        group_plan.device == first_device and group_plan._single_segment is not None for group_plan, _ in plan
    ):
        assert first_device is not None
        all_views: list[torch.Tensor] = []
        all_src_ptrs: list[np.ndarray] = []
        all_dst_ptrs: list[np.ndarray] = []
        all_sizes: list[np.ndarray] = []
        for group_plan, group_copies in plan:
            if not group_copies:
                continue
            segment = group_plan._single_segment
            assert segment is not None
            src_ids, dst_ids, _ = _normalize_block_copies(group_copies, group_plan.num_blocks, has_disjoint_pages=True)
            src_ptrs, dst_ptrs, sizes = _expand_segment_descriptors(segment, src_ids, dst_ids)
            all_views.extend(segment.views)
            all_src_ptrs.append(src_ptrs)
            all_dst_ptrs.append(dst_ptrs)
            all_sizes.append(sizes)
        if all_sizes:
            _submit_d2d_batch(
                first_device,
                all_views,
                np.concatenate(all_src_ptrs),
                np.concatenate(all_dst_ptrs),
                np.concatenate(all_sizes),
            )
        return

    for group_plan, group_copies in plan:
        group_plan.copy(group_copies)


def _prepare_grouped_kv_cache_copies(
    scheduler_output: SchedulerOutput,
    kv_cache_config: KVCacheConfig,
    caches: Mapping[str, torch.Tensor | Sequence[torch.Tensor | None] | None],
    page_views: CoWPagePlanCache,
    copies: Sequence[KVCacheBlockCopy],
) -> list[tuple[KVBlockCopyPlan, list[KVCacheBlockCopy]]] | None:
    sources = {copy.src_block_id for copy in copies}
    destinations = {copy.dst_block_id for copy in copies}
    num_blocks = kv_cache_config.num_blocks
    if (
        sources & destinations
        or len(destinations) != len(copies)
        or any(not 0 <= block_id < num_blocks for block_id in sources | destinations)
    ):
        return None

    cache_groups = kv_cache_config.kv_cache_groups
    # TODO: Propose preserving cache-group ownership in vLLM's CoW records
    # so the worker can select the group at the existing copy site. Once
    # supported upstream, remove the Ascend block-table lookup and runner override.
    # A normal partial-prefix CoW installs its destination in the request's
    # group-indexed block table. A reverse CoW may only preserve a cached
    # state, leaving no destination in the scheduled block tables.
    group_by_dst: dict[int, int] = {}
    for tables in chain(
        (request.block_ids for request in scheduler_output.scheduled_new_reqs),
        scheduler_output.scheduled_cached_reqs.new_block_ids,
    ):
        if tables is None:
            continue
        for group_id, block_ids in enumerate(tables):
            for block_id in destinations.intersection(block_ids):
                if group_id >= len(cache_groups) or group_by_dst.setdefault(block_id, group_id) != group_id:
                    return None
    if len(group_by_dst) != len(destinations):
        return None

    grouped: dict[int, list[KVCacheBlockCopy]] = {}
    for copy in copies:
        group_id = group_by_dst[copy.dst_block_id]
        grouped.setdefault(group_id, []).append(copy)

    plan: list[tuple[KVBlockCopyPlan, list[KVCacheBlockCopy]]] = []
    for group_id, group_copies in grouped.items():
        names = cache_groups[group_id].layer_names
        if not names or any(name not in caches for name in names):
            return None
        tensors = [caches[name] for name in names]
        signature: CoWGroupCacheKey = (
            num_blocks,
            tuple(
                (tensor.device, tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()), tensor.element_size())
                for tensor in iter_kv_cache_copy_tensors(tensors)
            ),
        )
        cached = page_views.get(group_id)
        if cached is not None and cached[0] == signature:
            plan.append((cached[1], group_copies))
            continue
        try:
            views = prepare_kv_cache_copy_pages(tensors, num_blocks)
        except (AssertionError, RuntimeError):
            return None
        group_plan = KVBlockCopyPlan(views)
        # Direct copies require non-empty, disjoint physical pages.
        if not group_plan.views or not group_plan.has_disjoint_pages:
            return None
        page_views[group_id] = (signature, group_plan)
        plan.append((group_plan, group_copies))

    return plan


def _group_tensor_strides(
    kv_cache_config: KVCacheConfig,
    layer_names: Sequence[str],
) -> list[tuple[int, int]]:
    """``(layer_stride, block_stride)`` of every tensor holding ``layer_names``."""
    return [
        (tensor.layer_stride, tensor.block_stride)
        for tensor in kv_cache_config.kv_cache_tensors
        if not set(tensor.layers).isdisjoint(layer_names)
    ]


def prepare_ascend_kernel_block_sizes(
    kv_cache_config: KVCacheConfig,
    attn_groups: list[list[AttentionGroup]],
) -> list[int]:
    """Upstream ``prepare_kernel_block_sizes`` with an alias-aware packing check.

    vLLM #57169 refuses to split a cache group whose KV tensors are
    block-outermost packed, detected as ``block_stride > layer_stride``. Ascend
    layerwise reuse aliases several layers inside one physical slot, so those
    tensors carry ``layer_stride == 0`` and trip that test although their pages
    stay dense and contiguous. The group then keeps the manager block size,
    leaving NoPE SFA addressing 256-token blocks while its backend, metadata
    builder and block table all address 128-token kernel blocks. Re-split the
    groups whose only evidence of packing is aliasing.

    Args:
        kv_cache_config: The KV cache configuration.
        attn_groups: Attention groups indexed by KV cache group id.

    Returns:
        List of kernel block sizes for each cache group.
    """
    # A QSA cache group can contain backends with different exact page sizes.
    # Pass its manager size through so each AttentionGroup can select its own.
    per_attention_groups = {
        group_id
        for group_id, groups in enumerate(attn_groups)
        if any(getattr(group.backend, "selects_kernel_blocks_per_attention_group", False) for group in groups)
    }
    shared_block_sizes = iter(
        prepare_kernel_block_sizes(
            replace(
                kv_cache_config,
                kv_cache_groups=[
                    group
                    for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
                    if group_id not in per_attention_groups
                ],
            ),
            [groups for group_id, groups in enumerate(attn_groups) if group_id not in per_attention_groups],
        )
    )
    kernel_block_sizes = []
    for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
        spec = next(iter(group.kv_cache_specs.values()), None)
        manager_block_size = group.block_size
        if group_id in per_attention_groups:
            kernel_block_sizes.append(manager_block_size)
            continue
        kernel_block_size = next(shared_block_sizes)
        strides = _group_tensor_strides(kv_cache_config, group.layer_names)
        block_outermost_packed = any(0 < layer_stride < block_stride for layer_stride, block_stride in strides)
        aliases_layers = any(layer_stride == 0 and block_stride > 0 for layer_stride, block_stride in strides)
        if (
            isinstance(spec, AttentionSpec)
            and spec.has_layer_views
            and aliases_layers
            and not block_outermost_packed
            and kernel_block_size == manager_block_size
            and group_id < len(attn_groups)
            and attn_groups[group_id]
        ):
            kernel_block_size = select_common_block_size(
                manager_block_size,
                [attn_group.backend for attn_group in attn_groups[group_id]],
                [attn_group.kv_cache_spec for attn_group in attn_groups[group_id]],
                layer_names=[attn_group.layer_names for attn_group in attn_groups[group_id]],
            )
        kernel_block_sizes.append(kernel_block_size)
    return kernel_block_sizes


def get_single_raw_mla_backing(raw_cache: object) -> torch.Tensor | None:
    """Extract one raw MLA backing from either allocator representation.

    Pure MLA allocations use a one-element tuple so generic K/V unpacking does
    not mistake the backing for a `(key, value)` pair. Hybrid/shared pools can
    instead store a bare tensor slice for an MLA layer.
    """
    if isinstance(raw_cache, torch.Tensor):
        return raw_cache
    if isinstance(raw_cache, tuple) and len(raw_cache) == 1 and isinstance(raw_cache[0], torch.Tensor):
        return raw_cache[0]
    return None


def row_major_strides(shape: Sequence[int]) -> tuple[int, ...]:
    """Return row-major strides for a shape without allocating tensor storage."""
    strides = [1] * len(shape)
    for dim in range(len(shape) - 2, -1, -1):
        strides[dim] = strides[dim + 1] * shape[dim + 1]
    return tuple(strides)


def make_page_strided_cache_view(
    raw_tensor: torch.Tensor,
    shape: Sequence[int],
    dtype: torch.dtype,
    page_size_bytes: int,
    offset_bytes: int = 0,
) -> torch.Tensor:
    """Create a first-axis page-strided view over a raw cache allocation."""
    dtype_size = get_dtype_size(dtype)
    strides = row_major_strides(tuple(shape))
    storage_offset_bytes = raw_tensor.storage_offset() * raw_tensor.element_size() + offset_bytes
    assert storage_offset_bytes % dtype_size == 0
    return torch.as_strided(
        raw_tensor.view(dtype),
        size=tuple(shape),
        stride=(page_size_bytes // dtype_size, *strides[1:]),
        storage_offset=storage_offset_bytes // dtype_size,
    )


@contextmanager
def disable_compilation(model: torch.nn.Module) -> Iterator[None]:
    """Temporarily disable compilation for all nested compiled modules."""
    # Multimodal wrappers can nest the compiled backbone below language_model.
    # Snapshot before changing flags; modules() also deduplicates shared modules.
    previous_states = [
        (module, module.do_not_compile) for module in model.modules() if hasattr(module, "do_not_compile")
    ]
    try:
        for module, _ in previous_states:
            module.do_not_compile = True
        yield
    finally:
        for module, previous in reversed(previous_states):
            module.do_not_compile = previous
