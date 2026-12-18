from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache
from itertools import chain, product

import torch
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    EncoderOnlyAttentionSpec,
    KVCacheConfig,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.worker.utils import (
    AttentionGroup,
    prepare_kernel_block_sizes,
    select_common_block_size,
)

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.batch_memcpy import batch_memcpy_kernel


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

    source_ids = {copy.src_block_id for copy in kv_cache_block_copies}
    destination_ids = {copy.dst_block_id for copy in kv_cache_block_copies}
    independent_copies = source_ids.isdisjoint(destination_ids) and all(
        0 <= block_id < num_blocks for block_id in source_ids | destination_ids
    )
    for blocks in prepare_kv_cache_copy_pages(kv_caches, num_blocks):
        if independent_copies:
            # The strided view may have holes within the page. Check its
            # entire address span before reading directly from any source.
            page_span = 1 + sum((size - 1) * stride for size, stride in zip(blocks.shape[1:], blocks.stride()[1:]))
            if page_span <= blocks.stride(0):
                _copy_disjoint_kv_pages(blocks, kv_cache_block_copies)
                continue
        source_blocks = torch.stack([blocks[copy.src_block_id] for copy in kv_cache_block_copies])
        for index, copy in enumerate(kv_cache_block_copies):
            blocks[copy.dst_block_id].copy_(source_blocks[index])


@lru_cache(maxsize=32)
def _kv_page_byte_segments(
    shape: tuple[int, ...],
    strides: tuple[int, ...],
    page_stride: int,
    element_size: int,
) -> tuple[tuple[int, ...], int] | None:
    # Source and destination have identical strides. A permutation of dense
    # dimensions can be copied in physical order. For sparse layouts only
    # copy the occupied contiguous spans, preserving padding and aliases.
    if any(size == 0 for size in shape) or page_stride <= 0:
        return None
    axes = sorted((stride, size) for size, stride in zip(shape, strides, strict=True) if size > 1)
    contiguous = span = segments = 1
    sparse_axes = []
    for stride, size in axes:
        if stride < span:
            return None
        if stride == contiguous and segments == 1:
            contiguous *= size
        else:
            segments *= size
            if segments > 32:
                return None
            sparse_axes.append(range(0, size * stride, stride))
        span += (size - 1) * stride
    if span > page_stride:
        return None
    return tuple(sum(offsets) * element_size for offsets in product(*sparse_axes)), contiguous * element_size


def _copy_disjoint_kv_pages(blocks: torch.Tensor, copies: Sequence[KVCacheBlockCopy]) -> None:
    if (
        len(copies) >= 2
        and blocks.device.type == "npu"
        and get_current_hardware_profile().supports(HardwareCapability.TRITON_BATCH_MEMCPY)
        and len({copy.dst_block_id for copy in copies}) == len(copies)
    ):
        element_size = blocks.element_size()
        stride_bytes = blocks.stride(0) * element_size
        layout = _kv_page_byte_segments(tuple(blocks.shape[1:]), blocks.stride()[1:], blocks.stride(0), element_size)
        if layout is not None:
            offsets, size = layout
            count = len(copies) * len(offsets)
            if count <= 65535:
                base = blocks.data_ptr()
                descriptors = torch.tensor(
                    [
                        [base + copy.src_block_id * stride_bytes + offset for copy in copies for offset in offsets],
                        [base + copy.dst_block_id * stride_bytes + offset for copy in copies for offset in offsets],
                        [size] * count,
                    ],
                    dtype=torch.int64,
                    device="cpu",
                    pin_memory=True,
                ).to(device=blocks.device, non_blocking=True)
                src, dst, sizes = descriptors.unbind(0)
                batch_memcpy_kernel[(count,)](src, dst, sizes, BLOCK_SIZE=8192)
                return
    for copy in copies:
        blocks[copy.dst_block_id].copy_(blocks[copy.src_block_id])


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


def _batch_page_views(views, copies):
    """Submit one asynchronous descriptor buffer for independent view spans."""
    if not views or not copies or views[0].device.type != "npu":
        return False
    if not get_current_hardware_profile().supports(HardwareCapability.TRITON_BATCH_MEMCPY):
        return False
    return _submit_page_plan([(views, copies)], views[0].device)


@lru_cache(maxsize=32)
def _span_arrays(signature):
    import numpy as np

    entries = []
    for ptr, shape, strides, width in signature:
        layout = _kv_page_byte_segments(shape, strides[1:], strides[0], width)
        if layout is None:
            return None
        offsets, size = layout
        entries.extend((ptr + offset, strides[0] * width, size) for offset in offsets)
    return np.array(entries, dtype=np.int64).T.copy()


def _plan_arrays(plan, device):
    import numpy as np

    blocks = []
    count = 0
    for views, copies in plan:
        if not views or not copies or any(v.device != device for v in views):
            return None
        spec = _span_arrays(
            tuple((v.data_ptr(), tuple(v.shape[1:]), tuple(v.stride()), v.element_size()) for v in views)
        )
        if spec is None:
            return None
        count += spec.shape[1] * len(copies)
        if count > 65535:
            return None
        blocks.append((spec, copies))
    if not count:
        return None
    result = np.empty((3, count), dtype=np.int64)
    start = 0
    for (base, stride, size), copies in blocks:
        end = start + len(copies) * len(base)
        ids = np.array([(c.src_block_id, c.dst_block_id) for c in copies], dtype=np.int64)
        addresses = result[:2, start:end].reshape(2, len(copies), len(base))
        np.multiply(ids.T[:, :, None], stride, out=addresses)
        addresses += base
        result[2, start:end].reshape(-1, len(base))[:] = size
        start = end
    # Disjoint writes sorted by address have monotonic ends. Only the
    # last write starting before each source end needs to be checked.
    src, dst, size = result
    idx = dst.argsort()
    begin = dst[idx]
    end = begin + size[idx]
    if (begin[1:] < end[:-1]).any():
        return None
    k = begin.searchsorted(src + size, side="left")
    if ((k > 0) & (end[k - 1] > src)).any():
        return None
    return result


def _submit_page_plan(plan, device):
    array = _plan_arrays(plan, device)
    if array is None:
        return False
    desc = torch.from_numpy(array).pin_memory()
    x, y, lengths = desc.to(device, non_blocking=True).unbind(0)
    batch_memcpy_kernel[(array.shape[1],)](x, y, lengths, BLOCK_SIZE=8192)
    return True


@contextmanager
def defer_grouped_kv_cache_copies(
    scheduler_output: SchedulerOutput,
    kv_cache_config: KVCacheConfig | None,
    caches: Mapping[str, torch.Tensor | Sequence[torch.Tensor | None] | None] | None,
    replay_copy_tensors: Sequence[torch.Tensor] | torch.Tensor | None,
    page_views: dict[int, tuple[tuple[int, ...], list[torch.Tensor]]] | None,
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
    # Distinct group owners may still share physical storage. Check every
    # destination byte span against all sources and writes before submission.
    if (
        len(plan) > 1
        and plan[0][0][0].device.type == "npu"
        and get_current_hardware_profile().supports(HardwareCapability.TRITON_BATCH_MEMCPY)
        and _submit_page_plan(plan, plan[0][0][0].device)
    ):
        return
    for pages, group_copies in plan:
        if _batch_page_views(pages, group_copies):
            continue
        for view in pages:
            _copy_disjoint_kv_pages(view, group_copies)


def _prepare_grouped_kv_cache_copies(
    scheduler_output: SchedulerOutput,
    kv_cache_config: KVCacheConfig,
    caches: Mapping[str, torch.Tensor | Sequence[torch.Tensor | None] | None],
    page_views: dict[int, tuple[tuple[int, ...], list[torch.Tensor]]],
    copies: Sequence[KVCacheBlockCopy],
) -> list[tuple[list[torch.Tensor], list[KVCacheBlockCopy]]] | None:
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
    # Reverse copies preserve a block hash rather than installing the new
    # block in the request table. Resolve those pages from the retained hash.
    sources_by_dst = {c.dst_block_id: c.src_block_id for c in copies}
    for src, dst, owner in getattr(scheduler_output, "_ascend_cow_owners", ()):
        if dst not in destinations or not 0 <= owner < len(cache_groups):
            return None
        if sources_by_dst.get(dst) != src:
            return None
        if group_by_dst.setdefault(dst, owner) != owner:
            return None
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

    plan = []
    for group_id, group_copies in grouped.items():
        names = cache_groups[group_id].layer_names
        if not names or any(name not in caches for name in names):
            return None
        tensors = [caches[name] for name in names]
        pointers = tuple(tensor.data_ptr() for tensor in iter_kv_cache_copy_tensors(tensors))
        cached = page_views.get(group_id)
        if cached is not None and cached[0] == pointers:
            plan.append((cached[1], group_copies))
            continue
        try:
            views = prepare_kv_cache_copy_pages(tensors, num_blocks)
        except (AssertionError, RuntimeError):
            return None
        # Direct copies require disjoint physical pages.
        if not views or any(
            1 + sum((size - 1) * stride for size, stride in zip(view.shape[1:], view.stride()[1:])) > view.stride(0)
            for view in views
        ):
            return None
        page_views[group_id] = (pointers, views)
        plan.append((views, group_copies))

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
        spec = group.kv_cache_spec
        if isinstance(spec, UniformTypeKVCacheSpecs):
            spec = next(iter(spec.kv_cache_specs.values()))
        if isinstance(spec, EncoderOnlyAttentionSpec):
            continue
        manager_block_size = group.kv_cache_spec.block_size
        if group_id in per_attention_groups:
            kernel_block_sizes.append(manager_block_size)
            continue
        kernel_block_size = next(shared_block_sizes)
        strides = _group_tensor_strides(kv_cache_config, group.layer_names)
        block_outermost_packed = any(0 < layer_stride < block_stride for layer_stride, block_stride in strides)
        aliases_layers = any(layer_stride == 0 and block_stride > 0 for layer_stride, block_stride in strides)
        if (
            spec.has_layer_views
            and isinstance(spec, AttentionSpec)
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
