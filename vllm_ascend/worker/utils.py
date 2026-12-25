from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager

import torch
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy


def copy_kv_cache_blocks_inplace(
    kv_caches: Iterable[torch.Tensor | Sequence[torch.Tensor | None] | None],
    num_blocks: int,
    kv_cache_block_copies: Sequence[KVCacheBlockCopy],
) -> None:
    """Copy logical cache blocks safely on NPU (handles FP8, aliases, and overlaps).

    Upstream's non-CUDA branch runs ``blocks[dst] = blocks[src]`` directly without
    bitcasting FP8 tensors, deduplicating enclosed component views, or staging
    overlapping/chained copies. Keep this minimal NPU-safe path until upstream
    supports these cases on non-CUDA devices.
    """
    if not kv_cache_block_copies:
        return

    source_ids = {copy.src_block_id for copy in kv_cache_block_copies}
    destination_ids = {copy.dst_block_id for copy in kv_cache_block_copies}
    independent_copies = source_ids.isdisjoint(destination_ids) and all(
        0 <= block_id < num_blocks for block_id in source_ids | destination_ids
    )
    for blocks in _prepare_kv_cache_copy_pages(kv_caches, num_blocks):
        if independent_copies:
            page_span = 1 + sum((size - 1) * stride for size, stride in zip(blocks.shape[1:], blocks.stride()[1:]))
            if page_span <= blocks.stride(0):
                for copy in kv_cache_block_copies:
                    blocks[copy.dst_block_id].copy_(blocks[copy.src_block_id])
                continue
        source_blocks = torch.stack([blocks[copy.src_block_id] for copy in kv_cache_block_copies])
        for index, copy in enumerate(kv_cache_block_copies):
            blocks[copy.dst_block_id].copy_(source_blocks[index])


def _iter_kv_cache_copy_tensors(
    kv_caches: Iterable[torch.Tensor | Sequence[torch.Tensor | None] | None],
) -> Iterator[torch.Tensor]:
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


def _prepare_kv_cache_copy_pages(
    kv_caches: Iterable[torch.Tensor | Sequence[torch.Tensor | None] | None],
    num_blocks: int,
) -> list[torch.Tensor]:
    cache_tensors: list[torch.Tensor] = []
    seen_tensors: set[tuple[torch.device, int, tuple[int, ...], tuple[int, ...], int]] = set()
    for tensor in _iter_kv_cache_copy_tensors(kv_caches):
        key = (tensor.device, tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()), tensor.element_size())
        if key in seen_tensors:
            continue
        seen_tensors.add(key)
        cache_tensors.append(tensor)

    if not cache_tensors:
        return []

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

    views = []
    for tensor in selected:
        assert tensor.shape[0] % num_blocks == 0
        # FP8 is storage here; NPU stack/index operators require byte views.
        if tensor.dtype == torch.float8_e4m3fn:
            tensor = tensor.view(torch.int8)
        kernel_blocks_per_block = tensor.shape[0] // num_blocks
        views.append(
            torch.as_strided(
                tensor,
                size=(num_blocks, kernel_blocks_per_block, *tensor.shape[1:]),
                stride=(tensor.stride(0) * kernel_blocks_per_block, tensor.stride(0), *tensor.stride()[1:]),
                storage_offset=tensor.storage_offset(),
            )
        )
    return views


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
