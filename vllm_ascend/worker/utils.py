from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from itertools import chain

import torch
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
)
from vllm.v1.worker.utils import (
    AttentionGroup,
    prepare_kernel_block_sizes,
    select_common_block_size,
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


def _copy_disjoint_kv_pages(blocks: torch.Tensor, copies: Sequence[KVCacheBlockCopy]) -> None:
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


def _cow_request_blocks(request):
    # On newer requests block_ids lazily converts packed_block_ids to lists.
    if hasattr(request, "packed_block_ids"):
        return request.packed_block_ids
    return getattr(request, "block_ids", None)


def capture_prefill_tails(output: SchedulerOutput, config: KVCacheConfig) -> dict[tuple[str, int], dict[int, int]]:
    """Keep only live mid-block Mamba states from newly admitted prefill chunks."""
    if not config.kv_cache_groups or any(config.block_pool_ids):
        return {}
    groups = []
    for gid, group in enumerate(config.kv_cache_groups):
        if group.manager_cls is not MambaManager:
            continue
        params = group.manager_config.params
        if isinstance(params, MambaManager.Params) and params.enable_prefix_caching:
            groups.append((gid, group.block_size, params.num_speculative_blocks))
    tails: dict[tuple[str, int], dict[int, int]] = {}
    if not groups:
        return tails
    for request in output.scheduled_new_reqs:
        rid = request.req_id
        grant = output.num_scheduled_tokens.get(rid, 0)
        end = request.num_computed_tokens + grant
        if grant <= 0 or end >= request.prompt_len or output.scheduled_spec_decode_tokens.get(rid):
            continue
        tables = _cow_request_blocks(request)
        if tables is None or len(tables) != len(config.kv_cache_groups):
            continue
        by_source: dict[int, int] = {}
        for gid, size, scratch in groups:
            # A chunk writes its last token's state. The rightmost entries
            # after this column are speculative scratch, not running state.
            col, offset = divmod(end, size)
            if not offset or len(tables[gid]) != col + 1 + scratch:
                continue
            block = tables[gid][col]
            if 0 < block < config.num_blocks:
                if block in by_source:
                    return {}
                by_source[block] = gid
        if by_source:
            tails[rid, end] = by_source
    return tails


def _running_cow_sources(
    output: SchedulerOutput,
    tails: dict[tuple[str, int], dict[int, int]],
) -> dict[int, int]:
    """Only a continuing request at the exact preceding boundary can attest its source."""
    excluded = output.finished_req_ids.union(output.preempted_req_ids or ())
    excluded.update(r.req_id for r in output.scheduled_new_reqs)
    cached = output.scheduled_cached_reqs
    if not (len(cached.req_ids) == len(cached.num_computed_tokens) == len(cached.num_output_tokens)):
        return {}
    owners: dict[int, int] = {}
    for rid, computed, generated in zip(cached.req_ids, cached.num_computed_tokens, cached.num_output_tokens):
        if rid in excluded or generated or output.num_scheduled_tokens.get(rid, 0) <= 0:
            continue
        for block, gid in tails.get((rid, computed), {}).items():
            if block in owners:
                return {}
            owners[block] = gid
    return owners


@contextmanager
def defer_grouped_kv_cache_copies(
    scheduler_output: SchedulerOutput,
    kv_cache_config: KVCacheConfig | None,
    caches: Mapping[str, torch.Tensor | Sequence[torch.Tensor | None] | None] | None,
    replay_copy_tensors: Sequence[torch.Tensor] | torch.Tensor | None,
    page_views: dict[int, tuple[tuple[int, ...], list[torch.Tensor]]] | None,
    flat_caches: Sequence[torch.Tensor] | None = None,
    prefill_tails: dict[tuple[str, int], dict[int, int]] | None = None,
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
        plan = _prepare_grouped_kv_cache_copies(
            scheduler_output, kv_cache_config, caches, page_views, copies, flat_caches, prefill_tails
        )
    if plan is None:
        yield
        return

    scheduler_output.kv_cache_block_copies = None
    try:
        yield
    finally:
        scheduler_output.kv_cache_block_copies = copies
    for pages, group_copies in plan:
        for view in pages:
            _copy_disjoint_kv_pages(view, group_copies)


def _prepare_grouped_kv_cache_copies(
    scheduler_output: SchedulerOutput,
    kv_cache_config: KVCacheConfig,
    caches: Mapping[str, torch.Tensor | Sequence[torch.Tensor | None] | None],
    page_views: dict[int, tuple[tuple[int, ...], list[torch.Tensor]]],
    copies: Sequence[KVCacheBlockCopy],
    flat_caches: Sequence[torch.Tensor] | None = None,
    prefill_tails: dict[tuple[str, int], dict[int, int]] | None = None,
) -> list[tuple[list[torch.Tensor], list[KVCacheBlockCopy]]] | None:
    sources = {copy.src_block_id for copy in copies}
    destinations = {copy.dst_block_id for copy in copies}
    num_blocks = kv_cache_config.num_blocks
    if (
        sources & destinations
        or any(getattr(kv_cache_config, "block_pool_ids", ()))
        or len(destinations) != len(copies)
        or any(not 0 <= block_id < num_blocks for block_id in sources | destinations)
    ):
        return None

    cache_groups = kv_cache_config.kv_cache_groups
    # TODO(vllm-project/vllm#73595): Once upstream carries the group ID
    # through to the copy site, drop the table lookup, one-step prefill
    # tracking and runner override.
    # A normal partial-prefix CoW installs its destination in the request's
    # group-indexed block table. A reverse CoW may only preserve a cached
    # state, leaving no destination in the scheduled block tables.
    by_source = _running_cow_sources(scheduler_output, prefill_tails) if prefill_tails else {}
    group_by_dst: dict[int, int] = {}
    if by_source and not destinations.isdisjoint(by_source):
        return None
    observed = destinations | by_source.keys() if by_source else destinations
    for tables in chain(
        (_cow_request_blocks(request) for request in scheduler_output.scheduled_new_reqs),
        scheduler_output.scheduled_cached_reqs.new_block_ids,
    ):
        if tables is None:
            continue
        for group_id, block_ids in enumerate(tables):
            for block_id in observed.intersection(block_ids):
                if group_id >= len(cache_groups) or by_source.get(block_id, group_id) != group_id:
                    return None
                if block_id in destinations and group_by_dst.setdefault(block_id, group_id) != group_id:
                    return None

    # Source-derived owners still require the full mixed-plan layout proof,
    # even if every previously unknown destination has now been resolved.
    mixed = len(group_by_dst) != len(destinations)
    if mixed and not flat_caches:
        return None
    if by_source:
        for copy in copies:
            owner = by_source.get(copy.src_block_id)
            if owner is not None and group_by_dst.setdefault(copy.dst_block_id, owner) != owner:
                return None
    if not group_by_dst:
        return None

    grouped: dict[int, list[KVCacheBlockCopy]] = {}
    for copy in copies:
        owner = group_by_dst.get(copy.dst_block_id)
        if owner is not None:
            grouped.setdefault(owner, []).append(copy)

    plan = []
    for group_id, group_copies in grouped.items():
        names = cache_groups[group_id].layer_names
        if not names or any(name not in caches for name in names):
            return None
        tensors = [caches[name] for name in names]
        # A mixed plan needs fresh shapes and strides. Skip the pointer-only
        # lookup entirely instead of querying a temporary empty cache.
        if not mixed:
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
        if not mixed:
            page_views[group_id] = (pointers, views)
        plan.append((views, group_copies))

    if not mixed:
        return plan

    assert flat_caches is not None
    try:
        full = prepare_kv_cache_copy_pages(flat_caches, num_blocks)
    except (AssertionError, RuntimeError):
        return None
    # Group views hidden by a dense full-page view can increase copy calls.
    # Unknown destinations use the same full pages in either plan.
    if sum(len(pages) * len(items) for pages, items in plan) > len(full) * len(group_by_dst):
        return None
    if not _can_split_kv_copy_pages(full, (view for pages, _ in plan for view in pages)):
        return None

    # Preserve order across runs, including reverse CoWs whose destinations
    # are absent from the request tables. Unresolved copies keep all pages.
    by_dst = {copy.dst_block_id: pages for pages, items in plan for copy in items}
    runs: list[tuple[list[torch.Tensor], list[KVCacheBlockCopy]]] = []
    for copy in copies:
        pages = by_dst.get(copy.dst_block_id, full)
        if not runs or runs[-1][0] is not pages:
            runs.append((pages, []))
        runs[-1][1].append(copy)
    return runs


def _can_split_kv_copy_pages(full: list[torch.Tensor], selected: Iterable[torch.Tensor]) -> bool:
    """Prove page independence across the grouped and fallback views."""
    if not full:
        return False

    def bounds(view: torch.Tensor) -> tuple[int, int, int]:
        start = view.data_ptr()
        size = view.element_size()
        pitch = view.stride(0) * size
        if view.is_contiguous() and view.shape[0] > 1 and view.numel():
            return start, start + pitch, pitch
        # A grouped subview can be hidden by a dense enclosing fallback
        # page. Reject internal aliasing before issuing copy_ into it.
        span = 1
        for stride, n in sorted(zip(view.stride()[1:], view.shape[1:])):
            if not n or (n > 1 and stride < span):
                return start, start, pitch
            span += (n - 1) * stride
        return start, start + span * size, pitch

    # Within each cluster of overlapping allocations, require a common pitch
    # and fit every first page inside one pitch from the leftmost start.
    last = full[0].shape[0] - 1
    regions = [bounds(view) for view in full]
    left = step = end = 0
    for lo, hi, pitch in sorted(regions):
        if lo >= end:
            left, step = lo, pitch
        if pitch != step or not lo < hi <= left + step:
            return False
        end = max(end, hi + last * step)

    # A strided enclosing view can contain holes.
    parents = [region for region, view in zip(regions, full) if view.is_contiguous()]
    exact = {(view.data_ptr(), view.shape, view.stride(), view.element_size()) for view in full}
    for view in selected:
        if view.device != full[0].device:
            return False
        if (view.data_ptr(), view.shape, view.stride(), view.element_size()) in exact:
            continue
        lo, hi, pitch = bounds(view)
        if not any(
            pitch == parent_pitch and parent_lo <= lo < hi <= parent_hi
            for parent_lo, parent_hi, parent_pitch in parents
        ):
            return False
    return True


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
