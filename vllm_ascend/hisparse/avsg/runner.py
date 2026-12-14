"""Publish this layer's C8 rows before TP peers read the shared Host KV."""

from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.distributed as dist
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import get_tp_group
from vllm.v1.attention.backend import max_decode_query_len

from vllm_ascend.attention.utils import PreprocessType

from . import kv
from .lifecycle import update_plan_rows


@dataclass(eq=False)
class DirectRuntime:
    row_epochs: torch.Tensor
    groups: dict = field(default_factory=dict)
    owners: tuple = ()
    epoch: int = 0


# Match packs token positions into 24 bits and tiles at most 2048 selections.
MAX_PACKED_TOKENS = (1 << 24) - 1
MAX_MATCH_TOPK = 2048


@dataclass(eq=False)
class DirectLayer:
    index_group: object
    is_group_leader: bool
    max_num_reqs: int
    region_stride: int
    row_width: int
    kv_dtype: torch.dtype

    def __post_init__(self):
        self.unbind_cache()

    def bind_hot_cache(self, raw_tensor, *, block_table, **layout):
        from vllm.v1.hisparse.runtime import PagedCacheView

        self.hot = PagedCacheView.bind(
            raw_tensor,
            dtype=self.kv_dtype,
            row_width=self.row_width,
            **layout,
        ).cache
        self.hot_block_table = block_table
        self.drop_device_views()

    def bind_source_cache(self, source, *, registered_host_pool):
        if (
            source.device.type != "cpu"
            or source.dtype != self.kv_dtype
            or source.shape[-1] != self.row_width
            or not source.is_contiguous()
        ):
            raise ValueError("AVSG requires a dense packed Host source")
        self.avsg_host_rows = source.view(-1, self.row_width)
        self.drop_device_views()

    def drop_device_views(self):
        self.source = self.empty_src = self.empty_dst = None
        self.registration = self.marker = self.group = self.tp = None

    def unbind_cache(self):
        self.drop_device_views()
        self.hot = None
        self.hot_block_table = None
        self.runtime = self.request_state_indices = None
        self.host_pool = self.avsg_host_rows = self.source_block_table = self.mirror_slot_mapping = None


def configure_direct(handles, impls, config):
    max_queries = max_decode_query_len(config)
    spec = config.speculative_config
    if not 1 <= max_queries <= 4 or (spec is not None and spec.method != "mtp"):
        raise ValueError("AVSG requires decode or native MTP with at most four queries")
    compilation = config.compilation_config
    if not config.model_config.enforce_eager and compilation.cudagraph_mode not in (
        CUDAGraphMode.NONE,
        CUDAGraphMode.FULL_DECODE_ONLY,
    ):
        raise ValueError("AVSG requires separate eager recompute and decode graphs")
    geometry = {}
    for h, impl in zip(handles, impls, strict=True):
        hot = h.hot
        page = hot.size(1)
        if (
            not impl.enable_sparse_sfa_c8
            or impl.preprocess_type != PreprocessType.PROLOG_V3
            or impl.pcp_enabled
            or h.kv_dtype != torch.int8
            or (
                config.parallel_config.tensor_parallel_size > 1
                and (h.host_pool is None or h.host_pool.shared_region is None)
            )
            or not 0 < impl.topk <= MAX_MATCH_TOPK
            or h.region_stride < max_queries * impl.topk
            or h.region_stride % page
            or h.region_stride & (h.region_stride - 1)
            or h.source_block_table.size(1) * page > MAX_PACKED_TOKENS
        ):
            raise ValueError("Unsupported AVSG Host/TopK layout")
        if not hot.is_contiguous():
            raise ValueError("AVSG paged attention requires contiguous Hot pages")
        table = h.hot_block_table
        if (
            table is None
            or table.ndim != 2
            or table.size(0) < h.max_num_reqs
            or table.size(1) != h.region_stride // page
            or not table.is_contiguous()
            or table.dtype != torch.int32
            or table.device != hot.device
        ):
            raise ValueError("AVSG requires a dense native Hot table with one column per assigned page")
        layout = (table.data_ptr(), table.shape, table.stride(), hot.shape, hot.stride())
        if geometry.setdefault(id(h.index_group), layout) != layout:
            raise ValueError("Layers sharing an AVSG Plan require the same native Hot table and page geometry")
    first = handles[0]
    runtime = DirectRuntime(first.hot_block_table.new_zeros((first.max_num_reqs,)))
    for h in handles:
        h.runtime = runtime
        h.drop_device_views()
        h.avsg_max_queries = max_queries
    return runtime


def validate_batch(handle, meta):
    if meta is None:
        raise ValueError("AVSG decode requires attention metadata")
    prefill = meta.num_actual_tokens > meta.num_decode_tokens
    if (
        not 0 < meta.num_reqs <= handle.max_num_reqs
        or not 0 <= meta.num_prefills <= meta.num_reqs
        or bool(meta.num_prefills) != prefill
        or not 0 <= meta.num_decode_tokens <= meta.num_actual_tokens
        or meta.num_actual_tokens <= 0
        or meta.max_query_len <= 0
        or (not prefill and meta.max_query_len > handle.avsg_max_queries)
    ):
        raise ValueError(
            f"AVSG decode received inconsistent batch metadata: prefills={meta.num_prefills}, "
            f"requests={meta.num_reqs}/{handle.max_num_reqs}, "
            f"query_len={meta.max_query_len}/{handle.avsg_max_queries}, "
            f"decode_tokens={meta.num_decode_tokens}, actual_tokens={meta.num_actual_tokens}"
        )


def prepare_query_inputs(cache, meta, qends, lengths, state_map, rows):
    # One model forward can share the native query coordinates across its
    # indexer groups. A draft forward has its own context and updated lengths.
    key = (qends, lengths, state_map, meta.req_id_per_token, rows, meta.num_actual_tokens)
    if cache is not None and key in cache:
        return cache[key]
    n = qends.numel()
    length = lengths[:n].reshape(n).int()
    state = state_map[:n]
    # Native ends are per request. Eager draft may supply fewer TopK rows
    # than the captured target shape; graph padding also has no live state.
    ends = qends.int().clamp_max(min(rows, meta.num_actual_tokens))
    end = torch.where((state >= 0) & (length > 0), ends, 0).amax()
    ends = torch.minimum(ends, end)
    owner = meta.req_id_per_token[:rows].long().clamp(0, ends.numel() - 1)
    positions = torch.arange(rows, device=ends.device)
    live = (positions < end) & (state[owner] >= 0) & (length[owner] > 0)
    first = length - torch.diff(ends, prepend=ends.new_zeros(1))
    active = (state >= 0) & (length > first)
    causal = length[owner] - ends[owner] + positions + 1
    padded = positions >= torch.where(active, ends, 0).amax()
    result = torch.where(active, length, 0), state, ends, live, first, padded, causal
    if cache is not None:
        cache[key] = result
    return result


def set_owners(runtime, request_ids):
    ids = tuple(request_ids or ())
    if ids and ids == runtime.owners:
        return
    runtime.epoch += 1
    shared = min(len(ids), len(runtime.owners), runtime.row_epochs.numel())
    for row in range(shared):
        if runtime.owners[row] != ids[row]:
            runtime.row_epochs[row].fill_(runtime.epoch)
    if shared < runtime.row_epochs.numel():
        runtime.row_epochs[shared:].fill_(runtime.epoch)
    runtime.owners = ids


def bind(layer):
    if layer.source is not None:
        return layer
    runtime = layer.runtime
    key = id(layer.index_group)
    if key not in runtime.groups:
        assert layer.is_group_leader
        torch.ops.load_library(str(Path(__file__).with_name("avsg_pair.so")))
        runtime.groups[key] = kv.AVSGPlanGroup(layer)
    group = runtime.groups[key]
    registration = layer.host_pool.registered._hisparse_registration
    source = kv.mapped_source(layer.avsg_host_rows, registration, group.page_size)
    if (
        source.device != layer.hot.device
        or source.dtype != layer.hot.dtype
        or source.shape[1:] != layer.hot.shape[1:]
        or not layer.hot.is_contiguous()
    ):
        raise ValueError("AVSG hot cache must contain matching dense pages on this rank")
    layer.tp = get_tp_group()
    layer.writer = layer.tp.rank_in_group == 0
    layer.marker = group.table.new_zeros(1) if layer.tp.world_size > 1 else None
    layer.registration = registration
    layer.group = group
    layer.empty_src, layer.empty_dst = source[:, :, :0], layer.hot[:, :, :0]
    layer.source = source
    return layer


def write_target(impl, meta, rows, *, layout_cache=None):
    handle = impl.avsg_layer
    validate_batch(handle, meta)
    bind(handle)
    slots = handle.mirror_slot_mapping
    destination = handle.source if handle.writer else handle.hot[:1]
    if layout_cache is not None:
        key = (
            handle.writer,
            slots,
            handle.request_state_indices,
            meta.req_id_per_token,
            meta.query_start_loc,
            meta.num_reqs,
            meta.num_actual_tokens,
            rows,
            handle.group.page_size,
        )
        if key in layout_cache:
            return destination, layout_cache[key]
    slots = slots[:rows]
    if handle.writer:
        owner = meta.req_id_per_token[: slots.numel()].long().clamp(0, meta.num_reqs - 1)
        live = (
            torch.arange(slots.numel(), device=slots.device)
            < meta.query_start_loc[-1:].clamp_max(meta.num_actual_tokens)
        ) & (handle.request_state_indices[owner] >= 0)
        mapping = torch.where(live & (slots >= handle.group.page_size), slots, -1)
    else:
        mapping = torch.full_like(slots, -1)
    if layout_cache is not None:
        layout_cache[key] = mapping
    return destination, mapping


def attention_hot_lengths(selected, length, ends, capacity):
    last_slot = selected.flatten(1).amax(dim=1)
    positions = torch.arange(last_slot.numel(), device=ends.device)
    starts = torch.cat((ends.new_zeros(1), ends[:-1]))
    inside = (positions >= starts[:, None]) & (positions < ends[:, None])
    required = torch.where(inside, last_slot, -1).amax(dim=1) + 1
    effective = torch.maximum(length.clamp_max(capacity), required)
    return torch.where((ends > starts) & (length > 0), effective.clamp_min(1), capacity)


def run(impl, q, rope, topk, meta, qends, lengths, *, layout_cache=None):
    rt = bind(impl.avsg_layer)
    group = rt.group
    # Enqueue after this layer's Prolog, before the first peer Host read.
    if rt.marker is not None:
        dist.all_reduce(rt.marker, group=rt.tp.device_group)
    if meta.num_prefills:
        # FULL_DECODE_ONLY keeps this branch eager. These requests bypass Match,
        # so their next decode must not reuse tags for overwritten positions.
        if rt.is_group_leader:
            group.state[: meta.num_reqs].fill_(-1)
        return impl._attention_host_pages(q, rope, rt.source, topk, meta, qends, lengths)
    if rt.is_group_leader:
        n = qends.numel()
        tokens = min(q.shape[0], topk.shape[0])
        source = rt.source_block_table[:n]
        length, state, ends, live, first, padded, causal_end = prepare_query_inputs(
            layout_cache, meta, qends, lengths, rt.request_state_indices, tokens
        )
        update_plan_rows(group, source, state, rt.runtime.row_epochs[:n], first)
        logical = topk[:tokens].reshape(tokens, -1).int()
        valid = live[:, None] & (logical >= 0) & (logical < causal_end[:, None])
        selected, pairs, count = group.plan(torch.where(valid, logical, -1).unsqueeze(1), source, length, ends, padded)
        if tokens < q.shape[0]:
            selected = torch.nn.functional.pad(selected, (0, 0, 0, 0, 0, q.shape[0] - tokens), value=-1)
        capacity = group.table.size(1) * group.page_size
        group.hot_lengths[:n].copy_(attention_hot_lengths(selected, length, ends, capacity))
        group.step = selected, ends, pairs, count
    selected, ends, pairs, count = group.step
    torch.ops.custom.npu_avsg_copy(rt.empty_dst, rt.hot, rt.empty_src, rt.source, ends, pairs, count)
    return impl._attention_hot_pages(q, rope, rt.hot, selected, meta, ends, group)
