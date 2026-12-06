"""Publish this layer's C8 rows before TP peers read the shared Host KV."""
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
from .kv import AVSGPlanGroup, ReceivedKV
from .lifecycle import update_plan_rows
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.attention.backend import max_decode_query_len
from vllm.distributed.parallel_state import get_tp_group
from vllm_ascend.attention.utils import PreprocessType

class DirectRuntime:
    def __init__(self):
        self.groups = {}
        self.layers = {}
        self.owners = ()
        self.epoch = 0
        self.row_epochs = None

    def clear(self):
        self.layers.clear()
        self.groups.clear()
        self.row_epochs = None
        self.owners = ()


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
    device: torch.device
    host_pool: object = None
    avsg_host_rows: torch.Tensor | None = None
    source_block_table: torch.Tensor | None = None
    host_slots: torch.Tensor | None = None
    request_state_indices: torch.Tensor | None = None

    runtime: DirectRuntime | None = None
    avsg_epoch: torch.Tensor | None = None

    def allocate_hot(self, page):
        return allocate_hot(self.max_num_reqs, self.region_stride, page, self.row_width, self.kv_dtype, self.device)

    def unbind_cache(self):
        self.runtime = self.avsg_epoch = self.request_state_indices = None
        self.host_pool = self.avsg_host_rows = self.source_block_table = self.host_slots = None


def allocate_hot(capacity, tokens, page_size, row_width, dtype, device):
    if min(capacity, tokens, page_size, row_width) <= 0 or tokens % page_size:
        raise ValueError("AVSG hot slots require whole positive pages")
    pages = 1 + capacity * (tokens // page_size)
    return torch.empty((pages, page_size, row_width), dtype=dtype, device=device)


def configure_direct(handles, impls, config):
    runtime = DirectRuntime()
    max_queries = max_decode_query_len(config)
    spec = config.speculative_config
    if not 1 <= max_queries <= 4 or (spec is not None and spec.method != "mtp"):
        raise ValueError("AVSG requires decode or native MTP with at most four queries")
    compilation = config.compilation_config
    if (not config.model_config.enforce_eager and compilation.cudagraph_mode
            not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY)):
        raise ValueError("AVSG requires separate eager recompute and decode graphs")
    for h, impl in zip(handles, impls, strict=True):
        rt = h
        hot = impl.avsg_hot
        page = hot.size(1)
        if (not impl.enable_sparse_sfa_c8 or impl.preprocess_type != PreprocessType.PROLOG_V3
                or impl.pcp_enabled or rt.kv_dtype != torch.int8
                or (config.parallel_config.tensor_parallel_size > 1 and rt.host_pool.shared_region is None)
                or not 0 < impl.topk <= MAX_MATCH_TOPK
                or rt.region_stride < max_queries * impl.topk or rt.region_stride & (rt.region_stride - 1)
                or h.source_block_table.size(1) * page > MAX_PACKED_TOKENS):
            raise ValueError("Unsupported AVSG Host/TopK layout")
    for h in handles:
        rt = h
        h.runtime = runtime
        h.avsg_max_queries = max_queries
        if rt.is_group_leader:
            rt.avsg_epoch = h.source_block_table.new_zeros(())
    return runtime


def validate_batch(handle, meta):
    if meta is None:
        raise ValueError("AVSG decode requires attention metadata")
    prefill = meta.num_actual_tokens > meta.num_decode_tokens
    if (not 0 < meta.num_reqs <= handle.max_num_reqs
            or not 0 <= meta.num_prefills <= meta.num_reqs or bool(meta.num_prefills) != prefill
            or not 0 <= meta.num_decode_tokens <= meta.num_actual_tokens
            or meta.num_actual_tokens <= 0 or meta.max_query_len <= 0
            or (not prefill and meta.max_query_len > handle.avsg_max_queries)):
        raise ValueError(
            f"AVSG decode received inconsistent batch metadata: prefills={meta.num_prefills}, "
            f"requests={meta.num_reqs}/{handle.max_num_reqs}, "
            f"query_len={meta.max_query_len}/{handle.avsg_max_queries}, "
            f"decode_tokens={meta.num_decode_tokens}, actual_tokens={meta.num_actual_tokens}"
        )


def query_layout(meta, qends, lengths, state, rows):
    # Native ends are per request. Eager draft may supply fewer TopK rows
    # than the captured target shape; graph padding also has no live state.
    ends = qends.int().clamp_max(min(rows, meta.num_actual_tokens))
    end = torch.where((state >= 0) & (lengths > 0), ends, 0).amax()
    ends = torch.minimum(ends, end)
    owner = meta.req_id_per_token[:rows].long().clamp(0, ends.numel() - 1)
    live = (torch.arange(rows, device=ends.device) < end) & (state[owner] >= 0) & (lengths[owner] > 0)
    first = lengths - torch.diff(ends, prepend=ends.new_zeros(1))
    return ends, owner, live, first


def prepare_query_inputs(cache, meta, qends, lengths, state_map, rows):
    # One model forward can share the native query coordinates across its
    # indexer groups. A draft forward has its own context and updated lengths.
    key = (qends, lengths, state_map, meta.req_id_per_token, rows, meta.num_actual_tokens)
    if cache is not None and key in cache:
        return cache[key]
    n = qends.numel()
    length = lengths[:n].reshape(n).int()
    state = state_map[:n]
    ends, owner, live, first = query_layout(meta, qends, length, state, rows)
    active = (state >= 0) & (length > first)
    causal = length[owner] - ends[owner] + torch.arange(rows, device=ends.device) + 1
    result = length, state, ends, live, first, active, causal
    if cache is not None:
        cache[key] = result
    return result


def set_owners(runtime, request_ids):
    ids = tuple(request_ids or ())
    if ids and ids == runtime.owners:
        return
    runtime.epoch += 1
    if runtime.row_epochs is not None:
        for row in range(runtime.row_epochs.numel()):
            if row >= len(ids) or row >= len(runtime.owners) or runtime.owners[row] != ids[row]:
                runtime.row_epochs[row].fill_(runtime.epoch)
    runtime.owners = ids


def bind(impl):
    handle = impl.avsg_layer
    runtime = handle.runtime
    layers, groups = runtime.layers, runtime.groups
    if handle in layers and layers[handle].hot is impl.avsg_hot:
        return layers[handle]
    rt = handle
    page = impl.avsg_hot.size(1)
    group = groups.get(id(rt.index_group))
    if group is None:
        assert rt.is_group_leader
        torch.ops.load_library(str(Path(__file__).with_name("avsg_pair.so")))
        slots = rt.max_num_reqs
        pages = rt.region_stride // page
        table = torch.arange(1, 1 + slots * pages, dtype=torch.int32, device=rt.device).reshape(slots, pages)
        group = groups[id(rt.index_group)] = AVSGPlanGroup(table, page)
        group.last_epoch = rt.avsg_epoch.new_full((), -1)
        group.previous = table.new_full((slots,), -1)
        group.previous_source = table.new_full((slots, handle.source_block_table.size(1)), -1)
        group.state = table.new_full((slots,), -1)
        group.epochs = table.new_full((slots,), -1)
        if runtime.row_epochs is None:
            runtime.row_epochs = table.new_zeros((slots,))
    if handle in layers:
        group.previous.fill_(-1)  # Resized or rebound slab.
    hot = impl.avsg_hot
    b = layers[handle] = ReceivedKV(handle.avsg_host_rows, rt.host_pool.registered._hisparse_registration, hot, group)
    b.tp = get_tp_group()
    b.writer = b.tp.rank_in_group == 0
    b.marker = group.table.new_zeros(1) if b.tp.world_size > 1 else None
    return b


def write_target(impl, meta, rows, *, layout_cache=None):
    handle = impl.avsg_layer
    validate_batch(handle, meta)
    b = bind(impl)
    slots = handle.host_slots
    destination = b.source if b.writer else b.hot
    if layout_cache is not None:
        key = (b.writer, slots, handle.request_state_indices, meta.req_id_per_token,
               meta.query_start_loc, meta.num_reqs, meta.num_actual_tokens, rows, b.group.page_size)
        if key in layout_cache:
            return destination, layout_cache[key]
    slots = slots[:rows]
    if b.writer:
        owner = meta.req_id_per_token[:slots.numel()].long().clamp(0, meta.num_reqs - 1)
        live = ((torch.arange(slots.numel(), device=slots.device) < meta.query_start_loc[-1:].clamp_max(meta.num_actual_tokens))
                & (handle.request_state_indices[owner] >= 0))
        mapping = torch.where(live & (slots >= b.group.page_size), slots, -1)
    else:
        mapping = torch.full_like(slots, -1)
    if layout_cache is not None:
        layout_cache[key] = mapping
    return destination, mapping


def run(impl, q, rope, topk, meta, qends, lengths, *, layout_cache=None):
    handle = impl.avsg_layer
    rt = handle
    b = bind(impl)
    group = b.group
    # Enqueue after this layer's Prolog, before the first peer Host read.
    if b.marker is not None:
        dist.all_reduce(b.marker, group=b.tp.device_group)
    if meta.num_prefills:
        # FULL_DECODE_ONLY keeps this branch eager. These requests bypass Match,
        # so their next decode must not reuse tags for overwritten positions.
        if rt.is_group_leader:
            group.state[:meta.num_reqs].fill_(-1)
        return impl._attention_host_pages(q, rope, b.source, topk, meta, qends, lengths)
    if rt.is_group_leader:
        n = qends.numel()
        tokens = min(q.shape[0], topk.shape[0])
        source = handle.source_block_table[:n]
        length, state, ends, live, first, requests, causal_end = prepare_query_inputs(
            layout_cache, meta, qends, lengths, rt.request_state_indices, tokens)
        update_plan_rows(group, source, state, rt.runtime.row_epochs[:n], rt.avsg_epoch, first, requests)
        logical = topk[:tokens].reshape(tokens, -1).int()
        valid = live[:, None] & (logical >= 0) & (logical < causal_end[:, None])
        selected, pairs, count, _ = group.plan(
            torch.where(valid, logical, -1).unsqueeze(1), source, length, ends)
        if tokens < q.shape[0]:
            selected = torch.nn.functional.pad(selected, (0, 0, 0, 0, 0, q.shape[0] - tokens), value=-1)
        group.copy_args = pairs, count
        group.attention_args = selected, ends, length
    pairs, count = group.copy_args
    selected, ends, length = group.attention_args
    torch.ops.custom.npu_avsg_copy(b.empty_dst,b.hot,b.empty_src,b.source,ends,pairs,count)
    return impl._attention_hot_pages(q, rope, b.hot, selected, meta, ends, length, group.table[:ends.numel()])
