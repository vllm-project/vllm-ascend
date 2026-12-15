# SPDX-License-Identifier: Apache-2.0
"""Validate QSA DCP settings and build global read views for sharded pages."""

from collections.abc import Callable
from copy import copy
from dataclasses import dataclass
from math import lcm
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.distributed import get_dcp_group
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.workspace import current_workspace_manager

from vllm_ascend.attention.context_parallel.sfa_dcp_utils import as_byte_view
from vllm_ascend.distributed.utils import all_gather_async
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import resolve_qsa_kv_layout

if TYPE_CHECKING:
    from vllm.config import ModelConfig, ParallelConfig

    from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext


def use_local_decode_for_step(
    context: "AscendPCPAttentionContext | None", batches: list["QSAGatherBatch"], min_pages: int | None
) -> bool:
    """Route on the main gather's global plan, never rank-local views or device values."""
    if min_pages is None or context is None:
        return False
    batch = context.global_batch
    n = batch.num_reqs
    return (
        not batch.is_dummy
        and batch.num_draft_tokens == 0
        and 0 < n == batch.num_reqs_after_padding == batch.num_tokens == batch.num_tokens_after_padding
        # blocks.numel() is host shape metadata. The parent assigns the same
        # padded send extent to every peer, even when physical page IDs differ.
        and sum(plan.blocks.numel() for plan in batches) >= min_pages
        and not batch.is_prefilling_np[:n].any()
        and bool((batch.num_scheduled_tokens[:n] == 1).all())
    )


def supports_dcp(model_config: "ModelConfig") -> bool:
    if getattr(model_config, "architecture", None) not in (
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4ExpMTP",
    ):
        return False
    config = model_config.hf_text_config
    layer_types = getattr(config, "layer_types", None) or ()
    return getattr(config, "indexer_n_heads", None) is not None and (
        "indexed_attention" in layer_types or "qwen_sparse_attention" in layer_types
    )


def validate_topology(parallel: "ParallelConfig") -> None:
    if parallel.decode_context_parallel_size != parallel.prefill_context_parallel_size:
        raise ValueError(
            "QSA DCP can only shard the PCP axis "
            f"(PCP={parallel.prefill_context_parallel_size}, DCP={parallel.decode_context_parallel_size})."
        )


def _check_interleave_ratio(interleave: int, ratio: int) -> int:
    # A compression group and its original tokens must have the same DCP owner.
    if interleave <= 0 or interleave % ratio:
        raise ValueError(f"QSA DCP interleave ({interleave}) must be divisible by compression ratio {ratio}")
    return interleave // ratio


def validate_kv_interleave(model_config: "ModelConfig", interleave: int) -> None:
    _check_interleave_ratio(interleave, model_config.hf_text_config.indexer_compress_ratio)


def _compressed_interleave(parallel, ratio: int) -> int:
    return _check_interleave_ratio(parallel.cp_kv_cache_interleave_size, ratio)


def _page_budget(config, page: int, ratio: int) -> int:
    parallel = config.parallel_config
    alignment = lcm(_compressed_interleave(parallel, ratio), page)
    factor = config.attention_config.sparse_mla_prefill_workspace_factor
    assert factor is not None
    tokens = config.model_config.max_model_len * factor
    return cdiv(tokens, parallel.decode_context_parallel_size * alignment * ratio) * (alignment // page)


def _workspace(count, world, whole_pages, components, page_shape, dtype, page_budget):
    send = components * count
    receive = world * send
    scratch = send if whole_pages else receive
    manager = current_workspace_manager()
    if components == 1:
        # TopK reads compressed keys while the main gather reuses scratch.
        # A smaller post-profile max_model_len still fits the reserved buffer.
        buffers: dict[tuple, torch.Tensor] = manager.get_persistent_resource("qsa_dcp_key_buffers", dict)
        layout = (*page_shape, dtype)
        keys = buffers.get(layout)
        if keys is None or keys.size(0) < receive:
            shape = (world * page_budget, *page_shape)
            keys = buffers[layout] = manager.get_persistent(("qsa_dcp_keys", shape, dtype), shape, dtype)
        keys = keys[:receive]
        (temp,) = manager.get_simultaneous(((scratch, *page_shape), dtype))
        return (keys, temp) if whole_pages else (temp, keys)
    (buffer,) = manager.get_simultaneous(((receive + scratch, *page_shape), dtype))
    return buffer.split((receive, scratch))


def reserve_qsa_gather_workspace(layer) -> None:
    from vllm.v1.worker.utils import select_common_block_size

    config = layer.vllm_config
    parallel = config.parallel_config
    compressed = layer.indexer.compressed_key_cache
    block = compressed.cache_config.block_size
    main_page = select_common_block_size(block, [layer.get_attn_backend()])
    # The composite group shares the GBSA page unless the indexer selects its own kernel block.
    index_backend = compressed.get_attn_backend()
    index_block = main_page
    if getattr(index_backend, "selects_kernel_blocks_per_attention_group", False):
        index_block = select_common_block_size(block, [index_backend])
    index_page = index_block // compressed.compress_ratio
    for ratio, page, components, heads, width, dtype in (
        (1, main_page, 2, layer.num_kv_heads, layer.head_dim, layer.kv_cache_torch_dtype),
        (compressed.compress_ratio, index_page, 1, 1, compressed.head_size, compressed.dtype),
    ):
        budget = _page_budget(config, page, ratio)
        _workspace(
            budget,
            parallel.decode_context_parallel_size,
            _compressed_interleave(parallel, ratio) % page == 0,
            components,
            (page, heads, width),
            dtype,
            budget,
        )


@dataclass
class QSAGatherBatch:
    blocks: torch.Tensor
    # Contiguous local request/token ranges and their global read tables.
    # Even a rank with no local queries contributes its owned history.
    views: list[tuple[slice, slice, Any]]
    interleave: int
    page_budget: int
    request_end: int  # Exclusive end in the global request order, even on ranks with no views.
    kv_blocks: torch.Tensor | None = None

    def gather(self, *caches: torch.Tensor, topk: Callable[[], None] | None = None) -> tuple[torch.Tensor, ...]:
        group = get_dcp_group()
        key = caches[0]
        page_shape = key.shape[1:]
        hnd = len(caches) == 2 and resolve_qsa_kv_layout(key)[1] == "PA_BNBD"
        page, heads, width = page_shape
        if hnd:
            page, heads = heads, page
        whole_pages = self.interleave % page == 0
        count = self.blocks.numel()
        received, scratch = _workspace(
            count, group.world_size, whole_pages, len(caches), page_shape, key.dtype, self.page_budget
        )
        send = scratch[: count * len(caches)]
        # Normalize only selected multi-head HND pages that need token-stripe reordering.
        transpose_send = hnd and heads > 1 and not whole_pages
        packed = received[: send.size(0)] if transpose_send else send
        # make_qsa_kernel_page_cache stores K0,V0,K1,V1,... in a single slab.
        # Selecting from either strided plane repacks the whole layer on NPU.
        size = page * heads * width
        if (
            self.kv_blocks is not None
            and len(caches) == 2
            and key.stride() == caches[1].stride() == (2 * size, page_shape[1] * width, width, 1)
            and key.untyped_storage().data_ptr() == caches[1].untyped_storage().data_ptr()
            and caches[1].storage_offset() == key.storage_offset() + size
        ):
            pages = key.as_strided((2 * key.size(0), *page_shape), (size, *key.stride()[1:]))
            torch.index_select(as_byte_view(pages), 0, self.kv_blocks, out=as_byte_view(packed))
        else:
            for cache, dst in zip(caches, packed.split(count), strict=True):
                torch.index_select(as_byte_view(cache), 0, self.blocks, out=as_byte_view(dst))
        if transpose_send:
            send.view(-1, page, heads, width).copy_(packed.transpose(1, 2))
        _, work = all_gather_async(as_byte_view(send), group, output=as_byte_view(received), async_op=topk is not None)
        if topk is not None:
            try:
                topk()
            finally:
                # Join before reading received pages or reusing either buffer.
                work.wait()
        if whole_pages:
            # Each view starts at its component, and the read table skips other
            # components between ranks. No copy after AllGather.
            extent = received.shape[0] - (len(caches) - 1) * count
            return tuple(received.narrow(0, i * count, extent) for i in range(len(caches)))
        # A kernel page spans interleaves from several ranks. Each request's
        # packed shard ends on both an interleave and a page boundary.
        stripes = received.view(group.world_size, len(caches), -1, self.interleave, heads, width)
        restored = stripes.permute(1, 2, 0, 3, 4, 5)
        scratch.view(restored.shape).copy_(restored)
        return scratch.view(len(caches), -1, page, heads, width).unbind()


def qsa_gather_batches(common, config, metadata, page: int, ratio: int = 1) -> list[QSAGatherBatch]:
    """Pack requests in global order up to the reserved workspace page budget."""
    from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens, split_prefill_chunks

    parallel = config.parallel_config
    world = parallel.decode_context_parallel_size
    unit = _compressed_interleave(parallel, ratio)
    context = common.pcp_context
    if context is None:
        table = common.block_table_tensor
        lengths = common.seq_lens_cpu_upper_bound[: common.num_reqs]
        local_ids = np.arange(common.num_reqs)
    else:
        batch = context.global_batch
        table = context.global_block_tables[common.pcp_cache_group_idx]
        lengths = batch.seq_lens_cpu_upper_bound[: batch.num_reqs]
        ids = context.local_to_global_req_indices
        local_ids = np.arange(batch.num_reqs) if ids is None else np.asarray(ids, dtype=np.int64)
    largest = get_dcp_local_seq_lens(lengths // ratio, world, 0, unit)
    # Round each sender to the same stripe geometry. Before a group closes LI
    # still needs an addressable (fully masked) page.
    alignment = lcm(unit, page)
    pages = ((largest.clamp_min(1) + alignment - 1) // alignment * (alignment // page)).numpy()
    used = ((largest + page - 1) // page).numpy()
    page_budget = _page_budget(config, page, ratio)
    groups = split_prefill_chunks(torch.from_numpy(pages), page_budget)
    device = table.device
    offsets = common.query_start_loc_cpu
    plans = []
    for start, stop in groups:
        counts = pages[start:stop]
        bases = np.cumsum(counts) - counts
        rows = np.repeat(np.arange(start, stop), counts)
        col = np.arange(len(rows)) - np.repeat(bases, counts)
        # Padding can extend past allocated columns of the last local cycle.
        col[col >= used[rows]] = 0
        rows_device = torch.from_numpy(rows).to(device)
        columns_device = torch.from_numpy(col).to(device)
        blocks = table[rows_device, columns_device].long()
        if context is not None and context.global_block_table_num_blocks is not None:
            allocated = context.global_block_table_num_blocks[common.pcp_cache_group_idx]
            blocks.masked_fill_(columns_device >= allocated[rows_device], 0)
        local = np.flatnonzero((local_ids >= start) & (local_ids < stop))
        views = []
        for run in np.split(local, np.flatnonzero(np.diff(local) != 1) + 1):
            if not len(run):
                continue
            reqs = local_ids[run] - start
            columns = torch.arange(int(counts[reqs].max()) * world, device=device)
            base = torch.from_numpy(bases[reqs]).to(device)[:, None]
            if unit % page == 0:
                stripe = unit // page
                owner = columns // stripe % world
                local_col = columns // (world * stripe) * stripe + columns % stripe
                # The two main K/V components share one collective.
                components = 2 if ratio == 1 else 1
                read_table = owner * (components * len(rows)) + base + local_col
            else:
                read_table = base * world + columns
            read_table.masked_fill_(columns >= torch.from_numpy(counts[reqs] * world).to(device)[:, None], 0)
            first, end = int(run[0]), int(run[-1]) + 1
            tokens = slice(int(offsets[first]), min(int(offsets[end]), common.num_actual_tokens))
            if tokens.start >= tokens.stop:
                continue
            view = copy(metadata)
            view.block_table = read_table.int()
            view.num_actual_tokens = tokens.stop - tokens.start
            view.query_start_loc = common.query_start_loc[first : end + 1] - tokens.start
            if ratio != 1:
                view.seq_lens = metadata.seq_lens[first:end]
                view.token_to_req = metadata.token_to_req[tokens] - first
                view.logical_positions = metadata.logical_positions[tokens]
            else:
                view.query_start_loc = view.query_start_loc.long()
            views.append((slice(first, end), tokens, view))
        kv_blocks = None
        if ratio == 1:
            # Reuse the component-major send order across all main layers.
            key_blocks = blocks * 2
            kv_blocks = torch.cat((key_blocks, key_blocks + 1))
        plans.append(QSAGatherBatch(blocks, views, unit, page_budget, stop, kv_blocks))
    return plans
