# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MRV2 tree adapters for the native packed cache and sparse attention ABI."""

from dataclasses import replace

import torch
from vllm.forward_context import get_forward_context

from vllm_ascend.ops import packaged_attention as ops
from vllm_ascend.ops.triton.spec_decode.tree.a5_packed_pages import (
    allocate_a5_scratch_plane,
    build_a5_scratch_write_slots,
    build_a5_tree_ori_indices,
    build_a5_verify_block_table,
)
from vllm_ascend.worker.device_metadata import DeviceMetadataStage, wait_for_device_metadata
from vllm_ascend.worker.v2.spec_decode.tree.commit import publish_packed
from vllm_ascend.worker.v2.spec_decode.tree.kv_binding import CachePlane


def bind_tree_caches(impl, swa, long_kv, index):
    """Redirect target writes before either the QKV or compressor stream starts."""
    plan = swa.tree_plan
    layers = get_forward_context().no_compile_layers
    if not plan["publish"]:
        plan["publish"].append(publish_packed)
    bound = plan.setdefault("bound", {})

    def bind(name, meta, ratio):
        if name in bound:
            return bound[name]
        layer = layers[name]
        base = layer.tree_scratch_base
        rows = meta.storage_block_size
        caches = layer.kv_cache
        if isinstance(caches, torch.Tensor):
            caches = (caches,)
        alloc = allocate_a5_scratch_plane(plan, caches[0], rows, base)
        for cache in caches:
            plan["records"].append((CachePlane(cache, meta.block_table, ratio, rows, base), alloc))
        if name + "_folded" in layers:
            folded = layers[name + "_folded"]
            if folded.tree_scratch_base != base:
                raise ValueError("Folded index does not share its source's page IDs")
            plan["records"].append((CachePlane(folded.kv_cache, meta.block_table, ratio, rows, base, True), alloc))

        key = (rows, base, ratio)
        slots = plan.setdefault("slots", {})
        if key not in slots:
            slots[key] = build_a5_scratch_write_slots(plan, alloc, ratio)
        flat, coords = slots[key]
        if plan["mixed"]:
            mask = plan["tree_rows"]
            flat = torch.where(mask, flat, meta.flat_slot_mapping[: plan["n"]])
            coords = torch.where(mask[:, None], coords, meta.slot_mapping[: plan["n"]])
        view = replace(meta, flat_slot_mapping=flat, slot_mapping=coords, tree_scratch=alloc)
        bound[name] = view
        return view

    swa = bind(impl.swa_prefix, swa, 1)
    if long_kv is not None:
        long_kv = bind(impl.long_kv_source_prefix, long_kv, impl.role.compress_ratio)
    if index is not None:
        index = bind(impl.index_k_source_prefix, index, impl.role.compress_ratio)
        if long_kv is None or (index.storage_block_size, index.block_table.shape[1]) != (
            long_kv.storage_block_size,
            long_kv.block_table.shape[1],
        ):
            raise ValueError("Indexer and CSA need the same logical tail column")
    return swa, long_kv, index


def _verify_table(meta):
    plan = meta.tree_plan
    tables = plan.setdefault("verify_tables", {})
    key = (meta.block_table.data_ptr(), meta.block_table.shape, meta.block_table.stride(), id(meta.tree_scratch))
    if key not in tables:
        tables[key] = build_a5_verify_block_table(meta.block_table, meta.tree_scratch, plan["n_req"])
    return tables[key]


def prepare_tree_attention(metadata, q, compressed_lengths, window_size):
    """Publish lengths into an already registered producer buffer.

    The producer event uses the plan tensor identity. Wait once, then fill it
    on the consumer stream before passing the same identity to upstream qsmla.
    """
    from .mixed_quant_attention import _resolve_window_indices

    swa, attention = metadata.swa, metadata.attention
    plan = swa.tree_plan
    ratio = attention.compress_ratio if attention is not None else 0
    task = swa.a5_smla_plans[ratio]
    wait_for_device_metadata(DeviceMetadataStage.ATTENTION, id(task))
    width = swa.block_table.shape[1]
    key = (width, swa.storage_block_size, window_size)
    windows = plan.setdefault("windows", {})
    if key not in windows:
        indices, lengths = build_a5_tree_ori_indices(
            plan, width, swa.tree_scratch.lane_stride, storage_bs=swa.storage_block_size, window_size=window_size
        )
        if plan["mixed"]:
            linear, linear_lengths = _resolve_window_indices(q, metadata, window_size)
            mask = plan["tree_rows"]
            indices = torch.where(mask[:, None, None], indices, linear.view_as(indices))
            lengths = torch.where(mask[:, None], lengths, linear_lengths.view_as(lengths))
        windows[key] = indices, lengths
    indices, lengths = windows[key]
    qsl = plan["query_start_loc"].int().contiguous()
    if ratio and compressed_lengths is None:
        raise ValueError("Tree CSA requires per-token Top-K lengths")
    cmp = compressed_lengths if ratio else torch.zeros_like(lengths)
    task.copy_(
        ops.mixed_quant_sparse_flash_mla_metadata(
            lengths,
            cmp,
            cu_seqlens_q=qsl,
            num_heads_q=64,
            num_heads_kv=1,
            head_dim=512,
            quant_mode=1,
            layout_q="TND",
            layout_kv="PA_BBND",
            has_ori_kv=True,
            has_cmp_kv=bool(ratio),
        )
    )
    swa = replace(
        swa,
        ori_sparse_indices=indices,
        ori_topk_length=lengths,
        query_start_loc=qsl,
        block_table=_verify_table(swa),
        seq_lens=None,
    )
    if attention is not None:
        attention = replace(attention, block_table=_verify_table(attention), cache_seq_lens=None)
    return replace(metadata, swa=swa, attention=attention)
