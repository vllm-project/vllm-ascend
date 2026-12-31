# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate C4 page IDs on the host and stabilize the decode cache layout."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    import numpy as np

    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner as V1Runner
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner as V2Runner


def validate_cpu_pages(table: np.ndarray | torch.Tensor, page_count: int) -> None:
    """Check host IDs before submission. Only -1 denotes an unused page."""
    if table.ndim != 2 or page_count <= 0:
        raise ValueError("Expected a 2D block table and a positive page count")
    if not ((table >= -1) & (table < page_count)).all():
        raise ValueError(f"Invalid table page before device submission (page count: {page_count})")


def canonical_pages(
    cache: torch.Tensor, table: torch.Tensor, checked_page_count: int, capacity: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the page layout fixed across decode batch sizes for this engine."""
    if cache.ndim != 4 or cache.dtype != torch.bfloat16 or checked_page_count != cache.shape[0]:
        raise ValueError("Expected a 4D BF16 C4 cache matching the validated page count")
    if table.ndim != 2 or table.dtype not in (torch.int32, torch.int64) or table.device != cache.device:
        raise ValueError("Expected a 2D integer block table on the cache device")
    requests, columns = table.shape
    if not 0 < requests <= capacity:
        raise ValueError(f"C4 batch size {requests} is outside [1, {capacity}]")
    ids = table.reshape(-1).long()
    values = torch.index_select(cache, 0, ids.clamp_min(0))
    copied = torch.zeros((1 + capacity * columns,) + cache.shape[1:], dtype=cache.dtype, device=cache.device)
    copied[0].copy_(cache[0])
    copied[1 : 1 + ids.numel()].copy_(values)
    mapped = torch.arange(1, ids.numel() + 1, dtype=table.dtype, device=table.device).reshape_as(table)
    return copied, torch.where(table >= 0, mapped, table)


def install_table_guard(runner: V1Runner) -> None:
    """Wrap V1 block table commits to validate host page IDs before copying."""
    tables = runner.input_batch.block_table
    if hasattr(tables, "_vision_page_count"):
        return
    capacity = runner.scheduler_config.max_num_seqs
    for table in tables.block_tables:
        if capacity > min(table.block_table.np.shape[0], table.block_table.gpu.shape[0]):
            raise ValueError(f"Block table cannot hold {capacity} requests")
        if table.blocks_per_phys_block != 1:
            raise ValueError("Vision RL requires unsplit physical pages")
    native_commit = tables.commit_block_table

    def commit(num_reqs):
        if tables is not runner.input_batch.block_table:
            raise RuntimeError("Vision block table was replaced after installing the guard")
        if not 0 < num_reqs <= capacity:
            raise ValueError(f"Cannot commit {num_reqs} requests with capacity {capacity}")
        page_count = runner.kv_cache_config.num_blocks
        for table in tables.block_tables:
            validate_cpu_pages(table.block_table.np[:num_reqs], page_count)
        result = native_commit(num_reqs)
        tables._vision_page_count = page_count
        return result

    tables.commit_block_table = commit
    tables._vision_page_count = None


def install_v2_table_guard(runner: V2Runner) -> None:
    """Validate incoming page IDs before V2 appends them to the block table."""
    tables = runner.block_tables
    if hasattr(tables, "_vision_page_count"):
        return
    page_count = runner.kv_cache_config.num_blocks
    if page_count <= 0 or any(n != 1 for n in tables.blocks_per_kv_block):
        raise ValueError("Vision RL requires a positive number of unsplit KV pages")
    append = tables.append_block_ids

    def checked_append(req_index, new_block_ids, overwrite):
        if not all(-1 <= page < page_count for group in new_block_ids for page in group):
            raise ValueError("Invalid table page before device submission")
        return append(req_index, new_block_ids, overwrite)

    tables.append_block_ids = checked_append
    tables._vision_page_count = page_count


def checked_page_count(runner: V1Runner | V2Runner, cache: torch.Tensor, table: torch.Tensor) -> int:
    """Accept only prefix views of a block table validated for this cache."""
    if runner.vllm_config.use_v2_model_runner:
        tables = runner.block_tables
        inputs = tables.input_block_tables
    else:
        tables = runner.input_batch.block_table
        inputs = (row.block_table.gpu for row in tables.block_tables)
    matches = [t for t in inputs if t.data_ptr() == table.data_ptr()]
    if len(matches) != 1 or table.storage_offset() != 0:
        raise ValueError("C4 block table must start at a validated runner table")
    native = matches[0]
    if table.stride() != native.stride() or table.shape[1] != native.shape[1] or table.shape[0] > native.shape[0]:
        raise ValueError("C4 block table must be a prefix of the runner table")
    if tables._vision_page_count != cache.shape[0]:
        raise ValueError("C4 cache page count differs from the validated block table")
    return tables._vision_page_count


def prepare_c4_pages(runner: V1Runner | V2Runner, kwargs: dict) -> dict:
    """Give the native op a fixed page order without changing the prefill indices."""
    if kwargs["layout_kv"] != "PA_ND":
        raise ValueError("Vision C4 decode requires PA_ND KV layout")
    cache, table = kwargs["cmp_kv"], kwargs["cmp_block_table"]
    pages = checked_page_count(runner, cache, table)
    copied, mapped = canonical_pages(cache, table, pages, runner.scheduler_config.max_num_seqs)
    return dict(kwargs, cmp_kv=copied, cmp_block_table=mapped)
