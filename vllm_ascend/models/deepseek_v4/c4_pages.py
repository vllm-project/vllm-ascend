# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate C4 page IDs on the host and stabilize the decode cache layout."""

from dataclasses import replace


def validate_cpu_pages(table, page_count):
    assert table.ndim == 2 and page_count > 0
    if not ((table >= -1) & (table < page_count)).all():
        raise ValueError("Invalid table page before device submission")


def canonical_pages(cache, table, checked_page_count, capacity):
    """Keep the page layout fixed across decode batch sizes for this engine."""
    import torch

    assert cache.ndim == 4 and table.ndim == 2 and cache.dtype == torch.bfloat16
    assert table.dtype in (torch.int32, torch.int64) and cache.device == table.device
    assert checked_page_count == cache.shape[0]
    requests, columns = table.shape
    assert 0 < requests <= capacity
    ids = table.reshape(-1).long()
    values = torch.index_select(cache, 0, ids.clamp_min(0))
    copied = torch.zeros((1 + capacity * columns,) + cache.shape[1:], dtype=cache.dtype, device=cache.device)
    copied[0].copy_(cache[0])
    copied[1 : 1 + ids.numel()].copy_(values)
    mapped = torch.arange(1, ids.numel() + 1, dtype=table.dtype, device=table.device).reshape_as(table)
    return copied, torch.where(table >= 0, mapped, table)


def install_table_guard(runner):
    tables = runner.input_batch.block_table
    if hasattr(tables, "_vision_page_count"):
        return
    capacity = runner.scheduler_config.max_num_seqs
    native_commit = tables.commit_block_table

    def commit(num_reqs):
        assert tables is runner.input_batch.block_table
        assert 0 < num_reqs <= capacity
        page_count = runner.kv_cache_config.num_blocks
        for table in tables.block_tables:
            assert capacity <= min(table.block_table.np.shape[0], table.block_table.gpu.shape[0])
            assert table.blocks_per_phys_block == 1, "Vision RL requires unsplit physical pages"
            validate_cpu_pages(table.block_table.np[:num_reqs], page_count)
        result = native_commit(num_reqs)
        tables._vision_page_count = page_count
        return result

    tables.commit_block_table = commit
    tables._vision_page_count = None


def install_v2_table_guard(runner):
    tables = runner.block_tables
    if hasattr(tables, "_vision_page_count"):
        return
    page_count = runner.kv_cache_config.num_blocks
    assert page_count > 0 and all(n == 1 for n in tables.blocks_per_kv_block)
    append = tables.append_block_ids

    def checked_append(req_index, new_block_ids, overwrite):
        if not all(-1 <= page < page_count for group in new_block_ids for page in group):
            raise ValueError("Invalid table page before device submission")
        return append(req_index, new_block_ids, overwrite)

    tables.append_block_ids = checked_append
    tables._vision_page_count = page_count


def checked_page_count(runner, cache, table):
    if runner.vllm_config.use_v2_model_runner:
        tables = runner.block_tables
        inputs = tables.input_block_tables
    else:
        tables = runner.input_batch.block_table
        inputs = (row.block_table.gpu for row in tables.block_tables)
    matches = [t for t in inputs if t.data_ptr() == table.data_ptr()]
    assert len(matches) == 1 and table.storage_offset() == 0
    native = matches[0]
    assert table.shape[1] == native.shape[1] and table.stride() == native.stride()
    assert table.shape[0] <= native.shape[0]
    assert tables._vision_page_count == cache.shape[0]
    return tables._vision_page_count


def get_plan_wrapper(native_get, runner):
    capacity = runner.scheduler_config.max_num_seqs

    def get_plan():
        plan = native_get()
        native = plan.get_dsa_sparse_attn_op()

        def core(query, **kwargs):
            assert kwargs["layout_kv"] == "PA_ND"
            cache, table = kwargs["cmp_kv"], kwargs["cmp_block_table"]
            pages = checked_page_count(runner, cache, table)
            copied, mapped = canonical_pages(cache, table, pages, capacity)
            return native(query, **dict(kwargs, cmp_kv=copied, cmp_block_table=mapped))

        return replace(plan, sparse_attn_op=core)

    return get_plan
