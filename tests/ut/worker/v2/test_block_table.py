# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
from types import ModuleType

import torch
from vllm.v1.worker.gpu import buffer_utils

from vllm_ascend.patch.worker import patch_uva
from vllm_ascend.worker.v2.block_table import AscendBlockTables


def test_encoder_only_zero_cache_groups_initialize_and_compute(monkeypatch) -> None:
    """Exercise the real block-table construction used by an encoder producer."""
    original_zeros = torch.zeros

    def zeros_without_pinning(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return original_zeros(*args, **kwargs)

    # CPU CI cannot allocate Ascend pinned memory. Only substitute that device
    # facility; the production AscendBlockTables constructor remains real.
    monkeypatch.setattr(torch, "zeros", zeros_without_pinning)
    monkeypatch.setattr(patch_uva, "is_uva_available", lambda: True)
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.vllm_ascend_C",
        ModuleType("vllm_ascend.vllm_ascend_C"),
    )
    monkeypatch.setattr(
        torch.ops._C_ascend,
        "get_npu_view_from_cpu_tensor",
        lambda tensor: tensor,
        raising=False,
    )

    block_tables = AscendBlockTables(
        block_sizes=[],
        max_num_reqs=2,
        max_num_batched_tokens=8,
        max_num_blocks_per_group=[],
        device=torch.device("cpu"),
    )

    slot_mappings = block_tables.compute_slot_mappings(
        idx_mapping=torch.tensor([0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        positions=torch.tensor([0], dtype=torch.int64),
        num_tokens_padded=1,
    )

    assert block_tables.num_kv_cache_groups == 0
    assert block_tables._block_table_window_size == 1
    assert slot_mappings.shape == (0, 1)


def test_pageable_block_table_flush_queues_metadata_uploads(monkeypatch) -> None:
    original_zeros = torch.zeros

    def pageable_zeros(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return original_zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", pageable_zeros)
    # Select the Ascend wrapper in the pool, with no mapped view in the wrapper.
    monkeypatch.setattr(patch_uva, "is_uva_available", lambda: False)
    monkeypatch.setattr(buffer_utils, "is_uva_available", lambda: True)
    monkeypatch.setattr(patch_uva, "_zeros_on_npu", torch.zeros_like)
    uploads = []

    def async_copy(source, *, out):
        snapshot = source.clone()
        uploads.append(lambda: out.copy_(snapshot))
        return out

    class WriteKernel:
        def __getitem__(self, grid):
            def launch(pointers, strides, indices, starts, block_ids, lengths, groups, **kwargs):
                uploads.append(
                    lambda: written.extend(
                        (indices.tolist(), starts.tolist(), block_ids.tolist(), lengths.tolist(), groups.tolist())
                    )
                )

            return launch

    written: list[list[int]] = []
    monkeypatch.setattr(patch_uva, "async_tensor_h2d", async_copy)
    monkeypatch.setattr(buffer_utils, "_apply_write_kernel", WriteKernel())
    tables = AscendBlockTables([128, 128], 2, 16, [4, 4], torch.device("cpu"))
    assert not uploads

    tables.append_block_ids(1, ([12, 13], [21]), overwrite=False)
    tables.apply_staged_writes()

    # Five metadata copies, the fused write, then the block-count upload.
    assert len(uploads) == 7
    tables.num_blocks.np[:, 1] = 0
    for op in uploads:
        op()
    assert written == [[1, 1], [0, 0], [12, 13, 21], [2, 3], [0, 1]]
    assert tables.num_blocks.gpu.tolist() == [[0, 2], [0, 1]]

    # Outside a block-table flush, the normal copy path is unchanged.
    uploads.clear()
    tables.num_blocks.pool.copy_to_uva(tables.num_blocks.np)
    assert not uploads


def test_pinned_block_table_rows_reuse_existing_storage(monkeypatch) -> None:
    monkeypatch.setattr(patch_uva, "is_uva_available", lambda: False)
    monkeypatch.setattr(patch_uva, "_zeros_on_npu", torch.zeros_like)
    original_zeros = torch.zeros

    def zeros_without_pinning(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return original_zeros(*args, **kwargs)

    def unexpected_snapshot(*args, **kwargs):
        raise AssertionError("Pinned rows must use the original copy path")

    monkeypatch.setattr(torch, "zeros", zeros_without_pinning)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    monkeypatch.setattr(patch_uva, "async_tensor_h2d", unexpected_snapshot)
    buf = patch_uva.UvaBufferWrapper((4, 1), torch.int32)
    buf.np[1:3] = 42
    with patch_uva.async_pageable_uva_copies():
        assert buf.uva().flatten().tolist() == [0, 42, 42, 0]
