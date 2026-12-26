# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from vllm.v1.worker.gpu import buffer_utils

from vllm_ascend.worker.v2.block_table import AscendBlockTables


class _CpuUvaBuffer:
    """CPU-only stand-in for upstream UVA buffer classes on CPU CI."""

    def __init__(self, size: int | tuple[int, ...], dtype: torch.dtype):
        self.cpu = torch.zeros(size, dtype=dtype, device="cpu")
        self.np = self.cpu.numpy()

    def uva(self, n: int | None = None) -> torch.Tensor:
        return self.cpu if n is None else self.cpu[:n]


def test_encoder_only_zero_cache_groups_initialize_and_compute(monkeypatch) -> None:
    """Exercise the real block-table construction used by an encoder producer."""
    # CPU CI cannot allocate Ascend pinned memory or NPU tensors. Only substitute
    # the UVA buffer classes; the production AscendBlockTables constructor remains real.
    monkeypatch.setattr(buffer_utils, "UvaBuffer", _CpuUvaBuffer)
    monkeypatch.setattr(buffer_utils, "NonUvaBuffer", _CpuUvaBuffer)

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
