# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for the 310P kernel-granular block-table layout."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend._310p.worker.v2.block_table import Ascend310PBlockTables


@patch("vllm_ascend._310p.worker.v2.block_table.is_pin_memory_available", return_value=False)
def test_block_tables_use_cpu_metadata_for_gather_and_slot_mapping(_pin_memory) -> None:
    block_tables = Ascend310PBlockTables(
        block_sizes=[4],
        max_num_reqs=3,
        max_num_batched_tokens=8,
        max_num_blocks_per_group=[4],
        device=torch.device("cpu"),
        kernel_block_sizes=[4],
    )
    block_tables.append_block_ids(0, ([10, 11],), overwrite=True)
    block_tables.append_block_ids(1, ([20],), overwrite=True)

    gathered = block_tables.gather_block_tables(np.array([1, 0], dtype=np.int32), num_reqs_padded=3)
    torch.testing.assert_close(gathered[0][0, :2], torch.tensor([20, 0], dtype=torch.int32))
    torch.testing.assert_close(gathered[0][1, :2], torch.tensor([10, 11], dtype=torch.int32))
    torch.testing.assert_close(gathered[0][2], torch.zeros_like(gathered[0][2]))

    generation = block_tables.gather_generation
    block_tables.gather_block_tables(np.array([1, 0]), num_reqs_padded=3)
    assert block_tables.gather_generation is generation
    block_tables.append_block_ids(1, ([21],), overwrite=False)
    block_tables.gather_block_tables(np.array([1, 0]), num_reqs_padded=3)
    assert block_tables.gather_generation is not generation
    generation = block_tables.gather_generation
    block_tables.gather_block_tables(np.array([0, 1]), num_reqs_padded=3)
    assert block_tables.gather_generation is not generation

    slots = block_tables.compute_slot_mappings(
        np.array([1, 0], dtype=np.int32),
        np.array([0, 2, 4], dtype=np.int32),
        np.array([0, 1, 4, 5, 0, 0, 0, 0], dtype=np.int64),
        num_tokens_padded=8,
    )
    torch.testing.assert_close(
        slots,
        torch.tensor([[80, 81, 44, 45, -1, -1, -1, -1]], dtype=torch.int32),
    )


@patch("vllm_ascend._310p.worker.v2.block_table.is_pin_memory_available", return_value=False)
def test_block_table_expands_logical_blocks_to_310p_kernel_blocks(_pin_memory) -> None:
    block_tables = Ascend310PBlockTables(
        block_sizes=[128],
        max_num_reqs=1,
        max_num_batched_tokens=2,
        max_num_blocks_per_group=[1],
        device=torch.device("cpu"),
        kernel_block_sizes=[64],
    )
    block_tables.append_block_ids(0, ([7],), overwrite=True)
    assert block_tables.block_tables_cpu[0][0, :2].tolist() == [14, 15]
    for page in (0, -1):
        block_tables.append_block_ids(0, ([page],), overwrite=True)
        assert block_tables.block_tables_cpu[0][0, :2].tolist() == [page, page]


@pytest.mark.skipif(
    not hasattr(AttentionGroup, "_with_kernel_block_table"),
    reason="This vLLM version does not map block tables in AttentionGroup",
)
@pytest.mark.parametrize("for_capture", [False, True])
@patch("vllm_ascend._310p.worker.v2.block_table.is_pin_memory_available", return_value=False)
def test_attention_metadata_uses_preexpanded_310p_block_table(_pin_memory, for_capture: bool) -> None:
    block_tables = Ascend310PBlockTables(
        block_sizes=[128],
        max_num_reqs=1,
        max_num_batched_tokens=2,
        max_num_blocks_per_group=[1],
        device=torch.device("cpu"),
        kernel_block_sizes=[64],
    )
    block_tables.append_block_ids(0, ([7],), overwrite=True)
    (kernel_block_table,) = block_tables.gather_block_tables(np.array([0]), num_reqs_padded=1)
    common_metadata = MagicMock(block_table_tensor=kernel_block_table)
    builder = MagicMock()
    group = AttentionGroup(
        backend=MagicMock(),
        layer_names=["layer"],
        kv_cache_spec=MagicMock(block_size=128),
        kv_cache_group_id=0,
        kernel_block_size=64,
        metadata_builders=[builder],
    )
    builder.block_table_is_kernel_granular = True

    if for_capture:
        group.build_metadata_for_cudagraph_capture(common_metadata)
        (received_metadata,) = builder.build_for_cudagraph_capture.call_args.args
    else:
        group.build_metadata(common_metadata)
        _, received_metadata = builder.build.call_args.args

    assert received_metadata.block_table_tensor is kernel_block_table
    assert received_metadata.block_table_tensor.tolist() == [[14, 15]]
