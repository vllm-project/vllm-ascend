# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for the 310P manager-granular block-table layout."""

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
    )
    block_tables.append_block_ids(0, ([10, 11],), overwrite=True)
    block_tables.append_block_ids(1, ([20],), overwrite=True)

    gathered = block_tables.gather_block_tables(np.array([1, 0], dtype=np.int32), num_reqs_padded=3)
    torch.testing.assert_close(gathered[0][0, :2], torch.tensor([20, 0], dtype=torch.int32))
    torch.testing.assert_close(gathered[0][1, :2], torch.tensor([10, 11], dtype=torch.int32))
    torch.testing.assert_close(gathered[0][2], torch.zeros_like(gathered[0][2]))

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
def test_block_table_keeps_manager_blocks_and_computes_equivalent_slots(_pin_memory) -> None:
    block_tables = Ascend310PBlockTables(
        block_sizes=[128],
        max_num_reqs=1,
        max_num_batched_tokens=4,
        max_num_blocks_per_group=[1],
        device=torch.device("cpu"),
    )
    block_tables.append_block_ids(0, ([7],), overwrite=True)
    assert block_tables.block_tables_cpu[0][0, :1].tolist() == [7]

    slots = block_tables.compute_slot_mappings(
        np.array([0], dtype=np.int32),
        np.array([0, 4], dtype=np.int32),
        np.array([0, 63, 64, 127], dtype=np.int64),
        num_tokens_padded=4,
    )
    # Manager block 7 spans contiguous 64-token kernel blocks 14 and 15.
    torch.testing.assert_close(
        slots,
        torch.tensor([[7 * 128, 7 * 128 + 63, 7 * 128 + 64, 7 * 128 + 127]], dtype=torch.int32),
    )


@pytest.mark.skipif(
    not hasattr(AttentionGroup, "_with_kernel_block_table"),
    reason="This vLLM version does not map block tables in AttentionGroup",
)
@pytest.mark.parametrize("for_capture", [False, True])
@patch("vllm_ascend._310p.worker.v2.block_table.is_pin_memory_available", return_value=False)
def test_attention_group_maps_310p_manager_block_table(_pin_memory, for_capture: bool) -> None:
    from vllm.v1.attention.backend import CommonAttentionMetadata

    block_tables = Ascend310PBlockTables(
        block_sizes=[128],
        max_num_reqs=1,
        max_num_batched_tokens=2,
        max_num_blocks_per_group=[1],
        device=torch.device("cpu"),
    )
    block_tables.append_block_ids(0, ([7],), overwrite=True)
    (manager_block_table,) = block_tables.gather_block_tables(np.array([0]), num_reqs_padded=1)
    common_metadata = CommonAttentionMetadata(
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 2], dtype=torch.int32),
        seq_lens=torch.tensor([2], dtype=torch.int32),
        num_reqs=1,
        num_actual_tokens=2,
        max_query_len=2,
        max_seq_len=128,
        block_table_tensor=manager_block_table,
        slot_mapping=torch.tensor([7 * 128, 7 * 128 + 1], dtype=torch.int32),
    )
    builder = MagicMock()
    group = AttentionGroup(
        backend=MagicMock(),
        layer_names=["layer"],
        kv_cache_spec=MagicMock(block_size=128),
        kv_cache_group_id=0,
        kernel_block_size=64,
        kernel_block_table=torch.zeros((1, 1, 2), dtype=torch.int32),
        kernel_block_offsets=torch.arange(2, dtype=torch.int32),
        metadata_builders=[builder],
    )

    if for_capture:
        group.build_metadata_for_cudagraph_capture(common_metadata)
        (received_metadata,) = builder.build_for_cudagraph_capture.call_args.args
    else:
        group.build_metadata(common_metadata)
        _, received_metadata = builder.build.call_args.args

    assert received_metadata.block_table_tensor.tolist() == [[14, 15]]
