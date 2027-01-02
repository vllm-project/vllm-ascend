# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""310P manager tables and per-attention-group kernel-page mapping."""

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend._310p.attention.attention_v1 import AscendAttentionBackend310
from vllm_ascend._310p.worker.v2.block_table import Ascend310PBlockTables
from vllm_ascend.worker.utils import prepare_ascend_kernel_block_sizes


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
def test_block_table_keeps_manager_block_ids(_pin_memory) -> None:
    block_tables = Ascend310PBlockTables(
        block_sizes=[128],
        max_num_reqs=1,
        max_num_batched_tokens=2,
        max_num_blocks_per_group=[1],
        device=torch.device("cpu"),
    )
    block_tables.append_block_ids(0, ([7],), overwrite=True)
    assert block_tables.block_tables_cpu[0][0, :1].tolist() == [7]
    assert block_tables.num_blocks_np[0, 0] == 1
    assert block_tables.block_tables_cpu[0].shape == (1, 1)
    slots = block_tables.compute_slot_mappings(np.array([0]), np.array([0, 2]), np.array([63, 64]), num_tokens_padded=2)
    assert slots.tolist() == [[959, 960]]


@pytest.mark.skipif(
    not hasattr(AttentionGroup, "_with_kernel_block_table"),
    reason="This vLLM version does not map block tables in AttentionGroup",
)
@pytest.mark.parametrize("for_capture", [False, True])
@patch("vllm_ascend._310p.worker.v2.block_table.is_pin_memory_available", return_value=False)
def test_attention_metadata_maps_manager_blocks_per_group(_pin_memory, for_capture: bool) -> None:
    block_tables = Ascend310PBlockTables(
        block_sizes=[128],
        max_num_reqs=1,
        max_num_batched_tokens=2,
        max_num_blocks_per_group=[1],
        device=torch.device("cpu"),
    )
    block_tables.append_block_ids(0, ([7],), overwrite=True)
    (manager_table,) = block_tables.gather_block_tables(np.array([0]), num_reqs_padded=1)

    @dataclass
    class BlockMetadata:
        block_table_tensor: torch.Tensor

    common_metadata = BlockMetadata(manager_table)
    groups = []
    for kernel_size, expected in ((128, [[7]]), (64, [[14, 15]])):
        builder = MagicMock()
        builder_cls = MagicMock(return_value=builder, requires_block_table_width=False)
        group = AttentionGroup(
            backend=AscendAttentionBackend310,
            layer_names=["layer"],
            kv_cache_spec=AttentionSpec(
                block_size=128, num_kv_heads=1, head_size=256 if kernel_size == 64 else 128, dtype=torch.float16
            ),
            kv_cache_group_id=0,
        )
        groups.append(group)
        with patch.object(AscendAttentionBackend310, "get_builder_cls", return_value=builder_cls):
            group.create_metadata_builders(
                SimpleNamespace(
                    scheduler_config=SimpleNamespace(max_num_seqs=1),
                    parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
                ),
                torch.device("cpu"),
                kernel_block_size=128,
                kv_cache_group=SimpleNamespace(max_num_blocks_per_req=lambda _: 1),
            )
        assert builder_cls.call_args.args[0].block_size == kernel_size
        storage = group.kernel_block_table.data_ptr() if group.kernel_block_table is not None else None
        for _ in range(2):
            if for_capture:
                group.build_metadata_for_cudagraph_capture(common_metadata)
                (received_metadata,) = builder.build_for_cudagraph_capture.call_args.args
            else:
                group.build_metadata(common_metadata)
                _, received_metadata = builder.build.call_args.args
            assert received_metadata.block_table_tensor.tolist() == expected
            if group.kernel_block_table is not None:
                assert group.kernel_block_table.data_ptr() == storage
        assert manager_table.tolist() == [[7]]

    @dataclass
    class CacheConfig:
        kv_cache_groups: list

    cache_group = SimpleNamespace(block_size=128, kv_cache_specs={"layer": groups[0].kv_cache_spec})
    assert prepare_ascend_kernel_block_sizes(CacheConfig([cache_group]), [groups]) == [128]
