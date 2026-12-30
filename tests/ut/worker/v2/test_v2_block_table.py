# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.block_table import BlockTables

from vllm_ascend.worker.v2.block_table import AscendBlockTables

_TRITON_BLOCK_SIZE = 1024


def _parent_init(
    self,
    block_sizes,
    max_num_reqs,
    max_num_batched_tokens,
    max_num_blocks_per_group,
    device,
    cp_size=1,
    cp_rank=0,
    cp_interleave=1,
    slot_mapping_enabled=None,
    dcp_sharded=None,
    sliding_window_reach=None,
):
    self.block_sizes = block_sizes
    self.num_kv_cache_groups = len(block_sizes)
    self.max_num_batched_tokens = max_num_batched_tokens
    self.device = device
    self.cp_size = cp_size
    self.cp_rank = cp_rank
    self.cp_interleave = cp_interleave
    self.slot_mapping_enabled = slot_mapping_enabled
    self.dcp_sharded = dcp_sharded
    self._sliding_window_reach = sliding_window_reach
    self.block_tables = [SimpleNamespace(gpu=torch.zeros(2, 8))]
    self.block_table_ptrs = MagicMock()
    self.block_table_strides = MagicMock()
    self.block_sizes_tensor = MagicMock()
    self.slot_mappings = object()


def _init_tables(*args, next_power_of_2=16, **kwargs):
    with (
        patch.object(BlockTables, "__init__", _parent_init),
        patch(
            "vllm_ascend.worker.v2.block_table.triton.next_power_of_2",
            return_value=next_power_of_2,
            create=True,
        ),
    ):
        return AscendBlockTables(*args, **kwargs)


def test_init_rebuilds_int32_slots_without_kernel_sizes():
    tables = _init_tables([4], 2, 8, [4], torch.device("cpu"))
    assert not hasattr(tables, "kernel_block_sizes")
    assert tables.slot_mappings.dtype == torch.int32
    assert tables.slot_mappings.shape == (1, 8)
    if hasattr(tables, "_triton_block_size"):
        assert tables._triton_block_size == _TRITON_BLOCK_SIZE
    if hasattr(tables, "_block_table_window_size"):
        assert tables._block_table_window_size == 16
    if hasattr(tables, "_block_table_pad_size"):
        assert tables._block_table_pad_size == 16


def test_init_uses_upstream_positional_cp_arguments():
    # cp_size follows device in the upstream interface.
    tables = _init_tables([8], 2, 4, [2], torch.device("cpu"), 2, 1, 4)
    assert tables.block_sizes == [8]
    assert tables.cp_size == 2
    assert tables.cp_rank == 1
    assert tables.cp_interleave == 4
    assert not hasattr(tables, "kernel_block_sizes")


def test_init_forwards_per_group_options():
    seen: dict[str, Any] = {}

    def recording_init(self, *args, **kwargs):
        seen["args"] = args
        seen["kwargs"] = kwargs
        _parent_init(self, *args, **kwargs)

    enabled = [True, False]
    sharded = [True, False]
    sliding_window_reach = [0, 8]
    with (
        patch.object(BlockTables, "__init__", recording_init),
        patch(
            "vllm_ascend.worker.v2.block_table.triton.next_power_of_2",
            return_value=16,
            create=True,
        ),
    ):
        tables = AscendBlockTables(
            [4, 4],
            2,
            8,
            [4, 8],
            torch.device("cpu"),
            slot_mapping_enabled=enabled,
            dcp_sharded=sharded,
            sliding_window_reach=sliding_window_reach,
        )
    assert seen["kwargs"]["slot_mapping_enabled"] is enabled
    assert seen["kwargs"]["dcp_sharded"] is sharded
    assert tables._sliding_window_reach is sliding_window_reach


def test_init_forwards_single_group_slot_mapping_enabled():
    seen: dict[str, Any] = {}

    def recording_init(self, *args, **kwargs):
        seen["args"] = args
        seen["kwargs"] = kwargs
        _parent_init(self, *args, **kwargs)

    with (
        patch.object(BlockTables, "__init__", recording_init),
        patch(
            "vllm_ascend.worker.v2.block_table.triton.next_power_of_2",
            return_value=16,
            create=True,
        ),
    ):
        AscendBlockTables([4], 2, 8, [4], torch.device("cpu"), slot_mapping_enabled=[True])
    assert seen["kwargs"]["slot_mapping_enabled"] == [True]


def _make_uninitialized_tables():
    tables = AscendBlockTables.__new__(AscendBlockTables)
    tables.num_kv_cache_groups = 2
    tables.slot_mappings = torch.zeros(2, 6, dtype=torch.int32)
    tables.block_table_ptrs = MagicMock(name="ptrs")
    tables.block_table_strides = MagicMock(name="strides")
    tables.block_sizes_tensor = MagicMock(name="sizes")
    tables.kernel_block_sizes_tensor = MagicMock(name="kernel_sizes")
    tables.slot_mapping_enabled = MagicMock(name="enabled")
    tables.dcp_sharded = torch.tensor([True, False])
    tables.cp_rank = 1
    tables.cp_size = 2
    tables.cp_interleave = 4
    tables._triton_block_size = _TRITON_BLOCK_SIZE
    tables._block_table_window_size = 16
    tables._block_table_pad_size = 16
    tables._slot_mapping_views = None
    return tables


def test_compute_slot_mappings_launches_kernel_and_honors_out():
    tables = _make_uninitialized_tables()
    idx_mapping = torch.tensor([0, 1], dtype=torch.int32)
    query_start_loc = torch.tensor([0, 1, 2], dtype=torch.int32)
    positions = torch.zeros(6, dtype=torch.int64)
    custom_out = torch.full((2, 6), 7, dtype=torch.int32)
    kernel = MagicMock()

    with (
        patch("vllm_ascend.worker.v2.block_table._compute_slot_mappings_kernel", kernel),
    ):
        sliced = tables.compute_slot_mappings(idx_mapping, query_start_loc, positions, 3)
        assert tables._slot_mapping_views is not None
        cached_keys_after_first = set(tables._slot_mapping_views[1].keys())
        reused = tables.compute_slot_mappings(idx_mapping, query_start_loc, positions, 4, out=custom_out)
        cached_keys_after_out = set(tables._slot_mapping_views[1].keys())
        sliced_again = tables.compute_slot_mappings(idx_mapping, query_start_loc, positions, 3)

    kernel.__getitem__.assert_called_with((2, 3))
    assert kernel.__getitem__.call_count == 3
    kwargs = kernel.__getitem__.return_value.call_args.kwargs
    assert kwargs["PAD_ID"] == PAD_SLOT_ID
    assert kwargs["CP_SIZE"] == 2
    assert kwargs["DIRECT_SINGLE_TOKEN"] is False
    assert kwargs["CP_INTERLEAVE"] == 4
    if "USE_BLOCK_TABLE_STAGING" in kwargs:
        assert kwargs["USE_BLOCK_TABLE_STAGING"] is True
    if "BLOCK_TABLE_WINDOW_SIZE" in kwargs:
        assert kwargs["BLOCK_TABLE_WINDOW_SIZE"] == 16
        assert kwargs["TRITON_BLOCK_SIZE"] == _TRITON_BLOCK_SIZE
        assert kwargs["HAS_SLOT_MAPPING_ENABLED"] is True
    assert sliced.shape == (2, 3)
    assert sliced_again is sliced
    assert cached_keys_after_first == {3}
    assert cached_keys_after_out == {3}
    assert reused.shape == (2, 4)
    assert reused.data_ptr() == custom_out.data_ptr()


def test_compute_slot_mappings_caches_multiple_buckets_and_rebinds():
    tables = _make_uninitialized_tables()
    idx_mapping = torch.tensor([0, 1], dtype=torch.int32)
    query_start_loc = torch.tensor([0, 1, 2], dtype=torch.int32)
    positions = torch.zeros(6, dtype=torch.int64)
    kernel = MagicMock()

    with patch("vllm_ascend.worker.v2.block_table._compute_slot_mappings_kernel", kernel):
        view_3 = tables.compute_slot_mappings(idx_mapping, query_start_loc, positions, 3)
        view_4 = tables.compute_slot_mappings(idx_mapping, query_start_loc, positions, 4)
        view_full = tables.compute_slot_mappings(idx_mapping, query_start_loc, positions, 6)
        assert tables.compute_slot_mappings(idx_mapping, query_start_loc, positions, 3) is view_3
        assert tables.compute_slot_mappings(idx_mapping, query_start_loc, positions, 4) is view_4
        assert view_full is tables.slot_mappings

        replacement = torch.zeros(2, 6, dtype=torch.int32)
        tables.slot_mappings = replacement
        rebound = tables.compute_slot_mappings(idx_mapping, query_start_loc, positions, 3)
        assert rebound is not view_3
        assert rebound.data_ptr() == replacement.data_ptr()


def test_compute_slot_mappings_passes_enabled_mask_on_newer_vllm():
    tables = _make_uninitialized_tables()
    enabled = tables.slot_mapping_enabled
    idx_mapping = torch.tensor([0, 1], dtype=torch.int32)
    query_start_loc = torch.tensor([0, 1, 2], dtype=torch.int32)
    positions = torch.zeros(6, dtype=torch.int64)
    kernel = MagicMock()

    with (
        patch("vllm_ascend.worker.v2.block_table._compute_slot_mappings_kernel", kernel),
    ):
        tables.compute_slot_mappings(idx_mapping, query_start_loc, positions, 3)

    kwargs = kernel.__getitem__.return_value.call_args.kwargs
    assert kwargs["HAS_SLOT_MAPPING_ENABLED"] is True
    assert kwargs["dcp_sharded"] is tables.dcp_sharded
    assert kwargs["slot_mapping_enabled"] is enabled


def test_init_block_table_layout_tensors_builds_distinct_sizes():
    tables = AscendBlockTables.__new__(AscendBlockTables)
    tables.block_sizes = [16, 32]
    tables.kernel_block_sizes = [8, 8]
    tables.device = torch.device("cpu")
    tables.block_tables = [SimpleNamespace(gpu=torch.zeros(2, 8)) for _ in range(2)]
    tables.input_block_tables = [torch.zeros(2, 8) for _ in range(2)]
    tables._slot_mapping_enabled = [True, False]
    # vLLM main's ``init_block_table_layout_tensors`` reads this; ``__init__``
    # normally sets it, but this stub bypasses ``__init__``.
    tables._sliding_window_reach = [0, 0]
    tables.init_block_table_layout_tensors()
    # vLLM main dropped `kernel_block_sizes`; AscendBlockTables builds the
    # kernel-block tensor in __init__ instead.
    assert not hasattr(tables, "kernel_block_sizes_tensor")
    assert torch.equal(tables.block_sizes_tensor, torch.tensor([16, 32], dtype=torch.int32))
    assert tables.block_sizes_tensor.device.type == "cpu"


def test_init_block_table_layout_tensors_keeps_main_contract():
    tables = AscendBlockTables.__new__(AscendBlockTables)
    original = torch.tensor([8, 8], dtype=torch.int32)
    tables.block_sizes = [16, 32]
    tables.device = torch.device("cpu")
    tables.block_sizes_tensor = original

    with (
        patch.object(BlockTables, "init_block_table_layout_tensors", lambda self: None),
    ):
        tables.init_block_table_layout_tensors()

    assert tables.block_sizes_tensor is original
    assert not hasattr(tables, "kernel_block_sizes_tensor")
