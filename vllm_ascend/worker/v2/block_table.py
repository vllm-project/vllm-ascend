# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/block_table.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from vllm.triton_utils import triton
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.block_table import BlockTables

from vllm_ascend.ops.triton.block_table.compute_slot_mappings import (
    _compute_slot_mappings_kernel,
)

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.kvpp import KVPPBlockTable

_SLOT_MAPPING_VIEW_CACHE_SIZE = 32


class AscendBlockTables(BlockTables):
    """Block table for Ascend NPUs."""

    block_sizes_tensor: torch.Tensor
    kvpp_blocks: "KVPPBlockTable | None" = None

    def __init__(
        self,
        block_sizes: list[int],
        max_num_reqs: int,
        max_num_batched_tokens: int,
        max_num_blocks_per_group: list[int],
        device: torch.device,
        cp_size: int = 1,
        cp_rank: int = 0,
        cp_interleave: int = 1,
        slot_mapping_enabled: list[bool] | None = None,
        dcp_sharded: list[bool] | None = None,
        sliding_window_reach: list[int] | None = None,
    ):
        super().__init__(
            block_sizes,
            max_num_reqs,
            max_num_batched_tokens,
            max_num_blocks_per_group,
            device,
            cp_size=cp_size,
            cp_rank=cp_rank,
            cp_interleave=cp_interleave,
            slot_mapping_enabled=slot_mapping_enabled,
            dcp_sharded=dcp_sharded,
            sliding_window_reach=sliding_window_reach,
        )
        self._triton_block_size = 1024
        if block_sizes:
            min_block_size = min(block_sizes)
            window_size = (self._triton_block_size + min_block_size - 1) // min_block_size + 1
            self._block_table_window_size = triton.next_power_of_2(window_size)
        else:
            self._block_table_window_size = 1
        # vllm-ascend's reshape_and_cache function requires int32 slot mappings.
        del self.slot_mappings
        self.slot_mappings: torch.Tensor = torch.zeros(  # type: ignore[no-redef]
            self.num_kv_cache_groups,
            self.max_num_batched_tokens,
            dtype=torch.int32,
            device=self.device,
        )
        self._slot_mapping_views: tuple[torch.Tensor, dict[int, torch.Tensor]] | None = None

    # TODO(vllm-project/vllm#74277): Remove local slot-mapping view caching
    # (_SLOT_MAPPING_VIEW_CACHE_SIZE / _slot_mapping_views / _get_slot_mapping_view)
    # and inherit BlockTables._get_slot_mapping_view once the upstream vLLM PR is merged.
    def _get_slot_mapping_view(self, num_tokens_padded: int) -> torch.Tensor:
        slot_mappings = self.slot_mappings
        cached = self._slot_mapping_views
        if cached is None or cached[0] is not slot_mappings:
            views_by_size: dict[int, torch.Tensor] = {}
            self._slot_mapping_views = (slot_mappings, views_by_size)
        else:
            views_by_size = cached[1]
        cached_view = views_by_size.get(num_tokens_padded)
        if cached_view is not None:
            return cached_view
        if len(views_by_size) >= _SLOT_MAPPING_VIEW_CACHE_SIZE:
            views_by_size.pop(next(iter(views_by_size)))
        view = slot_mappings if slot_mappings.shape[1] == num_tokens_padded else slot_mappings[:, :num_tokens_padded]
        views_by_size[num_tokens_padded] = view
        return view

    def append_block_ids(self, req_index: int, new_block_ids: tuple[Sequence[int], ...], overwrite: bool) -> None:
        super().append_block_ids(req_index, new_block_ids, overwrite)
        if self.kvpp_blocks is not None:
            # The parent has checked the row capacity and advanced its host cursor.
            ids = new_block_ids[0]
            end = int(self.num_blocks.np[0, req_index])
            self.kvpp_blocks.update(req_index, end, ids, overwrite, self.redirect_writes_to_null_block)

    def compute_slot_mappings(
        self,
        idx_mapping: torch.Tensor,
        query_start_loc: torch.Tensor,
        positions: torch.Tensor,
        num_tokens_padded: int,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_reqs = idx_mapping.shape[0]
        num_groups = self.num_kv_cache_groups
        slot_mappings = self.slot_mappings if out is None else out
        view = out[:, :num_tokens_padded] if out is not None else self._get_slot_mapping_view(num_tokens_padded)
        if num_groups == 0:
            return view
        slot_mapping_enabled = self.slot_mapping_enabled
        _compute_slot_mappings_kernel[(num_groups, num_reqs + 1)](
            slot_mappings.shape[1],
            idx_mapping,
            query_start_loc,
            positions,
            self.block_table_ptrs,
            self.block_table_strides,
            self.block_sizes_tensor,
            slot_mappings,
            slot_mappings.stride(0),
            self.cp_rank,
            CP_SIZE=self.cp_size,
            CP_INTERLEAVE=self.cp_interleave,
            PAD_ID=PAD_SLOT_ID,
            TRITON_BLOCK_SIZE=self._triton_block_size,
            BLOCK_TABLE_WINDOW_SIZE=self._block_table_window_size,
            slot_mapping_enabled=slot_mapping_enabled,
            HAS_SLOT_MAPPING_ENABLED=True,
            dcp_sharded=self.dcp_sharded,
        )
        return view
