# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch

from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.hy_v4_flash.prepare_paged_c8_metadata import prepare_paged_c8_metadata

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize(("batch", "page_count", "column_stride"), [(2, 32, 1), (3, 2080, 2)])
@torch.inference_mode()
def test_paged_c8_metadata_matches_reference(batch, page_count, column_stride):
    queries, block_size = 6, 64
    count = batch * queries
    selected = torch.full((batch, queries, 2048 + queries), -1, dtype=torch.int32)
    positions = torch.arange(queries, dtype=torch.int32).expand(batch, -1).clone()
    positions[:-1] += 75
    selected[:-1, :, 0] = 3
    selected[:-1, :, 2] = 66
    causal = torch.tril(torch.ones(queries, queries, dtype=torch.bool))
    selected[:-1, :, -queries:] = (75 + torch.arange(queries)).masked_fill(~causal, -1)
    selected[0, 1, -queries] = -1
    table = torch.arange(batch * page_count * column_stride, device="npu", dtype=torch.int32)
    table = table.view(batch, -1)[:, ::column_stride]
    scratch_page = batch * page_count * column_stride

    indices, tables, lengths, live, slots = prepare_paged_c8_metadata(
        selected.npu(), positions.npu(), table, block_size, scratch_page, index_alignment=SFA_QSFA_TILE_SIZE
    )

    history = selected[:, :, :-queries].clone()
    history[:-1, :, 1] = 66
    history[:, :, 2] = -1
    local = torch.full_like(history, -1)
    local[:-1, :, :queries] = torch.arange(queries).masked_fill(~causal, -1)
    local[0, 1, :2] = torch.tensor([1, -1], dtype=torch.int32)
    torch.testing.assert_close(indices.view(2 * count, -1).cpu(), torch.cat((history, local)).flatten(0, 1))
    scratch_pages = scratch_page + torch.arange(batch, dtype=torch.int32)
    expected_tables = torch.cat((table.cpu(), scratch_pages[:, None].expand(-1, page_count)))
    torch.testing.assert_close(tables.cpu(), expected_tables.repeat_interleave(queries, dim=0))
    expected_slots = scratch_pages.long()[:, None] * block_size + torch.arange(queries)
    torch.testing.assert_close(slots.cpu(), expected_slots.flatten())
    history_lengths = positions[:, :1].clamp_min(1).expand(-1, queries)
    torch.testing.assert_close(
        lengths.cpu(), torch.cat((history_lengths.flatten(), torch.full_like(positions.flatten(), queries)))
    )
    live_queries = (torch.arange(batch) < batch - 1).repeat_interleave(queries).repeat(2)
    torch.testing.assert_close(live.cpu(), live_queries)
