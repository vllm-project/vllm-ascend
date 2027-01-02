# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

import pytest
import torch

from vllm_ascend.attention.context_parallel import sfa_dcp_utils
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.dcp import sfa_dcp_table


@pytest.mark.parametrize(
    "rows,local_cols,dcp,sub_blocks,dtype",
    [
        (1, 138, 8, 6, torch.int32),
        (30, 138, 8, 6, torch.int64),
        (32, 138, 8, 6, torch.int32),
        (33, 138, 8, 6, torch.int32),
        (17, 129, 2, 1, torch.int32),
        (3, 32, 4, 2, torch.int64),
    ],
)
def test_replicated_table(rows, local_cols, dcp, sub_blocks, dtype):
    cols = local_cols * dcp
    source = torch.arange(rows * (local_cols + 8), dtype=torch.int32).view(rows, -1) - 7
    local = source.npu()[:, :local_cols]
    output = torch.full((rows, cols + 8), -99, dtype=torch.int32, device="npu")
    view = output[:, :cols]
    columns = torch.arange(cols, dtype=torch.int32).npu()
    lengths = torch.empty(rows, dtype=dtype, device="npu")
    supported = get_current_hardware_profile().supports(HardwareCapability.SFA_DCP_REPLICATED_TABLE)
    fused = supported and rows <= 32
    for step in range(2):
        active = torch.arange(rows) % 2 == step
        lengths.copy_(active)
        local.copy_(source[:, :local_cols] + step)
        with patch.object(sfa_dcp_table, "_replicated_table_kernel") as dispatch:
            dispatch.__getitem__.side_effect = sfa_dcp_table._OWNER.kernel.__getitem__
            result = sfa_dcp_utils.build_sfa_dcp_replicated_block_table(local, lengths, view, columns, dcp, sub_blocks)
        assert result is view
        assert dispatch.__getitem__.call_count == int(fused)
        expected = torch.zeros((rows, cols), dtype=torch.int32)
        for col in range(cols):
            group, within = divmod(col, dcp * sub_blocks)
            rank, sub = divmod(within, sub_blocks)
            page = source[:, group * sub_blocks + sub] + step
            expected[active, col] = ((page // sub_blocks * dcp + rank) * sub_blocks + page % sub_blocks)[active]
        torch.testing.assert_close(view.cpu(), expected)
        assert (output[:, cols:].cpu() == -99).all()


def test_declined_dispatch_preserves_table():
    local = torch.ones((2, 8), dtype=torch.int32, device="npu")
    lengths = torch.ones(2, dtype=torch.int32, device="npu")
    columns = torch.arange(16, dtype=torch.int32, device="npu")
    output = torch.full((2, 16), -9, dtype=torch.int32, device="npu")
    for source in (local[:0], local.long(), local.t(), local.cpu(), local[:, ::2]):
        assert not sfa_dcp_table.try_build_replicated_table(source, lengths, columns, output, 2, 1)
        assert (output.cpu() == -9).all()
    result = sfa_dcp_utils.build_sfa_dcp_replicated_block_table(local.long(), lengths, output, columns, 2, 1)
    torch.testing.assert_close(result.cpu(), (2 + torch.arange(16, dtype=torch.int32) % 2).expand(2, -1))
