# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.ops.triton.hy_v4_flash.compact_draft_c8_rows import compact_draft_c8_rows

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize("batch", [1, 8, 16, 32])
@torch.inference_mode()
def test_draft_c8_compaction_stable_order(batch):
    # The five-token draft proposes six query positions including the anchor.
    queries, history = 6, 1024
    candidates = history + queries
    generator = torch.Generator().manual_seed(1024)
    rows = torch.randint(256, (batch, candidates, C8_ROW_BYTES), dtype=torch.uint8, generator=generator)
    selected = torch.arange(candidates).expand(batch, queries, -1).clone()
    selected[:, :, :history:3] = -1
    offsets = torch.arange(queries)
    selected[..., -queries:].masked_fill_(offsets[None, :] > offsets[:, None], -1)
    selected[0] = -1
    rows_npu, selected_npu = rows.to("npu"), selected.to("npu")
    for sharing in (False, True):
        packed, indices, lengths, active = compact_draft_c8_rows(rows_npu, selected_npu, share_history=sharing)
        packed, indices, lengths, active = (x.cpu() for x in (packed, indices, lengths, active))
        torch.testing.assert_close(rows_npu.cpu(), rows, rtol=0, atol=0)
        torch.testing.assert_close(selected_npu.cpu(), selected, rtol=0, atol=0)
        for request in range(batch):
            for query in range(queries):
                output = request * queries + query
                valid = selected[request, query] >= 0
                count = int(valid.sum())
                assert lengths[output] == max(count, 1)
                assert active[output] == (count > 0)
                expected_indices = torch.arange(candidates, dtype=torch.int32)
                expected_indices[max(count, 1) :] = -1
                torch.testing.assert_close(indices[output, 0, 0], expected_indices, rtol=0, atol=0)
                if count:
                    actual_rows = packed[request if sharing else output, :count]
                    torch.testing.assert_close(actual_rows, rows[request, valid], rtol=0, atol=0)
