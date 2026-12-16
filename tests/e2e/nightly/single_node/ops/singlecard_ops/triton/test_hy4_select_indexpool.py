# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.hy_v4_flash import encode_indexpool_fp8 as pack_c8_queries_ops
from vllm_ascend.ops.triton.hy_v4_flash import select_indexpool as select_indexpool_ops

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize("batch,quantized", [(1, False), (1, True), (16, False), (16, True), (32, False), (32, True)])
@torch.inference_mode()
def test_cann_indexpool_keeps_request_topk_and_partial_group(batch, quantized):
    queries, heads, width, groups, page, budget, ratio = 6, 16, 128, 640, 16, 511, 4
    ranks = (torch.arange(groups)[None] + 17 * torch.arange(batch)[:, None]).remainder(groups)
    # Adjacent ranks remain distinct after BF16/FP8 rounding, avoiding a tie
    # oracle that would incorrectly require one particular valid TopK order.
    keys = (1.125 ** ranks.float()).bfloat16()[..., None].expand(-1, -1, width).contiguous()
    table = torch.arange(batch * (groups // page), dtype=torch.int32).reshape(batch, -1).flip(1).contiguous()
    pages = torch.empty(batch * groups // page, page, 1, width, dtype=torch.bfloat16, device="npu")
    pages[table.flatten().long().to("npu")] = keys.reshape(-1, page, 1, width).to("npu")
    scales = None
    if quantized:
        codes, scales = pack_c8_queries_ops.pack_c8_queries(pages)
        pages, scales = codes, scales.reshape(-1, page, 1)
    end = torch.tensor([min((511 + i % 3 * 64) * ratio + 2, groups * ratio - 1) for i in range(batch)])
    visible = end[:, None] - torch.arange(queries - 1, -1, -1)
    visible[0, 0] = -1
    query = torch.full((batch * queries, heads, width), 1 / width, dtype=torch.bfloat16, device="npu")
    weights = torch.ones(batch, queries, heads, device="npu")
    expected = torch.full((batch, queries, (budget + 1) * ratio), -1, dtype=torch.int64)
    for request in range(batch):
        for row in range(queries):
            position = int(visible[request, row])
            cutoff = position // ratio
            if cutoff <= budget:
                length = max(0, position + 1)
                expected[request, row, :length] = torch.arange(length)
            else:
                chosen = ranks[request, :cutoff].argsort()[-budget:].sort().values
                expected[request, row, : budget * ratio] = (chosen[:, None] * ratio + torch.arange(ratio)).flatten()
                tail = cutoff * ratio + torch.arange(ratio)
                expected[request, row, budget * ratio :] = tail.masked_fill(tail > position, -1)
    table, visible = table.to("npu"), visible.to("npu")
    if quantized:
        actual = select_indexpool_ops.select_pages(query, weights, pages, table, visible, groups, scales=scales)
    else:
        # The BF16 accuracy policy calls CANN one request at a time.
        actual = torch.cat(
            [
                select_indexpool_ops.select_pages(
                    query.reshape(batch, queries, heads, width)[request],
                    weights[request : request + 1],
                    pages,
                    table[request : request + 1],
                    visible[request : request + 1],
                    groups,
                )
                for request in range(batch)
            ]
        )
    assert torch.equal(actual.cpu(), expected)
