# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise production NOVA-KV split sizes and short-prefill query grouping."""

import pytest
import torch

pytest.importorskip("torch_npu")

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG

pytestmark = pytest.mark.skipif(not (HAS_TILELANG and is_950()), reason="requires TileLang on Ascend 950")


@pytest.fixture
def device():
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    torch.npu.set_device(0)
    selected = torch.device("npu", 0)
    reset_workspace_manager()
    init_workspace_manager(selected)
    try:
        yield selected
    finally:
        reset_workspace_manager()


@pytest.mark.parametrize(
    "batch,groups,query_tokens,batch_invariant,context",
    [(1, 6, 2, False, 65536), (1, 4, 4, True, 65536), (4, 6, 1, False, 65536), (1, 6, 1, False, 262272)],
)
def test_production_splits_and_padded_table(device, batch, groups, query_tokens, batch_invariant, context):
    from vllm_ascend.ops.tilelang.nova_kv import NovaKVDecode

    # Zero keys produce uniform attention. Assign each physical page a
    # different V center so an incorrect stride, page ID or merge is visible.
    heads, page, pages = 2, 128, 40
    width = context // page
    group_rows = groups * query_tokens
    model = NovaKVDecode(context, batch, heads, groups, device, 1 / 16, batch_invariant)
    key = torch.zeros((pages, heads, 64, page), dtype=torch.uint8, device=device)
    value = torch.arange(pages, dtype=torch.int32).byte().view(pages, 1, 1, 1).expand_as(key).contiguous().to(device)
    scales = torch.ones((pages, heads, 3, page), dtype=torch.bfloat16, device=device)
    centers = torch.zeros((2 * heads, 64, 256, 4), dtype=torch.float16)
    # Use binary fractions, keeping the CPU mean independent of FP16 rounding.
    centers[heads:] = torch.arange(256).view(1, 1, -1, 1) / 64
    books = centers.to(device)
    ids = (torch.arange(width + 7) + torch.arange(batch)[:, None] * 7).int() % pages
    table = ids.to(device)[:, :width]
    query = torch.ones((batch, heads, group_rows, 256), dtype=torch.float32, device=device)
    mean = torch.zeros_like(query[..., 0]).contiguous()
    output_address = None
    for size in (0, 1023, 1024, 1025, 4095, 4096, 4097):
        starts = torch.arange(batch, dtype=torch.int32) * 129
        if context > 262144:
            # Exercise the last partial split without materializing a full dense prefix.
            starts += 262144 - 4096
        ends = starts + size
        out, lse = model(query, mean, (key, value, scales), books, table, starts.to(device), ends.to(device))
        if output_address is None:
            output_address = out.data_ptr()
        assert out.data_ptr() == output_address
        expected = torch.zeros(batch)
        for row in range(batch):
            if size:
                positions = torch.arange(int(starts[row]), int(ends[row]))
                expected[row] = ids[row, positions // page].float().mean() / 64
        torch.testing.assert_close(out.cpu(), expected.view(batch, 1, 1, 1).expand_as(out), atol=3e-5, rtol=1e-4)
        log_length = torch.tensor(float(size)).log()
        torch.testing.assert_close(lse.cpu(), log_length.expand_as(lse), atol=1e-5, rtol=1e-5)
