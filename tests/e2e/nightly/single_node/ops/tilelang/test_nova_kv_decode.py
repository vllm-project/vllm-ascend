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
    "batch,heads,groups,query_tokens,batch_invariant,context",
    [
        (1, 4, 6, 2, False, 65536),
        (1, 4, 4, 4, True, 65536),
        (4, 4, 6, 1, False, 65536),
        (1, 4, 6, 1, False, 262272),
        (4, 2, 6, 1, False, 65536),
        (4, 1, 6, 1, False, 65536),
        (4, 1, 3, 1, False, 65536),
        (1, 1, 3, 1, False, 8192),
    ],
)
def test_production_splits_and_padded_table(device, batch, heads, groups, query_tokens, batch_invariant, context):
    from vllm_ascend.ops.tilelang.nova_kv import NovaKVDecode
    from vllm_ascend.quantization.methods.kv_cache.nova_kv.cache import SLOT_BYTES
    from vllm_ascend.quantization.methods.kv_cache.nova_kv.gqa import pack_decode_planes

    # Zero keys produce uniform attention. Assign each physical page a
    # different V center so an incorrect stride, page ID or merge is visible.
    page, pages = 128, 40
    width = context // page
    group_rows = groups * query_tokens
    model = NovaKVDecode(context, batch, heads, groups, device, 1 / 16, batch_invariant)
    # Model the last layer of a 16-layer BLNHC page. K, V and BF16 scale planes
    # share one storage with distinct nonzero offsets and a large page stride.
    layer_bytes = heads * page * SLOT_BYTES
    backing = torch.empty((pages, 16 * layer_bytes), dtype=torch.uint8, device=device)
    layer = backing[:, -layer_bytes:]
    payload = heads * 64 * page
    key = layer[:, :payload].view(pages, heads, 64, page).zero_()
    value = layer[:, payload : 2 * payload].view_as(key)
    page_ids = torch.arange(pages, dtype=torch.int32).byte().view(pages, 1, 1, 1)
    value.copy_(page_ids.expand_as(key).contiguous().to(device))
    scales = layer[:, 2 * payload :].view(torch.bfloat16).view(pages, heads, 2, page).fill_(1)
    centers = torch.zeros((2 * heads, 64, 256, 4), dtype=torch.float16)
    # Use binary fractions, keeping the CPU mean independent of FP16 rounding.
    # Head-specific offsets detect cross-head reuse of a resident V table.
    offsets = torch.arange(heads) / 16
    centers[heads:] = torch.arange(256).view(1, 1, -1, 1) / 64 + offsets.view(-1, 1, 1, 1)
    books = centers.to(device)
    planes = pack_decode_planes(books) if query_tokens == 1 and groups in (3, 6) and not batch_invariant else None
    ids = (torch.arange(width + 7) + torch.arange(batch)[:, None] * 7).int() % pages
    table = ids.to(device)[:, :width]
    query = torch.ones((batch, heads, group_rows, 256), dtype=torch.float32, device=device)
    # Unique mean corrections detect swapped rows and out-of-range GQA3
    # reads without changing the uniform attention distribution.
    bias = torch.arange(batch * heads * group_rows, dtype=torch.float32).reshape(batch, heads, group_rows)
    mean = (bias / 8).to(device)
    output_address = None
    for size in (0, 1023, 1024, 1025, 4095, 4096, 4097):
        starts = torch.arange(batch, dtype=torch.int32) * 129
        if context > 262144:
            # Exercise the last partial split without materializing a full dense prefix.
            starts += 262144 - 4096
        ends = starts + size
        args = (query, mean, (key, value, scales), books, table, starts.to(device), ends.to(device))
        out, lse = model(*args)
        if output_address is None:
            output_address = out.data_ptr()
        assert out.data_ptr() == output_address
        expected = torch.zeros(batch, heads)
        for row in range(batch):
            if size:
                positions = torch.arange(int(starts[row]), int(ends[row]))
                expected[row] = ids[row, positions // page].float().mean() / 64 + offsets
        torch.testing.assert_close(out.cpu(), expected.view(batch, heads, 1, 1).expand_as(out), atol=3e-5, rtol=1e-4)
        log_length = torch.tensor(float(size)).log()
        torch.testing.assert_close(lse.cpu(), log_length + bias / 128, atol=1e-5, rtol=1e-5)
        if planes is not None:
            # Both UB staging and the >128-split GM merge must skip untouched splits.
            reference, reference_lse = out.cpu(), lse.cpu()
            fast_out, fast_lse = model(*args, planes=planes)
            torch.testing.assert_close(fast_out.cpu(), reference, atol=0, rtol=0)
            torch.testing.assert_close(fast_lse.cpu(), reference_lse, atol=0, rtol=0)
