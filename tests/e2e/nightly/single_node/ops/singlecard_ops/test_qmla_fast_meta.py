# SPDX-License-Identifier: Apache-2.0
from itertools import groupby

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend 950")


def reference(lengths, active, heads, cores, grouped, query_len=1):
    # Enumerate M/KV tiles on CPU and assign each by its cumulative work.
    rows = max(active, 1) if grouped else len(lengths)
    sections = min(rows, 8) if grouped and rows <= 64 else rows
    if grouped and heads == 96 and rows == 64:
        sections = 2
    fa = torch.zeros(sections, cores, 16, dtype=torch.int32)
    fd = torch.zeros(sections, 2 * cores, 16, dtype=torch.int32)
    header = torch.zeros(16, dtype=torch.int32)
    header[:6] = torch.tensor([sections, 0, 64, 256, cores, 2 * cores])
    header[15] = any(length == 0 for length in lengths[:active])

    query_rows = heads * query_len
    for section in range(sections):
        begin, end = section * rows // sections, (section + 1) * rows // sections
        work = []
        for b in range(begin, min(end, active)):
            for m in range((query_rows + 63) // 64):
                tiles = (lengths[b] + 255) // 256
                weight = 9 if min(64, query_rows - 64 * m) > 32 else 8
                work.extend((b, m, k, weight) for k in range(tiles))
        total = sum(tile[3] for tile in work)
        prefix = 0
        by_core = []
        for b, m, k, weight in work:
            by_core.append((prefix * cores // total, b, m, k))
            prefix += weight

        fragments = {}
        for core, tiles in groupby(by_core, key=lambda tile: tile[0]):
            items = list(tiles)
            _, b, m, k = items[-1]
            stop = [b, m, k + 1]
            if stop[2] == (lengths[b] + 255) // 256:
                stop = [b, m + 1, 0] if (m + 1) * 64 < query_rows else [b + 1, 0, 0]
            fa[section, core, :6] = torch.tensor([*items[0][1:], *stop])
            for key, _ in groupby(items, key=lambda tile: tile[1:3]):
                fragments.setdefault(key, []).append(core)

        splits = [(key, owners) for key, owners in fragments.items() if len(owners) > 1]
        if not splits:
            continue
        header[1] = 1
        heights = [min(64, query_rows - m * 64) for (_, m), _ in splits]
        total_rows = sum(heights)
        lanes = min(cores * 2, total_rows)
        # Apportion reduction lanes by tile height, giving leftover lanes to earlier tiles.
        counts = [lanes * height // total_rows for height in heights]
        extra_lanes = lanes - sum(counts)
        fd_lane = ws_start = 0
        first_slot = {}
        for i, ((b, m), owners) in enumerate(splits):
            for slot, core in enumerate(owners, start=ws_start):
                first_slot.setdefault(core, slot)
            count = counts[i] + (i < extra_lanes)
            width, extra = divmod(heights[i], count)
            for lane in range(count):
                fd[section, fd_lane, :6] = torch.tensor(
                    [b, m, ws_start, len(owners), lane * width + min(lane, extra), width + (lane < extra)]
                )
                fd_lane += 1
            ws_start += len(owners)
        for core, slot in first_slot.items():
            fa[section, core, 6] = slot
    return torch.cat((header, fa.flatten(), fd.flatten()))


@pytest.mark.parametrize(
    "name,batch,active,heads,kv_len,with_used,query_len",
    [
        ("qmla_fast_meta", 1, 1, 96, 256, False, 1),
        ("qmla_fast_meta", 12, 12, 96, 1, True, 1),
        ("dcp_fast_flash_mla_meta", 12, 9, 12, 257, False, 1),
        ("dcp_grouped_fast_flash_mla_meta", 8, 8, 12, 256, True, 1),
        ("dcp_grouped_fast_flash_mla_meta", 9, 9, 12, 257, True, 1),
        ("dcp_grouped_fast_flash_mla_meta", 64, 64, 12, 128, False, 1),
        ("dcp_grouped_fast_flash_mla_meta", 64, 64, 96, 16896, True, 3),
        ("dcp_grouped_fast_flash_mla_meta", 64, 63, 96, 128, True, 1),
        ("dcp_grouped_fast_flash_mla_meta", 64, 64, 12, 131072, True, 1),
        ("dcp_grouped_fast_flash_mla_meta", 65, 65, 12, 257, False, 1),
        ("dcp_grouped_fast_flash_mla_meta", 12, 0, 12, 256, True, 1),
    ],
)
def test_schedule(name, batch, active, heads, kv_len, with_used, query_len):
    assert enable_custom_op()
    op = getattr(torch.ops._C_ascend, name)
    lengths = [0] * batch
    if kv_len <= 256 or query_len > 1:
        lengths[:active] = [max(1, kv_len - i) for i in range(active)]
    elif active:
        lengths[active - 1] = kv_len
    live = torch.arange(batch) < active
    qlen = torch.ones(batch, dtype=torch.int32) if with_used else live.int()
    cu = torch.cat((torch.zeros(1, dtype=torch.int32), (qlen * query_len).cumsum(0, dtype=torch.int32)))
    used = (live.int() * query_len).npu() if with_used else None
    args = (torch.tensor(lengths, dtype=torch.int32).npu(), cu.npu(), used, heads)
    expected = reference(
        lengths, active, heads, torch.npu.get_device_properties(0).cube_core_num, "grouped" in name, query_len
    )
    cols = max(16384, 16 + batch * 3 * 64 * 16)
    meta_args = tuple(arg.to("meta") if isinstance(arg, torch.Tensor) else arg for arg in args)
    assert op(*meta_args).shape == (2, cols)
    result = op(*args)
    assert result.shape == (2, cols)
    assert result.dtype == torch.int32
    torch.testing.assert_close(result[0, : expected.numel()].cpu(), expected, rtol=0, atol=0)
    out = torch.full_like(result, -1)
    assert op.out(*args, out=out) is None
    torch.testing.assert_close(out[0, : expected.numel()].cpu(), expected, rtol=0, atol=0)


def test_grouped_out_graph_replay():
    assert enable_custom_op()
    op = torch.ops._C_ascend.dcp_grouped_fast_flash_mla_meta
    batch, heads = 12, 12
    lengths = torch.zeros(batch, dtype=torch.int32, device="npu")
    cu = torch.arange(batch + 1, dtype=torch.int32, device="npu")
    used = torch.ones_like(lengths)
    out = op(lengths, cu, used, heads)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        op.out(lengths, cu, used, heads, out=out)
    for active in (1, 9):
        history = [0] * batch
        history[active - 1] = 1024
        lengths.copy_(torch.tensor(history, dtype=torch.int32))
        used.copy_((torch.arange(batch) < active).int())
        graph.replay()
        expected = reference(history, active, heads, torch.npu.get_device_properties(0).cube_core_num, True)
        torch.testing.assert_close(out[0, : expected.numel()].cpu(), expected, rtol=0, atol=0)
