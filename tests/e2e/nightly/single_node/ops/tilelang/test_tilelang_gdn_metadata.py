# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Integer metadata movement must be exact, including strided/padded inputs."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.tilelang.gdn_recoverssm import metadata as staging

pytestmark = pytest.mark.skipif(
    not (HAS_TILELANG and is_950()),
    reason="requires TileLang on Ascend 950",
)


@pytest.fixture(autouse=True)
def require_npu():
    pytest.importorskip("torch_npu")


@pytest.mark.parametrize("batch,capacity,width", [(1, 8, 1), (3, 8, 7), (125, 192, 141), (192, 192, 1)])
@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("copy_accepted", [False, True])
def test_stage_kernel(batch, capacity, width, mapped, align, dtype, copy_accepted):
    check_stage_case(batch, capacity, width, mapped, align, dtype, device="npu", copy_accepted=copy_accepted)


def check_stage_case(batch, capacity, width, mapped, align, dtype, *, device, copy_accepted=True):
    bucket = min(1 << (batch - 1).bit_length(), capacity)
    rows = min(batch + 2, capacity)

    def strided(values):
        out = torch.full((2 * len(values),), -111, dtype=dtype, device=device)
        out[::2] = torch.tensor(values, dtype=dtype, device=device)
        return out[::2]

    accepted = strided([i % 5 for i in range(rows)])
    source = SimpleNamespace(
        indices=strided([i + 1 for i in range(batch)]),
        offsets=strided([4 * i for i in range(batch + 1)]),
        mapping=strided([(i + 1) % rows for i in range(batch)]) if mapped else None,
        # More metadata rows than real sampler rows emulate graph padding.
        table=torch.arange((capacity + 4) * width * 2, dtype=dtype, device=device).reshape(capacity + 4, width * 2)[
            :, ::2
        ]
        if align
        else None,
        computed=strided([1000 + i for i in range(capacity + 4)]) if align else None,
    )
    target = SimpleNamespace(
        indices=torch.full((bucket,), -1, dtype=dtype, device=device),
        offsets=torch.full((bucket + 1,), -1, dtype=dtype, device=device),
        mapping=torch.full((bucket,), -1, dtype=dtype, device=device),
        table=torch.full((capacity, width), -1, dtype=dtype, device=device) if align else None,
        computed=torch.full((capacity,), -1, dtype=dtype, device=device) if align else None,
    )
    output = torch.full((capacity,), -1, dtype=dtype, device=device)
    staging.stage_commit_metadata(
        accepted,
        source.indices,
        source.offsets,
        source.mapping,
        source.table,
        source.computed,
        output,
        target.indices,
        target.offsets,
        target.mapping,
        target.table,
        target.computed,
        copy_accepted=copy_accepted,
    )
    if copy_accepted:
        torch.testing.assert_close(output[:rows], accepted)
        assert not output[rows:].count_nonzero()
    else:
        assert (output == -1).all()
    torch.testing.assert_close(target.indices[:batch], source.indices)
    assert not target.indices[batch:].count_nonzero()
    torch.testing.assert_close(target.offsets[: batch + 1], source.offsets)
    assert (target.offsets[batch + 1 :] == source.offsets[-1]).all()
    expected_map = source.mapping if mapped else torch.arange(batch, dtype=dtype, device=device)
    torch.testing.assert_close(target.mapping[:batch], expected_map)
    assert not target.mapping[batch:].count_nonzero()
    if align:
        torch.testing.assert_close(target.table[:rows], source.table[:rows])
        torch.testing.assert_close(target.computed[:rows], source.computed[:rows])
        assert not target.table[rows:].count_nonzero()
        assert not target.computed[rows:].count_nonzero()


@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_align_running_columns_and_negative_slots(mapped, dtype):
    check_align_case(mapped, dtype, device="npu")


def check_align_case(mapped, dtype, *, device):
    # Independent scalar reference includes exact boundaries, clamping, zero
    # accepted tokens and scheduler rows filtered with a negative slot.
    rows = 9
    slots = torch.tensor([8, -1, 6, 5, 4, -1, 2, 1, 0], dtype=dtype, device=device)
    accepted = torch.tensor([0, 1, 4, 2, 4, 0, 3, 1, 4], dtype=dtype, device=device)
    computed = torch.tensor([0, 1023, 1024, 2047, 7168, 99, 1, 3071, 1021], dtype=dtype, device=device)
    mapping = torch.tensor([3, 0, 8, 2, 7, 1, 4], dtype=dtype, device=device) if mapped else None
    count = mapping.numel() if mapping is not None else rows
    state = torch.full((rows,), -7, dtype=dtype, device=device)
    counts = torch.full((rows,), -9, dtype=dtype, device=device)
    expected_state, expected_counts = state.cpu().clone(), counts.cpu().clone()
    for row in range(count):
        request = int(mapping[row]) if mapping is not None else row
        slot = int(slots[request])
        if slot < 0:
            continue
        expected_state[slot] = min(max(int(computed[request]) + int(accepted[request]) - 1, 0) // 1024, 6)
        expected_counts[slot] = 1
    staging.postprocess_align(slots, accepted, mapping, computed, state, counts, count=count, block_size=1024, width=7)
    torch.testing.assert_close(state.cpu(), expected_state, atol=0, rtol=0)
    torch.testing.assert_close(counts.cpu(), expected_counts, atol=0, rtol=0)


@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize("mapped", [False, True])
def test_staging_graph_replay_reads_updated_inputs(align, mapped):
    pytest.importorskip("torch_npu")
    accepted = torch.tensor([1, 2, 3], device="npu", dtype=torch.int32)
    indices = torch.tensor([1, 2, 3], device="npu", dtype=torch.int32)
    offsets = torch.tensor([0, 4, 8, 12], device="npu", dtype=torch.int32)
    mapping = torch.tensor([2, 0, 1], device="npu", dtype=torch.int32) if mapped else None
    table = torch.arange(6, device="npu", dtype=torch.int32).view(3, 2) if align else None
    computed = torch.zeros(3, device="npu", dtype=torch.int32) if align else None
    output = torch.empty(8, device="npu", dtype=torch.int32)
    pages = torch.empty(4, device="npu", dtype=torch.int32)
    starts = torch.empty(5, device="npu", dtype=torch.int32)
    rows = torch.empty(4, device="npu", dtype=torch.int32)
    out_table = torch.empty((8, 2), device="npu", dtype=torch.int32) if align else None
    out_computed = torch.empty(8, device="npu", dtype=torch.int32) if align else None

    def run():
        staging.stage_commit_metadata(
            accepted, indices, offsets, mapping, table, computed, output, pages, starts, rows, out_table, out_computed
        )

    pointers = tuple(t.data_ptr() for t in (output, pages, starts, rows))
    run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run()
    for value in (1, 3):
        accepted.add_(value)
        indices.add_(value)
        offsets.add_(value)
        if table is not None:
            table.add_(value)
        if computed is not None:
            computed.add_(value)
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(output[:3], accepted, atol=0, rtol=0)
        assert not output[3:].count_nonzero()
        torch.testing.assert_close(pages[:3], indices, atol=0, rtol=0)
        assert not pages[3:].count_nonzero()
        torch.testing.assert_close(starts[:4], offsets, atol=0, rtol=0)
        assert starts[4] == offsets[-1]
        torch.testing.assert_close(
            rows[:3],
            mapping if mapping is not None else torch.arange(3, device="npu", dtype=torch.int32),
            atol=0,
            rtol=0,
        )
        assert not rows[3:].count_nonzero()
        if align:
            assert table is not None and computed is not None and out_table is not None and out_computed is not None
            torch.testing.assert_close(out_table[:3], table, atol=0, rtol=0)
            torch.testing.assert_close(out_computed[:3], computed, atol=0, rtol=0)
            assert not out_table[3:].count_nonzero() and not out_computed[3:].count_nonzero()
        assert tuple(t.data_ptr() for t in (output, pages, starts, rows)) == pointers
