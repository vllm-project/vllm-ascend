# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.qwen4_exp.attention_dispatch import build_qsa_request_plan, prepare_qsa_union_batches
from vllm_ascend.models.qwen4_exp.gbsa_union import _cann_union_inputs

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)


def _prepare_batch(starts, kv_lengths, visible):
    requests = len(kv_lengths)
    plan = build_qsa_request_plan(torch.tensor(starts), len(visible), torch.ones(requests, dtype=torch.bool))
    prepared = prepare_qsa_union_batches(
        plan,
        visible.npu(),
        torch.tensor(kv_lengths, dtype=torch.int32, device="npu"),
        torch.zeros((requests, 1), dtype=torch.int32, device="npu"),
    )
    return prepared.prepared_union_batches[0]


@pytest.mark.parametrize("irregular", [False, True])
def test_cann_union_packed_prefill(irregular):
    starts = (0, 9, 11)
    visible = torch.tensor([*range(2042, 2051), 2050, 2051], dtype=torch.int32)
    if irregular:
        visible[1] = 7
    compact = torch.full((11, 515), -1, dtype=torch.int32)
    compact[:, :512] = torch.arange(511, -1, -1)
    compact[0, 1] = -1
    compact[1, 0] = compact[1, 1]
    compact[:, -3:] = 42
    batch = _prepare_batch(starts, [2050, 2051], visible)
    assert (batch.group_row_map is not None) == irregular
    idx, count, mask = (t.cpu() for t in _cann_union_inputs(compact.npu(), batch))

    # Build the expected set of visible tokens per lane. Number lanes from zero for each request and group.
    groups = [(0, 8), (8, 9), (9, 11)]
    assert count.shape == (1, len(groups))
    for group, (start, end) in enumerate(groups):
        masks: dict[int, list[int]] = {}
        for lane, row in enumerate(range(start, end)):
            full, tail = divmod(int(visible[row]), 4)
            blocks = {b for b in compact[row, :-3].tolist() if 0 <= b < full}
            if tail:
                blocks.add(full)
            for block in blocks:
                bits = masks.setdefault(block, [0] * 4)
                for token in range(tail if block == full else 4):
                    bits[token] |= 1 << lane
        sorted_blocks = sorted(masks)
        assert count[0, group].item() == len(sorted_blocks)
        assert idx[0, group, : len(sorted_blocks)].tolist() == sorted_blocks
        assert mask[0, group, : len(sorted_blocks) * 4].reshape(-1, 4).tolist() == [masks[b] for b in sorted_blocks]


def test_full_chunk_union_with_saturated_topk():
    rows = 4096
    compact = torch.full((rows, 515), -1, dtype=torch.int32)
    compact[:, :384] = torch.arange(384)
    private = 512 + torch.arange(8)[:, None] * 128 + torch.arange(128)
    compact[:, 384:512] = private.repeat(rows // 8, 1)
    tail = 32767
    visible = torch.full((rows,), tail * 4 + 1, dtype=torch.int32)
    batch = _prepare_batch((0, rows), [tail * 4 + 1], visible)
    idx, count, mask = (t.cpu() for t in _cann_union_inputs(compact.npu(), batch))

    blocks = torch.cat((torch.arange(384), private.flatten(), torch.tensor([tail]))).int()
    expected = torch.full((len(blocks), 4), 255, dtype=torch.int32)
    expected[384:-1] = (1 << torch.arange(8)).repeat_interleave(128)[:, None]
    expected[-1] = torch.tensor([255, 0, 0, 0])
    groups = rows // 8
    torch.testing.assert_close(count, torch.full((1, groups), len(blocks), dtype=torch.int32), rtol=0, atol=0)
    torch.testing.assert_close(idx[..., : len(blocks)], blocks.expand(1, groups, -1), rtol=0, atol=0)
    torch.testing.assert_close(mask[..., : 4 * len(blocks)], expected.flatten().expand(1, groups, -1), rtol=0, atol=0)


def test_union_tail_merges_with_another_lane_full_group():
    compact = torch.full((2, 10), -1, dtype=torch.int32)
    compact[0, 0] = 0
    compact[1, :3] = torch.tensor([0, 1, 2])
    visible = torch.tensor([9, 12], dtype=torch.int32)
    batch = _prepare_batch((0, 2), [12], visible)
    indices, counts, mask = _cann_union_inputs(compact.npu(), batch)
    assert counts.cpu().tolist() == [[3]]
    assert indices.cpu()[0, 0, :3].tolist() == [0, 1, 2]
    assert mask.cpu()[0, 0, :12].reshape(3, 4).tolist() == [
        [3, 3, 3, 3],
        [2, 2, 2, 2],
        [3, 2, 2, 2],
    ]


def test_union_tail_lookup_covers_full_union_width():
    compact = torch.full((8, 515), -1, dtype=torch.int32)
    compact[0, 0] = 0
    compact[1:3, :512] = torch.arange(512)
    compact[3:5, :512] = torch.arange(512, 1024)
    compact[5:, :512] = torch.arange(512)
    visible = torch.tensor([5] + [4096] * 7, dtype=torch.int32)

    batch = _prepare_batch((0, 8), [4096], visible)
    indices, counts, mask = _cann_union_inputs(compact.npu(), batch)

    assert counts.cpu().tolist() == [[1024]]
    torch.testing.assert_close(indices.cpu()[0, 0, :1024], torch.arange(1024, dtype=torch.int32), rtol=0, atol=0)
    assert mask.cpu()[0, 0, 4:8].tolist() == [231, 230, 230, 230]


def test_union_unmatched_tail_is_merged_in_block_order():
    compact = torch.full((8, 515), -1, dtype=torch.int32)
    compact[:7, :512] = torch.arange(512)
    compact[7, :511] = torch.arange(511)
    compact[7, 511] = 1025
    visible = torch.arange(4097, 4105, dtype=torch.int32)
    batch = _prepare_batch((0, 8), [4104], visible)
    indices, counts, mask = _cann_union_inputs(compact.npu(), batch)
    assert counts.cpu().tolist() == [[514]]
    actual_indices = indices.cpu()[0, 0, :514]
    expected_indices = torch.cat((torch.arange(512, dtype=torch.int32), torch.tensor([1024, 1025], dtype=torch.int32)))
    torch.testing.assert_close(actual_indices, expected_indices, rtol=0, atol=0)
    assert torch.all(actual_indices[1:] > actual_indices[:-1]).item()
    actual_mask = mask.cpu()[0, 0, : 514 * 4].reshape(514, 4)
    assert actual_mask[511].tolist() == [127, 127, 127, 127]
    assert actual_mask[512].tolist() == [7, 6, 4, 0]
    assert actual_mask[513].tolist() == [240, 224, 192, 128]


@pytest.mark.parametrize("groups", [1021, 1022, 1023, 1024])
def test_cann_union_block_counts(groups):
    rows = groups * 8
    compact = torch.full((rows, 515), -1, dtype=torch.int32, device="npu")
    compact[:, :128] = torch.arange(128, dtype=torch.int32, device="npu")
    visible = torch.full((rows,), 131072, dtype=torch.int32)
    batch = _prepare_batch((0, rows), [131072], visible)
    _, counts, _ = _cann_union_inputs(compact, batch)
    torch.testing.assert_close(counts.cpu(), torch.full((1, groups), 128, dtype=torch.int32), rtol=0, atol=0)
