# SPDX-License-Identifier: Apache-2.0
"""310P QSA Union membership, request tails and graph replay."""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.utils import enable_custom_op


@pytest.mark.parametrize("columns", [11, 1027])
def test_union_invalid_topk(columns):
    enable_custom_op()
    with pytest.raises(RuntimeError, match="power of two"):
        torch.ops._C_ascend.qsa_union_inputs(
            torch.empty((8, columns), device="meta", dtype=torch.int32),
            torch.empty(8, device="meta", dtype=torch.int32),
            torch.empty((1, 8), device="meta", dtype=torch.int32),
        )


def _case(lengths, shift):
    rows = sum(lengths)
    compact = torch.full((rows, 515), -1, dtype=torch.int32)
    visible = torch.empty(rows, dtype=torch.int32)
    mapping, expected = [], []
    start = 0
    for request, length in enumerate(lengths):
        for first in range(start, start + length, 8):
            group = list(range(first, min(first + 8, start + length)))
            mapping.append(group + [-1] * (8 - len(group)))
            members = {}
            for lane, row in enumerate(group):
                # Distinct request ranges, duplicates, holes, a future block and a partial tail.
                base = 32 * request + shift
                limit = 4 * (base + 12) + row - start + 1
                visible[row] = limit
                chosen = [base, -1, base + (lane if not shift else 0), base, limit // 4 + 1]
                compact[row, : len(chosen)] = torch.tensor(chosen)
                for block in chosen + [limit // 4]:
                    if block < 0 or 4 * block >= limit:
                        continue
                    bits = members.setdefault(block, [0] * 4)
                    for token in range(min(4, limit - 4 * block)):
                        bits[token] |= 1 << lane
            expected.append(members)
        start += length
    groups = len(mapping)
    indices = torch.full((1, groups, 4104), -1, dtype=torch.int32)
    counts = torch.zeros((1, groups), dtype=torch.int32)
    masks = torch.zeros((1, groups, 4104 * 4), dtype=torch.int32)
    for group, members in enumerate(expected):
        counts[0, group] = len(members)
        for rank, block in enumerate(sorted(members)):
            indices[0, group, rank] = block
            masks[0, group, rank * 4 : rank * 4 + 4] = torch.tensor(members[block])
    row_map = torch.tensor(mapping, dtype=torch.int32).reshape(groups, 8)
    return (compact, visible, row_map), (indices, counts, masks)


@pytest.mark.parametrize("groups", [0, 1, 7, 8, 9, 51, 127, 128, 129, 156])
def test_union_request_tails(groups):
    enable_custom_op()
    lengths = {
        7: list(range(1, 8)),
        51: [256, 128, 11, 3],
        129: [1023, 1],
        156: [993] + [1] * 31,
    }.get(groups, [8 * groups])
    inputs, expected = _case(lengths, 0)
    buffers = tuple(x.npu() for x in inputs)
    op = torch.ops._C_ascend.qsa_union_inputs
    actual = op(*buffers)
    assert actual[1].shape == (1, groups)
    assert actual[1].untyped_storage().nbytes() >= ((groups + 7) // 8) * 32
    for output, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(output.cpu(), reference, atol=0, rtol=0)
    if not groups:
        return
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = op(*buffers)
    # Collapse the duplicate set on the first replay, then restore it. Counts must refresh too.
    for shift in (3, 0):
        inputs, expected = _case(lengths, shift)
        for buffer, value in zip(buffers, inputs, strict=True):
            buffer.copy_(value)
        graph.replay()
        for output, reference in zip(outputs, expected, strict=True):
            torch.testing.assert_close(output.cpu(), reference, atol=0, rtol=0)


def test_union_no_visible_blocks():
    enable_custom_op()
    indices, counts, masks = torch.ops._C_ascend.qsa_union_inputs(
        torch.full((3, 515), -1, dtype=torch.int32, device="npu"),
        torch.full((3,), 4, dtype=torch.int32, device="npu"),
        torch.tensor([[0, 1, 2, -1, -1, -1, -1, -1]], dtype=torch.int32, device="npu"),
    )
    assert counts.cpu().tolist() == [[0]]
    assert (indices.cpu() == -1).all()
    assert not masks.cpu().any()
