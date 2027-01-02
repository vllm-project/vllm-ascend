# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.apply_grammar_bitmask import (
    apply_grammar_bitmask_npu,
)

ROWS = 64
NUM_REQS = 16
LOGITS_PER_REQ = 4
VOCAB_SIZE = 151936
BLOCK_SIZE = 8192
BITMASK_WORDS = (VOCAB_SIZE + 31) // 32
# Must exceed the largest position packed into the mapping.
MASK_STRIDE = 8

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)


def _build_reference(
    logits: torch.Tensor,
    logit_rows: torch.Tensor,
    active: torch.Tensor,
    bitmask: torch.Tensor,
) -> torch.Tensor:
    bit_values = torch.ones(32, dtype=torch.int64) << torch.arange(32, dtype=torch.int64)
    blocked = (bitmask.to(torch.int64)[:, :, None] & bit_values[None, None, :]) == 0
    blocked = blocked.reshape(ROWS, -1)[:, :VOCAB_SIZE]
    # Inactive mapping entries must not touch the logits.
    blocked &= active[:, None]

    expected = logits.clone()
    indices = logit_rows.to(torch.int64)
    mapped = expected.index_select(0, indices)
    mapped.masked_fill_(blocked, -float("inf"))
    expected.index_copy_(0, indices, mapped)
    return expected


def test_apply_grammar_bitmask_business_shape():
    generator = torch.Generator(device="cpu")
    generator.manual_seed(0)

    logits = torch.randn(
        (ROWS, VOCAB_SIZE),
        dtype=torch.float32,
        generator=generator,
    ).to(torch.bfloat16)

    # cu_num_logits: cumulative logit rows per request (NUM_REQS + 1 entries).
    cu_num_logits = torch.arange(
        0,
        (NUM_REQS + 1) * LOGITS_PER_REQ,
        LOGITS_PER_REQ,
        dtype=torch.int32,
    )

    # Mapping packs (req_idx, position) as req_idx * MASK_STRIDE + position.
    # Mask rows 0..59 use positions 0..3 of requests 0..14 (all active); the
    # last 4 rows point at out-of-range positions of request 15, which must be
    # skipped (position_is_active=False).
    req_idx = torch.arange(ROWS) // LOGITS_PER_REQ
    position = torch.arange(ROWS) % LOGITS_PER_REQ
    position[60:] += LOGITS_PER_REQ  # positions 4..7 -> inactive
    mapping = req_idx * MASK_STRIDE + position
    logit_rows = req_idx * LOGITS_PER_REQ + torch.clamp(position, max=LOGITS_PER_REQ - 1)
    active = position < LOGITS_PER_REQ
    mapping = mapping.to(torch.int32)

    bitmask = torch.randint(
        -(2**31),
        2**31 - 1,
        (ROWS, BITMASK_WORDS),
        dtype=torch.int32,
        generator=generator,
    )

    # Explicitly cover fully allowed, fully blocked and alternating packed
    # words while keeping the real business shape.
    bitmask[:, 0] = -1
    bitmask[:, 1] = 0
    bitmask[:, 2] = 0x55555555
    bitmask[:, 3] = -1431655766  # int32 representation of 0xAAAAAAAA

    expected = _build_reference(
        logits,
        logit_rows,
        active,
        bitmask,
    )

    device = torch.device("npu:0")
    actual = logits.to(device)
    mapping_npu = mapping.to(device)
    cu_num_logits_npu = cu_num_logits.to(device)
    bitmask_npu = bitmask.to(device)

    apply_grammar_bitmask_npu(
        actual,
        actual.stride(0),
        mapping_npu,
        cu_num_logits_npu,
        bitmask_npu,
        bitmask_npu.stride(0),
        VOCAB_SIZE,
        MASK_STRIDE=MASK_STRIDE,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    torch.npu.synchronize()

    assert torch.equal(actual.cpu(), expected)


@pytest.mark.skipif(
    get_ascend_device_type() != AscendDeviceType.A2,
    reason="Exercises the A2 grouped path",
)
def test_apply_grammar_bitmask_grouped_replay():
    # Use an explicit non-default tile to exercise the grouped path and its tail.
    block_size = 4096
    vocab_size = 4 * block_size + 3
    num_reqs = 128
    mask_stride = 4
    mask_rows = num_reqs * mask_stride
    req = torch.arange(num_reqs, dtype=torch.int32).repeat_interleave(mask_stride)
    pos = torch.arange(mask_stride, dtype=torch.int32).repeat(num_reqs)
    mapping = (req * mask_stride + pos).npu()

    def inputs(reverse: bool):
        counts = torch.where((torch.arange(num_reqs) % 2 == 0) ^ reverse, 1, 3)
        cu = torch.cat((counts.new_zeros(1), counts.cumsum(0))).to(torch.int32)
        active = pos < counts[req]
        rows = cu[req[active]] + pos[active]
        masks = torch.full((mask_rows, (vocab_size + 31) // 32 + 1), -1, dtype=torch.int32)
        masks[:, 255 if reverse else 0] = 0x55555555
        masks[:, -2] = -1 if reverse else 0
        return cu, rows, masks, active

    logits_cpu = torch.arange(num_reqs * 2 * (vocab_size + 5), dtype=torch.float32)
    logits_cpu = (logits_cpu % 17).reshape(-1, vocab_size + 5).to(torch.bfloat16)
    logits = logits_cpu.npu()
    cu, rows, masks, active = inputs(False)
    cu_npu, masks_npu = cu.npu(), masks.npu()

    def apply():
        apply_grammar_bitmask_npu(
            logits,
            logits.stride(0),
            mapping,
            cu_npu,
            masks_npu,
            masks_npu.stride(0),
            vocab_size,
            mask_stride,
            BLOCK_SIZE=block_size,
        )

    def assert_result(rows, masks, active):
        bit_flags = 1 << torch.arange(32, dtype=torch.int32)
        blocked = ((masks[active, :, None] & bit_flags) == 0).flatten(1)[:, :vocab_size]
        expected = logits_cpu.clone()
        expected[rows, :vocab_size] = expected[rows, :vocab_size].masked_fill(blocked, -torch.inf)
        assert torch.equal(logits.cpu(), expected)

    apply()
    assert_result(rows, masks, active)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        apply()

    for reverse in (False, True):
        cu, rows, masks, active = inputs(reverse)
        logits.copy_(logits_cpu)
        cu_npu.copy_(cu)
        masks_npu.copy_(masks)
        graph.replay()
        assert_result(rows, masks, active)


@pytest.mark.parametrize(
    "dtype,mask_stride,vocab_size",
    [
        (torch.bfloat16, 1, VOCAB_SIZE + 1),
        (torch.float16, 1, VOCAB_SIZE + 1),
        (torch.float32, 1, VOCAB_SIZE + 1),
        (torch.float32, 4, BLOCK_SIZE + 1),
    ],
)
def test_apply_grammar_bitmask_tail_and_padding(dtype, mask_stride, vocab_size):
    # Reverse the mask order. A trimmed position can alias a live row of the next request.
    lengths = [1] * ROWS if mask_stride == 1 else [1, 0, 2]
    cu = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    num_masks = len(lengths) * mask_stride
    mapping = torch.arange(num_masks - 1, -1, -1, dtype=torch.int32)
    masks = torch.full((num_masks, (vocab_size + 31) // 32), -1, dtype=torch.int32)
    masks[:, 0] = ~(1 << (torch.arange(num_masks, dtype=torch.int32) % 32))
    masks[:, -1] = 0

    storage = torch.ones((num_masks, vocab_size + 7), dtype=dtype)
    expected = storage.clone()
    for i, entry in enumerate(mapping.tolist()):
        req, pos = divmod(entry, mask_stride)
        if pos < lengths[req]:
            expected[cu[req] + pos, i % 32] = -float("inf")
            expected[cu[req] + pos, vocab_size - 1] = -float("inf")

    actual = storage.npu()
    logits = actual[: sum(lengths), :vocab_size]
    mapping, cu, masks = mapping.npu(), cu.npu(), masks.npu()
    apply_grammar_bitmask_npu(
        logits, logits.stride(0), mapping, cu, masks, masks.stride(0), vocab_size, MASK_STRIDE=mask_stride
    )
    assert torch.equal(actual.cpu(), expected)
