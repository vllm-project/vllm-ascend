# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.attention import dsa_v1


@pytest.mark.parametrize("block_size", [32, 64, 128])
@pytest.mark.parametrize("graph", [False, True])
def test_vision_swa_indices(block_size, graph, monkeypatch):
    expand = dsa_v1.expand_vision_swa_indices
    assert expand is not None
    calls = []

    def record_launch(*args):
        assert args[1].dtype == args[2].dtype == args[3].dtype == torch.int32
        calls.append(True)
        return expand(*args)

    monkeypatch.setattr(dsa_v1, "expand_vision_swa_indices", record_launch)
    # Mixed text and image chunks, including a zero-length request, prior KV,
    # image spans crossing page and chunk boundaries, and a strided table.
    table = torch.randperm(4 * 67, generator=torch.Generator().manual_seed(91), dtype=torch.int32).view(4, 67)[:, :64]
    starts = torch.tensor([0, 17, 17, 273, 285], dtype=torch.int32)
    lengths = torch.tensor([100, 200, 1200, 52], dtype=torch.int32)
    ranges = {0: [(85, 90), (95, 99)], 2: [(900, 1031), (1080, 1180)]}
    device_table = table.to("npu", memory_format=torch.preserve_format)
    # Slice after transfer to preserve the wider backing pitch.
    device_table = torch.nn.functional.pad(device_table, (0, 3))[:, :64]
    device_starts, device_lengths = starts.npu(), lengths.npu()

    def build(table, offsets, seq_lens):
        return dsa_v1.build_vision_bidirectional_swa_indices(
            table, 128, 1024, block_size, offsets, seq_lens, ranges, 285
        )

    actual = build(device_table, device_starts, device_lengths)
    if graph:
        torch.npu.synchronize()
        captured = torch.npu.NPUGraph()
        with torch.npu.graph(captured):
            actual = build(device_table, device_starts, device_lengths)
        table = table.flip((0, 1))
        starts = torch.tensor([0, 16, 21, 279, 285], dtype=torch.int32)
        lengths = torch.tensor([103, 8, 1193, 48], dtype=torch.int32)
        device_table.copy_(table)
        device_starts.copy_(starts)
        device_lengths.copy_(lengths)
        captured.replay()

    expected = build(table, starts, lengths)
    assert len(calls) == 1 + graph
    for tensor, reference in zip(actual, expected):
        torch.testing.assert_close(tensor.cpu(), reference, rtol=0, atol=0)


def test_vision_swa_indices_wide_sequence_fallback(monkeypatch):
    def unexpected_launch(*args):
        pytest.fail("wide sequence lengths must use the tensor path")

    monkeypatch.setattr(dsa_v1, "expand_vision_swa_indices", unexpected_launch)
    table = torch.tensor([[2, 4]], dtype=torch.int32)
    starts = torch.tensor([0, 8], dtype=torch.int32)
    lengths = torch.tensor([2**31 + 256], dtype=torch.int64)
    expected = dsa_v1.build_vision_bidirectional_swa_indices(table, 128, 1024, 32, starts, lengths, {}, 8)
    actual = dsa_v1.build_vision_bidirectional_swa_indices(
        table.npu(), 128, 1024, 32, starts.npu(), lengths.npu(), {}, 8
    )
    for tensor, reference in zip(actual, expected):
        torch.testing.assert_close(tensor.cpu(), reference, rtol=0, atol=0)


@pytest.mark.parametrize("num_tokens", [0, 9])
def test_vision_swa_indices_fallback(num_tokens, monkeypatch):
    def unexpected_launch(*args):
        pytest.fail("unsupported inputs must use the tensor path")

    monkeypatch.setattr(dsa_v1, "expand_vision_swa_indices", unexpected_launch)
    table = torch.tensor([[2, 3, 4, 5]], dtype=torch.int32)[:, ::2]
    starts = torch.tensor([0, num_tokens], dtype=torch.int32)
    lengths = torch.tensor([33], dtype=torch.int32)
    args = (128, 1024, 32)
    expected = dsa_v1.build_vision_bidirectional_swa_indices(table, *args, starts, lengths, {}, num_tokens)
    actual = dsa_v1.build_vision_bidirectional_swa_indices(
        table.contiguous().repeat_interleave(2, dim=1).npu()[:, ::2],
        *args,
        starts.npu(),
        lengths.npu(),
        {},
        num_tokens,
    )
    for tensor, reference in zip(actual, expected):
        torch.testing.assert_close(tensor.cpu(), reference, rtol=0, atol=0)
