# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise zero-copy packed views across real NPU slot streams."""

from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401

from vllm_ascend.distributed.weight_transfer.packed_tensor import packed_broadcast_consumer

_DELAY_MATRIX_SIZE = 4096
_DELAY_MATMUL_COUNT = 256
_RETAINED_WEIGHT_ELEMENTS = 128 * 1024
_ALLOCATOR_REUSE_ATTEMPTS = 64


def test_zero_copy_cross_slot_lifetime_is_alive():
    """Verify zero-copy views stay alive across slot wraparound and reuse."""
    torch.npu.set_device(0)
    expected = torch.arange(_RETAINED_WEIGHT_ELEMENTS, dtype=torch.float32, device="npu") + 1
    buffer_size_bytes = expected.numel() * expected.element_size()
    payloads = iter([expected, torch.full_like(expected, 2.0), torch.ones(1, device="npu")])
    output = torch.zeros_like(expected)
    matrix = torch.ones((_DELAY_MATRIX_SIZE, _DELAY_MATRIX_SIZE), device="npu", dtype=torch.float16)
    scratch = torch.empty_like(matrix)
    torch.mm(matrix, matrix, out=scratch)
    torch.npu.synchronize()
    receive_streams: list[torch.npu.Stream] = []
    retained: list[torch.Tensor] = []
    poison: list[torch.Tensor] = []
    call_index = 0

    def delay():
        for _ in range(_DELAY_MATMUL_COUNT):
            torch.mm(matrix, matrix, out=scratch)

    def receive(buffer, **kwargs):
        receive_streams.append(kwargs["stream"])
        buffer.copy_(next(payloads).view(torch.uint8))

    def load(weights):
        nonlocal call_index
        current = call_index
        call_index += 1
        if current == 0:
            assert len(weights) == 1
            assert weights[0][1]._base is not None
            retained.append(weights[0][1])
            return
        if current == 1:
            assert len(weights) == 1
            assert weights[0][1]._base is not None
            return
        first = retained.pop()
        delay()
        output.copy_(first)
        del first
        with torch.npu.stream(receive_streams[0]):
            for _ in range(_ALLOCATOR_REUSE_ATTEMPTS):
                replacement = torch.empty_like(expected)
                replacement.zero_()
                poison.append(replacement)
            receive_streams[0].synchronize()

    packed_broadcast_consumer(
        iter(
            [
                ("layer.w0", ([_RETAINED_WEIGHT_ELEMENTS], torch.float32)),
                ("layer.w1", ([_RETAINED_WEIGHT_ELEMENTS], torch.float32)),
                ("layer.w2", ([1], torch.float32)),
            ]
        ),
        SimpleNamespace(broadcast=receive),
        0,
        load,
        buffer_size_bytes=buffer_size_bytes,
        num_buffers=2,
    )
    assert len(receive_streams) == 3
    assert not retained
    torch.testing.assert_close(output.cpu(), expected.cpu(), rtol=0, atol=0)
