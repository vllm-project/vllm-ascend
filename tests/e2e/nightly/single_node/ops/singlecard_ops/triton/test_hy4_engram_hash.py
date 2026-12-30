# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E402


from types import SimpleNamespace

import pytest

pytest.importorskip(
    "vllm.models.hy_v4_flash.common.model",
    reason="HY4 Flash requires the paired vLLM main revision",
)

import torch

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.triton_test_utils import assert_same_kernel
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.hy_v4_flash.engram_hash import _fused_engram_hash_kernel, fused_engram_hashes

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize(
    "lengths,with_rope,captured",
    [([0, 1, 6, 0, 2], True, False), ([6] * 8, False, False), ([6] * 16, False, True), ([6] * 32, True, True)],
)
@torch.inference_mode()
def test_fused_hash_wrapper_preserves_history_padding_and_optional_rope(lengths, with_rope, captured):
    """Change request metadata over three runs and compare hashes/RoPE to CPU references."""
    from vllm_ascend.models.hy_v4_flash.engram import batched_hashes

    nreq, width, layers, heads, depth = len(lengths), 64, 4, 16, 2
    starts = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0).int()
    tokens = int(starts[-1]) + 4
    ids = torch.arange(tokens, dtype=torch.int32).remainder(32)
    mapping = torch.arange(nreq - 1, -1, -1, dtype=torch.int32)
    computed = torch.arange(nreq, dtype=torch.int32).remainder(5)
    histories = torch.arange(nreq * width, dtype=torch.int32).reshape(nreq, width).remainder(32)
    history = torch.full((nreq, depth), -1, dtype=torch.int32)
    for request, state in enumerate(mapping.tolist()):
        for lane in range(depth):
            pos = int(computed[state]) - 1 - lane
            if pos >= 0:
                history[request, lane] = histories[state, pos]
    token_map = torch.arange(32, dtype=torch.int64).flip(0)
    multipliers = torch.tensor([[1000000007, 1000000009, 1000000033]]).repeat(layers, 1)
    primes = torch.arange(101, 101 + heads).reshape(1, depth, -1).repeat(layers, 1, 1)
    offsets = torch.arange(heads).expand(layers, -1).contiguous() * 128
    expected = torch.empty(layers, tokens, heads, dtype=torch.int32)
    batched_hashes(ids, history, starts, token_map, multipliers, primes, offsets, 0, 31, (30,), expected)
    storage = torch.full((layers, tokens + 3, heads), 999, dtype=torch.int32, device="npu")
    output = storage[:, :tokens]
    packed = torch.empty_like(expected, device="npu")
    rope = None
    prefill_lens = torch.full((nreq,), 3, dtype=torch.int32)
    if with_rope:
        table = torch.arange(nreq * 3 * width).reshape(nreq, 3, width)
        delta = torch.arange(nreq, dtype=torch.int64) * 2
        linear = torch.arange(nreq, dtype=torch.int32).remainder(2)
        rope = SimpleNamespace(
            positions=torch.full((3, tokens), -999, dtype=torch.int64, device="npu"),
            prefill_positions=SimpleNamespace(gpu=table.to("npu")),
            prefill_delta=SimpleNamespace(gpu=delta.to("npu")),
            prefill_linear=SimpleNamespace(gpu=linear.to("npu")),
            num_dims=3,
            max_model_len=width,
        )
    inputs = tuple(
        x.to("npu") for x in (ids, starts, mapping, computed, histories, token_map, multipliers, primes, offsets)
    )
    device_prefill_lens = prefill_lens.to("npu")

    def prepare():
        fused_engram_hashes(
            input_ids=inputs[0],
            query_start_loc=inputs[1],
            idx_mapping=inputs[2],
            num_computed_tokens=inputs[3],
            all_token_ids=inputs[4],
            token_map=inputs[5],
            multipliers=inputs[6],
            primes=inputs[7],
            offsets=inputs[8],
            pad_id=0,
            pad_token_id=31,
            visual_ids=(30,),
            output=output,
            num_reqs=nreq,
            rope_state=rope,
            prefill_lens=device_prefill_lens,
            packed_output=packed,
        )

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        prepare()
        prepare()
    stream.synchronize()
    graph = torch.npu.NPUGraph() if captured else None
    if captured:
        with torch.npu.graph(graph, stream=stream):
            prepare()
    pointers = (output.data_ptr(), packed.data_ptr())
    for iteration in range(3):
        if iteration:
            ids = (ids + 1).remainder(32)
            mapping, history = mapping.roll(1), history.roll(1, 0)
            lengths = lengths[::-1]
            starts = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0).int()
        with torch.npu.stream(stream):
            for dst, src in zip(inputs[:3], (ids, starts, mapping), strict=True):
                dst.copy_(src)
            if graph is not None:
                graph.replay()
            else:
                prepare()
        stream.synchronize()
        batched_hashes(ids, history, starts, token_map, multipliers, primes, offsets, 0, 31, (30,), expected)
        assert torch.equal(output.cpu(), expected) and torch.equal(packed.cpu(), expected)
        assert (storage[:, tokens:].cpu() == 999).all()
        assert pointers == (output.data_ptr(), packed.data_ptr())
        if with_rope:
            assert rope is not None
            positions = torch.full((3, tokens), -999, dtype=torch.int64)
            for request, state in enumerate(mapping.tolist()):
                start, end = int(starts[request]), int(starts[request + 1])
                absolute = computed[state] + torch.arange(end - start)
                positions[:, start:end] = (
                    table[state, :, absolute]
                    if computed[state] < prefill_lens[state] and not linear[state]
                    else absolute + delta[state]
                )
            assert torch.equal(rope.positions.cpu(), positions)


def test_fused_hash_padding():
    # Hold the output strides and padding block fixed while changing request count and padded length.
    storage = torch.empty((4, 64, 16), dtype=torch.int32, device="npu")
    offsets = torch.arange(64).reshape(4, 16).npu()
    with assert_same_kernel(_fused_engram_hash_kernel, 4):
        # A single local request can be padded to the length selected by a larger DP peer.
        for requests, tokens in ((1, 36), (5, 36), (6, 36), (6, 42)):
            output = storage[:, :tokens].fill_(-2)
            packed = torch.full_like(output, -2, memory_format=torch.contiguous_format)
            fused_engram_hashes(
                input_ids=torch.zeros(tokens, dtype=torch.int32, device="npu"),
                query_start_loc=torch.arange(requests + 1, dtype=torch.int32, device="npu") * 6,
                idx_mapping=torch.arange(requests, dtype=torch.int32, device="npu"),
                num_computed_tokens=torch.zeros(requests, dtype=torch.int32, device="npu"),
                all_token_ids=torch.zeros((requests, 64), dtype=torch.int32, device="npu"),
                token_map=torch.arange(32, device="npu"),
                multipliers=torch.ones((4, 3), dtype=torch.int64, device="npu"),
                primes=torch.full((4, 2, 8), 101, device="npu"),
                offsets=offsets,
                pad_id=0,
                pad_token_id=31,
                visual_ids=(),
                output=output,
                packed_output=packed,
            )
            # Zero tokens hash to the per-head offsets. Only padding is invalid.
            expected = offsets.int()[:, None, :].expand_as(output).clone()
            expected[:, requests * 6 :] = -1
            torch.testing.assert_close(output, expected)
            torch.testing.assert_close(packed, expected)
