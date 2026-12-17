# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.compressor.dsv4_compressor import (
    OWNER_REQUEST_CHUNK,
    build_projected_compressor_owners,
    compressor_from_projected,
)
from vllm_ascend.utils import enable_custom_op

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Requires Ascend A2/A3",
)


def projected_reference(kv, scores, state, ape, norm, sin, cos, table, cumulative, starts, ratio, dtype):
    """Independent CPU reference for paged C4/C128 pooling and state writes."""
    width, head_dim = kv.shape[1], norm.numel()
    coefficient = width // head_dim
    block_size = state.shape[1]
    updated = state.clone()
    out = torch.zeros(cos.shape[0], head_dim, dtype=dtype)
    out_row = 0
    for request, start in enumerate(starts.tolist()):
        begin, end = cumulative[request : request + 2].tolist()
        if start < 0:
            continue
        for group in range(start // ratio, (start + end - begin) // ratio):
            keys, gates = [], []
            for position in range((group - coefficient + 1) * ratio, (group + 1) * ratio):
                if position < 0:
                    continue
                head = 0 if coefficient == 1 or position < group * ratio else head_dim
                if position >= start:
                    row = begin + position - start
                    keys.append(kv[row, head : head + head_dim])
                    gates.append(scores[row, head : head + head_dim] + ape[position % ratio, head : head + head_dim])
                else:
                    page = table[request, position // block_size]
                    cached = state[page, position % block_size]
                    keys.append(cached[head : head + head_dim])
                    gates.append(cached[width + head : width + head + head_dim])
            pooled = (torch.stack(gates).softmax(0) * torch.stack(keys)).sum(0)
            normalized = pooled * torch.rsqrt(pooled.square().mean() + 1e-6) * norm
            rope_dim = cos.shape[-1]
            rope = normalized[-rope_dim:].clone()
            rotated = rope.reshape(-1, 2).flip(-1) * torch.tensor([-1.0, 1.0])
            normalized[-rope_dim:] = rope * cos[out_row] + rotated.flatten() * sin[out_row]
            out[out_row] = normalized.to(dtype)
            out_row += 1
        for row in range(begin, end):
            position = start + row - begin
            page = table[request, position // block_size]
            if page > 0:
                updated[page, position % block_size, :width] = kv[row]
                updated[page, position % block_size, width:] = scores[row] + ape[position % ratio]
    return out, updated


@pytest.mark.parametrize("ratio,head_dim", [(4, 128), (4, 512), (128, 512)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("use_graph", [False, True])
@torch.inference_mode()
def test_projected_compressor_paged_chunks(ratio, head_dim, dtype, use_graph, prefill_length=None):
    """Real C4 indexer/main and C128 shapes, history, padding and graph replay."""
    generator = torch.Generator().manual_seed(64880)
    width = (2 if ratio == 4 else 1) * head_dim
    lengths = [max(2 * ratio + 3, prefill_length or 0), ratio + 2, 0, 3]
    starts = torch.tensor([0, ratio - 1, ratio + 1, -1], dtype=torch.int32)
    cumulative = torch.tensor([0] + lengths, dtype=torch.int32).cumsum(0).int()
    tokens = sum(lengths)
    block_size = 8 if ratio == 4 else 32
    max_position = max(start + length for start, length in zip(starts.tolist(), lengths))
    blocks_per_request = (max_position + block_size - 1) // block_size + 1
    table = torch.arange(1, 1 + len(lengths) * blocks_per_request, dtype=torch.int32).reshape(len(lengths), -1)
    # A current-token page can be evicted; its input projections still pool.
    table[0, 0] = 0
    page_count = table.max().item() + 1
    page_elements = block_size * 2 * width
    backing = torch.randn(page_count, page_elements + 32, generator=generator)
    state = backing[:, :page_elements].view(page_count, block_size, 2 * width)
    kv = torch.randn(tokens, width, generator=generator)
    scores = torch.randn(tokens, width, generator=generator)
    ape = torch.randn(ratio, width, generator=generator)
    norm = torch.randn(head_dim, generator=generator)
    output_rows = min(tokens, tokens // ratio + len(lengths))
    angles = torch.randn(output_rows, 32, generator=generator).repeat_interleave(2, -1)
    sin, cos = angles.sin(), angles.cos()
    device_backing = backing.npu()
    device_state = device_backing[:, :page_elements].view_as(state)
    arguments = [tensor.npu() for tensor in (kv, scores, ape, norm, sin, cos, table, cumulative, starts)]

    def run():
        device_kv, device_scores, device_ape, device_norm, device_sin, device_cos, device_table, cu, pos = arguments
        return compressor_from_projected(
            device_kv,
            device_scores,
            device_state,
            device_ape,
            device_norm,
            device_sin,
            device_cos,
            state_block_table=device_table,
            cu_seqlens=cu,
            start_pos=pos,
            compress_ratio=ratio,
            norm_eps=1e-6,
            output_dtype=dtype,
        )

    if use_graph:
        run()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            actual = run()
        # Replay consumes updated projections; static capture values must not leak.
        kv.add_(0.3)
        arguments[0].copy_(kv)
        device_backing.copy_(backing)
        graph.replay()
    else:
        actual = run()
    expected, expected_state = projected_reference(
        kv, scores, state, ape, norm, sin, cos, table, cumulative, starts, ratio, dtype
    )
    tolerance = 2**-6 if dtype == torch.bfloat16 else 2**-9
    torch.testing.assert_close(actual.cpu(), expected, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(device_state.cpu(), expected_state, rtol=0, atol=0)
    torch.testing.assert_close(device_backing[:, page_elements:].cpu(), backing[:, page_elements:], rtol=0, atol=0)
    torch.testing.assert_close(device_state[0].cpu(), state[0], rtol=0, atol=0)


@pytest.mark.parametrize("ratio,head_dim", [(4, 128), (128, 512)])
@pytest.mark.parametrize("history_page", [0, 4])
@torch.inference_mode()
def test_projected_compressor_history_page_matches_native(ratio, head_dim, history_page):
    enable_custom_op()
    coefficient = 2 if ratio == 4 else 1
    width = coefficient * head_dim
    block_size = ratio // 2
    # The last token completes the second group. The first half of this group
    # reads from the selected page. The incoming token belongs to page three.
    table = torch.tensor([[1, 2, history_page, 3]], dtype=torch.int32, device="npu")
    cumulative = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    start = torch.tensor([2 * ratio - 1], dtype=torch.int32, device="npu")
    state = torch.zeros(5, block_size, 2 * width, device="npu")
    state[:, :, :width] = 1
    # Page zero dominates softmax whenever it is read. A spurious read
    # flips the even columns even if the other history pages are correct.
    state[0, :, :width:2] = -1
    state[0, :, width:] = 16
    projected_state = state.clone()
    page_zero = state[0].clone()
    hidden = torch.zeros(1, 1024, dtype=torch.bfloat16, device="npu")
    weight = hidden.new_zeros((width, hidden.shape[1]))
    projections = torch.zeros(1, width, device="npu")
    ape = torch.zeros(ratio, width, device="npu")
    norm = torch.ones(head_dim, device="npu")
    sin = torch.zeros(1, 64, device="npu")
    cos = torch.ones_like(sin)
    native = torch.ops._C_ascend.compressor(
        hidden,
        weight,
        weight,
        state,
        ape,
        norm,
        sin,
        cos,
        state_block_table=table,
        cu_seqlens=cumulative,
        seqused=None,
        start_pos=start,
        rope_head_dim=64,
        cmp_ratio=ratio,
        coff=coefficient,
        norm_eps=1e-6,
        rotary_mode=2,
        cache_mode=1,
    )
    projected = compressor_from_projected(
        projections,
        projections,
        projected_state,
        ape,
        norm,
        sin,
        cos,
        state_block_table=table,
        cu_seqlens=cumulative,
        start_pos=start,
        compress_ratio=ratio,
        norm_eps=1e-6,
        output_dtype=hidden.dtype,
    )
    torch.testing.assert_close(projected, native, rtol=2**-6, atol=2**-6)
    expected_sign = -1 if history_page == 0 else 1
    torch.testing.assert_close(native[0, ::2], torch.full_like(native[0, ::2], expected_sign), rtol=0, atol=2**-6)
    torch.testing.assert_close(projected_state[0], page_zero, rtol=0, atol=0)
    torch.testing.assert_close(state[0], page_zero, rtol=0, atol=0)


@pytest.mark.parametrize("head_dim", [128, 512])
@pytest.mark.parametrize("use_graph", [False, True])
def test_projected_compressor_long_c4(head_dim, use_graph):
    # Exceed the hardware core count so each core processes several cache rows.
    test_projected_compressor_paged_chunks(4, head_dim, torch.bfloat16, use_graph, prefill_length=384)


@torch.inference_mode()
def test_projected_compressor_empty_input():
    kv = torch.empty(0, 256, dtype=torch.float32, device="npu")
    state = torch.zeros(2, 8, 512, dtype=torch.float32, device="npu")
    output = compressor_from_projected(
        kv,
        kv,
        state,
        torch.zeros(4, 256, device="npu"),
        torch.ones(128, device="npu"),
        torch.empty(0, 64, device="npu"),
        torch.empty(0, 64, device="npu"),
        state_block_table=torch.ones(1, 1, dtype=torch.int32, device="npu"),
        cu_seqlens=torch.zeros(2, dtype=torch.int32, device="npu"),
        start_pos=torch.zeros(1, dtype=torch.int32, device="npu"),
        compress_ratio=4,
        norm_eps=1e-6,
        output_dtype=torch.bfloat16,
    )
    assert output.shape == (0, 128)
    assert torch.count_nonzero(state).item() == 0


@pytest.mark.parametrize("ratio", [4, 128])
@torch.inference_mode()
def test_projected_compressor_many_requests_spans_owner_chunks(ratio):
    """Cover >OWNER_REQUEST_CHUNK requests, padded tails, and precomputed owner reuse."""
    generator = torch.Generator().manual_seed(64881 + ratio)
    head_dim = 128 if ratio == 4 else 512
    width = (2 if ratio == 4 else 1) * head_dim
    num_requests = OWNER_REQUEST_CHUNK + 44
    lengths = [0 if r % 17 == 0 else (2 if r % 19 == 0 else 1) for r in range(num_requests)]
    starts_list = [-1 if r % 23 == 0 else (r * 7) % (2 * ratio) for r in range(num_requests)]
    cumulative = torch.tensor([0] + lengths, dtype=torch.int32).cumsum(0).int()
    starts = torch.tensor(starts_list, dtype=torch.int32)
    tokens = sum(lengths)
    block_size = 8 if ratio == 4 else 32
    max_position = max(max(start, 0) + length for start, length in zip(starts_list, lengths))
    blocks_per_request = (max_position + block_size - 1) // block_size + 1
    table = torch.arange(1, 1 + num_requests * blocks_per_request, dtype=torch.int32).reshape(num_requests, -1)
    page_count = table.max().item() + 1
    state = torch.randn(page_count, block_size, 2 * width, generator=generator)
    kv = torch.randn(tokens, width, generator=generator)
    scores = torch.randn(tokens, width, generator=generator)
    ape = torch.randn(ratio, width, generator=generator)
    norm = torch.randn(head_dim, generator=generator)
    output_rows = min(tokens, tokens // ratio + num_requests)
    angles = torch.randn(output_rows, 32, generator=generator).repeat_interleave(2, -1)
    sin, cos = angles.sin(), angles.cos()
    dev_cu, dev_starts, dev_table = cumulative.npu(), starts.npu(), table.npu()
    dev_kv, dev_scores, dev_ape, dev_norm = kv.npu(), scores.npu(), ape.npu(), norm.npu()
    dev_sin, dev_cos = sin.npu(), cos.npu()
    owners = build_projected_compressor_owners(
        dev_cu,
        dev_starts,
        num_tokens=tokens,
        num_outputs=output_rows,
        compress_ratio=ratio,
    )
    state_auto = state.npu()
    state_reused = state.npu()
    out_auto = compressor_from_projected(
        dev_kv,
        dev_scores,
        state_auto,
        dev_ape,
        dev_norm,
        dev_sin,
        dev_cos,
        state_block_table=dev_table,
        cu_seqlens=dev_cu,
        start_pos=dev_starts,
        compress_ratio=ratio,
        norm_eps=1e-6,
        output_dtype=torch.bfloat16,
    )
    out_reused = compressor_from_projected(
        dev_kv,
        dev_scores,
        state_reused,
        dev_ape,
        dev_norm,
        dev_sin,
        dev_cos,
        state_block_table=dev_table,
        cu_seqlens=dev_cu,
        start_pos=dev_starts,
        compress_ratio=ratio,
        norm_eps=1e-6,
        output_dtype=torch.bfloat16,
        owners=owners,
    )
    expected, expected_state = projected_reference(
        kv, scores, state, ape, norm, sin, cos, table, cumulative, starts, ratio, torch.bfloat16
    )
    torch.testing.assert_close(out_reused.cpu(), out_auto.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(state_reused.cpu(), state_auto.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(out_reused.cpu(), expected, rtol=2**-6, atol=2**-6)
    torch.testing.assert_close(state_reused.cpu(), expected_state, rtol=0, atol=0)


@torch.inference_mode()
def test_projected_compressor_graph_replay_updates_active_requests():
    """ACLGraph replay must recompute owner maps and re-zero newly padded output rows."""
    generator = torch.Generator().manual_seed(64882)
    ratio, head_dim = 4, 128
    width, block_size = 2 * head_dim, 8
    num_requests, tokens = 8, 8
    cumulative = torch.arange(num_requests + 1, dtype=torch.int32)
    starts_capture = torch.full((num_requests,), ratio - 1, dtype=torch.int32)
    starts_replay = torch.tensor([ratio - 1, ratio - 1, 0, -1, -1, -1, -1, -1], dtype=torch.int32)
    table = torch.arange(1, 1 + num_requests * 2, dtype=torch.int32).reshape(num_requests, 2)
    state = torch.randn(table.max().item() + 1, block_size, 2 * width, generator=generator)
    kv = torch.randn(tokens, width, generator=generator)
    scores = torch.randn(tokens, width, generator=generator)
    ape = torch.randn(ratio, width, generator=generator)
    norm = torch.randn(head_dim, generator=generator)
    angles = torch.randn(tokens, 32, generator=generator).repeat_interleave(2, -1)
    sin, cos = angles.sin(), angles.cos()
    dev_state = state.npu()
    dev_kv, dev_scores, dev_ape, dev_norm = kv.npu(), scores.npu(), ape.npu(), norm.npu()
    dev_sin, dev_cos, dev_table = sin.npu(), cos.npu(), table.npu()
    dev_cu, dev_starts = cumulative.npu(), starts_capture.npu()

    def run():
        owners = build_projected_compressor_owners(
            dev_cu,
            dev_starts,
            num_tokens=tokens,
            num_outputs=tokens,
            compress_ratio=ratio,
        )
        return compressor_from_projected(
            dev_kv,
            dev_scores,
            dev_state,
            dev_ape,
            dev_norm,
            dev_sin,
            dev_cos,
            state_block_table=dev_table,
            cu_seqlens=dev_cu,
            start_pos=dev_starts,
            compress_ratio=ratio,
            norm_eps=1e-6,
            output_dtype=torch.bfloat16,
            owners=owners,
        )

    run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = run()
    dev_state.copy_(state)
    dev_starts.copy_(starts_replay)
    graph.replay()
    expected, expected_state = projected_reference(
        kv, scores, state, ape, norm, sin, cos, table, cumulative, starts_replay, ratio, torch.bfloat16
    )
    torch.testing.assert_close(actual.cpu(), expected, rtol=2**-6, atol=2**-6)
    torch.testing.assert_close(actual.cpu()[2:], torch.zeros_like(expected[2:]), rtol=0, atol=0)
    torch.testing.assert_close(dev_state.cpu(), expected_state, rtol=0, atol=0)


@torch.inference_mode()
def test_projected_compressor_zero_outputs_updates_state():
    """Zero allocated output rows still writes incoming token state."""
    generator = torch.Generator().manual_seed(64883)
    ratio, head_dim = 4, 128
    width, block_size = 2 * head_dim, 8
    kv = torch.randn(3, width, generator=generator)
    scores = torch.randn(3, width, generator=generator)
    ape = torch.randn(ratio, width, generator=generator)
    state = torch.zeros(3, block_size, 2 * width)
    table = torch.tensor([[1], [2]], dtype=torch.int32)
    cumulative = torch.tensor([0, 2, 3], dtype=torch.int32)
    starts = torch.tensor([0, 1], dtype=torch.int32)
    dev_state = state.npu()
    output = compressor_from_projected(
        kv.npu(),
        scores.npu(),
        dev_state,
        ape.npu(),
        torch.ones(head_dim, device="npu"),
        torch.empty(0, 64, device="npu"),
        torch.empty(0, 64, device="npu"),
        state_block_table=table.npu(),
        cu_seqlens=cumulative.npu(),
        start_pos=starts.npu(),
        compress_ratio=ratio,
        norm_eps=1e-6,
        output_dtype=torch.bfloat16,
    )
    _, expected_state = projected_reference(
        kv,
        scores,
        state,
        ape,
        torch.ones(head_dim),
        torch.empty(0, 64),
        torch.empty(0, 64),
        table,
        cumulative,
        starts,
        ratio,
        torch.bfloat16,
    )
    assert output.shape == (0, head_dim)
    torch.testing.assert_close(dev_state.cpu(), expected_state, rtol=0, atol=0)
