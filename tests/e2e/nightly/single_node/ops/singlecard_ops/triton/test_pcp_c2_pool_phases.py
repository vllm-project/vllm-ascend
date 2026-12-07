# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real NPU checks for disjoint C2 phases and changing graph-replay metadata."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.deepseek_v41.cache_config import STATE_RING_ROWS
from vllm_ascend.ops.triton.compressor.compressor_triton import compressor_from_projected

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)


def _case(width):
    generator = torch.Generator().manual_seed(1024)
    requests, capacity = 8, 8
    tokens = requests * capacity + 3
    metadata = torch.tensor([
        [0, 1, 31, 32, 5, 7, 3, 1],
        [8, 7, 4, 5, 1, 0, 2, 3],
        [0] * requests,
        [index * capacity for index in range(requests)],
        [1, 2, 3, 4, 5, 6, 0, 7],
    ], dtype=torch.int32)
    previous = torch.tensor([-1, 0, 1, 2, -1, 3, 4, 0], dtype=torch.int64)
    kv = torch.randn(tokens, width, generator=generator)
    scores = torch.randn(tokens, width, generator=generator)
    ring = torch.randn(7, STATE_RING_ROWS, 2 * width, generator=generator)
    gathered = torch.randn(5, 2 * width, generator=generator)
    return SimpleNamespace(
        width=width, capacity=capacity, metadata_cpu=metadata, previous_cpu=previous,
        metadata=metadata.npu(), previous=previous.npu(), kv=kv.npu(), scores=scores.npu(),
        ring=ring.npu(), gathered=gathered.npu(), pending=torch.full_like(gathered, float("nan")).npu(),
        baseline=torch.empty(tokens, width, dtype=torch.bfloat16, device="npu"),
        actual=torch.full((tokens, width), 17, dtype=torch.bfloat16, device="npu"),
    )


def _launch(case, output, phase, carrier, cores):
    return compressor_from_projected(
        case.kv, case.scores, case.ring, case.metadata, output,
        max_query_len=case.capacity, num_cores=cores,
        prev_rows=carrier, prev_row_indices=case.previous, pool_phase=phase,
    )


def _reference(case):
    """Token-position oracle, independent of the kernel's group-slot traversal."""
    kv, scores = case.kv.cpu(), case.scores.cpu()
    ring, gathered = case.ring.cpu(), case.gathered.cpu()
    result = torch.zeros_like(kv, dtype=torch.bfloat16)
    deferred = []
    for request, (start, used, _, base, block) in enumerate(case.metadata_cpu.T.tolist()):
        if not 0 < block < ring.shape[0]:
            continue
        for offset in range(used):
            position = start + offset
            if position % 2 == 0:
                continue
            if offset:
                previous = torch.cat((kv[base + offset - 1], scores[base + offset - 1]))
            elif case.previous_cpu[request] >= 0:
                previous = gathered[int(case.previous_cpu[request])]
                deferred.append(base + offset)
            else:
                previous = ring[block, (position - 1) % STATE_RING_ROWS]
            keys = torch.stack((previous[:case.width], kv[base + offset]))
            gates = torch.stack((previous[case.width:], scores[base + offset]))
            result[base + offset] = (gates.softmax(0) * keys).sum(0).bfloat16()
    return result, deferred


@pytest.mark.parametrize("width", [128, 512])
@pytest.mark.parametrize("cores", [1, 8])
@torch.inference_mode()
def test_disjoint_phases_do_not_read_pending_gather_or_modify_ring(width, cores):
    case = _case(width)
    ring_before = case.ring.clone()
    _launch(case, case.baseline, 0, case.gathered, cores)
    _launch(case, case.actual, 1, case.pending, cores)
    torch.npu.synchronize()
    oracle, deferred = _reference(case)
    torch.testing.assert_close(case.baseline.cpu(), oracle, rtol=2**-6, atol=2**-6)
    expected_partial = case.baseline.cpu().clone()
    expected_partial[deferred] = 0
    torch.testing.assert_close(case.actual.cpu(), expected_partial, rtol=0, atol=0)
    assert torch.isfinite(case.actual).all().item()
    case.pending.copy_(case.gathered)
    _launch(case, case.actual, 2, case.pending, cores)
    torch.npu.synchronize()
    torch.testing.assert_close(case.actual, case.baseline, rtol=0, atol=0)
    torch.testing.assert_close(case.ring, ring_before, rtol=0, atol=0)


@pytest.mark.parametrize("width", [128, 512])
@torch.inference_mode()
def test_split_pooling_graph_replay_observes_new_device_controls(width):
    case = _case(width)
    ring_before = case.ring.clone()
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())

    def run():
        case.pending.fill_(float("nan"))
        _launch(case, case.actual, 1, case.pending, 8)
        case.pending.copy_(case.gathered)
        _launch(case, case.actual, 2, case.pending, 8)

    with torch.npu.stream(stream):
        for _ in range(3):
            _launch(case, case.baseline, 0, case.gathered, 8)
            run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        run()
    pointers = tuple(tensor.data_ptr() for tensor in (case.kv, case.scores, case.metadata, case.previous, case.actual))
    for step in range(4):
        with torch.npu.stream(stream):
            case.metadata_cpu[0] += 1
            case.metadata_cpu[1, :6] = torch.tensor([7, 6, 3, 4, 0, step % 2], dtype=torch.int32)
            case.previous_cpu[:] = torch.tensor([0, -1, 2, -1, 1, -1, 3, 4], dtype=torch.int64)
            case.metadata.copy_(case.metadata_cpu)
            case.previous.copy_(case.previous_cpu)
            case.kv.add_(0.125)
            case.scores.mul_(0.875)
            case.gathered.add_(0.25)
            _launch(case, case.baseline, 0, case.gathered, 8)
            graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(case.actual, case.baseline, rtol=0, atol=0)
        oracle, _ = _reference(case)
        torch.testing.assert_close(case.actual.cpu(), oracle, rtol=2**-6, atol=2**-6)
        torch.testing.assert_close(case.ring, ring_before, rtol=0, atol=0)
        assert pointers == tuple(
            tensor.data_ptr() for tensor in (case.kv, case.scores, case.metadata, case.previous, case.actual)
        )
