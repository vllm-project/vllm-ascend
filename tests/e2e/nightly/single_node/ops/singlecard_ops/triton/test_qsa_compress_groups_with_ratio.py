# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from vllm.triton_utils import HAS_TRITON, triton

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.qwen4_exp import qsa as qsa_module
from vllm_ascend.ops.triton.qwen4_exp.qsa import (
    _compress_qsa_groups_kernel,
    qsa_compress_groups_with_ratio,
    qsa_store_cache_rows,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_compressed_cache import try_qsa_compress_groups_norm_rope_store
from vllm_ascend.ops.triton.qwen4_exp.qsa_rmsnorm_mrope import triton_qsa_rmsnorm_mrope

pytestmark = [
    pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
        reason="Requires Ascend A2/A3/A5",
    ),
    pytest.mark.skipif(not HAS_TRITON, reason="Triton is not available"),
]


def _segmented(*args, **kwargs):
    assert try_qsa_compress_groups_norm_rope_store(*args, **kwargs, norm_eps=1e-6)


@pytest.fixture(params=[qsa_compress_groups_with_ratio, _segmented], ids=["upstream", "segmented"])
def compress_norm_store(request):
    return request.param


def _inputs(with_positions: bool, chunk: int):
    torch.manual_seed(42)
    requests, ring_size, width = 3, 4, 128
    rows = requests * chunk
    raw = torch.randn(rows, 1, width + 32, dtype=torch.bfloat16, device="npu")[:, :, :width]
    ring = torch.randn(requests, ring_size, 1, width + 32, dtype=torch.bfloat16, device="npu")[:, :, :, :width]
    # Different request positions exercise old-state reads, wraparound and mixed groups.
    end = (torch.tensor([7, 19, 27], device="npu")[:, None] + torch.arange(chunk, device="npu")[None, :]).reshape(-1)
    position_rows = torch.stack((end, end + 11, end + 23), dim=-1).view(rows, 1, 3)
    rope = torch.randint(-3, 140, (requests, ring_size, 1, 6), dtype=torch.int64, device="npu")[:, :, :, ::2]
    table = torch.tensor([[2, 99], [0, 99], [1, 99]], dtype=torch.int32, device="npu")[:, :1]
    owners = torch.arange(requests, dtype=torch.int32, device="npu").repeat_interleave(chunk)
    starts = torch.arange(0, rows + 1, chunk, dtype=torch.int32, device="npu")
    slots = torch.where((end + 1) % 4 == 0, torch.arange(rows, device="npu"), -1)
    weight = torch.randn(width, dtype=torch.bfloat16, device="npu")
    rotary = torch.randn(129, 80, dtype=torch.bfloat16, device="npu")[:, :64]
    cache = torch.full((rows + 1, 2, 1, width + 16), 17, dtype=torch.bfloat16, device="npu")[:, :, :, :width]
    args = (raw, position_rows, ring, table, owners, starts, end, slots, 4, rope if with_positions else None)
    return args, weight, rotary, cache


def _unfused(args, weight, rotary, cache):
    result = qsa_compress_groups_with_ratio(*args)
    assert result is not None
    pooled, first = result
    gathered = rotary[first.T.clamp(0, rotary.shape[0] - 1)]
    normalized = triton_qsa_rmsnorm_mrope(pooled, weight, gathered, 1e-6, [11, 11, 10], 64)
    qsa_store_cache_rows(cache, args[7], normalized)


@pytest.mark.parametrize("with_positions", [False, True])
@pytest.mark.parametrize("chunk", [1, 4, 7, 342, 1366])
@pytest.mark.parametrize("contiguous_raw", [False, True], ids=["strided-raw", "contiguous-burst"])
@torch.inference_mode()
def test_compress_norm_store_matches_decomposition(with_positions, chunk, contiguous_raw, compress_norm_store):
    args, weight, rotary, cache = _inputs(with_positions, chunk)
    if contiguous_raw:
        args = (args[0].contiguous(), *args[1:])
    expected = cache.clone()
    old_ring = args[2].clone()
    _unfused(args, weight, rotary, expected)
    compress_norm_store(*args, norm_weight=weight, rotary_cache=rotary, compressed_cache=cache)
    if chunk >= 342:
        # On A5 the fused one-row reduction differs from the decomposed
        # multi-head normalization by one BF16 ULP at a rounding boundary
        # on both the upstream and segmented paths. Keep untouched cache slots exact.
        ulp = (cache.view(torch.int16).int() - expected.view(torch.int16).int()).abs()
        assert torch.all((ulp <= 1) | (cache == expected))
        live = torch.zeros(cache.shape[0] * cache.shape[1], dtype=torch.bool, device=cache.device)
        slots = args[7]
        live[slots[(slots >= 0) & (slots < live.numel())]] = True
        torch.testing.assert_close(cache.reshape(-1, 128)[~live], expected.reshape(-1, 128)[~live], rtol=0, atol=0)
    else:
        torch.testing.assert_close(cache, expected, rtol=0, atol=0)
    torch.testing.assert_close(args[2], old_ring, rtol=0, atol=0)


@torch.inference_mode()
def test_compressed_cache_replay_and_masked_slots(compress_norm_store):
    args, weight, rotary, cache = _inputs(True, 4)

    def run():
        compress_norm_store(*args, norm_weight=weight, rotary_cache=rotary, compressed_cache=cache)

    for _ in range(3):
        run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run()
    for offset in (0, 4, 8):
        # Same pointers and shapes, different key contents, positions and slot ownership.
        args[0].add_(0.125)
        args[2].mul_(0.875)
        args[6].add_(4)
        args[1].add_(offset)
        args[7][0] = -1
        # Exercise both the first invalid slot and slots beyond the last page.
        args[7][4] = cache.shape[0] * cache.shape[1] + offset
        args[7][8] = offset // 4
        cache.fill_(17)
        expected = cache.clone()
        _unfused(args, weight, rotary, expected)
        graph.replay()
        torch.testing.assert_close(cache, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_compressed_cache_empty_rows_and_invalid_contract():
    args, weight, rotary, cache = _inputs(True, 1)
    empty = list(args)
    for index in (0, 1, 4, 6, 7):
        empty[index] = empty[index][:0]
    result = qsa_compress_groups_with_ratio(*empty, norm_weight=weight, rotary_cache=rotary, compressed_cache=cache)
    assert result is None
    with pytest.raises(ValueError, match="norm weight"):
        qsa_compress_groups_with_ratio(*args, rotary_cache=rotary, compressed_cache=cache)
    with pytest.raises(ValueError, match="rotary cache"):
        qsa_compress_groups_with_ratio(*args, norm_weight=weight, rotary_cache=rotary[:, :32], compressed_cache=cache)


@torch.inference_mode()
def test_compression_transaction_preserves_ring_across_steps(compress_norm_store):
    args, weight, rotary, cache = _inputs(True, 1)
    reference_args = list(args)
    reference_args[2] = args[2].clone()
    reference_args[9] = args[9].clone()
    expected = cache.clone()
    for step in range(12):
        args[0].add_(0.125)
        args[6].add_(1)
        args[1].add_(1)
        args[7].copy_(torch.where((args[6] + 1) % 4 == 0, torch.arange(3, device="npu") * 2, -1))
        # Both paths must read the previous state before any row overwrites it.
        _unfused(reference_args, weight, rotary, expected)
        compress_norm_store(*args, norm_weight=weight, rotary_cache=rotary, compressed_cache=cache)
        raw_slots = args[3][:, 0].long() * args[2].shape[1] + args[6] % args[2].shape[1]
        for state in (args, reference_args):
            qsa_store_cache_rows(state[2], raw_slots, state[0])
            qsa_store_cache_rows(state[9], raw_slots, state[1])
        torch.testing.assert_close(cache, expected, rtol=0, atol=0, msg=f"compressed state at step {step}")
        torch.testing.assert_close(args[2], reference_args[2], rtol=0, atol=0)
        torch.testing.assert_close(args[9], reference_args[9], rtol=0, atol=0)


@torch.inference_mode()
def test_compress_qsa_groups_row_counts_reuse_compilation(monkeypatch: pytest.MonkeyPatch) -> None:
    isolated = triton.jit(
        _compress_qsa_groups_kernel.fn,
        do_not_specialize=_compress_qsa_groups_kernel.do_not_specialize,
    )
    compile_events: list[object] = []
    original_compile = isolated._do_compile

    def record_compile(*args, **kwargs):
        compile_events.append(args[0])
        return original_compile(*args, **kwargs)

    monkeypatch.setattr(isolated, "_do_compile", record_compile)
    monkeypatch.setattr(qsa_module, "_compress_qsa_groups_kernel", isolated)

    for chunk in (1, 4, 7, 64):
        args, weight, rotary, cache = _inputs(True, chunk)
        qsa_compress_groups_with_ratio(*args, norm_weight=weight, rotary_cache=rotary, compressed_cache=cache)
        torch.npu.synchronize()
        assert len(compile_events) == 1, (chunk, compile_events)


@torch.inference_mode()
def test_compress_contiguous_strided_and_ring_match_sequential_fp32_fold() -> None:
    torch.manual_seed(7)
    width, ring_size = 128, 4
    # Adversarial ratio-4 sequence: left-to-right FP32 fold yields +/-2**-28,
    # whereas pairwise reassociation can yield 0 or +/-2**-27.
    lane_vals = torch.tensor([1.0, 2.0**-26, -1.0, 2.0**-26], dtype=torch.bfloat16, device="npu")
    group_rows = torch.empty((4, 1, width), dtype=torch.bfloat16, device="npu")
    group_rows[:, :, 0::2] = lane_vals[:, None, None]
    group_rows[:, :, 1::2] = -lane_vals[:, None, None]

    expected_pooled = torch.empty((1, 1, width), dtype=torch.bfloat16, device="npu")
    expected_pooled[:, :, 0::2] = 2.0**-28
    expected_pooled[:, :, 1::2] = -(2.0**-28)

    table = torch.zeros((1, 1), dtype=torch.int32, device="npu")
    weight = torch.randn(width, dtype=torch.bfloat16, device="npu")
    rotary = torch.randn(64, 64, dtype=torch.bfloat16, device="npu")

    def _build_case(mode: str):
        ring = torch.zeros((1, ring_size, 1, width), dtype=torch.bfloat16, device="npu")
        if mode == "contiguous":
            raw = group_rows.contiguous()
            end = torch.arange(4, 8, dtype=torch.int64, device="npu")
            slots = torch.tensor([-1, -1, -1, 0], dtype=torch.int64, device="npu")
        elif mode == "strided":
            raw_backing = torch.zeros((4, 1, width + 32), dtype=torch.bfloat16, device="npu")
            raw_backing[:, :, :width] = group_rows
            raw = raw_backing[:, :, :width]
            end = torch.arange(4, 8, dtype=torch.int64, device="npu")
            slots = torch.tensor([-1, -1, -1, 0], dtype=torch.int64, device="npu")
        else:
            ring[0, 0] = group_rows[0]
            ring[0, 1] = group_rows[1]
            raw = group_rows[2:].contiguous()
            end = torch.tensor([6, 7], dtype=torch.int64, device="npu")
            slots = torch.tensor([-1, 0], dtype=torch.int64, device="npu")
        rows = raw.shape[0]
        pos_rows = torch.stack((end, end + 11, end + 23), dim=-1).view(rows, 1, 3)
        owners = torch.zeros(rows, dtype=torch.int32, device="npu")
        starts = torch.tensor([0, rows], dtype=torch.int32, device="npu")
        rope = torch.zeros((1, ring_size, 1, 3), dtype=torch.int64, device="npu")
        if mode == "chunk_boundary":
            rope[0, 0, 0] = torch.tensor([4, 15, 27], dtype=torch.int64, device="npu")
            rope[0, 1, 0] = torch.tensor([5, 16, 28], dtype=torch.int64, device="npu")
        return (raw, pos_rows, ring, table, owners, starts, end, slots, 4, rope)

    pooled_outputs = []
    fused_outputs = []
    for mode in ("contiguous", "strided", "chunk_boundary"):
        args = _build_case(mode)
        unfused_res = qsa_compress_groups_with_ratio(*args)
        assert unfused_res is not None
        pooled, _ = unfused_res
        torch.testing.assert_close(pooled[-1:], expected_pooled, rtol=0, atol=0)
        pooled_outputs.append(pooled[-1:].clone())

        expected_cache = torch.full((2, 2, 1, width), 17, dtype=torch.bfloat16, device="npu")
        fused_cache = expected_cache.clone()
        _unfused(args, weight, rotary, expected_cache)
        qsa_compress_groups_with_ratio(*args, norm_weight=weight, rotary_cache=rotary, compressed_cache=fused_cache)
        torch.testing.assert_close(fused_cache, expected_cache, rtol=0, atol=0)
        fused_outputs.append(fused_cache[0, 0].clone())

    for output in pooled_outputs[1:]:
        torch.testing.assert_close(output, pooled_outputs[0], rtol=0, atol=0)
    for output in fused_outputs[1:]:
        torch.testing.assert_close(output, fused_outputs[0], rtol=0, atol=0)
