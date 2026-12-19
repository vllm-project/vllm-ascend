# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.qwen4_exp.qsa import (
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
@torch.inference_mode()
def test_compress_norm_store_matches_decomposition(with_positions, chunk, compress_norm_store):
    args, weight, rotary, cache = _inputs(with_positions, chunk)
    expected = cache.clone()
    old_ring = args[2].clone()
    _unfused(args, weight, rotary, expected)
    compress_norm_store(*args, norm_weight=weight, rotary_cache=rotary, compressed_cache=cache)
    if compress_norm_store is qsa_compress_groups_with_ratio and chunk >= 342:
        # On A5 the upstream one-row reduction differs from the decomposed
        # multi-head normalization by one BF16 ULP at a rounding boundary.
        # Keep untouched cache slots exact; do not relax the segmented path.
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


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="MXFP8 C8 requires A5")
# Replay tiny rows with stored positions; cover partial and full pages without a Cartesian sweep.
@pytest.mark.parametrize(("chunk", "with_positions"), [(4, True), (342, False), (1366, True)])
@torch.inference_mode()
def test_compressed_indexer_fp8_packet(chunk, with_positions):
    from vllm_ascend.models.qwen4_exp.lightning_indexer import indexer_cache_views, quantize_indexer_rows

    args, weight, rotary, cache = _inputs(with_positions, chunk)
    # The short replay writes both sides of the page boundary (slots 127 and 128).
    pages = max(2, (cache.shape[0] + 127) // 128)
    raw = torch.full((pages, 128, 1, 132), 17, dtype=torch.uint8, device="npu")
    expected = raw.clone()
    keys, scales = indexer_cache_views(raw)
    ref_keys, ref_scales = indexer_cache_views(expected)
    before = args[2].clone()

    def reference():
        pooled, first = qsa_compress_groups_with_ratio(*args)
        gathered = rotary[first.T.clamp(0, rotary.shape[0] - 1)]
        normalized = triton_qsa_rmsnorm_mrope(pooled, weight, gathered, 1e-6, [11, 11, 10], 64)
        codes, factors = quantize_indexer_rows(normalized)
        qsa_store_cache_rows(ref_keys.view(torch.uint8), args[7], codes.view(torch.uint8))
        qsa_store_cache_rows(ref_scales.unsqueeze(-1), args[7], factors)

    def fused():
        _segmented(*args, norm_weight=weight, rotary_cache=rotary, compressed_cache=keys, compressed_scale_cache=scales)

    reference()
    fused()
    torch.testing.assert_close(raw.cpu(), expected.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(args[2], before, rtol=0, atol=0)
    if chunk == 4:
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            fused()
        for slot in (127, 0, 128):
            args[0].add_(0.125)
            args[7][0] = -1
            args[7][4] = slot
            args[7][8] = 3
            if slot == 128:
                # An all-zero pooled key must store a unit scale, not zero or NaN.
                args[0].zero_()
                args[2].zero_()
            expected.fill_(17)
            raw.fill_(17)
            reference()
            graph.replay()
            torch.testing.assert_close(raw.cpu(), expected.cpu(), rtol=0, atol=0)
            if slot == 128:
                assert scales[1, 0, 0].item() == 1.0
