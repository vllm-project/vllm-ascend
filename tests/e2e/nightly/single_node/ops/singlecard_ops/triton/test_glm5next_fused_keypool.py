# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton import glm5_next_cann_keypool as adapters

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)

# GLM-5.3-Flash uses R4, D128 and 128 raw tokens per logical cache page.
POOL_RATIO = 4
HEAD_DIM = 128
CONTEXT = 256 * 1024
POOLED_PAGE_ROWS = 128 // POOL_RATIO

FP32_TOLERANCE = dict(atol=2**-16, rtol=2**-10, max_abs=0.01)
BF16_TOLERANCE = dict(atol=2**-6, rtol=2**-6, max_abs=1.0)
# E4M3 spacing at one, with the BF16 prequantization tolerance near zero.
FP8_RTOL = torch.finfo(torch.float8_e4m3fn).eps
FP8_ATOL = BF16_TOLERANCE["atol"]


def assert_precision(actual, expected, *, atol, rtol, max_abs):
    expected = expected.double()
    error = (actual.double() - expected).abs()
    assert torch.isfinite(error).all()
    assert error.max().item() <= max_abs
    assert (error <= atol + rtol * expected.abs()).double().mean().item() >= 0.99


@pytest.mark.parametrize(
    "fp8",
    [
        pytest.param(False, id="bf16"),
        pytest.param(
            True,
            id="fp8",
            marks=pytest.mark.skipif(
                get_ascend_device_type() != AscendDeviceType.A5,
                reason="FP8 LI cache requires Ascend 950",
            ),
        ),
    ],
)
@pytest.mark.parametrize("batch,query_width", [(4, 1), (1, 8), (2, 5), (4, 8), (80, 16)])
@torch.inference_mode()
def test_fused_projection_cache_write_replays_changed_ring_metadata(fp8, batch, query_width):
    ratio, dim = POOL_RATIO, HEAD_DIM
    speculative = query_width > 1
    capacity = ratio + query_width - 1
    cache_rows = POOLED_PAGE_ROWS
    device = "npu"
    projected_cpu = (torch.arange(batch * query_width * 2 * dim, dtype=torch.float32) % 37 - 18).view(-1, 2 * dim)
    projected_cpu = (projected_cpu / 8).to(torch.bfloat16)
    projected_cpu[0, :dim].fill_(3)  # Constant K exercises LayerNorm at zero variance.
    projected = projected_cpu.to(device)
    gamma = torch.linspace(0.75, 1.25, dim)
    beta = torch.linspace(-0.125, 0.125, dim)
    ape = torch.arange(ratio * dim, dtype=torch.float32).reshape(ratio, dim).remainder(11) / 16 - 0.25
    norm_weight, norm_bias, ape_device = (value.to(device) for value in (gamma, beta, ape))
    eps = 1e-6
    # The dispatch boundary also exercises nonunit metadata strides during replay.
    meta_stride = 2 if query_width == 16 else 1
    metadata = SimpleNamespace(
        query_start_loc=torch.zeros((batch + 1, meta_stride), dtype=torch.int32, device=device)[:, 0],
        start_pos=torch.zeros((batch, meta_stride), dtype=torch.int32, device=device)[:, 0],
        slot_mapping=torch.full((projected.shape[0], meta_stride), -1, device=device)[:, 0],
    )
    buffers = {
        name: torch.empty(batch, capacity, dtype=torch.int64, device=device) for name in ("writes", "state", "retained")
    }
    buffers["history"] = torch.empty(batch, ratio, dtype=torch.int64, device=device)
    common = SimpleNamespace(
        num_reqs=batch,
        query_start_loc=metadata.query_start_loc,
        seq_lens=torch.zeros_like(metadata.start_pos),
        positions=torch.zeros_like(metadata.slot_mapping),
        slot_mapping=torch.full_like(metadata.slot_mapping, -1),
        block_table_tensor=torch.arange(batch, dtype=torch.int32, device=device).view(-1, 1),
        num_actual_tokens=0,
    )
    seed = (torch.arange(batch * capacity * 2 * dim, dtype=torch.float32) % 13 - 6).view(batch, capacity, 2 * dim)
    seed /= 8
    # The B1/Q8 serving case uses compact pages. The other cases exercise padding.
    page_multiplier = 1 if batch == 1 else 2
    page_rows = page_multiplier * capacity
    tail_storage = torch.empty(batch, page_rows, 2 * dim, device=device)
    tail = tail_storage[:, :capacity]
    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    cache_storage = torch.empty(batch, page_multiplier * cache_rows, 1, dim, dtype=dtype, device=device)
    cache = cache_storage[:, :cache_rows]
    scale_storage = torch.empty(batch, page_multiplier * cache_rows, 1, 1, device=device) if fp8 else None
    scales = scale_storage[:, :cache_rows] if scale_storage is not None else None

    def run():
        adapters.fused_keypool_and_write_caches(
            projected,
            tail,
            cache,
            scales,
            metadata,
            tail_metadata,
            norm_weight,
            norm_bias,
            ape_device,
            eps,
            query_width,
        )

    def reset():
        tail_storage.fill_(17)
        tail.copy_(seed)
        cache_storage.view(torch.uint8).zero_()
        if scale_storage is not None:
            scale_storage.fill_(1)

    def snapshot():
        tail_cpu = tail_storage.cpu()
        cache_bytes = cache_storage.view(torch.uint8).cpu()
        scale_cpu = scale_storage.cpu() if scale_storage is not None else torch.empty(0)
        assert (tail_cpu[:, capacity:] == 17).all()
        assert (cache_bytes[:, cache_rows:] == 0).all()
        if fp8:
            assert (scale_cpu[:, cache_rows:] == 1).all()
        return tail_cpu[:, :capacity], cache_bytes[:, :cache_rows], scale_cpu[:, :cache_rows] if fp8 else scale_cpu

    captured = None
    invalid_phase, invalid_period = 1, 3
    for iteration in range(3):
        lengths = (query_width,) * batch
        starts = tuple(CONTEXT + (req + ratio - 1) % ratio for req in range(batch))
        if iteration == 1:
            # Same allocated graph bucket with partial, empty and invalid rows.
            lengths = tuple((query_width, 1, 0, query_width - 1)[req % ratio] for req in range(batch))
            starts = tuple(CONTEXT + (10, 15, 22, 25)[req % ratio] for req in range(batch))
        elif iteration == 2:
            lengths = (0,) * batch

        ends, positions, slots, compressed = [0], [], [], []
        expected_tail = seed.clone()
        expected_pools = torch.zeros(batch, cache_rows, 1, dim)
        tail_written = torch.zeros((batch, capacity), dtype=torch.bool)
        pool_written = torch.zeros((batch, cache_rows), dtype=torch.bool)
        for req, (length, start) in enumerate(zip(lengths, starts)):
            key, gate = projected_cpu[ends[-1] : ends[-1] + length].float().split(dim, dim=-1)
            normalized = F.layer_norm(key, (dim,), gamma, beta, eps)
            current = torch.cat((normalized, gate), dim=-1)
            for row, position in enumerate(range(start, start + length)):
                valid = iteration == 0 or (row + req) % invalid_period != invalid_phase
                positions.append(position)
                slots.append(position if valid else -1)
                complete = (position + 1) % ratio == 0
                pool_row = position // ratio % cache_rows
                slot = req * cache_rows + pool_row if valid else batch * cache_rows
                compressed.append(slot if complete else -1)
                if complete and valid:
                    rows = torch.stack(
                        [
                            seed[req, p % capacity] if p < start else current[p - start]
                            for p in range(position + 1 - ratio, position + 1)
                        ]
                    )
                    probability = torch.softmax(rows[:, dim:] + ape, dim=0).to(torch.bfloat16).float()
                    expected_pools[req, pool_row, 0] = (probability * rows[:, :dim]).sum(dim=0).bfloat16()
                    pool_written[req, pool_row] = True
                trailing = position >= (start + length) // ratio * ratio
                if (speculative and valid) or (not speculative and trailing):
                    expected_tail[req, position % capacity] = current[row]
                    tail_written[req, position % capacity] = True
            ends.append(ends[-1] + length)

        padding = projected.shape[0] - ends[-1]
        metadata.query_start_loc.copy_(torch.tensor(ends))
        metadata.start_pos.copy_(torch.tensor(starts))
        metadata.slot_mapping.copy_(torch.tensor(compressed + [-1] * padding))
        common.seq_lens.copy_(torch.tensor([length + start for length, start in zip(lengths, starts)]))
        common.positions.copy_(torch.tensor(positions + [0] * padding))
        common.slot_mapping.copy_(torch.tensor(slots + [-1] * padding))
        common.num_actual_tokens = ends[-1]
        inputs = adapters.build_tail_inputs(
            common, ratio, capacity, page_rows, query_width if speculative else 0, buffers
        )
        if iteration == 1 and speculative:
            # Use skipped rows to exercise out-of-range and in-page padding destinations.
            inputs.write_indices[0, invalid_phase] = batch * page_rows
            if page_rows > capacity:
                inputs.write_indices[0, invalid_phase + invalid_period] = capacity
        tail_metadata = SimpleNamespace(cann_inputs=inputs)
        reset()
        run()
        eager = snapshot()

        torch.testing.assert_close(eager[0][:, :, dim:], expected_tail[:, :, dim:], atol=0, rtol=0)
        torch.testing.assert_close(eager[0][~tail_written], seed[~tail_written], atol=0, rtol=0)
        if tail_written.any():
            assert_precision(eager[0][tail_written][:, :dim], expected_tail[tail_written][:, :dim], **FP32_TOLERANCE)

        cache_values = eager[1].view(dtype).float()
        assert (eager[1][~pool_written] == 0).all()
        if fp8:
            assert (eager[2][~pool_written] == 1).all()
            maximum = expected_pools.abs().amax(dim=-1, keepdim=True)
            expected_scales = torch.where(maximum > 0, maximum / torch.finfo(dtype).max, 1.0)
            if pool_written.any():
                assert_precision(eager[2][pool_written], expected_scales[pool_written], **FP32_TOLERANCE)
                golden = (expected_pools / expected_scales).to(dtype).float() * expected_scales
                assert_precision(
                    (cache_values * eager[2])[pool_written],
                    golden[pool_written],
                    atol=FP8_ATOL,
                    rtol=FP8_RTOL,
                    max_abs=FP8_ATOL + FP8_RTOL * golden.abs().max().item(),
                )
        elif pool_written.any():
            assert_precision(cache_values[pool_written], expected_pools[pool_written], **BF16_TOLERANCE)

        if captured is None:
            captured = torch.npu.NPUGraph()
            with torch.npu.graph(captured):
                run()
        reset()
        captured.replay()
        replay = snapshot()
        for expected, actual in zip(eager, replay):
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)


def test_fused_keypool_skips_indices_that_would_wrap_in_int32():
    ratio, dim = POOL_RATIO, HEAD_DIM
    device = "npu"
    projected = torch.ones(ratio, 2 * dim, dtype=torch.bfloat16, device=device)
    tail = torch.zeros(1, ratio, 2 * dim, device=device)
    cache = torch.zeros(1, 2, 1, dim, dtype=torch.bfloat16, device=device)
    # A 32-bit cast would turn this out-of-range slot into in-range slot 1.
    invalid_slot = 2**32 + 1
    pooled_slots = torch.full((ratio,), -1, dtype=torch.int64, device=device)
    pooled_slots[-1] = invalid_slot
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, ratio], dtype=torch.int32, device=device),
        start_pos=torch.zeros(1, dtype=torch.int32, device=device),
        slot_mapping=pooled_slots,
    )
    tail_metadata = SimpleNamespace(
        cann_inputs=SimpleNamespace(
            write_indices=torch.full((1, 1), invalid_slot, dtype=torch.int64, device=device),
            history_indices=torch.zeros((1, ratio), dtype=torch.int64, device=device),
            retained_indices=torch.zeros((1, 1), dtype=torch.int64, device=device),
            page_rows=ratio,
        )
    )
    weight = torch.ones(dim, device=device)
    bias = torch.ones_like(weight)
    ape = torch.zeros(ratio, dim, device=device)

    adapters.fused_keypool_and_write_caches(
        projected, tail, cache, None, metadata, tail_metadata, weight, bias, ape, 1e-6, ratio
    )

    assert torch.count_nonzero(tail.cpu()) == 0
    assert torch.count_nonzero(cache.cpu()) == 0


@pytest.mark.parametrize(
    "dtype,has_scales,error,message",
    [
        (torch.int8, False, TypeError, "bfloat16 or float8_e4m3fn"),
        (torch.float8_e4m3fn, False, ValueError, "FP8 cache and FP32 scales"),
        (torch.bfloat16, True, ValueError, "FP8 cache and FP32 scales"),
    ],
)
def test_fused_keypool_validates_cache_dtype_and_scale_presence(dtype, has_scales, error, message):
    cache = torch.empty(1, 1, 1, HEAD_DIM, dtype=dtype, device="cpu")
    scales = torch.empty(1, 1, device="cpu") if has_scales else None
    # The dtype and scale checks run before the wrapper reads metadata or launches Triton.
    with pytest.raises(error, match=message):
        adapters.fused_keypool_and_write_caches(None, None, cache, scales, None, None, None, None, None, 1e-6, 1)
