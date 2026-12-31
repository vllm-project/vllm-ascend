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
POOL_RATIO, HEAD_DIM, CONTEXT, CACHE_ROWS = 4, 128, 256 * 1024, 32
FP32_TOL = dict(atol=2**-16, rtol=2**-10, max_abs=0.01)
BF16_TOL = dict(atol=2**-6, rtol=2**-6, max_abs=1.0)


def assert_precision(actual, expected, *, atol, rtol, max_abs):
    if not actual.numel():
        return
    expected = expected.double()
    error = (actual.double() - expected).abs()
    assert torch.isfinite(error).all() and error.max().item() <= max_abs
    assert (error <= atol + rtol * expected.abs()).double().mean().item() >= 0.99


@pytest.mark.parametrize(
    "fp8,batch,query_width",
    [
        (False, 4, 1),
        (False, 2, 5),
        pytest.param(
            True,
            80,
            16,
            marks=pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="FP8 requires A5"),
        ),
    ],
)
@torch.inference_mode()
def test_fused_projection_cache_write_replays_changed_ring_metadata(fp8, batch, query_width):
    ratio, dim, dev = POOL_RATIO, HEAD_DIM, "npu"
    speculative, capacity = query_width > 1, ratio + query_width - 1
    projected_cpu = (
        ((torch.arange(batch * query_width * 2 * dim, dtype=torch.float32) % 37 - 18) / 8)
        .view(-1, 2 * dim)
        .to(torch.bfloat16)
    )
    projected_cpu[0, :dim].fill_(3)
    projected = projected_cpu.to(dev)
    gamma, beta = torch.linspace(0.75, 1.25, dim), torch.linspace(-0.125, 0.125, dim)
    ape = torch.arange(ratio * dim, dtype=torch.float32).reshape(ratio, dim).remainder(11) / 16 - 0.25
    norm_weight, norm_bias, ape_device, eps = gamma.to(dev), beta.to(dev), ape.to(dev), 1e-6
    stride = 2 if query_width == 16 else 1
    metadata = SimpleNamespace(
        query_start_loc=torch.zeros((batch + 1, stride), dtype=torch.int32, device=dev)[:, 0],
        start_pos=torch.zeros((batch, stride), dtype=torch.int32, device=dev)[:, 0],
        slot_mapping=torch.full((projected.shape[0], stride), -1, device=dev)[:, 0],
    )
    buffers = {
        name: torch.empty(batch, capacity, dtype=torch.int64, device=dev) for name in ("writes", "state", "retained")
    }
    buffers["history"] = torch.empty(batch, ratio, dtype=torch.int64, device=dev)
    common = SimpleNamespace(
        num_reqs=batch,
        query_start_loc=metadata.query_start_loc,
        seq_lens=torch.zeros_like(metadata.start_pos),
        positions=torch.zeros_like(metadata.slot_mapping),
        slot_mapping=torch.full_like(metadata.slot_mapping, -1),
        block_table_tensor=torch.arange(batch, dtype=torch.int32, device=dev).view(-1, 1),
        num_actual_tokens=0,
    )
    seed = ((torch.arange(batch * capacity * 2 * dim, dtype=torch.float32) % 13 - 6) / 8).view(batch, capacity, 2 * dim)
    page_multiplier = 1 if batch == 1 else 2
    page_rows = page_multiplier * capacity
    tail_storage = torch.empty(batch, page_rows, 2 * dim, device=dev)
    tail = tail_storage[:, :capacity]
    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    cache_storage = torch.empty(batch, page_multiplier * CACHE_ROWS, 1, dim, dtype=dtype, device=dev)
    cache = cache_storage[:, :CACHE_ROWS]
    scale_storage = torch.empty(batch, page_multiplier * CACHE_ROWS, 1, 1, device=dev) if fp8 else None
    scales = scale_storage[:, :CACHE_ROWS] if fp8 else None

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
        if fp8:
            scale_storage.fill_(1)

    def snapshot():
        tail_cpu, cache_bytes = tail_storage.cpu(), cache_storage.view(torch.uint8).cpu()
        scale_cpu = scale_storage.cpu() if fp8 else torch.empty(0)
        return tail_cpu[:, :capacity], cache_bytes[:, :CACHE_ROWS], scale_cpu[:, :CACHE_ROWS] if fp8 else scale_cpu

    invalid_phase, invalid_period = 1, 3
    # Reuse the metadata buffers across uniform, ragged and empty batches.
    for iteration in range(3):
        lengths = (query_width,) * batch
        starts = tuple(CONTEXT + (req + ratio - 1) % ratio for req in range(batch))
        if iteration == 1:
            lengths = tuple((query_width, 1, 0, query_width - 1)[req % ratio] for req in range(batch))
            starts = tuple(CONTEXT + (10, 15, 22, 25)[req % ratio] for req in range(batch))
        elif iteration == 2:
            lengths = (0,) * batch
        ends, positions, slots, compressed = [0], [], [], []
        expected_tail, expected_pools = seed.clone(), torch.zeros(batch, CACHE_ROWS, 1, dim)
        tail_written = torch.zeros((batch, capacity), dtype=torch.bool)
        pool_written = torch.zeros((batch, CACHE_ROWS), dtype=torch.bool)
        for req, (length, start) in enumerate(zip(lengths, starts)):
            key, gate = projected_cpu[ends[-1] : ends[-1] + length].float().split(dim, dim=-1)
            current = torch.cat((F.layer_norm(key, (dim,), gamma, beta, eps), gate), dim=-1)
            for row, position in enumerate(range(start, start + length)):
                valid = iteration == 0 or (row + req) % invalid_period != invalid_phase
                positions.append(position)
                slots.append(position if valid else -1)
                complete = (position + 1) % ratio == 0
                pool_row = position // ratio % CACHE_ROWS
                compressed.append((req * CACHE_ROWS + pool_row if valid else batch * CACHE_ROWS) if complete else -1)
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
            inputs.write_indices[0, invalid_phase] = batch * page_rows
            if page_rows > capacity:
                inputs.write_indices[0, invalid_phase + invalid_period] = capacity
        tail_metadata = SimpleNamespace(cann_inputs=inputs)
        reset()
        run()
        eager = snapshot()
        torch.testing.assert_close(eager[0][:, :, dim:], expected_tail[:, :, dim:], atol=0, rtol=0)
        assert_precision(eager[0][tail_written][:, :dim], expected_tail[tail_written][:, :dim], **FP32_TOL)
        cache_values = eager[1].view(dtype).float()
        if fp8:
            maximum = expected_pools.abs().amax(dim=-1, keepdim=True)
            expected_scales = torch.where(maximum > 0, maximum / torch.finfo(dtype).max, 1.0)
            assert_precision(eager[2][pool_written], expected_scales[pool_written], **FP32_TOL)
            golden = (expected_pools / expected_scales).to(dtype).float() * expected_scales
            cache_values = (cache_values * eager[2]).float()
            assert_precision(
                cache_values[pool_written], golden[pool_written], atol=BF16_TOL["atol"], rtol=0.0625, max_abs=1.0
            )
        else:
            assert_precision(cache_values[pool_written], expected_pools[pool_written], **BF16_TOL)
