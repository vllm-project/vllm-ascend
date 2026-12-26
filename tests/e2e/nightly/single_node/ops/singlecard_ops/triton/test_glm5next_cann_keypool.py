# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.glm5_next_cann_keypool import build_tail_slot_mapping, write_keypool_caches

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)

HEAD_DIM = 128
BLOCK_SIZE = 32
CACHE_BLOCKS = 3
GUARD_BYTES = 256
GUARD_VALUE = 0x55
TAIL_PAGE_ROWS = 80
TAIL_CAPACITY = 7
# Change every tested ring remainder while retaining a long-position replay.
REPLAY_POSITION_DELTA = 8193


@pytest.mark.parametrize("capacity", [4, 8, 32])
@pytest.mark.parametrize("use_graph", [False, True])
def test_tail_slot_mapping_long_positions_padding_and_graph(capacity, use_graph):
    positions = torch.tensor([5999, 6000, 6001, 129, 130, 7, 8, 0, 1], device="npu")
    common = SimpleNamespace(
        positions=positions,
        query_start_loc=torch.tensor([0, 3, 5, 7], dtype=torch.int32, device="npu"),
        block_table_tensor=torch.tensor([[5, 99], [2, 99], [0, 99]], dtype=torch.int32, device="npu"),
        slot_mapping=torch.full_like(positions, -1),
        num_actual_tokens=7,
        num_input_tokens=9,
        num_reqs=3,
    )
    output = torch.full((16,), 42, dtype=torch.int64, device="npu")
    run = lambda: build_tail_slot_mapping(common, capacity, output)
    graph = None
    if use_graph:
        run()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            run()
    for offset in (0, REPLAY_POSITION_DELTA):
        positions[:7].add_(offset)
        output.fill_(42)
        run() if graph is None else graph.replay()
        host_positions = positions.cpu().tolist()
        expected = [5 * capacity + pos % capacity for pos in host_positions[:3]]
        expected += [2 * capacity + pos % capacity for pos in host_positions[3:5]]
        expected += [-1] * 4
        assert output[:9].cpu().tolist() == expected
        assert torch.all(output[9:] == 42)
        assert torch.all(common.slot_mapping == -1)


@pytest.mark.parametrize(
    "query,block_ids,actual,tokens,negative_position",
    [
        pytest.param([0], [], 0, 0, False, id="empty"),
        pytest.param([0], [], 0, 769, False, id="padding_only"),
        pytest.param([0, 0, 0], [5, 2], 0, 257, False, id="zero_length_requests"),
        pytest.param([0, 257, 769], [5, 2], 769, 1026, False, id="cross_tile"),
        pytest.param([0, 3, 5, 7], [5, 0, 0], 3, 9, False, id="graph_padded_requests"),
        pytest.param([0, 3, -1, -1], [5, 0, 0], 3, 9, False, id="negative_boundaries"),
        pytest.param([0, 3, 5], [0, 2], 5, 12, False, id="null_block"),
        pytest.param([0, 3, 5], [5, 2], 5, 9, True, id="negative_and_zero_positions"),
    ],
)
@pytest.mark.parametrize("capacity", [4, 8])
@pytest.mark.parametrize("use_graph", [False, True])
def test_tail_slot_mapping_boundaries_and_buffer_reuse(
    query, block_ids, actual, tokens, negative_position, capacity, use_graph
):
    # Extra positions and guard storage check the caller's logical token bound.
    host_positions = torch.arange(tokens + 11, dtype=torch.int64) + 2**31 + 5999
    host_positions[actual:] = -19
    if negative_position:
        host_positions[:2] = torch.tensor([-1, 0])
    host_blocks = torch.full((len(block_ids), 3), 99, dtype=torch.int32)
    host_blocks[:, 0] = torch.tensor(block_ids, dtype=torch.int32)
    common = SimpleNamespace(
        positions=host_positions.npu(),
        query_start_loc=torch.tensor(query, dtype=torch.int32, device="npu"),
        block_table_tensor=host_blocks.npu(),
        slot_mapping=torch.full((tokens + 11,), 12345, dtype=torch.int32, device="npu"),
        num_actual_tokens=actual,
        num_input_tokens=tokens,
        num_reqs=len(block_ids),
    )
    storage = torch.full((tokens + 19,), 42, dtype=torch.int64, device="npu")
    output = storage[3:]
    run = lambda: build_tail_slot_mapping(common, capacity, output)
    graph = None
    if use_graph and tokens:
        run()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            run()
    # Update positions and block IDs independently so either stale input fails.
    for position_step, block_step in ((0, 0), (1, 0), (1, 1)):
        positions = host_positions.clone()
        positions[:actual] = torch.where(
            positions[:actual] >= 0, positions[:actual] + position_step * REPLAY_POSITION_DELTA, -1
        )
        blocks = host_blocks.clone()
        blocks[:, 0] += (blocks[:, 0] != 0).int() * block_step
        common.positions.copy_(positions)
        common.block_table_tensor.copy_(blocks)
        storage.fill_(42)
        if graph is None:
            result = run()
            assert result.numel() == tokens
            assert result.untyped_storage().data_ptr() == output.untyped_storage().data_ptr()
        else:
            graph.replay()
        expected = [-1] * tokens
        bounds = [min(actual if boundary < 0 else boundary, actual) for boundary in query]
        for request_id, block_id in enumerate(blocks[:, 0].tolist()):
            for row in range(bounds[request_id], bounds[request_id + 1]):
                position = int(positions[row])
                if block_id != 0 and position >= 0:
                    expected[row] = block_id * capacity + position % capacity
        assert output[:tokens].cpu().tolist() == expected
        assert torch.all(storage[:3] == 42)
        assert torch.all(storage[3 + tokens :] == 42)
        torch.testing.assert_close(common.positions.cpu(), positions, rtol=0, atol=0)
        torch.testing.assert_close(common.block_table_tensor.cpu(), blocks, rtol=0, atol=0)
        assert common.query_start_loc.cpu().tolist() == query
        assert torch.all(common.slot_mapping == 12345)


def _cache_views(storage, dtype, page_bytes):
    item_bytes = torch.empty((), dtype=dtype).element_size()
    cache = storage.view(dtype).as_strided(
        (CACHE_BLOCKS, BLOCK_SIZE, 1, HEAD_DIM),
        (page_bytes // item_bytes, HEAD_DIM, HEAD_DIM, 1),
        GUARD_BYTES // item_bytes,
    )
    scales = None
    if dtype == torch.float8_e4m3fn:
        scales = storage.view(torch.float32).as_strided(
            (CACHE_BLOCKS, BLOCK_SIZE),
            (page_bytes // 4, 1),
            (GUARD_BYTES + BLOCK_SIZE * HEAD_DIM) // 4,
        )
    return cache, scales


def _assert_cache_writes(storage, dtype, page_bytes, pooled, slots):
    expected = torch.full_like(storage, GUARD_VALUE, device="cpu")
    cache, scales = _cache_views(expected, dtype, page_bytes)
    scale_bytes_written = torch.zeros(expected.shape, dtype=torch.bool)
    values = pooled.float()
    if scales is not None:
        maximum = values.abs().amax(dim=-1)
        descales = torch.where(maximum > 0, maximum / torch.finfo(dtype).max, 1.0)
        values = values / descales[:, None]
    for row, slot in enumerate(slots.tolist()):
        if not 0 <= slot < CACHE_BLOCKS * BLOCK_SIZE:
            continue
        block, offset = divmod(slot, BLOCK_SIZE)
        cache[block, offset, 0] = values[row].to(dtype)
        if scales is not None:
            scales[block, offset] = descales[row]
            begin = GUARD_BYTES + block * page_bytes + BLOCK_SIZE * HEAD_DIM + offset * 4
            scale_bytes_written[begin : begin + 4] = True
    actual = storage.cpu()
    # Compare FP8 encodings and all untouched bytes, including the shared page padding.
    torch.testing.assert_close(actual[~scale_bytes_written], expected[~scale_bytes_written], rtol=0, atol=0)
    if scales is not None:
        _, actual_scales = _cache_views(actual, dtype, page_bytes)
        torch.testing.assert_close(actual_scales, scales, rtol=1e-6, atol=0)


@pytest.mark.parametrize(
    "cache_dtype",
    [
        torch.bfloat16,
        pytest.param(
            torch.float8_e4m3fn,
            marks=pytest.mark.skipif(
                get_ascend_device_type() != AscendDeviceType.A5,
                reason="FP8 LI cache requires Ascend 950",
            ),
        ),
    ],
)
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("speculative", [False, True])
@pytest.mark.parametrize("use_graph", [False, True])
@torch.inference_mode()
def test_cache_write_values_scales_invalid_slots_and_graph(cache_dtype, padded, speculative, use_graph):
    item_bytes = torch.empty((), dtype=cache_dtype).element_size()
    page_bytes = BLOCK_SIZE * HEAD_DIM * item_bytes
    if cache_dtype == torch.float8_e4m3fn:
        page_bytes += BLOCK_SIZE * 4
    if padded:
        page_bytes += GUARD_BYTES
    storage = torch.full(
        (GUARD_BYTES + CACHE_BLOCKS * page_bytes + GUARD_BYTES,), GUARD_VALUE, dtype=torch.uint8, device="npu"
    )
    cache, scales = _cache_views(storage, cache_dtype, page_bytes)
    tail_storage = torch.full((2 * TAIL_PAGE_ROWS * 2 * HEAD_DIM + 2 * HEAD_DIM,), 17.0, device="npu")
    tail = tail_storage.as_strided(
        (2, TAIL_CAPACITY, 2 * HEAD_DIM), (TAIL_PAGE_ROWS * 2 * HEAD_DIM, 2 * HEAD_DIM, 1), HEAD_DIM
    )
    writes_storage = torch.full((2, 6), -1, dtype=torch.int64, device="npu")
    writes = writes_storage[:, :3]
    state_rows_cpu = torch.tensor([[1, 0, 2], [3, 4, 5]])
    state_storage = torch.zeros_like(writes_storage)
    state_rows = state_storage[:, :3]
    state_rows.copy_(state_rows_cpu)
    key = torch.empty((6, HEAD_DIM), device="npu")
    gate = torch.empty_like(key)
    state = torch.empty((6, 2 * HEAD_DIM), device="npu")
    pooled_storage = torch.full((7, HEAD_DIM + 16), 8192, dtype=torch.bfloat16, device="npu")
    pooled = pooled_storage[:, :HEAD_DIM]
    slots = torch.empty(7, dtype=torch.int64, device="npu")
    metadata = SimpleNamespace(pooled_slot_mapping=slots)
    tail_metadata = SimpleNamespace(
        cann_inputs=SimpleNamespace(write_indices=writes, state_indices=state_rows, page_rows=TAIL_PAGE_ROWS)
    )

    def run():
        write_keypool_caches(
            tail,
            cache,
            key if speculative else None,
            gate if speculative else None,
            pooled,
            metadata,
            tail_metadata,
            None if speculative else state,
            scale_cache=scales,
        )

    graph = None
    for step in (0, 1):
        key_cpu = torch.arange(6 * HEAD_DIM, dtype=torch.float32).view(6, HEAD_DIM) / 16 + step
        gate_cpu = -key_cpu - 1000
        state_cpu = torch.cat((key_cpu, gate_cpu), dim=-1)
        # Keep nonrepresentable inputs away from FP8 rounding ties.
        pool_cpu = torch.tensor([-223.0, -27.25, -6.9, -2.45, -0.24, 0.0, 0.13, 1.03, 5.1, 11.1, 20.4, 223.0])
        pool_cpu = pool_cpu.roll(step)[torch.arange(HEAD_DIM).remainder(pool_cpu.numel())]
        pool_cpu[0] = torch.finfo(torch.float8_e4m3fn).max
        pool_cpu = (pool_cpu[None] * (2.0 ** torch.arange(-3, 4))[:, None] * (2**step)).bfloat16()
        pool_cpu[2].zero_()
        slots_cpu = torch.tensor(
            [
                step,
                BLOCK_SIZE - 1 - step,
                BLOCK_SIZE + step,
                2 * BLOCK_SIZE + 3 - step,
                -1,
                CACHE_BLOCKS * BLOCK_SIZE,
                CACHE_BLOCKS * BLOCK_SIZE + 3,
            ]
        )
        writes_cpu = torch.tensor(
            [[6 - step, TAIL_PAGE_ROWS + 6 - step, 2 * TAIL_PAGE_ROWS], [TAIL_CAPACITY, -1, step]]
        )
        key.copy_(key_cpu)
        gate.copy_(gate_cpu)
        state.copy_(state_cpu)
        pooled.copy_(pool_cpu)
        slots.copy_(slots_cpu)
        writes.copy_(writes_cpu)
        if use_graph and graph is None:
            for _ in range(3):
                run()
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                run()
        storage.fill_(GUARD_VALUE)
        tail_storage.fill_(17)
        if graph is None:
            run()
        else:
            graph.replay()
        _assert_cache_writes(storage, cache_dtype, page_bytes, pool_cpu, slots_cpu)
        expected_tail = torch.full_like(tail_storage, 17, device="cpu")
        for row, dest in enumerate(writes_cpu.flatten().tolist()):
            if dest < 0 or dest // TAIL_PAGE_ROWS >= 2 or dest % TAIL_PAGE_ROWS >= TAIL_CAPACITY:
                continue
            source = row if speculative else state_rows_cpu.flatten()[row].item()
            begin = HEAD_DIM + dest * 2 * HEAD_DIM
            expected_tail[begin : begin + 2 * HEAD_DIM] = state_cpu[source]
        torch.testing.assert_close(tail_storage.cpu(), expected_tail, rtol=0, atol=0)
