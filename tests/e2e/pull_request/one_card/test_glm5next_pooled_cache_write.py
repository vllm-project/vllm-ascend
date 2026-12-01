# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from torch import nn

from vllm_ascend.attention.indexer_kpool import Glm5NextKPoolIndexerBackend
from vllm_ascend.ops.triton import glm5_next_cann_keypool as adapters


@torch.inference_mode()
def test_cann_facing_metadata_and_tail_indices():
    device = "npu"
    common = SimpleNamespace(
        num_reqs=3,
        num_actual_tokens=6,
        query_start_loc=torch.tensor([0, 3, 6, -1], dtype=torch.int32, device=device),
        seq_lens=torch.tensor([65539, 65542, 0], dtype=torch.int32, device=device),
        positions=torch.tensor([65536, 65537, 65538, 65539, 65540, 65541], device=device),
        slot_mapping=torch.tensor([-1, 0, 1, 135, 136, 137], device=device),
        block_table_tensor=torch.tensor([[1, 9], [0, 9], [-1, 9]], dtype=torch.int32, device=device)[:, :1],
    )
    fields = {
        "positions": (8, torch.int64),
        "slot_mapping": (8, torch.int64),
        "seq_lens": (3, torch.int64),
        "raw_seq_lens": (3, torch.int32),
        "query_start_loc": (4, torch.int32),
        "cum_query_lens": (3, torch.int64),
        "start_pos": (3, torch.int32),
        "pool_tail": (3, torch.int64),
        "start_offsets": (3, torch.int32),
        "pooled_slot_mapping": (9, torch.int64),
    }
    buffers = SimpleNamespace(
        **{name: torch.full((size,), 77, dtype=dtype, device=device) for name, (size, dtype) in fields.items()}
    )
    outputs = adapters.build_keypool_metadata(common, buffers, 8, 6, 128, 4)
    expected = (
        [65536, 65537, 65538, 65539, 65540, 65541, 0, 0],
        [-1, -1, -1, 33, -1, -1, -1, -1],
        [16384, 16385, 0],
        [65539, 65542, 0],
        [0, 3, 6, 6],
        [3, 6, 6],
        [65536, 65539, 0],
        [3, 2, 0],
    )
    for output, values in zip(outputs, expected):
        torch.testing.assert_close(output.cpu(), torch.tensor(values, dtype=output.dtype), rtol=0, atol=0)
    assert buffers.start_offsets.cpu().tolist() == [0, 3, 0]
    assert buffers.pooled_slot_mapping.cpu().tolist() == [-1, 33, -1, -1, -1, -1, 77, 77, 77]

    tail_buffers = {
        name: torch.full((3, 9), 77, dtype=torch.int64, device=device) for name in ("writes", "state", "retained")
    }
    tail_buffers["history"] = torch.empty(3, 4, dtype=torch.int64, device=device)
    ordinary = adapters.build_tail_inputs(common, 4, 4, 80, 0, tail_buffers)
    assert ordinary.history_indices.cpu().tolist() == [[80, 81, 82, 83], [0, 1, 2, 3], [0, 1, 2, 3]]
    assert ordinary.write_indices.cpu().tolist() == [[80, 81, 82, -1], [0, 1, -1, -1], [-1, -1, -1, -1]]
    assert ordinary.state_indices.cpu().tolist() == [[4, 5, 6, 7], [20, 21, 22, 23], [12, 13, 14, 15]]
    assert ordinary.retained_indices is None
    common.slot_mapping.copy_(torch.tensor([7, 8, 9, 0, 1, 14], device=device))
    speculative = adapters.build_tail_inputs(common, 4, 7, 80, 3, tail_buffers)
    assert speculative.history_indices.cpu().tolist() == [[82, 83, 84, 85], [2, 3, 4, 5], [0, 1, 2, 3]]
    assert speculative.retained_indices.cpu().tolist() == [[0, 1, 2], [3, 4, 5], [3, 4, 5]]
    assert speculative.write_indices.cpu().tolist() == [[82, 83, 84], [5, 6, 0], [-1, -1, -1]]
    common.slot_mapping[1] = -1
    speculative = adapters.build_tail_inputs(common, 4, 9, 80, 6, tail_buffers)
    assert speculative.write_indices.cpu().tolist() == [
        [-1, -1, -1, 87, -1, 80],
        [-1, -1, -1, 1, 2, 3],
        [-1, -1, -1, -1, -1, -1],
    ]
    suffix = torch.tensor([[87, -1, 80], [1, 2, 3], [-1, -1, -1]], device=device)
    for width in (1, 3, 9):
        inputs = adapters.build_tail_inputs(common, 4, 9, 80, width, tail_buffers)
        columns = min(width, 3)
        torch.testing.assert_close(inputs.write_indices[:, -columns:], suffix[:, -columns:], rtol=0, atol=0)
        if width > 3:
            assert (inputs.write_indices[:, :-3] == -1).all()


@pytest.mark.parametrize("use_graph", [False, True])
@torch.inference_mode()
def test_cache_writes_with_changing_row_width_and_stride(use_graph):
    dim, device = 128, "npu"
    tail = torch.empty((2, 7, 2 * dim), device=device)
    cache = torch.empty((2, 32, 1, dim), dtype=torch.bfloat16, device=device)
    key = torch.arange(6 * dim, dtype=torch.float32, device=device).view(6, dim)
    gate = key + 1000
    pooled = torch.ones((1, dim), dtype=torch.bfloat16, device=device)
    metadata = SimpleNamespace(pooled_slot_mapping=torch.tensor([0], device=device))
    expected = torch.full_like(tail, 17)
    expected[0, :2] = torch.cat((key[:2], gate[:2]), dim=1)
    expected[1, :2] = torch.cat((key[2:4], gate[2:4]), dim=1)
    for width in (1, 3, 6, 1):
        storage = torch.empty((6 // width, width + 3), dtype=torch.int64, device=device)
        writes = storage[:, :width]
        writes.copy_(torch.tensor([0, 1, 7, 8, -1, 14], device=device).view(-1, width))
        inputs = SimpleNamespace(write_indices=writes, state_indices=None, page_rows=7)
        tail.fill_(17)
        cache.fill_(17)

        def run(inputs=inputs):
            adapters.write_keypool_caches(
                tail, cache, key, gate, pooled, metadata, SimpleNamespace(cann_inputs=inputs), None
            )

        run()
        if use_graph:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                run()
            graph.replay()
        torch.testing.assert_close(tail, expected, rtol=0, atol=0)
        torch.testing.assert_close(cache[0, 0, 0], pooled[0], rtol=0, atol=0)
        assert (cache[0, 1:] == 17).all() and (cache[1] == 17).all()


@pytest.mark.parametrize("use_graph", [False, True])
@pytest.mark.parametrize("norm", [False, True])
@torch.inference_mode()
def test_fused_tail_write_follows_key_gate_row_strides(use_graph, norm):
    dim, device = 128, "npu"
    # Pad every row past 2 * dim: if the row stride were dropped, the second
    # written row would read the tail of the previous row instead.
    row_stride = 2 * dim + 17
    storage = torch.arange(2 * row_stride, dtype=torch.float32, device=device).view(2, row_stride)
    fused = storage[:, : 2 * dim]
    if norm:
        # A layer-normed key is contiguous, while the gate stays a view strided
        # by 2 * dim, so the two row strides handed to the kernel differ.
        key, gate = fused[:, :dim].contiguous(), fused[:, dim:]
        assert key.stride(0) == dim and gate.stride(0) == row_stride
    else:
        key, gate = fused[:, :dim], fused[:, dim:]
        assert key.stride(0) == gate.stride(0) == row_stride

    tail = torch.full((2, 4, 2 * dim), 17.0, device=device)
    cache = torch.full((2, 8, dim), 17, dtype=torch.bfloat16, device=device)
    metadata = SimpleNamespace(pooled_slot_mapping=torch.zeros(0, dtype=torch.int64, device=device))
    tail_metadata = SimpleNamespace(
        cann_inputs=SimpleNamespace(
            # Destinations one page apart: only the second row multiplies the
            # row strides, so a single-row launch could not test them.
            write_indices=torch.tensor([[0], [4]], dtype=torch.int64, device=device),
            state_indices=torch.zeros(2, 1, dtype=torch.int64, device=device),
            page_rows=4,
        )
    )

    def run():
        adapters.write_keypool_caches(
            tail,
            cache,
            key,
            gate,
            torch.zeros(0, dim, device=device),
            metadata,
            tail_metadata,
            torch.zeros(0, 2 * dim, device=device),
        )

    run()
    if use_graph:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            run()
        graph.replay()

    expected = torch.full_like(tail, 17)
    expected[0, 0] = fused[0]
    expected[1, 0] = fused[1]
    torch.testing.assert_close(tail, expected, rtol=0, atol=0)
    assert (cache == 17).all()


@pytest.mark.parametrize("norm", [False, True])
def test_fused_projection_refit_replays_with_new_weights(norm):
    dim, hidden, rows, device = 128, 64, 2, "npu"
    torch.manual_seed(0)
    module = Glm5NextKPoolIndexerBackend.__new__(Glm5NextKPoolIndexerBackend)
    nn.Module.__init__(module)
    module.head_dim = dim
    module.wk_weights_proj = nn.Linear(hidden, 2 * dim, bias=False, dtype=torch.bfloat16, device=device)
    module.index_kpool_compress_gate = nn.Parameter(torch.randn(dim, hidden, dtype=torch.bfloat16, device=device))
    module._head_weight_f32 = None
    module._kg_weight = None
    # Plain decode keeps the tail ring at the compress ratio and builds no
    # stacked weight, so the rollback path needs the larger ring here.
    module.tail_cache = SimpleNamespace(ring_capacity=5, compress_ratio=4)
    module.process_weights_after_loading()
    assert module._kg_weight is not None

    tail_hidden = torch.randn(rows, hidden, dtype=torch.bfloat16, device=device)
    norm_weight = torch.randn(dim, dtype=torch.float32, device=device) if norm else None
    norm_bias = torch.randn(dim, dtype=torch.float32, device=device) if norm else None
    eps = 1e-6

    with torch.no_grad():
        # Warm up before capture so no kernel compilation lands in the graph.
        module._project_tail_key_gate(tail_hidden, norm_weight, norm_bias, eps)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            captured_key, captured_gate = module._project_tail_key_gate(tail_hidden, norm_weight, norm_bias, eps)
        address = module._kg_weight.data_ptr()

        # Refit the two source weights with distinct values so a refresh that
        # only reaches one half of the stacked weight cannot pass.
        module.wk_weights_proj.weight[:dim].fill_(1.0)
        module.index_kpool_compress_gate.fill_(2.0)
        module.process_weights_after_loading()
        assert module._kg_weight.data_ptr() == address
        graph.replay()

    expected = torch.cat(
        (
            torch.nn.functional.linear(tail_hidden, module.wk_weights_proj.weight[:dim]),
            torch.nn.functional.linear(tail_hidden, module.index_kpool_compress_gate),
        ),
        dim=-1,
    ).float()
    if norm:
        expected_key = torch.nn.functional.layer_norm(expected[:, :dim], (dim,), norm_weight, norm_bias, eps)
    else:
        expected_key = expected
    # The fused [rows, 2 * dim] GEMM and the two [rows, dim] GEMMs may tile N
    # differently, so compare numerics rather than bit patterns; a refresh that
    # misses one half would still differ by O(1).
    torch.testing.assert_close(captured_key, expected_key, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(captured_gate, expected[:, dim:], rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("use_graph", [False, True])
@pytest.mark.parametrize("speculative", [False, True])
@torch.inference_mode()
def test_padded_cache_writes_and_business_shape_index_packing(use_graph, speculative):
    dim, topk, device = 128, 2048, "npu"
    tail_storage = torch.full((2 * 80 * 2 * dim + 2 * dim,), 17.0, device=device)
    tail = tail_storage.as_strided((2, 7, 2 * dim), (80 * 2 * dim, 2 * dim, 1), dim)
    cache_storage = torch.full((3 * 48 * dim + 2 * dim,), 17, dtype=torch.bfloat16, device=device)
    cache = cache_storage.as_strided((3, 32, 1, dim), (48 * dim, dim, dim, 1), dim)
    key = torch.arange(5 * dim, dtype=torch.float32, device=device).view(5, dim)
    gate = key + 1000
    state = torch.cat((key, gate), dim=1)
    pooled = (
        torch.arange(4 * (dim + 64), dtype=torch.float32, device=device).view(4, dim + 64).to(torch.bfloat16)[:, :dim]
    )
    writes = torch.tensor([[6, 86, 160, 7, -1]], device=device)
    metadata = SimpleNamespace(
        pooled_slot_mapping=torch.tensor([0, 33, 96, -1], device=device),
        positions=torch.tensor([65536, 65539, 65540], device=device),
        cum_query_lens=torch.tensor([1, 3], device=device),
    )
    tail_metadata = SimpleNamespace(
        cann_inputs=SimpleNamespace(
            write_indices=writes, state_indices=torch.arange(5, device=device).view(1, 5), page_rows=80
        )
    )
    indices = torch.arange(2051, dtype=torch.int32, device=device).expand(5, -1).contiguous()
    output = torch.full((7, 2080), 17, dtype=torch.int32, device=device)

    def run():
        adapters.write_keypool_caches(
            tail,
            cache,
            key if speculative else None,
            gate if speculative else None,
            pooled,
            metadata,
            tail_metadata,
            state,
        )
        return adapters.pack_keypool_indices(indices, metadata, topk, 4, output)

    for _ in range(3):
        run()
    graph = torch.npu.NPUGraph() if use_graph else None
    if graph is not None:
        with torch.npu.graph(graph):
            result = run()
    for advance in (0, 1):
        writes.copy_(torch.tensor([[6 - advance, 86 - advance, 160, 7, -1]], device=device))
        metadata.positions.copy_(torch.tensor([65536 + advance, 65539, 65540 + advance], device=device))
        tail_storage.fill_(17)
        cache_storage.fill_(17)
        output.fill_(17)
        if graph is not None:
            graph.replay()
        else:
            result = run()
        expected_tail = torch.full_like(tail_storage, 17)
        expected_tail[dim + (6 - advance) * 2 * dim : dim + (7 - advance) * 2 * dim] = torch.cat((key[0], gate[0]))
        expected_tail[dim + (86 - advance) * 2 * dim : dim + (87 - advance) * 2 * dim] = torch.cat((key[1], gate[1]))
        expected_cache = torch.full_like(cache_storage, 17)
        expected_cache[dim : 2 * dim] = pooled[0]
        expected_cache[50 * dim : 51 * dim] = pooled[1]
        expected_output = torch.full_like(output, 17)
        expected_output[:5].fill_(-1)
        expected_output[:3, :topk] = torch.arange(topk, dtype=torch.int32, device=device)
        expected_output[:3, topk] = torch.tensor([65536, -1, 65540], dtype=torch.int32, device=device)
        if advance:
            expected_output[:3, topk + 1] = torch.tensor([65537, -1, 65541], dtype=torch.int32, device=device)
        torch.testing.assert_close(tail_storage, expected_tail, rtol=0, atol=0)
        torch.testing.assert_close(cache_storage, expected_cache, rtol=0, atol=0)
        torch.testing.assert_close(output, expected_output, rtol=0, atol=0)
        assert result.shape == (5, 1, 2051)
        assert result.data_ptr() == output.data_ptr()
        key.add_(1)
        gate.add_(2)
        state.copy_(torch.cat((key, gate), dim=1))
        pooled.add_(3)


@torch.inference_mode()
def test_business_shape_index_packing_in_place():
    indices = torch.arange(2051, dtype=torch.int32, device="npu").expand(5, -1).contiguous()
    metadata = SimpleNamespace(
        positions=torch.tensor([65536, 65539, 65540], device="npu"),
        cum_query_lens=torch.tensor([1, 3], device="npu"),
    )
    result = adapters.pack_keypool_indices(indices, metadata, 2048, 4)
    expected = torch.full_like(indices, -1)
    expected[:3, :2048] = torch.arange(2048, dtype=torch.int32, device="npu")
    expected[:3, 2048] = torch.tensor([65536, -1, 65540], dtype=torch.int32, device="npu")
    torch.testing.assert_close(indices, expected, rtol=0, atol=0)
    assert result.data_ptr() == indices.data_ptr()


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("batch,query_width", [(4, 1), (4, 8), (80, 16)])
@torch.inference_mode()
def test_fused_projection_cache_write_replays_changed_ring_metadata(fp8, batch, query_width):
    ratio, dim = 4, 128
    speculative = query_width > 1
    capacity = ratio + query_width - 1
    cache_rows = 16
    device = "npu"
    projected_cpu = (torch.arange(batch * query_width * 2 * dim, dtype=torch.float32) % 37 - 18).view(-1, 2 * dim)
    projected_cpu = (projected_cpu / 8).to(torch.bfloat16)
    projected_cpu[0, :dim].fill_(3)  # Constant K exercises the zero-variance case.
    projected = projected_cpu.to(device)
    norm_weight = torch.ones(dim, device=device)
    norm_bias = torch.zeros(dim, device=device)
    ape = torch.zeros(ratio, dim, device=device)
    eps = 1e-6
    metadata = SimpleNamespace(
        query_start_loc=torch.zeros(batch + 1, dtype=torch.int32, device=device),
        start_pos=torch.zeros(batch, dtype=torch.int32, device=device),
        slot_mapping=torch.full((projected.shape[0],), -1, device=device),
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
    page_rows = 2 * capacity
    tail = torch.empty(batch, page_rows, 2 * dim, device=device)[:, :capacity]
    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    cache = torch.empty(batch, 2 * cache_rows, 1, dim, dtype=dtype, device=device)[:, :cache_rows]
    scales = torch.empty(batch, 2 * cache_rows, 1, 1, device=device)[:, :cache_rows] if fp8 else None

    def run():
        adapters.fused_keypool_and_write_caches(
            projected, tail, cache, scales, metadata, tail_metadata, norm_weight, norm_bias, ape, eps, query_width
        )

    def reset():
        tail.copy_(seed)
        cache.view(torch.uint8).zero_()
        if scales is not None:
            scales.fill_(1)

    def snapshot():
        return (
            tail.cpu(),
            cache.view(torch.uint8).cpu(),
            scales.cpu() if scales is not None else torch.empty(0),
        )

    captured = None
    cases = [
        ((query_width,) * batch, (0, 1, 2, 3) * (batch // 4)),
        ((query_width, 1, 0, query_width - 1) * (batch // 4), (10, 15, 22, 25) * (batch // 4)),
    ]
    for iteration, (lengths, starts) in enumerate(cases):
        ends, positions, slots, compressed = [0], [], [], []
        expected_tail = seed.clone()
        expected_pools = torch.zeros(batch, cache_rows, 1, dim)
        for req, (length, start) in enumerate(zip(lengths, starts)):
            key, gate = projected_cpu[ends[-1] : ends[-1] + length].float().split(dim, dim=-1)
            normalized = torch.nn.functional.layer_norm(key, (dim,), eps=eps)
            current = torch.cat((normalized, gate), dim=-1)
            for row, position in enumerate(range(start, start + length)):
                valid = iteration == 0 or (row + req) % 3 != 1
                positions.append(position)
                slots.append(position if valid else -1)
                complete = (position + 1) % ratio == 0
                compressed.append(req * cache_rows + position // ratio if complete and valid else -1)
                if complete and valid:
                    rows = torch.stack(
                        [
                            seed[req, p % capacity] if p < start else current[p - start]
                            for p in range(position + 1 - ratio, position + 1)
                        ]
                    )
                    probability = torch.softmax(rows[:, dim:], dim=0).to(torch.bfloat16).float()
                    expected_pools[req, position // ratio, 0] = (probability * rows[:, :dim]).sum(dim=0).bfloat16()
                trailing = position >= (start + length) // ratio * ratio
                if (speculative and valid) or (not speculative and trailing):
                    expected_tail[req, position % capacity] = current[row]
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
        tail_metadata = SimpleNamespace(cann_inputs=inputs)
        reset()
        run()
        eager = snapshot()
        torch.testing.assert_close(eager[0], expected_tail, atol=1e-5, rtol=1e-5)
        actual_pools = eager[1].view(cache.dtype).float()
        if fp8:
            actual_pools *= eager[2]
        torch.testing.assert_close(actual_pools, expected_pools, atol=0.01, rtol=0.065 if fp8 else 0.01)

        if captured is None:
            captured = torch.npu.NPUGraph()
            with torch.npu.graph(captured):
                run()
        reset()
        captured.replay()
        replay = snapshot()
        for expected, actual in zip(eager, replay):
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
