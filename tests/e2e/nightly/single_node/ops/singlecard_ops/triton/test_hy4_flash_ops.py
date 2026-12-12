# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E402


from contextlib import ExitStack
from types import SimpleNamespace

import pytest

pytest.importorskip(
    "vllm.models.hy_v4_flash.common.model",
    reason="HY4 Flash requires the paired vLLM main revision",
)

import torch
import torch_npu

from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.c8 import pack_c8_components
from vllm_ascend.ops.triton.hy_v4_flash import attention_ops, engram_kernels, indexpool_ops
from vllm_ascend.ops.triton.hy_v4_flash import cache as cache_ops
from vllm_ascend.ops.triton.hy_v4_flash.cache import gather_c8_rows
from vllm_ascend.ops.triton.hy_v4_flash.engram_kernels import gather_flash_engram_rows, try_gather_decode_engram_rows
from vllm_ascend.ops.triton.hy_v4_flash.prepare import fused_engram_hashes, gather_engram_lookback


@pytest.mark.parametrize("tokens", [1, 48])
@pytest.mark.parametrize("fp8", [False, True])
def test_hy4_mapped_engram_writes_decode_graph_buffer(tokens, fp8):
    if not is_950():
        pytest.skip("HY4 mapped Decode lookup requires Ascend 950")

    # Import the mapping implementation after the operator registry initializes.
    from vllm_ascend.models.deepseek_v41.engram.npu import CHUNK_ROWS, HostUvaBuffer

    device = torch.device("npu", torch.npu.current_device())
    rows, width = 128, 96
    vocab_start, head_start, head_end = 23, 1, 17
    weight = torch.randn((rows, width), generator=torch.Generator().manual_seed(42)).bfloat16()
    scales = torch.full((rows,), 0.5, dtype=torch.bfloat16) if fp8 else None
    if fp8:
        weight = weight.to(torch.float8_e4m3fn)
    ids = torch.arange(18, dtype=torch.int32).repeat(tokens, 1) + vocab_start
    ids[:, 1] = -1
    ids[:, 2] = vocab_start - 1
    ids[:, 3] = vocab_start + rows
    selected = ids[:, head_start:head_end]
    local = (selected.long() - vocab_start).clamp(0, rows - 1)
    expected = weight.float()[local]
    if fp8:
        assert scales is not None
        expected *= scales[local, None].float()
    expected.masked_fill_(selected.unsqueeze(-1) < 0, 0)

    graph_buffer = torch.empty((tokens + 1, head_end - head_start, width), device=device, dtype=torch.float32)
    graph_buffer.fill_(float("nan"))
    output = graph_buffer[:tokens]
    owner = torch.nn.Module()
    with ExitStack() as stack:
        storage = weight.view(torch.uint8) if fp8 else weight
        mapped = HostUvaBuffer(storage.shape, storage.dtype, device, "test_weight", owner)
        stack.callback(mapped.close)
        mapped.tensor.copy_(storage)
        scale_ptrs = None
        if fp8:
            assert scales is not None
            mapped_scales = HostUvaBuffer(scales.shape, scales.dtype, device, "test_scales", owner)
            stack.callback(mapped_scales.close)
            mapped_scales.tensor.copy_(scales)
            scale_ptrs = mapped_scales.ptrs
        actual = gather_flash_engram_rows(
            ids.to(device),
            mapped.ptrs,
            scale_ptrs,
            head_start,
            head_end,
            vocab_start,
            vocab_start + rows,
            width=width,
            chunk_rows=CHUNK_ROWS,
            contiguous_bf16=not fp8,
            out=output,
        )
        assert actual is output
        assert torch.equal(output.cpu().view(torch.int32), expected.view(torch.int32))
        assert torch.isnan(graph_buffer[-1].cpu()).all()


@pytest.mark.parametrize("tokens", [0, 1, 6, 36, 42, 48, 96, 192, 512])
def test_hy4_four_layer_decode_matches_bf16_lookup(tokens):
    if not is_950():
        pytest.skip("HY4 mapped Decode lookup requires Ascend 950")
    from vllm_ascend.models.hy_v4_flash.engram import ReadOnlyHostUvaBuffer

    device = torch.device("npu", torch.npu.current_device())
    heads, width = 16, 96
    ends = (113, 127, 137, 149)
    # Each layer keeps its full stride even when the replay uses a small prefix.
    capacity = 513
    ids = torch.arange(len(ends) * capacity * heads, dtype=torch.int32).reshape(len(ends), capacity, heads)
    ids = ids.remainder(max(ends) + 1)
    ids[:, :, :3] = torch.tensor([-1, 0, max(ends)])
    hashes = ids.to(device)[:, :tokens]
    storage = tuple(torch.full((capacity, heads, width), float("nan"), device=device) for _ in ends)
    outputs = tuple(t[:tokens] for t in storage)
    owner = torch.nn.Module()
    generator = torch.Generator().manual_seed(42)
    with ExitStack() as stack:
        ptrs, weights = [], []
        for layer, end in enumerate(ends):
            weight = torch.randn((end, width), generator=generator).bfloat16()
            mapped = ReadOnlyHostUvaBuffer(weight.shape, weight.dtype, device, f"weight{layer}", owner)
            stack.callback(mapped.close)
            mapped.tensor.copy_(weight)
            ptrs.append(mapped.ptrs)
            weights.append(weight)
        assert try_gather_decode_engram_rows(hashes, ptrs, ends, outputs)
        for layer, (weight, buffer) in enumerate(zip(weights, storage, strict=True)):
            index = ids[layer, :tokens]
            expected = weight[index.long().clamp(0, len(weight) - 1)].float()
            expected.masked_fill_(index.unsqueeze(-1) < 0, 0)
            assert torch.equal(buffer[:tokens].cpu().view(torch.int32), expected.view(torch.int32))
            assert torch.isnan(buffer[tokens].cpu()).all()


@pytest.mark.parametrize("block_size", [64, 128])
@pytest.mark.parametrize("candidates", [1, 2048])
@torch.inference_mode()
def test_native_gather_preserves_pages_fp8_scales_rope_and_padding(block_size, candidates):
    if not is_950():
        pytest.skip("HY4 C8 gather requires Ascend 950")
    torch.manual_seed(1024)
    count, queries = block_size * 4, 6
    latent = torch.randn(count, 1, 512, device="npu", dtype=torch.bfloat16)
    rope = torch.randn(count, 64, device="npu", dtype=torch.bfloat16)
    payload, scales = torch_npu.npu_dynamic_block_quant(
        latent, dst_type=torch.float8_e4m3fn, row_block_size=1, col_block_size=128
    )
    packed = pack_c8_components(payload, rope, scales)
    cache = torch.zeros(count, 688, device="npu", dtype=torch.uint8)
    cache[:, :656] = packed
    table = torch.tensor([3, 1, 0, 2], device="npu", dtype=torch.int32)
    positions = torch.randint(count, (queries, candidates), device="npu", dtype=torch.int64)
    positions[0] = -1
    positions[:, ::7] = -1
    actual = gather_c8_rows(cache, table, block_size, positions).cpu()
    p = payload.cpu().float().reshape(count, 4, 128)
    dequantized = (p * scales.cpu().reshape(count, 4, 1)).flatten(1)
    rows = torch.cat((dequantized, rope.cpu().float()), dim=-1)
    pos = positions.cpu().clamp_min(0)
    physical = table.cpu()[pos // block_size].long() * block_size + pos % block_size
    expected = rows[physical].masked_fill((positions.cpu() < 0)[..., None], 0)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "batch,queries,candidates",
    [
        (1, 0, 32),
        (1, 1, 0),
        (1, 1, 32),
        (8, 6, 512),
        (16, 6, 2048),
        (32, 6, 2048),
        (1, 1, 2049),
        (1, 1, 4096),
        (1, 1, 4097),
        (1, 1, 8191),
        (1, 1, 8192),
        (2, 1, 8192),
        (1, 1, 8193),
    ],
)
@torch.inference_mode()
def test_compact_c8_keeps_request_tables_order_and_graph_buffers(batch, queries, candidates, monkeypatch):
    if not is_950():
        pytest.skip("HY4 C8 gather requires Ascend 950")
    block_size, blocks = 64, batch * 8
    rows = blocks * block_size
    latent = torch.arange(rows).remainder(32).float()[:, None].expand(-1, 512).contiguous()
    rope = latent[:, :64].bfloat16()
    scales = torch.full((rows, 4), 0.5)
    payload = pack_c8_components(latent.to(torch.float8_e4m3fn).to("npu"), rope.to("npu"), scales.to("npu"))
    cache = torch.zeros(rows, 1000, device="npu", dtype=torch.uint8)
    cache[:, :656] = payload
    table = torch.arange(blocks, dtype=torch.int32).reshape(batch, 8)[:, ::2]
    positions = torch.arange(batch * queries * candidates).reshape(batch * queries, candidates).remainder(256)
    positions[:, ::7] = -1
    if batch > 1:
        positions[0] = -1
    expected = torch.zeros(batch * queries, candidates, 576, dtype=torch.bfloat16)
    invalid = torch.ones(batch * queries, 1, 1, candidates, dtype=torch.bool)
    # Compare against the stored FP8 codes, including their initial rounding.
    decoded = torch.cat((latent.to(torch.float8_e4m3fn).float() * 0.5, rope.float()), -1).bfloat16()
    for row, ids in enumerate(positions):
        ids = ids[ids >= 0]
        physical = table[row // queries, ids // block_size].long() * block_size + ids % block_size
        expected[row, : ids.numel()] = decoded[physical]
        invalid[row, :, :, : ids.numel()] = False
    storage = torch.full((batch * queries + 1, candidates, 576), float("nan"), device="npu", dtype=torch.bfloat16)
    mask = torch.empty_like(invalid, device="npu")
    output = cache_ops.PackedC8KV(storage[:-1], mask)

    def reject_fallback(*args, **kwargs):
        raise AssertionError("Supported C8 layouts must retain the fused gather")

    if candidates <= 8192:
        monkeypatch.setattr(cache_ops, "gather_c8_rows_torch", reject_fallback)
    if batch == 1:
        actual = cache_ops.gather_compact_c8_packed_rows(
            cache, table[0].contiguous().to("npu"), block_size, positions.to("npu"), output=output
        )
    else:
        tables = torch.arange(blocks, dtype=torch.int32, device="npu").reshape(batch, 8)[:, ::2]
        strided = torch.empty(batch * queries, candidates * 2, dtype=positions.dtype, device="npu")[:, ::2]
        strided.copy_(positions)
        actual = cache_ops.gather_compact_c8_batch(cache, tables, block_size, strided, queries, output=output)
    assert actual.values is output.values and actual.mask is mask
    assert torch.equal(actual.values.cpu(), expected)
    assert torch.equal(actual.mask.cpu(), invalid)
    assert torch.isnan(storage[-1].cpu()).all()


@pytest.mark.parametrize("tokens", [1, 6, 512])
@pytest.mark.parametrize("axes", [1, 3])
@torch.inference_mode()
def test_prefill_c8_writer_normalizes_strided_positions_once(tokens, axes):
    if not is_950():
        pytest.skip("HY4 C8 writer requires Ascend 950")
    latent = torch.ones(tokens, 512, dtype=torch.float8_e4m3fn)
    rope = torch.arange(tokens * 64).reshape(tokens, 64).bfloat16()
    scales = torch.full((tokens, 4), 0.5)
    keys = torch.arange(tokens * 128).reshape(tokens, 128).bfloat16()
    positions = torch.arange(axes * tokens * 2).reshape(axes, tokens * 2)[:, ::2]
    positions = positions[0] if axes == 1 else positions
    slots = torch.arange(1, tokens + 1)
    if tokens > 1:
        slots[-1] = -1
    expected = torch.zeros(tokens + 1, 1000, dtype=torch.uint8)
    payload = pack_c8_components(latent, rope, scales)
    cache_ops.write_packed_cache_rows(expected, slots, payload, keys, positions)
    actual = torch.zeros_like(expected, device="npu")
    # Slice on device as well: singleton tensors can be contiguous with stride 2.
    mapped_positions = torch.arange(axes * tokens * 2, device="npu").reshape(axes, tokens * 2)[:, ::2]
    mapped_positions = mapped_positions[0] if axes == 1 else mapped_positions
    cache_ops.write_prefill_c8_rows(
        actual, slots.to("npu"), latent.to("npu"), rope.to("npu"), scales.to("npu"), keys.to("npu"), mapped_positions
    )
    assert torch.equal(actual.cpu(), expected)


@pytest.mark.parametrize("batch,candidates", [(8, 512), (16, 512), (32, 512), (2, 8192)])
@torch.inference_mode()
def test_compact_c8_graph_replay_reads_changed_pages_and_masks(batch, candidates):
    if not is_950():
        pytest.skip("HY4 C8 graph requires Ascend 950")
    queries, block_size = 6, 64
    tokens = batch * 4 * block_size
    rope = torch.arange(tokens).remainder(97).bfloat16()[:, None].expand(-1, 64).contiguous()
    payload = pack_c8_components(torch.ones(tokens, 512).to(torch.float8_e4m3fn), rope, torch.full((tokens, 4), 0.5))
    cache = torch.zeros(tokens, 1000, dtype=torch.uint8)
    cache[:, :656] = payload
    tables = torch.arange(batch * 4, dtype=torch.int32).reshape(batch, 4)
    positions = torch.arange(batch * queries * candidates).reshape(batch * queries, candidates).remainder(256)
    device_cache, device_tables, device_positions = cache.to("npu"), tables.to("npu"), positions.to("npu")
    output = cache_ops.empty_packed_c8_rows(batch * queries, candidates, torch.device("npu"))

    def gather():
        return cache_ops.gather_compact_c8_batch(
            device_cache, device_tables, block_size, device_positions, queries, output=output
        )

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        gather()
        gather()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        gather()
    pointers = output.values.data_ptr(), output.mask.data_ptr()
    for iteration in range(3):
        tables = tables.flip(1)
        positions = (positions.clamp_min(0) + 17).remainder(256)
        positions[:, iteration::7] = -1
        positions[iteration] = -1
        with torch.npu.stream(stream):
            device_tables.copy_(tables)
            device_positions.copy_(positions)
            graph.replay()
        stream.synchronize()
        expected = cache_ops.gather_compact_c8_batch(
            cache,
            tables,
            block_size,
            positions,
            queries,
            output=cache_ops.empty_packed_c8_rows(batch * queries, candidates, torch.device("cpu")),
        )
        assert torch.equal(output.values.cpu(), expected.values)
        assert torch.equal(output.mask.cpu(), expected.mask)
        assert pointers == (output.values.data_ptr(), output.mask.data_ptr())


@pytest.mark.parametrize("lengths", [[0, 1, 6, 0, 2], [6] * 8, [6] * 16, [6] * 32])
@pytest.mark.parametrize("with_rope", [False, True])
@pytest.mark.parametrize("captured", [False, True])
@torch.inference_mode()
def test_fused_hash_wrapper_preserves_history_padding_and_optional_rope(lengths, with_rope, captured):
    if not is_950():
        pytest.skip("HY4 fused preparation requires Ascend 950")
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
    gathered = torch.empty_like(history, device="npu")
    gather_engram_lookback(gathered, mapping.to("npu"), computed.to("npu"), histories.to("npu"))
    assert torch.equal(gathered.cpu(), history)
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
            *inputs,
            0,
            31,
            (30,),
            output,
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


@pytest.mark.parametrize("tokens", [512, 4096])
@pytest.mark.parametrize("repeated", [False, True])
def test_mapped_bf16_row_reuse_checks_every_hash_head(tokens, repeated):
    if not is_950():
        pytest.skip("HY4 mapped lookup requires Ascend 950")
    from vllm_ascend.models.hy_v4_flash.engram import ReadOnlyHostUvaBuffer

    rows, heads, width = 257, 16, 96
    generator = torch.Generator().manual_seed(1024)
    weight = torch.randn(rows, width, generator=generator).bfloat16()
    hashes = torch.randint(rows, (1 if repeated else tokens, heads), generator=generator).repeat(
        tokens if repeated else 1, 1
    )
    hashes[:, -1] = 3  # A shared last hash alone must not alias different rows.
    hashes[::7, 0] = -1
    expected = weight[hashes.clamp_min(0)].float().masked_fill((hashes < 0)[..., None], 0)
    owner = torch.nn.Module()
    mapped = ReadOnlyHostUvaBuffer(weight.shape, weight.dtype, torch.device("npu"), "reuse", owner)
    try:
        mapped.tensor.copy_(weight)
        actual = gather_flash_engram_rows(
            hashes.to("npu"),
            mapped.ptrs,
            None,
            0,
            heads,
            0,
            rows,
            width=width,
            chunk_rows=rows,
            contiguous_bf16=True,
        )
        assert torch.equal(actual.cpu(), expected)
    finally:
        mapped.close()


@pytest.mark.parametrize("batch", [1, 16, 32])
@pytest.mark.parametrize("quantized", [False, True])
def test_cann_indexpool_keeps_request_topk_and_partial_group(batch, quantized):
    if not is_950():
        pytest.skip("HY4 CANN IndexPool requires Ascend 950")
    queries, heads, width, groups, page, budget, ratio = 6, 16, 128, 640, 16, 511, 4
    ranks = (torch.arange(groups)[None] + 17 * torch.arange(batch)[:, None]).remainder(groups)
    # Adjacent ranks remain distinct after BF16/FP8 rounding, avoiding a tie
    # oracle that would incorrectly require one particular valid TopK order.
    keys = (1.125 ** ranks.float()).bfloat16()[..., None].expand(-1, -1, width).contiguous()
    table = torch.arange(batch * (groups // page), dtype=torch.int32).reshape(batch, -1).flip(1).contiguous()
    pages = torch.empty(batch * groups // page, page, 1, width, dtype=torch.bfloat16, device="npu")
    pages[table.flatten().long().to("npu")] = keys.reshape(-1, page, 1, width).to("npu")
    scales = None
    if quantized:
        codes, scales = indexpool_ops.pack_c8_queries(pages)
        pages, scales = codes, scales.reshape(-1, page, 1)
    end = torch.tensor([min((511 + i % 3 * 64) * ratio + 2, groups * ratio - 1) for i in range(batch)])
    visible = end[:, None] - torch.arange(queries - 1, -1, -1)
    visible[0, 0] = -1
    query = torch.full((batch * queries, heads, width), 1 / width, dtype=torch.bfloat16, device="npu")
    weights = torch.ones(batch, queries, heads, device="npu")
    expected = torch.full((batch, queries, (budget + 1) * ratio), -1, dtype=torch.int64)
    for request in range(batch):
        for row in range(queries):
            position = int(visible[request, row])
            cutoff = position // ratio
            if cutoff <= budget:
                length = max(0, position + 1)
                expected[request, row, :length] = torch.arange(length)
            else:
                chosen = ranks[request, :cutoff].argsort()[-budget:].sort().values
                expected[request, row, : budget * ratio] = (chosen[:, None] * ratio + torch.arange(ratio)).flatten()
                tail = cutoff * ratio + torch.arange(ratio)
                expected[request, row, budget * ratio :] = tail.masked_fill(tail > position, -1)
    table, visible = table.to("npu"), visible.to("npu")
    if quantized:
        actual = indexpool_ops.select_pages(query, weights, pages, table, visible, groups, scales=scales)
    else:
        # The BF16 accuracy policy calls CANN one request at a time.
        actual = torch.cat(
            [
                indexpool_ops.select_pages(
                    query.reshape(batch, queries, heads, width)[request],
                    weights[request : request + 1],
                    pages,
                    table[request : request + 1],
                    visible[request : request + 1],
                    groups,
                )
                for request in range(batch)
            ]
        )
    assert torch.equal(actual.cpu(), expected)


@pytest.mark.parametrize("rows,candidates", [(1, 128), (16, 512), (32, 2048)])
@torch.inference_mode()
def test_cann_sparse_attention_matches_fp32_sink_reference(rows, candidates):
    if not is_950():
        pytest.skip("HY4 CANN sparse attention requires Ascend 950")
    generator = torch.Generator().manual_seed(1024)
    heads = 64
    latent = torch.randint(-8, 9, (rows, candidates, 512), generator=generator).float() / 8
    rope = torch.randn(rows, candidates, 64, generator=generator).mul_(0.125).bfloat16()
    scales = torch.full((rows * candidates, 4), 0.5, device="npu")
    packed = pack_c8_components(
        latent.reshape(-1, 512).to(torch.float8_e4m3fn).to("npu"), rope.reshape(-1, 64).to("npu"), scales
    ).reshape(rows, candidates, -1)
    query = torch.randn(rows, heads, 576, generator=generator).mul_(0.125).bfloat16()
    selected = torch.arange(candidates).expand(rows, -1).clone()
    selected[torch.arange(rows)[:, None] % 17 + candidates - 17 <= torch.arange(candidates)] = -1
    if rows > 1:
        selected[0] = -1
    sink = torch.linspace(-1, 1, heads)
    kv = torch.cat((latent * 0.5, rope.float()), -1)
    scores = torch.einsum("qhd,qkd->qhk", query.float(), kv) * 576**-0.5
    scores.masked_fill_(selected[:, None] < 0, -torch.inf)
    probabilities = torch.cat((scores, sink.float()[None, :, None].expand(rows, -1, -1)), -1).softmax(-1)[..., :-1]
    expected = torch.einsum("qhk,qkd->qhd", probabilities, latent * 0.5).bfloat16()
    actual = attention_ops.attend_compact_c8(
        query.to("npu"), packed, selected.to("npu"), sink.to("npu"), 576**-0.5
    ).cpu()
    torch.testing.assert_close(actual, expected, rtol=2**-6, atol=2**-6)
    assert (actual.float() - expected.float()).abs().max() <= 1


@pytest.mark.parametrize("tokens", [1, 6, 32, 192, 512])
@torch.inference_mode()
def test_engram_lookup_gate_and_residual_match_unfused_reference(tokens):
    if not is_950():
        pytest.skip("HY4 fused Engram requires Ascend 950")
    generator = torch.Generator().manual_seed(1024)
    width, channels, heads, head_dim = 3072, 4, 16, 96
    source = torch.randn(tokens, heads, head_dim, generator=generator)
    hashes = torch.arange(tokens * heads).reshape(tokens, heads).int()
    hashes[:, ::7] = -1
    gamma = torch.rand(heads, head_dim, generator=generator) + 0.5
    eps = torch.finfo(torch.float32).eps
    expected_lookup = ((source * (source.square().mean(-1, keepdim=True) + eps).rsqrt()) * gamma).bfloat16()
    expected_lookup.masked_fill_((hashes < 0)[..., None], 0)
    actual_lookup = engram_kernels.fused_lookup_norm(
        source.to("npu"), hashes.to("npu"), gamma.to("npu"), eps, torch.bfloat16
    )
    torch.testing.assert_close(actual_lookup.cpu(), expected_lookup, rtol=2**-6, atol=2**-6)
    packed = torch.randn(tokens, channels + 1, width, generator=generator).bfloat16()
    query = torch.randn(tokens, channels, width, generator=generator).bfloat16()
    key_gamma = (torch.rand(channels, width, generator=generator) + 0.5).bfloat16()
    query_gamma = (torch.rand(channels, width, generator=generator) + 0.5).bfloat16()
    key = packed[:, :channels].float()
    normalized_key = ((key * (key.square().mean(-1, keepdim=True) + eps).rsqrt()) * key_gamma.float()).bfloat16()
    q = query.float()
    normalized_query = ((q * (q.square().mean(-1, keepdim=True) + eps).rsqrt()) * query_gamma.float()).bfloat16()
    dots = (normalized_key * normalized_query).sum(-1)
    scaled = dots * width**-0.5
    expected_gate = (scaled.abs().clamp_min(1e-6).sqrt() * scaled.sign()).sigmoid()
    packed_npu, query_npu = packed.to("npu"), query.to("npu")
    gate = engram_kernels.fused_norm_dot_gates(
        packed_npu[:, 0], query_npu, key_gamma.to("npu"), query_gamma.to("npu"), eps, eps
    )
    torch.testing.assert_close(gate.cpu(), expected_gate, rtol=2**-6, atol=2**-6)
    value = packed[:, -1].float()
    inverse = (value.square().mean(-1) + eps).rsqrt()
    gamma = torch.rand(width, generator=generator) + 0.5
    scales = torch.rand(channels, width, generator=generator) * 0.1
    hidden = query * 0.1
    hashes[0] = -1
    residual = ((expected_gate.float()[..., None] + scales) * ((gamma * value) * inverse[:, None])[:, None]).bfloat16()
    residual.masked_fill_((hashes < 0).all(-1)[:, None, None], 0)
    expected = hidden + residual
    actual = engram_kernels.fused_residual(
        hidden.to("npu"), value.to("npu"), gamma.to("npu"), inverse.to("npu"), gate, scales.to("npu"), hashes.to("npu")
    ).cpu()
    torch.testing.assert_close(actual, expected, rtol=2**-6, atol=2**-6)
    assert (actual.float() - expected.float()).abs().max() <= 1
