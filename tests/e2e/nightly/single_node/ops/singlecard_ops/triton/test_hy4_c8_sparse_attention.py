# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


from types import SimpleNamespace

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.hisparse.c8 import pack_c8_components
from vllm_ascend.ops.triton.hy_v4_flash import attention_ops
from vllm_ascend.ops.triton.hy_v4_flash import c8_layout as c8_layout_ops
from vllm_ascend.ops.triton.hy_v4_flash import c8_sparse_attention as c8_ops
from vllm_ascend.ops.triton.hy_v4_flash import c8_sparse_attention as gather_compact_c8_ops
from vllm_ascend.ops.triton.hy_v4_flash.c8_sparse_attention import gather_c8_rows, read_c8_banded

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize("rows,candidates", [(1, 128), (16, 512), (32, 2048)])
@torch.inference_mode()
def test_cann_sparse_attention_matches_fp32_sink_reference(rows, candidates):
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
        query.to("npu"), packed, selected.to("npu"), sink.to("npu"), 576**-0.5, fuse_metadata=True
    ).cpu()
    torch.testing.assert_close(actual, expected, rtol=2**-6, atol=2**-6)
    assert (actual.float() - expected.float()).abs().max() <= 1


@pytest.mark.parametrize(
    "window,batch,queries,width",
    [
        (True, 1, 6, 512),
        (True, 16, 6, 512),
        (True, 32, 6, 512),
        (False, 1, 1, 128),
        (False, 32, 6, 2048),
        (False, 1, 1, 8192),
    ],
)
@torch.inference_mode()
def test_c8_candidate_metadata_reads_strides_and_replayed_visibility(window, batch, queries, width):
    shape = (batch, queries) if window else (batch * queries, width)
    source = torch.empty((*shape[:-1], shape[-1] * 2), dtype=torch.int64, device="npu")[:, ::2]
    cpu = torch.arange(source.numel()).reshape(shape)

    def prepare():
        return c8_ops.window_c8_selection(source, width) if window else (source, c8_ops.compact_c8_metadata(source))

    def check(actual):
        selected, (lengths, used_lengths, indices) = actual
        if window:
            count = (cpu + 1).clamp(0, width)
            lanes = torch.arange(width)
            expected = (cpu + 1 - width).clamp_min(0)[..., None] + lanes
            expected.masked_fill_(lanes >= count[..., None], -1)
        else:
            count = (cpu >= 0).sum(-1)
            expected = cpu
        assert torch.equal(selected.cpu(), expected)
        assert torch.equal(lengths.cpu(), count.flatten().int())
        assert torch.equal(used_lengths.cpu(), count.flatten().clamp_min(1).int())
        assert torch.equal(indices.cpu().flatten(1), torch.arange(width, dtype=torch.int32).expand(batch * queries, -1))

    source.copy_(cpu)
    check(prepare())
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        prepare()
        prepare()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        actual = prepare()
    for step in range(2):
        cpu = cpu + width + 17 if window else cpu.flip(-1).clone()
        cpu[0] = -1
        if not window:
            cpu[:, step::7] = -1
        with torch.npu.stream(stream):
            source.copy_(cpu)
            graph.replay()
        stream.synchronize()
        check(actual)


@pytest.mark.parametrize("block_size,candidates", [(64, 1), (128, 2048)])
@torch.inference_mode()
def test_native_gather_preserves_pages_fp8_scales_rope_and_padding(block_size, candidates):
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
    key, value = read_c8_banded(cache, table, block_size, count - 1)
    logical = torch.arange(count - 1)
    physical = table.cpu()[logical // block_size].long() * block_size + logical % block_size
    assert torch.equal(key.cpu(), rows[physical].bfloat16())
    assert torch.equal(value.cpu(), rows[physical, :512].bfloat16())


@torch.inference_mode()
def test_expanded_window_prefill_uses_physical_page_size():
    torch.manual_seed(1024)
    # First visible positions 63 and 256 exercise both unaligned and aligned window starts.
    queries = 256
    prefixes = (574, 767)
    rows = queries * len(prefixes)
    count = 2 * 1024
    latent = torch.randn(count, 1, 512, device="npu", dtype=torch.bfloat16)
    rope = torch.randn(count, 64, device="npu", dtype=torch.bfloat16)
    payload, scales = torch_npu.npu_dynamic_block_quant(
        latent, dst_type=torch.float8_e4m3fn, row_block_size=1, col_block_size=128
    )
    cache = pack_c8_components(payload, rope, scales).reshape(count, -1)
    q_nope = torch.randn(rows, 64, 192, device="npu", dtype=torch.bfloat16)
    q_rope = torch.randn(rows, 64, 64, device="npu", dtype=torch.bfloat16)
    weight = torch.randn(64 * 448, 512, device="npu", dtype=torch.bfloat16) * 512**-0.5
    sink = torch.zeros(64, device="npu")
    meta = SimpleNamespace(
        prefill_reqs=[True, True],
        query_start_loc=[0, queries, rows],
        seq_lens=[prefix + queries for prefix in prefixes],
        expanded_window_plan=None,
    )

    def attend(data, page_size, block_table):
        meta.block_table = block_table.to("npu")
        return attention_ops.attend_expanded_window(
            q_nope, q_rope, data, meta, weight, sink, 256**-0.5, block_size=page_size
        )

    reference_table = torch.arange(count // 64, dtype=torch.int32).reshape(2, -1)
    assert attend(cache, 0, reference_table) is None
    expected = attend(cache, 64, reference_table)
    assert expected is not None
    expected = expected.cpu()

    for block_size in (32, 64, 128, 256):
        table = torch.arange(count // block_size, dtype=torch.int32).flip(0).reshape(2, -1)
        assert attend(cache[:-1], block_size, table) is None
        assert attend(cache, block_size, table[:, :-1].contiguous()) is None

        # Reverse physical pages and their mapping together to preserve the logical KV sequence.
        reversed_cache = cache.view(-1, block_size, cache.shape[1]).flip(0).view_as(cache)
        actual = attend(reversed_cache, block_size, table)
        assert actual is not None
        torch.testing.assert_close(
            actual.cpu(), expected, rtol=2**-6, atol=2**-6, msg=lambda msg, size=block_size: f"block_size={size}: {msg}"
        )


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
        (1, 1, 8192),
        (1, 1, 8193),
    ],
)
@torch.inference_mode()
def test_compact_c8_keeps_request_tables_order_and_graph_buffers(batch, queries, candidates, monkeypatch):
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
    output = c8_layout_ops.PackedC8KV(storage[:-1], mask)

    def reject_fallback(*args, **kwargs):
        raise AssertionError("Supported C8 layouts must retain the fused gather")

    if candidates <= 8192:
        monkeypatch.setattr(gather_compact_c8_ops, "gather_c8_rows_torch", reject_fallback)
    if batch == 1:
        actual = gather_compact_c8_ops.gather_compact_c8_packed_rows(
            cache, table[0].contiguous().to("npu"), block_size, positions.to("npu"), output=output
        )
    else:
        tables = torch.arange(blocks, dtype=torch.int32, device="npu").reshape(batch, 8)[:, ::2]
        strided = torch.empty(batch * queries, candidates * 2, dtype=positions.dtype, device="npu")[:, ::2]
        strided.copy_(positions)
        actual = gather_compact_c8_ops.gather_compact_c8_batch(
            cache, tables, block_size, strided, queries, output=output
        )
    assert actual.values is output.values and actual.mask is mask
    assert torch.equal(actual.values.cpu(), expected)
    assert torch.equal(actual.mask.cpu(), invalid)
    assert torch.isnan(storage[-1].cpu()).all()


@torch.inference_mode()
def test_c8_masked_rows_at_storage_start():
    # Keep the cache at offset zero in a large allocation. A negative row
    # offset can otherwise land inside an earlier, mapped allocation.
    storage = torch.zeros(20 * 1024 * 1024, dtype=torch.uint8, device="npu")
    cache = storage[: 8192 * 1000].view(8192, 1000)
    cache[0, 512:640].view(torch.bfloat16).fill_(1)
    table = torch.zeros(4, dtype=torch.int32, device="npu")
    positions = torch.full((1, 8), -1, dtype=torch.int32, device="npu")
    output = gather_c8_rows(cache, table, 64, positions)
    assert torch.count_nonzero(output.cpu()) == 0

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        gather_c8_rows(cache, table, 64, positions, output=output)
    for position in (0, -1):
        with torch.npu.stream(stream):
            positions[0, 0] = position
            graph.replay()
        stream.synchronize()
        expected = torch.zeros(output.shape, dtype=torch.float32, device="cpu")
        if position == 0:
            expected[0, 0, 512:] = 1
        assert torch.equal(output.cpu(), expected)


@pytest.mark.parametrize("batch,candidates", [(8, 512), (32, 512), (2, 8192)])
@torch.inference_mode()
def test_compact_c8_graph_replay_reads_changed_pages_and_masks(batch, candidates):
    queries, block_size = 6, 64
    tokens = batch * 4 * block_size
    rope = torch.arange(tokens).remainder(97).bfloat16()[:, None].expand(-1, 64).contiguous()
    payload = pack_c8_components(torch.ones(tokens, 512).to(torch.float8_e4m3fn), rope, torch.full((tokens, 4), 0.5))
    cache = torch.zeros(tokens, 1000, dtype=torch.uint8)
    cache[:, :656] = payload
    tables = torch.arange(batch * 4, dtype=torch.int32).reshape(batch, 4)
    positions = torch.arange(batch * queries * candidates).reshape(batch * queries, candidates).remainder(256)
    device_cache, device_tables, device_positions = cache.to("npu"), tables.to("npu"), positions.to("npu")
    output = gather_compact_c8_ops.empty_packed_c8_rows(batch * queries, candidates, torch.device("npu"))

    def gather():
        return gather_compact_c8_ops.gather_compact_c8_batch(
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
        expected = gather_compact_c8_ops.gather_compact_c8_batch(
            cache,
            tables,
            block_size,
            positions,
            queries,
            output=gather_compact_c8_ops.empty_packed_c8_rows(batch * queries, candidates, torch.device("cpu")),
        )
        assert torch.equal(output.values.cpu(), expected.values)
        assert torch.equal(output.mask.cpu(), expected.mask)
        assert pointers == (output.values.data_ptr(), output.mask.data_ptr())


@pytest.mark.parametrize("candidates", [33, 65])
@torch.inference_mode()
def test_qk_sixteen_heads_and_partial_tile_match_reference(candidates):
    queries, heads, block_size = 2, 16, 64
    generator = torch.Generator().manual_seed(1024)
    latent = (torch.randint(-8, 9, (256, 512), generator=generator).float() / 8).to(torch.float8_e4m3fn)
    rope = torch.randn(256, 64, generator=generator).mul_(0.125).bfloat16()
    scales = torch.tensor([0.25, 0.5, 1.0, 2.0]).expand(256, -1).contiguous()
    payload = pack_c8_components(latent, rope, scales)
    cache = torch.nn.functional.pad(payload, (0, 1000 - payload.shape[-1])).npu()
    table = torch.tensor([2, 0, 3, 1])
    positions = torch.arange(candidates)[None, :] + torch.tensor([0, 47])[:, None]
    positions[:, ::7] = -1
    query = torch.randn(queries, heads, 576, generator=generator).mul_(0.125).bfloat16()
    physical = table[positions.clamp_min(0) // block_size] * block_size + positions.clamp_min(0) % block_size
    latent_ref = (latent.float().reshape(256, 4, 128) * scales[..., None]).reshape(256, 512)
    kv = torch.cat((latent_ref, rope.float()), -1)[physical].masked_fill(positions[..., None] < 0, 0)
    expected = torch.einsum("qhd,qkd->qhk", query.float(), kv)
    scores, values = c8_ops.gather_c8_qk(query.npu(), cache, table.npu(), block_size, positions.npu())
    torch.testing.assert_close(values.cpu(), kv[..., :512], rtol=0, atol=0)
    torch.testing.assert_close(scores.cpu(), expected, rtol=2**-10, atol=2**-16)
    assert (scores.cpu() - expected).abs().max() <= 0.01
    with pytest.raises(ValueError, match="between 1 and 16"):
        c8_ops.gather_c8_qk(
            torch.empty(queries, 17, 576, dtype=torch.bfloat16, device="npu"),
            cache,
            table.npu(),
            block_size,
            positions.npu(),
        )
