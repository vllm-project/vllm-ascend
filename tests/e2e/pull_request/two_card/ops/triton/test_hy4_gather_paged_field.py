# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.hisparse.c8 import pack_c8_components
from vllm_ascend.ops.triton.hy_v4_flash.c8_sparse_attention import attend_compact_c8
from vllm_ascend.ops.triton.hy_v4_flash.gather_paged_field import (
    copy_paged_cache_lanes,
    gather_packed_c8_rows,
    gather_paged_field,
)
from vllm_ascend.ops.triton.hy_v4_flash.indexpool_cache import copy_prefill_pool_keys, read_prefill_pool

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize(
    "kind,count",
    [
        ("field", 0),
        ("field", 17),
        ("raw", 65),
        ("raw_padded", 32),
        ("raw_padded", 64),
        ("range", 63),
        ("range", 64),
        ("range", 65),
    ],
)
@torch.inference_mode()
def test_paged_fields_preserve_bytes_strides_and_changed_graph_tables(kind, count):
    block_size, batch = 64, 2
    raw = kind in ("raw", "raw_padded")
    stride = 2 if raw else 1
    generator = torch.Generator().manual_seed(1024)
    source = torch.randint(256, (16 * block_size, 1000 * stride), dtype=torch.uint8, generator=generator)
    device_storage = source.to("npu")
    cache = device_storage[:, ::stride]
    tables = torch.arange(16, dtype=torch.int64).reshape(batch, 8)[:, ::2]
    device_tables = torch.empty(batch, 8, dtype=torch.int64, device="npu")[:, ::2]
    device_tables.copy_(tables)
    positions = torch.arange(batch * count).reshape(batch, count).remainder(256)
    if raw:
        positions[:, 1::7] = -1
        if kind == "raw_padded":
            positions[1].fill_(-1)
        device_positions = torch.empty(batch, count * 2, dtype=torch.int64, device="npu")[:, ::2]
        device_positions.copy_(positions)
    else:
        device_positions = positions.to("npu")
    first, width = (0, 656) if raw else (936, 64)

    def gather():
        if kind == "range":
            return copy_paged_cache_lanes(cache, device_tables[0].contiguous(), count, first, width)
        if raw:
            return gather_packed_c8_rows(cache, device_tables, block_size, device_positions)
        return gather_paged_field(cache, device_tables, device_positions, block_size, first, first + width)

    def expected():
        pos = torch.arange(count)[None] if kind == "range" else positions.clamp_min(0)
        table = tables[:1] if kind == "range" else tables
        physical = table.gather(1, pos // block_size) * block_size + pos % block_size
        result = cache.cpu()[physical, first : first + width]
        if kind == "raw_padded":
            # Empty tiles are zero-filled. Mixed tiles keep the row-zero clamp.
            empty = (positions[1].view(-1, 32) < 0).all(dim=1)
            result[1].view(-1, 32, width)[empty] = 0
        return result[0] if kind == "range" else result

    gather()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = gather()
    previous = None
    for replay in range(3 if kind == "raw_padded" else 2):
        if kind == "raw_padded":
            # Keep the page table fixed while switching between empty and mixed tiles.
            positions[1, -1] = 5 if replay == 1 else -1
            device_positions.copy_(positions)
        else:
            tables = tables.flip(1)
        device_tables.copy_(tables)
        graph.replay()
        torch.npu.synchronize()
        actual = output.cpu()
        assert torch.equal(actual, expected())
        if count and previous is not None:
            assert not torch.equal(actual, previous)
        previous = actual


@torch.inference_mode()
def test_compact_attention_replay_with_empty_gather_tiles(record_property):
    """Compare skipped tiles with a reference that reads logical row zero for every negative position."""
    batch, queries, heads, width, block = 8, 6, 32, 2048, 128
    rows = batch * queries
    size = batch * width
    rng = torch.Generator().manual_seed(123)
    query = (torch.randn(rows, heads, 576, generator=rng) * 0.125).bfloat16().to("npu")
    sink = torch.linspace(-1, 1, heads).to("npu")
    table = torch.randperm(size // block, generator=rng).reshape(batch, -1)
    device_table = table.int().to("npu")
    latent = torch.randint(-8, 9, (size, 512), generator=rng).float() / 8
    rope = (torch.randn(size, 64, generator=rng) * 0.125).bfloat16()
    scales = torch.full((size, 4), 0.5, device="npu")
    cache = torch.zeros((size, 1000), dtype=torch.uint8, device="npu")
    cache[:, :656] = pack_c8_components(latent.to(torch.float8_e4m3fn).to("npu"), rope.to("npu"), scales).reshape(
        size, 656
    )
    host_cache = cache[:, :656].cpu()
    base = torch.randint(width, (rows, width), generator=rng)
    selected = base.to("npu")

    def attend(packed):
        return attend_compact_c8(query, packed, selected, sink, 576**-0.5, fuse_metadata=True)

    def run():
        packed = gather_packed_c8_rows(cache, device_table, block, selected.view(batch, -1))
        return attend(packed.view(rows, width, 656))

    run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = run()

    for case in (
        "valid",
        "empty32",
        "mixed32",
        "empty32",
        "empty64",
        "mixed64",
        "empty64",
        "holes",
        "empty_query",
        "valid",
    ):
        ids = base.clone()
        if case.endswith(("32", "64")):
            end = 64 + int(case[-2:])
            ids[:, 64:end] = -1
            if case.startswith("mixed"):
                ids[:, end - 1] = 5
        elif case == "holes":
            ids[:, ::3] = -1
            ids[:, 160:320] = -1
            ids[:, 1024:] = -1
        elif case == "empty_query":
            ids[::queries] = -1
        selected.copy_(ids)
        graph.replay()
        torch.npu.synchronize()
        actual = output.cpu()

        # Build the unoptimized payload independently, keeping the original selection for masking.
        pos = ids.view(batch, -1).clamp_min(0)
        slots = table.gather(1, pos // block) * block + pos % block
        reference = host_cache[slots].reshape(rows, width, 656).to("npu")
        golden = attend(reference).cpu()
        assert actual.dtype == golden.dtype == torch.bfloat16
        assert actual.shape == golden.shape == (rows, heads, 512)
        assert torch.isfinite(actual).all() and torch.isfinite(golden).all()
        assert golden.count_nonzero() > 0
        if case == "empty_query":
            assert actual[::queries].count_nonzero() == 0
        error = (actual.float() - golden.float()).abs()
        outside = (error > (1 + golden.float().abs()) / 64).sum().item()
        record_property(
            "replay", f"{case} {error.numel()} {outside} {error.max().item()} {error.count_nonzero().item()}"
        )
        assert outside * 100 <= error.numel(), (case, outside)
        assert error.max().item() <= 1.0, case


@pytest.mark.parametrize("block_size", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("strided_keys", [False, True])
@torch.inference_mode()
def test_prefill_pool_copy_preserves_overlaid_storage(block_size, dtype, strided_keys):
    rows, width = 6 * block_size, 1000
    length = rows * width
    offset = 6 * length
    source = (torch.arange(8 * length, dtype=torch.int32) % 127).to(torch.uint8)
    backing = source.to("npu")
    cache = backing[offset : offset + length].view(rows, width)
    table = torch.tensor([4, 1, 5, 2], dtype=torch.int32)
    device_table = table.to("npu")
    first, count = block_size // 4 - 2, 7
    values = ((torch.arange(count * 128).view(count, 128) % 31 - 15).float() / 8).to(dtype)
    keys = torch.empty((count, 256 if strided_keys else 128), dtype=dtype, device="npu")
    if strided_keys:
        keys = keys[:, ::2]
    keys.copy_(values.to("npu"))

    def copy():
        copy_prefill_pool_keys(cache, device_table, keys, first, block_size, 4, write=True)

    copy()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        copy()
    backing.copy_(source.to("npu"))
    expected = source.clone()
    typed = expected[offset : offset + length].view(torch.bfloat16).view(rows, width // 2)
    for _ in range(2):
        table = table.flip(0)
        values = -values
        device_table.copy_(table)
        keys.copy_(values.to("npu"))
        for row in range(count):
            group = first + row
            slot = int(table[group * 4 // block_size]) * block_size + group * 4 % block_size
            typed[slot : slot + 4, -32:] = values[row].bfloat16().view(4, 32)
        graph.replay()
        torch.npu.synchronize()
        assert torch.equal(backing.cpu(), expected)

        groups = first + count
        pages = (groups * 4 + block_size - 1) // block_size
        reference = typed.view(6, block_size, width // 2)[table[:pages].long(), :, -32:]
        reference = reference.reshape(-1, 128)[:groups]
        # A 128-page write must not widen the fixed-64-page gather predicate.
        actual = read_prefill_pool(cache, device_table, groups, block_size, 4).cpu()
        assert torch.equal(actual.view(torch.uint8), reference.contiguous().view(torch.uint8))


@pytest.mark.parametrize("batch", [4, 8, 16])
def test_batched_pool_last_live_writer(batch):
    from vllm_ascend.ops.triton.hy_v4_flash.attention_geometry import INDEX_DIM
    from vllm_ascend.ops.triton.hy_v4_flash.indexpool_cache import copy_pool_keys, copy_pool_keys_batched

    block, ratio = 128, 4
    tables = torch.tensor([[1, 2]] * batch, dtype=torch.int32, device="npu")
    first = torch.full((batch,), 31, dtype=torch.int64, device="npu")
    end = first + torch.tensor([1, 2, 1, 0] * (batch // 4), device="npu")
    keys = torch.randn(batch, 2, INDEX_DIM, device="npu", dtype=torch.bfloat16)
    cache = torch.zeros(3 * block, 512 + INDEX_DIM // ratio, device="npu", dtype=torch.bfloat16)
    pages = torch.zeros(3 * block // ratio, INDEX_DIM, device="npu", dtype=torch.uint8).view(torch.float8_e4m3fn)
    scales = torch.zeros(len(pages), device="npu")
    actual = cache.clone(), pages.clone(), scales.clone()
    for i in range(batch):
        copy_pool_keys(
            cache, tables[i], keys[i], first[i], block, ratio, write=True, end_group=end[i], c8_pages=(pages, scales)
        )
    copy_pool_keys_batched(actual[0], tables, keys, first, end, block, ratio, *actual[1:])
    for result, expected in zip(actual, (cache, pages, scales), strict=True):
        assert torch.equal(result.view(torch.uint8).cpu(), expected.view(torch.uint8).cpu())
