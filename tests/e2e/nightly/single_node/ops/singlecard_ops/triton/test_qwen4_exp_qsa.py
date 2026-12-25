import math
from collections.abc import Callable
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.model_executor.layers.rotary_embedding.mrope import triton_mrope
from vllm.triton_utils import HAS_TRITON

from tests.e2e.nightly.single_node.ops.singlecard_ops.test_hisparse_resolve_residency import (
    resolver as resolver,
)
from tests.e2e.nightly.single_node.ops.singlecard_ops.test_hisparse_resolve_residency import (
    run_resolver,
)
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.qwen4_exp.c8_formats import QSAKVCacheFormat
from vllm_ascend.models.qwen4_exp.gbsa import (
    GBSA_COMPRESS_RATIO,
    GBSA_PAGE_SIZE,
    GBSA_RESIDUAL_TOKENS,
    qsa_gbsa_attention,
)
from vllm_ascend.models.qwen4_exp.hisparse import (
    _attend_resolved_rows,
    _expand_decode_indices,
    run_qsa_hisparse,
)
from vllm_ascend.models.qwen4_exp.hisparse_c8 import _resolved_qsa_c8_layout, _unpack_c8_pages
from vllm_ascend.models.qwen4_exp.input_adapter import Qwen4ExpPreparedInputAdapter
from vllm_ascend.models.qwen4_exp.lightning_indexer import (
    qsa_select_paged_tokens_lightning_v2,
    store_quantized_indexer_rows,
)
from vllm_ascend.ops.triton.qwen4_exp.gbsa_input_preparation import prepare_qsa_gbsa_inputs
from vllm_ascend.ops.triton.qwen4_exp.mxfp4 import (
    _pack_dynamic_qk,
    quantize_qsa_mxfp4,
    store_qsa_mxfp4_kv,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa import (
    pack_qsa_group_indices_npu,
    qsa_compress_groups_with_ratio,
    quantize_qsa_indexer_rows,
    store_qsa_mxfp8_kv,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_hisparse import expand_qsa_decode_indices
from vllm_ascend.ops.triton.qwen4_exp.qsa_int8_c8_gather import (
    try_gather_qsa_c8_pages,
    try_prepare_qsa_c8_decode_layout,
)
from vllm_ascend.utils import vllm_version_is

pytestmark = pytest.mark.skipif(not HAS_TRITON, reason="Triton is not available")
requires_a5 = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")
requires_a3 = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="Requires Ascend A3")
requires_a2_a3 = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Requires Ascend A2/A3",
)
requires_qsa_devices = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)


@requires_qsa_devices
@pytest.mark.parametrize("groups", [31, 128, 511, 512])
@pytest.mark.parametrize("sort_complete_groups", [False, True])
@torch.no_grad()
def test_gbsa_preparation_shuffled_groups_with_invalid_entries(groups, sort_complete_groups):
    generator = torch.Generator().manual_seed(803)
    compact = torch.full((2, 2 * (groups + 3)), -1, dtype=torch.int32, device="npu")[:, ::2]
    compact[:, :groups] = torch.stack([torch.randperm(groups, generator=generator) for _ in range(2)]).to("npu")
    compact[:, [0, groups // 3, groups // 2]] = -1
    compact[0, groups // 4] = groups + 1
    positions = torch.tensor([groups * 3 // 4 * 4 - 1, groups * 4 - 1], dtype=torch.int32, device="npu")
    lengths = positions + 1
    requests = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    pages_per_request = (groups * 4 + 127) // 128
    table = torch.arange(2 * pages_per_request, dtype=torch.int32, device="npu").reshape(2, pages_per_request)
    inputs = (compact, positions, lengths, requests, table)
    before = [tensor.clone() for tensor in inputs]
    sparse, counts, visible, cu_query, pages = prepare_qsa_gbsa_inputs(
        *inputs, 2, sort_complete_groups=sort_complete_groups
    )
    expected_rows, expected_counts = [], []
    for row, length in enumerate(lengths.cpu().tolist()):
        selected = compact[row, :groups].cpu()
        valid = (selected >= 0) & (selected < length // 4)
        prefix = selected[valid]
        assert not torch.equal(prefix, prefix.sort().values)
        expected_counts.append(prefix.numel())
        suffix = torch.full_like(selected[~valid], -1) if sort_complete_groups else selected[~valid]
        expected_rows.append(torch.cat((prefix.sort().values if sort_complete_groups else prefix, suffix)))
    torch.testing.assert_close(sparse.cpu(), torch.stack(expected_rows).expand(2, -1, -1), rtol=0, atol=0)
    torch.testing.assert_close(counts.cpu(), torch.tensor(expected_counts).expand(2, -1).int(), rtol=0, atol=0)
    torch.testing.assert_close(visible, lengths, rtol=0, atol=0)
    torch.testing.assert_close(cu_query.cpu(), torch.arange(3), rtol=0, atol=0)
    torch.testing.assert_close(pages, table, rtol=0, atol=0)
    for tensor, old in zip(inputs, before):
        torch.testing.assert_close(tensor, old, rtol=0, atol=0)


@requires_qsa_devices
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("stride", [1, 2])
@torch.no_grad()
def test_gbsa_sort_preserves_wide_integer_group_ids(dtype, stride):
    compact = torch.full((1, 35 * stride), -1, dtype=dtype, device="npu")[:, ::stride]
    groups = torch.tensor([2**24 + 1, 0, 2**29 - 2, 2**24, 2**28 + 3, 2**29 - 1], dtype=dtype, device="npu")
    compact[0, : groups.numel()] = groups
    sparse, counts, _, _, _ = prepare_qsa_gbsa_inputs(
        compact,
        torch.tensor([2**31 - 2], dtype=dtype, device="npu"),
        torch.tensor([2**31 - 1], dtype=dtype, device="npu"),
        torch.tensor([0], dtype=dtype, device="npu"),
        torch.zeros((1, 1), dtype=torch.int32, device="npu"),
        1,
    )
    expected = torch.full((1, 1, 32), -1, dtype=torch.int32, device="npu")
    expected[0, 0, :5] = groups[:5].cpu().sort().values.int().to("npu")
    torch.testing.assert_close(sparse, expected, rtol=0, atol=0)
    assert counts.item() == 5


@requires_qsa_devices
def test_c8_decode_layout_and_gather():
    fmt = QSAKVCacheFormat.MXFP8_C8 if get_ascend_device_type() == AscendDeviceType.A5 else QSAKVCacheFormat.INT8_C8
    page = GBSA_PAGE_SIZE
    backing = torch.randint(256, (4, page, 544), dtype=torch.uint8)
    packed = backing.npu()[1::2].view(torch.bfloat16)
    stride = packed.stride(0) // packed.stride(1)
    # A group touching the gap is invalid. Skip it without losing repeated IDs or the residual tail.
    ids = torch.full((2, 2051), -1, dtype=torch.int32)
    ids[0, :12] = torch.tensor([0, 1, 0, 1, page, 2, 3, 4, stride, stride + 1, stride + 2, stride + 3])
    ids[0, -3:] = torch.tensor([stride + 5, -1, stride + 7])
    lengths = torch.empty(2, dtype=torch.int32, device="npu")
    layout = try_prepare_qsa_c8_decode_layout(ids.npu(), lengths, len(packed), page, stride)
    rows, compact, expected_lengths, table = _resolved_qsa_c8_layout(ids, len(packed), page, stride)
    assert layout is not None
    torch.testing.assert_close(lengths.cpu(), expected_lengths)
    torch.testing.assert_close(layout[1].cpu(), compact)
    planes = try_gather_qsa_c8_pages(packed, layout[0], table.size(1), 256, fmt)
    assert planes is not None
    padded = torch.nn.functional.pad(rows.clamp_min(0), (0, table.size(1) * page - rows.size(1)))
    selected = backing[1::2].flatten(0, 1)[padded.long()].view(-1, page, 544)
    for actual, target in zip(planes, _unpack_c8_pages(fmt, selected, 1, 256), strict=True):
        assert torch.equal(actual.view(torch.uint8).cpu(), target.view(torch.uint8))


@requires_a5
@pytest.mark.parametrize(("tokens", "heads"), [(1023, 1), (256, 4), (257, 4)])
def test_qsa_indexer_fp8_rounding(tokens, heads):
    # These shapes cover both sides of the 1024-row boundary and partial tiles.
    # 57 / (84 / 448) is exactly halfway between two E4M3 values.
    # Multiplying by the rounded reciprocal of 448 changes the tie to 0x79.
    x = torch.randn((tokens, heads, 128), dtype=torch.bfloat16, generator=torch.Generator().manual_seed(293))
    x[:2].zero_()
    x[0, 0, :2] = torch.tensor([84, 57])
    scales = x.float().abs().amax(dim=-1, keepdim=True) / 448.0
    scales.masked_fill_(scales == 0, 1.0)
    expected = (x.float() / scales).to(torch.float8_e4m3fn).view(torch.uint8)
    assert expected[0, 0, 1] == 0x7A

    codes, actual_scales = quantize_qsa_indexer_rows(x.npu())
    torch.testing.assert_close(actual_scales.cpu(), scales, rtol=0, atol=0)
    torch.testing.assert_close(codes.view(torch.uint8).cpu(), expected, rtol=0, atol=0)


@requires_a5
@pytest.mark.parametrize(("heads", "hnd"), [(1, False), (1, True), (2, False), (2, True)])
def test_qsa_mxfp8_store_across_pages(heads, hnd):
    # Keep different K/V/scale page pitches and check untouched padding as well.
    rows = [torch.randint(1, 255, (4, heads, width), dtype=torch.uint8) for width in (256, 256, 8)]
    backing = [
        torch.zeros((2, size, heads, width), dtype=torch.uint8, device="npu")
        for size, width in ((129, 256), (130, 256), (131, 8))
    ]
    axes = (heads, 128) if hnd else (128, heads)
    caches = [x[:, :128].view(2, *axes, x.shape[-1]) for x in backing]
    key, value, scale = (row.npu() for row in rows)
    fp8 = torch.float8_e4m3fn
    slots = torch.tensor([127, -1, 256, 128], device="npu")
    args = key.view(fp8), value.view(fp8), scale, caches[0].view(fp8), caches[1].view(fp8), caches[2], slots
    store_qsa_mxfp8_kv(*args)
    for cache, row in zip(backing, rows):
        expected = torch.zeros(cache.shape, dtype=torch.uint8)
        view = expected[:, :128].view(2, *axes, row.shape[-1])
        tokens = view.transpose(1, 2) if hnd else view
        tokens[0, 127], tokens[1, 0] = row[0], row[3]
        assert torch.equal(cache.cpu(), expected)

    if heads == 2 and not hnd:
        # Native HiSparse shares the slab. Refresh V scales even across an invalid slot.
        channels = torch.randint(1, 255, (heads, 256), dtype=torch.uint8)
        arena = torch.zeros((4, 2, heads, 256, 2), dtype=torch.uint8, device="npu")
        store_qsa_mxfp8_kv(*args, v_scale=channels.flatten().npu(), v_scale_cache=arena[::2].view(torch.float8_e8m0fnu))
        assert torch.equal(arena[::2].cpu(), channels[..., None].expand_as(arena[::2]))
        assert not arena[1::2].any()


@torch.inference_mode()
def test_qsa_compress_strided_metadata() -> None:
    # Interleave invalid metadata with two complete groups from one request.
    logical = torch.arange(8).repeat_interleave(2).npu()[::2]
    keys = logical.bfloat16().view(8, 1, 1).repeat(1, 1, 128)
    positions = logical.view(8, 1, 1).expand(8, 1, 3)
    ring = torch.zeros((1, 4, 1, 128), dtype=torch.bfloat16, device="npu")
    table = torch.zeros((1, 1), dtype=torch.int32, device="npu")
    owners = torch.tensor([0, -1] * 8, dtype=torch.int32, device="npu")[::2]
    starts = torch.tensor([0, 0, 8, 0], dtype=torch.int32, device="npu")[::2]
    slots = torch.tensor([-1] * 6 + [1, -1] + [-1] * 6 + [2, -1], device="npu")[::2]
    result = qsa_compress_groups_with_ratio(keys, positions, ring, table, owners, starts, logical, slots, 4)
    assert result is not None
    pooled, first = result
    torch.testing.assert_close(first[-1].cpu(), torch.full((3,), 4, dtype=torch.int64))
    expected = torch.tensor([1.5, 5.5], dtype=torch.bfloat16).view(2, 1, 1)
    torch.testing.assert_close(pooled[3::4].cpu(), expected.expand(2, 1, 128), rtol=0, atol=0)


@requires_qsa_devices
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("write_kv", [False, True])
@torch.inference_mode()
def test_qsa_pack_supports_non_power_of_two_output_width(write_kv, stride) -> None:
    groups, ratio = 512, 4
    block_indices = torch.arange(groups, dtype=torch.int32).repeat(2, 1).npu()
    query_positions = torch.tensor([2048, 4094], dtype=torch.int64).repeat_interleave(stride).npu()[::stride]
    sequence_lengths = torch.tensor([4096, 4096], dtype=torch.int32).npu()
    token_to_req = torch.tensor([0, 1], dtype=torch.int32).repeat_interleave(stride).npu()[::stride]
    kv = {}
    if write_kv:
        key = torch.arange(256, dtype=torch.bfloat16, device="npu").reshape(2, 128)
        cache = torch.full((1, 3, 1, 128), -7, dtype=torch.bfloat16, device="npu")
        kv = dict(
            key=key,
            value=key + 16,
            key_cache=cache,
            value_cache=cache.clone(),
            slot_mapping=torch.tensor([0, 1], dtype=torch.int64, device="npu"),
        )

    actual = pack_qsa_group_indices_npu(
        block_indices,
        query_positions,
        sequence_lengths,
        token_to_req,
        token_topk=2048,
        compress_ratio=ratio,
        **kv,
    )

    expected = torch.full((2, groups + ratio - 1), -1, dtype=torch.int32)
    expected[0, :512] = torch.arange(512, dtype=torch.int32)
    expected[0, 512] = 2048
    expected[1, :512] = torch.arange(512, dtype=torch.int32)
    expected[1, 512:515] = torch.arange(4092, 4095, dtype=torch.int32)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    if write_kv:
        for name in ("key", "value"):
            expected_cache = torch.full((3, 128), -7, dtype=torch.bfloat16)
            expected_cache[:2].copy_(kv[name].cpu())
            torch.testing.assert_close(kv[name + "_cache"][0, :, 0].cpu(), expected_cache, rtol=0, atol=0)


@requires_a2_a3
@pytest.mark.parametrize("missing", ["key", "value", "key_cache", "value_cache", "slot_mapping"])
def test_qsa_pack_rejects_incomplete_kv_store(missing):
    groups = torch.arange(512, dtype=torch.int32, device="npu")[None, :]
    positions = torch.tensor([2048], dtype=torch.int64, device="npu")
    lengths = torch.tensor([2049], dtype=torch.int32, device="npu")
    requests = torch.zeros(1, dtype=torch.int32, device="npu")
    key = torch.ones((1, 128), dtype=torch.bfloat16, device="npu")
    key_cache = torch.full((1, 2, 1, 128), -7, dtype=torch.bfloat16, device="npu")
    value_cache = key_cache.clone()
    out = torch.full((1, 515), -9, dtype=torch.int32, device="npu")
    snapshots = [tensor.clone() for tensor in (out, key_cache, value_cache)]
    kv = dict(
        key=key,
        value=key,
        key_cache=key_cache,
        value_cache=value_cache,
        slot_mapping=torch.zeros(1, dtype=torch.int64, device="npu"),
    )
    kv[missing] = None
    with pytest.raises(ValueError, match="both caches and slot_mapping together"):
        pack_qsa_group_indices_npu(groups, positions, lengths, requests, 4, 2048, out=out, **kv)
    for actual, before in zip((out, key_cache, value_cache), snapshots):
        torch.testing.assert_close(actual, before, rtol=0, atol=0)


def _reference_attention(query, rows, indices):
    """Independent FP32 attention over valid KV rows, including duplicates."""
    expected = torch.zeros_like(query, dtype=torch.float32, device="cpu")
    for row, ids in enumerate(indices.cpu()):
        valid = ids[ids >= 0].long()
        if valid.numel():
            k, v = rows[valid].float().transpose(0, 1).chunk(2, dim=-1)
            expected[row] = torch.nn.functional.scaled_dot_product_attention(
                query[row, :, None].cpu().float(), k, v, enable_gqa=True
            ).squeeze(1)
    return expected


@requires_qsa_devices
@pytest.mark.usefixtures("resolver")
@torch.inference_mode()
def test_qsa_decode_across_residency_changes():
    """The same request loses its page, then returns on a different device block."""
    from vllm.v1.hisparse.runtime import update_hisparse_residency

    page, dim, groups = GBSA_PAGE_SIZE, 256, 512
    generator = torch.Generator().manual_seed(23997)
    # Blocks 1 and 2 are resident destinations. The hot buffer must fit all 2,051 lanes.
    width = groups * GBSA_COMPRESS_RATIO + GBSA_RESIDUAL_TOKENS
    hot_table = torch.arange(3, 3 + math.ceil(width / page), dtype=torch.int32)[None]
    hot_rows = hot_table.numel() * page
    states = torch.zeros(1, dtype=torch.int32, device="npu")
    residency = torch.zeros((1, 1, 1), dtype=torch.int32, device="npu")
    host = torch.randn(2, page, 2 * dim, dtype=torch.bfloat16, generator=generator)
    packed = torch.empty((3 + hot_table.numel(), page, 2 * dim), dtype=host.dtype, device="npu")
    # One complete group followed by a distant tail slot, and one empty query.
    selected = torch.full((2, groups + GBSA_RESIDUAL_TOKENS), -1, dtype=torch.int32, device="npu")
    selected[0, 0], selected[0, -GBSA_RESIDUAL_TOKENS] = 0, 4
    logical = _expand_decode_indices(selected)
    query = torch.randn(2, 6, dim, dtype=host.dtype, generator=generator).npu()
    output = torch.empty_like(query)
    reference = _reference_attention(query, host[1].view(page, 1, 2 * dim), logical)
    metadata = SimpleNamespace(
        num_actual_tokens=2,
        num_decode_tokens=2,
        hisparse_for_capture=False,
        block_size=page,
        req_id_per_token=torch.zeros(2, dtype=torch.int32, device="npu"),
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32, device="npu"),
        slot_mapping=states,
    )
    cache = Mock(block_table=residency[0])
    cache.runtime.request_state_indices = states
    cache.write_target.return_value = packed, states[:0], 0
    group = Mock(logical_topk_indices=torch.empty_like(logical))
    group.physical_kv_cache.return_value = packed
    layer = SimpleNamespace(
        index_group=group,
        hisparse_cache=cache,
        indexer=SimpleNamespace(token_topk=groups * GBSA_COMPRESS_RATIO),
        num_kv_heads=1,
    )
    resolve = cache.swap_in if vllm_version_is("0.35.0") else cache.resolve_residency
    for block, resident in ((1, True), (0, False), (2, True)):
        update = SimpleNamespace(pages=[0], block_ids=([block],))
        update_hisparse_residency(residency, {"r": update}, ["r"], states)
        cache.all_context_pages_resident = cache.all_context_pages_on_device = resident
        packed.fill_(float("nan"))
        if resident:
            packed[block].copy_(host[1])

        plan, ids = run_resolver(
            logical.cpu(),
            hot_table,
            metadata.req_id_per_token.cpu(),
            states.cpu(),
            torch.tensor([[1]], dtype=torch.int32),
            cache.block_table.cpu(),
            torch.full((1, hot_rows), -1, dtype=torch.int32),
            torch.arange(hot_rows, dtype=torch.int16)[None],
            block=page,
            union_rows=hot_rows,
            host_rows=2 * page,
            attention_capacity=packed.size(0) * page,
        )
        _, counts, src, dst, swaps, *_ = plan
        assert counts.tolist() == [5, 0]
        assert (ids[0, :5] >= 0).all() and (ids[0, 5:] == -1).all() and (ids[1] == -1).all()
        assert swaps.sum().item() == (0 if resident else 5)
        if not resident:
            packed.flatten(0, 1)[dst[0, :5].long()] = host.flatten(0, 1)[src[0, :5].cpu().long()].npu()

        resolve.reset_mock()
        resolve.return_value = ids
        run_qsa_hisparse(layer, metadata, None, selected, query, query, query, output)
        torch.testing.assert_close(resolve.call_args.kwargs["logical_topk_indices"], logical)
        torch.testing.assert_close(output.cpu().float(), reference, atol=0.008, rtol=0.015)


@pytest.mark.parametrize("num_kv_heads", [1, 2])
@torch.inference_mode()
def test_qsa_resolved_attention_replays_changed_rows(num_kv_heads: int) -> None:
    page = GBSA_PAGE_SIZE
    width = 2048 + GBSA_RESIDUAL_TOKENS
    dim = 256
    generator = torch.Generator().manual_seed(23997)
    cache = torch.randn(2, page + 1, num_kv_heads, 2 * dim, dtype=torch.bfloat16, generator=generator)
    cache[0, 0] = float("nan")  # The reserved row cannot be used as padding.
    packed = cache.flatten(2).npu()[:, :page]
    query = torch.randn(2, num_kv_heads * 6, dim, dtype=torch.bfloat16, generator=generator)
    q = query.npu()
    output = torch.empty_like(q)
    physical = torch.full((2, width), -1, device="npu", dtype=torch.int32)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        _attend_resolved_rows(q, packed, physical, num_kv_heads, output)

    # Exercise a page gap, duplicates, an empty request and a full selection.
    short = torch.full((2, width), -1, dtype=torch.int32)
    short[0, :5] = torch.tensor([page + 1, 2, page + 1, 4, page + 2])
    full = torch.full_like(short, -1)
    full[0, 0] = 1
    full[1] = torch.arange(width) % page + page + 1
    rows = cache.flatten(0, 1)
    for ids in (short, full):
        physical.copy_(ids)
        graph.replay()
        expected = _reference_attention(query, rows, ids)
        torch.testing.assert_close(output.cpu().float(), expected, atol=0.008, rtol=0.015)


@requires_a2_a3
@torch.inference_mode()
def test_qsa_gbsa_preparation_ragged_noncontiguous_table() -> None:
    compact = torch.tensor(
        [[0, 2, -1, 4, -1, -1, -1, -1, 16, 17, 18], [0, 1, 2, 3, 4, 5, 6, 7, -1, -1, -1]],
        dtype=torch.int32,
        device="npu",
    )
    positions = torch.tensor([18, 31], dtype=torch.int64, device="npu")
    lengths = torch.tensor([19, 32], dtype=torch.int32, device="npu")
    token_to_req = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    table_storage = torch.arange(24, dtype=torch.int32, device="npu").reshape(2, 12)
    block_table = table_storage[:, ::2]

    sparse, counts, visible, cu_query, row_table = prepare_qsa_gbsa_inputs(
        compact, positions, lengths, token_to_req, block_table, num_kv_heads=2
    )

    sparse_cpu = sparse.cpu()
    for head in range(2):
        torch.testing.assert_close(sparse_cpu[head, 0, :2], torch.tensor([0, 2], dtype=torch.int32), rtol=0, atol=0)
        torch.testing.assert_close(sparse_cpu[head, 1, :8], torch.arange(8, dtype=torch.int32), rtol=0, atol=0)
    torch.testing.assert_close(counts.cpu(), torch.tensor([[2, 8], [2, 8]], dtype=torch.int32), rtol=0, atol=0)
    torch.testing.assert_close(visible.cpu(), torch.tensor([19, 32], dtype=torch.int32), rtol=0, atol=0)
    torch.testing.assert_close(cu_query.cpu(), torch.tensor([0, 1, 2], dtype=torch.int64), rtol=0, atol=0)
    torch.testing.assert_close(row_table.cpu(), block_table.cpu(), rtol=0, atol=0)


GBSA_ROWS = 2
GBSA_NUM_Q_HEADS = 4
GBSA_NUM_KV_HEADS = 2
GBSA_HEAD_DIM = 128
GBSA_BF16_ATOL = 2**-6
GBSA_BF16_RTOL = 2**-6
GBSA_BF16_MAX_ABS_ERROR = 1.0
GBSA_REQUIRED_PASS_RATE = 0.99
GbsaCase = tuple[
    Callable[[], torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]


def _compact_gbsa_indices(seq_lens_values: tuple[int, int]) -> torch.Tensor:
    groups = torch.tensor([[0, 1], [0, 1]], dtype=torch.int32, device="npu")
    residual_slots = torch.full((GBSA_ROWS, 3), -1, dtype=torch.int32, device="npu")
    for row, length in enumerate(seq_lens_values):
        tail_start = length // 4 * 4
        tail_count = length - tail_start
        if tail_count:
            residual_slots[row, :tail_count] = torch.arange(tail_start, length, dtype=torch.int32, device="npu")
    return torch.cat((groups, residual_slots), dim=1)


def _gbsa_reference(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    seq_lens: torch.Tensor,
) -> torch.Tensor:
    rows = []
    for row in range(query.shape[0]):
        request = int(token_to_req[row])
        length = int(seq_lens[request])
        tokens = torch.arange(length, device=query.device)
        pages = block_table[request, tokens // GBSA_PAGE_SIZE].long()
        offsets = tokens % GBSA_PAGE_SIZE
        keys = key_cache[pages, offsets].float().repeat_interleave(2, dim=1)
        values = value_cache[pages, offsets].float().repeat_interleave(2, dim=1)
        scores = torch.einsum("hd,shd->hs", query[row].float(), keys)
        probabilities = (scores / math.sqrt(GBSA_HEAD_DIM)).softmax(-1)
        rows.append(torch.einsum("hs,shd->hd", probabilities, values))
    return torch.stack(rows)


def _make_gbsa_case(seq_lens_values: tuple[int, int] = (9, 11)) -> GbsaCase:
    torch.manual_seed(20261009)
    query = torch.randn((GBSA_ROWS, GBSA_NUM_Q_HEADS, GBSA_HEAD_DIM), dtype=torch.bfloat16, device="npu")
    key_cache = torch.randn((4, GBSA_PAGE_SIZE, GBSA_NUM_KV_HEADS, GBSA_HEAD_DIM), dtype=torch.bfloat16, device="npu")
    value_cache = torch.randn_like(key_cache)
    compact_indices = _compact_gbsa_indices(seq_lens_values)
    block_table = torch.tensor([[2], [3]], dtype=torch.int32, device="npu")
    token_to_req = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    seq_lens = torch.tensor(seq_lens_values, dtype=torch.int32, device="npu")
    logical_positions = seq_lens - 1
    output = torch.empty_like(query)

    def call() -> torch.Tensor:
        return qsa_gbsa_attention(
            query,
            key_cache,
            value_cache,
            compact_indices,
            block_table,
            token_to_req,
            logical_positions,
            seq_lens,
            output,
        )

    return call, query, key_cache, value_cache, block_table, token_to_req, seq_lens


def _expected_gbsa(case: GbsaCase) -> torch.Tensor:
    _, query, key_cache, value_cache, block_table, token_to_req, seq_lens = case
    return _gbsa_reference(query, key_cache, value_cache, block_table, token_to_req, seq_lens)


def _assert_gbsa_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    error = (actual.cpu().double() - expected.cpu().double()).abs()
    assert torch.isfinite(error).all()
    passing = error <= GBSA_BF16_ATOL + GBSA_BF16_RTOL * expected.cpu().double().abs()
    pass_rate = passing.double().mean().item()
    max_abs_error = error.max().item()
    assert pass_rate >= GBSA_REQUIRED_PASS_RATE, (
        f"GBSA BF16 mixed-tolerance pass rate {pass_rate:.2%} is below {GBSA_REQUIRED_PASS_RATE:.2%}; "
        f"max absolute error: {max_abs_error:.6f}"
    )
    assert max_abs_error <= GBSA_BF16_MAX_ABS_ERROR, (
        f"GBSA BF16 max absolute error {max_abs_error:.6f} exceeds {GBSA_BF16_MAX_ABS_ERROR}"
    )


@pytest.mark.parametrize("execution", ("eager", "compile"))
@pytest.mark.parametrize(
    "seq_lens_values",
    (
        pytest.param((1, 1), id="minimum-length"),
        pytest.param((9, 11), id="within-page"),
    ),
)
@torch.no_grad()
def test_qwen4_exp_gbsa_matches_dense_reference(execution: str, seq_lens_values: tuple[int, int]) -> None:
    case = _make_gbsa_case(seq_lens_values)
    call = case[0]
    expected = _expected_gbsa(case)
    if execution == "compile":
        call = torch.compile(call, backend="npugraph_ex", fullgraph=True, dynamic=False)

    actual = call().clone()
    torch.npu.synchronize()

    _assert_gbsa_close(actual, expected)


@torch.no_grad()
def test_qwen4_exp_gbsa_npugraph_replays_updated_input() -> None:
    case = _make_gbsa_case()
    call, query, *_ = case
    call()
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        captured_output = call()

    graph.replay()
    torch.npu.synchronize()
    _assert_gbsa_close(captured_output, _expected_gbsa(case))

    query.mul_(0.5)
    expected_replay = _expected_gbsa(case)
    graph.replay()
    torch.npu.synchronize()
    _assert_gbsa_close(captured_output, expected_replay)


@pytest.mark.parametrize("packed", [False, True])
@torch.inference_mode()
def test_qsa_gbsa_preparation_reuses_saved_mtp_tail(packed: bool) -> None:
    # One query per request. Live lengths advance while the saved selection stays fixed.
    groups = torch.arange(512, dtype=torch.int32)
    compact = torch.cat((groups, torch.tensor([2048, 2049, -1], dtype=torch.int32))).repeat(3, 1).npu()
    lengths = torch.tensor([2050, 2051, 2052], dtype=torch.int32, device="npu")
    token_to_req = torch.arange(3, dtype=torch.int32, device="npu")
    table = torch.arange(51, dtype=torch.int32).reshape(3, 17)
    block_table = table.npu()
    offsets = torch.arange(4, dtype=torch.int64, device="npu") if packed else None

    sparse, counts, visible, cu_query, row_table = prepare_qsa_gbsa_inputs(
        compact,
        lengths.long() - 1,
        lengths,
        token_to_req,
        block_table,
        num_kv_heads=1,
        query_start_loc=offsets,
        saved_row_lengths=packed,
    )

    torch.testing.assert_close(sparse[0].cpu(), groups.expand(3, -1))
    assert counts.tolist() == [[512, 512, 512]]
    assert visible.tolist() == [2050, 2050, 2050]
    assert lengths.tolist() == [2050, 2051, 2052]
    assert cu_query.tolist() == [0, 1, 2, 3]
    torch.testing.assert_close(row_table.cpu(), table)
    if packed:
        assert cu_query is offsets and row_table is block_table


@requires_qsa_devices
@torch.inference_mode()
def test_qsa_mrope_replay_reads_updated_rows_after_a_larger_batch():
    generator = torch.Generator().manual_seed(27801)
    cache = torch.randn(64, 64, dtype=torch.bfloat16, generator=generator).npu()
    rotary = torch.nn.Module()
    rotary.cos_sin_cache = cache
    rotary.head_size = 256
    rotary.rotary_dim = 64
    rotary.mrope_interleaved = True
    rotary.is_neox_style = True
    rotary.mrope_section = [11, 11, 10]
    layer = SimpleNamespace(layer_name="qsa", rotary_emb=rotary, q_norm=SimpleNamespace(weight=cache[0]))
    adapter = Qwen4ExpPreparedInputAdapter([layer], max_num_tokens=16)
    query = torch.randn(4, 16 * 256, dtype=cache.dtype, generator=generator).npu()
    key = torch.randn(4, 2 * 256, dtype=cache.dtype, generator=generator).npu()
    positions = torch.zeros(3, 4, dtype=torch.long, device="npu")
    adapter.prepare_positions(positions, 4)
    address = layer.rotary_emb._prepared_cos_sin.data_ptr()
    layer.rotary_emb(positions, query.clone(), key.clone())
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = layer.rotary_emb(positions, query.clone(), key.clone())

    # Overwrite all three axes, then repack the shorter batch at the captured address.
    adapter.prepare_positions(torch.arange(48, device="npu").view(3, 16), 16)
    assert layer.rotary_emb._prepared_cos_sin.data_ptr() == address
    positions.copy_(torch.arange(12, device="npu").view(3, 4) + 1)
    adapter.prepare_positions(positions, 4)
    graph.replay()
    cos, sin = cache[positions].chunk(2, dim=-1)
    expected = triton_mrope(
        query.clone(), key.clone(), cos.contiguous(), sin.contiguous(), rotary.mrope_section, 256, 64, True, True
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@requires_a5
@pytest.mark.parametrize("query_width", [1, 3])
@torch.inference_mode()
def test_qsa_request_page_table_graph_replay(query_width):
    from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
    from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
    from vllm_ascend.models.qwen4_exp.qsa import AscendQSAImpl, AscendQSAMetadataBuilder, qsa_metadata_build_scope

    rows = 3 * query_width
    query = torch.randn(rows, 12, 256, dtype=torch.bfloat16, device="npu")
    key = torch.randn(9, 128, 1, 256, dtype=query.dtype, device="npu")
    value = torch.randn_like(key)
    output = torch.empty_like(query)
    pages = torch.arange(9, dtype=torch.int32, device="npu").reshape(3, 3)
    offsets = pages.new_empty(4)
    raw = SimpleNamespace(
        token_to_req=pages.new_empty(rows), logical_positions=pages.new_empty(rows), seq_lens=pages.new_empty(3)
    )
    layer = SimpleNamespace(
        kv_cache=(key, value),
        num_heads=12,
        num_kv_heads=1,
        head_dim=256,
        indexer=SimpleNamespace(token_topk=2048, compress_ratio=4),
        topk_indices_buffer=torch.arange(515, dtype=torch.int32, device="npu").repeat(rows, 1),
    )
    builder = AscendQSAMetadataBuilder.__new__(AscendQSAMetadataBuilder)
    builder.vllm_config = SimpleNamespace(attention_config=SimpleNamespace(hisparse_config=None))
    builder.kv_cache_spec = FullAttentionSpec(
        block_size=key.shape[1], num_kv_heads=key.shape[2], head_size=key.shape[3], dtype=key.dtype
    )
    impl = AscendQSAImpl(12, 256, 256**-0.5, 1, "auto")
    adapter = Qwen4ExpPreparedInputAdapter([], max_num_tokens=rows)

    def prepare(counts, lengths, *, capture=False, eager=False):
        starts = torch.tensor([0, *torch.tensor(counts).cumsum(0).tolist()], dtype=torch.int32)
        offsets.copy_(starts)
        raw.seq_lens.copy_(torch.tensor(lengths))
        # Unmapped graph rows have no logical position in the indexer metadata.
        raw.token_to_req.copy_(
            torch.tensor(
                [i if length else 0 for i, (count, length) in enumerate(zip(counts, lengths)) for _ in range(count)]
            )
        )
        raw.logical_positions.copy_(
            torch.tensor(
                [p if length else -1 for count, length in zip(counts, lengths) for p in range(length - count, length)]
            )
        )
        # LI-v2 records the visible residual tokens in the final three slots.
        visible = raw.logical_positions.add(1)
        tail = visible[:, None] // 4 * 4 + torch.arange(3, device=visible.device)
        layer.topk_indices_buffer[:, -3:] = torch.where(tail < visible[:, None], tail, -1)
        common = AscendCommonAttentionMetadata(
            query_start_loc=offsets,
            query_start_loc_cpu=starts,
            seq_lens=raw.seq_lens,
            num_reqs=3,
            num_actual_tokens=rows,
            max_query_len=max(counts),
            max_seq_len=384,
            block_table_tensor=pages,
            slot_mapping=raw.token_to_req,
            is_prefilling=torch.zeros(3, dtype=torch.bool),
        )
        with qsa_metadata_build_scope(full_graph=not (capture or eager)):
            meta = builder.build_for_cudagraph_capture(common) if capture else builder.build(0, common)
        adapter._prepare_gbsa(layer, meta, raw, full_graph=not (capture or eager), prepared_this_step={})
        return meta

    def dispatch(meta):
        return impl._dispatch_qsa(
            layer, query, layer.kv_cache, meta, output, raw.token_to_req, raw.logical_positions, raw.seq_lens
        )

    uniform = [query_width] * 3
    captured = prepare(uniform, uniform, capture=True)
    dispatch(captured)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        dispatch(captured)

    def reference():
        return qsa_gbsa_attention(
            query,
            key,
            value,
            layer.topk_indices_buffer,
            pages,
            raw.token_to_req,
            raw.logical_positions,
            raw.seq_lens,
            torch.empty_like(query),
        )

    for step, lengths in enumerate(([153, 201, 279], [259, 131, 0]), 1):
        pages.copy_(torch.arange(9, dtype=torch.int32).roll(step).reshape(3, 3))
        query.copy_(torch.randn_like(query))
        replay = prepare(uniform, lengths)
        assert replay.qsa_request_cu_q.data_ptr() == captured.qsa_request_cu_q.data_ptr()
        assert replay.qsa_gbsa_metadata.data_ptr() == captured.qsa_gbsa_metadata.data_ptr()
        expected = reference()
        graph.replay()
        live_rows = query_width * sum(bool(length) for length in lengths)
        torch.testing.assert_close(output[:live_rows], expected[:live_rows], rtol=0, atol=0)
        if all(lengths):
            torch.testing.assert_close(dispatch(prepare(uniform, lengths, eager=True)), expected, rtol=0, atol=0)

    if query_width == 3:
        # Eager dispatch uses the actual request boundaries, including uneven draft widths.
        meta = prepare([2, 4, 3], [199, 267, 130], eager=True)
        torch.testing.assert_close(dispatch(meta), reference(), rtol=0, atol=0)


@requires_a3
@torch.inference_mode()
def test_qsa_bf16_indexer_remaps_strided_pages_on_replay():
    generator = torch.Generator().manual_seed(23997)
    keys = torch.randn(23, 2048, 1, 128, generator=generator, dtype=torch.bfloat16).npu()[:, :160]
    query = torch.randn(3, 4, 128, generator=generator, dtype=torch.bfloat16).npu()
    table = torch.stack((torch.arange(7), torch.arange(7, 14), torch.full((7,), -1))).to("npu", torch.int32)
    metadata = SimpleNamespace(
        seq_lens=torch.tensor([4093, 4130, 0], dtype=torch.int32, device="npu"),
        query_start_loc=torch.tensor([0, 1, 2, 3], dtype=torch.int32, device="npu"),
        logical_positions=torch.tensor([4092, 4129, -1], dtype=torch.int64, device="npu"),
        token_to_req=torch.arange(3, dtype=torch.int32, device="npu"),
        block_table=table,
        num_actual_tokens=3,
    )

    def select(cache, out=None, tables=None):
        return qsa_select_paged_tokens_lightning_v2(
            query, cache, metadata, 2048, GBSA_COMPRESS_RATIO, out, hisparse_page_tables=tables
        )

    expected = select(keys.contiguous())
    # A page pitch of 161 rows cannot be split into aligned kernel pages.
    unaligned = torch.empty((23, 161, 1, 128), device="npu", dtype=keys.dtype)[:, :160]
    unaligned.copy_(keys)
    torch.testing.assert_close(select(unaligned, tables={}).cpu(), expected.cpu(), rtol=0, atol=0)
    # Capture two layers with the same page geometry and independent keys.
    other_layer = torch.empty_strided(keys.shape, keys.stride(), dtype=keys.dtype, device=keys.device)
    other_layer.copy_(-keys)
    result = select(keys, tables={})
    torch.testing.assert_close(result.cpu(), expected.cpu(), rtol=0, atol=0)
    other_result = torch.empty_like(result)
    tables: dict[tuple[object, ...], torch.Tensor] = {}
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        select(keys, result, tables)
        select(other_layer, other_result, tables)
    assert len(tables) == 1
    table[:2].copy_(table[:2].flip(1))
    keys[4].mul_(-1)
    graph.replay()
    for actual, layer in ((result, keys), (other_result, other_layer)):
        torch.testing.assert_close(actual.cpu(), select(layer.contiguous()).cpu(), rtol=0, atol=0)
    assert torch.all(result[2].cpu() == -1)


@requires_qsa_devices
@pytest.mark.parametrize("selection_stride", [515, 2051])
@torch.inference_mode()
def test_qsa_decode_indices_replay(selection_stride):
    groups = 512
    width = groups * GBSA_COMPRESS_RATIO + GBSA_RESIDUAL_TOKENS
    compact = torch.full((2, selection_stride), -1, dtype=torch.int32, device="npu")[:, : groups + GBSA_RESIDUAL_TOKENS]
    # Guard the next row against writes past the last residual slot.
    expanded = torch.full((3, width), -7, dtype=torch.int32, device="npu")
    expand_qsa_decode_indices(compact, expanded[:-1], GBSA_COMPRESS_RATIO)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        expand_qsa_decode_indices(compact, expanded[:-1], GBSA_COMPRESS_RATIO)

    compact[0, :groups] = torch.arange(groups, dtype=torch.int32, device="npu")
    compact[1, 0] = 0
    compact[1, groups:] = torch.tensor([4, 5, 6], dtype=torch.int32, device="npu")
    graph.replay()
    assert torch.equal(expanded[:-1], _expand_decode_indices(compact))
    assert torch.all(expanded[-1] == -7)


# Keep reference values independent of the kernel's packing and launch helpers.
ASCEND_MAX_CORE_DIM = 65535
MX_CHANNELS_PER_SCALE = 32
MX_CHANNELS_PER_SCALE_PAIR = 2 * MX_CHANNELS_PER_SCALE
E8M0_BIAS = 127


@requires_a5
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("tokens", [1, 1023, 1024, 1025])
def test_mxfp4_four_head_pack_matches_independent_heads(tokens, dtype):
    heads, dim = 4, 128
    x = torch.randn(tokens, heads, dim, dtype=dtype, generator=torch.Generator().manual_seed(293))
    x[:, 0].zero_()
    x[:, 1, 0] = torch.finfo(dtype).max
    x = x.npu()
    # Keep the reference per-head and check that the actual launch packs a full token.
    expected, expected_scales = quantize_qsa_mxfp4(x.flatten(0, 1))
    with patch.object(_pack_dynamic_qk, "run", wraps=_pack_dynamic_qk.run) as launch:
        packed, scales = quantize_qsa_mxfp4(x)
    assert launch.call_args.args[-2:] == (tokens, heads * dim)
    assert torch.equal(packed.cpu(), expected.unflatten(0, (tokens, heads)).cpu())
    assert torch.equal(
        scales.view(torch.uint8).cpu(), expected_scales.view(torch.uint8).unflatten(0, (tokens, heads)).cpu()
    )


@requires_a5
@pytest.mark.parametrize("rows", [ASCEND_MAX_CORE_DIM, ASCEND_MAX_CORE_DIM + 1, ASCEND_MAX_CORE_DIM + 2])
def test_mxfp4_qk_grid_boundary(rows):
    dtype = torch.float16 if rows == ASCEND_MAX_CORE_DIM else torch.bfloat16
    x = torch.ones((rows, 1, 192), dtype=dtype)
    # A finite FP16 maximum overflows during FA3 normalization. Its scale must still be 2**14.
    x[0].fill_(torch.finfo(torch.float16).max)
    # With amax=1.875, FA3 selects scale 0.5. Halfway values round away from zero.
    x[-1, 0, :4] = torch.tensor([1.875, 0.125, -0.625, 1.25])
    packed, scales = quantize_qsa_mxfp4(x.npu())
    expected = torch.full(packed.shape, 0x66, dtype=torch.uint8)
    expected[-1, 0, : MX_CHANNELS_PER_SCALE // 2] = 0x44
    expected[-1, 0, :2] = torch.tensor([0x16, 0x5B], dtype=torch.uint8)
    expected_scales = torch.full(scales.shape, E8M0_BIAS - 2, dtype=torch.uint8)
    expected_scales[0] = E8M0_BIAS + 14
    expected_scales[-1, 0, 0, 0] = E8M0_BIAS - 1
    assert torch.equal(packed.cpu(), expected)
    assert torch.equal(scales.view(torch.uint8).cpu(), expected_scales)


@requires_a5
@pytest.mark.parametrize("dim,hnd", [(192, False), (256, True)])
def test_mxfp4_kv_grid_stride(dim, hnd):
    # Of 65,536 logical tasks, only the final two valid rows straddling a page boundary should be stored.
    heads = 4
    tokens = (ASCEND_MAX_CORE_DIM + 1) // heads
    # The projection retains an extra graph-padding row beyond the live slot map.
    key = torch.ones((tokens + 1, heads, dim), dtype=torch.bfloat16, device="npu")
    inv = torch.exp2(torch.arange(heads * dim).reshape(heads, dim) % 5 - 2)
    midpoint = torch.tensor([0.25, -0.75, 1.25, -1.75, 2.5, -3.5, 5.0, -8.0])
    value = (midpoint.repeat(dim // midpoint.numel()) / inv).bfloat16().npu().expand_as(key)
    slots = torch.full((tokens, 2), -1, dtype=torch.int64)
    slots[-3:, 0] = torch.tensor([GBSA_PAGE_SIZE - 1, 2 * GBSA_PAGE_SIZE, GBSA_PAGE_SIZE])
    axes = (heads, GBSA_PAGE_SIZE) if hnd else (GBSA_PAGE_SIZE, heads)
    widths = (dim // 2, dim // 2, dim // MX_CHANNELS_PER_SCALE)
    backing = [torch.zeros((2, *axes, w, 2), dtype=torch.uint8, device="npu") for w in widths]
    k_cache, v_cache, k_scale = (x[..., 0] for x in backing)
    store_qsa_mxfp4_kv(key, value, inv.npu(), k_cache, v_cache, k_scale, slots.npu()[:, 0], is_hnd=hnd)
    packed_v = torch.tensor([0xA1, 0xC3, 0xE5, 0xF7], dtype=torch.uint8).repeat(dim // midpoint.numel())
    for data, code in zip(backing, (0x66, packed_v, E8M0_BIAS - 2)):
        expected = torch.zeros(data.shape, dtype=torch.uint8)
        rows = expected.transpose(1, 2) if hnd else expected
        rows[0, -1, ..., 0] = rows[1, 0, ..., 0] = code
        assert torch.equal(data.cpu(), expected)


def _native_c4_decode_reference(dim: int) -> torch.Tensor:
    from vllm_ascend.ops.gbsa import (
        GBSAQuantMode,
        generic_block_sparse_attention,
        generic_block_sparse_attention_metadata,
    )

    # Hand-pack two contiguous pages in request order, independent of Triton and the reversed page table.
    def packed(shape, code):
        return torch.full(shape, code, dtype=torch.uint8, device="npu")

    def scale(shape, exponent):
        # E8M0 stores the power-of-two exponent with a bias of 127.
        return packed(shape, exponent + E8M0_BIAS).view(torch.float8_e8m0fnu)

    # E2M1 pairs (+4, +4) and (-4, -4) with an E8M0 exponent of -2 encode Q/K values of +/-1.
    q = packed((2, 12, dim // 2), 0x66)
    k = packed((2, GBSA_PAGE_SIZE, 1, dim // 2), 0xEE)
    k[0, 4] = k[1, 0] = 0x66
    # Unit-scale V pairs (+2, -1) and (-2, +1), low nibble first.
    v = packed(k.shape, 0xA4)
    v[0, 4] = v[1, 1:4] = 0x2C

    # Explicitly select group 1 for the fifth token. QSA uses implicit causal tails.
    groups = torch.tensor([[[0, 1], [0, -1]]], dtype=torch.int32, device="npu")
    counts = groups.new_tensor([[2, 1]])
    common = dict(
        cu_seqlens_q=torch.arange(3, dtype=torch.int64, device="npu"),
        seqused_kv=groups.new_tensor([5, 4]),
        quant_mode=GBSAQuantMode.FP4_E2M1_DYNAMIC_CX,
        softmax_precision=0,
        residual_block_mode=0,
    )
    metadata = generic_block_sparse_attention_metadata(
        groups, counts, 12, 1, dim, [1, 4], max_seqlen_q=1, max_seqlen_kv=GBSA_PAGE_SIZE, **common
    )
    result, _ = generic_block_sparse_attention(
        q,
        k,
        v,
        groups,
        counts,
        [1, 4],
        metadata=metadata,
        block_table=groups.new_tensor([[0], [1]]),
        q_dequant_scale=scale((2, 12, dim // MX_CHANNELS_PER_SCALE_PAIR, 2), -2),
        k_dequant_scale=scale((2, GBSA_PAGE_SIZE, 1, dim // MX_CHANNELS_PER_SCALE_PAIR, 2), -2),
        v_dequant_scale=scale((2, 2, 1, dim, 2), 0),
        attention_out_dtype=torch.bfloat16,
        softmax_scale=dim**-0.5,
        **common,
    )
    return result.cpu()


@requires_a5
@pytest.mark.parametrize("dim", [192, 256])
def test_c4_decode_gbsa(dim):
    import_module("vllm_ascend.vllm_ascend_C")

    # The only positive key on page 1 belongs to the incomplete group, so omitting the tail flips the answer.
    query = torch.ones(2, 12, dim, device="npu", dtype=torch.bfloat16)
    q, qs = quantize_qsa_mxfp4(query)
    keys = torch.full((2 * GBSA_PAGE_SIZE, 1, dim), -1, dtype=torch.bfloat16)
    target = torch.tensor([-2, 1], dtype=torch.bfloat16).repeat(dim // 2)
    values = (-target).expand_as(keys).clone()
    # Use the same positive peak on both pages. Page 0 puts it in a complete
    # group and page 1 in the tail, so both rows exercise comparable logits.
    keys[0] = 1
    tail = GBSA_PAGE_SIZE + 4
    keys[tail] = 1
    values[1:4, 0] = target  # Missing the peak on page 0 now flips the sign too.
    values[tail, 0] = target
    slots = torch.arange(len(keys), device="npu")
    ks = torch.empty(2, GBSA_PAGE_SIZE, 1, dim // MX_CHANNELS_PER_SCALE, dtype=torch.uint8, device="npu")
    vs = torch.full((2, 2, 1, dim, 2), E8M0_BIAS, dtype=torch.uint8, device="npu").view(torch.float8_e8m0fnu)
    lengths = torch.tensor([5, 4], device="npu")
    indices = torch.tensor([[0, 4, -1, -1], [0, -1, -1, -1]], device="npu", dtype=torch.int32)
    table = torch.tensor([[1], [0]], device="npu", dtype=torch.int32)
    expected_sign = torch.stack((target, -target)).sign()[:, None].expand_as(query)
    reference = _native_c4_decode_reference(dim)
    # Native mode 4 can rescale the markers. A wrong page or missing peak reverses their signs.
    assert torch.equal(reference.sign(), expected_sign)
    metadata = (indices, table, torch.arange(2, device="npu"), lengths - 1, lengths)
    k_scale = ks.view(torch.float8_e8m0fnu).unflatten(-1, (dim // MX_CHANNELS_PER_SCALE_PAIR, 2))
    # Separate K/V, interleaved K/V, and interleaved K/V with two padding rows.
    for pitch in (GBSA_PAGE_SIZE, 2 * GBSA_PAGE_SIZE, 2 * GBSA_PAGE_SIZE + 2):
        backing = torch.zeros(2, pitch, 1, dim // 2, dtype=torch.uint8, device="npu")
        k = backing[:, :GBSA_PAGE_SIZE]
        v = torch.empty_like(k) if pitch == GBSA_PAGE_SIZE else backing[:, GBSA_PAGE_SIZE : 2 * GBSA_PAGE_SIZE]
        extra = {}
        if dim == 256 and pitch > 2 * GBSA_PAGE_SIZE:
            # GBSA must recover the same output when the store restores the shared V scales.
            vs.view(torch.uint8).zero_()
            extra = dict(v_scale=ks.new_full((dim,), E8M0_BIAS), v_scale_cache=vs)
        store_qsa_mxfp4_kv(
            keys.npu(), values.npu(), torch.ones(dim, device="npu"), k, v, ks, slots, is_hnd=False, **extra
        )
        result = qsa_gbsa_attention(
            q, k, v, *metadata, torch.empty_like(query), q_scale=qs, k_scale=k_scale, v_scale=vs
        )
        torch.testing.assert_close(result.cpu(), reference, rtol=0, atol=0)


@requires_a5
@torch.inference_mode()
def test_c4_gbsa_preserves_full_topk_and_causal_tail():
    import_module("vllm_ascend.vllm_ascend_C")

    # Four queries in one request see 0, 1, 2, 3 residual tokens respectively.
    # With zero logits, V markers measure the contributions of the last complete
    # group and the tail relative to the first complete group, independent of scale.
    full, dim, heads = 2048, 256, 12
    groups = full // 4  # Each complete group consumes four tokens of the TopK budget.
    pages = full // GBSA_PAGE_SIZE + 1
    q = torch.zeros(4, heads, dim // 2, dtype=torch.uint8, device="npu")
    k = torch.zeros(pages, GBSA_PAGE_SIZE, 1, dim // 2, dtype=torch.uint8, device="npu")
    v = torch.zeros_like(k)
    values = v.view(-1, dim // 2)
    values[full - 4 : full, 0] = 0x02  # E2M1 pair (1, 0)
    values[full : full + 4, 0] = 0x20  # (0, 1), including the first invisible token
    values[:4, 1] = 0x02
    compact = torch.full((4, groups + 3), -1, dtype=torch.int32)
    compact[:, :groups] = torch.arange(groups)
    for i in range(4):
        compact[i, groups : groups + i] = torch.arange(full, full + i)

    def unit_scales(*shape):
        return torch.full(shape, E8M0_BIAS, device="npu", dtype=torch.uint8).view(torch.float8_e8m0fnu)

    out = (
        qsa_gbsa_attention(
            q,
            k,
            v,
            compact.npu(),
            torch.arange(pages, device="npu", dtype=torch.int32)[None, :],
            torch.zeros(4, device="npu", dtype=torch.int32),
            torch.arange(full - 1, full + 3, device="npu", dtype=torch.int32),
            torch.tensor([full + 3], device="npu", dtype=torch.int32),
            torch.empty(4, heads, dim, dtype=torch.bfloat16, device="npu"),
            query_start_loc=torch.tensor([0, 4], dtype=torch.int64, device="npu"),
            max_query_len=4,
            q_scale=unit_scales(4, heads, dim // MX_CHANNELS_PER_SCALE_PAIR, 2),
            k_scale=unit_scales(pages, GBSA_PAGE_SIZE, 1, dim // MX_CHANNELS_PER_SCALE_PAIR, 2),
            v_scale=unit_scales(pages, 2, 1, dim, 2),
        )
        .cpu()
        .float()
    )
    assert (out[..., 2] > 0).all()
    expected = torch.tensor([[4, i] for i in range(4)], dtype=torch.float32)
    # The ratio of two BF16 channels estimates a token count. Allow only a fraction of one token.
    token_count_atol = 0.05
    torch.testing.assert_close(
        out[..., :2] * 4 / out[..., 2:3], expected[:, None].expand(-1, heads, -1), atol=token_count_atol, rtol=0
    )


@requires_a5
@torch.inference_mode()
def test_qsa_mxfp4_topk_reads_strided_pages_and_group_scales():
    # The larger amax selects the next FA3 scale and produces two exact
    # FP4 midpoints. OCP with nearest-even gives the opposite Top1 results.
    # Only the final 64 rows have valid slots, including the winner of the second query.
    dim, states_per_page, compression = 128, 32, 4
    states = 2 * states_per_page
    length = states * compression
    rows = torch.zeros(ASCEND_MAX_CORE_DIM + 2, 1, dim, dtype=torch.bfloat16)
    keys = rows[-states:]
    second_pair = MX_CHANNELS_PER_SCALE_PAIR
    keys[7, 0, :3] = torch.tensor([1.25, 0.125, 1.875])
    keys[-1, 0, :2] = torch.tensor([1.0, 0.375])
    keys[-1, 0, second_pair : second_pair + 3] = torch.tensor([1.25, 0.125, 1.875])
    keys[7, 0, second_pair : second_pair + 2] = torch.tensor([1.0, 0.375])
    query = torch.zeros(2, 4, dim, dtype=torch.bfloat16)
    query[0, :, :2] = 1
    query[1, :, second_pair : second_pair + 2] = 1
    packet_bytes = dim // 2 + dim // MX_CHANNELS_PER_SCALE
    packet = torch.zeros(4, states_per_page, 1, packet_bytes, dtype=torch.uint8, device="npu")[::2]
    slots = torch.full((len(rows),), -1, dtype=torch.int64)
    slots[-states:] = (torch.arange(states) + states_per_page) % states
    store_quantized_indexer_rows(packet, slots.npu(), rows.npu())
    metadata = SimpleNamespace(
        seq_lens=torch.full((2,), length, dtype=torch.int32, device="npu"),
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32, device="npu"),
        logical_positions=torch.full((2,), length - 1, device="npu"),
        token_to_req=torch.tensor([0, 1], dtype=torch.int32, device="npu"),
        block_table=torch.tensor([[1, 0], [1, 0]], dtype=torch.int32, device="npu"),
        num_actual_tokens=2,
    )
    selected = qsa_select_paged_tokens_lightning_v2(
        query.npu(), packet, metadata, token_topk=compression, compress_ratio=compression
    )
    expected = torch.full((2, compression), -1, dtype=torch.int32)
    expected[:, 0] = torch.tensor([7, states - 1], dtype=torch.int32)
    torch.testing.assert_close(selected.cpu(), expected)


@torch.inference_mode()
def test_packed_used_q_replay_with_padding() -> None:
    indices = torch.full((128, 515), -1, device="npu", dtype=torch.int32)
    pos = torch.arange(128, device="npu", dtype=torch.int64)
    lengths = torch.full((32,), 131072, device="npu", dtype=torch.int32)
    owners = torch.arange(32, device="npu", dtype=torch.int32).repeat_interleave(4)
    table = torch.zeros(32, 1120, device="npu", dtype=torch.int32)
    offsets = torch.arange(0, 129, 4, device="npu", dtype=torch.int64)
    used = torch.empty_like(lengths)

    def run():
        prepare_qsa_gbsa_inputs(indices, pos, lengths, owners, table, 1, offsets, used_q_out=used)

    run()
    torch.testing.assert_close(used.cpu(), torch.full((32,), 4, dtype=torch.int32))
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run()
    # Exercise a zero-query request independently of KV clamping and restore both on replay.
    for span, limit in ((0, 4), (4, 1), (4, 4)):
        lengths[3] = limit
        offsets[1] = span
        used.fill_(-1)
        graph.replay()
        torch.testing.assert_close(used.cpu(), torch.minimum(offsets.cpu().diff().int(), lengths.cpu()))
