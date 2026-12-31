# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HiSparse residency resolver single-op accuracy tests on A2/A3 and A5.

The operator under test is the native ACLNN kernel registered by
csrc/attention/hisparse_resolve_residency
(torch.ops._C_ascend.hisparse_resolve_residency). The A2/A3 arch22 kernel and
the A5 SIMT kernel share one ABI, so both run against the same pure-torch CPU
reference of the resolution semantics. Transfer and gather behaviour is
covered by the Triton operator tests instead.
"""

from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

pytest.importorskip("torch_npu")

from vllm_ascend.device.device_config import get_ascend_device_type  # noqa: E402
from vllm_ascend.device.hardware import AscendDeviceType  # noqa: E402
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES  # noqa: E402
from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps, ResolverWorkspace  # noqa: E402
from vllm_ascend.hisparse.host_pool import allocate_mapped_host  # noqa: E402
from vllm_ascend.utils import bootstrap_custom_op_env  # noqa: E402

DEVICE_TYPE = get_ascend_device_type()
_STREAM_API = all(hasattr(torch, name) for name in ("Stream", "Event", "accelerator"))
_NPU_STREAM = _STREAM_API and hasattr(torch.npu, "Stream")
_NPU_GRAPH = _NPU_STREAM and all(hasattr(torch.npu, name) for name in ("NPUGraph", "graph"))
requires_npu_stream = pytest.mark.skipif(not _NPU_STREAM, reason="requires Ascend NPU streams")
requires_npu_graph = pytest.mark.skipif(not _NPU_GRAPH, reason="requires Ascend NPU graph capture")


def _a5_only(test):
    """Skip outside A5 and load the resolver extension before the test."""
    test = pytest.mark.skipif(DEVICE_TYPE != AscendDeviceType.A5, reason="The A5 resolver is a SIMT-only kernel")(test)
    return pytest.mark.usefixtures("resolver")(test)


def _arch22_only(test):
    """Skip outside A2/A3 and load the arch22 resolver extension before the test."""
    test = pytest.mark.skipif(
        DEVICE_TYPE not in (AscendDeviceType.A2, AscendDeviceType.A3),
        reason="The arch22 resolver kernel targets Ascend A2/A3",
    )(test)
    return pytest.mark.usefixtures("resolver")(test)


@pytest.fixture
def resolver():
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    if not hasattr(torch.ops._C_ascend, "hisparse_resolve_residency"):
        bootstrap_custom_op_env()
        try:
            import vllm_ascend.vllm_ascend_C  # type: ignore[import-not-found, import-untyped]  # noqa: F401
        except ImportError as error:
            pytest.skip(f"requires the compiled Ascend extension: {error}")
    if not hasattr(torch.ops._C_ascend, "hisparse_resolve_residency"):
        pytest.skip("rebuild the resolver extension")
    return torch.ops._C_ascend.hisparse_resolve_residency


def _resolve_op():
    return torch.ops._C_ascend.hisparse_resolve_residency


SEED = 45


def reference(topk, requests, states, source, resident, hot_table, dgi, lru, block, resident_null_block=0):
    """Pure-torch CPU golden model of the resolver semantics.

    Per request: resident tokens map through the resident block table,
    misses form a request union; LRU slots whose device-global index is
    in the union are protected, the oldest non-protected slots serve the
    misses in union order, and the LRU order rotates the evicted slots
    behind the hits. A resident page equal to ``resident_null_block`` is
    the null block the kernel treats as cold.
    """
    dgi = dgi.clone()
    lru = lru.clone()
    out = torch.full_like(topk, -1)
    counts = torch.zeros(len(topk), dtype=torch.int32)
    sh = torch.full_like(topk, -9)
    sd = torch.full_like(topk, -9)
    sc = torch.zeros(len(topk), dtype=torch.int32)
    stats = torch.zeros(2, dtype=torch.int64)
    for request in sorted(set(requests.tolist())):
        if request < 0:
            continue
        rows = [i for i, r in enumerate(requests.tolist()) if r == request]
        state = int(states[request])
        union = []
        references = []
        for row in rows:
            for col, token in enumerate(topk[row].tolist()):
                if token < 0:
                    continue
                page, offset = divmod(token, block)
                if page >= resident.shape[1]:
                    continue
                res = int(resident[state, page])
                if res >= 0 and res != resident_null_block:
                    out[row, col] = res * block + offset
                else:
                    host = int(source[request, page]) * block + offset
                    references.append((row, col, host))
                    if host not in union:
                        union.append(host)
                counts[row] += 1
        order = lru[state].tolist()
        hits = [slot for slot in order if int(dgi[state, slot]) in union]
        evict = [slot for slot in order if slot not in hits]
        mapping = {int(dgi[state, slot]): slot for slot in hits}
        misses: list[tuple[int, int]] = []
        for host in union:
            if host not in mapping:
                slot = evict[len(misses)]
                mapping[host] = slot
                dgi[state, slot] = host
                misses.append((host, slot))
        if union:
            lru[state] = torch.tensor(evict[len(misses) :] + evict[: len(misses)] + hits, dtype=lru.dtype)
        for row, col, host in references:
            slot = mapping[host]
            out[row, col] = int(hot_table[request, slot // block]) * block + slot % block
        for n, (host, slot) in enumerate(misses):
            row = rows[0] + n // topk.size(1)
            col = n % topk.size(1)
            sh[row, col] = host
            sd[row, col] = int(hot_table[request, slot // block]) * block + slot % block
            sc[row] += 1
        stats += torch.tensor([len(references) - len(misses), len(misses)])
    return out, counts, sh, sd, sc, dgi, lru, stats


@contextmanager
def _replay_graph(forward):
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        forward()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    try:
        yield graph, stream
    finally:
        torch.npu.synchronize()
        graph.reset()


def run_resolver(
    logical_cpu,
    hot_table_cpu,
    requests_cpu,
    states_cpu,
    source_cpu,
    resident_cpu,
    dgi_cpu,
    lru_cpu,
    *,
    block,
    union_rows,
    host_rows=64,
    attention_capacity=0,
    attention_block_stride=0,
    attention_output=False,
    resident_null_block=0,
    valid_rows_count=None,
    logical_pad=0,
    miss_mask_dtype=None,
    fill_sentinels=False,
    return_extra=False,
):
    device = torch.device("npu", torch.npu.current_device())
    tensors = [t.npu() for t in (hot_table_cpu, requests_cpu, states_cpu, source_cpu, resident_cpu)]
    hot_table, requests, states, source, resident = tensors
    rows, topk = logical_cpu.shape
    if logical_pad:
        padded = torch.full((rows, topk + logical_pad), -99, dtype=logical_cpu.dtype, device=device)
        padded[:, :topk].copy_(logical_cpu.to(device))
        logical = padded[:, :topk]
    else:
        logical = logical_cpu.npu()
    dgi = dgi_cpu.npu()
    lru = lru_cpu.npu()
    valid_rows = (
        torch.tensor([valid_rows_count], dtype=torch.int32, device=device) if valid_rows_count is not None else None
    )
    errors = torch.full((rows, 8), 7 if fill_sentinels else 0, dtype=torch.int32, device=device)
    output = torch.full_like(logical, 99) if fill_sentinels else torch.empty_like(logical)
    resolved = torch.full_like(logical, 99) if fill_sentinels else torch.empty_like(logical)
    counts = (
        torch.full((rows,), 99, dtype=torch.int32, device=device)
        if fill_sentinels
        else torch.empty(rows, dtype=torch.int32, device=device)
    )
    sh = torch.full_like(output, -9)
    sd = torch.full_like(output, -9)
    sc = torch.full_like(counts, 99) if fill_sentinels else torch.empty_like(counts)
    miss_mask = (
        torch.full((rows, topk), 3 if fill_sentinels else 0, dtype=miss_mask_dtype, device=device)
        if miss_mask_dtype is not None
        else None
    )
    stats_init = torch.tensor([10, 20] if fill_sentinels else [0, 0], dtype=torch.int64)
    stats = stats_init.to(device)
    attention = None
    if attention_capacity or attention_output:
        attention = torch.full_like(logical, 99) if fill_sentinels else torch.empty_like(logical)
    # The tiling stage requires attentionBlockStride >= hotBlockSize even
    # when no attention output is requested.
    if attention_block_stride < block:
        attention_block_stride = block
    _resolve_op()(
        logical,
        hot_table,
        requests,
        states,
        source,
        resident,
        valid_rows,
        dgi,
        lru,
        output,
        resolved,
        errors,
        attention,
        counts,
        sh,
        sd,
        sc,
        miss_mask,
        stats,
        host_rows,
        block,
        block,
        block,
        resident_null_block,
        attention_block_stride,
        union_rows,
        attention_capacity,
    )
    torch.npu.synchronize()
    actual = (output, counts, sh, sd, sc, dgi, lru, stats)
    if return_extra:
        return actual, attention, (resolved, errors, miss_mask, stats_init)
    return actual, attention


def assert_matches_reference(actual, expected, msg=""):
    for name, a, e in zip(
        ("indices", "counts", "swap_host", "swap_device", "swap_counts", "dgi", "lru", "stats"), actual, expected
    ):
        torch.testing.assert_close(a.cpu(), e, msg=f"{msg}{name}")


@_a5_only
@pytest.mark.e2e_coverage(
    arch="",
    feature="",
    parallel="",
    deploy="",
    hardware="A5",
    quantization="",
    graph_mode="eager",
)
def test_hisparse_resolve_residency_matches_torch_reference_mixed():
    """Two requests, two states, resident hits, LRU hits, misses, padding."""
    block = 4
    topk = torch.tensor(
        [
            [0, 4, 8, 12, -1, -1, -1, -1],
            [5, 9, 13, 12, -1, -1, -1, -1],
            [0, 1, -1, 2, -1, -1, -1, -1],
            [0, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.int32,
    )
    requests = torch.tensor([0, 0, 1, -1], dtype=torch.int32)
    states = torch.tensor([1, 0], dtype=torch.int32)
    source = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32)
    resident = torch.tensor([[0, 0, 0, 0], [5, 0, 0, 0]], dtype=torch.int32)
    hot_table = torch.tensor([[1, 2, 6, 7], [3, 4, 8, 9]], dtype=torch.int32)
    dgi = torch.cat(
        (
            torch.tensor([[20, -1, -1, -1, -1, -1, -1, -1], [8, 99, -1, -1, -1, -1, -1, -1]], dtype=torch.int32),
            torch.full((2, 8), -1, dtype=torch.int32),
        ),
        dim=1,
    )
    lru = torch.cat(
        (
            torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [3, 0, 5, 1, 7, 4, 2, 6]], dtype=torch.int16),
            torch.arange(8, 16, dtype=torch.int16)[None, :].expand(2, -1),
        ),
        dim=1,
    )
    expected = reference(topk, requests, states, source, resident, hot_table, dgi, lru, block)
    actual, _ = run_resolver(topk, hot_table, requests, states, source, resident, dgi, lru, block=block, union_rows=16)
    assert_matches_reference(actual, expected)


@_a5_only
@pytest.mark.e2e_coverage(
    arch="", feature="", parallel="", deploy="", hardware="A5", quantization="", graph_mode="eager"
)
def test_overlap_plan_keeps_duplicates_and_compacts_with_attention():
    device = torch.device("npu:0")
    device_kwargs = {"device": device, "dtype": torch.int32}
    topk = hot_slots = 2048
    resident_page = 700
    first = [0] * topk
    first[0] = first[13] = -1
    first[5] = 4
    # With two earlier holes, the Host groups straddle positions 31/32
    # and 1023/1024. The last duplicate also sets bitmap bit 63.
    first[33] = first[34] = first[2047] = 5
    first[1025] = first[1026] = 8
    second = [5, 8, -1, 0] + [-1] * (topk - 4)
    logical = torch.tensor([first, second, [5] * topk], **device_kwargs)
    hot_table = torch.arange(1, hot_slots // 4 + 1, dtype=torch.int32).unsqueeze(0).to(device)
    requests = torch.zeros(3, **device_kwargs)
    states = torch.zeros(1, **device_kwargs)
    source = torch.tensor([[1, 2, 3, 4]], **device_kwargs)
    resident = torch.tensor([[resident_page, 0, 0, 0]], **device_kwargs)
    valid_rows = torch.tensor([2], **device_kwargs)
    tags = torch.tensor([[8] + [-1] * (hot_slots - 1)], **device_kwargs)
    lru = torch.arange(hot_slots, dtype=torch.int16).unsqueeze(0).to(device)
    output = torch.empty_like(logical)
    plan = torch.full((3, topk + 8), 17, **device_kwargs)
    errors = torch.zeros((3, 8), **device_kwargs)
    attention = torch.empty_like(logical)

    def resolve_plan():
        _resolve_op().c8(
            logical,
            hot_table,
            requests,
            states,
            source,
            resident,
            valid_rows,
            tags,
            lru,
            output,
            plan,
            errors,
            attention,
            None,
            None,
            None,
            None,
            None,
            None,
            64,
            4,
            4,
            4,
            0,
            8,
            hot_slots,
            (resident_page + 1) * 8,
        )

    resolve_plan()
    expected_attention = torch.full((3, topk), -1, dtype=torch.int32)
    expected_plan = torch.full_like(expected_attention, -1)
    expected_attention[1, :3] = torch.tensor([9, 10, resident_page * 8], dtype=torch.int32)
    expected_plan[1, :2] = torch.tensor([-11, -14], dtype=torch.int32)
    expected_attention[0, :-2] = resident_page * 8
    positions = [31, 32, 1023, 1024, 2045]
    expected_attention[0, 4] = 8
    expected_attention[0, positions] = torch.tensor([9, 9, 10, 10, 9], dtype=torch.int32)
    expected_plan[0, positions] = torch.tensor([9, -11, 12, -14, -11], dtype=torch.int32)
    expected_bitmap = torch.zeros((3, 8), dtype=torch.int32)
    expected_bitmap[0, :2] = torch.tensor([-2147483645, -2147483647], dtype=torch.int32)
    expected_bitmap[1, 0] = 1
    torch.testing.assert_close(plan[:, topk:].cpu(), expected_bitmap)
    torch.testing.assert_close(attention.cpu(), expected_attention)
    torch.testing.assert_close(plan[:, :topk].cpu(), expected_plan)
    torch.testing.assert_close(errors.cpu(), torch.zeros_like(errors, device="cpu"))

    resolve_plan()
    torch.testing.assert_close(attention.cpu(), expected_attention)
    torch.testing.assert_close(plan[:, :topk].cpu(), torch.full_like(expected_plan, -1))
    torch.testing.assert_close(plan[:, topk:].cpu(), torch.zeros_like(expected_bitmap))


@_a5_only
@pytest.mark.e2e_coverage(
    arch="", feature="", parallel="", deploy="", hardware="A5", quantization="", graph_mode="eager"
)
def test_overlap_plan_requires_bitmap_and_preserves_device_row_zero():
    def rows(values):
        return torch.tensor([values], device="npu", dtype=torch.int32)

    # One Resident hit at physical row zero without a Host mapping, then
    # five misses spanning two Hot pages. The duplicate reads Host only.
    logical = rows([0, 4, 5, 6, 7, 8, 4, -1])
    hot_table = rows([1, 2])
    source = rows([0, 1, 2])
    resident = rows([0, -1, -1])
    tags = torch.full_like(logical, -1)
    lru = torch.arange(8, dtype=torch.int16).unsqueeze(0).npu()
    output = torch.empty_like(logical)
    plan = torch.empty((1, 16), device="npu", dtype=torch.int32)
    errors = torch.zeros_like(logical)
    attention = torch.empty_like(logical)
    swap_host, swap_device = torch.full_like(logical, -9), torch.full_like(logical, -9)
    swap_counts = torch.empty(1, device="npu", dtype=torch.int32)

    def resolve(signed, *, emit_plan=True):
        op = _resolve_op().c8 if emit_plan else _resolve_op()
        op(
            logical,
            hot_table,
            None,
            None,
            source,
            resident,
            None,
            tags,
            lru,
            output,
            signed,
            errors,
            attention,
            None,
            swap_host,
            swap_device,
            swap_counts,
            None,
            None,
            16,
            4,
            4,
            4,
            -1,
            8,
            8,
            20,
        )

    with pytest.raises(RuntimeError, match=r"K \+ 8"):
        resolve(torch.empty_like(logical))

    resolve(plan)
    assert errors[0, 0].item() == 0 and swap_counts.item() == 5
    torch.testing.assert_close(attention, rows([0, 8, 9, 10, 11, 16, 8, -1]))
    torch.testing.assert_close(plan, rows([-1, 4, 5, 6, 7, 8, -6, -1, 1, 0, 0, 0, 0, 0, 0, 0]))

    # Switching modes on the same buffer must select a new tiling variant.
    # Spare columns alone must never enable planning for an ordinary lookup.
    plan.fill_(17)
    resolve(plan, emit_plan=False)
    assert swap_counts.item() == 0
    torch.testing.assert_close(plan[:, 8:], rows([17] * 8))
    resolve(plan)
    assert swap_counts.item() == 0
    torch.testing.assert_close(plan, rows([-1] * 8 + [0] * 8))


def assert_dual_plan_consumers(geometry, attention, plan, compact, refills, expected_attention):
    block, stride, pages, host_rows = geometry
    capacity = (pages - 1) * stride + block
    latent_width, rope_width = 512, 64
    scale = 0.125
    dtype = torch.float8_e4m3fn
    host_values = torch.arange(host_rows, dtype=torch.float32) % 16
    packed = torch.empty((host_rows, C8_ROW_BYTES), dtype=torch.uint8)
    packed[:, :latent_width] = host_values.to(dtype).view(torch.uint8)[:, None]
    rope = host_values[:, None].expand(-1, rope_width).to(torch.bfloat16).contiguous()
    rope[:, 0] = torch.arange(host_rows) // 16  # Distinguish packed rows with equal latent values.
    packed[:, latent_width:-16] = rope.view(torch.uint8)
    packed[:, -16:] = torch.full((host_rows, 4), scale, dtype=torch.float32).view(torch.uint8)
    initial = packed[1].expand(capacity, -1).clone()
    existing_host_row = 2 * block
    initial[stride] = packed[existing_host_row]
    gathered, fused = (initial.npu().view(dtype).unsqueeze(1) for _ in range(2))
    paged = gathered.as_strided((pages, block, C8_ROW_BYTES), (stride * C8_ROW_BYTES, C8_ROW_BYTES, 1))
    host = allocate_mapped_host(tuple(packed.shape), dtype)
    registration = host._hisparse_registration
    try:
        host.view(torch.uint8).copy_(packed)
        mapped = torch.ops._C_ascend.hisparse_mapped_host_view(host, registration.address_of(host)).unsqueeze(1)
        HiSparseNPUOps(registration).hisparse_gather_compact(host, paged, *compact)
        query = torch.zeros((attention.size(0), 8, latent_width + rope_width), dtype=torch.bfloat16, device="npu")
        q_end = torch.tensor([query.size(0)], dtype=torch.int32, device="npu")
        kv_end = torch.tensor([capacity], dtype=torch.int32, device="npu")
        overlap = torch.ops._C_ascend.npu_fused_sparse_attention_overlap.c8
        device_plan = torch.full_like(plan, -1)
        device_plan[:, attention.size(1) :] = 0
        results = [
            overlap(query, key, attention.unsqueeze(1), mapped, load_plan.unsqueeze(1), q_end, kv_end, scale)[0].cpu()
            for key, load_plan in ((gathered, device_plan), (fused, plan))
        ]
        torch.testing.assert_close(results[0], results[1], atol=0, rtol=0)
        host_ids, raw_hot_ids = refills
        expected = initial.clone()
        destinations = raw_hot_ids // block * stride + raw_hot_ids % block
        expected[destinations] = packed[host_ids]
        for key in (gathered, fused):
            torch.testing.assert_close(key.view(torch.uint8).squeeze(1).cpu(), expected)
        # Zero query logits give uniform weights over the independently
        # specified valid positions, including repeated indices.
        values = torch.ones(capacity)
        values[stride] = host_values[existing_host_row]
        values[destinations] = host_values[host_ids]
        valid = expected_attention >= 0
        means = (values[expected_attention.clamp_min(0)] * valid).sum(1) / valid.sum(1).clamp_min(1)
        reference_output = (means * scale).to(torch.bfloat16).view(-1, 1, 1).expand_as(results[1])
        torch.testing.assert_close(results[1], reference_output, atol=0.001, rtol=0)
    finally:
        torch.npu.synchronize()
        registration.close()


@_a5_only
@pytest.mark.e2e_coverage(
    arch="", feature="", parallel="", deploy="", hardware="A5", quantization="", graph_mode="eager"
)
@pytest.mark.parametrize(
    ("topk", "block"), [(8, 4), (2048, 4), (2048, 128)], ids=["small", "bitmap", "production-bitmap"]
)
def test_overlap_plan_co_emits_compact_refills_for_four_queries(topk, block):
    device = torch.device("npu:0")
    production = block == 128
    fixture_block = 4
    attention_stride = block if production else 2 * block
    hot_slots = 10240 if production else max(16, topk)
    resident_page = hot_slots // block + 1 if production else 700
    resident_attention = resident_page * attention_stride
    host_rows = max(64, 6 * block)
    rows, valid_rows = 5, 4
    # At four 2,048-wide queries the 950DT tiler chooses a 16,384-entry hash.
    # With 10,240 Hot slots and 128-row pages this exercises the specialized resolver.
    union_rows = valid_rows * topk if production else hot_slots

    def expand_page_rows(indices):
        return torch.where(indices >= 0, indices // fixture_block * block + indices % fixture_block, indices)

    logical = torch.full((rows, topk), -1, dtype=torch.int32)
    logical[:valid_rows, :8] = torch.tensor(
        [
            [0, -1, 4, 5, 4, 8, -1, -1],
            [5, -1, 6, 9, 10, 4, 1, -1],
            [-1, 9, 11, 12, 13, 5, -1, 2],
            [13, 14, -1, 15, 16, 0, 6, -1],
        ]
    )
    logical[-1] = 5  # The padded row would hit a legitimate page if visited.
    logical = expand_page_rows(logical).to(device)
    hot_table = torch.arange(1, hot_slots // block + 1, dtype=torch.int32, device=device).unsqueeze(0)
    requests = torch.zeros(rows, dtype=torch.int32, device=device)
    states = torch.zeros(1, dtype=torch.int32, device=device)
    source = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.int32, device=device)
    resident = torch.tensor([[resident_page, 0, 0, 0, 0]], dtype=torch.int32, device=device)
    valid = torch.tensor([valid_rows], dtype=torch.int32, device=device)

    # Slot zero holds the first row in Host page two. The eleven misses fill
    # slots 1..11 in first-reference order. The small case spans two swap rows.
    refill_host = expand_page_rows(torch.tensor([9, 12, 10, 13, 14, 15, 16, 17, 18, 19, 20], dtype=torch.int32))
    refill_hot = torch.arange(block + 1, block + 12, dtype=torch.int32)
    initial_tags = torch.tensor([[2 * block] + [-1] * (hot_slots - 1)], dtype=torch.int32)
    expected_tags = initial_tags.clone()
    expected_tags[0, 1:12] = refill_host
    initial_lru = torch.arange(hot_slots, dtype=torch.int16).unsqueeze(0)
    expected_lru = torch.cat((initial_lru[:, 12:], initial_lru[:, 1:12], initial_lru[:, :1]), dim=1)
    raw_resident = resident_page * block
    expected_output = torch.full((rows, topk), -1, dtype=torch.int32)
    expected_output[:valid_rows, :8] = torch.tensor(
        [
            [raw_resident, -1, block, block + 1, block, block + 2, -1, -1],
            [block + 1, -1, block + 3, block + 4, block + 5, block, raw_resident + 1, -1],
            [-1, block + 4, block + 6, block + 7, block + 8, block + 1, -1, raw_resident + 2],
            [block + 8, block + 9, -1, block + 10, block + 11, raw_resident, block + 3, -1],
        ]
    )
    expected_attention = torch.full((rows, topk), -1, dtype=torch.int32)
    for row, physical in zip(expected_attention, expected_output):
        valid_physical = physical[physical >= 0]
        row[: valid_physical.numel()] = valid_physical // block * attention_stride + valid_physical % block
    expected_plan = torch.full((rows, topk + 8), -1, dtype=torch.int32)
    expected_plan[:, topk:] = 0
    cold_plan = expected_plan.clone()
    fixture_plan = torch.tensor(
        [
            [-1, -1, 9, -1, 12, -1],
            [-11, 10, 13, 14, -1, -1],
            [-15, 15, 16, 17, -11, -1],
            [-19, 18, 19, 20, -1, -12],
        ]
    )
    duplicates = fixture_plan < -1
    host = expand_page_rows(torch.where(duplicates, -2 - fixture_plan, fixture_plan))
    cold_plan[:valid_rows, :6] = torch.where(duplicates, -2 - host, host)
    cold_plan[:valid_rows, topk] = 1

    for mode in ("dual", "compact", "signed") if production else ("dual",):
        tags = initial_tags.to(device)
        lru = initial_lru.to(device)
        emit_signed = mode != "compact"
        emit_compact = mode != "signed"
        for warm in (False, True):
            output = torch.empty_like(logical)
            attention = torch.full_like(logical, 17)
            plan_shape = cold_plan.shape if emit_signed else logical.shape
            plan = torch.full(plan_shape, 17, dtype=torch.int32, device=device)
            counts = torch.full((rows,), 17, dtype=torch.int32, device=device)
            swap_counts = torch.full_like(counts, 17) if emit_compact else None
            swap_host = torch.full_like(logical, 17) if emit_compact else None
            swap_device = torch.full_like(logical, 17) if emit_compact else None
            stats = torch.zeros(2, dtype=torch.int64, device=device)
            errors = torch.zeros((rows, 8), dtype=torch.int32, device=device)

            resolve = _resolve_op().c8 if emit_signed else _resolve_op()
            resolve(
                logical,
                hot_table,
                requests,
                states,
                source,
                resident,
                valid,
                tags,
                lru,
                output,
                plan,
                errors,
                attention,
                counts,
                swap_host,
                swap_device,
                swap_counts,
                None,
                stats,
                host_rows,
                block,
                block,
                block,
                0,
                attention_stride,
                union_rows,
                resident_attention + block,
            )

            torch.testing.assert_close(errors.cpu(), torch.zeros_like(errors, device="cpu"))
            torch.testing.assert_close(output.cpu(), expected_output)
            torch.testing.assert_close(attention.cpu(), expected_attention)
            torch.testing.assert_close(counts.cpu(), torch.tensor([5, 6, 6, 6, 0], dtype=torch.int32))
            torch.testing.assert_close(tags.cpu(), expected_tags)
            torch.testing.assert_close(lru.cpu(), expected_lru)
            torch.testing.assert_close(stats.cpu(), torch.tensor([19, 0] if warm else [8, 11], dtype=torch.int64))
            if emit_signed:
                torch.testing.assert_close(plan.cpu(), expected_plan if warm else cold_plan)
            if emit_compact:
                expected_counts = torch.zeros(rows, dtype=torch.int32)
                if not warm:
                    expected_counts[0] = min(topk, len(refill_host))
                    expected_counts[1] = len(refill_host) - expected_counts[0]
                torch.testing.assert_close(swap_counts.cpu(), expected_counts)
                if not warm:
                    torch.testing.assert_close(swap_host.cpu().flatten()[: len(refill_host)], refill_host)
                    torch.testing.assert_close(swap_device.cpu().flatten()[: len(refill_hot)], refill_hot)
            if mode == "dual" and topk == 2048 and not warm:
                assert_dual_plan_consumers(
                    (block, attention_stride, resident_page + 1, host_rows),
                    attention,
                    plan,
                    (swap_host, swap_device, swap_counts),
                    (refill_host, refill_hot),
                    expected_attention,
                )


@_a5_only
@pytest.mark.e2e_coverage(
    arch="",
    feature="",
    parallel="",
    deploy="",
    hardware="A5",
    quantization="",
    graph_mode="eager",
)
@pytest.mark.parametrize("attention_capacity", [0, 32])
def test_hisparse_resolve_residency_matches_torch_reference_all_resident(attention_capacity):
    """Every token is resident, so no union forms and no slot moves."""
    block = 4
    rows, topk = 3, 8
    logical = torch.arange(rows * topk, dtype=torch.int32).view(rows, topk) % 16
    requests = torch.tensor([0, 0, 1], dtype=torch.int32)
    states = torch.tensor([0, 1], dtype=torch.int32)
    source = torch.arange(1, 17, dtype=torch.int32).view(2, 8)
    resident = torch.arange(1, 17, dtype=torch.int32).view(2, 8)
    hot_table = torch.arange(1, 17, dtype=torch.int32).view(2, 8)
    dgi = torch.full((2, 16), -1, dtype=torch.int32)
    lru = torch.arange(16, dtype=torch.int16)[None, :].expand(2, 16).contiguous()
    expected = reference(logical, requests, states, source, resident, hot_table, dgi, lru, block)
    actual, attention = run_resolver(
        logical,
        hot_table,
        requests,
        states,
        source,
        resident,
        dgi,
        lru,
        block=block,
        union_rows=16,
        attention_capacity=attention_capacity,
        attention_block_stride=8,
    )
    if attention_capacity:
        physical = actual[0].cpu()
        mapped = torch.where(physical >= 0, physical // block * 8 + physical % block, -1)
        # Rows beyond the attention capacity are reported as invalid (-1).
        mapped = torch.where(mapped < attention_capacity, mapped, -1)
        torch.testing.assert_close(attention.cpu(), mapped)
        # In compact mode Counts reports how many tokens survived the
        # attention-capacity mapping, not the per-row valid token count.
        torch.testing.assert_close(actual[1].cpu(), (mapped >= 0).sum(dim=1).to(torch.int32), msg="counts")
        for name, a, e in zip(
            ("indices", "swap_host", "swap_device", "swap_counts", "dgi", "lru", "stats"),
            (actual[0], *actual[2:]),
            (expected[0], *expected[2:]),
        ):
            torch.testing.assert_close(a.cpu(), e, msg=name)
    else:
        assert_matches_reference(actual, expected)


@_a5_only
@pytest.mark.e2e_coverage(
    arch="",
    feature="",
    parallel="",
    deploy="",
    hardware="A5",
    quantization="",
    graph_mode="eager",
)
def test_hisparse_resolve_residency_matches_torch_reference_single_warp_scan():
    """One state, a full LRU turn and duplicates; tiles<=32 register scan."""
    block = 16
    rows, topk, hot_size = 4, 32, 512
    torch.manual_seed(SEED)
    logical = torch.randint(0, hot_size, (rows, topk), dtype=torch.int32)
    logical[2, :4] = -1  # padding tokens
    requests = torch.tensor([0, 0, 0, 0], dtype=torch.int32)
    states = torch.tensor([0], dtype=torch.int32)
    pages = hot_size // block
    source = torch.arange(1, pages + 1, dtype=torch.int32)[None, :]
    resident = torch.zeros(1, pages, dtype=torch.int32)
    resident[0, : pages // 4] = 100 + torch.arange(pages // 4, dtype=torch.int32)
    hot_table = torch.arange(1, pages + 1, dtype=torch.int32)[None, :]
    dgi = torch.full((1, hot_size), -1, dtype=torch.int32)
    # Half of the LRU window already holds part of the upcoming union.
    prefill = torch.unique(logical % hot_size)[: hot_size // 4]
    dgi[0, : len(prefill)] = prefill
    lru = torch.cat((torch.arange(hot_size - len(prefill), hot_size), torch.arange(hot_size - len(prefill))), dim=0).to(
        torch.int16
    )[None, :]
    expected = reference(logical, requests, states, source, resident, hot_table, dgi, lru, block)
    actual, _ = run_resolver(
        logical,
        hot_table,
        requests,
        states,
        source,
        resident,
        dgi,
        lru,
        block=block,
        union_rows=min(hot_size, rows * topk),
        host_rows=hot_size * 4,
    )
    assert_matches_reference(actual, expected)


@_a5_only
@pytest.mark.e2e_coverage(
    arch="",
    feature="",
    parallel="",
    deploy="",
    hardware="A5",
    quantization="",
    graph_mode="eager",
)
def test_hisparse_resolve_residency_matches_torch_reference_iterative_scan():
    """A union spanning 64 tiles exercises the multi-batch prefix path."""
    block = 128
    rows, topk, hot_size = 4, 256, 2048
    union_size = 768  # more than rows*topk/2, duplicates across the union
    logical = torch.arange(rows * topk, dtype=torch.int32).view(rows, topk) % union_size
    requests = torch.zeros(rows, dtype=torch.int32)
    states = torch.zeros(1, dtype=torch.int32)
    pages = hot_size // block
    source = torch.arange(1, pages + 1, dtype=torch.int32)[None, :]
    resident = torch.zeros(1, pages, dtype=torch.int32)
    hot_table = torch.arange(1, pages + 1, dtype=torch.int32)[None, :]
    dgi = torch.full((1, hot_size), -1, dtype=torch.int32)
    lru = torch.arange(hot_size, dtype=torch.int16)[None, :]
    expected = reference(logical, requests, states, source, resident, hot_table, dgi, lru, block)
    actual, _ = run_resolver(
        logical,
        hot_table,
        requests,
        states,
        source,
        resident,
        dgi,
        lru,
        block=block,
        union_rows=union_size,
        host_rows=hot_size * 4,
    )
    assert_matches_reference(actual, expected)


def _assert_compact_matches_reference(
    actual, expected, attention, attention_capacity, block, attn_blk_stride=None, msg=""
):
    stride = block if attn_blk_stride is None else attn_blk_stride
    physical = expected[0]
    mapped = torch.where(physical >= 0, physical // block * stride + physical % block, -1)
    mapped = torch.where((mapped >= 0) & (mapped < attention_capacity), mapped, -1)
    compacted = torch.full_like(mapped, -1)
    for row in range(physical.shape[0]):
        kept = mapped[row][mapped[row] >= 0]
        compacted[row, : kept.numel()] = kept
    torch.testing.assert_close(attention.cpu(), compacted, msg=f"{msg}attention")
    torch.testing.assert_close(actual[1].cpu(), (mapped >= 0).sum(dim=1).to(torch.int32), msg=f"{msg}counts")
    for name, got, wanted in zip(
        ("indices", "swap_host", "swap_device", "swap_counts", "dgi", "lru", "stats"),
        (actual[0], *actual[2:]),
        (expected[0], *expected[2:]),
    ):
        torch.testing.assert_close(got.cpu(), wanted, msg=f"{msg}{name}")


def _assert_failed_request(actual, attention, errors, row_slice, expected_error, dgi_init, lru_init, state_ids):
    output, counts, _, _, sc, dgi, lru, _ = actual
    assert errors[row_slice.start, 0].item() == expected_error
    assert torch.all(output[row_slice].cpu() == -1).item()
    assert torch.all(attention[row_slice].cpu() == -1).item()
    assert torch.all(counts[row_slice].cpu() == 0).item()
    assert torch.all(sc[row_slice].cpu() == 0).item()
    for state_id in state_ids:
        torch.testing.assert_close(dgi[state_id].cpu(), dgi_init[state_id])
        torch.testing.assert_close(lru[state_id].cpu(), lru_init[state_id])


@_a5_only
@pytest.mark.e2e_coverage(
    arch="",
    feature="",
    parallel="",
    deploy="",
    hardware="A5",
    quantization="",
    graph_mode="eager",
)
@pytest.mark.parametrize(
    ("hot_size", "union_rows", "attention_capacity"),
    [
        (10240, 10240, 0),
        (14336, 14336, 65536),
        (16384, 16384, 65536),  # kHot=0, non-pow2 hashSize (19872)
        (20480, 16384, 65536),  # tiles=640 > kThreads=512, non-pow2 hashSize
        (4620, 4620, 0),  # tail hot slots (hot % 512 != 0 and hot % 32 != 0)
    ],
)
def test_hisparse_resolve_residency_a5_specialized_hot_sizes(hot_size, union_rows, attention_capacity):
    """Verify A5 2048-topk specialized, non-pow2 hash, multi-tile and tail hot paths."""
    block, rows, topk, pages = 128, 2, 2048, 256
    generator = torch.Generator().manual_seed(SEED)
    logical = torch.randint(0, pages * block, (rows, topk), generator=generator, dtype=torch.int32)
    logical[1, :256] = logical[0, :256]
    logical[0, :3] = torch.tensor([-1, -(2**31), pages * block], dtype=torch.int32)
    logical[0, -64:], logical[1, -32:] = -1, -1
    requests, states = torch.zeros(rows, dtype=torch.int32), torch.zeros(1, dtype=torch.int32)
    source = torch.arange(1, pages + 1, dtype=torch.int32)[None, :]
    resident = torch.zeros(1, pages, dtype=torch.int32)
    resident[0, :16] = 500 + torch.arange(16, dtype=torch.int32)
    hot_table = torch.arange(1, (hot_size + block - 1) // block + 1, dtype=torch.int32)[None, :]
    dgi = torch.full((1, hot_size), -1, dtype=torch.int32)
    cold_hosts = list(
        dict.fromkeys(
            int(source[0, t // block]) * block + (t % block)
            for t in logical.view(-1).tolist()
            if 16 * block <= t < pages * block
        )
    )[:512]
    dgi[0, : len(cold_hosts)] = torch.tensor(cold_hosts, dtype=torch.int32)
    lru = torch.arange(hot_size, dtype=torch.int16)[None, :].contiguous()
    if len(cold_hosts) >= 2:
        dup_slot = len(cold_hosts)
        dgi[0, dup_slot] = cold_hosts[0]
        lru[0, 0], lru[0, dup_slot] = dup_slot, 0
    expected = reference(logical, requests, states, source, resident, hot_table, dgi, lru, block)
    actual, attention = run_resolver(
        logical,
        hot_table,
        requests,
        states,
        source,
        resident,
        dgi,
        lru,
        block=block,
        union_rows=union_rows,
        host_rows=(pages + 2) * block,
        attention_capacity=attention_capacity,
        attention_block_stride=block,
    )
    if attention_capacity:
        _assert_compact_matches_reference(actual, expected, attention, attention_capacity, block, msg="compact: ")
    else:
        assert_matches_reference(actual, expected)


@_a5_only
@pytest.mark.e2e_coverage(
    arch="",
    feature="",
    parallel="",
    deploy="",
    hardware="A5",
    quantization="",
    graph_mode="eager",
)
@pytest.mark.parametrize(
    ("hot_size", "resident_null_block", "attention_capacity", "attention_block_stride", "all_valid", "extra_cold_src"),
    [
        (10240, 0, 65536, 128, False, False),
        (14336, 0, 65536, 128, True, False),  # all-valid compact shortcut (counts == topk)
        (16384, 0, 65536, 128, False, False),  # non-pow2 hashSize also takes fast path
        (14336, 2**32 + 1, 0, 256, False, False),  # wide sentinel & attn_blk_stride > 128
        (14336, 1, 65536, 128, False, False),  # non-zero resident_null_block triggers fallback
        (14336, 0, 65536, 128, False, True),  # src_cols > res_cols live cold page must fallback
    ],
)
def test_hisparse_resolve_residency_a5_all_resident_fast_path(
    hot_size, resident_null_block, attention_capacity, attention_block_stride, all_valid, extra_cold_src
):
    """Verify A5 all-resident fast path and its fallback boundaries match CPU reference."""
    block, rows, topk, res_pages = 128, 2, 2048, 256
    src_pages = res_pages + 4 if extra_cold_src else res_pages
    logical = torch.randint(
        0, res_pages * block, (rows, topk), generator=torch.Generator().manual_seed(SEED + 1), dtype=torch.int32
    )
    if extra_cold_src:
        logical[0, :64] = (res_pages + 1) * block
    elif not all_valid:
        logical[0, -16:] = -1
    requests, states = torch.zeros(rows, dtype=torch.int32), torch.zeros(1, dtype=torch.int32)
    source = torch.arange(1, src_pages + 1, dtype=torch.int32)[None, :]
    resident = torch.arange(1, res_pages + 1, dtype=torch.int32)[None, :]
    hot_table = torch.arange(1, (hot_size + block - 1) // block + 1, dtype=torch.int32)[None, :]
    dgi = torch.full((1, hot_size), -1, dtype=torch.int32)
    lru = torch.arange(hot_size, dtype=torch.int16)[None, :].contiguous()
    ref_resident = torch.cat((resident, torch.full((1, src_pages - res_pages), -1, dtype=torch.int32)), dim=1)
    expected = reference(
        logical,
        requests,
        states,
        source,
        ref_resident,
        hot_table,
        dgi,
        lru,
        block,
        resident_null_block=resident_null_block,
    )
    actual, attention, (_, errors, _, _) = run_resolver(
        logical,
        hot_table,
        requests,
        states,
        source,
        resident,
        dgi,
        lru,
        block=block,
        union_rows=hot_size,
        host_rows=(src_pages + 2) * block,
        attention_capacity=attention_capacity,
        attention_block_stride=attention_block_stride,
        attention_output=True,
        resident_null_block=resident_null_block,
        valid_rows_count=rows,
        return_extra=True,
    )
    assert torch.all(errors[:, 0].cpu() == 0).item()
    if attention_capacity:
        _assert_compact_matches_reference(
            actual, expected, attention, attention_capacity, block, attention_block_stride, msg="all_resident: "
        )
    else:
        mapped = torch.where(expected[0] >= 0, expected[0] // block * attention_block_stride + expected[0] % block, -1)
        torch.testing.assert_close(attention.cpu(), mapped, msg="all_resident: attention")
        assert_matches_reference(actual, expected, msg="all_resident: ")


@_a5_only
@pytest.mark.e2e_coverage(
    arch="",
    feature="",
    parallel="",
    deploy="",
    hardware="A5",
    quantization="",
    graph_mode="eager",
)
@pytest.mark.parametrize("rows", [7, 8])
def test_hisparse_resolve_residency_a5_positions_scan_boundary(rows):
    """Test single-pass vs multi-tile miss scan threshold at positions = 7*2048 vs 8*2048 for hot=14336."""
    block, topk, hot_size, pages = 128, 2048, 14336, 512
    logical = torch.randint(
        0, pages * block, (rows, topk), generator=torch.Generator().manual_seed(SEED + rows), dtype=torch.int32
    )
    requests, states = torch.zeros(rows, dtype=torch.int32), torch.zeros(1, dtype=torch.int32)
    source = torch.arange(1, pages + 1, dtype=torch.int32)[None, :]
    resident = torch.zeros(1, pages, dtype=torch.int32)
    resident[0, :32] = 700 + torch.arange(32, dtype=torch.int32)
    hot_table = torch.arange(1, hot_size // block + 1, dtype=torch.int32)[None, :]
    dgi = torch.full((1, hot_size), -1, dtype=torch.int32)
    dgi[0, :128] = (source[0, 32] * block) + torch.arange(128, dtype=torch.int32)
    lru = torch.arange(hot_size, dtype=torch.int16)[None, :].contiguous()
    expected = reference(logical, requests, states, source, resident, hot_table, dgi, lru, block)
    actual, _ = run_resolver(
        logical,
        hot_table,
        requests,
        states,
        source,
        resident,
        dgi,
        lru,
        block=block,
        union_rows=hot_size,
        host_rows=(pages + 2) * block,
    )
    assert_matches_reference(actual, expected, msg=f"rows={rows}: ")


@_a5_only
@pytest.mark.e2e_coverage(
    arch="",
    feature="",
    parallel="",
    deploy="",
    hardware="A5",
    quantization="",
    graph_mode="eager",
)
@pytest.mark.parametrize("compact", [False, True])
def test_hisparse_resolve_residency_a5_overflow_and_abi_boundaries(compact):
    """Verify union overflow, hash-full overflow, invalid LRU slot, strided logical, huge page and valid_rows."""
    block, topk, pages, max_union, hot_size = 128, 2048, 256, 2048, 14336
    host_rows, attn_cap = pages * block, (131072 if compact else 0)
    source = torch.arange(1, pages + 1, dtype=torch.int32).view(1, pages).repeat(2, 1)
    source[1, pages - 1] = 1 << 25
    resident = torch.zeros((2, pages), dtype=torch.int32)
    resident[0, :8] = 600 + torch.arange(8, dtype=torch.int32)
    resident[1, 0] = 600
    hot_table = torch.arange(1, hot_size // block + 1, dtype=torch.int32).view(1, -1).repeat(2, 1)
    dgi_init = torch.full((2, hot_size), -1, dtype=torch.int32)
    lru_init = torch.arange(hot_size, dtype=torch.int16).view(1, hot_size).repeat(2, 1).contiguous()

    # 1) Regular union overflow (2400 > max_union=2048) + resident hit, valid sibling req 1, req=-1, and tail row.
    logical = torch.randint(
        0, 14 * block, (6, topk), generator=torch.Generator().manual_seed(SEED + 9), dtype=torch.int32
    )
    logical[:2] = -1
    logical[0, 0] = 0
    logical[0, 1:1201] = torch.arange(32 * block, 32 * block + 1200, dtype=torch.int32)
    logical[1, :1200] = torch.arange(32 * block + 1200, 32 * block + 2400, dtype=torch.int32)
    logical[2, 0] = (pages - 1) * block + 5  # huge source page rejected by host_rows
    requests, states = torch.tensor([0, 0, 1, 1, -1, 1], dtype=torch.int32), torch.tensor([1, 0], dtype=torch.int32)
    ref_logical = logical[2:4].clone()
    ref_logical[ref_logical >= (pages - 1) * block] = -1
    ref_expected = reference(
        ref_logical,
        torch.tensor([1, 1], dtype=torch.int32),
        states,
        source,
        resident,
        hot_table,
        dgi_init,
        lru_init,
        block,
    )
    actual, attention, (resolved, errors, miss_mask, stats_init) = run_resolver(
        logical,
        hot_table,
        requests,
        states,
        source,
        resident,
        dgi_init,
        lru_init,
        block=block,
        union_rows=max_union,
        host_rows=host_rows,
        attention_capacity=attn_cap,
        attention_output=True,
        valid_rows_count=5,
        logical_pad=16,
        miss_mask_dtype=torch.uint8,
        fill_sentinels=True,
        return_extra=True,
    )
    output, counts, sh, sd, sc, dgi, lru, stats = actual
    _assert_failed_request(actual, attention, errors, slice(0, 2), 2400, dgi_init, lru_init, (1,))
    for row in (4, 5):
        assert torch.all(errors[row].cpu() == 0).item() and counts[row].item() == 0 and sc[row].item() == 0
        assert torch.all(output[row].cpu() == -1).item() and torch.all(attention[row].cpu() == -1).item()
        assert torch.all(miss_mask[row].cpu() == 0).item()
    assert torch.all(errors[2].cpu() == 0).item() and resolved[2, 0].item() == -1
    torch.testing.assert_close(stats.cpu(), stats_init + ref_expected[7])
    if compact:
        _assert_compact_matches_reference(
            (output[2:4], counts[2:4], sh[2:4], sd[2:4], sc[2:4], dgi, lru, stats - stats_init.to(stats.device)),
            ref_expected,
            attention[2:4],
            attn_cap,
            block,
            msg="sibling_compact: ",
        )
    else:
        torch.testing.assert_close(output[2:4].cpu(), ref_expected[0])
        torch.testing.assert_close(counts[2:4].cpu(), ref_expected[1])
        torch.testing.assert_close(attention[2:4].cpu(), ref_expected[0])
        torch.testing.assert_close(sc[2:4].cpu(), ref_expected[4])
        torch.testing.assert_close(dgi[0].cpu(), ref_expected[5][0])
        torch.testing.assert_close(lru[0].cpu(), ref_expected[6][0])
    assert int(miss_mask[2:4].sum().item()) == int(sc[2:4].sum().item())

    # 2) Hash-table-full overflow (4097 unique cold tokens > hash_size=4096) with a resident hit.
    hf_logical = torch.full((3, topk), -1, dtype=torch.int32)
    hf_logical[0, 0] = 0
    hf_cold = torch.arange(32 * block, 32 * block + 4097, dtype=torch.int32)
    hf_logical[0, 1:2048], hf_logical[1, :2048], hf_logical[2, :2] = hf_cold[:2047], hf_cold[2047:4095], hf_cold[4095:]
    hf_actual, hf_attn, (_, hf_err, _, _) = run_resolver(
        hf_logical,
        hot_table[:1],
        torch.zeros(3, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
        source[1:2],
        resident[1:2],
        dgi_init[:1],
        lru_init[:1],
        block=block,
        union_rows=max_union,
        host_rows=host_rows,
        attention_capacity=attn_cap,
        attention_output=True,
        fill_sentinels=True,
        return_extra=True,
    )
    _assert_failed_request(hf_actual, hf_attn, hf_err, slice(0, 3), -1, dgi_init[:1], lru_init[:1], (0,))

    # 3) Out-of-bounds LRU slot must fail cleanly without corrupting adjacent state dgi[1].
    tail_hot = 4620
    tail_dgi = torch.full((2, tail_hot), -1, dtype=torch.int32)
    tail_lru = torch.arange(tail_hot, dtype=torch.int16).view(1, tail_hot).repeat(2, 1).contiguous()
    tail_lru[0, 0] = tail_hot
    tail_logical = torch.full((1, topk), -1, dtype=torch.int32)
    tail_logical[0, 0], tail_logical[0, 1:17] = 0, torch.arange(32 * block, 32 * block + 16, dtype=torch.int32)
    tail_ht = torch.arange(1, (tail_hot + block - 1) // block + 1, dtype=torch.int32).view(1, -1).repeat(2, 1)
    bad_actual, bad_attn, (_, bad_err, _, _) = run_resolver(
        tail_logical,
        tail_ht,
        torch.zeros(1, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
        source[1:2],
        resident[1:2],
        tail_dgi,
        tail_lru,
        block=block,
        union_rows=max_union,
        host_rows=host_rows,
        attention_capacity=attn_cap,
        attention_output=True,
        fill_sentinels=True,
        return_extra=True,
    )
    _assert_failed_request(bad_actual, bad_attn, bad_err, slice(0, 1), -1, tail_dgi, tail_lru, (0, 1))


@_arch22_only
@pytest.mark.parametrize("compact", [False, True])
def test_hisparse_resolve_residency_random_request_unions(compact):
    """Vary query counts, request order, stable state, duplicates and residency."""
    rows, topk, hot_size, block, requests_count = 40, 8, 16, 4, 8
    source = torch.arange(1, 33, dtype=torch.int32).view(requests_count, 4)
    attention_capacity = 65 * 2 * block if compact else 0
    for seed in range(2):
        generator = torch.Generator().manual_seed(seed)
        state_cpu = torch.randperm(requests_count, generator=generator).to(torch.int32)
        requests_cpu = torch.full((rows,), -1, dtype=torch.int32)
        indices_cpu = torch.randint(-1, 16, (rows, topk), generator=generator, dtype=torch.int32)
        resident_cpu = torch.zeros((requests_count, 4), dtype=torch.int32)
        dgi_cpu = torch.full((requests_count, hot_size), -1, dtype=torch.int32)
        lru_cpu = torch.stack([torch.randperm(hot_size, generator=generator) for _ in range(requests_count)]).to(
            torch.int16
        )
        cursor = 0
        for request in torch.randperm(requests_count, generator=generator).tolist():
            query_rows = 1 + (request + seed) % 4
            requests_cpu[cursor : cursor + query_rows] = request
            cursor += query_rows + 1  # Adjacent padded rows share no state.
            state = int(state_cpu[request])
            for page in range(4):
                if request % 3 == 0 or (request % 3 == 2 and page < 2):
                    resident_cpu[state, page] = 33 + 4 * request + page
            selected = torch.randperm(hot_size, generator=generator)[:8] + 4 + request * hot_size
            slots = torch.randperm(hot_size, generator=generator)[:8]
            dgi_cpu[state, slots] = selected.to(torch.int32)
        expected = reference(
            indices_cpu, requests_cpu, state_cpu, source, resident_cpu, source, dgi_cpu, lru_cpu, block
        )
        actual, attention = run_resolver(
            indices_cpu,
            source,
            requests_cpu,
            state_cpu,
            source,
            resident_cpu,
            dgi_cpu,
            lru_cpu,
            block=block,
            union_rows=hot_size,
            host_rows=132,
            attention_capacity=attention_capacity,
            attention_block_stride=2 * block,
        )
        if compact:
            mapped = torch.where(expected[0] >= 0, expected[0] // block * (2 * block) + expected[0] % block, -1)
            compacted = torch.full_like(mapped, -1)
            for row in range(rows):
                kept = mapped[row][mapped[row] >= 0]
                compacted[row, : kept.numel()] = kept
            torch.testing.assert_close(attention.cpu(), compacted)
            torch.testing.assert_close(actual[1].cpu(), (mapped >= 0).sum(dim=1).to(torch.int32), msg="counts")
            for name, got, wanted in zip(
                ("indices", "swap_host", "swap_device", "swap_counts", "dgi", "lru", "stats"),
                (actual[0], *actual[2:]),
                (expected[0], *expected[2:]),
            ):
                torch.testing.assert_close(got.cpu(), wanted, msg=f"seed {seed}: {name}")
        else:
            assert_matches_reference(actual, expected, msg=f"seed {seed}: ")


@_arch22_only
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("resident_null_block", [1, 2**32 + 1])
def test_hisparse_resolve_residency_arch22_matches_reference(compact, resident_null_block):
    """Check the vector union and wide-sentinel fallback against the torch oracle."""
    block, topk, hot, cols = 128, 64, 10240, 480
    rows, requests_count = 2, 2
    generator = torch.Generator().manual_seed(37)
    source = torch.arange(1, cols + 1, dtype=torch.int32).repeat(requests_count, 1)
    hot_table = torch.arange(1, hot // block + 1, dtype=torch.int32).repeat(requests_count, 1)
    requests = torch.arange(requests_count, dtype=torch.int32)
    states = torch.arange(requests_count, dtype=torch.int32)
    logical = torch.randint(-1, cols * block, (rows, topk), generator=generator, dtype=torch.int32)
    # Reference block 1, a Hot hit, and a cold miss in each request.
    logical[:, :6] = torch.tensor([-1, -(2**31), cols * block, 0, 3 * block, 4 * block])
    resident = torch.full((requests_count, cols), -1, dtype=torch.int32)
    resident[:, :3] = 1 + torch.arange(3, dtype=torch.int32)
    dgi = torch.full((requests_count, hot), -1, dtype=torch.int32)
    dgi[:, 0] = source[:, 3] * block
    lru = torch.stack([torch.randperm(hot, generator=generator) for _ in range(requests_count)]).to(torch.int16)
    expected = reference(logical, requests, states, source, resident, hot_table, dgi, lru, block, resident_null_block)
    actual, attention = run_resolver(
        logical,
        hot_table,
        requests,
        states,
        source,
        resident,
        dgi,
        lru,
        block=block,
        union_rows=rows * topk,
        host_rows=(cols + 1) * block,
        attention_capacity=hot if compact else 0,
        attention_block_stride=block if compact else 2 * block,
        attention_output=True,
        resident_null_block=resident_null_block,
    )
    if compact:
        physical = expected[0]
        mapped = torch.where(physical >= 0, physical // block * block + physical % block, -1)
        mapped = torch.where((mapped >= 0) & (mapped < hot), mapped, -1)
        compacted = torch.full_like(mapped, -1)
        for row in range(rows):
            kept = mapped[row][mapped[row] >= 0]
            compacted[row, : kept.numel()] = kept
        torch.testing.assert_close(attention.cpu(), compacted)
        torch.testing.assert_close(actual[1].cpu(), (mapped >= 0).sum(dim=1).to(torch.int32), msg="counts")
        for name, got, wanted in zip(
            ("indices", "swap_host", "swap_device", "swap_counts", "dgi", "lru", "stats"),
            (actual[0], *actual[2:]),
            (expected[0], *expected[2:]),
        ):
            torch.testing.assert_close(got.cpu(), wanted, msg=f"compact: {name}")
    else:
        assert_matches_reference(actual, expected)
        mapped = torch.where(expected[0] >= 0, expected[0] // block * (2 * block) + expected[0] % block, -1)
        torch.testing.assert_close(attention.cpu(), mapped, msg="attention")


@requires_npu_graph
@_arch22_only
@pytest.mark.parametrize(
    "query_rows,hot_size,cross_stream,compact",
    [
        (4, 8192, False, True),
        (4, 16384, True, True),
        (4, 10240, False, False),
        (6, 12288, False, False),
        (8, 16384, False, False),
        (8, 20480, False, True),
        (3, 4096, True, False),
        (2, 4096, False, True),
    ],
)
def test_hisparse_resolve_residency_topk_2048_speculative_union_graph(query_rows, hot_size, cross_stream, compact):
    """Top-k 2048: eager, cross-stream and graph replay, with optional compact output."""
    topk, block = 2048, 128
    positions = query_rows * topk
    union = min(positions, hot_size)
    torch.ops._C_ascend.hisparse_resolver_validate_scratch(hot_size, union)
    blocks = hot_size // block + 1
    indices = (torch.arange(positions, dtype=torch.int32) % union).view(query_rows, topk).npu()
    requests = torch.zeros(query_rows, dtype=torch.int32, device="npu")
    states = torch.zeros(1, dtype=torch.int32, device="npu")
    table = torch.arange(1, blocks, dtype=torch.int32, device="npu")[None, :]
    resident = torch.zeros_like(table)
    dgi = torch.full((1, hot_size), -1, dtype=torch.int32, device="npu")
    lru = torch.arange(hot_size, dtype=torch.int32, device="npu").to(torch.int16)[None, :]
    out, resolved, sh, sd = (torch.empty_like(indices) for _ in range(4))
    attention = torch.empty_like(indices) if compact else None
    counts = torch.empty(query_rows, dtype=torch.int32, device="npu")
    sc = torch.empty_like(counts)
    errors = torch.empty((query_rows, 8), dtype=torch.int32, device="npu")
    stats_backing = torch.full((6,), -73, dtype=torch.int64, device="npu")
    stats = stats_backing[1:3]
    stats.zero_()
    stream = torch.Stream(device="npu") if cross_stream else None
    ready = torch.Event() if cross_stream else None

    def resolve_once():
        _resolve_op()(
            indices,
            table,
            requests,
            states,
            table,
            resident,
            None,
            dgi,
            lru,
            out,
            resolved,
            errors,
            attention,
            counts,
            sh,
            sd,
            sc,
            None,
            stats,
            hot_size + block,
            block,
            block,
            block,
            0,
            block,
            union,
            blocks * block if compact else 0,
        )

    def forward():
        if stream is None:
            resolve_once()
            return
        current = torch.accelerator.current_stream()
        stream.wait_stream(current)
        with stream:
            resolve_once()
            ready.record(stream)
        current.wait_event(ready)

    forward()
    torch.npu.synchronize()
    expected = (torch.arange(positions, dtype=torch.int32) % union).view(query_rows, topk) + block
    expected_swaps = torch.tensor(
        [min(topk, max(0, union - row * topk)) for row in range(query_rows)], dtype=torch.int32
    )
    cold_hits = positions - union
    torch.testing.assert_close(out.cpu(), expected)
    if attention is not None:
        torch.testing.assert_close(attention.cpu(), expected)
        torch.testing.assert_close(counts.cpu(), torch.full((query_rows,), topk, dtype=torch.int32))
    torch.testing.assert_close(sc.cpu(), expected_swaps)
    torch.testing.assert_close(stats.cpu(), torch.tensor([cold_hits, union], dtype=torch.int64))
    expected_lru = torch.cat((torch.arange(union, hot_size), torch.arange(union))).to(torch.int16)[None, :]
    torch.testing.assert_close(lru.cpu(), expected_lru)
    forward()
    torch.npu.synchronize()
    torch.testing.assert_close(sc.cpu(), torch.zeros(query_rows, dtype=torch.int32))
    torch.testing.assert_close(stats.cpu(), torch.tensor([cold_hits + positions, union], dtype=torch.int64))

    graph = None
    try:
        capture_stream = torch.npu.Stream()
        capture_stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(capture_stream):
            forward()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=capture_stream):
            forward()
        dgi.fill_(-1)
        lru.copy_(torch.arange(hot_size, dtype=torch.int16)[None, :])
        stats.zero_()
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(out.cpu(), expected)
        if attention is not None:
            torch.testing.assert_close(attention.cpu(), expected)
        torch.testing.assert_close(sc.cpu(), expected_swaps)
        torch.testing.assert_close(stats.cpu(), torch.tensor([cold_hits, union], dtype=torch.int64))
        for _ in range(10):
            graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(sc.cpu(), torch.zeros(query_rows, dtype=torch.int32))
        torch.testing.assert_close(stats.cpu(), torch.tensor([cold_hits + 10 * positions, union], dtype=torch.int64))
        torch.testing.assert_close(lru.cpu(), expected_lru)
        assert stats_backing[0].item() == -73
        assert torch.all(stats_backing[3:].cpu() == -73)
    finally:
        torch.npu.synchronize()
        if graph is not None:
            graph.reset()


@requires_npu_stream
@_arch22_only
@pytest.mark.parametrize(
    "capture,request_count,initial",
    [
        (False, 4, (1 << 53) + 1),
        (True, 4, (1 << 53) + 1),
    ],
)
def test_hisparse_resolve_residency_int64_stats_carry(capture, request_count, initial):
    """Counters preserve carry and graph storage on Core's generic side stream."""
    if capture and not _NPU_GRAPH:
        pytest.skip("requires Ascend NPU graph capture")
    block = 8
    logical = torch.tensor([[0, 0, 0, 1, 2, 3]], dtype=torch.int32, device="npu").repeat(request_count, 1)
    table = torch.arange(1, request_count + 1, dtype=torch.int32, device="npu")[:, None]
    tags = torch.full((request_count, block), -1, dtype=torch.int32, device="npu")
    order = torch.arange(block, dtype=torch.int32, device="npu").to(torch.int16).repeat(request_count, 1)
    out, resolved = torch.empty_like(logical), torch.empty_like(logical)
    errors = torch.empty((request_count, 8), dtype=torch.int32, device="npu")
    backing = torch.full((6,), -73, dtype=torch.int64, device="npu")
    stats = backing[1:3]

    def resolve():
        torch.ops._C_ascend.hisparse_resolve_residency(
            logical,
            table,
            None,
            None,
            None,
            None,
            None,
            tags,
            order,
            out,
            resolved,
            errors,
            None,
            None,
            None,
            None,
            None,
            None,
            stats,
            block,
            block,
            block,
            block,
            0,
            block,
            block,
            0,
        )

    side_stream = torch.Stream(device=logical.device)

    def forward():
        current = torch.accelerator.current_stream()
        side_stream.wait_stream(current)
        with side_stream:
            resolve()
        current.wait_stream(side_stream)

    graph = None
    try:
        if capture:
            forward()
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                forward()
            torch.npu.synchronize()
            # Captured temporaries must survive release of the eager cache.
            torch.npu.empty_cache()
        stats.fill_(initial)
        for iteration in range(1, 4):
            # One cached row and three missing rows yield three hits/misses per request.
            tags.fill_(-1)
            tags[:, 0] = 0
            order.copy_(torch.arange(block, dtype=torch.int16)[None, :].expand(request_count, -1))
            errors.fill_(123)
            if graph is None:
                forward()
            else:
                graph.replay()
            torch.npu.synchronize()
            expected = torch.full((2,), initial + iteration * request_count * 3, dtype=torch.int64)
            torch.testing.assert_close(stats.cpu(), expected, rtol=0, atol=0)
            torch.testing.assert_close(errors[:, :3].cpu(), torch.tensor([[0, 3, 3]]).repeat(request_count, 1).int())
            torch.testing.assert_close(out.cpu(), logical.cpu() + table.cpu() * block)
            torch.testing.assert_close(resolved.cpu(), logical.cpu())
            assert backing[0].item() == -73 and torch.all(backing[3:].cpu() == -73)
    finally:
        if graph is not None:
            graph.reset()


@_arch22_only
def test_hisparse_resolve_residency_empty_state_tables():
    logical = torch.zeros((1, 4), dtype=torch.int32, device="npu")
    table = torch.empty((0, 1), dtype=torch.int32, device="npu")
    states = torch.empty(0, dtype=torch.int32, device="npu")
    tags = torch.empty((0, 4), dtype=torch.int32, device="npu")
    order = torch.empty((0, 4), dtype=torch.int16, device="npu")
    out, resolved = torch.empty_like(logical), torch.empty_like(logical)
    errors = torch.empty((1, 8), dtype=torch.int32, device="npu")
    counts = torch.empty(1, dtype=torch.int32, device="npu")
    stats = torch.zeros(2, dtype=torch.int64, device="npu")
    torch.ops._C_ascend.hisparse_resolve_residency(
        logical,
        table,
        None,
        states,
        table,
        table,
        None,
        tags,
        order,
        out,
        resolved,
        errors,
        None,
        counts,
        None,
        None,
        None,
        None,
        stats,
        8,
        4,
        4,
        4,
        0,
        4,
        4,
        0,
    )
    assert torch.all(out.cpu() == -1) and torch.all(resolved.cpu() == -1)
    assert torch.all(counts.cpu() == 0) and torch.all(stats.cpu() == 0)
    assert torch.all(errors.cpu() == 0)


@requires_npu_graph
@pytest.mark.usefixtures("resolver")
@pytest.mark.parametrize(
    "state_count,mask_dtype,compact,resident_base,cols,topk",
    [(1, torch.int32, True, 256, 1024, topk) for topk in (515, 2051)]
    if DEVICE_TYPE == AscendDeviceType.A5
    else [(1, torch.uint8, False, 131073, 9, 2048), (4, torch.int32, True, 256, 1024, 2048)],
)
def test_hisparse_resolve_residency_resident_fast_path_dynamic_graph(
    state_count,
    mask_dtype,
    compact,
    resident_base,
    cols,
    topk,
):
    """Replay mixed tables with unselected/selected cold pages and padded rows."""
    torch.manual_seed(19)
    rows, hot, block = 4, 4096, 128
    source_cpu = torch.arange(1, state_count * cols + 1, dtype=torch.int32).view(state_count, cols)
    hot_table = torch.arange(1, state_count * (hot // block) + 1, dtype=torch.int32).view(state_count, -1).npu()
    states_cpu = torch.arange(state_count - 1, -1, -1, dtype=torch.int32)
    requests_cpu = torch.tensor([0, 0, 0, 0] if state_count == 1 else [0, 0, 1, 1], dtype=torch.int32)
    indices_cpu = torch.randint(-1, (cols - 1) * block, (rows, topk), dtype=torch.int32)
    indices_cpu[:, :5] = torch.tensor([-1, -(2**31), 2**31 - 1, cols * block, 0])
    indices_cpu[-1].fill_(-1)
    indices, requests, states, source = (x.npu() for x in (indices_cpu, requests_cpu, states_cpu, source_cpu))
    resident = torch.empty_like(source)
    dgi = torch.empty((state_count, hot), dtype=torch.int32, device="npu")
    lru_cpu = torch.arange(hot, dtype=torch.int16).repeat(state_count, 1)
    lru = lru_cpu.npu()
    out, attention, resolved, swap_host, swap_device = (torch.empty_like(indices) for _ in range(5))
    counts, swap_counts = (torch.empty(rows, dtype=torch.int32, device="npu") for _ in range(2))
    mask = torch.empty_like(indices, dtype=mask_dtype)
    stats = torch.zeros(2, dtype=torch.int64, device="npu")
    errors = torch.zeros((rows, 8), dtype=torch.int32, device="npu")
    valid_rows = torch.tensor([rows], dtype=torch.int32, device="npu")
    capacity = (resident_base + state_count * cols) * 256

    def forward():
        torch.ops._C_ascend.hisparse_resolve_residency(
            indices,
            hot_table,
            requests,
            states,
            source,
            resident,
            valid_rows,
            dgi,
            lru,
            out,
            resolved,
            errors,
            attention,
            counts,
            swap_host,
            swap_device,
            swap_counts,
            mask,
            stats,
            (state_count * cols + 1) * block,
            block,
            block,
            block,
            0,
            256,
            hot,
            capacity if compact else 0,
        )

    resident.fill_(resident_base)
    dgi.fill_(-1)
    with _replay_graph(forward) as (graph, stream):
        with torch.npu.graph(graph, stream=stream):
            forward()
        for cold_page, cold_row, live_rows in (
            (None, None, rows),
            (cols - 1, None, rows),
            (cols - 1, 1, rows),
            (cols - 1, 1, 1),
            (0, None, rows),
            (None, None, 2),
            (None, None, rows),
        ):
            resident_cpu = torch.arange(resident_base, resident_base + state_count * cols, dtype=torch.int32).view(
                state_count, cols
            )
            if cold_page is not None:
                resident_cpu[:, cold_page] = 0
            current_indices = indices_cpu.clone()
            if cold_row is not None:
                assert cold_page is not None
                current_indices[cold_row, 0] = cold_page * block
            indices.copy_(current_indices)
            oracle_indices = current_indices.clone()
            oracle_indices[(oracle_indices < 0) | (oracle_indices >= cols * block)] = -1
            resident.copy_(resident_cpu)
            valid_rows.fill_(live_rows)
            dgi.fill_(-1)
            lru.copy_(lru_cpu)
            stats.zero_()
            mask.fill_(1)
            graph.replay()
            torch.npu.synchronize()
            live_indices = oracle_indices.clone()
            live_indices[live_rows:] = -1
            expected = reference(
                live_indices,
                requests_cpu,
                states_cpu,
                source_cpu,
                resident_cpu,
                hot_table.cpu(),
                torch.full_like(dgi.cpu(), -1),
                lru_cpu,
                block,
            )
            expected_out, expected_count, sh, sd, sc, tags, order, expected_stats = expected
            expected_attention = torch.where(expected_out >= 0, expected_out // block * 256 + expected_out % block, -1)
            if compact:
                for row in range(rows):
                    selected = expected_attention[row][expected_attention[row] >= 0]
                    expected_attention[row].fill_(-1)
                    expected_attention[row, : len(selected)] = selected
            for actual, wanted in (
                (out, expected_out),
                (attention, expected_attention),
                (counts, expected_count),
                (swap_counts, sc),
                (dgi, tags),
                (lru, order),
                (stats, expected_stats),
            ):
                torch.testing.assert_close(actual.cpu(), wanted)
            expected_resolved = torch.full_like(oracle_indices, -1)
            expected_mask = torch.zeros_like(oracle_indices, dtype=mask_dtype)
            seen = set()
            for row in range(rows):
                request = int(requests_cpu[row])
                for col, token in enumerate(live_indices[row].tolist()):
                    if token < 0:
                        continue
                    page, offset = divmod(token, block)
                    host = int(source_cpu[request, page]) * block + offset
                    expected_resolved[row, col] = host
                    if resident_cpu[states_cpu[request], page] == 0 and (request, host) not in seen:
                        expected_mask[row, col] = 1
                        seen.add((request, host))
                n = int(sc[row])
                torch.testing.assert_close(swap_host[row, :n].cpu(), sh[row, :n])
                torch.testing.assert_close(swap_device[row, :n].cpu(), sd[row, :n])
            torch.testing.assert_close(resolved.cpu(), expected_resolved)
            torch.testing.assert_close(mask.cpu(), expected_mask)
            assert not errors[:, 0].cpu().any()


@requires_npu_graph
@_arch22_only
@pytest.mark.parametrize("valid_count", [1023])
def test_hisparse_resolve_residency_resident_parallel_rows_preserve_output_neighbors(valid_count):
    """One request spans AIVs; strided scalar and row outputs keep guards intact."""
    rows, topk, hot, block = 17, 2048, 10240, 128
    logical_cpu = torch.arange(topk, dtype=torch.int32).repeat(rows, 1)
    logical_cpu[:, valid_count:] = -1
    logical = logical_cpu.npu()
    requests = torch.zeros(rows, dtype=torch.int32, device="npu")
    source = torch.arange(1, 33, dtype=torch.int32, device="npu")[None]
    resident = source + 131072
    hot_table = torch.arange(1, hot // block + 1, dtype=torch.int32, device="npu")[None]
    tags = torch.full((1, hot), -1, dtype=torch.int32, device="npu")
    order_cpu = torch.arange(hot, dtype=torch.int16)[None]
    order = order_cpu.npu()
    out, resolved, sh, sd = [torch.empty_like(logical) for _ in range(4)]
    attention_backing = torch.full((rows, topk + 8), -73, dtype=torch.int32, device="npu")
    attention = attention_backing[:, :topk]
    count_backing = torch.full((rows * 2,), -73, dtype=torch.int32, device="npu")
    counts = count_backing[::2]
    swaps = torch.empty(rows, dtype=torch.int32, device="npu")
    errors = torch.empty((rows, 8), dtype=torch.int32, device="npu")
    live = torch.tensor([rows], dtype=torch.int32, device="npu")

    def forward():
        torch.ops._C_ascend.hisparse_resolve_residency(
            logical,
            hot_table,
            requests,
            None,
            source,
            resident,
            live,
            tags,
            order,
            out,
            resolved,
            errors,
            attention,
            counts,
            sh,
            sd,
            swaps,
            None,
            None,
            33 * block,
            block,
            block,
            block,
            0,
            256,
            8192,
            131106 * 256,
        )

    with _replay_graph(forward) as (graph, stream):
        with torch.npu.graph(graph, stream=stream):
            forward()
        for live_count in (rows, 3, rows):
            live.fill_(live_count)
            for _ in range(5):
                graph.replay()
            torch.npu.synchronize()
            expected_resolved = logical_cpu + block
            expected_out = logical_cpu + 131073 * block
            expected_attention = expected_out // block * 256 + expected_out % block
            for expected in (expected_resolved, expected_out, expected_attention):
                expected[:, valid_count:] = -1
                expected[live_count:] = -1
            torch.testing.assert_close(resolved.cpu(), expected_resolved)
            torch.testing.assert_close(out.cpu(), expected_out)
            torch.testing.assert_close(attention.cpu(), expected_attention)
            expected_counts = torch.zeros(rows, dtype=torch.int32)
            expected_counts[:live_count] = valid_count
            torch.testing.assert_close(counts.cpu(), expected_counts)
            assert torch.all(attention_backing[:, topk:] == -73)
            assert torch.all(count_backing[1::2] == -73)
            assert torch.all(swaps == 0) and torch.all(errors == 0)
            assert torch.all(tags == -1)
            torch.testing.assert_close(order.cpu(), order_cpu)


@requires_npu_graph
@_arch22_only
@pytest.mark.parametrize("capture,compact", [(True, False)])
def test_hisparse_resolve_residency_union_overflow_preserves_state(capture, compact):
    """An oversized MTP union must fail before evicting an existing Hot row."""
    logical = torch.arange(8, dtype=torch.int32, device="npu").view(2, 4)
    requests = torch.zeros(2, dtype=torch.int32, device="npu")
    table = torch.ones((1, 1), dtype=torch.int32, device="npu")
    tags = torch.tensor([[20, 21, 22, 23]], dtype=torch.int32, device="npu")
    lru = torch.arange(4, dtype=torch.int16)[None, :].npu()
    out, resolved, sh, sd = (torch.empty_like(logical) for _ in range(4))
    attention = torch.empty_like(logical) if compact else None
    counts, swaps = (torch.empty(2, dtype=torch.int32, device="npu") for _ in range(2))
    errors = torch.zeros((2, 8), dtype=torch.int32, device="npu")
    stats = torch.zeros(2, dtype=torch.int64, device="npu")
    original_tags, original_lru = tags.clone(), lru.clone()

    def forward():
        torch.ops._C_ascend.hisparse_resolve_residency(
            logical,
            table,
            requests,
            None,
            None,
            None,
            None,
            tags,
            lru,
            out,
            resolved,
            errors,
            attention,
            counts,
            sh,
            sd,
            swaps,
            None,
            stats,
            32,
            4,
            4,
            4,
            0,
            4,
            4,
            32 if compact else 0,
        )

    graph = None
    try:
        forward()
        torch.npu.synchronize()
        if capture:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                forward()
            graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(tags, original_tags)
        torch.testing.assert_close(lru, original_lru)
        assert errors[0, 0].item() != 0
        assert torch.all(out == -1).item()
        if attention is not None:
            assert torch.all(attention == -1).item()
        assert torch.all(counts == 0).item()
        assert torch.all(swaps == 0).item()
        assert torch.all(stats == 0).item()
    finally:
        torch.npu.synchronize()
        if graph is not None:
            graph.reset()


@requires_npu_graph
@_arch22_only
@pytest.mark.parametrize("compact,duplicate_tags", [(False, False), (True, False), (False, True)])
def test_hisparse_resolve_residency_coop_max_union_rows_overflow_preserves_state(compact, duplicate_tags):
    """TilingKey=1 cooperative and single-group paths enforce maxUnionRows < hot without mutating state."""
    block, topk, hot, max_union_rows, cols = 128, 512, 2048, 1024, 32
    rows = 3
    source = torch.arange(1, cols + 1, dtype=torch.int32, device="npu")[None, :]
    resident = torch.zeros((1, cols), dtype=torch.int32, device="npu")
    resident[0, 0] = 33  # Page 0 is resident; pages 1..cols-1 are cold.
    hot_table = torch.arange(1, hot // block + 1, dtype=torch.int32, device="npu")[None, :]
    requests = torch.zeros(rows, dtype=torch.int32, device="npu")
    states = torch.zeros(1, dtype=torch.int32, device="npu")

    if duplicate_tags:
        # Exactly 1024 distinct cold tokens (<= max_union_rows), plus 1 duplicate tag slot -> totalHits + misses = 1025.
        row0 = torch.cat((torch.arange(0, 128, dtype=torch.int32), torch.arange(128, 512, dtype=torch.int32)))
        row1 = torch.arange(512, 1024, dtype=torch.int32)
        row2 = torch.cat((torch.arange(1024, 1152, dtype=torch.int32), torch.arange(0, 384, dtype=torch.int32)))
        logical = torch.stack((row0, row1, row2)).npu()
        tags = torch.full((1, hot), -1, dtype=torch.int32, device="npu")
        first_cold_host = int(source[0, 1].item()) * block  # logical token 128
        tags[0, 0] = first_cold_host
        tags[0, 1] = first_cold_host
        expected_err = 1025
    else:
        # 128 resident tokens + 1408 distinct cold tokens: max_union_rows (1024) < 1408 < hot (2048).
        logical = torch.arange(rows * topk, dtype=torch.int32, device="npu").view(rows, topk)
        tags = torch.full((1, hot), -1, dtype=torch.int32, device="npu")
        first_cold_host = int(source[0, 1].item()) * block
        tags[0, :64] = torch.arange(first_cold_host, first_cold_host + 64, dtype=torch.int32, device="npu")
        tags[0, 64:128] = torch.arange(20000, 20064, dtype=torch.int32, device="npu")
        expected_err = 1408

    gen = torch.Generator().manual_seed(71)
    lru = torch.randperm(hot, generator=gen, dtype=torch.int64).to(torch.int16)[None, :].npu()
    original_tags, original_lru = tags.clone(), lru.clone()

    out, resolved, sh, sd, attention = (torch.empty_like(logical) for _ in range(5))
    counts, swaps = (torch.empty(rows, dtype=torch.int32, device="npu") for _ in range(2))
    errors = torch.zeros((rows, 8), dtype=torch.int32, device="npu")
    stats = torch.zeros(2, dtype=torch.int64, device="npu")
    host_rows = (cols + 64) * block
    attn_cap = 64 * block if compact else 0

    def forward():
        torch.ops._C_ascend.hisparse_resolve_residency(
            logical,
            hot_table,
            requests,
            states,
            source,
            resident,
            None,
            tags,
            lru,
            out,
            resolved,
            errors,
            attention,
            counts,
            sh,
            sd,
            swaps,
            None,
            stats,
            host_rows,
            block,
            block,
            block,
            0,
            block,
            max_union_rows,
            attn_cap,
        )

    with _replay_graph(forward) as (graph, stream):
        torch.testing.assert_close(tags, original_tags)
        torch.testing.assert_close(lru, original_lru)
        assert errors[0, 0].item() == expected_err
        assert torch.all(errors[1:, 0] == 0).item()
        assert torch.all(out == -1).item()
        assert torch.all(attention == -1).item()
        assert torch.all(counts == 0).item()
        assert torch.all(swaps == 0).item()
        assert torch.all(stats == 0).item()

        errors.zero_()
        out.fill_(99)
        attention.fill_(99)
        counts.fill_(99)
        swaps.fill_(99)
        with torch.npu.graph(graph, stream=stream):
            forward()
        errors.zero_()
        out.fill_(99)
        attention.fill_(99)
        counts.fill_(99)
        swaps.fill_(99)
        stats.zero_()
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(tags, original_tags)
        torch.testing.assert_close(lru, original_lru)
        assert errors[0, 0].item() == expected_err
        assert torch.all(errors[1:, 0] == 0).item()
        assert torch.all(out == -1).item()
        assert torch.all(attention == -1).item()
        assert torch.all(counts == 0).item()
        assert torch.all(swaps == 0).item()
        assert torch.all(stats == 0).item()

    if not duplicate_tags and not compact:
        # Also exercise TilingKey=1 ProcessSingleGroupVec (G=26 > blockDim/2): group 0 overflows while 1..25 succeed.
        g_count = 26
        batch_rows = 3 + (g_count - 1)
        logical_b_cpu = torch.zeros((batch_rows, topk), dtype=torch.int32)
        logical_b_cpu[:3] = torch.arange(3 * topk, dtype=torch.int32).view(3, topk)
        for g in range(1, g_count):
            logical_b_cpu[2 + g] = torch.arange(128, 128 + topk, dtype=torch.int32)
        req_b_cpu = torch.cat((torch.zeros(3, dtype=torch.int32), torch.arange(1, g_count, dtype=torch.int32)))
        states_b_cpu = torch.arange(g_count, dtype=torch.int32)
        source_b_cpu = torch.arange(1, g_count * cols + 1, dtype=torch.int32).view(g_count, cols)
        resident_b_cpu = torch.zeros((g_count, cols), dtype=torch.int32)
        resident_b_cpu[:, 0] = 2000 + torch.arange(g_count, dtype=torch.int32)
        hot_table_b_cpu = torch.arange(1, g_count * (hot // block) + 1, dtype=torch.int32).view(g_count, -1)
        tags_b_cpu = torch.full((g_count, hot), -1, dtype=torch.int32)
        lru_b_cpu = torch.arange(hot, dtype=torch.int16).repeat(g_count, 1)

        expected_tail = reference(
            logical_b_cpu[3:],
            req_b_cpu[3:] - 1,
            torch.arange(g_count - 1, dtype=torch.int32),
            source_b_cpu[1:],
            resident_b_cpu[1:],
            hot_table_b_cpu[1:],
            tags_b_cpu[1:],
            lru_b_cpu[1:],
            block,
        )

        logical_b, req_b, states_b, source_b, resident_b, hot_table_b = (
            t.npu() for t in (logical_b_cpu, req_b_cpu, states_b_cpu, source_b_cpu, resident_b_cpu, hot_table_b_cpu)
        )
        tags_b, lru_b = tags_b_cpu.npu(), lru_b_cpu.npu()
        out_b, resolved_b, sh_b, sd_b, attn_b = (torch.empty_like(logical_b) for _ in range(5))
        counts_b, swaps_b = (torch.empty(batch_rows, dtype=torch.int32, device="npu") for _ in range(2))
        errors_b = torch.zeros((batch_rows, 8), dtype=torch.int32, device="npu")
        stats_b = torch.zeros(2, dtype=torch.int64, device="npu")

        torch.ops._C_ascend.hisparse_resolve_residency(
            logical_b,
            hot_table_b,
            req_b,
            states_b,
            source_b,
            resident_b,
            None,
            tags_b,
            lru_b,
            out_b,
            resolved_b,
            errors_b,
            attn_b,
            counts_b,
            sh_b,
            sd_b,
            swaps_b,
            None,
            stats_b,
            (g_count * cols + 64) * block,
            block,
            block,
            block,
            0,
            block,
            max_union_rows,
            0,
        )
        torch.npu.synchronize()
        torch.testing.assert_close(tags_b[0].cpu(), tags_b_cpu[0])
        torch.testing.assert_close(lru_b[0].cpu(), lru_b_cpu[0])
        assert errors_b[0, 0].item() == 1408
        assert torch.all(out_b[:3] == -1).item()
        assert torch.all(attn_b[:3] == -1).item()
        assert torch.all(counts_b[:3] == 0).item()
        assert torch.all(swaps_b[:3] == 0).item()
        torch.testing.assert_close(out_b[3:].cpu(), expected_tail[0])
        torch.testing.assert_close(counts_b[3:].cpu(), expected_tail[1])
        torch.testing.assert_close(swaps_b[3:].cpu(), expected_tail[4])
        torch.testing.assert_close(tags_b[1:].cpu(), expected_tail[5])
        torch.testing.assert_close(lru_b[1:].cpu(), expected_tail[6])
        torch.testing.assert_close(stats_b.cpu(), expected_tail[7])


@requires_npu_graph
@_arch22_only
@pytest.mark.parametrize("group_count", [3, 5])
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("topk,hot", [(512, 2048), (2176, 4096)])
def test_hisparse_resolve_residency_coop_multigroup_matches_reference(group_count, compact, topk, hot):
    """Multi-group TilingKey=1 cooperative waves (including remainder idle AIVs) match the torch oracle.

    top-k 2176 (GLM-5.3-Flash) leaves a partial last 512-wide tile in every row. The hot size grows with it so
    that the random three-row group stays within the per-group union limit, which is ``hot``.
    """
    block, cols = 128, 32
    row_counts = [1 + (g % 3) for g in range(group_count)]
    active_rows = sum(row_counts)
    padded_rows = active_rows + 2
    generator = torch.Generator().manual_seed(101 + group_count)

    state_cpu = torch.randperm(group_count, generator=generator).to(torch.int32)
    source_cpu = torch.arange(1, group_count * cols + 1, dtype=torch.int32).view(group_count, cols)
    hot_table_cpu = torch.arange(1, group_count * (hot // block) + 1, dtype=torch.int32).view(group_count, -1)
    resident_cpu = torch.zeros((group_count, cols), dtype=torch.int32)
    for g in range(group_count):
        st = int(state_cpu[g])
        if g == 0:
            # All pages resident for group 0 (exercises per-group resident handling alongside cold groups).
            resident_cpu[st] = 4000 + g * cols + torch.arange(cols, dtype=torch.int32)
        else:
            resident_cpu[st, :2] = 4000 + g * cols + torch.arange(2, dtype=torch.int32)

    requests_cpu = torch.full((padded_rows,), group_count - 1, dtype=torch.int32)
    logical_cpu = torch.randint(-1, cols * block, (padded_rows, topk), generator=generator, dtype=torch.int32)
    cursor = 0
    for g, cnt in enumerate(row_counts):
        requests_cpu[cursor : cursor + cnt] = g
        if g == 1:
            # Keep misses <= 64 on group 1 (scattered tag update path) while other cold groups exceed 64 (bulk UB RMW).
            logical_cpu[cursor : cursor + cnt] = torch.randint(
                0, 3 * block, (cnt, topk), generator=generator, dtype=torch.int32
            )
            logical_cpu[cursor : cursor + cnt, 40:] = -1
        logical_cpu[cursor, :4] = torch.tensor([-1, -(2**31), cols * block, 0], dtype=torch.int32)
        cursor += cnt

    dgi_init = torch.full((group_count, hot), -1, dtype=torch.int32)
    lru_init = torch.stack([torch.randperm(hot, generator=generator) for _ in range(group_count)]).to(torch.int16)
    for g in range(group_count):
        st = int(state_cpu[g])
        seeded_slots = torch.randperm(hot, generator=generator)[:96]
        seeded_hosts = (source_cpu[g, 2] * block) + torch.arange(96, dtype=torch.int32)
        dgi_init[st, seeded_slots] = seeded_hosts

    live_logical = logical_cpu.clone()
    live_logical[active_rows:] = -1
    live_requests = requests_cpu.clone()
    live_requests[active_rows:] = -1
    expected = reference(
        live_logical,
        live_requests,
        state_cpu,
        source_cpu,
        resident_cpu,
        hot_table_cpu,
        dgi_init,
        lru_init,
        block,
    )

    logical = logical_cpu.npu()
    requests = requests_cpu.npu()
    states = state_cpu.npu()
    source = source_cpu.npu()
    resident = resident_cpu.npu()
    hot_table = hot_table_cpu.npu()
    tags = dgi_init.npu()
    lru = lru_init.npu()
    valid_rows = torch.tensor([active_rows], dtype=torch.int32, device="npu")
    out, resolved, sh, sd, attention = (torch.empty_like(logical) for _ in range(5))
    counts, swaps = (torch.empty(padded_rows, dtype=torch.int32, device="npu") for _ in range(2))
    errors = torch.empty((padded_rows, 8), dtype=torch.int32, device="npu")
    stats = torch.zeros(2, dtype=torch.int64, device="npu")
    stride = 256
    capacity = (4000 + (group_count + 1) * cols) * stride if compact else 0

    def forward():
        torch.ops._C_ascend.hisparse_resolve_residency(
            logical,
            hot_table,
            requests,
            states,
            source,
            resident,
            valid_rows,
            tags,
            lru,
            out,
            resolved,
            errors,
            attention,
            counts,
            sh,
            sd,
            swaps,
            None,
            stats,
            (group_count * cols + 64) * block,
            block,
            block,
            block,
            0,
            stride,
            hot,
            capacity,
        )

    with _replay_graph(forward) as (graph, stream):
        with torch.npu.graph(graph, stream=stream):
            forward()
        tags.copy_(dgi_init)
        lru.copy_(lru_init)
        stats.zero_()
        errors.fill_(77)
        graph.replay()
        torch.npu.synchronize()

    assert torch.all(errors[:, 0].cpu() == 0).item()
    expected_out, expected_counts, exp_sh, exp_sd, exp_sc, exp_tags, exp_lru, exp_stats = expected
    expected_attn = torch.where(expected_out >= 0, expected_out // block * stride + expected_out % block, -1)
    if compact:
        compacted = torch.full_like(expected_attn, -1)
        for r in range(padded_rows):
            kept = expected_attn[r][expected_attn[r] >= 0]
            compacted[r, : kept.numel()] = kept
        expected_attn = compacted
    torch.testing.assert_close(out.cpu(), expected_out)
    torch.testing.assert_close(attention.cpu(), expected_attn)
    torch.testing.assert_close(counts.cpu(), expected_counts)
    torch.testing.assert_close(swaps.cpu(), exp_sc)
    for r in range(padded_rows):
        n = int(exp_sc[r])
        torch.testing.assert_close(sh[r, :n].cpu(), exp_sh[r, :n])
        torch.testing.assert_close(sd[r, :n].cpu(), exp_sd[r, :n])
    torch.testing.assert_close(tags.cpu(), exp_tags)
    torch.testing.assert_close(lru.cpu(), exp_lru)
    torch.testing.assert_close(stats.cpu(), exp_stats)


def _make_two_segment_rows(
    gen: torch.Generator, bs: int, rows_per_req: int, topk: int, max_token: int, *, short_tail: bool = False
) -> torch.Tensor:
    """Build native 2-segment ascending Indexer rows [sorted GT | sorted EQ | -1...]."""
    logical = torch.full((bs * rows_per_req, topk), -1, dtype=torch.int32)
    pool_size = min(max_token, max(topk * 2, topk + 128))
    for req in range(bs):
        req_pool = torch.randperm(max_token, generator=gen)[:pool_size]
        for rr in range(rows_per_req):
            vl = topk - 7 if (short_tail and rr == rows_per_req - 1 and topk > 16) else topk
            picks = req_pool[torch.randperm(pool_size, generator=gen)[:vl]].tolist()
            sp = max(1, vl - 13)
            if sp % 4 == 0:
                sp -= 1
            ordered = sorted(picks[:sp]) + sorted(picks[sp:])
            logical[req * rows_per_req + rr, :vl] = torch.tensor(ordered, dtype=torch.int32)
    return logical


def _make_unified_state(
    bs: int,
    rows_per_req: int | list[int],
    topk: int,
    hot_size: int,
    block: int,
    *,
    src_cols: int | None = None,
    attn_stride: int | None = None,
    has_resident: bool = True,
    overlap: bool = False,
    seed: int = SEED,
    short_tail: bool = False,
    logical_cpu: torch.Tensor | None = None,
) -> SimpleNamespace:
    req_lens = [rows_per_req] * bs if isinstance(rows_per_req, int) else list(rows_per_req)
    rows = sum(req_lens)
    hot_pages = (hot_size + block - 1) // block
    src_cols = src_cols or max(64, (topk * 4 + block - 1) // block)
    attn_stride = block if attn_stride is None else attn_stride
    hot_blocks = bs * hot_pages + 32
    dev = torch.device("npu")

    source_cpu = torch.arange(1, bs * src_cols + 1, dtype=torch.int32).view(bs, src_cols)
    resident_cpu = torch.zeros((bs, src_cols), dtype=torch.int32) if has_resident else None
    hot_table_cpu = torch.arange(0, bs * hot_pages, dtype=torch.int32).view(bs, hot_pages)
    if logical_cpu is None:
        gen = torch.Generator().manual_seed(seed)
        logical_cpu = torch.cat(
            [_make_two_segment_rows(gen, 1, n, topk, src_cols * block, short_tail=short_tail) for n in req_lens]
        )
    starts_list = [0]
    req_ids: list[int] = []
    for r, n in enumerate(req_lens):
        starts_list.append(starts_list[-1] + n)
        req_ids.extend([r] * n)

    return SimpleNamespace(
        bs=bs,
        rows=rows,
        req_lens=req_lens,
        topk=topk,
        hot_size=hot_size,
        block=block,
        hot_pages=hot_pages,
        hot_blocks=hot_blocks,
        src_cols=src_cols,
        host_rows=(bs * src_cols + 64) * block,
        hot_rows=hot_blocks * block,
        attn_stride=attn_stride,
        attn_cap=hot_blocks * attn_stride + attn_stride if overlap else 0,
        overlap=overlap,
        source_cpu=source_cpu,
        resident_cpu=resident_cpu,
        hot_table_cpu=hot_table_cpu,
        logical_cpu=logical_cpu,
        source=source_cpu.to(dev),
        resident=resident_cpu.to(dev) if resident_cpu is not None else None,
        hot_table=hot_table_cpu.to(dev),
        logical=logical_cpu.to(dev),
        dgi=torch.full((bs, hot_size), -1, dtype=torch.int32, device=dev),
        cached=torch.full((bs, hot_size), -1, dtype=torch.int32, device=dev),
        lru=torch.arange(hot_size, dtype=torch.int16).view(1, hot_size).repeat(bs, 1).contiguous().to(dev),
        starts=torch.tensor(starts_list, dtype=torch.int32, device=dev),
        requests=torch.tensor(req_ids, dtype=torch.int32, device=dev),
        states=torch.arange(bs, dtype=torch.int32, device=dev),
        physical=torch.full((rows, topk), -9, dtype=torch.int32, device=dev),
        attention=torch.full((rows, topk), -9, dtype=torch.int32, device=dev),
        counts=torch.full((rows,), -9, dtype=torch.int32, device=dev),
        resolved=torch.full((rows, topk + (8 if overlap else 0)), -9, dtype=torch.int32, device=dev),
        errors=torch.full((rows, 8), 5, dtype=torch.int32, device=dev),
        sh=torch.full((rows, topk), -9, dtype=torch.int32, device=dev),
        sd=torch.full((rows, topk), -9, dtype=torch.int32, device=dev),
        sc=torch.full((rows,), -9, dtype=torch.int32, device=dev),
        stats=torch.zeros((2,), dtype=torch.int64, device=dev),
    )


def _call_unified(
    s: SimpleNamespace,
    *,
    with_swap: bool = True,
    with_stats: bool = True,
    union_rows: int | None = None,
    seq_lens: torch.Tensor | None = None,
    slot_mapping: torch.Tensor | None = None,
    counts: torch.Tensor | None = None,
    sync: bool = True,
) -> None:
    op = _resolve_op().c8 if s.overlap else _resolve_op()
    op(
        s.logical,
        s.hot_table,
        s.requests,
        s.states,
        s.source,
        s.resident,
        None,
        s.dgi,
        s.lru,
        s.physical,
        s.resolved,
        s.errors,
        s.attention,
        s.counts if counts is None else counts,
        s.sh if with_swap else None,
        s.sd if with_swap else None,
        s.sc if with_swap else None,
        None,
        s.stats if with_stats else None,
        s.host_rows,
        s.block,
        s.block,
        s.block if s.resident is not None else 0,
        0,
        s.attn_stride,
        s.hot_size if union_rows is None else union_rows,
        s.attn_cap,
        s.cached,
        s.starts,
        seq_lens,
        slot_mapping,
        s.bs,
        s.hot_rows,
    )
    if sync:
        torch.npu.synchronize()


def _assert_unified_invariants(
    s: SimpleNamespace,
    *,
    counts_cpu: torch.Tensor | None = None,
    reqs: list[int] | None = None,
) -> None:
    """Verify exact logical-to-physical mapping and Hot/LRU/cached_tokens invariants."""
    phys_cpu = s.physical.cpu()
    attn_cpu = s.attention.cpu()
    cnt_cpu = s.counts.cpu() if counts_cpu is None else counts_cpu
    dgi_cpu, ct_cpu, lru_cpu = s.dgi.cpu(), s.cached.cpu(), s.lru.cpu()
    starts = [0]
    for n in s.req_lens:
        starts.append(starts[-1] + n)

    for req in range(s.bs) if reqs is None else reqs:
        assert sorted(lru_cpu[req].tolist()) == list(range(s.hot_size))
        slot_to_host: dict[int, int] = {}
        for slot in range(s.hot_size):
            tag, tok = int(dgi_cpu[req, slot]), int(ct_cpu[req, slot])
            if tag < 0:
                assert tok == -1
            else:
                assert tok >= 0 and tag == int(s.source_cpu[req, tok // s.block]) * s.block + (tok % s.block)
                slot_to_host[int(s.hot_table_cpu[req, slot // s.block]) * s.block + (slot % s.block)] = tag

        for row in range(starts[req], starts[req + 1]):
            in_toks = [int(t) for t in s.logical_cpu[row].tolist() if t >= 0]
            assert int(cnt_cpu[row]) == len(in_toks)
            phys_vals, attn_vals = phys_cpu[row].tolist(), attn_cpu[row].tolist()
            assert all(p < 0 for p in phys_vals[len(in_toks) :])
            for col, tok in enumerate(in_toks):
                p = int(phys_vals[col])
                assert p >= 0
                pg, off = divmod(tok, s.block)
                res_blk = int(s.resident_cpu[req, pg]) if s.resident_cpu is not None else -1
                if res_blk > 0:
                    assert p == res_blk * s.block + off
                else:
                    assert slot_to_host.get(p) == int(s.source_cpu[req, pg]) * s.block + off
                assert int(attn_vals[col]) == (p // s.block) * s.attn_stride + (p % s.block)
            if s.overlap:
                assert all(a < 0 for a in attn_vals[len(in_toks) :])


@_a5_only
@pytest.mark.parametrize(
    ("block", "topk", "hot_size", "overlap"),
    [
        (128, 2048, 8192, True),
        (64, 1024, 4096, False),
        (96, 512, 1024, True),
        (128, 2048, 24576, True),
        (64, 2048, 24576, False),
        (96, 1024, 20480, False),
    ],
)
def test_hisparse_resolve_residency_a5_unified_cached_tokens(block, topk, hot_size, overlap):
    """Verify all 6 unified A5 TilingKeys (Fixed128/Pow2/General x <=16K/>16K..32K) and C8 overlap."""
    s = _make_unified_state(
        2,
        4,
        topk,
        hot_size,
        block,
        src_cols=max(128, (topk * 4 + block - 1) // block),
        attn_stride=block + 16,
        overlap=overlap,
        seed=SEED + block + topk + hot_size,
        short_tail=True,
    )
    for r in range(s.bs):
        s.resident_cpu[r, :4] = s.hot_pages * s.bs + r * 8 + torch.arange(1, 5, dtype=torch.int32)
    s.resident = s.resident_cpu.npu()

    _call_unified(s)
    assert torch.all(s.errors.cpu() == 0).item()
    assert int(s.stats[1].item()) == int(s.sc.sum().item()) > 0
    _assert_unified_invariants(s)


@_a5_only
@pytest.mark.parametrize("by_request", [True, False])
def test_hisparse_a5_unified_urma_c8_split(by_request):
    """Consume native MTP3 swap outputs and distinguish exact and request-aligned budgets."""
    from vllm_ascend.hisparse.urma_copy import UrmaDescriptorFrame, allocate_descriptor_bank
    from vllm_ascend.ops.triton.hisparse import build_urma_descriptors
    from vllm_ascend.ops.triton.urma_c8_split import build_residual, partition

    topk, limit, width = 2048, 3072, 656
    # Each request has four queries sharing all selected tokens. Compact
    # zero-count queries still need signed duplicate reads in the C8 tail.
    logical = torch.arange(topk, dtype=torch.int32).repeat(12, 1)
    s = _make_unified_state(3, 4, topk, 8192, 128, attn_stride=144, overlap=True, logical_cpu=logical)
    bindings = [(None, (i + 1) << 36, (i + 4) << 36, 7 << 36) for i in range(3)]
    layouts = [(s.host_rows, s.hot_rows, width, s.block, s.attn_stride * width)] * 3
    bank = allocate_descriptor_bank("npu", s.sh.numel())
    residual = torch.empty_like(s.resolved)
    owner = torch.empty(s.hot_rows, device="npu", dtype=torch.int32)
    capped = torch.empty_like(s.sc)
    for cold in (True, False):
        _call_unified(s)
        assert not s.errors.cpu().any()
        counts = s.sc.cpu()
        assert counts.view(3, 4).sum(dim=1).tolist() == [topk if cold else 0] * 3
        original = s.resolved.cpu()
        if by_request:
            build_urma_descriptors(
                s.sh,
                s.sd,
                s.sc,
                bank,
                bindings,
                layouts,
                request_split=(s.requests, s.starts[-1:], s.resolved, residual, limit),
            )
        else:
            selected = partition(s.sh, s.sd, s.sc, capped, owner, s.host_rows, s.hot_rows, limit)
            build_urma_descriptors(s.sh, s.sd, selected, bank, bindings, layouts)
            build_residual(s.resolved, s.attention, owner, residual, s.hot_rows, s.attn_stride, s.block)

        used = (topk if by_request else limit) if cold else 0
        for packet in bank.cpu():
            frame = UrmaDescriptorFrame(packet, s.sh.numel())
            assert frame.columns(frame.npu)[3].tolist() == [used]
        # Derive the reference from dense destination IDs, independently of
        # query order, physical slot allocation and the attention page gaps.
        keep = torch.arange(topk) < counts[:, None]
        prefetched = torch.zeros(s.hot_rows, dtype=torch.bool)
        prefetched[s.sd.cpu()[keep][:used].long()] = True
        expected = original[:, :topk].masked_fill(prefetched[s.physical.cpu().long()], -1)
        actual = residual.cpu()
        assert torch.equal(actual[:, :topk], expected)
        assert int((expected >= 0).sum()) == int(counts.sum()) - used
        assert int((expected < -1).sum()) == 3 * (int(counts.sum()) - used)
        bits = (expected != -1).reshape(s.rows, 2, 32, 32).any(dim=-1).long() << torch.arange(32)
        assert torch.equal(actual[:, topk : topk + 2], bits.sum(dim=-1).int())
        assert torch.equal(s.resolved.cpu(), original)


@_a5_only
def test_hisparse_resolve_residency_a5_unified_32k_missing_page_fails_closed():
    """Verify real 32K (32768) workspace init and hot-page checks covering slot 32767."""
    bs, rows_per_req, topk, hot_size, block = 2, 4, 2048, 32768, 128
    ws = ResolverWorkspace(
        bs * rows_per_req,
        hot_size,
        rows_per_req * topk,
        torch.device("npu"),
        max_topk=topk,
        overlap=True,
        cached_tokens_requests=bs,
    )
    assert ws.fast_residency_resolver is not None
    s = _make_unified_state(bs, rows_per_req, topk, hot_size, block, src_cols=256, seed=SEED + 32768)
    base_ht = s.hot_table.clone()

    for bad_page in (0, 1, 7, 31, s.hot_pages // 2, s.hot_pages - 1):
        s.hot_table = base_ht.clone()
        s.hot_table[0, bad_page] = s.hot_blocks + 5
        s.dgi.fill_(-1)
        s.cached.fill_(-1)
        s.lru = torch.arange(hot_size, dtype=torch.int16).view(1, hot_size).repeat(bs, 1).contiguous().npu()
        bad_slot = hot_size - 1 if bad_page == s.hot_pages - 1 else bad_page * block
        s.lru[0, 0], s.lru[0, bad_slot] = s.lru[0, bad_slot].clone(), s.lru[0, 0].clone()
        dgi0, ct0, lru0 = s.dgi.clone(), s.cached.clone(), s.lru.clone()
        s.errors.zero_()
        _call_unified(s, with_swap=False, with_stats=False, union_rows=rows_per_req * topk)
        assert int(s.errors[0, 0].item()) == -1 and int(s.errors[rows_per_req, 0].item()) == 0
        assert torch.equal(s.dgi[0], dgi0[0]) and torch.equal(s.cached[0], ct0[0]) and torch.equal(s.lru[0], lru0[0])


@_a5_only
@requires_npu_graph
def test_hisparse_resolve_residency_a5_unified_graph_cross_stream_and_no_resident():
    """Verify NPUGraph capture with cross-stream wait, resident=None, strided valid_counts, and C8 overlap."""
    s = _make_unified_state(
        2, 4, 1024, 4096, 128, src_cols=128, has_resident=False, overlap=True, seed=SEED + 99, short_tail=True
    )
    dgi0, ct0, lru0 = s.dgi.clone(), s.cached.clone(), s.lru.clone()
    counts_buf = torch.full((s.rows, 3), -5, dtype=torch.int32, device="npu")
    counts_strided = counts_buf[:, 0]

    def forward():
        _call_unified(s, with_swap=False, with_stats=False, counts=counts_strided, sync=False)

    side = torch.npu.Stream()
    with _replay_graph(forward) as (graph, stream):
        with torch.npu.graph(graph, stream=stream):
            ev_fork, ev_join = torch.npu.Event(), torch.npu.Event()
            ev_fork.record(stream)
            side.wait_event(ev_fork)
            with torch.npu.stream(side):
                ev_join.record(side)
            stream.wait_event(ev_join)
            forward()
        s.dgi.copy_(dgi0)
        s.cached.copy_(ct0)
        s.lru.copy_(lru0)
        counts_buf.fill_(-5)
        graph.replay()
        torch.npu.synchronize()

    assert torch.all(s.errors.cpu() == 0).item() and torch.all(counts_buf[:, 1:].cpu() == -5).item()
    _assert_unified_invariants(s, counts_cpu=counts_strided.cpu())


@_a5_only
def test_hisparse_resolve_residency_a5_unified_ops_fallback_sync_and_empty_req():
    """Verify HiSparseNPUOps fast -> fallback auto-sync -> fast round-trip and leading-empty-request fallback."""
    s = _make_unified_state(2, 2, 512, 2048, 128, src_cols=64, seed=SEED + 5)
    dev = torch.device("npu")
    host_cache = torch.empty((s.host_rows, 8), dtype=torch.uint8)
    hot_cache = torch.empty((s.hot_blocks, s.block, 8), dtype=torch.uint8, device=dev)
    ws = ResolverWorkspace(s.rows, s.hot_size, s.hot_size, dev, max_topk=s.topk, cached_tokens_requests=s.bs)
    ops = HiSparseNPUOps(cast(Any, None), ws)
    logical2 = _make_two_segment_rows(
        torch.Generator().manual_seed(SEED + 6), s.bs, 2, s.topk, s.src_cols * s.block
    ).to(dev)

    def _call_ops(log_in, req_in, fast_in, *, out_phys=s.physical, sc_out=s.sc):
        ops.fast_residency_inputs = fast_in
        r_cnt = log_in.size(0)
        ops.hisparse_resolve_residency(
            host_cache,
            hot_cache,
            s.hot_table,
            log_in,
            out_phys[:r_cnt],
            s.dgi,
            s.lru,
            s.states,
            s.hot_size,
            s.hot_size,
            s.stats,
            None,
            s.block,
            req_in,
            s.source,
            s.block,
            None,
            s.sh[:r_cnt],
            s.sd[:r_cnt],
            sc_out[:r_cnt],
            s.resident,
            s.block,
        )
        torch.npu.synchronize()

    # Step 1: fast path populates Hot cache from cold miss.
    _call_ops(s.logical, s.requests, (s.starts, None, None))
    assert ops.fast_residency_inputs is None and int(s.sc.sum().item()) > 0
    # Step 2: legacy fallback loads logical2; HiSparseNPUOps must auto-sync cached_tokens.
    _call_ops(logical2, s.requests, None)
    assert int(s.sc.sum().item()) > 0 and not hasattr(s.dgi, "_ascend_cached_tokens")
    # Step 3: fast path re-runs logical2 without resetting cache -> 100% Hot hits (0 misses).
    misses_before = int(s.stats[1].item())
    _call_ops(logical2, s.requests, (s.starts, None, None))
    assert int(s.sc.sum().item()) == 0 and int(s.stats[1].item()) == misses_before
    # Step 4: leading empty request (starts=[0, 0, 1], rows=1) falls back cleanly and overwrites row 0.
    phys_s = torch.full((1, s.topk), -9, dtype=torch.int32, device=dev)
    sc_s = torch.full((1,), -9, dtype=torch.int32, device=dev)
    empty_starts = torch.tensor([0, 0, 1], dtype=torch.int32, device=dev)
    _call_ops(
        logical2[2:3],
        torch.tensor([1], dtype=torch.int32, device=dev),
        (empty_starts, None, None),
        out_phys=phys_s,
        sc_out=sc_s,
    )
    assert torch.all(phys_s.cpu() >= 0).item() and int(sc_s[0].item()) == 0


@_a5_only
@pytest.mark.parametrize(
    "bad_tokens",
    [
        (0, 6_000_000),
        (0x40000005,),
        (10, 0x20400000, 5),
        tuple([0, 0x40000001] + list(range(2, 128))),
    ],
    ids=["gt-1m", "bit30-set", "two-seg-float-wrap", "prefix-bit30-set"],
)
def test_hisparse_resolve_residency_a5_unified_out_of_range_token_fails_closed(bad_tokens):
    """Verify out-of-range / bit-30 / float-wrap logical tokens fail closed without corrupting peers."""
    logical_cpu = torch.full((2, 128), -1, dtype=torch.int32)
    for col, tok in enumerate(bad_tokens):
        logical_cpu[0, col] = tok
    logical_cpu[1, :] = torch.arange(128, dtype=torch.int32)
    s = _make_unified_state(2, 1, 128, 4096, 128, src_cols=64, logical_cpu=logical_cpu)
    dgi0, ct0, lru0 = s.dgi.clone(), s.cached.clone(), s.lru.clone()

    _call_unified(s, with_stats=False)
    assert int(s.errors[0, 0].item()) == -1 and torch.all(s.errors[0, 1:].cpu() == 0).item()
    assert torch.equal(s.dgi[0], dgi0[0]) and torch.equal(s.cached[0], ct0[0]) and torch.equal(s.lru[0], lru0[0])
    assert torch.all(s.physical[0].cpu() == -1).item() and torch.all(s.attention[0].cpu() == -1).item()
    assert int(s.counts[0].item()) == 0 and int(s.sc[0].item()) == 0
    assert torch.all(s.errors[1].cpu() == 0).item() and int(s.counts[1].item()) == 128


@_a5_only
@pytest.mark.parametrize("req_rows", [(9, 2), (2, 9)], ids=["first-exceeds", "second-exceeds"])
def test_hisparse_resolve_residency_a5_unified_row_limit_exceeded_fails_closed(req_rows):
    """Active request with end - first > 8 must report errors[first, 0] == -1 without corrupting peers."""
    bad_req = 0 if req_rows[0] > 8 else 1
    ok_req = 1 - bad_req
    bounds = [0, req_rows[0], sum(req_rows)]
    bf, be, of, oe = bounds[bad_req], bounds[bad_req + 1], bounds[ok_req], bounds[ok_req + 1]

    s = _make_unified_state(
        2, list(req_rows), 128, 4096, 128, src_cols=64, seed=SEED + 908 + req_rows[0], short_tail=True
    )
    s.resident_cpu[ok_req, 0] = s.bs * s.hot_pages + 1
    s.resident = s.resident_cpu.npu()
    dgi0, ct0, lru0 = s.dgi.clone(), s.cached.clone(), s.lru.clone()

    _call_unified(s, with_stats=False)
    err = s.errors.cpu()
    assert int(err[bf, 0].item()) == -1 and torch.all(err[bf, 1:] == 0).item()
    assert torch.all(err[bf + 1 : be] == 0).item()
    assert torch.all(s.physical[bf:be].cpu() == -1).item() and torch.all(s.attention[bf:be].cpu() == -1).item()
    assert torch.all(s.counts[bf:be].cpu() == 0).item() and torch.all(s.sc[bf:be].cpu() == 0).item()
    assert torch.all(s.sh[bf:be].cpu() == -1).item() and torch.all(s.sd[bf:be].cpu() == -1).item()
    assert torch.equal(s.dgi[bad_req], dgi0[bad_req]) and torch.equal(s.cached[bad_req], ct0[bad_req])
    assert torch.equal(s.lru[bad_req], lru0[bad_req]) and torch.all(err[of:oe] == 0).item()
    _assert_unified_invariants(s, reqs=[ok_req])


@_a5_only
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_hisparse_resolve_residency_a5_unified_write_slots_and_masked_rows(slot_dtype):
    """Verify real seq_lens + int32/int64 slot_mapping causal boundaries, masked rows, and seq_lens < rows."""
    bs, rpr, topk, hot_size, block = 2, 4, 256, 2048, 128
    seq_lens_cpu = torch.tensor([516, 388], dtype=torch.int32)
    wb = bs * (hot_size // block) + 5
    slots_cpu = torch.tensor(
        [
            wb * block + 1,
            wb * block + 2,
            -1,
            wb * block + 4,
            7,
            (wb + 1) * block + 1,
            (wb + 1) * block + 2,
            (wb + 1) * block + 3,
        ],
        dtype=slot_dtype,
    )
    logical_cpu = torch.full((bs * rpr, topk), -1, dtype=torch.int32)
    for req in range(bs):
        base = int(seq_lens_cpu[req]) - rpr
        sel = sorted(list(range(0, 64)) + list(range(128, 192)) + [base + d for d in range(rpr)])
        logical_cpu[req * rpr : (req + 1) * rpr, : len(sel)] = torch.tensor(sel, dtype=torch.int32)
    s = _make_unified_state(bs, rpr, topk, hot_size, block, src_cols=32, logical_cpu=logical_cpu)
    s.resident_cpu[0, 0] = bs * s.hot_pages + 1
    s.resident = s.resident_cpu.npu()

    _call_unified(s, with_swap=False, with_stats=False, seq_lens=seq_lens_cpu.npu(), slot_mapping=slots_cpu.npu())
    assert torch.all(s.errors.cpu() == 0).item()
    phys_cpu, cnt_cpu = s.physical.cpu(), s.counts.cpu()
    for req in range(bs):
        for rr in range(rpr):
            row = req * rpr + rr
            exp_curr = [
                int(slots_cpu[req * rpr + d])
                for d in range(rpr)
                if d <= rr and int(slots_cpu[req * rpr + d]) >= 0 and (int(slots_cpu[req * rpr + d]) // block) != 0
            ]
            assert int(cnt_cpu[row]) == 128 + len(exp_curr)
            assert phys_cpu[row, 128 : int(cnt_cpu[row])].tolist() == exp_curr
            assert torch.all(phys_cpu[row, int(cnt_cpu[row]) :] == -1).item()

    # Masked row (requests[0] == -1) with stale out-of-range/bit-30 tokens + seq_lens < rows must not
    # fail-close or trap active sibling rows 1..3 in either non-overlap or .c8 overlap mode.
    mask_log = torch.full((4, 128), -1, dtype=torch.int32)
    mask_log[:, :8] = torch.arange(8, dtype=torch.int32)
    mask_log[0, 0] = 1 << 20
    mask_log[0, 1] = 0x40000005
    for use_overlap in (False, True):
        sm = _make_unified_state(1, 4, 128, 4096, 128, src_cols=32, overlap=use_overlap, logical_cpu=mask_log)
        sm.requests = torch.tensor([-1, 0, 0, 0], dtype=torch.int32, device="npu")
        _call_unified(
            sm,
            with_swap=False,
            with_stats=False,
            seq_lens=torch.tensor([1], dtype=torch.int32, device="npu"),
            slot_mapping=torch.full((4,), 999, dtype=slot_dtype, device="npu"),
        )
        assert torch.all(sm.errors.cpu() == 0).item()
        assert int(sm.counts[0].item()) == 0 and torch.all(sm.physical[0].cpu() == -1).item()
        if use_overlap:
            assert torch.all(sm.resolved[0, :128].cpu() == -1).item()
            assert torch.all(sm.resolved[0, 128:].cpu() == 0).item()
        for r in range(1, 4):
            assert int(sm.counts[r].item()) == 8 and torch.all(sm.physical[r, :8].cpu() >= 0).item()
            assert torch.all(sm.physical[r, :8].cpu() != 999).item()
            assert torch.all(sm.physical[r, 8:].cpu() == -1).item()


@_a5_only
def test_hisparse_resolve_residency_a5_unified_mtp7_overflow_c8_bitmap_and_multi_wave():
    """Verify MTP7 >4096 unique tokens, C8 signed refill plan/bitmap boundaries, and multi-wave scheduling."""
    topk, hot_size, block = 2048, 16384, 128
    row_specs = [
        list(range(0, 2048)),
        list(range(0, 1024)) + list(range(10240, 11264)),
        list(range(2048, 4096)),
        list(range(4096, 6144)),
        list(range(8192, 10240)),
        list(range(16384, 18432)),
        list(range(24576, 26624)),
        list(range(30721, 32768)),
    ]
    logical_cpu = torch.full((8, topk), -1, dtype=torch.int32)
    for rr, picks in enumerate(row_specs):
        seg1, seg2 = picks[:10] + picks[27:], picks[10:27]
        assert len(seg1) % 4 != 0 and seg2[0] < seg1[-1]
        logical_cpu[rr, : len(picks)] = torch.tensor(seg1 + seg2, dtype=torch.int32)
    s = _make_unified_state(1, 8, topk, hot_size, block, src_cols=256, overlap=True, logical_cpu=logical_cpu)

    _call_unified(s, with_swap=False)
    assert torch.all(s.errors.cpu() == 0).item()
    _assert_unified_invariants(s)

    plan_cpu, phys_cpu, dgi_cpu = s.resolved.cpu(), s.physical.cpu(), s.dgi.cpu()
    hot_blk_to_page = {int(s.hot_table_cpu[0, p]): p for p in range(s.hot_pages)}
    expected_all: set[int] = set()
    writers: dict[int, int] = {}
    dup_count = 0
    for rr, picks in enumerate(row_specs):
        expected_row = {int(s.source_cpu[0, t // block]) * block + (t % block) for t in picks}
        expected_all.update(expected_row)
        row_plan = plan_cpu[rr, :topk].tolist()
        bm0, bm1 = int(plan_cpu[rr, topk].item()) & 0xFFFFFFFF, int(plan_cpu[rr, topk + 1].item()) & 0xFFFFFFFF
        assert all(int(plan_cpu[rr, topk + t].item()) == 0 for t in range(2, 8))
        for g in range(64):
            has_miss = any(row_plan[32 * g + k] != -1 for k in range(32))
            assert (((bm0 if g < 32 else bm1) >> (g & 31)) & 1) == int(has_miss)
        seen_row: set[int] = set()
        for col, ref in enumerate(row_plan):
            if col >= len(picks):
                assert ref == -1
                continue
            host_row = ref if ref >= 0 else -2 - ref
            p_row = int(phys_cpu[rr, col])
            assert ref != -1 and int(dgi_cpu[0, hot_blk_to_page[p_row // block] * block + (p_row % block)]) == host_row
            seen_row.add(host_row)
            if ref >= 0:
                writers[host_row] = writers.get(host_row, 0) + 1
            else:
                dup_count += 1
        assert seen_row == expected_row
    assert set(writers.keys()) == expected_all and len(writers) > 4096 and all(c == 1 for c in writers.values())
    assert dup_count == sum(len(p) for p in row_specs) - len(expected_all)

    # Step 2: identical rows are now 100% Hot hits -> all routes -1, bitmap 0, residency unchanged.
    misses_before, dgi_step1, ct_step1 = int(s.stats[1].item()), s.dgi.clone(), s.cached.clone()
    _call_unified(s, with_swap=False)
    plan2 = s.resolved.cpu()
    assert int(s.stats[1].item()) == misses_before
    assert torch.all(plan2[:, :topk] == -1).item() and torch.all(plan2[:, topk:] == 0).item()
    assert torch.equal(s.dgi, dgi_step1) and torch.equal(s.cached, ct_step1)

    # Part B: multi-wave scheduling (BS=40 exceeds single-wave AIV teams on 64/72-core A5).
    mw = _make_unified_state(40, 4, 256, 2048, block, src_cols=16, seed=SEED + 777, short_tail=True)
    _call_unified(mw, with_swap=False, with_stats=False)
    assert torch.all(mw.errors.cpu() == 0).item()
    _assert_unified_invariants(mw)
