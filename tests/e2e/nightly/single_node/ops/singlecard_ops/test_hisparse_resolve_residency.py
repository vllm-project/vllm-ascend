# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HiSparse residency resolver single-op accuracy tests.

The operator under test is the native ACLNN kernel registered by
csrc/attention/hisparse_resolve_residency
(torch.ops._C_ascend.hisparse_resolve_residency). Accuracy is checked
against a pure-torch CPU reference of the resolution semantics; no
vllm_ascend Python plumbing is involved beyond loading the native
library.
"""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps
from vllm_ascend.hisparse.host_pool import allocate_mapped_host
from vllm_ascend.utils import bootstrap_custom_op_env

IS_A3 = get_ascend_device_type() == AscendDeviceType.A3
a5_only = pytest.mark.skipif(IS_A3, reason="A5 resolver coverage")

pytestmark = [
    pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5),
        reason="Requires Ascend A3 or A5",
    ),
    pytest.mark.e2e_coverage(
        arch="",
        feature="",
        parallel="",
        deploy="",
        hardware="A3" if IS_A3 else "A5",
        quantization="",
        graph_mode="eager",
    ),
]

bootstrap_custom_op_env()
import vllm_ascend.vllm_ascend_C  # type: ignore[import-untyped]  # noqa: E402,F401

resolve = torch.ops._C_ascend.hisparse_resolve_residency

SEED = 45


def reference(topk, requests, states, source, resident, hot_table, dgi, lru, block):
    """Pure-torch CPU golden model of the resolver semantics.

    Per request: resident tokens map through the resident block table,
    misses form a request union; LRU slots whose device-global index is
    in the union are protected, the oldest non-protected slots serve the
    misses in union order, and the LRU order rotates the evicted slots
    behind the hits.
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
                res = int(resident[state, page])
                if res:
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
):
    device = torch.device("npu:0")
    tensors = [t.npu() for t in (logical_cpu, hot_table_cpu, requests_cpu, states_cpu, source_cpu, resident_cpu)]
    logical, hot_table, requests, states, source, resident = tensors
    dgi = dgi_cpu.npu()
    lru = lru_cpu.npu()
    rows, topk = logical.shape
    errors = torch.zeros((rows, 8), dtype=torch.int32, device=device)
    output = torch.empty_like(logical)
    resolved = torch.empty_like(logical)
    counts = torch.empty(rows, dtype=torch.int32, device=device)
    sh = torch.full_like(output, -9)
    sd = torch.full_like(output, -9)
    sc = torch.empty_like(counts)
    stats = torch.zeros(2, dtype=torch.int64, device=device)
    attention = None
    if attention_capacity:
        attention = torch.empty_like(logical)
    # The tiling stage requires attentionBlockStride >= hotBlockSize even
    # when no attention output is requested.
    if attention_block_stride < block:
        attention_block_stride = block
    resolve(
        logical,
        hot_table,
        requests,
        states,
        source,
        resident,
        None,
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
        None,
        stats,
        host_rows,
        block,
        block,
        block,
        0,
        attention_block_stride,
        union_rows,
        attention_capacity,
    )
    torch.npu.synchronize()
    return (output, counts, sh, sd, sc, dgi, lru, stats), attention


def assert_matches_reference(actual, expected, msg=""):
    for name, a, e in zip(
        ("indices", "counts", "swap_host", "swap_device", "swap_counts", "dgi", "lru", "stats"), actual, expected
    ):
        torch.testing.assert_close(a.cpu(), e, msg=f"{msg}{name}")


@pytest.mark.skipif(not IS_A3, reason="Arch22 LRU DMA alignment")
@pytest.mark.parametrize("misses", [0, 1, 7, 15, 16, 17, 31, 32])
def test_arch22_lru_segments(misses):
    # A 68-slot cache starts the hit list on an unaligned UB offset.
    # Vary the survivor offset independently on both sides of 32 bytes.
    hot, block, topk = 68, 4, 32
    generator = torch.Generator().manual_seed(SEED)
    tags = torch.full((1, hot), -1, dtype=torch.int32)
    tags[0, : topk - misses] = torch.arange(block, block + topk - misses)
    args = (
        torch.arange(topk, dtype=torch.int32)[None, :],
        torch.arange(1, hot // block + 1, dtype=torch.int32)[None, :],
        torch.zeros(1, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
        torch.arange(1, topk // block + 1, dtype=torch.int32)[None, :],
        torch.zeros((1, topk // block), dtype=torch.int32),
        tags,
        torch.randperm(hot, generator=generator, dtype=torch.int16)[None, :],
    )
    actual, _ = run_resolver(*args, block=block, union_rows=topk)
    logical, table, requests, states, source, resident, tags, lru = args
    expected = reference(logical, requests, states, source, resident, table, tags, lru, block)
    assert_matches_reference(actual, expected)


@a5_only
def test_resolver_matches_torch_reference_mixed():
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


@pytest.mark.parametrize("bitmap", [False, True])
def test_overlap_plan_keeps_duplicates_and_compacts_with_attention(bitmap):
    device = torch.device("npu:0")
    device_kwargs = {"device": device, "dtype": torch.int32}
    topk = 2048 if bitmap else 8
    hot_slots = max(16, topk)
    resident_page = 700 if bitmap else 5
    if bitmap:
        first = [0] * topk
        first[0] = first[13] = -1
        first[5] = 4
        # With two earlier holes, the Host groups straddle positions 31/32
        # and 1023/1024. The last duplicate also sets bitmap bit 63.
        first[33] = first[34] = first[2047] = 5
        first[1025] = first[1026] = 8
    else:
        first = [0, -1, 4, 5, 5, 8, -1, -1]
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
    plan = torch.full((3, topk + 8 * bitmap), 17, **device_kwargs)
    errors = torch.zeros((3, 8), **device_kwargs)
    attention = torch.empty_like(logical)

    def resolve_plan():
        resolve(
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
            emit_overlap_plan=True,
        )

    resolve_plan()
    expected_attention = torch.full((3, topk), -1, dtype=torch.int32)
    expected_plan = torch.full_like(expected_attention, -1)
    expected_attention[1, :3] = torch.tensor([9, 10, resident_page * 8], dtype=torch.int32)
    expected_plan[1, :2] = torch.tensor([-11, -14], dtype=torch.int32)
    if bitmap:
        expected_attention[0, :-2] = resident_page * 8
        positions = [31, 32, 1023, 1024, 2045]
        expected_attention[0, 4] = 8
        expected_attention[0, positions] = torch.tensor([9, 9, 10, 10, 9], dtype=torch.int32)
        expected_plan[0, positions] = torch.tensor([9, -11, 12, -14, -11], dtype=torch.int32)
        expected_bitmap = torch.zeros((3, 8), dtype=torch.int32)
        expected_bitmap[0, :2] = torch.tensor([-2147483645, -2147483647], dtype=torch.int32)
        expected_bitmap[1, 0] = 1
        torch.testing.assert_close(plan[:, topk:].cpu(), expected_bitmap)
    else:
        expected_attention[0, :5] = torch.tensor([40, 8, 9, 9, 10], dtype=torch.int32)
        expected_plan[0, :5] = torch.tensor([-1, -1, 9, -11, 12], dtype=torch.int32)
    torch.testing.assert_close(attention.cpu(), expected_attention)
    torch.testing.assert_close(plan[:, :topk].cpu(), expected_plan)
    expected_errors = torch.zeros_like(errors, device="cpu")
    if IS_A3:
        expected_errors[0, 1:3] = torch.tensor([6 if bitmap else 4, 2])
    torch.testing.assert_close(errors.cpu(), expected_errors)

    resolve_plan()
    torch.testing.assert_close(attention.cpu(), expected_attention)
    torch.testing.assert_close(plan[:, :topk].cpu(), torch.full_like(expected_plan, -1))
    if bitmap:
        torch.testing.assert_close(plan[:, topk:].cpu(), torch.zeros_like(expected_bitmap))


def assert_dual_plan_consumers(geometry, attention, plan, compact, refills, expected_attention):
    block, stride, pages, host_rows = geometry
    capacity = (pages - 1) * stride + block
    latent_width, rope_width = 512, 64
    scale = 0.125
    dtype = torch.int8 if IS_A3 else torch.float8_e4m3fn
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
        if plan.size(1) > attention.size(1):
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


@pytest.mark.parametrize(
    ("bitmap", "block"),
    [(False, 4), (False, 128), (True, 128)] if IS_A3 else [(False, 4), (True, 4), (True, 128)],
)
def test_overlap_plan_co_emits_compact_refills_for_four_queries(bitmap, block):
    device = torch.device("npu:0")
    production = block == 128
    fixture_block = 4
    attention_stride = block if production else 2 * block
    topk = 2048 if bitmap or production else 8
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
    # slots 1..11 in first-reference order. The raw case spans two swap rows.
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
    expected_plan = torch.full((rows, topk + 8 * bitmap), -1, dtype=torch.int32)
    if bitmap:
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
    if bitmap:
        cold_plan[:valid_rows, topk] = 1

    for mode in ("dual", "compact", "signed"):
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
                emit_overlap_plan=emit_signed,
            )

            expected_errors = torch.zeros_like(errors, device="cpu")
            if IS_A3:
                # Arch22 uses two scratch columns for reduction into the INT64 stats.
                expected_errors[0, 1:3] = torch.tensor([19, 0] if warm else [8, 11])
            torch.testing.assert_close(errors.cpu(), expected_errors)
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
            if mode == "dual" and (bitmap or production) and not warm:
                assert_dual_plan_consumers(
                    (block, attention_stride, resident_page + 1, host_rows),
                    attention,
                    plan,
                    (swap_host, swap_device, swap_counts),
                    (refill_host, refill_hot),
                    expected_attention,
                )


@pytest.mark.parametrize("attention_capacity", [0, 32])
@a5_only
def test_resolver_matches_torch_reference_all_resident(attention_capacity):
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


@a5_only
def test_resolver_matches_torch_reference_single_warp_scan():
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


@a5_only
def test_resolver_matches_torch_reference_iterative_scan():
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


@pytest.mark.skipif(not IS_A3, reason="Arch22 MTP3 union reuse")
@pytest.mark.parametrize("delta", [0, 1, 65536, None], ids=["equal", "low", "high", "replay"])
def test_arch22_repeated_selection(delta):
    topk, hot = 2048, 10240
    kw = {"device": "npu:0", "dtype": torch.int32}
    logical = torch.arange(topk, **kw).repeat(4, 1)
    # Keep both endpoints equal. A late difference in either half of a
    # token must disable sharing even when the first three rows match.
    if delta is not None:
        logical[3, -3] += delta
    table = torch.arange(hot // 128, **kw).view(1, -1)
    source = torch.arange(1, 2049, **kw).view(1, -1)
    resident = torch.zeros_like(source)
    requests = torch.zeros(4, **kw)
    states = torch.zeros(1, **kw)
    valid = torch.tensor([4], **kw)

    initial_lru = torch.arange(hot, dtype=torch.int16).to("npu:0").view(1, -1)

    def run(capacity):
        tags = torch.full((1, hot), -1, **kw)
        lru = initial_lru.clone()
        physical = torch.empty_like(logical)
        attention = torch.empty_like(logical)
        plan = torch.zeros((4, topk + 8), **kw)
        errors = torch.zeros((4, 8), **kw)
        counts = torch.zeros(4, **kw)
        resolve(
            logical,
            table,
            requests,
            states,
            source,
            resident,
            valid,
            tags,
            lru,
            physical,
            plan,
            errors,
            attention,
            counts,
            None,
            None,
            None,
            None,
            None,
            2049 * 128,
            128,
            128,
            128,
            0,
            128,
            capacity,
            hot,
            emit_overlap_plan=True,
        )
        return physical, attention, plan, errors, counts, tags, lru

    # Both capacities fit the actual union. Only the larger one selects the
    # four-row specialization.
    def check(actual, new_token):
        expected = run(2 * topk)
        assert not expected[3][:, 0].any()
        assert expected[4].min().item() == topk
        assert expected[3][0, 2].item() == topk + int(new_token >= topk)
        torch.testing.assert_close(actual, expected)

    if delta is not None:
        check(run(4 * topk), topk - 3 + delta)
        return

    # Replay a single graph across transitions into and out of the shared path.
    stream = torch.npu.Stream(device=0)
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        original = logical.clone()
        run(4 * topk)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            actual = run(4 * topk)
        for row, pos, change in [
            (3, 2045, 65536),
            (1, 32, 1),
            (2, 256, 65536),
            (3, 0, 1),
            (2, 2047, 1),
            (1, 1537, 65536),
            (3, 33, 0),
        ]:
            logical.copy_(original)
            logical[row, pos] += change
            graph.replay()
            check(actual, pos + change)

        # Alternate shared and distinct tiles, then force the generic path.
        for step in (512, 256):
            logical.copy_(original)
            logical[3, 17::step] += 65536
            graph.replay()
            expected = run(2 * topk)
            assert not expected[3][:, 0].any()
            assert expected[3][0, 2].item() == topk + topk // step
            torch.testing.assert_close(actual, expected)

        # Exercise overlapping windows, then change one interior token without
        # changing the start of any window. The graph must recheck the overlap.
        offsets = torch.arange(4, **kw).view(4, 1)
        for shift in (128, 512, 640):
            logical.copy_(original + offsets * shift)
            for change in (0, 65536):
                logical[3, 97] += change
                graph.replay()
                expected = run(2 * topk)
                assert not expected[3][:, 0].any()
                assert expected[3][0, 2].item() == topk + 3 * shift + int(change != 0)
                torch.testing.assert_close(actual, expected)

        # Replay the same graph with different page layouts and token orders.
        # The union fits both capacities even when the windows share no tiles.
        pages = source.clone()
        permuted = (original * 17) % topk
        for layout in (pages.flip(1), pages):
            source.copy_(layout)
            for tokens in (original, permuted):
                logical.copy_(tokens + offsets * 512)
                graph.replay()
                expected = run(2 * topk)
                assert not expected[3][:, 0].any()
                assert expected[3][0, 2].item() == topk + 3 * 512
                torch.testing.assert_close(actual, expected)

        # Out-of-range indices must never reach the vector page lookup.
        source.copy_(pages.flip(1))
        logical.copy_(permuted + offsets * 512)
        logical[0, 0] = -1
        logical[1, 255] = 2048 * 128
        logical[2, 256] = 2**31 - 1
        logical[3, -1] = -(2**31)
        graph.replay()
        torch.testing.assert_close(actual, run(2 * topk))

        # Keep the graph and tensor addresses fixed while the live prefix shrinks.
        # Change only the final token of two tiles so the other six stay shared.
        for layout in (pages, pages.flip(1)):
            source.copy_(layout)
            source[:, 20:] = 0
            logical.copy_(original)
            logical[3, 511] = topk
            logical[3, 1535] = topk + 1
            graph.replay()
            expected = run(2 * topk)
            assert not expected[3][:, 0].any()
            assert expected[3][0, 2].item() == topk + 2
            torch.testing.assert_close(actual, expected)

        # A hole in the middle of the table must not hide the following page.
        source.copy_(pages)
        source[:, 20] = 0
        logical.copy_(original)
        logical[3, -1] = 21 * 128
        graph.replay()
        check(actual, 21 * 128)

        # Exercise the last entry in a 2048-column host page table.
        source.copy_(pages)
        logical.copy_(original)
        logical[3, -1] = 2048 * 128 - 1
        graph.replay()
        check(actual, 2048 * 128 - 1)

        # A resident page after an empty block must survive suffix trimming.
        source[:, 16:] = 0
        for col in (24, 2047):
            resident.zero_()
            resident[0, col] = 79
            logical[3, -1] = col * 128
            graph.replay()
            expected = run(2 * topk)
            assert not expected[3][:, 0].any()
            assert expected[1][3, -1].item() == 79 * 128
            torch.testing.assert_close(actual, expected)

        # Replay with a fully resident wide table, then make its last page cold.
        resident.zero_()
        resident[0, :16] = torch.arange(1, 17, **kw)
        source[0, -1] = 2048
        resident[0, -1] = 79
        logical.copy_(original)
        logical[3, -1] = 2048 * 128 - 1
        graph.replay()
        expected_slots = logical + 128
        expected_slots[3, -1] = hot - 1
        torch.testing.assert_close(actual[0], expected_slots)
        torch.testing.assert_close(actual[1], expected_slots)
        assert not actual[3][:, :3].any()
        assert (actual[4] == topk).all()
        assert (actual[5] == -1).all()
        torch.testing.assert_close(actual[6], initial_lru)

        resident[0, -1] = 0
        graph.replay()
        expected = run(2 * topk)
        assert expected[3][0, 2].item() == 1
        torch.testing.assert_close(actual, expected)

        # Int32-aligned slices need not support paired 64-bit reads.
        resident.zero_()
        source = torch.zeros(2049, **kw)[1:].view(1, -1)
        source[:, :16] = pages[:, :16]
        logical.copy_(original)
        check(run(4 * topk), topk - 1)


@pytest.mark.skipif(not IS_A3, reason="Arch22 MTP3 LRU scan")
@pytest.mark.parametrize("topk", [256, 1024, 2048])
def test_arch22_shuffled_lru(topk):
    hot = 10240
    kw = {"device": "npu:0", "dtype": torch.int32}
    # Each row has a different order and no shared tiles.
    logical = (torch.arange(topk, **kw)[None, :] + torch.arange(4, **kw)[:, None]) % topk
    table = torch.arange(hot // 128, **kw).view(1, -1)
    source = torch.arange(1, 2049, **kw).view(1, -1)
    resident = torch.zeros_like(source)
    requests = torch.zeros(4, **kw)
    states = torch.zeros(1, **kw)
    valid = torch.tensor([4], **kw)

    initial_lru = torch.arange(hot, dtype=torch.int16).to("npu:0").view(1, -1)

    def run(capacity):
        tags = torch.full((1, hot), -1, **kw)
        # Visit a duplicate first so the smaller slot must replace it.
        tags[0, 1] = 128
        tags[0, 3] = 128
        tags[0, 2] = 129
        lru = initial_lru.flip(1)
        physical = torch.empty_like(logical)
        attention = torch.empty_like(logical)
        plan = torch.zeros((4, topk + 8), **kw)
        errors = torch.zeros((4, 8), **kw)
        counts = torch.zeros(4, **kw)
        resolve(
            logical,
            table,
            requests,
            states,
            source,
            resident,
            valid,
            tags,
            lru,
            physical,
            plan,
            errors,
            attention,
            counts,
            None,
            None,
            None,
            None,
            None,
            2049 * 128,
            128,
            128,
            128,
            0,
            128,
            capacity,
            hot,
            emit_overlap_plan=True,
        )
        return physical, attention, plan, errors, counts, tags, lru

    actual = run(4 * topk)
    expected = run(2 * topk)
    assert not actual[3][:, 0].any()
    assert actual[3][0, 2].item() == topk - 2
    assert actual[0][0, 0].item() == 1
    torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(not IS_A3, reason="Arch22 MTP3 compaction")
@pytest.mark.parametrize(("miss", "with_resident"), [(False, False), (True, False), (True, True)])
def test_arch22_compaction_with_holes(miss, with_resident):
    topk = 2048
    hot = 10240
    kw = {"device": "npu:0", "dtype": torch.int32}
    # Each row has a different order and no shared tiles.
    logical = (torch.arange(topk, **kw)[None, :] + torch.arange(4, **kw)[:, None]) % topk
    logical[0, :256] = -1
    logical[1, ::3] = 2**31 - 1
    logical[2, 255:257] = -(2**31)
    logical[3, 2047] = -1
    table = torch.arange(hot // 128, **kw).view(1, -1)
    source = torch.arange(1, 2049, **kw).view(1, -1)
    resident = torch.zeros_like(source)
    if with_resident:
        # Mix a direct resident reference with invalid lanes and repeated misses.
        logical[0, 256] = topk + 7
        resident[0, topk // 128] = 32
    requests = torch.zeros(4, **kw)
    states = torch.zeros(1, **kw)
    valid = torch.tensor([4], **kw)

    initial_lru = torch.arange(hot, dtype=torch.int16).to("npu:0").view(1, -1)

    tags = torch.full((1, hot), -1, **kw)
    tags[0, :topk] = torch.arange(topk, **kw) + 128
    if miss:
        # Token zero first appears after compaction in row one, then repeats.
        tags[0, 0] = -1
    lru = initial_lru.flip(1)
    physical = torch.empty_like(logical)
    attention = torch.empty_like(logical)
    plan = torch.zeros((4, topk + 8), **kw)
    errors = torch.zeros((4, 8), **kw)
    counts = torch.zeros(4, **kw)
    resolve(
        logical,
        table,
        requests,
        states,
        source,
        resident,
        valid,
        tags,
        lru,
        physical,
        plan,
        errors,
        attention,
        counts,
        None,
        None,
        None,
        None,
        None,
        2049 * 128,
        128,
        128,
        128,
        0,
        128,
        4 * topk,
        hot,
        emit_overlap_plan=True,
    )
    expected_tags = torch.full((hot,), -1, dtype=torch.int32)
    expected_tags[:topk] = torch.arange(topk) + 128
    expected_lru = initial_lru.cpu().flip(1)[0]
    if miss:
        expected_tags[0], expected_tags[-1] = -1, 128
        expected_lru = torch.cat((expected_lru[1:-topk], expected_lru[-1:], expected_lru[:1], expected_lru[-topk:-1]))
    torch.testing.assert_close(tags[0].cpu(), expected_tags)
    torch.testing.assert_close(lru[0].cpu(), expected_lru)
    assert not errors[:, 0].any()
    assert errors[:, 2].sum().item() == int(miss)
    assert errors[:, 1].sum().item() == counts.sum().item() - int(miss) - int(with_resident)
    for row, tokens in enumerate(logical.cpu()):
        valid_tokens = (tokens >= 0) & (tokens < topk)
        mapped = torch.where(valid_tokens, tokens, -1)
        if miss:
            mapped[tokens == 0] = hot - 1
        if with_resident:
            direct = tokens == topk + 7
            mapped[direct] = 32 * 128 + 7
            valid_tokens |= direct
        torch.testing.assert_close(physical[row].cpu(), mapped)
        kept = mapped[valid_tokens]
        assert counts[row].item() == kept.numel()
        expected = torch.full_like(tokens, -1)
        expected[: kept.numel()] = kept
        torch.testing.assert_close(attention[row].cpu(), expected)
        expected_plan = torch.full_like(tokens, -1)
        groups = 0
        if miss and row:
            pos = (kept == hot - 1).nonzero().item()
            expected_plan[pos] = 128 if row == 1 else -130
            groups = 1 << (pos // 32)
        torch.testing.assert_close(plan[row, :topk].cpu(), expected_plan)
        expected_mask = torch.tensor([groups & 0xFFFFFFFF, groups >> 32] + [0] * 6).int()
        torch.testing.assert_close(plan[row, topk:].cpu(), expected_mask)


@pytest.mark.skipif(not IS_A3, reason="Arch22 dense Q1 bitmap publication")
@pytest.mark.parametrize("misses", [1024, 1025, 2047, 2048])
def test_arch22_dense_q1_bitmap(misses):
    topk, hot = 2048, 10240
    kw = {"device": "npu:0", "dtype": torch.int32}
    logical = torch.arange(topk, **kw).view(1, -1)
    table = torch.arange(hot // 128, **kw).view(1, -1)
    source = torch.arange(1, 2049, **kw).view(1, -1)
    resident = torch.zeros_like(source)
    requests = torch.zeros(1, **kw)
    states = torch.zeros(1, **kw)
    valid = torch.ones(1, **kw)
    tags = torch.full((1, hot), -1, **kw)
    # The missing prefix must consume the same slots in ascending LRU order.
    tags[:, misses:topk] = logical[:, misses:] + 128
    lru = torch.arange(hot, dtype=torch.int16).view(1, -1)
    expected_lru = lru.roll(-topk, dims=1)
    lru = lru.to("npu:0")
    physical = torch.empty_like(logical)
    attention = torch.empty_like(logical)
    plan = torch.zeros((1, topk + 8), **kw)
    errors = torch.zeros((1, 8), **kw)
    counts = torch.zeros(1, **kw)
    resolve(
        logical,
        table,
        requests,
        states,
        source,
        resident,
        valid,
        tags,
        lru,
        physical,
        plan,
        errors,
        attention,
        counts,
        None,
        None,
        None,
        None,
        None,
        2049 * 128,
        128,
        128,
        128,
        0,
        128,
        topk,
        hot,
        emit_overlap_plan=True,
    )
    assert errors[0, 0].item() == 0
    assert errors[0, 2].item() == misses
    assert counts.item() == topk
    torch.testing.assert_close(physical, logical)
    torch.testing.assert_close(attention, logical)
    torch.testing.assert_close(lru.cpu(), expected_lru)
    torch.testing.assert_close(tags[:, :topk], logical + 128)
    assert (tags[:, topk:] == -1).all()
    expected = torch.full((1, topk + 8), -1, dtype=torch.int32)
    expected[:, :misses] = torch.arange(128, 128 + misses)
    expected[:, topk:] = 0
    # One bit per 32-token group, including the partially filled final group.
    expected[0, topk] = -1
    expected[0, topk + 1] = {1024: 0, 1025: 1, 2047: -1, 2048: -1}[misses]
    torch.testing.assert_close(plan.cpu(), expected)
