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
from vllm_ascend.utils import bootstrap_custom_op_env

pytestmark = [
    pytest.mark.skipif(
        get_ascend_device_type() != AscendDeviceType.A5,
        reason="The HiSparse resolver is a SIMT-only op targeting Ascend A5",
    ),
    pytest.mark.e2e_coverage(
        arch="",
        feature="",
        parallel="",
        deploy="",
        hardware="A5",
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
    valid_rows=None,
):
    device = torch.device("npu:0")
    num_valid_rows = None if valid_rows is None else torch.tensor([valid_rows], dtype=torch.int32, device=device)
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
        num_valid_rows,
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


@pytest.mark.parametrize("topk", [8, 2048, 2176])
def test_overlap_plan_keeps_duplicates_and_compacts_with_attention(topk):
    device = torch.device("npu:0")
    device_kwargs = {"device": device, "dtype": torch.int32}
    bitmap = topk >= 2048
    hot_slots = max(16, topk)
    resident_page = 700 if bitmap else 5
    if bitmap:
        first = [0] * topk
        first[0] = first[13] = -1
        first[5] = 4
        # With two earlier holes, the Host groups straddle positions 31/32
        # and 1023/1024. The last duplicate sets bit 63 or bit 67.
        first[33] = first[34] = first[-1] = 5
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
        positions = [31, 32, 1023, 1024, topk - 3]
        expected_attention[0, 4] = 8
        expected_attention[0, positions] = torch.tensor([9, 9, 10, 10, 9], dtype=torch.int32)
        expected_plan[0, positions] = torch.tensor([9, -11, 12, -14, -11], dtype=torch.int32)
        expected_bitmap = torch.zeros((3, 8), dtype=torch.int32)
        expected_bitmap[0, 0] = -2147483645
        if topk == 2176:
            expected_bitmap[0, 1:3] = torch.tensor([1, 8], dtype=torch.int32)
        else:
            expected_bitmap[0, 1] = -2147483647
        expected_bitmap[1, 0] = 1
        torch.testing.assert_close(plan[:, topk:].cpu(), expected_bitmap)
    else:
        expected_attention[0, :5] = torch.tensor([40, 8, 9, 9, 10], dtype=torch.int32)
        expected_plan[0, :5] = torch.tensor([-1, -1, 9, -11, 12], dtype=torch.int32)
    torch.testing.assert_close(attention.cpu(), expected_attention)
    torch.testing.assert_close(plan[:, :topk].cpu(), expected_plan)
    torch.testing.assert_close(errors.cpu(), torch.zeros_like(errors, device="cpu"))

    resolve_plan()
    torch.testing.assert_close(attention.cpu(), expected_attention)
    torch.testing.assert_close(plan[:, :topk].cpu(), torch.full_like(expected_plan, -1))
    if bitmap:
        torch.testing.assert_close(plan[:, topk:].cpu(), torch.zeros_like(expected_bitmap))


@pytest.mark.parametrize("attention_capacity", [0, 32])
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


@pytest.mark.parametrize("cold", [False, True])
def test_flash_resident_rows_and_cold_fallback(cold):
    block, topk, hot_size, stride = 128, 2176, 15232, 1152
    rows, valid_rows = 7, 6
    logical = torch.arange(rows * topk, dtype=torch.int32).view(rows, topk) % 4096
    logical[:, 1::31] = -1
    requests = torch.zeros(rows, dtype=torch.int32)
    states = torch.zeros(1, dtype=torch.int32)
    source = torch.arange(1, 33, dtype=torch.int32)[None]
    resident = source.clone()
    if cold:
        resident[0, 1] = 0
    hot_table = torch.arange(33, 33 + hot_size // block, dtype=torch.int32)[None]
    tags = torch.full((1, hot_size), -1, dtype=torch.int32)
    lru = torch.arange(hot_size, dtype=torch.int16)[None]
    live_requests = requests.clone()
    live_requests[valid_rows:] = -1
    expected = reference(logical, live_requests, states, source, resident, hot_table, tags, lru, block)
    actual, attention = run_resolver(
        logical,
        hot_table,
        requests,
        states,
        source,
        resident,
        tags,
        lru,
        block=block,
        union_rows=topk * valid_rows,
        host_rows=33 * block,
        attention_capacity=160 * stride,
        attention_block_stride=stride,
        valid_rows=valid_rows,
    )
    assert_matches_reference(actual, expected)
    mapped = expected[0].clone()
    for row in mapped:
        active = row[row >= 0]
        row.fill_(-1)
        row[: active.numel()] = active // block * stride + active % block
    torch.testing.assert_close(attention.cpu(), mapped)
    assert bool(actual[-1][1].item()) == cold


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
