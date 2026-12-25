# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend 950 single-op and fallback parity tests for HisparseResolvePlan."""

import pytest
import torch

pytest.importorskip("torch_npu")

from vllm_ascend.device.device_config import get_ascend_device_type  # noqa: E402
from vllm_ascend.device.hardware import AscendDeviceType  # noqa: E402
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES  # noqa: E402
from vllm_ascend.hisparse.cache_ops import HOST_PLAN_BITMAP_WORDS, HiSparseNPUOps, ResolverWorkspace  # noqa: E402
from vllm_ascend.hisparse.host_pool import allocate_mapped_host  # noqa: E402
from vllm_ascend.hisparse.resolve_plan import _get_shared_exchange  # noqa: E402
from vllm_ascend.utils import bootstrap_custom_op_env  # noqa: E402

DEVICE_TYPE = get_ascend_device_type()
_CUTOFF_BIT = 1 << 30
_TOPK = 2048
_BLOCK = 128


def _a5_only(test):
    test = pytest.mark.skipif(DEVICE_TYPE != AscendDeviceType.A5, reason="HisparseResolvePlan targets Ascend 950 (A5)")(
        test
    )
    return pytest.mark.usefixtures("resolve_plan_op")(test)


@pytest.fixture
def resolve_plan_op():
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    if not hasattr(torch.ops._C_ascend, "hisparse_resolve_plan"):
        bootstrap_custom_op_env()
        try:
            import vllm_ascend.vllm_ascend_C  # type: ignore[import-not-found, import-untyped]  # noqa: F401
        except ImportError as error:
            pytest.skip(f"requires the compiled Ascend extension: {error}")
    if not hasattr(torch.ops._C_ascend, "hisparse_resolve_plan"):
        pytest.skip("rebuild the HiSparse resolve plan extension")
    return torch.ops._C_ascend.hisparse_resolve_plan


def _encode_two_segment_row(gt_tokens: list[int], eq_tokens: list[int]) -> torch.Tensor:
    """Match native Ascend 950 Lightning Indexer output: [sorted GT | sorted EQ | -1...]."""
    gt_sorted = sorted(gt_tokens)
    eq_sorted = sorted(eq_tokens)
    merged = gt_sorted + eq_sorted
    assert len(merged) <= _TOPK
    row = torch.full((_TOPK,), -1, dtype=torch.int32)
    if merged:
        row[: len(merged)] = torch.tensor(merged, dtype=torch.int32)
    return row


def _strip_cutoff(logical: torch.Tensor) -> torch.Tensor:
    return torch.where(logical >= 0, logical & (_CUTOFF_BIT - 1), logical)


def _verify_c8_plan_semantics(
    clean_logical: torch.Tensor,
    physical: torch.Tensor,
    attention: torch.Tensor,
    plan: torch.Tensor,
    source: torch.Tensor,
    resident: torch.Tensor,
    request_ids: torch.Tensor,
    states: torch.Tensor,
    attn_stride: int,
    resident_null_block: int = 0,
) -> None:
    """Verify every column of physical, attention, C8 refill routes, and tail refill bitmaps."""
    rows, topk = clean_logical.shape
    for r in range(rows):
        req = int(request_ids[r])
        st = int(states[req])
        low_mask = 0
        high_mask = 0
        for c in range(topk):
            tok = int(clean_logical[r, c])
            phys = int(physical[r, c])
            attn = int(attention[r, c])
            route = int(plan[r, c])
            if tok < 0:
                assert phys == -1 and attn == -1 and route == -1
                continue
            pg, off = divmod(tok, _BLOCK)
            res_blk = int(resident[st, pg]) if pg < resident.size(1) else resident_null_block
            is_res = res_blk >= 0 and res_blk != resident_null_block
            assert phys >= 0
            expected_attn = (phys >> 7) * attn_stride + (phys & 127)
            assert attn == expected_attn, f"row={r} col={c}: attn={attn} != {expected_attn}"
            if is_res:
                assert phys == res_blk * _BLOCK + off
                assert route == -1
            elif route != -1:
                host_row = int(source[req, pg]) * _BLOCK + off
                assert route == host_row or route == -2 - host_row, (
                    f"row={r} col={c}: tok={tok} wrong host route={route}, expected {host_row} or {-2 - host_row}"
                )
                grp = c >> 5
                if grp < 32:
                    low_mask |= 1 << grp
                else:
                    high_mask |= 1 << (grp - 32)
        assert int(plan[r, topk]) & 0xFFFFFFFF == low_mask
        assert int(plan[r, topk + 1]) & 0xFFFFFFFF == high_mask
        assert torch.all(plan[r, topk + 2 :] == 0)


@_a5_only
def test_resolve_plan_skewed_gt_4096_unique_tokens():
    """Regression for P1 #1: >4096 unique Host tokens on one core with two-segment [GT | EQ] rows."""
    device = torch.device("npu")
    requests, rows, hot_cap = 1, 4, 8192
    source_cols = 1000  # 128K tokens
    host_rows = (source_cols + 4) * _BLOCK
    hot_blocks = hot_cap // _BLOCK + 8
    hot_rows = hot_blocks * _BLOCK
    attn_stride = 192

    # Force >5000 unique tokens into core 0's quartile [0, ~16K) while having non-empty GT and EQ segments
    # so merged column indices differ sharply from original LogicalIndices column indices.
    logical_rows = []
    for r in range(rows):
        base_toks = [3 * i + (r % 3) for i in range(1800)]  # dense in [0, 5402)
        tail_toks = [60000 + r * 300 + i for i in range(248)]
        all_toks = base_toks + tail_toks
        # Interleave GT and EQ tokens so merge_two_segment_rows permutes almost every column!
        gt = [t for idx, t in enumerate(all_toks) if idx % 2 == 1]
        eq = [t for idx, t in enumerate(all_toks) if idx % 2 == 0]
        logical_rows.append(_encode_two_segment_row(gt, eq))
    logical = torch.stack(logical_rows).to(device)
    clean_logical = _strip_cutoff(logical).cpu()

    starts = torch.tensor([0, rows], dtype=torch.int32, device=device)
    states = torch.tensor([0], dtype=torch.int32, device=device)
    req_ids = torch.zeros(rows, dtype=torch.int32, device=device)
    valid_rows = torch.tensor([rows], dtype=torch.int32, device=device)
    source = torch.arange(1, source_cols + 1, dtype=torch.int32, device=device).unsqueeze(0)
    resident = torch.zeros((1, source_cols), dtype=torch.int32, device=device)
    hot_table = torch.arange(1, hot_cap // _BLOCK + 1, dtype=torch.int32, device=device).unsqueeze(0)

    tags = torch.full((1, hot_cap), -1, dtype=torch.int32, device=device)
    shadow = torch.full((1, hot_cap), -1, dtype=torch.int32, device=device)
    lru = torch.arange(hot_cap, dtype=torch.int32, device=device).to(torch.int16).unsqueeze(0)
    physical = torch.full((rows, _TOPK), -9, dtype=torch.int32, device=device)
    attention = torch.full((rows, _TOPK), -9, dtype=torch.int32, device=device)
    swap_host = torch.full((rows, _TOPK), -9, dtype=torch.int32, device=device)
    swap_device = torch.full((rows, _TOPK), -9, dtype=torch.int32, device=device)
    swap_counts = torch.full((rows,), -9, dtype=torch.int32, device=device)
    stats = torch.zeros(2, dtype=torch.int64, device=device)
    plan = torch.full((rows, _TOPK + HOST_PLAN_BITMAP_WORDS), -9, dtype=torch.int32, device=device)
    errors = torch.full((rows, 8), -9, dtype=torch.int32, device=device)
    exchange = _get_shared_exchange(device, requests=4, vector_cores=64)

    torch.ops._C_ascend.hisparse_resolve_plan(
        logical,
        starts,
        states,
        source,
        resident,
        hot_table,
        valid_rows,
        None,
        None,
        req_ids,
        tags,
        shadow,
        lru,
        physical,
        attention,
        swap_host,
        swap_device,
        swap_counts,
        stats,
        host_rows,
        hot_rows,
        attn_stride,
        requests,
        exchange,
        4,
        plan,
        errors,
        hot_cap,
        0,
    )
    torch.npu.synchronize()

    _verify_c8_plan_semantics(
        clean_logical,
        physical.cpu(),
        attention.cpu(),
        plan.cpu(),
        source.cpu(),
        resident.cpu(),
        req_ids.cpu(),
        states.cpu(),
        attn_stride,
    )
    # Verify exact set of fetched Host rows matches the true union of selected tokens!
    expected_union = {
        int(source[0, t // _BLOCK]) * _BLOCK + (t % _BLOCK) for t in clean_logical.flatten().tolist() if t >= 0
    }
    total_swaps = int(swap_counts.sum().item())
    assert total_swaps == len(expected_union)
    assert int(stats[1].item()) == len(expected_union)
    fetched_hosts = set(swap_host.flatten()[:total_swaps].cpu().tolist())
    assert fetched_hosts == expected_union
    assert torch.all(errors == 0)


@pytest.mark.parametrize("context_tokens", [530000, 700000])
@_a5_only
def test_resolve_plan_large_span_exceeding_256k(context_tokens):
    """Regression for P1 #2: shard span > CompactTokenLimit (262144) on 2-core and 4-core teams."""
    device = torch.device("npu")
    requests, rows, hot_cap = 1, 2, 8192
    source_cols = context_tokens // _BLOCK + 16
    host_rows = (source_cols + 4) * _BLOCK
    hot_rows = (hot_cap // _BLOCK + 4) * _BLOCK
    attn_stride = 128

    # Spread tokens from 0 up to context_tokens - 1 with interleaved GT and EQ segments.
    step = context_tokens // _TOPK
    row0_all = [i * step for i in range(_TOPK)]
    row1_all = [min(context_tokens - 1, i * step + 1) for i in range(_TOPK)]
    logical = torch.stack(
        [
            _encode_two_segment_row(row0_all[1::2], row0_all[0::2]),
            _encode_two_segment_row(row1_all[1::2], row1_all[0::2]),
        ]
    ).to(device)
    clean_logical = _strip_cutoff(logical).cpu()

    starts = torch.tensor([0, rows], dtype=torch.int32, device=device)
    states = torch.tensor([0], dtype=torch.int32, device=device)
    req_ids = torch.zeros(rows, dtype=torch.int32, device=device)
    valid_rows = torch.tensor([rows], dtype=torch.int32, device=device)
    source = torch.arange(1, source_cols + 1, dtype=torch.int32, device=device).unsqueeze(0)
    resident = torch.zeros((1, source_cols), dtype=torch.int32, device=device)
    hot_table = torch.arange(1, hot_cap // _BLOCK + 1, dtype=torch.int32, device=device).unsqueeze(0)
    exchange = _get_shared_exchange(device, requests=4, vector_cores=64)

    for team_size in (2, 4):
        tags = torch.full((1, hot_cap), -1, dtype=torch.int32, device=device)
        shadow = torch.full((1, hot_cap), -1, dtype=torch.int32, device=device)
        lru = torch.arange(hot_cap, dtype=torch.int32, device=device).to(torch.int16).unsqueeze(0)
        physical = torch.full((rows, _TOPK), -9, dtype=torch.int32, device=device)
        attention = torch.full((rows, _TOPK), -9, dtype=torch.int32, device=device)
        swap_host = torch.full((rows, _TOPK), -9, dtype=torch.int32, device=device)
        swap_device = torch.full((rows, _TOPK), -9, dtype=torch.int32, device=device)
        swap_counts = torch.full((rows,), -9, dtype=torch.int32, device=device)
        stats = torch.zeros(2, dtype=torch.int64, device=device)
        plan = torch.full((rows, _TOPK + HOST_PLAN_BITMAP_WORDS), -9, dtype=torch.int32, device=device)

        torch.ops._C_ascend.hisparse_resolve_plan(
            logical,
            starts,
            states,
            source,
            resident,
            hot_table,
            valid_rows,
            None,
            None,
            req_ids,
            tags,
            shadow,
            lru,
            physical,
            attention,
            swap_host,
            swap_device,
            swap_counts,
            stats,
            host_rows,
            hot_rows,
            attn_stride,
            requests,
            exchange,
            team_size,
            plan,
            None,
            hot_cap,
            0,
        )
        torch.npu.synchronize()

        _verify_c8_plan_semantics(
            clean_logical,
            physical.cpu(),
            attention.cpu(),
            plan.cpu(),
            source.cpu(),
            resident.cpu(),
            req_ids.cpu(),
            states.cpu(),
            attn_stride,
        )
        expected_union = {
            int(source[0, t // _BLOCK]) * _BLOCK + (t % _BLOCK) for t in clean_logical.flatten().tolist() if t >= 0
        }
        total_swaps = int(swap_counts.sum().item())
        assert total_swaps == len(expected_union)
        assert set(swap_host.flatten()[:total_swaps].cpu().tolist()) == expected_union


@pytest.mark.parametrize("hot_cap", [4096, 10240, 14336])
@_a5_only
def test_resolve_plan_fallback_to_pure_decode_preserves_hot_hits(hot_cap):
    """Regression for P2 #1, 64-bit resident_null_block, and #27003 Hot sizes (10240, 14336)."""
    device = torch.device("npu")
    source_cols = 64
    resident_null = (1 << 32) + 1
    host_cache = allocate_mapped_host(((source_cols + 4) * _BLOCK, C8_ROW_BYTES), torch.uint8)
    hot_cache = torch.zeros((hot_cap // _BLOCK + 4, _BLOCK, C8_ROW_BYTES), dtype=torch.uint8, device=device)
    workspace = ResolverWorkspace(
        max_rows=4,
        hot_size=hot_cap,
        max_union_rows=hot_cap,
        device=device,
        max_topk=_TOPK,
        overlap=True,
        resolve_plan_requests=2,
    )
    ops = HiSparseNPUOps(
        host_cache._hisparse_registration,
        workspace,
        attention_capacity=hot_cache.size(0) * _BLOCK,
        attention_block_stride=_BLOCK,
    )

    tokens = [i * 3 for i in range(_TOPK)]
    logical_clean = torch.tensor([tokens], dtype=torch.int32, device=device)
    logical_two_seg = _encode_two_segment_row(tokens[1::2], tokens[0::2]).unsqueeze(0).to(device)
    hot_table = torch.arange(1, hot_cap // _BLOCK + 1, dtype=torch.int32, device=device).unsqueeze(0)
    dgi = torch.full((2, hot_cap), -1, dtype=torch.int32, device=device)
    lru = torch.arange(hot_cap, dtype=torch.int32, device=device).to(torch.int16).unsqueeze(0).repeat(2, 1)
    states = torch.tensor([0], dtype=torch.int32, device=device)
    req_ids = torch.zeros(1, dtype=torch.int32, device=device)
    source = torch.arange(1, source_cols + 1, dtype=torch.int32, device=device).unsqueeze(0)
    resident = torch.full((2, source_cols), -1, dtype=torch.int32, device=device)
    resident[0, 0] = 1  # Valid Resident block 1 must NOT alias with resident_null = 2^32 + 1!
    valid_rows = torch.tensor([1], dtype=torch.int32, device=device)
    hot_indices = torch.full((1, _TOPK), -1, dtype=torch.int32, device=device)
    attn_indices = torch.full((1, _TOPK), -1, dtype=torch.int32, device=device)
    plan = torch.full((1, _TOPK + HOST_PLAN_BITMAP_WORDS), -1, dtype=torch.int32, device=device)
    stats = torch.zeros(2, dtype=torch.int64, device=device)

    try:
        # Step 1: Fallback to legacy hisparse_resolve_residency (e.g. valid_counts passed even with plan_inputs set!).
        qsl = torch.tensor([0, 1], dtype=torch.int32, device=device)
        ops.plan_inputs = (qsl, None, None)
        valid_counts_buf = torch.zeros(1, dtype=torch.int32, device=device)
        ops.hisparse_resolve_residency(
            host_cache,
            hot_cache,
            hot_table,
            logical_clean,
            hot_indices,
            dgi,
            lru,
            states,
            hot_cap,
            hot_cap,
            stats,
            attn_indices,
            _BLOCK,
            req_ids,
            source,
            _BLOCK,
            valid_counts_buf,
            None,
            None,
            None,
            resident,
            _BLOCK,
            valid_rows,
            resident_null_block=resident_null,
            overlap_plan=None,
        )
        torch.npu.synchronize()
        expected_host_tokens = sum(1 for t in tokens if t >= _BLOCK)
        assert int(stats[1].item()) == expected_host_tokens

        # Step 2: Switch back to pure-decode HisparseResolvePlan (valid_counts=None, optional swaps=None).
        stats.zero_()
        ops.hisparse_resolve_residency(
            host_cache,
            hot_cache,
            hot_table,
            logical_two_seg,
            hot_indices,
            dgi,
            lru,
            states,
            hot_cap,
            hot_cap,
            stats,
            attn_indices,
            _BLOCK,
            req_ids,
            source,
            _BLOCK,
            None,
            None,
            None,
            None,
            resident,
            _BLOCK,
            valid_rows,
            resident_null_block=resident_null,
            overlap_plan=plan,
        )
        torch.npu.synchronize()
    finally:
        host_cache._hisparse_registration.close()

    # Zero spurious misses after fallback -> ResolvePlan switch, and Resident page 0 (block 1) stayed Resident!
    assert int(stats[0].item()) == expected_host_tokens
    assert int(stats[1].item()) == 0
    assert torch.all(plan[0, :_TOPK] == -1)
    assert torch.all(plan[0, _TOPK:] == 0)
    _verify_c8_plan_semantics(
        _strip_cutoff(logical_two_seg).cpu(),
        hot_indices.cpu(),
        attn_indices.cpu(),
        plan.cpu(),
        source.cpu(),
        resident.cpu(),
        req_ids.cpu(),
        states.cpu(),
        _BLOCK,
        resident_null_block=resident_null,
    )


@_a5_only
def test_resolve_plan_unsorted_multi_segment_and_error_reporting():
    """Regression for P2 #2 & P2 #3: 4-segment unsorted / embedded -1 rows, non-zero nullBlock, and error reporting."""
    device = torch.device("npu")
    hot_cap = 4096
    source_cols = 64
    host_rows = (source_cols + 4) * _BLOCK
    hot_rows = (hot_cap // _BLOCK + 4) * _BLOCK
    exchange = _get_shared_exchange(device, requests=4, vector_cores=64)

    # 1. Four unsorted descending/ascending segments + embedded -1s + valid Resident block 0 (null_block = -1).
    raw = torch.full((1, _TOPK), -1, dtype=torch.int32)
    seg_a = list(range(500, 400, -1))  # descending!
    seg_b = [10, 5, 2500, 1200]  # arbitrary unsorted!
    seg_c = [3000, 1500, 800]  # third unsorted segment!
    raw[0, 0:100] = torch.tensor(seg_a, dtype=torch.int32)
    raw[0, 120:124] = torch.tensor(seg_b, dtype=torch.int32)  # embedded -1s at 100..119!
    raw[0, 150:153] = torch.tensor(seg_c, dtype=torch.int32)
    logical = raw.to(device)

    starts = torch.tensor([0, 1], dtype=torch.int32, device=device)
    states = torch.tensor([0], dtype=torch.int32, device=device)
    req_ids = torch.zeros(1, dtype=torch.int32, device=device)
    valid_rows = torch.tensor([1], dtype=torch.int32, device=device)
    source = torch.arange(1, source_cols + 1, dtype=torch.int32, device=device).unsqueeze(0)
    resident = torch.full((1, source_cols), -1, dtype=torch.int32, device=device)
    resident[0, 0] = 0  # Resident page 0 mapped to physical block 0 (valid when resident_null_block == -1)!
    hot_table = torch.arange(1, hot_cap // _BLOCK + 1, dtype=torch.int32, device=device).unsqueeze(0)

    tags = torch.full((1, hot_cap), -1, dtype=torch.int32, device=device)
    shadow = torch.full((1, hot_cap), -1, dtype=torch.int32, device=device)
    lru = torch.arange(hot_cap, dtype=torch.int32, device=device).to(torch.int16).unsqueeze(0)
    physical = torch.full((1, _TOPK), -9, dtype=torch.int32, device=device)
    attention = torch.full((1, _TOPK), -9, dtype=torch.int32, device=device)
    swap_host = torch.full((1, _TOPK), -9, dtype=torch.int32, device=device)
    swap_device = torch.full((1, _TOPK), -9, dtype=torch.int32, device=device)
    swap_counts = torch.full((1,), -9, dtype=torch.int32, device=device)
    stats = torch.zeros(2, dtype=torch.int64, device=device)
    plan = torch.full((1, _TOPK + HOST_PLAN_BITMAP_WORDS), -9, dtype=torch.int32, device=device)
    errors = torch.full((1, 8), -9, dtype=torch.int32, device=device)

    torch.ops._C_ascend.hisparse_resolve_plan(
        logical,
        starts,
        states,
        source,
        resident,
        hot_table,
        valid_rows,
        None,
        None,
        req_ids,
        tags,
        shadow,
        lru,
        physical,
        attention,
        swap_host,
        swap_device,
        swap_counts,
        stats,
        host_rows,
        hot_rows,
        _BLOCK,
        1,
        exchange,
        4,
        plan,
        errors,
        hot_cap,
        -1,
    )
    torch.npu.synchronize()

    valid_count = len(seg_a) + len(seg_b) + len(seg_c)
    phys_cpu = physical[0].cpu().tolist()
    assert all(v >= 0 for v in phys_cpu[:valid_count])
    assert all(v == -1 for v in phys_cpu[valid_count:])
    # Tokens 5 and 10 are in page 0 -> Resident block 0 -> physical rows 5 and 10!
    assert 5 in phys_cpu[:valid_count] and 10 in phys_cpu[:valid_count]
    expected_host_tokens = [t for t in seg_a + seg_b + [3000, 1500, 800] if t >= _BLOCK]
    assert int(swap_counts[0].item()) == len(expected_host_tokens)
    assert torch.all(errors == 0)

    # 2. Error reporting in non-overlap mode: corrupt LRU slot reports errors[0, 0] == -1 and fails closed.
    bad_lru = lru.clone()
    bad_lru[0, 7] = hot_cap + 5
    tags_before = tags.clone()
    torch.ops._C_ascend.hisparse_resolve_plan(
        logical,
        starts,
        states,
        source,
        resident,
        hot_table,
        valid_rows,
        None,
        None,
        req_ids,
        tags,
        shadow,
        bad_lru,
        physical,
        attention,
        None,
        None,
        None,
        None,
        host_rows,
        hot_rows,
        _BLOCK,
        1,
        exchange,
        4,
        None,
        errors,
        hot_cap,
        -1,
    )
    torch.npu.synchronize()
    assert int(errors[0, 0].item()) == -1
    assert torch.all(physical == -1)
    assert torch.all(attention == -1)
    assert torch.equal(tags, tags_before)
