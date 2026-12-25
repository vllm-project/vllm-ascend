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
    merged = sorted(gt_tokens) + sorted(eq_tokens)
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
    expect_cold_start: bool = False,
) -> None:
    """Verify physical rows, attention mapping, C8 refill routes, bitmaps, and unique miss writers."""
    rows, topk = clean_logical.shape
    writers_per_req: dict[tuple[int, int], int] = {}
    expected_misses: set[tuple[int, int]] = set()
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
            else:
                host_row = int(source[req, pg]) * _BLOCK + off
                expected_misses.add((req, host_row))
                if expect_cold_start:
                    assert route != -1, f"cold-start miss at row={r} col={c} unexpectedly had route=-1"
                if route != -1:
                    assert route == host_row or route == -2 - host_row, (
                        f"row={r} col={c}: tok={tok} wrong host route={route}, expected {host_row} or {-2 - host_row}"
                    )
                    if route == host_row:
                        writers_per_req[(req, host_row)] = writers_per_req.get((req, host_row), 0) + 1
                    grp = c >> 5
                    if grp < 32:
                        low_mask |= 1 << grp
                    else:
                        high_mask |= 1 << (grp - 32)
        assert int(plan[r, topk]) & 0xFFFFFFFF == low_mask
        assert int(plan[r, topk + 1]) & 0xFFFFFFFF == high_mask
        assert torch.all(plan[r, topk + 2 :] == 0)
    if expect_cold_start:
        assert set(writers_per_req.keys()) == expected_misses
        assert all(count == 1 for count in writers_per_req.values())


def _build_skewed_gt_4096_rows(mode: str) -> tuple[torch.Tensor, int]:
    """Build rows where core 0 receives >6100 unique Host tokens even under 4-core quartile partitioning."""
    row0 = list(range(0, 2047)) + [122952]
    row1 = list(range(2047, 4095))
    row2 = list(range(4095, 6143))
    row3 = list(range(122951, 124999))
    raw_rows = [row0, row1, row2, row3]
    hot_cap = 8192
    if mode == "bitmap_5rows":
        # 5 rows with >8704 candidates on core 0 forces `useSortedMerge = false` (`index_token_bitmap` > 4096).
        raw_rows = [
            list(range(0, 2048)),
            list(range(1024, 3072)),
            list(range(2048, 4096)),
            list(range(3072, 5120)),
            list(range(4096, 6143)) + [124999],
        ]
        hot_cap = 12288
    encoded = [_encode_two_segment_row(r[1::2], r[0::2]) for r in raw_rows]
    return torch.stack(encoded), hot_cap


@pytest.mark.parametrize(
    ("mode", "team_size"),
    [("sorted_merge_4rows", 2), ("sorted_merge_4rows", 4), ("bitmap_5rows", 2)],
)
@_a5_only
def test_resolve_plan_skewed_gt_4096_unique_tokens(mode, team_size):
    """Regression for P1 #1: >6100 unique Host tokens on core 0 across sorted-merge and bitmap paths."""
    device = torch.device("npu")
    logical_cpu, hot_cap = _build_skewed_gt_4096_rows(mode)
    rows = logical_cpu.size(0)
    logical = logical_cpu.to(device)
    clean_logical = _strip_cutoff(logical).cpu()
    source_cols = 1000
    host_rows = (source_cols + 4) * _BLOCK
    hot_rows = (hot_cap // _BLOCK + 8) * _BLOCK
    attn_stride = 192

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
        1,
        exchange,
        team_size,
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
        expect_cold_start=True,
    )
    expected_union = {
        int(source[0, t // _BLOCK]) * _BLOCK + (t % _BLOCK) for t in clean_logical.flatten().tolist() if t >= 0
    }
    total_swaps = int(swap_counts.sum().item())
    assert total_swaps == len(expected_union)
    assert int(stats[1].item()) == len(expected_union)
    assert set(swap_host.flatten()[:total_swaps].cpu().tolist()) == expected_union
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
            expect_cold_start=True,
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
    """Regression for P2-1/P2-2, padded -1 states, 64-bit resident_null_block, and #27003 Hot capacities."""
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
        resolve_plan_requests=4,
    )
    ops = HiSparseNPUOps(
        host_cache._hisparse_registration,
        workspace,
        attention_capacity=hot_cache.size(0) * _BLOCK,
        attention_block_stride=_BLOCK,
    )
    assert workspace.resolve_plan is not None
    orig_op = workspace.resolve_plan.resolve_op
    plan_calls = 0

    def _counting_resolve_op(*call_args):
        nonlocal plan_calls
        plan_calls += 1
        return orig_op(*call_args)

    workspace.resolve_plan.resolve_op = _counting_resolve_op

    tokens = [i * 3 for i in range(_TOPK)]
    logical_clean = torch.tensor([tokens], dtype=torch.int32, device=device)
    logical_two_seg = _encode_two_segment_row(tokens[1::2], tokens[0::2]).unsqueeze(0).to(device)
    hot_table = torch.arange(1, hot_cap // _BLOCK + 1, dtype=torch.int32, device=device).unsqueeze(0).repeat(4, 1)
    dgi = torch.full((4, hot_cap), -1, dtype=torch.int32, device=device)
    lru = torch.arange(hot_cap, dtype=torch.int32, device=device).to(torch.int16).unsqueeze(0).repeat(4, 1)
    # Include padded -1 entries alongside state 0 so Triton fallback sync is tested against state-0 clobbering.
    states = torch.tensor([0, -1, -1, -1], dtype=torch.int32, device=device)
    req_ids = torch.zeros(1, dtype=torch.int32, device=device)
    source = torch.arange(1, source_cols + 1, dtype=torch.int32, device=device).unsqueeze(0).repeat(4, 1)
    resident = torch.full((4, source_cols), -1, dtype=torch.int32, device=device)
    resident[0, 0] = 1
    valid_rows = torch.tensor([1], dtype=torch.int32, device=device)
    hot_indices = torch.full((1, _TOPK), -1, dtype=torch.int32, device=device)
    attn_indices = torch.full((1, _TOPK), -1, dtype=torch.int32, device=device)
    plan = torch.full((1, _TOPK + HOST_PLAN_BITMAP_WORDS), -1, dtype=torch.int32, device=device)
    stats = torch.zeros(2, dtype=torch.int64, device=device)

    try:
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
        assert plan_calls == 0
        assert int(stats[1].item()) == expected_host_tokens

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

    assert plan_calls == 1
    assert int(stats[0].item()) == expected_host_tokens
    assert int(stats[1].item()) == 0
    assert torch.all(plan[0, :_TOPK] == -1)
    assert torch.all(plan[0, _TOPK:] == 0)


@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
@_a5_only
def test_resolve_plan_current_writes_block_zero_and_mtp_causal_mask(slot_dtype):
    """Regression for P2-3: current-step slot_mapping in physical block 0 (null_block=-1) and MTP causal mask."""
    device = torch.device("npu")
    rows, hot_cap, source_cols = 4, 4096, 16
    host_rows = (source_cols + 2) * _BLOCK
    hot_rows = (hot_cap // _BLOCK + 2) * _BLOCK
    exchange = _get_shared_exchange(device, requests=4, vector_cores=64)

    # Sequence length is 516 across 4 MTP rows -> current-step written tokens are 512, 513, 514, 515.
    # Slots 5 and 6 live in physical block 0 (valid when resident_null_block == -1).
    logical_rows = [_encode_two_segment_row([0, 512, 513], [514, 515]) for _ in range(rows)]
    logical = torch.stack(logical_rows).to(device)
    starts = torch.tensor([0, rows], dtype=torch.int32, device=device)
    states = torch.tensor([0], dtype=torch.int32, device=device)
    req_ids = torch.zeros(rows, dtype=torch.int32, device=device)
    valid_rows = torch.tensor([rows], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([516], dtype=torch.int32, device=device)
    slot_mapping = torch.tensor([5, 6, 130, 131], dtype=slot_dtype, device=device)

    source = torch.arange(1, source_cols + 1, dtype=torch.int32, device=device).unsqueeze(0)
    resident = torch.full((1, source_cols), -1, dtype=torch.int32, device=device)
    resident[0, 0] = 0  # Historical token 0 also resides in physical block 0 -> physical row 0.
    hot_table = torch.arange(2, hot_cap // _BLOCK + 2, dtype=torch.int32, device=device).unsqueeze(0)

    tags = torch.full((1, hot_cap), -1, dtype=torch.int32, device=device)
    shadow = torch.full((1, hot_cap), -1, dtype=torch.int32, device=device)
    lru = torch.arange(hot_cap, dtype=torch.int32, device=device).to(torch.int16).unsqueeze(0)
    physical = torch.full((rows, _TOPK), -9, dtype=torch.int32, device=device)
    attention = torch.full((rows, _TOPK), -9, dtype=torch.int32, device=device)
    plan = torch.full((rows, _TOPK + HOST_PLAN_BITMAP_WORDS), -9, dtype=torch.int32, device=device)

    torch.ops._C_ascend.hisparse_resolve_plan(
        logical,
        starts,
        states,
        source,
        resident,
        hot_table,
        valid_rows,
        seq_lens,
        slot_mapping,
        req_ids,
        tags,
        shadow,
        lru,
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
        plan,
        None,
        hot_cap,
        -1,
    )
    torch.npu.synchronize()

    phys_cpu = physical.cpu()
    assert phys_cpu[0, :5].tolist() == [0, 5, -1, -1, -1]
    assert phys_cpu[1, :5].tolist() == [0, 5, 6, -1, -1]
    assert phys_cpu[2, :5].tolist() == [0, 5, 6, 130, -1]
    assert phys_cpu[3, :5].tolist() == [0, 5, 6, 130, 131]
    assert torch.all(plan[:, :_TOPK] == -1)


@_a5_only
def test_resolve_plan_unsorted_column_order_and_padding_error_clear():
    """Regression for P2-4 & P3-2: exact column order on unsorted/embedded -1 rows and padding error clearing."""
    device = torch.device("npu")
    hot_cap, source_cols = 4096, 64
    host_rows = (source_cols + 4) * _BLOCK
    hot_rows = (hot_cap // _BLOCK + 4) * _BLOCK
    exchange = _get_shared_exchange(device, requests=4, vector_cores=64)

    # Row 0: [3, 1, 2, 0] in Resident block 1 + unsorted Host tokens & embedded -1s; Row 1: trailing padded row.
    raw = torch.full((2, _TOPK), -1, dtype=torch.int32)
    raw[0, 0:4] = torch.tensor([3, 1, 2, 0], dtype=torch.int32)
    raw[0, 10:14] = torch.tensor([3000, 1500, 800, 2500], dtype=torch.int32)  # embedded -1s at cols 4..9!
    logical = raw.to(device)

    starts = torch.tensor([0, 1], dtype=torch.int32, device=device)
    states = torch.tensor([0], dtype=torch.int32, device=device)
    req_ids = torch.zeros(2, dtype=torch.int32, device=device)
    valid_rows = torch.tensor([1], dtype=torch.int32, device=device)
    source = torch.arange(1, source_cols + 1, dtype=torch.int32, device=device).unsqueeze(0)
    resident = torch.full((1, source_cols), -1, dtype=torch.int32, device=device)
    resident[0, 0] = 1  # Tokens 3, 1, 2, 0 -> physical rows 131, 129, 130, 128 in exact input column order!
    hot_table = torch.arange(2, hot_cap // _BLOCK + 2, dtype=torch.int32, device=device).unsqueeze(0)

    tags = torch.full((1, hot_cap), -1, dtype=torch.int32, device=device)
    shadow = torch.full((1, hot_cap), -1, dtype=torch.int32, device=device)
    lru = torch.arange(hot_cap, dtype=torch.int32, device=device).to(torch.int16).unsqueeze(0)
    physical = torch.full((2, _TOPK), -9, dtype=torch.int32, device=device)
    attention = torch.full((2, _TOPK), -9, dtype=torch.int32, device=device)
    plan = torch.full((2, _TOPK + HOST_PLAN_BITMAP_WORDS), -9, dtype=torch.int32, device=device)
    errors = torch.full((2, 8), -9, dtype=torch.int32, device=device)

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
        plan,
        errors,
        hot_cap,
        -1,
    )
    torch.npu.synchronize()

    phys0 = physical[0].cpu().tolist()
    attn0 = attention[0].cpu().tolist()
    plan0 = plan[0].cpu().tolist()
    # Exact column-by-column match for [3, 1, 2, 0], embedded -1s at cols 4..9, and Host tokens at cols 10..13.
    assert phys0[:4] == [131, 129, 130, 128]
    assert phys0[4:10] == [-1] * 6
    assert all(v >= 2 * _BLOCK for v in phys0[10:14])
    assert all(v == -1 for v in phys0[14:])
    # Compacted attention & C8 refill plan keep exact relative column order [0..3, 10..13].
    assert attn0[:4] == [131, 129, 130, 128]
    assert attn0[4:8] == phys0[10:14]
    assert all(v == -1 for v in attn0[8:])
    expected_routes = [int(source[0, t // _BLOCK]) * _BLOCK + (t % _BLOCK) for t in [3000, 1500, 800, 2500]]
    assert plan0[:4] == [-1, -1, -1, -1]
    assert plan0[4:8] == expected_routes
    # Both active row 0 and padded row 1 errors must be cleared to 0.
    assert torch.all(errors == 0)

    # Corrupt LRU in non-overlap mode must preserve errors[0, 0] == -1 while still clearing padded row errors[1] to 0.
    bad_lru = lru.clone()
    bad_lru[0, 3] = hot_cap + 9
    errors.fill_(-9)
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
    assert torch.all(errors[1] == 0)
    assert torch.all(physical == -1)
    assert torch.equal(tags, tags_before)
