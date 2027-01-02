# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the fused Triton-Ascend DSpark SWA indices kernel.

Checks the kernel against the eager reference implementation copied from
vllm_ascend.attention.dsa_v1.build_dspark_swa_indices, including the
graph-mode specifics that the integration review called out:

* capacity grid with max_num_reqs > active num_reqs (pad rows must be
  explicitly reset to -1/0 rather than left stale);
* out-variant buffers whose extent exceeds the active rows;
* reused fixed-size buffers with unchanged request-slot count and shrinking
  active rows, including ACL graph replay;
* non-contiguous (column-sliced) block tables: the kernel takes the row
  pitch from ``stride(0)``, not ``shape[1]``;
* int32 metadata inputs (query_start_loc / seq_lens / block_table);
* the eager-vs-triton boundary on padded rows is asserted as an
  intentional difference, not a regression.
"""

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.dspark_swa_indices import (
    build_dspark_swa_slot_indices_triton,
    dspark_swa_indices_supported,
)

DEVICE = "npu"


def eager_dspark_swa_indices(
    block_table,
    num_speculative_tokens,
    window_size,
    block_size,
    query_start_loc,
    seq_lens,
    num_decode_tokens=None,
    index_width=None,
):
    """Reference implementation (mirrors dsa_v1.build_dspark_swa_indices)."""

    if index_width is None:
        min_width = int(window_size) + int(num_speculative_tokens) + 1
        index_width = ((min_width + 127) // 128) * 128

    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    prefix_lens = seq_lens - query_lens
    start_pos = (prefix_lens - int(window_size)).clamp(min=0)
    visible_lens = seq_lens - start_pos

    cols = torch.arange(index_width, device=start_pos.device)
    col_mask = cols[None, :] < visible_lens[:, None]
    pos = start_pos[:, None] + cols[None, :]
    block_nums = pos // block_size
    safe_nums = block_nums.clamp(min=0, max=int(block_table.shape[1]) - 1)
    block_offsets = pos % block_size
    block_ids = torch.gather(block_table, 1, safe_nums)
    slot_ids = (block_ids * block_size + block_offsets).to(torch.int32)
    slot_ids = slot_ids.where(col_mask, torch.full_like(slot_ids, -1))

    if num_decode_tokens is None:
        num_decode_tokens = int(query_start_loc[-1].item())
    per_token_slots = torch.repeat_interleave(slot_ids, query_lens, dim=0, output_size=num_decode_tokens).unsqueeze(1)
    per_token_lens = torch.repeat_interleave(visible_lens, query_lens, dim=0, output_size=num_decode_tokens)
    return per_token_slots, per_token_lens


def _make_inputs(
    num_reqs,
    num_speculative_tokens,
    window_size,
    block_size,
    max_seq_len,
    max_num_blocks,
    seed=0,
):
    """Uniform-query DSpark decode batch: every request drafts spec+1 tokens."""

    g = torch.Generator().manual_seed(seed)
    num_query_per_req = num_speculative_tokens + 1
    query_lens = torch.full((num_reqs,), num_query_per_req, dtype=torch.int64)
    query_start_loc = torch.zeros(num_reqs + 1, dtype=torch.int64)
    torch.cumsum(query_lens, 0, out=query_start_loc[1:])
    seq_lens = torch.randint(low=num_query_per_req, high=max_seq_len, size=(num_reqs,), dtype=torch.int64, generator=g)
    block_table = torch.randint(low=0, high=200_000, size=(num_reqs, max_num_blocks), dtype=torch.int32, generator=g)
    return query_start_loc, seq_lens, block_table


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(
    (
        "num_reqs",
        "num_speculative_tokens",
        "window_size",
        "block_size",
        "max_seq_len",
        "max_num_blocks",
    ),
    [
        pytest.param(1, 4, 944, 128, 1200, 16, id="single-req"),
        pytest.param(2, 4, 124, 16, 512, 32, id="fill-in-at-alignment-boundary"),
        pytest.param(2, 4, 252, 16, 512, 32, id="fill-in-with-384-columns"),
        pytest.param(8, 4, 944, 128, 1200, 16, id="shape-under-review"),
        pytest.param(64, 4, 944, 128, 4096, 64, id="r64"),
        pytest.param(8, 4, 944, 128, 600, 8, id="seq-len-under-window"),
        pytest.param(4, 4, 944, 4, 300, 128, id="block-size-4"),
        pytest.param(4, 4, 944, 64, 2000, 64, id="block-size-64"),
        pytest.param(8, 1, 512, 128, 800, 8, id="spec-1"),
        pytest.param(8, 7, 512, 128, 800, 8, id="spec-7"),
        pytest.param(5, 4, 944, 128, 5000, 64, id="odd-num-reqs"),
        pytest.param(32, 4, 944, 128, 100_000, 2048, id="long-context"),
        pytest.param(16, 4, 944, 128, 1200, 6, id="block-table-narrow"),
        # window_size 8192 -> index_width 8320: not divisible by the default
        # BLOCK_W=1024. Before the cdiv fix the tail programs read past the
        # qsl/seq_lens arrays (MTE "DDR address out of range" vector-core
        # fault); the tail column block must store with a lane mask.
        pytest.param(8, 3, 8192, 128, 16_384, 128, id="window-8k-unaligned-width"),
        pytest.param(8, 4, 512, 128, 1200, 16, id="window-544-unaligned-width"),
    ],
)
def test_triton_matches_eager(
    num_reqs,
    num_speculative_tokens,
    window_size,
    block_size,
    max_seq_len,
    max_num_blocks,
):
    """Active rows must match the eager chain bit-exactly on every fuzz shape."""

    if not dspark_swa_indices_supported(block_size, max_num_blocks):
        pytest.skip("triton fast path not supported in this environment")

    query_start_loc, seq_lens, block_table = _make_inputs(
        num_reqs, num_speculative_tokens, window_size, block_size, max_seq_len, max_num_blocks
    )
    query_start_loc = query_start_loc.to(DEVICE)
    seq_lens = seq_lens.to(DEVICE)
    block_table = block_table.to(DEVICE)

    ref_slots, ref_lens = eager_dspark_swa_indices(
        block_table,
        num_speculative_tokens,
        window_size,
        block_size,
        query_start_loc,
        seq_lens,
    )
    out_slots, out_lens = build_dspark_swa_slot_indices_triton(
        block_table,
        num_speculative_tokens,
        window_size,
        block_size,
        query_start_loc,
        seq_lens,
    )

    torch.testing.assert_close(out_slots, ref_slots)
    torch.testing.assert_close(out_lens, ref_lens)
    torch.testing.assert_close((out_slots[:, 0] >= 0).sum(dim=1), out_lens)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_capacity_grid_padding():
    """max_num_reqs > num_reqs: pad rows are reset to (-1, 0), not stale."""

    num_reqs, num_speculative_tokens = 4, 4
    window_size, block_size, max_seq_len, max_num_blocks = 944, 128, 2000, 32
    if not dspark_swa_indices_supported(block_size, max_num_blocks):
        pytest.skip("triton fast path not supported in this environment")

    query_start_loc, seq_lens, block_table = _make_inputs(
        num_reqs, num_speculative_tokens, window_size, block_size, max_seq_len, max_num_blocks
    )
    query_start_loc = query_start_loc.to(DEVICE)
    seq_lens = seq_lens.to(DEVICE)
    block_table = block_table.to(DEVICE)

    num_query_per_req = num_speculative_tokens + 1
    T_active = num_reqs * num_query_per_req
    R_alloc = 16  # capture-size bound, deliberately > num_reqs
    T_padded = R_alloc * num_query_per_req
    index_width = ((window_size + num_speculative_tokens + 127) // 128) * 128

    # Persistent buffers pre-filled with sentinel garbage: after the kernel
    # runs, every row in [T_active, T_padded) must read -1 / 0.
    slots_buf = torch.full((T_padded, 1, index_width), 12345, dtype=torch.int32, device=DEVICE)
    lens_buf = torch.full((T_padded,), 777, dtype=torch.int64, device=DEVICE)

    # qsl/seq_lens padded to the allocation extent: padded requests carry
    # q_len == 0 (clamped cumulative series) and seq_len == 0, mirroring the
    # upstream draft metadata builder.
    qsl_alloc = torch.zeros(R_alloc + 1, dtype=torch.int64, device=DEVICE)
    qsl_alloc[: num_reqs + 1] = query_start_loc
    qsl_alloc[num_reqs + 1 :] = T_active
    seq_lens_alloc = torch.zeros(R_alloc, dtype=torch.int64, device=DEVICE)
    seq_lens_alloc[:num_reqs] = seq_lens
    bt_alloc = torch.zeros((R_alloc, max_num_blocks), dtype=torch.int64, device=DEVICE)
    bt_alloc[:num_reqs] = block_table

    out_slots, out_lens = build_dspark_swa_slot_indices_triton(
        bt_alloc,
        num_speculative_tokens,
        window_size,
        block_size,
        qsl_alloc,
        seq_lens_alloc,
        num_decode_tokens=T_active,
        index_width=index_width,
        indices_output=slots_buf,
        lens_output=lens_buf,
        max_num_reqs=R_alloc,
    )

    # Active extent matches the eager result bit-exactly.
    ref_slots, ref_lens = eager_dspark_swa_indices(
        block_table,
        num_speculative_tokens,
        window_size,
        block_size,
        query_start_loc,
        seq_lens,
        num_decode_tokens=T_active,
        index_width=index_width,
    )
    torch.testing.assert_close(out_slots, ref_slots)
    torch.testing.assert_close(out_lens, ref_lens)

    # Padded extent is explicitly reset (the intentional superset of eager).
    assert torch.equal(slots_buf[T_active:], torch.full_like(slots_buf[T_active:], -1)), (
        "padded slot rows must be -1, found stale values"
    )
    assert torch.equal(lens_buf[T_active:], torch.zeros_like(lens_buf[T_active:])), (
        "padded lens rows must be 0, found stale values"
    )


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("use_graph", [False, True], ids=["eager-launch", "acl-graph-replay"])
@torch.inference_mode()
def test_reused_buffers_clear_inactive_rows(use_graph):
    """Keep six request slots and 90 output rows while active rows shrink."""
    num_reqs, num_speculative_tokens = 6, 14
    window_size, block_size, max_seq_len, max_num_blocks = 944, 128, 2000, 32
    if not dspark_swa_indices_supported(block_size, max_num_blocks):
        pytest.skip("triton fast path not supported in this environment")

    qsl_cpu, seq_lens_cpu, block_table_cpu = _make_inputs(
        num_reqs, num_speculative_tokens, window_size, block_size, max_seq_len, max_num_blocks
    )
    query_start_loc = qsl_cpu.to(dtype=torch.int32, device=DEVICE)
    seq_lens = seq_lens_cpu.to(DEVICE)
    block_table = block_table_cpu.to(DEVICE)
    num_decode_tokens = num_reqs * (num_speculative_tokens + 1)
    index_width = ((window_size + num_speculative_tokens + 127) // 128) * 128
    slots_buf = torch.full((num_decode_tokens, 1, index_width), 12345, dtype=torch.int32, device=DEVICE)
    lens_buf = torch.full((num_decode_tokens,), 777, dtype=torch.int64, device=DEVICE)

    def launch():
        return build_dspark_swa_slot_indices_triton(
            block_table,
            num_speculative_tokens,
            window_size,
            block_size,
            query_start_loc,
            seq_lens,
            num_decode_tokens=num_decode_tokens,
            index_width=index_width,
            indices_output=slots_buf,
            lens_output=lens_buf,
            max_num_reqs=num_reqs,
        )

    # Compile before capture, then replay using the same input/output addresses.
    launch()
    torch.npu.synchronize()
    if use_graph:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            out_slots, out_lens = launch()

    for offsets in ([0, 15, 30, 45, 60, 75, 90], [0, 15, 30, 30, 30, 30, 30], [0, 0, 0, 0, 0, 0, 0]):
        qsl_cpu = torch.tensor(offsets, dtype=torch.int32)
        current_seq_lens = seq_lens_cpu.clone()
        current_seq_lens[qsl_cpu.diff() == 0] = 0
        query_start_loc.copy_(qsl_cpu)
        seq_lens.copy_(current_seq_lens)
        if use_graph:
            graph.replay()
        else:
            out_slots, out_lens = launch()
        torch.npu.synchronize()

        active_rows = offsets[-1]
        ref_slots, ref_lens = eager_dspark_swa_indices(
            block_table_cpu,
            num_speculative_tokens,
            window_size,
            block_size,
            qsl_cpu,
            current_seq_lens,
            num_decode_tokens=active_rows,
            index_width=index_width,
        )
        torch.testing.assert_close(out_slots[:active_rows].cpu(), ref_slots, rtol=0, atol=0)
        torch.testing.assert_close(out_lens[:active_rows].cpu(), ref_lens, rtol=0, atol=0)
        assert torch.all(slots_buf[active_rows:] == -1)
        assert torch.all(lens_buf[active_rows:] == 0)
        assert out_slots.shape == (num_decode_tokens, 1, index_width)
        assert out_lens.shape == (num_decode_tokens,)
        assert out_slots.data_ptr() == slots_buf.data_ptr()
        assert out_lens.data_ptr() == lens_buf.data_ptr()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_num_decode_tokens_is_authoritative():
    """num_decode_tokens drives T_active without any D2H sync."""

    num_reqs, num_speculative_tokens = 3, 4
    window_size, block_size, max_seq_len, max_num_blocks = 944, 128, 2000, 32
    if not dspark_swa_indices_supported(block_size, max_num_blocks):
        pytest.skip("triton fast path not supported in this environment")

    query_start_loc, seq_lens, block_table = _make_inputs(
        num_reqs, num_speculative_tokens, window_size, block_size, max_seq_len, max_num_blocks
    )
    query_start_loc = query_start_loc.to(DEVICE)
    seq_lens = seq_lens.to(DEVICE)
    block_table = block_table.to(DEVICE)

    T_active = num_reqs * (num_speculative_tokens + 1)
    out_slots, out_lens = build_dspark_swa_slot_indices_triton(
        block_table,
        num_speculative_tokens,
        window_size,
        block_size,
        query_start_loc,
        seq_lens,
        num_decode_tokens=T_active,
    )
    ref_slots, ref_lens = eager_dspark_swa_indices(
        block_table,
        num_speculative_tokens,
        window_size,
        block_size,
        query_start_loc,
        seq_lens,
        num_decode_tokens=T_active,
    )
    assert out_slots.shape[0] == T_active
    torch.testing.assert_close(out_slots, ref_slots)
    torch.testing.assert_close(out_lens, ref_lens)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_capacity_grid_exact_sized_inputs():
    """Capacity grid over exact-sized (non-padded) input tensors is safe.

    The production caller pads qsl/seq_lens/block_table to the allocation
    extent, but a capacity grid with max_num_reqs > R must not read past
    exact-sized tensors either: programs with r >= R early-out before
    touching qsl/seq_lens/block_table (previously an MTE out-of-range
    vector-core fault on real hardware).
    """

    num_reqs, num_speculative_tokens = 4, 4
    window_size, block_size, max_seq_len, max_num_blocks = 944, 128, 2000, 32
    if not dspark_swa_indices_supported(block_size, max_num_blocks):
        pytest.skip("triton fast path not supported in this environment")

    query_start_loc, seq_lens, block_table = _make_inputs(
        num_reqs, num_speculative_tokens, window_size, block_size, max_seq_len, max_num_blocks
    )
    query_start_loc = query_start_loc.to(DEVICE)
    seq_lens = seq_lens.to(DEVICE)
    block_table = block_table.to(DEVICE)

    num_query_per_req = num_speculative_tokens + 1
    T_active = num_reqs * num_query_per_req
    R_alloc = 16  # deliberately far beyond the exact-sized inputs
    T_padded = R_alloc * num_query_per_req
    index_width = ((window_size + num_speculative_tokens + 127) // 128) * 128

    slots_buf = torch.full((T_padded, 1, index_width), 12345, dtype=torch.int32, device=DEVICE)
    lens_buf = torch.full((T_padded,), 777, dtype=torch.int64, device=DEVICE)

    out_slots, out_lens = build_dspark_swa_slot_indices_triton(
        block_table,  # exact-sized [num_reqs, max_num_blocks]
        num_speculative_tokens,
        window_size,
        block_size,
        query_start_loc,  # exact-sized [num_reqs + 1]
        seq_lens,  # exact-sized [num_reqs]
        num_decode_tokens=T_active,
        index_width=index_width,
        indices_output=slots_buf,
        lens_output=lens_buf,
        max_num_reqs=R_alloc,
    )

    ref_slots, ref_lens = eager_dspark_swa_indices(
        block_table,
        num_speculative_tokens,
        window_size,
        block_size,
        query_start_loc,
        seq_lens,
        num_decode_tokens=T_active,
        index_width=index_width,
    )
    torch.testing.assert_close(out_slots, ref_slots)
    torch.testing.assert_close(out_lens, ref_lens)
    assert torch.equal(slots_buf[T_active:], torch.full_like(slots_buf[T_active:], -1))
    assert torch.equal(lens_buf[T_active:], torch.zeros_like(lens_buf[T_active:]))


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_active_sized_buffer_warns_and_disables_cleanup():
    """A buffer sliced to the active rows under graph intent must warn.

    The classic eager-style call site passes ``buffer[:T_active]`` as
    indices_output; under a capacity grid (max_num_reqs > R) that silences
    the pad-row cleanup, so the wrapper must flag it instead of failing
    silently. With no graph intent (max_num_reqs is None) the same slice is
    an ordinary allocation choice and must stay quiet.
    """

    num_reqs, num_speculative_tokens = 4, 4
    window_size, block_size, max_seq_len, max_num_blocks = 944, 128, 2000, 32
    if not dspark_swa_indices_supported(block_size, max_num_blocks):
        pytest.skip("triton fast path not supported in this environment")

    query_start_loc, seq_lens, block_table = _make_inputs(
        num_reqs, num_speculative_tokens, window_size, block_size, max_seq_len, max_num_blocks
    )
    query_start_loc = query_start_loc.to(DEVICE)
    seq_lens = seq_lens.to(DEVICE)
    block_table = block_table.to(DEVICE)

    num_query_per_req = num_speculative_tokens + 1
    T_active = num_reqs * num_query_per_req
    index_width = ((window_size + num_speculative_tokens + 127) // 128) * 128

    # Buffer cut to exactly the active rows (the eager-style slice).
    slots_slice = torch.zeros((T_active, 1, index_width), dtype=torch.int32, device=DEVICE)
    lens_slice = torch.zeros((T_active,), dtype=torch.int64, device=DEVICE)

    # Graph intent + active-sized slice -> UserWarning about disabled cleanup.
    with pytest.warns(UserWarning, match="pad-row cleanup is disabled"):
        build_dspark_swa_slot_indices_triton(
            block_table,
            num_speculative_tokens,
            window_size,
            block_size,
            query_start_loc,
            seq_lens,
            num_decode_tokens=T_active,
            index_width=index_width,
            indices_output=slots_slice,
            lens_output=lens_slice,
            max_num_reqs=16,
        )

    # No graph intent + active-sized slice -> no warning.
    import warnings as _warnings

    with _warnings.catch_warnings():
        _warnings.simplefilter("error")
        build_dspark_swa_slot_indices_triton(
            block_table,
            num_speculative_tokens,
            window_size,
            block_size,
            query_start_loc,
            seq_lens,
            num_decode_tokens=T_active,
            index_width=index_width,
            indices_output=slots_slice,
            lens_output=lens_slice,
        )


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_anchor_sampling_num_query_per_req():
    """num_query_per_req=spec (anchor sampling) sizes the grid correctly.

    DSpark anchor-sampling mode drafts num_speculative_tokens queries per
    request (no +1). The capacity grid and pad cleanup must follow that
    factor when it is passed explicitly.
    """

    num_reqs, num_speculative_tokens = 4, 4
    window_size, block_size, max_seq_len, max_num_blocks = 944, 128, 2000, 32
    if not dspark_swa_indices_supported(block_size, max_num_blocks):
        pytest.skip("triton fast path not supported in this environment")

    # Anchor mode: 4 queries per request, NOT spec+1 == 5.
    nqp = num_speculative_tokens
    query_start_loc, seq_lens, block_table = _make_inputs(
        num_reqs, nqp - 1, window_size, block_size, max_seq_len, max_num_blocks
    )
    # Rebuild query_start_loc for nqp-per-request uniform drafting.
    query_lens = torch.full((num_reqs,), nqp, dtype=torch.int64)
    query_start_loc = torch.zeros(num_reqs + 1, dtype=torch.int64)
    torch.cumsum(query_lens, 0, out=query_start_loc[1:])
    query_start_loc = query_start_loc.to(DEVICE)
    seq_lens = seq_lens.to(DEVICE)
    block_table = block_table.to(DEVICE)

    T_active = num_reqs * nqp
    R_alloc = 8
    T_padded = R_alloc * nqp
    index_width = ((window_size + num_speculative_tokens + 127) // 128) * 128

    slots_buf = torch.full((T_padded, 1, index_width), 12345, dtype=torch.int32, device=DEVICE)
    lens_buf = torch.full((T_padded,), 777, dtype=torch.int64, device=DEVICE)

    out_slots, out_lens = build_dspark_swa_slot_indices_triton(
        block_table,
        num_speculative_tokens,
        window_size,
        block_size,
        query_start_loc,
        seq_lens,
        num_decode_tokens=T_active,
        index_width=index_width,
        indices_output=slots_buf,
        lens_output=lens_buf,
        max_num_reqs=R_alloc,
        num_query_per_req=nqp,
    )

    ref_slots, ref_lens = eager_dspark_swa_indices(
        block_table,
        num_speculative_tokens,
        window_size,
        block_size,
        query_start_loc,
        seq_lens,
        num_decode_tokens=T_active,
        index_width=index_width,
    )
    torch.testing.assert_close(out_slots, ref_slots)
    torch.testing.assert_close(out_lens, ref_lens)
    # Pad extent follows nqp == spec, not spec + 1.
    assert torch.equal(slots_buf[T_active:], torch.full_like(slots_buf[T_active:], -1))
    assert torch.equal(lens_buf[T_active:], torch.zeros_like(lens_buf[T_active:]))


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_capacity_grid_exact_allocation_boundary():
    """num_reqs == R_alloc: every grid program owns an active request.

    The capacity grid is sized by R_alloc, so num_reqs == R_alloc is the
    boundary where no pad programs exist beyond the active extent: the
    R-guard (r >= R) never trips, yet T_padded == T_active means the pad
    cleanup loop body is empty. This exercises the eligibility boundary the
    wiring layer relies on (num_reqs <= max_num_reqs_for_dspark() passing
    with equality) and pins that a full-capacity batch is bit-exact against
    eager with zero stale rows.
    """

    num_reqs, num_speculative_tokens = 8, 4
    window_size, block_size, max_seq_len, max_num_blocks = 944, 128, 2000, 32
    if not dspark_swa_indices_supported(block_size, max_num_blocks):
        pytest.skip("triton fast path not supported in this environment")

    query_start_loc, seq_lens, block_table = _make_inputs(
        num_reqs, num_speculative_tokens, window_size, block_size, max_seq_len, max_num_blocks
    )
    query_start_loc = query_start_loc.to(DEVICE)
    seq_lens = seq_lens.to(DEVICE)
    block_table = block_table.to(DEVICE)

    num_query_per_req = num_speculative_tokens + 1
    T_active = num_reqs * num_query_per_req
    R_alloc = num_reqs  # boundary: allocation capacity exactly equals demand
    T_padded = R_alloc * num_query_per_req
    index_width = ((window_size + num_speculative_tokens + 127) // 128) * 128

    slots_buf = torch.full((T_padded, 1, index_width), 12345, dtype=torch.int32, device=DEVICE)
    lens_buf = torch.full((T_padded,), 777, dtype=torch.int64, device=DEVICE)

    out_slots, out_lens = build_dspark_swa_slot_indices_triton(
        block_table,
        num_speculative_tokens,
        window_size,
        block_size,
        query_start_loc,
        seq_lens,
        num_decode_tokens=T_active,
        index_width=index_width,
        indices_output=slots_buf,
        lens_output=lens_buf,
        max_num_reqs=R_alloc,
    )

    ref_slots, ref_lens = eager_dspark_swa_indices(
        block_table,
        num_speculative_tokens,
        window_size,
        block_size,
        query_start_loc,
        seq_lens,
        num_decode_tokens=T_active,
        index_width=index_width,
    )
    torch.testing.assert_close(out_slots, ref_slots)
    torch.testing.assert_close(out_lens, ref_lens)
    # T_padded == T_active: the whole buffer is the active extent and every
    # row was rewritten (no sentinel survives anywhere).
    assert not torch.equal(slots_buf, torch.full_like(slots_buf, 12345))
    assert torch.equal(out_slots.view(T_active, index_width), slots_buf.view(T_active, index_width))


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_non_contiguous_block_table():
    """A column-sliced block table must resolve rows via stride(0), not B.

    Mirrors the production caller, which passes
    ``block_table_tensor[:num_reqs]`` — a row slice of the padded
    allocation whose stride(0) can differ from shape[1] when the
    underlying tensor was allocated wider. The kernel must honor the
    actual row pitch instead of assuming contiguous rows.
    """

    num_reqs, num_speculative_tokens = 8, 4
    window_size, block_size, max_seq_len, max_num_blocks = 944, 128, 2000, 32
    if not dspark_swa_indices_supported(block_size, max_num_blocks):
        pytest.skip("triton fast path not supported in this environment")

    query_start_loc, seq_lens, block_table = _make_inputs(
        num_reqs, num_speculative_tokens, window_size, block_size, max_seq_len, max_num_blocks
    )
    query_start_loc = query_start_loc.to(DEVICE)
    seq_lens = seq_lens.to(DEVICE)
    # Allocate a table wider than the visible columns and hand the kernel a
    # column slice: row pitch (32 + 16) != shape[1] (32), so a kernel that
    # indexes ``bt_ptr + r * B`` would read the wrong rows.
    wide_table = torch.zeros((num_reqs, max_num_blocks + 16), dtype=block_table.dtype, device=DEVICE)
    wide_table[:, :max_num_blocks] = block_table
    sliced_table = wide_table[:, :max_num_blocks]
    assert sliced_table.stride(0) == max_num_blocks + 16 != sliced_table.shape[1]

    ref_slots, ref_lens = eager_dspark_swa_indices(
        sliced_table,
        num_speculative_tokens,
        window_size,
        block_size,
        query_start_loc,
        seq_lens,
    )
    out_slots, out_lens = build_dspark_swa_slot_indices_triton(
        sliced_table,
        num_speculative_tokens,
        window_size,
        block_size,
        query_start_loc,
        seq_lens,
    )
    torch.testing.assert_close(out_slots, ref_slots)
    torch.testing.assert_close(out_lens, ref_lens)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_int32_metadata_inputs():
    """int32 query_start_loc / seq_lens / block_table must work end-to-end.

    The kernel reads qsl/seq_lens/block_table through pointer casts, so the
    JIT must specialize on whatever dtype the runtime metadata carries
    (the warmup path compiles against the real tensors' dtypes).
    """

    num_reqs, num_speculative_tokens = 8, 4
    window_size, block_size, max_seq_len, max_num_blocks = 944, 128, 2000, 32
    if not dspark_swa_indices_supported(block_size, max_num_blocks):
        pytest.skip("triton fast path not supported in this environment")

    query_start_loc, seq_lens, block_table = _make_inputs(
        num_reqs, num_speculative_tokens, window_size, block_size, max_seq_len, max_num_blocks
    )
    query_start_loc = query_start_loc.to(torch.int32).to(DEVICE)
    seq_lens = seq_lens.to(torch.int32).to(DEVICE)
    block_table = block_table.to(torch.int32).to(DEVICE)

    ref_slots, ref_lens = eager_dspark_swa_indices(
        block_table,
        num_speculative_tokens,
        window_size,
        block_size,
        query_start_loc,
        seq_lens,
    )
    out_slots, out_lens = build_dspark_swa_slot_indices_triton(
        block_table,
        num_speculative_tokens,
        window_size,
        block_size,
        query_start_loc,
        seq_lens,
    )
    torch.testing.assert_close(out_slots, ref_slots)
    # The eager chain's lens dtype follows seq_lens (int32 here), while the
    # triton wrapper always allocates int64 lens — a documented contract.
    # Compare values through the canonical int64 dtype.
    torch.testing.assert_close(out_lens, ref_lens.to(torch.int64))


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("bad_block_size", [100, 96, 0])
def test_gate_rejects_non_pow2_block_size(bad_block_size):
    """The host-side gate must reject non-power-of-two block sizes."""

    assert not dspark_swa_indices_supported(bad_block_size, 16)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_gate_accepts_valid_config():
    assert dspark_swa_indices_supported(128, 64)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("use_graph", [False, True], ids=["eager-launch", "npu-graph-replay"])
@pytest.mark.parametrize("window_size", [128, 944], ids=["w128-width256", "w944-width1024"])
@torch.inference_mode()
def test_logical_swa_indices_strided_npu_graph_replay(monkeypatch, use_graph, window_size):
    """Real-NPU capture + shrinking/strided replay for build_dspark_swa_indices_triton.

    Captures a larger active batch (8 requests, 48 tokens) with non-contiguous
    strided query_start_loc (stride 2) and seq_lens (stride 3) plus preallocated
    indices_output / lengths_output, then replays with changed strided query
    starts and smaller/zero/re-expanded active counts at the exact same buffer
    addresses, comparing every index and length (including padded rows) against
    the existing build_dspark_swa_indices reference builder.
    """
    from vllm_ascend.attention import dsa_v1 as dsa_v1_module
    from vllm_ascend.ops.triton.spec_decode.dspark_swa_indices import build_dspark_swa_indices_triton

    num_reqs_bucket = 8
    query_width = 6
    num_tokens = num_reqs_bucket * query_width
    index_width = dsa_v1_module._aligned_dspark_index_width(window_size, query_width)
    block_table = torch.zeros((num_reqs_bucket, 4), dtype=torch.int32, device=DEVICE)

    # Non-contiguous persistent views with poison sentinels in skipped stride lanes.
    q_backing = torch.full((num_reqs_bucket + 1, 2), 99999, dtype=torch.int32, device=DEVICE)
    s_backing = torch.full((num_reqs_bucket, 3), 88888, dtype=torch.int32, device=DEVICE)
    q_strided = q_backing[:, 0]
    s_strided = s_backing[:, 0]
    assert q_strided.stride(0) == 2
    assert s_strided.stride(0) == 3

    indices_buf = torch.full((num_tokens, 1, index_width), 12345, dtype=torch.int32, device=DEVICE)
    lengths_buf = torch.full((num_tokens, 1), 777, dtype=torch.int32, device=DEVICE)
    indices_ptr = indices_buf.data_ptr()
    lengths_ptr = lengths_buf.data_ptr()
    q_ptr = q_strided.data_ptr()
    s_ptr = s_strided.data_ptr()

    # Initial capture state: full 8 active requests.
    q_strided.copy_(torch.tensor([0, 6, 12, 18, 24, 30, 36, 42, 48], dtype=torch.int32))
    s_strided.copy_(torch.tensor([18, 140, 310, 64, 960, 1200, 12, 512], dtype=torch.int32))

    def launch():
        return build_dspark_swa_indices_triton(
            q_strided,
            s_strided,
            num_tokens=num_tokens,
            index_width=index_width,
            window_size=window_size,
            indices_output=indices_buf,
            lengths_output=lengths_buf,
        )

    launch()
    torch.npu.synchronize()
    if use_graph:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            out_idx, out_len = launch()

    replay_cases = [
        # Full 8 active requests with updated lengths.
        ([0, 6, 12, 18, 24, 30, 36, 42, 48], [24, 150, 400, 70, 980, 1500, 30, 600]),
        # Smaller active count (5 requests) + variable strided query starts (total 27 active rows, 21 padded rows).
        ([0, 4, 10, 15, 21, 27, 27, 27, 27], [40, 200, 1050, 15, 512, 777, 888, 999]),
        # Shrunk to 2 active requests (12 active rows, 36 padded rows) with stale non-zero tail seq_lens.
        ([0, 6, 12, 12, 12, 12, 12, 12, 12], [131, 1400, 555, 666, 777, 888, 999, 1111]),
        # Zero active requests (all 48 rows padded).
        ([0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0]),
        # Re-expanded to 6 active requests (36 active rows, 12 padded rows) to verify zero sticky -1/0 rows.
        ([0, 6, 12, 18, 24, 30, 36, 36, 36], [10, 129, 256, 950, 1800, 72, 0, 0]),
    ]

    for offsets, lens in replay_cases:
        q_cpu = torch.tensor(offsets, dtype=torch.int32)
        s_cpu = torch.tensor(lens, dtype=torch.int32)
        q_strided.copy_(q_cpu)
        s_strided.copy_(s_cpu)
        if use_graph:
            graph.replay()
        else:
            out_idx, out_len = launch()
        torch.npu.synchronize()

        assert q_strided.data_ptr() == q_ptr
        assert s_strided.data_ptr() == s_ptr
        assert out_idx.data_ptr() == indices_ptr
        assert out_len.data_ptr() == lengths_ptr
        assert torch.all(q_backing[:, 1] == 99999)
        assert torch.all(s_backing[:, 1:] == 88888)

        # Compare every index and length (including all padded rows) against the existing eager builder.
        ref_idx_buf = torch.full_like(indices_buf, -77)
        ref_len_buf = torch.full_like(lengths_buf, -33)
        q_ref = q_strided.clone()
        s_ref = s_strided.clone()
        # Zero inactive seq_lens for the reference builder just as prepare_dflash_inputs_triton does.
        s_ref[q_ref.diff() == 0] = 0
        with monkeypatch.context() as m:
            m.setattr(dsa_v1_module, "build_dspark_swa_indices_triton", None)
            ref_idx, ref_len = dsa_v1_module.build_dspark_swa_indices(
                block_table,
                query_width - 1,
                window_size,
                128,
                q_ref,
                s_ref,
                num_tokens,
                index_width=index_width,
                indices_output=ref_idx_buf,
                use_logical_indices=True,
                num_query_per_req=query_width,
                lengths_output=ref_len_buf,
            )

        assert torch.equal(indices_buf, ref_idx)
        assert torch.equal(lengths_buf, ref_len)
        active_rows = offsets[-1]
        assert torch.all(indices_buf[active_rows:] == -1)
        assert torch.all(lengths_buf[active_rows:] == 0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Requires Ascend A2/A3 standard SWA path",
)
@torch.inference_mode()
def test_v41_in_graph_refresh_npu_graph_replay():
    """Real-NPU 4-stage update_draft_decode_metadata capture + shrinking-batch replay."""
    from types import SimpleNamespace

    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

    from vllm_ascend.attention.dsa_v41 import (
        AscendDSAV41SWAMetadataBuilder,
        DeepseekV41CacheLayer,
        DeepseekV41SWABackend,
    )
    from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
    from vllm_ascend.ops.rope_dsv4 import _ROPE_STATE
    from vllm_ascend.utils import enable_custom_op

    enable_custom_op()
    device = torch.device("npu")
    window_size = 512
    query_width = 6
    num_reqs_bucket = 8
    num_tokens = num_reqs_bucket * query_width
    rotary_dim = 64
    layer_name = "test_draft_23860.layers.0.self_attn.attn"
    config_key = "test_draft_23860_rope_cfg"

    kv_spec = AscendMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
        model_version="deepseek_v41",
    )
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=128, cache_dtype="bfloat16"),
        compilation_config=SimpleNamespace(static_forward_context={}),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=num_tokens, max_num_seqs=num_reqs_bucket),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            tensor_parallel_size=1,
        ),
        speculative_config=SimpleNamespace(
            method="dspark",
            num_speculative_tokens=query_width - 1,
            speculator_config=SimpleNamespace(num_query_tokens=query_width),
        ),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                sliding_window=window_size,
                num_attention_heads=16,
                head_dim=512,
                qk_rope_head_dim=rotary_dim,
                index_topk=512,
            )
        ),
    )
    DeepseekV41CacheLayer(
        vllm_config,
        layer_name,
        SlidingWindowManager.layer_config(kv_spec, sliding_window=window_size),
        DeepseekV41SWABackend,
    )

    full_cos = torch.cos(
        torch.arange(4096 * rotary_dim, dtype=torch.float32, device=device).view(4096, 1, 1, rotary_dim) * 0.01
    )
    full_sin = torch.sin(
        torch.arange(4096 * rotary_dim, dtype=torch.float32, device=device).view(4096, 1, 1, rotary_dim) * 0.01
    )
    buf_cos = torch.ones((num_tokens, 1, 1, rotary_dim), dtype=torch.float32, device=device)
    buf_sin = torch.zeros((num_tokens, 1, 1, rotary_dim), dtype=torch.float32, device=device)

    _ROPE_STATE.layer_info[layer_name] = (config_key, ["default"])
    _ROPE_STATE.registry_summary[config_key] = {"default"}
    _ROPE_STATE.full_rope_cache[config_key] = (full_cos, full_sin)
    _ROPE_STATE.runtime_buffer[config_key] = {"default": (buf_cos, buf_sin)}
    try:
        builder = AscendDSAV41SWAMetadataBuilder(kv_spec, [layer_name], vllm_config, device)
        builder.configure_draft_decode_metadata_update(causal=False, query_width=query_width)
        assert builder.supports_draft_decode_metadata_update is True

        # Persistent device input buffers mutated before each replay.
        query_start_loc = torch.arange(
            0, (num_reqs_bucket + 1) * query_width, query_width, dtype=torch.int32, device=device
        )
        seq_lens = torch.tensor([24, 180, 640, 96, 1024, 530, 42, 700], dtype=torch.int32, device=device)
        slot_mapping = torch.arange(100, 100 + num_tokens, dtype=torch.int64, device=device)
        positions = torch.arange(10, 10 + num_tokens, dtype=torch.int64, device=device)
        block_table = torch.arange(num_reqs_bucket * 16, dtype=torch.int32, device=device).view(num_reqs_bucket, 16)

        common = SimpleNamespace(
            num_reqs=num_reqs_bucket,
            num_actual_tokens=num_tokens,
            num_input_tokens=num_tokens,
            max_query_len=query_width,
            max_seq_len=4096,
            query_start_loc=query_start_loc,
            query_start_loc_cpu=query_start_loc.cpu(),
            seq_lens=seq_lens,
            seq_lens_cpu=None,
            positions=positions,
            slot_mapping=slot_mapping,
            block_table_tensor=block_table,
            causal=False,
        )
        req = builder.build_for_cudagraph_capture(common)
        assert builder.supports_draft_decode_metadata_update is True
        assert req.flat_slot_mapping is not None
        assert req.ori_sparse_indices is not None
        assert req.ori_topk_length is not None
        assert req.smla_metadata is not None

        slot_ptr = req.slot_mapping.data_ptr()
        flat_ptr = req.flat_slot_mapping.data_ptr()
        idx_ptr = req.ori_sparse_indices.data_ptr()
        len_ptr = req.ori_topk_length.data_ptr()
        smla_ptr = req.smla_metadata.data_ptr()
        cos_ptr = req.cos[layer_name].data_ptr()

        # Warmup and capture the 4-stage refresh inside NPUGraph.
        builder.update_draft_decode_metadata(req)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            builder.update_draft_decode_metadata(req)

        ref_builder = AscendDSAV41SWAMetadataBuilder(kv_spec, [layer_name], vllm_config, device)
        ref_builder.configure_draft_decode_metadata_update(causal=False, query_width=query_width)

        for active_reqs, base_pos, base_slot in [(8, 30, 300), (3, 75, 900), (1, 140, 1500), (6, 210, 2200)]:
            active_tokens = active_reqs * query_width
            q_cpu = [min(i, active_reqs) * query_width for i in range(num_reqs_bucket + 1)]
            s_cpu = [base_pos + (i + 1) * 90 if i < active_reqs else 0 for i in range(num_reqs_bucket)]
            # Leave stale non-negative slots in padded tail rows to verify in-graph -1 masking.
            slots_cpu = [base_slot + i if i < active_tokens else 7000 + i for i in range(num_tokens)]
            pos_cpu = [base_pos + i if i < active_tokens else 0 for i in range(num_tokens)]

            query_start_loc.copy_(torch.tensor(q_cpu, dtype=torch.int32))
            seq_lens.copy_(torch.tensor(s_cpu, dtype=torch.int32))
            slot_mapping.copy_(torch.tensor(slots_cpu, dtype=torch.int64))
            positions.copy_(torch.tensor(pos_cpu, dtype=torch.int64))

            graph.replay()
            torch.npu.synchronize()

            assert req.slot_mapping.data_ptr() == slot_ptr
            assert req.flat_slot_mapping.data_ptr() == flat_ptr
            assert req.ori_sparse_indices.data_ptr() == idx_ptr
            assert req.ori_topk_length.data_ptr() == len_ptr
            assert req.smla_metadata.data_ptr() == smla_ptr
            assert req.cos[layer_name].data_ptr() == cos_ptr

            assert torch.all(req.slot_mapping[active_tokens:] == -1)
            assert torch.all(req.flat_slot_mapping[active_tokens:] == -1)
            assert torch.all(req.ori_sparse_indices[active_tokens:] == -1)
            assert torch.all(req.ori_topk_length[active_tokens:] == 0)

            # Build fresh reference metadata on the same padded FULL bucket inputs (with padded slots masked to -1).
            ref_slots = slot_mapping.clone()
            ref_slots[active_tokens:] = -1
            ref_common = SimpleNamespace(
                num_reqs=num_reqs_bucket,
                num_actual_tokens=num_tokens,
                num_input_tokens=num_tokens,
                max_query_len=query_width,
                max_seq_len=4096,
                query_start_loc=query_start_loc,
                query_start_loc_cpu=query_start_loc.cpu(),
                seq_lens=seq_lens,
                seq_lens_cpu=None,
                positions=positions,
                slot_mapping=ref_slots,
                block_table_tensor=block_table,
                causal=False,
            )
            ref_cos_snap = req.cos[layer_name].clone()
            ref_sin_snap = req.sin[layer_name].clone()
            # Probe which words of the 1024-int smla_metadata carrier are written by this SKU's AscendC kernel
            # (e.g. 20 AIC * 45 ints = 900 words on 20-AIC A3; trailing padding words come from torch.empty).
            p1 = torch.full((1024,), 0x11111111, dtype=torch.int32, device=device)
            del p1
            ref_req_1 = ref_builder.build(0, ref_common, full_graph_mode=True)
            assert ref_req_1.smla_metadata is not None
            smla_1 = ref_req_1.smla_metadata.clone()
            p2 = torch.full((1024,), 0x22222222, dtype=torch.int32, device=device)
            del p2
            ref_req = ref_builder.build(0, ref_common, full_graph_mode=True)
            assert ref_req.smla_metadata is not None
            written_mask = smla_1 == ref_req.smla_metadata
            assert int(written_mask.sum().item()) >= 64

            assert torch.equal(req.slot_mapping, ref_req.slot_mapping)
            assert torch.equal(req.flat_slot_mapping, ref_req.flat_slot_mapping)
            assert torch.equal(req.ori_sparse_indices, ref_req.ori_sparse_indices)
            assert torch.equal(req.ori_topk_length, ref_req.ori_topk_length)
            assert torch.equal(ref_cos_snap, full_cos[positions])
            assert torch.equal(ref_sin_snap, full_sin[positions])
            assert torch.equal(req.smla_metadata[written_mask], ref_req.smla_metadata[written_mask])
    finally:
        _ROPE_STATE.layer_info.pop(layer_name, None)
        _ROPE_STATE.registry_summary.pop(config_key, None)
        _ROPE_STATE.full_rope_cache.pop(config_key, None)
        _ROPE_STATE.runtime_buffer.pop(config_key, None)
