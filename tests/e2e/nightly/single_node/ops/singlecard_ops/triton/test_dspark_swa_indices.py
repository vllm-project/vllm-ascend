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

from vllm_ascend.attention.dsa_v1 import build_dspark_swa_indices
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.dspark_swa_indices import (
    OUTPUT_MODE_LOGICAL,
    OUTPUT_MODE_PHYSICAL,
    build_dspark_swa_indices_triton,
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
    output_mode=OUTPUT_MODE_PHYSICAL,
):
    """Reference implementation (mirrors dsa_v1.build_dspark_swa_indices)."""

    if index_width is None:
        min_width = int(window_size) + int(num_speculative_tokens) + 1
        index_width = ((min_width + 127) // 128) * 128

    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    prefix_lens = seq_lens - query_lens
    start_pos = torch.maximum(prefix_lens - int(window_size), seq_lens - int(index_width)).clamp(min=0)
    visible_lens = (seq_lens - start_pos).clamp(min=0, max=index_width)

    cols = torch.arange(index_width, device=start_pos.device)
    col_mask = cols[None, :] < visible_lens[:, None]
    pos = start_pos[:, None] + cols[None, :]
    if output_mode == OUTPUT_MODE_LOGICAL:
        slot_ids = pos.to(torch.int32)
    else:
        block_nums = pos // block_size
        safe_nums = block_nums.clamp(min=0, max=int(block_table.shape[1]) - 1)
        block_offsets = pos % block_size
        block_ids = torch.gather(block_table, 1, safe_nums)
        slot_ids = (block_ids * block_size + block_offsets).to(torch.int32)
    slot_ids = slot_ids.where(col_mask, torch.full_like(slot_ids, -1))

    total_q = int(query_start_loc[-1].item())
    if num_decode_tokens is None:
        num_decode_tokens = total_q
    active_rows = min(total_q, int(num_decode_tokens))
    per_token_slots = torch.full(
        (int(num_decode_tokens), 1, index_width),
        -1,
        dtype=torch.int32,
        device=slot_ids.device,
    )
    per_token_lens = torch.zeros(
        (int(num_decode_tokens),),
        dtype=torch.int32 if output_mode == OUTPUT_MODE_LOGICAL else torch.int64,
        device=slot_ids.device,
    )
    if active_rows > 0:
        per_token_slots[:active_rows, 0] = torch.repeat_interleave(slot_ids, query_lens, dim=0)[:active_rows]
        per_token_lens[:active_rows] = torch.repeat_interleave(visible_lens, query_lens, dim=0)[:active_rows].to(
            per_token_lens.dtype
        )
    if output_mode == OUTPUT_MODE_LOGICAL:
        return per_token_slots, per_token_lens.unsqueeze(1)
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
        pytest.param(4, 4, 944, 96, 5000, 64, id="non-pow2-block-size-96"),
        pytest.param(4, 3, 944, 128, 2_000_000, 16_384, id="wide-table-16k"),
        pytest.param(8, 4, 128, 128, 2048, 32, id="dsv4-flash-w128"),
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
@pytest.mark.parametrize("output_mode", [OUTPUT_MODE_PHYSICAL, OUTPUT_MODE_LOGICAL])
@pytest.mark.parametrize("use_graph", [False, True], ids=["eager-launch", "acl-graph-replay"])
@torch.inference_mode()
def test_reused_buffers_clear_inactive_rows(use_graph, output_mode):
    """Keep six request slots and 90 output rows while active rows shrink."""
    num_reqs, num_speculative_tokens = 6, 14
    window_size, block_size, max_seq_len, max_num_blocks = 944, 128, 2000, 32
    if not dspark_swa_indices_supported(block_size, max_num_blocks, output_mode=output_mode):
        pytest.skip("triton fast path not supported in this environment")

    qsl_cpu, seq_lens_cpu, block_table_cpu = _make_inputs(
        num_reqs, num_speculative_tokens, window_size, block_size, max_seq_len, max_num_blocks
    )
    query_start_loc = qsl_cpu.to(dtype=torch.int32, device=DEVICE)
    seq_lens = seq_lens_cpu.to(DEVICE)
    block_table = block_table_cpu.to(DEVICE)
    num_decode_tokens = num_reqs * (num_speculative_tokens + 1)
    index_width = ((window_size + num_speculative_tokens + 1 + 127) // 128) * 128
    slots_buf = torch.full((num_decode_tokens, 1, index_width), 12345, dtype=torch.int32, device=DEVICE)
    is_logical = output_mode == OUTPUT_MODE_LOGICAL
    lens_shape = (num_decode_tokens, 1) if is_logical else (num_decode_tokens,)
    lens_dtype = torch.int32 if is_logical else torch.int64
    lens_buf = torch.full(lens_shape, 777, dtype=lens_dtype, device=DEVICE)

    def launch():
        return build_dspark_swa_indices_triton(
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
            output_mode=output_mode,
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
            output_mode=output_mode,
        )
        torch.testing.assert_close(out_slots[:active_rows].cpu(), ref_slots, rtol=0, atol=0)
        torch.testing.assert_close(out_lens[:active_rows].cpu(), ref_lens, rtol=0, atol=0)
        assert torch.all(slots_buf[active_rows:] == -1)
        assert torch.all(lens_buf[active_rows:] == 0)
        assert out_slots.shape == (num_decode_tokens, 1, index_width)
        assert out_lens.shape == lens_shape
        assert out_lens.dtype == lens_dtype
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
def test_gate_and_logical_mode_match_eager():
    assert not dspark_swa_indices_supported(0, 16)
    assert dspark_swa_indices_supported(96, 16_384)
    assert dspark_swa_indices_supported(0, 0, output_mode=OUTPUT_MODE_LOGICAL)
    if not dspark_swa_indices_supported(output_mode=OUTPUT_MODE_LOGICAL):
        pytest.skip("triton fast path not supported in this environment")
    for num_reqs, num_spec, window_size, max_seq_len in ((1, 3, 128, 300), (8, 3, 8192, 16_384)):
        qsl, seq_lens, bt = _make_inputs(num_reqs, num_spec, window_size, 128, max_seq_len, 16)
        qsl, seq_lens = qsl.to(torch.int32), seq_lens.to(torch.int32)
        ref_slots, ref_lens = eager_dspark_swa_indices(
            bt, num_spec, window_size, 128, qsl, seq_lens, output_mode=OUTPUT_MODE_LOGICAL
        )
        out_slots, out_lens = build_dspark_swa_indices_triton(
            None, num_spec, window_size, 1, qsl.to(DEVICE), seq_lens.to(DEVICE), output_mode=OUTPUT_MODE_LOGICAL
        )
        assert out_lens.dtype == torch.int32 and out_lens.shape == ref_lens.shape
        torch.testing.assert_close(out_slots.cpu(), ref_slots, rtol=0, atol=0)
        torch.testing.assert_close(out_lens.cpu(), ref_lens, rtol=0, atol=0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_wide_block_table_tail_and_block_boundaries():
    bs, max_blocks, win, spec = 96, 12_000, 128, 3
    seq_lens = torch.tensor([bs * 11_900 - 1, bs * 11_900, bs * 11_900 + 1, bs * 2], dtype=torch.int32)
    qsl = torch.tensor([0, 4, 8, 12, 16], dtype=torch.int32)
    bt = torch.randint(0, 100_000, (4, max_blocks), dtype=torch.int32)
    ref_slots, ref_lens = eager_dspark_swa_indices(bt, spec, win, bs, qsl, seq_lens)
    out_slots, out_lens = build_dspark_swa_indices(
        bt.to(DEVICE), spec, win, bs, qsl.to(DEVICE), seq_lens.to(DEVICE), 16
    )
    torch.testing.assert_close(out_slots.cpu(), ref_slots, rtol=0, atol=0)
    torch.testing.assert_close(out_lens.cpu(), ref_lens, rtol=0, atol=0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_capacity_boundaries_empty_overflow_and_large_q_len():
    w = 256
    slots_buf = torch.full((12, 1, w), 99, dtype=torch.int32, device=DEVICE)
    lens_buf = torch.full((12, 1), 88, dtype=torch.int32, device=DEVICE)
    kw = dict(
        num_decode_tokens=8,
        index_width=w,
        indices_output=slots_buf,
        lens_output=lens_buf,
        max_num_reqs=3,
        num_query_per_req=4,
        output_mode=OUTPUT_MODE_LOGICAL,
    )
    out_slots, out_lens = build_dspark_swa_indices(
        None,
        3,
        128,
        1,
        torch.tensor([0], dtype=torch.int32, device=DEVICE),
        torch.empty((0,), dtype=torch.int32, device=DEVICE),
        **kw,
    )
    assert out_slots.data_ptr() == slots_buf.data_ptr() and out_lens.data_ptr() == lens_buf.data_ptr()
    assert torch.all(slots_buf == -1) and torch.all(lens_buf == 0)

    qsl = torch.tensor([0, 20, 40, 60, 80, 100], dtype=torch.int32)
    seq_lens = torch.tensor([220, 240, 260, 280, 300], dtype=torch.int32)
    bt = torch.randint(0, 5000, (5, 16), dtype=torch.int32)
    ref_slots, ref_lens = eager_dspark_swa_indices(bt, 3, 128, 96, qsl, seq_lens, index_width=w)
    out_slots, out_lens = build_dspark_swa_indices(
        bt.to(DEVICE), 3, 128, 96, qsl.to(DEVICE), seq_lens.to(DEVICE), 100, w, max_num_reqs=2
    )
    torch.testing.assert_close(out_slots.cpu(), ref_slots, rtol=0, atol=0)
    torch.testing.assert_close(out_lens.cpu(), ref_lens, rtol=0, atol=0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(
    ("window_size", "expected_index_width"),
    [
        pytest.param(512, 640, id="w512-idx640"),
        pytest.param(8192, 8320, id="w8192-idx8320"),
    ],
)
@pytest.mark.parametrize("output_mode", [OUTPUT_MODE_PHYSICAL, OUTPUT_MODE_LOGICAL])
def test_unaligned_width_pad_cleanup_preserves_trailing_sentinel(
    window_size,
    expected_index_width,
    output_mode,
):
    """Unaligned index_width pad-row cleanup must respect col_mask and preserve trailing sentinels."""
    num_reqs, max_num_reqs, num_speculative_tokens, block_size = 2, 4, 3, 128
    if not dspark_swa_indices_supported(block_size, 128, output_mode=output_mode):
        pytest.skip("triton fast path not supported in this environment")

    max_seq_len = window_size + 512
    max_num_blocks = (max_seq_len + block_size - 1) // block_size + 2
    qsl_cpu, seq_lens_cpu, bt_cpu = _make_inputs(
        num_reqs, num_speculative_tokens, window_size, block_size, max_seq_len, max_num_blocks
    )
    nqp = num_speculative_tokens + 1
    T_active = num_reqs * nqp
    T_padded = max_num_reqs * nqp
    sentinel, sentinel_pad = 1234567, 1024
    slots_elements = T_padded * expected_index_width

    backing = torch.full((slots_elements + sentinel_pad,), sentinel, dtype=torch.int32, device=DEVICE)
    slots_buf = backing[:slots_elements].view(T_padded, 1, expected_index_width)
    slots_buf.fill_(12345)

    is_logical = output_mode == OUTPUT_MODE_LOGICAL
    lens_dtype = torch.int32 if is_logical else torch.int64
    lens_backing = torch.full((T_padded + 64,), sentinel, dtype=lens_dtype, device=DEVICE)
    lens_buf = lens_backing[:T_padded].view(T_padded, 1) if is_logical else lens_backing[:T_padded]
    lens_buf.fill_(777)

    out_slots, out_lens = build_dspark_swa_indices_triton(
        None if is_logical else bt_cpu.to(DEVICE),
        num_speculative_tokens,
        window_size,
        1 if is_logical else block_size,
        qsl_cpu.to(DEVICE),
        seq_lens_cpu.to(DEVICE),
        num_decode_tokens=T_active,
        index_width=expected_index_width,
        indices_output=slots_buf,
        lens_output=lens_buf,
        max_num_reqs=max_num_reqs,
        output_mode=output_mode,
    )

    ref_slots, ref_lens = eager_dspark_swa_indices(
        bt_cpu,
        num_speculative_tokens,
        window_size,
        block_size,
        qsl_cpu,
        seq_lens_cpu,
        num_decode_tokens=T_active,
        index_width=expected_index_width,
        output_mode=output_mode,
    )
    torch.testing.assert_close(out_slots.cpu(), ref_slots, rtol=0, atol=0)
    torch.testing.assert_close(out_lens.cpu(), ref_lens, rtol=0, atol=0)
    assert torch.all(slots_buf[T_active:] == -1)
    assert torch.all(lens_buf[T_active:] == 0)
    expected_slots_tail = torch.full((sentinel_pad,), sentinel, dtype=torch.int32, device=DEVICE)
    expected_lens_tail = torch.full((64,), sentinel, dtype=lens_dtype, device=DEVICE)
    assert torch.equal(backing[slots_elements:], expected_slots_tail)
    assert torch.equal(lens_backing[T_padded:], expected_lens_tail)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("output_mode", [OUTPUT_MODE_PHYSICAL, OUTPUT_MODE_LOGICAL])
def test_large_q_len_clamps_published_lens_to_index_width(output_mode):
    """When q_len > num_query_per_req, anchor tail [seq_len - INDEX_W, seq_len) and guard num_rows."""
    window_size, num_speculative_tokens, block_size = 124, 3, 16
    if not dspark_swa_indices_supported(block_size, 32, output_mode=output_mode):
        pytest.skip("triton fast path not supported in this environment")

    # Default index_width = round_up(124 + 4, 128) = 128; req 0 has q_len=20 > nqp=4
    # and seq_len=220 -> tail window [92, 220) preserves all 20 current-chunk queries [200, 220).
    qsl = torch.tensor([0, 20, 24], dtype=torch.int32)
    seq_lens = torch.tensor([220, 50], dtype=torch.int32)
    bt = torch.randint(0, 5000, (2, 32), dtype=torch.int32)
    is_logical = output_mode == OUTPUT_MODE_LOGICAL

    ref_slots, ref_lens = eager_dspark_swa_indices(
        bt,
        num_speculative_tokens,
        window_size,
        block_size,
        qsl,
        seq_lens,
        output_mode=output_mode,
    )
    out_slots, out_lens = build_dspark_swa_indices_triton(
        None if is_logical else bt.to(DEVICE),
        num_speculative_tokens,
        window_size,
        1 if is_logical else block_size,
        qsl.to(DEVICE),
        seq_lens.to(DEVICE),
        output_mode=output_mode,
    )

    assert out_slots.shape == (24, 1, 128)
    assert torch.all(out_lens <= 128)
    assert torch.all(out_lens[:20] == 128)
    assert torch.all(out_lens[20:] == 50)
    if is_logical:
        expected_tail = torch.arange(92, 220, dtype=torch.int32)
        torch.testing.assert_close(out_slots[0, 0].cpu(), expected_tail, rtol=0, atol=0)
    written_counts = (out_slots[:, 0] >= 0).sum(dim=1)
    torch.testing.assert_close(written_counts, out_lens.reshape(-1).to(written_counts.dtype))
    torch.testing.assert_close(out_slots.cpu(), ref_slots, rtol=0, atol=0)
    torch.testing.assert_close(out_lens.cpu(), ref_lens, rtol=0, atol=0)

    # Also verify active writes never write past num_decode_tokens when qsl[num_reqs] > num_decode_tokens.
    num_rows = 12
    sentinel = 1234567
    lens_dtype = torch.int32 if is_logical else torch.int64
    slots_backing = torch.full((24 * 128,), sentinel, dtype=torch.int32, device=DEVICE)
    lens_backing = torch.full((24,), sentinel, dtype=lens_dtype, device=DEVICE)
    slots_view = slots_backing[: num_rows * 128].view(num_rows, 1, 128)
    lens_view = lens_backing[:num_rows].view(num_rows, 1) if is_logical else lens_backing[:num_rows]
    trunc_slots, trunc_lens = build_dspark_swa_indices_triton(
        None if is_logical else bt.to(DEVICE),
        num_speculative_tokens,
        window_size,
        1 if is_logical else block_size,
        qsl.to(DEVICE),
        seq_lens.to(DEVICE),
        num_decode_tokens=num_rows,
        indices_output=slots_view,
        lens_output=lens_view,
        output_mode=output_mode,
    )
    torch.testing.assert_close(trunc_slots.cpu(), ref_slots[:num_rows], rtol=0, atol=0)
    torch.testing.assert_close(trunc_lens.cpu(), ref_lens[:num_rows], rtol=0, atol=0)
    assert torch.all(slots_backing[num_rows * 128 :] == sentinel)
    assert torch.all(lens_backing[num_rows:] == sentinel)
