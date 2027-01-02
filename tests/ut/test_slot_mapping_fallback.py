# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the Triton-free compute_slot_mappings fallback.

Pins the vectorized torch gather against a per-token reference that mirrors
_compute_slot_mappings_kernel's math (non-DCP, cp_size == 1). Runs on CPU
tensors, no NPU/Triton required.
"""

from __future__ import annotations

import torch

from vllm_ascend.worker.v2.slot_mapping_fallback import (
    compute_slot_mappings_fallback,
)

PAD_ID = -1


def _reference(query_start_loc, positions, block_table, kv_block_size, idx_mapping):
    out = torch.full((positions.shape[0],), PAD_ID, dtype=torch.int32)
    num_reqs = query_start_loc.shape[0] - 1
    for req in range(num_reqs):
        state = int(idx_mapping[req])
        if state < 0:
            continue  # dummy draft rows emit PAD_ID
        start, end = int(query_start_loc[req]), int(query_start_loc[req + 1])
        for i in range(start, end):
            pos = int(positions[i])
            block = block_table[state, pos // kv_block_size]
            out[i] = int(block) * kv_block_size + pos % kv_block_size
    return out


def _run(idx_mapping, query_start_loc, positions, num_tokens_padded, block_tables_gpu, strides, sizes):
    slot_mappings = torch.full((1, num_tokens_padded), PAD_ID, dtype=torch.int32)
    compute_slot_mappings_fallback(
        idx_mapping,
        query_start_loc,
        positions,
        num_tokens_padded,
        block_tables_gpu,
        strides,
        sizes,
        slot_mappings,
        cp_rank=0,
        cp_size=1,
        cp_interleave=0,
        pad_id=PAD_ID,
        slot_mapping_enabled=True,
    )
    return slot_mappings


def test_fallback_matches_reference():
    kv = 16
    qsl = torch.tensor([0, 5, 12, 20], dtype=torch.int32)
    pos = torch.arange(20, dtype=torch.int64)
    idx = torch.tensor([0, 1, 2], dtype=torch.int32)
    bt = torch.zeros(3, 32, dtype=torch.int32)
    start = 0
    for r in range(3):
        for j in range(3 + r):
            bt[r, j] = start + j
        start += 3 + r
    got = _run(idx, qsl, pos, 36, [bt], [32], [kv])
    want = _reference(qsl, pos, bt, kv, idx)
    assert torch.equal(got[0, :20], want)


def test_fallback_pads_to_max_num_tokens():
    qsl = torch.tensor([0, 3], dtype=torch.int32)
    pos = torch.tensor([0, 1, 2], dtype=torch.int64)
    idx = torch.tensor([0], dtype=torch.int32)
    bt = torch.zeros(1, 8, dtype=torch.int32)
    bt[0, 0] = 7
    got = _run(idx, qsl, pos, 10, [bt], [8], [16])
    assert int(got[0, 0]) == 7 * 16 + 0
    assert int(got[0, 2]) == 7 * 16 + 2
    assert int(got[0, 9]) == PAD_ID


def test_fallback_negative_positions_emit_pad():
    """Negative positions (padding) must emit PAD_ID, not wrap around to the
    last block-table column (zheng9976 review finding). query_start_loc
    spans all tokens; negative pos values are padding tokens inside a
    real request."""
    qsl = torch.tensor([0, 5], dtype=torch.int32)
    pos = torch.tensor([-1, -1, 0, 1, 2], dtype=torch.int64)
    idx = torch.tensor([0], dtype=torch.int32)
    bt = torch.zeros(1, 8, dtype=torch.int32)
    bt[0, 0] = 7
    bt[0, 7] = 12345  # the column negative pos would wrap to
    got = _run(idx, qsl, pos, 5, [bt], [8], [16])
    assert int(got[0, 0]) == PAD_ID
    assert int(got[0, 1]) == PAD_ID
    assert int(got[0, 2]) == 7 * 16 + 0


def test_fallback_dummy_rows_emit_pad():
    """idx_mapping == -1 rows (dummy draft runs) emit PAD_ID for their tokens."""
    qsl = torch.tensor([0, 2, 5], dtype=torch.int32)
    pos = torch.tensor([0, 1, 0, 1, 2], dtype=torch.int64)
    idx = torch.tensor([-1, 0], dtype=torch.int32)
    bt = torch.zeros(1, 8, dtype=torch.int32)
    bt[0, 0] = 3
    bt[0, 1] = 4
    got = _run(idx, qsl, pos, 5, [bt], [8], [16])
    assert int(got[0, 0]) == PAD_ID
    assert int(got[0, 1]) == PAD_ID
    assert int(got[0, 2]) == 3 * 16 + 0
    assert int(got[0, 3]) == 3 * 16 + 1


def test_triton_unavailable_cache():
    assert triton_unavailable_once() in (True, False)


def triton_unavailable_once():
    from vllm_ascend.worker.v2.slot_mapping_fallback import triton_unavailable

    return triton_unavailable()


def test_call_site_signature_matches_fallback():
    """Integration contract: the call site in worker/v2/block_table.py must
    pass exactly the arguments compute_slot_mappings_fallback accepts
    (zheng9976 P0: signature mismatch causes TypeError on the fallback
    path)."""
    import inspect
    from pathlib import Path

    import vllm_ascend.worker.v2.slot_mapping_fallback as fb

    fb_params = list(inspect.signature(fb.compute_slot_mappings_fallback).parameters)
    bt_src = (
        Path(inspect.getfile(fb))
        .parent.joinpath("..", "..", "..", "..", "vllm_ascend", "worker", "v2", "block_table.py")
        .resolve()
        .read_text()
    )
    call_start = bt_src.find("compute_slot_mappings_fallback(")
    assert call_start > 0, "call site missing from block_table.py"
    call_text = bt_src[call_start : bt_src.find(")", call_start)]

    # every kwarg passed at the call site must be a fallback parameter
    import re

    kwargs = re.findall(r"([a-zA-Z_]+)=", call_text)
    for kw in kwargs:
        assert kw in fb_params, f"call site passes unknown kwarg {kw!r}"

    # the gate exists and routes into the fallback
    assert "triton_unavailable()" in bt_src
    assert "compute_slot_mappings_fallback(" in bt_src
