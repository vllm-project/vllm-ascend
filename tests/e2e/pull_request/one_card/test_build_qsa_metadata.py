# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""One-card Ascend NPU parity tests for the uniform QSA metadata Triton fast path."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.models.qwen4_exp.common.qsa_indexer import _build_qsa_metadata_torch

from vllm_ascend.ops.triton.qwen4_exp import build_qsa_metadata as qsa_mod
from vllm_ascend.ops.triton.qwen4_exp.build_qsa_metadata import (
    build_qsa_metadata_ascend,
    can_use_ascend_uniform_qsa_metadata,
    qsa_metadata_builder_context,
)


@pytest.fixture(autouse=True)
def _require_npu_device():
    assert hasattr(torch, "npu") and torch.npu.is_available(), "Ascend NPU is required for one-card QSA Triton tests"
    torch.npu.set_device(0)


def _forbid_fallback(*args, **kwargs):
    pytest.fail("Expected the Ascend Triton fast path, but fell back to Torch")


def _non_adaptive_config() -> SimpleNamespace:
    return SimpleNamespace(speculative_config=SimpleNamespace(enable_adaptive_verification=False))


def _make_common_metadata(
    *,
    query_lens: list[int],
    seq_lens: list[int],
    block_table: torch.Tensor,
    slot_mapping: torch.Tensor,
    num_actual_tokens: int | None = None,
    pcp_context=None,
    device: torch.device,
) -> SimpleNamespace:
    q_cpu = torch.tensor([0], dtype=torch.int32)
    if query_lens:
        q_cpu = torch.cat([q_cpu, torch.tensor(query_lens, dtype=torch.int32).cumsum(0, dtype=torch.int32)])
    num_tokens = int(q_cpu[-1].item()) if num_actual_tokens is None else num_actual_tokens
    max_q = max(query_lens) if query_lens else 0
    seq_t = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    q_dev = q_cpu.to(device=device)
    # Preserve caller-provided NPU tensors (including non-unit strides) without copying.
    bt_dev = block_table if block_table.device == device else block_table.to(device=device)
    sm_dev = slot_mapping if slot_mapping.device == device else slot_mapping.to(device=device)

    def _token_to_req_indices(out: torch.Tensor) -> torch.Tensor:
        req_ids = torch.repeat_interleave(
            torch.arange(len(query_lens), dtype=torch.int32, device=device),
            torch.tensor(query_lens, dtype=torch.int64, device=device),
        )
        mapped = req_ids.numel()
        out[:mapped].copy_(req_ids)
        if mapped < num_tokens:
            out[mapped:num_tokens].zero_()
        return out[:num_tokens]

    return SimpleNamespace(
        num_reqs=len(query_lens),
        num_actual_tokens=num_tokens,
        max_query_len=max_q,
        query_start_loc_cpu=q_cpu,
        query_start_loc=q_dev,
        seq_lens=seq_t,
        block_table_tensor=bt_dev,
        slot_mapping=sm_dev,
        pcp_context=pcp_context,
        token_to_req_indices=_token_to_req_indices,
    )


def _make_buffers(
    capacity: int,
    *,
    max_num_work: int = 0,
    fill_value: int = 123,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    token_to_req = torch.full((capacity,), fill_value, dtype=torch.int32, device=device)
    logical_positions = torch.full((capacity,), fill_value, dtype=torch.int64, device=device)
    visible_blocks = torch.full((capacity,), fill_value, dtype=torch.int32, device=device)
    slot_mapping = torch.full((capacity,), fill_value, dtype=torch.int64, device=device)
    k_work = torch.full((max_num_work, 2), fill_value, dtype=torch.int32, device=device) if max_num_work > 0 else None
    return token_to_req, logical_positions, visible_blocks, slot_mapping, k_work


@pytest.mark.parametrize("num_reqs", [1, 7, 36, 48, 137])
@pytest.mark.parametrize("query_len", [1, 2, 3, 4])
@pytest.mark.parametrize("circular_buffer_size", [16, 64])
def test_circular_qsa_metadata_parity_npu(num_reqs: int, query_len: int, circular_buffer_size: int):
    device = torch.device("npu")
    gen = torch.Generator(device="cpu").manual_seed(1000 + num_reqs * 17 + query_len)
    seq_lens = torch.randint(0, 2048, (num_reqs,), generator=gen, dtype=torch.int32).tolist()
    for i, val in enumerate((0, 1, max(0, query_len - 1), query_len)):
        if i < num_reqs:
            seq_lens[i] = val
    block_table = torch.randint(0, 64, (num_reqs, 4), generator=gen, dtype=torch.int32).to(device)
    block_table[0, 0] = 0  # Null block: circular mode requires phys_block > 0.
    num_tokens = num_reqs * query_len
    capacity = num_tokens + 17
    common_slots = torch.arange(num_tokens, dtype=torch.int64, device=device)

    common = _make_common_metadata(
        query_lens=[query_len] * num_reqs,
        seq_lens=seq_lens,
        block_table=block_table,
        slot_mapping=common_slots,
        device=device,
    )
    ref_bufs = _make_buffers(capacity, device=device)
    tri_bufs = _make_buffers(capacity, device=device)

    ref_out = _build_qsa_metadata_torch(
        common,
        *ref_bufs[:4],
        storage_block_size=1,
        compress_ratio=1,
        circular_buffer_size=circular_buffer_size,
    )
    with qsa_metadata_builder_context(_non_adaptive_config()):
        tri_out = build_qsa_metadata_ascend(
            common,
            *tri_bufs[:4],
            storage_block_size=1,
            compress_ratio=1,
            circular_buffer_size=circular_buffer_size,
            fallback_fn=_forbid_fallback,
        )
    torch.npu.synchronize()

    for ref_t, tri_t in zip(ref_out, tri_out):
        assert tri_t.dtype == ref_t.dtype and tri_t.shape == ref_t.shape
        assert torch.equal(tri_t, ref_t)
    assert torch.equal(tri_bufs[3], ref_bufs[3])


@pytest.mark.parametrize("num_reqs", [1, 7, 36, 48, 137])
@pytest.mark.parametrize("query_len", [1, 2, 3, 4])
@pytest.mark.parametrize("with_k_work", [False, True])
def test_compressed_qsa_metadata_parity_npu(num_reqs: int, query_len: int, with_k_work: bool):
    device = torch.device("npu")
    compress_ratio = 4
    storage_block_size = 16
    num_cols = 8
    gen = torch.Generator(device="cpu").manual_seed(2000 + num_reqs * 31 + query_len)
    seq_lens = torch.randint(0, 700, (num_reqs,), generator=gen, dtype=torch.int32).tolist()
    for i, val in enumerate((0, 1, 3, 4, 5, 512, 600)):
        if i < num_reqs:
            seq_lens[i] = val
    block_table = torch.randint(-1, 128, (num_reqs, num_cols), generator=gen, dtype=torch.int32).to(device)
    num_tokens = num_reqs * query_len
    capacity = num_tokens + 29
    common_slots = torch.randint(-2, 1024, (num_tokens,), generator=gen, dtype=torch.int64).to(device)
    max_num_work = (num_tokens + (compress_ratio - 1) * num_reqs) // compress_ratio if with_k_work else 0

    common = _make_common_metadata(
        query_lens=[query_len] * num_reqs,
        seq_lens=seq_lens,
        block_table=block_table,
        slot_mapping=common_slots,
        device=device,
    )
    ref_t2r, ref_lpos, ref_vblk, ref_smap, ref_kw = _make_buffers(capacity, max_num_work=max_num_work, device=device)
    tri_t2r, tri_lpos, tri_vblk, tri_smap, tri_kw = _make_buffers(capacity, max_num_work=max_num_work, device=device)

    ref_out = _build_qsa_metadata_torch(
        common,
        ref_t2r,
        ref_lpos,
        ref_vblk,
        ref_smap,
        storage_block_size=storage_block_size,
        compress_ratio=compress_ratio,
        k_work_metadata_buffer=ref_kw,
    )
    with qsa_metadata_builder_context(_non_adaptive_config()):
        tri_out = build_qsa_metadata_ascend(
            common,
            tri_t2r,
            tri_lpos,
            tri_vblk,
            tri_smap,
            storage_block_size=storage_block_size,
            compress_ratio=compress_ratio,
            k_work_metadata_buffer=tri_kw,
            fallback_fn=_forbid_fallback,
        )
    torch.npu.synchronize()

    for ref_t, tri_t in zip(ref_out, tri_out):
        assert tri_t.dtype == ref_t.dtype and tri_t.shape == ref_t.shape
        assert torch.equal(tri_t, ref_t)
    assert torch.equal(tri_smap, ref_smap)
    if with_k_work:
        assert ref_kw is not None and tri_kw is not None
        assert torch.equal(tri_kw, ref_kw)


@pytest.mark.parametrize("ring", [0, 16])
@pytest.mark.parametrize(("num_reqs", "query_len"), [(1, 1), (2, 2), (48, 3)])
def test_strided_block_table_int64_overflow_and_tail_clear_npu(num_reqs: int, query_len: int, ring: int):
    """Verify device-side non-unit block_table stride(1), >INT32 slots, and full buffer tail."""
    device = torch.device("npu")
    rows = num_reqs * query_len
    capacity = rows + 200
    raw_bt = torch.ones((num_reqs, 8), dtype=torch.int32, device=device)
    raw_bt[:, 0] = 2**28  # 2**28 * 16 == 2**32 (> INT32_MAX)
    raw_bt[:, 2] = 7
    strided_bt = raw_bt[:, ::2]
    assert strided_bt.stride(1) == 2

    seq_lens = [max(4, query_len)] * num_reqs
    if num_reqs > 1:
        seq_lens[1] = 68

    common = _make_common_metadata(
        query_lens=[query_len] * num_reqs,
        seq_lens=seq_lens,
        block_table=strided_bt,
        slot_mapping=torch.arange(rows, dtype=torch.int64, device=device),
        device=device,
    )
    max_num_work = 0 if ring else 260
    ref_bufs = _make_buffers(capacity, max_num_work=max_num_work, device=device)
    tri_bufs = _make_buffers(capacity, max_num_work=max_num_work, device=device)
    kw = dict(storage_block_size=1 if ring else 16, compress_ratio=1 if ring else 4, circular_buffer_size=ring)

    ref_out = _build_qsa_metadata_torch(common, *ref_bufs[:4], k_work_metadata_buffer=ref_bufs[4], **kw)
    with qsa_metadata_builder_context(_non_adaptive_config()):
        tri_out = build_qsa_metadata_ascend(
            common,
            *tri_bufs[:4],
            k_work_metadata_buffer=tri_bufs[4],
            fallback_fn=_forbid_fallback,
            **kw,
        )
    torch.npu.synchronize()

    for ref_t, tri_t in zip(ref_out, tri_out):
        assert tri_t.dtype == ref_t.dtype and tri_t.shape == ref_t.shape
        assert torch.equal(tri_t, ref_t)
    assert int(tri_out[3][query_len - 1].item()) >= 2**32
    assert torch.equal(tri_bufs[3], ref_bufs[3])
    if not ring:
        assert ref_bufs[4] is not None and tri_bufs[4] is not None
        assert torch.equal(tri_bufs[4], ref_bufs[4])


@pytest.mark.parametrize("ring", [0, 16])
def test_large_to_small_buffer_reuse_and_page_table_swap_npu(ring: int):
    """Verify sequential large-to-small reuse and same-shape page-table updates leave zero stale slots."""
    device = torch.device("npu")
    capacity = 9344  # Realistic max_num_batched_tokens capacity.
    max_work_cap = 0 if ring else 256
    ref_bufs = _make_buffers(capacity, max_num_work=max_work_cap, device=device)
    tri_bufs = _make_buffers(capacity, max_num_work=max_work_cap, device=device)
    kw = dict(storage_block_size=1 if ring else 16, compress_ratio=1 if ring else 4, circular_buffer_size=ring)

    # Sequence includes 48x3 -> 7x3 -> 1x1 -> 36x3, followed by an in-place page-table
    # update at identical tensor addresses and sequence lengths.
    last_common = None
    last_bt = None
    last_step_work = 0
    for step_idx, (num_reqs, query_len) in enumerate([(48, 3), (7, 3), (1, 1), (36, 3)]):
        rows = num_reqs * query_len
        gen = torch.Generator(device="cpu").manual_seed(5000 + step_idx * 97)
        seq_lens = torch.randint(4, 512, (num_reqs,), generator=gen, dtype=torch.int32).tolist()
        bt = torch.randint(1, 128, (num_reqs, 8), generator=gen, dtype=torch.int32).to(device)
        sm = torch.arange(rows, dtype=torch.int64, device=device)
        common = _make_common_metadata(
            query_lens=[query_len] * num_reqs,
            seq_lens=seq_lens,
            block_table=bt,
            slot_mapping=sm,
            device=device,
        )
        step_work = 0 if ring else (rows + 3 * num_reqs) // 4
        ref_kw = ref_bufs[4][:step_work] if ref_bufs[4] is not None else None
        tri_kw = tri_bufs[4][:step_work] if tri_bufs[4] is not None else None

        ref_out = _build_qsa_metadata_torch(common, *ref_bufs[:4], k_work_metadata_buffer=ref_kw, **kw)
        with qsa_metadata_builder_context(_non_adaptive_config()):
            tri_out = build_qsa_metadata_ascend(
                common,
                *tri_bufs[:4],
                k_work_metadata_buffer=tri_kw,
                fallback_fn=_forbid_fallback,
                **kw,
            )
        torch.npu.synchronize()

        for ref_t, tri_t in zip(ref_out, tri_out):
            assert torch.equal(tri_t, ref_t)
        assert torch.equal(tri_bufs[3], ref_bufs[3])
        if ref_kw is not None and tri_kw is not None:
            assert torch.equal(tri_kw, ref_kw)
        last_common, last_bt, last_step_work = common, bt, step_work

    # In-place page-table mutation at the exact same NPU tensor address and lengths.
    assert last_common is not None and last_bt is not None
    orig_addr = last_bt.data_ptr()
    gen_swap = torch.Generator(device="cpu").manual_seed(9999)
    last_bt.copy_(torch.randint(1, 128, last_bt.shape, generator=gen_swap, dtype=torch.int32).to(device))
    assert last_bt.data_ptr() == orig_addr
    ref_kw = ref_bufs[4][:last_step_work] if ref_bufs[4] is not None else None
    tri_kw = tri_bufs[4][:last_step_work] if tri_bufs[4] is not None else None
    ref_out = _build_qsa_metadata_torch(last_common, *ref_bufs[:4], k_work_metadata_buffer=ref_kw, **kw)
    with qsa_metadata_builder_context(_non_adaptive_config()):
        tri_out = build_qsa_metadata_ascend(
            last_common,
            *tri_bufs[:4],
            k_work_metadata_buffer=tri_kw,
            fallback_fn=_forbid_fallback,
            **kw,
        )
    torch.npu.synchronize()
    for ref_t, tri_t in zip(ref_out, tri_out):
        assert torch.equal(tri_t, ref_t)
    assert torch.equal(tri_bufs[3], ref_bufs[3])
    if ref_kw is not None and tri_kw is not None:
        assert torch.equal(tri_kw, ref_kw)


def test_circular_zero_cols_and_small_ring_edge_cases_npu():
    """Verify circular edge cases: empty block_table columns and query_len > circular_buffer_size."""
    device = torch.device("npu")
    for num_cols, ring in ((0, 16), (2, 2)):
        num_reqs, query_len = 5, 4
        num_tokens = num_reqs * query_len
        block_table = torch.randint(0, 10, (num_reqs, num_cols), dtype=torch.int32, device=device)
        common = _make_common_metadata(
            query_lens=[query_len] * num_reqs,
            seq_lens=[0, 1, 3, 4, 19],
            block_table=block_table,
            slot_mapping=torch.arange(num_tokens, dtype=torch.int64, device=device),
            device=device,
        )
        ref_bufs = _make_buffers(num_tokens + 11, device=device)
        tri_bufs = _make_buffers(num_tokens + 11, device=device)
        ref_out = _build_qsa_metadata_torch(
            common,
            *ref_bufs[:4],
            storage_block_size=1,
            compress_ratio=1,
            circular_buffer_size=ring,
        )
        with qsa_metadata_builder_context(_non_adaptive_config()):
            tri_out = build_qsa_metadata_ascend(
                common,
                *tri_bufs[:4],
                storage_block_size=1,
                compress_ratio=1,
                circular_buffer_size=ring,
                fallback_fn=_forbid_fallback,
            )
        torch.npu.synchronize()

        for ref_t, tri_t in zip(ref_out, tri_out):
            assert torch.equal(tri_t, ref_t)
        assert torch.equal(tri_bufs[3], ref_bufs[3])


def test_guard_rejections_and_builder_config_on_npu(monkeypatch):
    """Verify large circular prefill, adaptive builder, and missing config fall back cleanly on NPU."""
    device = torch.device("npu")

    # 1. Large circular prefill (Q=4096) rejected even under a non-adaptive builder.
    common_pf = _make_common_metadata(
        query_lens=[4096],
        seq_lens=[4096],
        block_table=torch.ones((1, 4), dtype=torch.int32, device=device),
        slot_mapping=torch.arange(4096, dtype=torch.int64, device=device),
        device=device,
    )
    bufs_pf = _make_buffers(4096, device=device)
    with qsa_metadata_builder_context(_non_adaptive_config()):
        assert not can_use_ascend_uniform_qsa_metadata(
            common_pf,
            *bufs_pf[:4],
            storage_block_size=1,
            compress_ratio=1,
            circular_buffer_size=16,
        )

    # 2. Adaptive builder falls back even when global config is None or non-adaptive.
    common_ok = _make_common_metadata(
        query_lens=[3, 3],
        seq_lens=[12, 20],
        block_table=torch.ones((2, 4), dtype=torch.int32, device=device),
        slot_mapping=torch.arange(6, dtype=torch.int64, device=device),
        device=device,
    )
    bufs_ok = _make_buffers(16, max_num_work=4, device=device)
    adaptive_cfg = SimpleNamespace(speculative_config=SimpleNamespace(enable_adaptive_verification=True))
    monkeypatch.setattr(qsa_mod, "get_current_vllm_config_or_none", lambda: _non_adaptive_config())

    spy = Mock(side_effect=_build_qsa_metadata_torch)
    with qsa_metadata_builder_context(adaptive_cfg):
        build_qsa_metadata_ascend(
            common_ok,
            *bufs_ok[:4],
            storage_block_size=16,
            compress_ratio=4,
            k_work_metadata_buffer=bufs_ok[4],
            fallback_fn=spy,
        )
    spy.assert_called_once()

    # 3. Missing global context without builder context fails closed.
    monkeypatch.setattr(qsa_mod, "get_current_vllm_config_or_none", lambda: None)
    spy_unknown = Mock(side_effect=_build_qsa_metadata_torch)
    build_qsa_metadata_ascend(
        common_ok,
        *bufs_ok[:4],
        storage_block_size=16,
        compress_ratio=4,
        k_work_metadata_buffer=bufs_ok[4],
        fallback_fn=spy_unknown,
    )
    spy_unknown.assert_called_once()
